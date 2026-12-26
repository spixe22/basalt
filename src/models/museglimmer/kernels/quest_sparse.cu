// src/models/museglimmer/kernels/quest_sparse.cu - Quest-style per-channel (k_min, k_max) block bounds
// and GPU-side top-K block selection for Muse Glimmer's 13 global attention layers (CUDA-graph-safe).
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

const QuestConfig& quest_config() {
    static const QuestConfig cfg = []() {
        QuestConfig c;
        const char* en = std::getenv("BASALT_MUSE_SPARSE");
        c.enabled = en && std::atoi(en) != 0;
        if (const char* v = std::getenv("BASALT_MUSE_SPARSE_TOPK")) c.topk = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("BASALT_MUSE_SPARSE_ANCHORS")) c.anchors = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("BASALT_MUSE_SPARSE_RECENT")) c.recent = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("BASALT_MUSE_SPARSE_MIN_BLOCKS")) c.min_blocks = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("BASALT_MUSE_SGF")) c.sgf_enabled = std::atoi(v) != 0;
        if (const char* v = std::getenv("BASALT_MUSE_KV_DISK"); v && v[0]) c.sgf_enabled = true;
        if (const char* v = std::getenv("BASALT_MUSE_SGF_SLOTS")) c.sgf_slots = std::max(64, std::atoi(v));
        if (const char* v = std::getenv("BASALT_MUSE_SGF_STATS")) c.sgf_stats = std::atoi(v) != 0;
        if (c.sgf_enabled) {
            c.enabled = true;
            const int min_need = c.anchors + c.topk + c.recent + 64;
            if (c.sgf_slots < min_need) c.sgf_slots = min_need;
        }
        return c;
    }();
    return cfg;
}

namespace {

constexpr int HD = kHeadDim;

void check_err(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// Decode a single channel value `d` of KV head `h` from cell `cell` of the K cache.
__device__ __forceinline__ float decode_k_elem(const uint8_t* base, int64_t cs, KvType kt, int64_t cell, int n_kv, int h, int d) {
    const int64_t cb = cs ? cs : kv_cell_bytes(kt, n_kv, HD);
    const uint8_t* row = base + cell * cb;
    if (kt == KvType::F16) {
        return __half2float(reinterpret_cast<const __half*>(row)[h * HD + d]);
    }
    if (kt == KvType::F8) {
        const __nv_fp8_storage_t b = row[h * HD + d];
        return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
    }
    if (kt == KvType::I8) {
        const int8_t q = (int8_t) row[h * HD + d];
        const __half sc = reinterpret_cast<const __half*>(row + n_kv * HD)[h * (HD / kKvGroup) + d / kKvGroup];
        return (float) q * __half2float(sc);
    }
    // KvType::N4
    constexpr int rb = HD / 2;
    const uint8_t packed = row[h * rb + (d >> 1)];
    const uint32_t nibble = (packed >> ((d & 1) * 4)) & 15u;
    const uint32_t sb = row[n_kv * rb + h * (HD / kKvGroup4) + d / kKvGroup4];
    const float sc = kv4_scale_value(sb);
    // E2M1 magnitudes: 0, .5, 1, 1.5, 2, 3, 4, 6
    const float mag = (nibble & 7u) == 0 ? 0.f
                    : (nibble & 7u) == 1 ? 0.5f
                    : (nibble & 7u) == 2 ? 1.0f
                    : (nibble & 7u) == 3 ? 1.5f
                    : (nibble & 7u) == 4 ? 2.0f
                    : (nibble & 7u) == 5 ? 3.0f
                    : (nibble & 7u) == 6 ? 4.0f
                                         : 6.0f;
    return (nibble & 8u ? -mag : mag) * sc;
}

// Prefill update: grid (num_blocks_touched, n_kv), block (HD = 128).
// Computes per-channel (min, max) over all positions in block `b` that belong to [pos0, pos0 + rows).
__global__ void __launch_bounds__(HD) quest_update_prefill_kernel(
    const uint8_t* __restrict__ k_base, int64_t k_cs, KvType kt, int n_kv, int64_t cap,
    int64_t pos0, int rows, int64_t b0, int64_t max_blocks,
    __half* __restrict__ k_min, __half* __restrict__ k_max) {
    const int64_t b = b0 + (int64_t) blockIdx.x;
    if (b >= max_blocks) return;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int64_t p_lo = max(pos0, b * kSparseBlock);
    const int64_t p_hi = min(pos0 + rows, (b + 1) * kSparseBlock);
    if (p_lo >= p_hi) return;
    const size_t off = ((size_t) b * n_kv + h) * HD + d;
    float mn = (p_lo > b * kSparseBlock) ? __half2float(k_min[off]) : FLT_MAX;
    float mx = (p_lo > b * kSparseBlock) ? __half2float(k_max[off]) : -FLT_MAX;
    for (int64_t p = p_lo; p < p_hi; ++p) {
        const float v = decode_k_elem(k_base, k_cs, kt, p % cap, n_kv, h, d);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    k_min[off] = __float2half_rn(mn);
    k_max[off] = __float2half_rn(mx);
}

// Decode update: grid (1, n_kv), block (HD = 128).
// Updates blocks sequentially across rows so multiple tokens landing in the same block never race.
__global__ void __launch_bounds__(HD) quest_update_decode_kernel(
    const uint8_t* __restrict__ k_base, int64_t k_cs, KvType kt, int n_kv, int64_t cap,
    const int32_t* __restrict__ pos_dev, const int32_t* __restrict__ tree, int rows, int64_t max_blocks,
    __half* __restrict__ k_min, __half* __restrict__ k_max) {
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    for (int r = 0; r < rows; ++r) {
        const int64_t p = (int64_t) pos_dev[r];
        if (p < 0) continue;
        const int64_t b = p / kSparseBlock;
        if (b >= max_blocks) continue;
        const int64_t cell = tree_cell(tree ? tree + (size_t) r * kTreeSlots : nullptr, p) % cap;
        const float v = decode_k_elem(k_base, k_cs, kt, cell, n_kv, h, d);
        const size_t off = ((size_t) b * n_kv + h) * HD + d;
        if ((p % kSparseBlock) == 0) {
            k_min[off] = __float2half_rn(v);
            k_max[off] = __float2half_rn(v);
        } else {
            k_min[off] = __float2half_rn(fminf(__half2float(k_min[off]), v));
            k_max[off] = __float2half_rn(fmaxf(__half2float(k_max[off]), v));
        }
    }
}

// Multi-block Quest upper-bound scorer: scores middle blocks [anchors, n_blocks - recent).
// Uses per-KV-group aggregated query (q_min, q_max) across rows in the window so no speculative token misses its block.
__global__ void __launch_bounds__(256) quest_score_kernel(
    const float* __restrict__ q, int rows, const int32_t* __restrict__ pos_dev,
    int n_head, int n_kv, int64_t max_blocks,
    const __half* __restrict__ k_min, const __half* __restrict__ k_max,
    int topk, int anchors, int recent, int min_blocks,
    float* __restrict__ scores, int32_t* __restrict__ sel_count, int sgf_slots) {
    // Load query range [rows][n_head][128] aggregated by KV head into shared memory:
    // Use per-query-head signed range averaged across G? Better: compute exact per-head q_min/q_max for rows=1..16
    // into smem (for n_kv <= 2, G = 16 -> 32 heads * 128 dims * 2 floats = 32 KiB too big? No, 32 KiB fits easily!).
    // To keep it ultra-fast and compact (4 KiB), aggregate (q_min, q_max) per (kv_head, dim) as max-abs envelope?
    // Even better: use average query per row-group AND exact signed min/max across all heads in group h -> NO,
    // opposite-signed query heads would inflate the bound. Use FP16 q_min/q_max per head [32][128] = 16 KiB!
    __shared__ __half qmn[kMaxHeads * HD];
    __shared__ __half qmx[kMaxHeads * HD];

    int max_pos = pos_dev[0];
    for (int r = 1; r < rows; ++r) max_pos = max(max_pos, pos_dev[r]);
    const int n_blocks = (int) min(max_blocks, (int64_t) (max_pos / kSparseBlock + 1));
    const int mid_lo = anchors;
    const int mid_hi = n_blocks - recent;
    if (n_blocks <= min_blocks || mid_hi - mid_lo <= topk || topk <= 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) *sel_count = 0;  // 0 => dense fallback
        return;
    }

    const int n_elems = n_head * HD;
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) {
        const int hd_idx = i / HD, d = i % HD;
        float mn = FLT_MAX, mx = -FLT_MAX;
        for (int r = 0; r < rows; ++r) {
            const float v = q[((size_t) r * n_head + hd_idx) * HD + d];
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        qmn[i] = __float2half_rn(mn);
        qmx[i] = __float2half_rn(mx);
    }
    __syncthreads();

    const int G = n_head / n_kv;
    const int total_mid = mid_hi - mid_lo;
    // One warp per middle block for coalesced 128-dim fp16 reads.
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int m = warp_id; m < total_mid; m += num_warps) {
        const int b = mid_lo + m;
        float best_h = -FLT_MAX;
        for (int h = 0; h < n_kv; ++h) {
            const size_t koff = ((size_t) b * n_kv + h) * HD;
            // Read 4 dims per lane (32 * 4 = 128).
            float km[4], kx[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane * 4 + j;
                km[j] = __half2float(k_min[koff + d]);
                kx[j] = __half2float(k_max[koff + d]);
            }
            float sum_g = 0.f;
            for (int g = 0; g < G; ++g) {
                const int qoff = (h * G + g) * HD + lane * 4;
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = __half2float(qmn[qoff + j]);
                    const float q1 = __half2float(qmx[qoff + j]);
                    const float p0 = fmaxf(q0 * km[j], q0 * kx[j]);
                    const float p1 = fmaxf(q1 * km[j], q1 * kx[j]);
                    s += fmaxf(p0, p1);
                }
                sum_g += s;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) sum_g += __shfl_xor_sync(0xffffffffu, sum_g, o);
            best_h = fmaxf(best_h, sum_g);
        }
        if (lane == 0) scores[m] = best_h;
    }
}

// Single-block histogram threshold + sorted compaction: writes anchor + top-K middle + recent blocks.
__global__ void __launch_bounds__(256) quest_topk_kernel(
    const int32_t* __restrict__ pos_dev, int rows, int64_t max_blocks,
    const float* __restrict__ scores,
    int topk, int anchors, int recent, int min_blocks,
    int32_t* __restrict__ sel_blocks, int32_t* __restrict__ sel_count, int sgf_slots) {
    constexpr int kBins = 256;
    __shared__ int hist[kBins];
    __shared__ float s_min, s_max, s_thresh;

    int max_pos = pos_dev[0];
    for (int r = 1; r < rows; ++r) max_pos = max(max_pos, pos_dev[r]);
    const int n_blocks = (int) min(max_blocks, (int64_t) (max_pos / kSparseBlock + 1));
    const int mid_lo = anchors;
    const int mid_hi = n_blocks - recent;
    if (n_blocks <= min_blocks || mid_hi - mid_lo <= topk || topk <= 0) {
        if (sgf_slots > 0 && n_blocks <= sgf_slots && n_blocks <= kSparseMaxSelected) {
            for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) sel_blocks[i] = i;
            if (threadIdx.x == 0) *sel_count = n_blocks;
        } else if (threadIdx.x == 0) {
            *sel_count = 0;
        }
        return;
    }
    const int total_mid = mid_hi - mid_lo;

    // 1. Min/max of scores
    float lmn = FLT_MAX, lmx = -FLT_MAX;
    for (int i = threadIdx.x; i < total_mid; i += blockDim.x) {
        const float v = scores[i];
        lmn = fminf(lmn, v);
        lmx = fmaxf(lmx, v);
    }
    __shared__ float wmn[8], wmx[8];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lmn = fminf(lmn, __shfl_xor_sync(0xffffffffu, lmn, o));
        lmx = fmaxf(lmx, __shfl_xor_sync(0xffffffffu, lmx, o));
    }
    if ((threadIdx.x & 31) == 0) {
        wmn[threadIdx.x >> 5] = lmn;
        wmx[threadIdx.x >> 5] = lmx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = wmn[0], mx = wmx[0];
        for (int w = 1; w < 8; ++w) {
            mn = fminf(mn, wmn[w]);
            mx = fmaxf(mx, wmx[w]);
        }
        s_min = mn;
        s_max = fmaxf(mx, mn + 1e-6f);
    }
    hist[threadIdx.x] = 0;
    __syncthreads();

    // 2. Histogram (256 bins)
    const float inv_span = (float) (kBins - 1) / (s_max - s_min);
    for (int i = threadIdx.x; i < total_mid; i += blockDim.x) {
        int bin = (int) ((scores[i] - s_min) * inv_span);
        bin = max(0, min(kBins - 1, bin));
        atomicAdd(&hist[bin], 1);
    }
    __syncthreads();

    // 3. Find threshold bin from top down so >= topk blocks pass (cap at kSparseMaxSelected - anchors - recent).
    if (threadIdx.x == 0) {
        int acc = 0;
        int tbin = 0;
        for (int b = kBins - 1; b >= 0; --b) {
            acc += hist[b];
            tbin = b;
            if (acc >= topk) break;
        }
        s_thresh = s_min + (float) tbin / inv_span;
    }
    __syncthreads();

    // 4. Compact in ascending block order (single thread for guaranteed sort and tiny size ~160 blocks!).
    if (threadIdx.x == 0) {
        int out = 0;
        const int max_out = kSparseMaxSelected;
        for (int b = 0; b < anchors && b < n_blocks && out < max_out; ++b)
            sel_blocks[out++] = b;
        const int mid_cap = min(topk, max_out - out - recent);
        int taken = 0;
        const float th = s_thresh;
        // Pass 1: strictly above threshold first (avoids ties drowning the cap).
        for (int m = 0; m < total_mid && taken < mid_cap; ++m) {
            if (scores[m] > th) {
                sel_blocks[out++] = mid_lo + m;
                ++taken;
            }
        }
        // Pass 2: equal to threshold if room remains (merge-sort isn't needed for attention accuracy; softmax is invariant).
        for (int m = 0; m < total_mid && taken < mid_cap; ++m) {
            if (scores[m] == th) {
                sel_blocks[out++] = mid_lo + m;
                ++taken;
            }
        }
        for (int b = mid_hi; b < n_blocks && out < max_out; ++b)
            sel_blocks[out++] = b;
        *sel_count = out;
    }
}

}  // namespace

void quest_update_prefill(const SegKv& kv, KvType kv_type, LayerShape sh, int64_t pos0, int rows,
                          void* k_min, void* k_max, int64_t max_blocks, void* stream) {
    if (rows <= 0 || !k_min || !k_max) return;
    const int64_t b0 = pos0 / kSparseBlock;
    const int64_t b1 = (pos0 + rows - 1) / kSparseBlock;
    if (b0 >= max_blocks) return;
    const int64_t nb = std::min(b1, max_blocks - 1) - b0 + 1;
    const KvType kt = k_kv(kv_type);
    quest_update_prefill_kernel<<<dim3((unsigned) nb, (unsigned) sh.n_kv), HD, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(kv.k), kv.cs, kt, sh.n_kv, kv.cap, pos0, rows, b0, max_blocks,
        static_cast<__half*>(k_min), static_cast<__half*>(k_max));
    check_err("quest_update_prefill");
}

void quest_update_decode(const SegKv& kv, KvType kv_type, LayerShape sh, const int32_t* pos_dev, const int32_t* tree, int rows,
                         void* k_min, void* k_max, int64_t max_blocks, void* stream) {
    if (rows <= 0 || !k_min || !k_max || !pos_dev) return;
    const KvType kt = k_kv(kv_type);
    quest_update_decode_kernel<<<dim3(1, (unsigned) sh.n_kv), HD, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(kv.k), kv.cs, kt, sh.n_kv, kv.cap, pos_dev, tree, rows, max_blocks,
        static_cast<__half*>(k_min), static_cast<__half*>(k_max));
    check_err("quest_update_decode");
}

void quest_select_blocks(const float* q, int rows, const int32_t* pos_dev, LayerShape sh,
                         const void* k_min, const void* k_max, int64_t max_blocks,
                         const QuestConfig& cfg, float* scores, int32_t* sel_blocks, int32_t* sel_count, void* stream) {
    if (!cfg.enabled || rows <= 0 || !k_min || !k_max || !scores || !sel_blocks || !sel_count) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int sgf_cap = cfg.sgf_enabled ? cfg.sgf_slots : 0;
    quest_score_kernel<<<32, 256, 0, st>>>(
        q, rows, pos_dev, sh.n_head, sh.n_kv, max_blocks,
        static_cast<const __half*>(k_min), static_cast<const __half*>(k_max),
        cfg.topk, cfg.anchors, cfg.recent, cfg.min_blocks, scores, sel_count, sgf_cap);
    quest_topk_kernel<<<1, 256, 0, st>>>(
        pos_dev, rows, max_blocks, scores, cfg.topk, cfg.anchors, cfg.recent, cfg.min_blocks, sel_blocks, sel_count, sgf_cap);
    check_err("quest_select_blocks");
}

// Sparse host -> VRAM staging: copies only the selected 64-token blocks contiguously into dst[0..n_sel*64-1].
// If *sel_count == 0 (dense fallback), copies [0..max_cells-1].
__global__ void __launch_bounds__(256) stage_host_kv_sparse_kernel(
    const uint8_t* __restrict__ k_src, const uint8_t* __restrict__ v_src,
    uint8_t* __restrict__ k_dst, uint8_t* __restrict__ v_dst,
    int64_t k_cb, int64_t v_cb, int64_t max_cells,
    const int32_t* __restrict__ pos_dev, int rows,
    const int32_t* __restrict__ sel_blocks, const int32_t* __restrict__ sel_count) {
    const bool is_v = blockIdx.y != 0;
    const uint4* src = reinterpret_cast<const uint4*>(is_v ? v_src : k_src);
    uint4* dst = reinterpret_cast<uint4*>(is_v ? v_dst : k_dst);
    const size_t epc = (size_t) ((is_v ? v_cb : k_cb) / 16);
    const int n_sel = sel_count ? *sel_count : 0;
    if (n_sel <= 0) {
        int64_t last = 0;
        if (pos_dev && rows > 0) {
            last = (int64_t) pos_dev[0];
            for (int r = 1; r < rows; ++r) last = max(last, (int64_t) pos_dev[r]);
        }
        const int64_t c1 = min(max_cells, last + 1);
        if (c1 <= 0) return;
        const size_t n4 = (size_t) c1 * epc;
        const size_t stride = (size_t) gridDim.x * blockDim.x;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride)
            dst[i] = __ldg(src + i);
        return;
    }
    const size_t epb = (size_t) kSparseBlock * epc;
    for (int bi = (int) blockIdx.x; bi < n_sel; bi += (int) gridDim.x) {
        const int64_t b = (int64_t) sel_blocks[bi];
        const int64_t cell0 = b * kSparseBlock;
        const int64_t cells = min((int64_t) kSparseBlock, max_cells - cell0);
        if (cells <= 0) continue;
        const size_t cnt = (size_t) cells * epc;
        const uint4* sptr = src + (size_t) cell0 * epc;
        uint4* dptr = dst + (size_t) bi * epb;
        for (size_t i = (size_t) threadIdx.x; i < cnt; i += (size_t) blockDim.x)
            dptr[i] = __ldg(sptr + i);
    }
}

void stage_host_kv_sparse(const void* k_src, const void* v_src, void* k_dst, void* v_dst,
                          int64_t k_cb, int64_t v_cb, int64_t max_cells,
                          const int32_t* pos_dev, int rows,
                          const int32_t* sel_blocks, const int32_t* sel_count, void* stream) {
    if (!k_src || !v_src || !k_dst || !v_dst || k_cb <= 0 || v_cb <= 0) return;
    stage_host_kv_sparse_kernel<<<dim3(128, 2), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(k_src), static_cast<const uint8_t*>(v_src),
        static_cast<uint8_t*>(k_dst), static_cast<uint8_t*>(v_dst),
        k_cb, v_cb, max_cells, pos_dev, rows, sel_blocks, sel_count);
    check_err("stage_host_kv_sparse");
}

}  // namespace basalt::models::museglimmer
