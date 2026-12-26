// src/models/museglimmer/kernels/sgf_cache.cu - SGF CLOCK resident VRAM block pool with Anchor Pinning
// for Muse Glimmer's 13 global attention layers (CUDA-graph-safe, zero host sync per step).
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

void check_err(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

__global__ void sgf_reset_kernel(int32_t* slot_block, int32_t* block_slot, uint8_t* slot_ref,
                                 uint32_t* slot_stamp, uint32_t* ctl, int n_slots, int max_blocks) {
    for (int i = threadIdx.x; i < n_slots; i += blockDim.x) {
        slot_block[i] = -1;
        slot_ref[i] = 0;
        slot_stamp[i] = 0;
    }
    for (int i = threadIdx.x; i < max_blocks; i += blockDim.x) {
        block_slot[i] = -1;
    }
    if (threadIdx.x < 8) ctl[threadIdx.x] = 0;
}

__global__ void sgf_invalidate_kernel(int32_t* slot_block, int32_t* block_slot, uint8_t* slot_ref,
                                      uint32_t* slot_stamp, int b0, int b1, int max_blocks) {
    const int hi = min(b1, max_blocks - 1);
    for (int b = b0 + threadIdx.x; b <= hi; b += blockDim.x) {
        const int s = block_slot[b];
        if (s >= 0) {
            slot_block[s] = -1;
            slot_ref[s] = 0;
            slot_stamp[s] = 0;
            block_slot[b] = -1;
        }
    }
}

// Single-CTA CLOCK resolver with SGF Anchor Pinning.
// ctl layout: [0]=epoch, [1]=hand, [2]=n_fetch, [3]=hits, [4]=misses, [5]=tail_refreshes.
__global__ void __launch_bounds__(256) sgf_resolve_kernel(
    const int32_t* __restrict__ sel_blocks, const int32_t* __restrict__ sel_count,
    const int32_t* __restrict__ pos_dev, const int32_t* __restrict__ tree, int rows,
    int n_slots, int max_blocks, int anchors, int protect_min,
    int32_t* __restrict__ slot_block, int32_t* __restrict__ block_slot,
    uint8_t* __restrict__ slot_ref, uint32_t* __restrict__ slot_stamp,
    int32_t* __restrict__ sel_slots, int32_t* __restrict__ miss_b, int32_t* __restrict__ miss_s,
    uint32_t* __restrict__ ctl) {
    const int n_sel = sel_count ? *sel_count : 0;
    if (n_sel <= 0) {
        if (threadIdx.x == 0) ctl[2] = 0;
        return;
    }

    __shared__ uint32_t s_epoch;
    __shared__ int s_tail_b0, s_tail_b1;
    if (threadIdx.x == 0) {
        uint32_t ep = ctl[0] + 1u;
        if (ep == 0u) {
            for (int i = 0; i < n_slots; ++i) slot_stamp[i] = 0u;
            ep = 1u;
        }
        ctl[0] = ep;
        s_epoch = ep;

        int min_p = pos_dev[0], max_p = pos_dev[0];
        for (int r = 1; r < rows; ++r) {
            const int p = pos_dev[r];
            if (p < min_p) min_p = p;
            if (p > max_p) max_p = p;
        }
        if (tree && tree[0] < min_p) min_p = tree[0];
        s_tail_b0 = max(0, min_p / kSparseBlock);
        s_tail_b1 = min(max_blocks - 1, max_p / kSparseBlock);
    }
    __syncthreads();

    const uint32_t ep = s_epoch;
    // Pass 1: mark hits in parallel so CLOCK eviction never picks a slot needed by this step.
    for (int i = threadIdx.x; i < n_sel; i += blockDim.x) {
        const int b = sel_blocks[i];
        int s = (b >= 0 && b < max_blocks) ? block_slot[b] : -1;
        if (s >= 0 && s < n_slots) {
            slot_stamp[s] = ep;
            slot_ref[s] = 1;
            sel_slots[i] = s;
        } else {
            sel_slots[i] = -1;
        }
    }
    __syncthreads();

    // Pass 2: thread 0 assigns CLOCK victims for misses and queues active tail refreshes.
    if (threadIdx.x == 0) {
        const int tb0 = s_tail_b0, tb1 = s_tail_b1;
        const bool pin_anchors = n_slots > protect_min;
        int hand = (int) (ctl[1] % (uint32_t) n_slots);
        int n_fetch = 0;
        uint32_t hits = 0, misses = 0, refreshes = 0;

        for (int i = 0; i < n_sel; ++i) {
            const int b = sel_blocks[i];
            if (b < 0 || b >= max_blocks) continue;
            int s = sel_slots[i];
            if (s >= 0) {
                if (b >= tb0 && b <= tb1) {
                    miss_b[n_fetch] = b;
                    miss_s[n_fetch] = s;
                    ++n_fetch;
                    ++refreshes;
                } else {
                    ++hits;
                }
                continue;
            }
            // Genuine miss: find victim via CLOCK hand with SGF Anchor Pinning.
            int victim = -1;
            for (int scanned = 0; scanned < 3 * n_slots; ++scanned) {
                const int j = hand;
                hand = (hand + 1 == n_slots) ? 0 : (hand + 1);
                if (slot_stamp[j] == ep) continue;
                const int cur_b = slot_block[j];
                if (pin_anchors && cur_b >= 0 && cur_b < anchors) continue;
                if (cur_b >= 0 && slot_ref[j] != 0) {
                    slot_ref[j] = 0;
                    continue;
                }
                victim = j;
                break;
            }
            if (victim < 0) {
                // Fallback without anchor pinning if pool is completely saturated by current window.
                for (int scanned = 0; scanned < n_slots; ++scanned) {
                    const int j = hand;
                    hand = (hand + 1 == n_slots) ? 0 : (hand + 1);
                    if (slot_stamp[j] == ep) continue;
                    victim = j;
                    break;
                }
            }
            if (victim < 0) continue;
            const int old_b = slot_block[victim];
            if (old_b >= 0 && old_b < max_blocks) block_slot[old_b] = -1;
            slot_block[victim] = b;
            block_slot[b] = victim;
            slot_stamp[victim] = ep;
            slot_ref[victim] = 1;
            sel_slots[i] = victim;
            miss_b[n_fetch] = b;
            miss_s[n_fetch] = victim;
            ++n_fetch;
            ++misses;
        }
        ctl[1] = (uint32_t) hand;
        ctl[2] = (uint32_t) n_fetch;
        ctl[3] += hits;
        ctl[4] += misses;
        ctl[5] += refreshes;
    }
}

// Parallel coalesced host -> VRAM fetch strictly for miss_b/miss_s[0..ctl[2]-1].
// Clamps copy length to max_r pos_dev[r] + 1 so unmapped host VMM tail pages are never touched.
__global__ void __launch_bounds__(256) sgf_fetch_kernel(
    const uint8_t* __restrict__ k_src, const uint8_t* __restrict__ v_src,
    uint8_t* __restrict__ res_k, uint8_t* __restrict__ res_v,
    int64_t k_cb, int64_t v_cb,
    const int32_t* __restrict__ pos_dev, int rows, int64_t ctx_cap,
    const int32_t* __restrict__ sel_count,
    const int32_t* __restrict__ miss_b, const int32_t* __restrict__ miss_s,
    const uint32_t* __restrict__ ctl) {
    const int n_sel = sel_count ? *sel_count : 0;
    if (n_sel <= 0) return;
    const int n_fetch = (int) ctl[2];
    if (n_fetch <= 0) return;

    int64_t max_pos = (int64_t) pos_dev[0];
    for (int r = 1; r < rows; ++r) max_pos = max(max_pos, (int64_t) pos_dev[r]);
    const int64_t max_cells = min(ctx_cap, max_pos + 1);

    const bool is_v = blockIdx.y != 0;
    const uint4* src = reinterpret_cast<const uint4*>(is_v ? v_src : k_src);
    uint4* dst = reinterpret_cast<uint4*>(is_v ? res_v : res_k);
    const size_t epc = (size_t) ((is_v ? v_cb : k_cb) / 16);
    const size_t epb = (size_t) kSparseBlock * epc;

    for (int fi = (int) blockIdx.x; fi < n_fetch; fi += (int) gridDim.x) {
        const int64_t b = (int64_t) miss_b[fi];
        const int64_t s = (int64_t) miss_s[fi];
        const int64_t cell0 = b * kSparseBlock;
        const int64_t cells = min((int64_t) kSparseBlock, max_cells - cell0);
        if (cells <= 0) continue;
        const size_t cnt = (size_t) cells * epc;
        const uint4* sptr = src + (size_t) cell0 * epc;
        uint4* dptr = dst + (size_t) s * epb;
        for (size_t i = (size_t) threadIdx.x; i < cnt; i += (size_t) blockDim.x)
            dptr[i] = __ldg(sptr + i);
    }
}

}  // namespace

void sgf_reset(const SgfLayer& st, int max_blocks, void* stream) {
    if (!st.slot_block || !st.block_slot || !st.ctl) return;
    sgf_reset_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        st.slot_block, st.block_slot, st.slot_ref, st.slot_stamp, st.ctl, st.n_slots, max_blocks);
    check_err("sgf_reset");
}

void sgf_invalidate_range(const SgfLayer& st, int b0, int b1, int max_blocks, void* stream) {
    if (!st.slot_block || !st.block_slot || b0 > b1 || b0 >= max_blocks) return;
    b0 = b0 < 0 ? 0 : b0;
    sgf_invalidate_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        st.slot_block, st.block_slot, st.slot_ref, st.slot_stamp, b0, b1, max_blocks);
    check_err("sgf_invalidate");
}

void sgf_resolve_and_fetch(const SgfLayer& st, const void* k_src, const void* v_src,
                           int64_t k_cb, int64_t v_cb, int64_t ctx_cap,
                           const int32_t* pos_dev, const int32_t* tree, int rows,
                           int max_blocks, const QuestConfig& cfg,
                           const int32_t* sel_blocks, const int32_t* sel_count, void* stream) {
    if (!st.res_k || !st.res_v || !sel_blocks || !sel_count) return;
    cudaStream_t cu = (cudaStream_t) stream;
    const int protect_min = cfg.anchors + cfg.topk + cfg.recent + 32;
    sgf_resolve_kernel<<<1, 256, 0, cu>>>(
        sel_blocks, sel_count, pos_dev, tree, rows, st.n_slots, max_blocks, cfg.anchors, protect_min,
        st.slot_block, st.block_slot, st.slot_ref, st.slot_stamp, st.sel_slots, st.miss_b, st.miss_s, st.ctl);
    if (k_src && v_src) {
        sgf_fetch_kernel<<<dim3(64, 2), 256, 0, cu>>>(
            static_cast<const uint8_t*>(k_src), static_cast<const uint8_t*>(v_src),
            static_cast<uint8_t*>(st.res_k), static_cast<uint8_t*>(st.res_v),
            k_cb, v_cb, pos_dev, rows, ctx_cap, sel_count, st.miss_b, st.miss_s, st.ctl);
    }
    check_err("sgf_resolve_and_fetch");
}

void sgf_print_stats(const SgfLayer& st, int layer, void* stream) {
    if (!st.ctl) return;
    uint32_t h[6] = {};
    if (cudaMemcpyAsync(h, st.ctl, sizeof(h), cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess) return;
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return;
    const uint64_t tot = (uint64_t) h[3] + (uint64_t) h[4];
    if (tot == 0) return;
    const double hit_pct = 100.0 * (double) h[3] / (double) tot;
    std::fprintf(stderr, "[sgf] L%02d slots=%d steps=%u hits=%u misses=%u (hit=%.2f%%) tail_refresh=%u\n",
                 layer, st.n_slots, h[0], h[3], h[4], hit_pct, h[5]);
}

}  // namespace basalt::models::museglimmer
