// src/models/museglimmer/kernels/sgf_disk.cpp - O_DIRECT NVMe backing implementation for Muse Glimmer SGF.
#include "models/museglimmer/kernels/sgf_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kAlign = 4096;
constexpr int kIoBatch = 128;

uint64_t round_up_4k(uint64_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

}  // namespace

const std::string& muse_kv_disk_dir() {
    static const std::string dir = []() {
        const char* v = std::getenv("BASALT_MUSE_KV_DISK");
        return v && v[0] ? std::string(v) : std::string();
    }();
    return dir;
}

bool muse_extend_ctx_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("BASALT_MUSE_EXTEND_CTX");
        return v && std::atoi(v) != 0;
    }();
    return en;
}

MuseKvDisk::~MuseKvDisk() {
    if (enabled_ && quest_config().sgf_stats) print_stats();
    for (auto* f : files_) {
        if (f) {
            f->close();
            delete f;
        }
    }
    files_.clear();
    if (tmp_k_) cudaFree(tmp_k_);
    if (tmp_v_) cudaFree(tmp_v_);
    if (bounce_) platform::DirectFile::free_aligned(bounce_);
    if (pack_k_) cudaFreeHost(pack_k_);
    if (pack_v_) cudaFreeHost(pack_v_);
    if (h_ctl_) cudaFreeHost(h_ctl_);
    if (h_miss_b_) cudaFreeHost(h_miss_b_);
    if (h_miss_s_) cudaFreeHost(h_miss_s_);
    if (h_pos_) cudaFreeHost(h_pos_);
    if (h_sel_) cudaFreeHost(h_sel_);
}

bool MuseKvDisk::init(const std::string& dir, const std::vector<bool>& is_swa, KvType kv, int n_kv, int hd,
                      int64_t max_context, int sgf_slots, std::string& err) {
    if (dir.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "BASALT_MUSE_KV_DISK: cannot create directory " + dir + ": " + ec.message();
        return false;
    }
    k_cb_ = kv_k_cell_bytes(kv, n_kv, hd);
    v_cb_ = kv_v_cell_bytes(kv, n_kv, hd);
    k_blk_ = (uint64_t) kSparseBlock * (uint64_t) k_cb_;
    v_blk_ = (uint64_t) kSparseBlock * (uint64_t) v_cb_;
    blk_stride_ = round_up_4k(k_blk_ + v_blk_);
    max_blocks_ = (max_context + kSparseBlock - 1) / kSparseBlock;
    tmp_cap_ = 2048;

    const int max_batch_blks = std::max(sgf_slots, kIoBatch);
    bounce_bytes_ = (size_t) std::max<int>(max_batch_blks, 32) * (size_t) blk_stride_;
    bounce_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(bounce_bytes_));
    if (!bounce_) {
        err = "BASALT_MUSE_KV_DISK: cannot allocate aligned bounce buffer";
        return false;
    }
    std::memset(bounce_, 0, bounce_bytes_);
    zero_blk_.assign((size_t) blk_stride_, 0);

    pack_k_bytes_ = (size_t) std::max<int>(max_batch_blks, 32) * (size_t) k_blk_;
    pack_v_bytes_ = (size_t) std::max<int>(max_batch_blks, 32) * (size_t) v_blk_;
    if (cudaMallocHost(&pack_k_, pack_k_bytes_) != cudaSuccess ||
        cudaMallocHost(&pack_v_, pack_v_bytes_) != cudaSuccess ||
        cudaMallocHost(&h_ctl_, 8 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_miss_b_, (size_t) kSparseMaxSelected * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_miss_s_, (size_t) kSparseMaxSelected * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_pos_, 64 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_sel_, (size_t) kSparseMaxSelected * sizeof(int32_t)) != cudaSuccess) {
        err = "BASALT_MUSE_KV_DISK: cannot allocate pinned host buffers";
        return false;
    }
    if (cudaMalloc(&tmp_k_, (size_t) tmp_cap_ * (size_t) k_cb_) != cudaSuccess ||
        cudaMalloc(&tmp_v_, (size_t) tmp_cap_ * (size_t) v_cb_) != cudaSuccess) {
        err = "BASALT_MUSE_KV_DISK: cannot allocate device temp chunk buffer";
        return false;
    }
    cudaMemset(tmp_k_, 0, (size_t) tmp_cap_ * (size_t) k_cb_);
    cudaMemset(tmp_v_, 0, (size_t) tmp_cap_ * (size_t) v_cb_);

    files_.assign(is_swa.size(), nullptr);
    file_blocks_.assign(is_swa.size(), 0);
    const unsigned long pid = (unsigned long) ::getpid();
    for (size_t l = 0; l < is_swa.size(); ++l) {
        if (is_swa[l]) continue;
        const std::string path = dir + "/muse_sgf_p" + std::to_string(pid) + "_L" + std::to_string(l) + ".kv";
        auto* f = new platform::DirectFile();
        if (!f->create_rw_exclusive(path, err, /*workers=*/8)) {
            delete f;
            return false;
        }
        // Unlink immediately so even SIGKILL leaves zero orphan scratch files on NVMe.
        std::filesystem::remove(path, ec);
        files_[l] = f;
    }
    enabled_ = true;
    std::fprintf(stderr, "[sgf-disk] enabled dir=%s kv=%s blk_stride=%lluB bounce=%.1fMiB tmp_vram=%.2fMiB\n",
                 dir.c_str(), kv_name(kv), (unsigned long long) blk_stride_,
                 (double) bounce_bytes_ / (1024.0 * 1024.0),
                 (double) (tmp_cap_ * (k_cb_ + v_cb_)) / (1024.0 * 1024.0));
    return true;
}

void MuseKvDisk::reset_all() {
    if (!enabled_) return;
    std::string err;
    for (size_t l = 0; l < files_.size(); ++l) {
        if (!files_[l]) continue;
        files_[l]->truncate(0, err);
        file_blocks_[l] = 0;
    }
}

bool MuseKvDisk::read_block_raw(int l, int64_t b, uint8_t* dst, std::string& err) {
    if (b < 0 || (uint64_t) b >= file_blocks_[l]) {
        std::memset(dst, 0, (size_t) blk_stride_);
        return true;
    }
    if (!files_[l]->read_all((uint64_t) b * blk_stride_, dst, blk_stride_, err)) return false;
    ++stat_reads_;
    stat_read_bytes_ += blk_stride_;
    return true;
}

bool MuseKvDisk::write_block_raw(int l, int64_t b, const uint8_t* src, std::string& err) {
    if (!files_[l]->write_all((uint64_t) b * blk_stride_, src, blk_stride_, err)) return false;
    if ((uint64_t) (b + 1) > file_blocks_[l]) file_blocks_[l] = (uint64_t) (b + 1);
    ++stat_writes_;
    stat_write_bytes_ += blk_stride_;
    return true;
}

bool MuseKvDisk::flush_prefill_chunk(int l, int64_t pos0, int rows, void* stream, std::string& err) {
    if (!enabled_ || !files_[(size_t) l] || rows <= 0) return true;
    cudaStream_t st = (cudaStream_t) stream;
    const int64_t cell0 = pos0 % tmp_cap_;
    if (cell0 + rows > tmp_cap_) {
        err = "MuseKvDisk::flush_prefill_chunk: chunk straddles tmp_cap_";
        return false;
    }
    const size_t k_bytes = (size_t) rows * (size_t) k_cb_;
    const size_t v_bytes = (size_t) rows * (size_t) v_cb_;
    if (cudaMemcpyAsync(pack_k_, static_cast<const uint8_t*>(tmp_k_) + (size_t) cell0 * (size_t) k_cb_,
                        k_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(pack_v_, static_cast<const uint8_t*>(tmp_v_) + (size_t) cell0 * (size_t) v_cb_,
                        v_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        err = "MuseKvDisk::flush_prefill_chunk: D2H copy failed";
        return false;
    }

    const int64_t b0 = pos0 / kSparseBlock;
    const int64_t b1 = (pos0 + rows - 1) / kSparseBlock;
    const int64_t nb = b1 - b0 + 1;
    if ((size_t) nb * (size_t) blk_stride_ > bounce_bytes_) {
        err = "MuseKvDisk::flush_prefill_chunk: nb exceeds bounce buffer";
        return false;
    }
    for (int64_t i = 0; i < nb; ++i) {
        const int64_t b = b0 + i;
        uint8_t* slot = bounce_ + (size_t) i * (size_t) blk_stride_;
        const int64_t p_lo = std::max(pos0, b * kSparseBlock);
        const int64_t p_hi = std::min(pos0 + rows, (b + 1) * kSparseBlock);
        const bool partial = (p_lo > b * kSparseBlock) || (p_hi < (b + 1) * kSparseBlock);
        if (partial && (uint64_t) b < file_blocks_[(size_t) l]) {
            if (!read_block_raw(l, b, slot, err)) return false;
        } else {
            std::memset(slot, 0, (size_t) blk_stride_);
        }
        const int64_t off_in_blk = p_lo - b * kSparseBlock;
        const int64_t cnt = p_hi - p_lo;
        const int64_t src_off = p_lo - pos0;
        std::memcpy(slot + (size_t) off_in_blk * (size_t) k_cb_,
                    pack_k_ + (size_t) src_off * (size_t) k_cb_,
                    (size_t) cnt * (size_t) k_cb_);
        std::memcpy(slot + k_blk_ + (size_t) off_in_blk * (size_t) v_cb_,
                    pack_v_ + (size_t) src_off * (size_t) v_cb_,
                    (size_t) cnt * (size_t) v_cb_);
    }
    const uint64_t total_len = (uint64_t) nb * blk_stride_;
    if (!files_[(size_t) l]->write_all((uint64_t) b0 * blk_stride_, bounce_, total_len, err)) return false;
    if ((uint64_t) (b1 + 1) > file_blocks_[(size_t) l]) file_blocks_[(size_t) l] = (uint64_t) (b1 + 1);
    stat_writes_ += (uint64_t) nb;
    stat_write_bytes_ += total_len;
    return true;
}

bool MuseKvDisk::flush_range(int l, int64_t w0, int len, void* stream, std::string& err) {
    if (!enabled_ || !files_[(size_t) l] || len <= 0) return true;
    const int64_t cell0 = w0 % tmp_cap_;
    if (cell0 + len <= tmp_cap_) {
        return flush_prefill_chunk(l, w0, len, stream, err);
    }
    const int first = (int) (tmp_cap_ - cell0);
    return flush_prefill_chunk(l, w0, first, stream, err) &&
           flush_prefill_chunk(l, w0 + first, len - first, stream, err);
}

bool MuseKvDisk::read_blocks_to_device(int l, const int32_t* block_ids, int count,
                                       void* dst_k, void* dst_v, void* stream, std::string& err) {
    if (!enabled_ || count <= 0) return true;
    platform::DirectFile* f = files_[(size_t) l];
    cudaStream_t st = (cudaStream_t) stream;
    const int max_b = (int) std::min<size_t>(bounce_bytes_ / (size_t) blk_stride_, pack_k_bytes_ / (size_t) k_blk_);
    int done = 0;
    while (done < count) {
        const int batch = std::min(max_b, count - done);
        std::vector<platform::ReadRequest> reqs;
        reqs.reserve((size_t) batch);
        for (int i = 0; i < batch; ++i) {
            const int64_t b = (int64_t) block_ids[done + i];
            uint8_t* buf = bounce_ + (size_t) i * (size_t) blk_stride_;
            if (b >= 0 && (uint64_t) b < file_blocks_[(size_t) l]) {
                reqs.push_back({(uint64_t) b * blk_stride_, buf, (uint32_t) blk_stride_, (uint64_t) i});
            } else {
                std::memset(buf, 0, (size_t) blk_stride_);
            }
        }
        if (!reqs.empty()) {
            const size_t accepted = f->submit_batch(reqs.data(), reqs.size(), err);
            if (accepted != reqs.size()) return false;
            size_t got = 0;
            platform::Completion c[64];
            while (got < accepted) {
                const int n = f->wait(c, 64, -1);
                for (int k = 0; k < n; ++k) {
                    if (!c[k].ok) {
                        err = "MuseKvDisk read failed: " + platform::os_error_text(c[k].os_error);
                        return false;
                    }
                    ++got;
                }
            }
            stat_reads_ += (uint64_t) accepted;
            stat_read_bytes_ += (uint64_t) accepted * blk_stride_;
        }
        for (int i = 0; i < batch; ++i) {
            const uint8_t* buf = bounce_ + (size_t) i * (size_t) blk_stride_;
            std::memcpy(pack_k_ + (size_t) i * (size_t) k_blk_, buf, (size_t) k_blk_);
            std::memcpy(pack_v_ + (size_t) i * (size_t) v_blk_, buf + k_blk_, (size_t) v_blk_);
        }
        if (cudaMemcpyAsync(static_cast<uint8_t*>(dst_k) + (size_t) done * (size_t) k_blk_,
                            pack_k_, (size_t) batch * (size_t) k_blk_, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(static_cast<uint8_t*>(dst_v) + (size_t) done * (size_t) v_blk_,
                            pack_v_, (size_t) batch * (size_t) v_blk_, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            err = "MuseKvDisk::read_blocks_to_device: H2D copy failed";
            return false;
        }
        done += batch;
    }
    return true;
}

bool MuseKvDisk::read_prefix_to_device(int l, int64_t cells, void* dst_k, void* dst_v, void* stream, std::string& err) {
    if (!enabled_ || cells <= 0) return true;
    const int nb = (int) ((cells + kSparseBlock - 1) / kSparseBlock);
    std::vector<int32_t> ids((size_t) nb);
    for (int i = 0; i < nb; ++i) ids[(size_t) i] = i;
    return read_blocks_to_device(l, ids.data(), nb, dst_k, dst_v, stream, err);
}

bool MuseKvDisk::decode_sync_fetch_and_commit(int l, const SgfLayer& sl, const int32_t* pos_dev, int rows,
                                              void* stream, std::string& err) {
    if (!enabled_ || !files_[(size_t) l]) return true;
    cudaStream_t st = (cudaStream_t) stream;
    if (cudaMemcpyAsync(h_ctl_, sl.ctl, 6 * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_pos_, pos_dev, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        err = "MuseKvDisk::decode: ctl/pos D2H failed";
        return false;
    }
    const int n_fetch = std::max(0, std::min(kSparseMaxSelected, h_ctl_[2]));
    if (n_fetch > 0) {
        if (cudaMemcpyAsync(h_miss_b_, sl.miss_b, (size_t) n_fetch * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_miss_s_, sl.miss_s, (size_t) n_fetch * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            err = "MuseKvDisk::decode: miss list D2H failed";
            return false;
        }
    }

    // 1. Persist newly generated tokens from tmp_k/v into layer's DirectFile before reading misses/tail.
    int64_t min_p = h_pos_[0], max_p = h_pos_[0];
    for (int r = 1; r < rows; ++r) {
        min_p = std::min<int64_t>(min_p, h_pos_[r]);
        max_p = std::max<int64_t>(max_p, h_pos_[r]);
    }
    if (!flush_range(l, min_p, (int) (max_p - min_p + 1), st, err)) return false;

    if (n_fetch == 0) return true;

    // 2. Parallel O_DIRECT reads for all missing + active tail blocks into aligned bounce buffer.
    platform::DirectFile* f = files_[(size_t) l];
    const int max_b = (int) std::min<size_t>(bounce_bytes_ / (size_t) blk_stride_, pack_k_bytes_ / (size_t) k_blk_);
    int done = 0;
    while (done < n_fetch) {
        const int batch = std::min(max_b, n_fetch - done);
        std::vector<platform::ReadRequest> reqs;
        reqs.reserve((size_t) batch);
        for (int i = 0; i < batch; ++i) {
            const int64_t b = (int64_t) h_miss_b_[done + i];
            uint8_t* buf = bounce_ + (size_t) i * (size_t) blk_stride_;
            if (b >= 0 && (uint64_t) b < file_blocks_[(size_t) l]) {
                reqs.push_back({(uint64_t) b * blk_stride_, buf, (uint32_t) blk_stride_, (uint64_t) i});
            } else {
                std::memset(buf, 0, (size_t) blk_stride_);
            }
        }
        if (!reqs.empty()) {
            const size_t accepted = f->submit_batch(reqs.data(), reqs.size(), err);
            if (accepted != reqs.size()) return false;
            size_t got = 0;
            platform::Completion c[64];
            while (got < accepted) {
                const int n = f->wait(c, 64, -1);
                for (int k = 0; k < n; ++k) {
                    if (!c[k].ok) {
                        err = "MuseKvDisk decode read failed: " + platform::os_error_text(c[k].os_error);
                        return false;
                    }
                    ++got;
                }
            }
            stat_reads_ += (uint64_t) accepted;
            stat_read_bytes_ += (uint64_t) accepted * blk_stride_;
        }
        for (int i = 0; i < batch; ++i) {
            const int64_t s = (int64_t) h_miss_s_[done + i];
            const uint8_t* buf = bounce_ + (size_t) i * (size_t) blk_stride_;
            if (cudaMemcpyAsync(static_cast<uint8_t*>(sl.res_k) + (size_t) s * (size_t) k_blk_,
                                buf, (size_t) k_blk_, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(static_cast<uint8_t*>(sl.res_v) + (size_t) s * (size_t) v_blk_,
                                buf + k_blk_, (size_t) v_blk_, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "MuseKvDisk::decode: slot H2D failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            err = "MuseKvDisk::decode: slot H2D sync failed";
            return false;
        }
        done += batch;
    }
    return true;
}

void MuseKvDisk::print_stats() const {
    std::fprintf(stderr, "[sgf-disk] reads=%llu (%.1f MiB) writes=%llu (%.1f MiB)\n",
                 (unsigned long long) stat_reads_, (double) stat_read_bytes_ / (1024.0 * 1024.0),
                 (unsigned long long) stat_writes_, (double) stat_write_bytes_ / (1024.0 * 1024.0));
}

}  // namespace basalt::models::museglimmer
