// src/models/museglimmer/kernels/sgf_disk.hpp - O_DIRECT NVMe backing for Muse Glimmer SGF global KV blocks.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// Shared O_DIRECT NVMe backing across Muse Glimmer's 13 global attention layers.
/// Each global layer has one unlinked sparse DirectFile storing 4 KiB-aligned 64-token [K|V] blocks.
/// Host RAM holds only one shared aligned bounce buffer (~20 MiB total across all 13 layers).
class MuseKvDisk {
public:
    ~MuseKvDisk();
    bool init(const std::string& dir, const std::vector<bool>& is_swa, KvType kv, int n_kv, int hd,
              int64_t max_context, int sgf_slots, std::string& err);
    bool enabled() const { return enabled_; }
    int64_t k_cell_bytes() const { return k_cb_; }
    int64_t v_cell_bytes() const { return v_cb_; }
    uint64_t block_stride() const { return blk_stride_; }
    void* tmp_k() const { return tmp_k_; }
    void* tmp_v() const { return tmp_v_; }
    int64_t tmp_cap() const { return tmp_cap_; }
    size_t host_bounce_bytes() const { return bounce_bytes_; }

    /// Reset all layer files (truncate to 0) at start of a new conversation (pos == 0).
    void reset_all();

    /// Persist a prefill chunk [pos0, pos0 + rows) from device tmp_k/v (at cell p % tmp_cap_) into layer `l`'s DirectFile.
    bool flush_prefill_chunk(int l, int64_t pos0, int rows, void* stream, std::string& err);

    /// Read blocks `block_ids[0..count-1]` from layer `l`'s DirectFile into device `dst_k`/`dst_v` contiguously.
    /// When `dst_k`/`dst_v` are laid out as `[count][64]`, unpacks each 64-token [K|V] block cleanly.
    bool read_blocks_to_device(int l, const int32_t* block_ids, int count,
                               void* dst_k, void* dst_v, void* stream, std::string& err);

    /// Read `[0..cells)` contiguously from layer `l`'s DirectFile into device `dst_k`/`dst_v` (exact dense prefill).
    bool read_prefix_to_device(int l, int64_t cells, void* dst_k, void* dst_v, void* stream, std::string& err);

    /// Decode step helper: after `sgf_resolve` on GPU, reads missing blocks from DirectFile into `sl.res_k`/`sl.res_v`,
    /// then copies newly generated tokens from `tmp_k/v` into both `sl.res_k`/`sl.res_v` and layer `l`'s DirectFile.
    bool decode_sync_fetch_and_commit(int l, const SgfLayer& sl, const int32_t* pos_dev, int rows,
                                      void* stream, std::string& err);

    /// Flush kept tree-compacted rows [w0, w0 + len) from `tmp_k/v` to layer `l`'s DirectFile.
    bool flush_range(int l, int64_t w0, int len, void* stream, std::string& err);

    void print_stats() const;

private:
    bool read_block_raw(int l, int64_t b, uint8_t* dst, std::string& err);
    bool write_block_raw(int l, int64_t b, const uint8_t* src, std::string& err);

    bool enabled_ = false;
    std::vector<platform::DirectFile*> files_;
    std::vector<uint64_t> file_blocks_;   // high-water written blocks per layer
    int64_t k_cb_ = 0, v_cb_ = 0;
    uint64_t k_blk_ = 0, v_blk_ = 0, blk_stride_ = 0;
    int64_t max_blocks_ = 0;
    int64_t tmp_cap_ = 2048;
    void* tmp_k_ = nullptr;
    void* tmp_v_ = nullptr;
    uint8_t* bounce_ = nullptr;           // 4 KiB-aligned DirectFile bounce buffer
    size_t bounce_bytes_ = 0;
    uint8_t* pack_k_ = nullptr;           // host scratch for unpacking K/V planes
    uint8_t* pack_v_ = nullptr;
    size_t pack_k_bytes_ = 0, pack_v_bytes_ = 0;
    int32_t* h_ctl_ = nullptr;            // pinned tiny metadata readback
    int32_t* h_miss_b_ = nullptr;
    int32_t* h_miss_s_ = nullptr;
    int32_t* h_pos_ = nullptr;
    int32_t* h_sel_ = nullptr;
    uint64_t stat_reads_ = 0, stat_writes_ = 0, stat_read_bytes_ = 0, stat_write_bytes_ = 0;
    std::vector<uint8_t> zero_blk_;
};

/// Return BASALT_MUSE_KV_DISK path if set and non-empty.
const std::string& muse_kv_disk_dir();
/// Return true when BASALT_MUSE_EXTEND_CTX=1 (allows --max-context past metadata context_length up to 1,048,576).
bool muse_extend_ctx_enabled();

}  // namespace basalt::models::museglimmer
