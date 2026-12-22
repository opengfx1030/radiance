/* r2d_attn_paged_window_pick.h -- which kernel the windowed paged attention runs a decode or verify step on.
 *
 * Host-only and free of HIP, so r2d_selftest checks the rule at its boundaries
 * (attn_window_verify_pick) without a launch.
 */
#ifndef R2D_ATTN_PAGED_WINDOW_PICK_H
#define R2D_ATTN_PAGED_WINDOW_PICK_H

#include <cstdint>

/* The split-KV WMMA form of attn_wmma_kernel at a decode-sized step (r2d_attn_paged_window_impl.h). */
struct R2dWinVerify {
    int     head_dim, gqa, kv8;   /* kv8: 0 bf16, 1 fp8, 2 int8 (the kernel's KV8) */
    bool    tree, shared;         /* a tree's parent rows; the shared window anchor */
    int64_t n_seq, rows;          /* sequences, query rows of the tensor (with cu_seqlens, padding counts) */
    int64_t n_tiles;              /* the scalar kernel's tiles, which the merge walks */
    int64_t n_split;              /* the split count the scalar kernel would use */
    bool    aligned;              /* 16-byte query and output rows */
};

/* Yes for Gemma 4's global layers at a decode-sized step: head_dim 512, gqa 8, an fp8 or int8 cache, one
 * sequence of 2 to 8 rows (one 64-row WMMA tile, every row in the merge's tiles of 2 tokens), where the
 * scalar kernel would split the keys: with no scratch there is no split, and an unsplit WMMA launch would
 * be one workgroup per KV head (two for Gemma 4) over the whole key range. A single row stays scalar: its
 * WMMA tile would be 1/8 full, and even at 2 rows the WMMA form is slower at 4K keys and below (41 against
 * 29 us at 1K, int8); the launch cannot see the context to choose. Trees and the shared anchor are read
 * only by the scalar kernel; a batch of sequences keeps it too (the split's partials follow the scalar
 * tile table of one sequence). */
static inline bool r2d_win_verify_wmma(const R2dWinVerify& v) {
    /* WGeo<512>::R and Geo<512>::R, the WMMA and merge tiles' rows (static_assert in the impl) */
    constexpr int kTileRows = 64, kMergeRows = 16;
    return v.head_dim == 512 && v.gqa == 8 && (v.kv8 == 1 || v.kv8 == 2) && !v.tree && !v.shared &&
           v.n_seq == 1 && v.rows >= 2 && v.rows * v.gqa <= kTileRows &&
           v.n_tiles * kMergeRows >= v.rows * v.gqa && v.n_split > 1 && v.aligned;
}

#endif
