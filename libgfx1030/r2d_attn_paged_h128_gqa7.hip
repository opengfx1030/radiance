/* Derived from libr4d/r4d_attn_paged_h128_gqa7.hip by the libr2d rename transform (2026-11-17);
 * see libr2d/README.md. */
// R2d attention at seven queries per KV head, head_dim 128: Nanbeige4.3-33B (56 query heads over
// 8 KV heads). Geometry only; r2d_attn_paged_gqa8.hip is the body. The ratio changes two bounds,
// both stated in the row table:
//
//   decode verify width   64 / gqa = 9 query positions (63 rows of q_len * gqa)
//   prefill block width   224 / gqa = 32 query positions
//
// For gfx1030 (WG <= 512), ROWS = NWARPS * 16 must be both <= 512 threads and a multiple of the
// ratio. Seven divides neither 256 (16 warps) nor 64, so this unit takes 14 warps (WG=448 <= 512)
// -- 224 rows, 32 query positions a block -- and a 63-row decode cap, which is nine query
// positions rather than eight. Both numbers are compile-time geometry (BLOCK_Q = ROWS / GQA in
// the prefill kernel); a 16-warp instantiation would leave four rows mapping outside the tile's
// query positions, so they are not tuning knobs.
//
// No head_dim 256 leg: Nanbeige is 128 throughout, and a second instantiation would widen the
// module for a geometry nothing serves.
#define R2D_ATTN_GQA         7
#define R2D_ATTN_H128        1
#define R2D_ATTN_H256        0
#define G8_MAX_DECODE_ROWS   63
#define G8_P_NWARPS          14
#define G8_P_TILE            32

#include "r2d_attn_paged_gqa8.hip"
