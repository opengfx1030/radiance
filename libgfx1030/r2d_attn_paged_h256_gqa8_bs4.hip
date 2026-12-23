// R2d attention at 8 queries per KV head, head_dim 256, KV page of 4 tokens:
// Qwen4-35B-A3B's QSA layers at one or two ranks (16 query heads over 2 KV heads).
// Geometry only; r2d_attn_paged_gqa8.hip is the body.
#define R2D_ATTN_GQA  8
#define R2D_ATTN_H128 0
#define R2D_ATTN_H64  0
#define G8_BLOCK_SIZE 4
#define G8_SYM_TAG    _bs4
#define R2D_ATTN_GQ   1
// QSA prefill chunks of 64 or more rows take the union form (g8_union_i8_launch).
#define G8_UNION      1

#include "r2d_attn_paged_gqa8.hip"
