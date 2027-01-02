/* v10_plugin.h -- C entry-point declarations shared by libv10's row table and HIP units. */
#ifndef V10_PLUGIN_H
#define V10_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Paged attention (v10_attn_paged.hip) --- */
int v10_rad_attn_paged(const RadArgs*, RadStream);
int v10_attn_paged_tree(const RadArgs*, RadStream);
int v10_attn_paged_gate_had_quant(const RadArgs*, RadStream);
int v10_attn_paged_quant_i8(const RadArgs*, RadStream);
int64_t v10_attn_scratch(const RadArgs*);

/* --- Dense varlen attention (v10_attn_dense.hip) --- */
int v10_rad_attn_dense(const RadArgs*, RadStream);

/* --- Gemma 4 Q-only norm+RoPE fusion (v10_gemma4_fused.hip) --- */
int v10_rad_q_norm_rope(const RadArgs*, RadStream);

/* --- FWHT-128 & rotated i8g quant/fusions (v10_had_quant_i8g.hip) --- */
int v10_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int v10_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v10_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int v10_rad_gate_had_quant_i8g(const RadArgs*, RadStream);

/* --- FP8 (E4M3) activation quantisers & GEMM (v10_quant_fp8.hip, v10_gemm_fp8.hip) --- */
int v10_rad_quant_act_fp8(const RadArgs*, RadStream);
int v10_rad_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int v10_rad_gated_quant_fp8(const RadArgs*, RadStream);
int v10_rad_gate_quant_fp8(const RadArgs*, RadStream);
int v10_rad_gemm_fp8(const RadArgs*, RadStream);

/* --- IQR-V4 GEMM, vocab-weighted head, MTP U2 --- */
int v10_rad_gemm_iqr(const RadArgs*, RadStream);
int64_t v10_rad_gemm_iqr_gated_scratch(const RadArgs*);
int v10_rad_gemm_iqr_gated(const RadArgs*, RadStream);
int v10_rad_gemm_i8a8(const RadArgs*, RadStream);
int64_t v10_rad_logits_gemm_vocab_scratch(const RadArgs*);
int v10_rad_logits_gemm_vocab_iqr(const RadArgs*, RadStream);
int v10_rad_gemm_w2a8(const RadArgs*, RadStream);

int v10_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v10_rad_layout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v10_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v10_rad_layout_w8a8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_layout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v10_rad_layout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

/* --- Gated DeltaNet (v10_gdn_prefill.hip, v10_gdn_decode.hip) --- */
int v10_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int v10_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int v10_rad_gdn_recurrent_update(const RadArgs*, RadStream);
int v10_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int v10_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int v10_rad_gdn_conv_recurrent_update_tree(const RadArgs*, RadStream);
int v10_rad_gdn_conv_recurrent_update_had_tree(const RadArgs*, RadStream);

/* --- GEMM / logits (v10_gemm_*.hip, v10_vocab_bf16.hip, v10_logits_i8.hip) --- */
int v10_rad_gemm_w4a8(const RadArgs*, RadStream);
int v10_rad_gemm_w8a8(const RadArgs*, RadStream);
int v10_rad_gemm_mxfp4(const RadArgs*, RadStream);
int v10_rad_gemm_bf16(const RadArgs*, RadStream);
int v10_rad_gemm_bias_bf16(const RadArgs*, RadStream);
int v10_rad_logits_gemm_bf16(const RadArgs*, RadStream);
int v10_rad_logits_gemm_i8(const RadArgs*, RadStream);
int v10_rad_logit_rerank_i8(const RadArgs*, RadStream);

/* --- TP collectives (v10_collectives.hip) --- */
int v10_ar_init(const RadParam*, int, int, int, void**);
int v10_ar_host_init(const RadParam*, int, int, int, void**);
int v10_ar_ln_init(const RadParam*, int, int, int, void**);
int v10_ar_ln_host_init(const RadParam*, int, int, int, void**);
void v10_ar_fini(void*);
int v10_rad_all_reduce_bf16(const RadArgs*, RadStream);
int v10_rad_all_gather_f32(const RadArgs*, RadStream);
int v10_rad_ar_rmsnorm_quant_i8(const RadArgs*, RadStream);
int v10_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v10_rad_ar_rmsnorm(const RadArgs*, RadStream);
int v10_rad_ar_sandwich_rmsnorm(const RadArgs*, RadStream);
void v10_collectives_close(void);
int v10_arn_init(const RadParam*, int, int, int, void**);
int v10_arn_host_init(const RadParam*, int, int, int, void**);
void v10_arn_fini(void*);
int v10_rad_all_reduce_bf16_nrank(const RadArgs*, RadStream);
int v10_rad_all_gather_f32_nrank(const RadArgs*, RadStream);

/* --- MoE routing, gather, and grouped GEMM (v10_moe.hip) --- */
int64_t v10_rad_moe_scatter_scratch(const RadArgs*);
int     v10_rad_moe_scatter(const RadArgs*, RadStream);
int     v10_rad_moe_scatter_inv(const RadArgs*, RadStream);
int     v10_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int64_t v10_rad_moe_gather_scratch(const RadArgs*);
int     v10_rad_moe_gather(const RadArgs*, RadStream);
int     v10_rad_moe_gather_inv(const RadArgs*, RadStream);
int64_t v10_rad_moe_gemm_i8a8_scratch(const RadArgs*);
int     v10_rad_moe_gemm_i8a8(const RadArgs*, RadStream);
int     v10_rad_layout_moe_i8(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*);
int64_t v10_rad_moe_gemm_bf16_scratch(const RadArgs*);
int     v10_rad_moe_gemm_bf16(const RadArgs*, RadStream);

/* --- Audio, speech & misc elementwise (v10_audio_misc.hip) --- */
int v10_rad_token_map(const RadArgs*, RadStream);
int v10_rad_ds41_rope_rows(const RadArgs*, RadStream);
int v10_rad_attn_dense_rope_h64(const RadArgs*, RadStream);
int v10_rad_scale_rows(const RadArgs*, RadStream);
int v10_rad_conv1d_bf16(const RadArgs*, RadStream);
int v10_rad_conv_t1d_bf16(const RadArgs*, RadStream);

/* --- Image / DiT & quant ops (v10_gen_ops.hip, v10_iqr_layout.cpp) --- */
int v10_rad_quant_act_i8g(const RadArgs*, RadStream);
int v10_rad_conv2d_nhwc(const RadArgs*, RadStream);
int v10_rad_attn_prefix_self(const RadArgs*, RadStream);
int v10_rad_layout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v10_rad_relayout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

/* --- Shape hooks (v10_shapes.cpp) --- */
int v10_shape_gemm_w4a8(const RadParam*, int, int, RadOpdDesc*);
int v10_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);
int v10_shape_logits_gemm(const RadParam*, int, int, RadOpdDesc*);
int v10_shape_attn_dense(const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* V10_PLUGIN_H */
