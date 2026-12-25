# DeepSeek-V4.1-Flash-1214 on gfx1030 (4× 32 GiB TP4)

This guide covers building, serving, and tuning [Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) (`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad`, 270.5 GB / 251.94 GiB, MIT license, recipe `deepseek41-1214-yoco-rco-w3-f0.40.recipe`) on four 32 GiB `gfx1030` (RDNA2) GPUs without PCIe P2P (`can_access_peer = 0`).

The shipped sample configuration is [deepseek41-tp4-gfx1030.radiance.yaml](../deploy/compose/deepseek41-tp4-gfx1030.radiance.yaml).

## Architecture and loader support

`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` mixes quantization rates per routed expert and includes Wave 4 DSpark drafter and vision tensors. Supporting it on `gfx1030` requires:

- **Wave 4 multi-rate IQR-V4 loader (`arch/deepseek41`, `arch/common`):** `ep_order_build` tensor-parallel expert dealing for per-expert rate layouts, `GlmRouter` / `MoeQ` `row_order` permutation, rotated INT8 `attn_output_a.g*` `i8a8h` staging fallback, `RADIANCE_DS41_COUPLE_QTEMP` / `RADIANCE_DS41_DSPARK_CAND` hooks, and the `engram.vision_patch_embed_padded` patch-embedding fallback.
- **High-priority collective overlap stream (`core/runtime/ctx.cpp`):** creating `lane1_` at priority `1` (`rad_stream_create(&lane1_, 1)`, adapted from `Pearcenator/RadianceDeepSeek41` `36b85555`) so TP4 all-reduce grids dispatch in lockstep rather than queuing behind normal compute work on `lane0`.

## Storage and memory sizing (256 GiB host RAM, NVMe Engram)

1. **Engram PLE table on fast NVMe (`ngram-placement: disk`):** The ~103 GiB per-layer Engram table is consulted only twice per forward pass (`blk.1` and `blk.14`). Combining `runtime` rank-sharded `madvise` (extended to decode as well as prefill) with `libavx` AVX2 decoding and rank-quarter slice ordering in `embed_lookup_planes` eliminates cross-rank `folio_lock` contention and cuts decode read-ahead syscalls by ~73%.
2. **VRAM reclamation for 768K KV cache + `copyless-residents`:** Reserving `gpu-headroom-mib: 96`, `queue-reserve: 4`, and `RADIANCE_PREFILL_RING_SCALE=1.5` reclaims VRAM while keeping an overflow-free prefill staging ring. Enabling `copyless-residents: true` with `host-pool-mib: 149504` (`~146 GiB`) and `prefix-cache-mib: 4096` (`4 GiB`) seeds 100% of movable resident copies in pinned host memory (`0.00 GiB` D2H eviction traffic), supports **786,432** tokens (`786,758` slots in `fp8`), and leaves ~76 GiB of host RAM available for Linux page cache (`~90 s` server load).
3. **Safe `MPOL_BIND` NUMA placement (`core/device/aql.cpp`):** When one NUMA node holds heavy clean file page cache, `prefer_numa_node` checks available reclaimable headroom and binds cleanly so `0.00 GiB` of pinned host pool spills across sockets (eliminating >43 GiB cross-node spill measured earlier).

## Tuning findings on 4× Radeon PRO V620

Initial configuration sweeps (`T0`–`Final-768K`) were measured at **150 W** card cap; subsequent kernel, collective, DMA, and runtime optimizations (`Tracks A/B/C`) were measured on the same 4× Radeon PRO V620 node (`gfx1030`, 32 GiB each, PCIe Gen3 `{x16, x8, x16, x16}`, `p2p: "off"`, ROCm 10.2.0, Linux kernel 6.8 / KFD 1.14, `251 GiB` DDR4-2400) at **180 W** card cap (`temp=1.0`, `top_p=0.95`, `top_k=20`, `tp-wire: exact`).

### Kernel & runtime optimizations

- **`libgfx1030` attention, indexer & MoE (`r2d_ds41_sparse.hip`, `r2d_moe_iqr.hip`, `r2d_moe_mxfp4.hip`, `r2d_gemm_nt_f32.hip`, `r2d_ds41_elem.hip`):** LDS-tiled Q slice & E4M3 LUT and direct score/`P*V` in `ds41_attn_sparse_sink`; LDS-tiled `ds41_index_score` + `H=32` `tiled8` (`h+=8` batched LDS loads, `-13.1%` microbench / `-12.3%` on-model); vectorized `B=2` trellis continuation & double-buffered IQR prefill LDS; native wave32 F32 decode path for DSpark `moe_gemm_mxfp4a8`; `M>=8, N>=8` tiled `gemm_nt_f32`; vectorized `mhc_post_collapse_rmsnorm_vec8` & split `mix_vec8`.
- **Host-staged TP4 collectives at `--p2p off` (`r2d_ar_twoshot_*`, `r2d_ar_mhc_pcn.hip`, `r2d_ar_entry.hip`):** Coalesced uint4 coded 4-rank AR, shared host mailbox & cache-line-padded rendezvous flags (`-72.9%` collective wire time), shard weights for asymmetric links (`w64, w0, w64, w64`), auto piecing, and host broadcast.
- **KFD SDMA fallback (`core/device/aql.cpp`):** Adds `KFD_IOC_QUEUE_TYPE_SDMA` ioctl fallback on KFD `< 1.17` kernels so hardware SDMA queues replace blit compute shaders on host↔card streaming.
- **2D load-balanced EP expert dealing & prefill staging (`arch/deepseek41/deepseek41.cpp`, `core/place/xstats.cpp`):** Prefill+decode 2D LPT expert dealing, non-EP `skip_tail` graph hash fix, and `RADIANCE_PREFILL_RING_SCALE`.
- **Host Engram gather (`core/runtime/`, `libavx/avx_gemm.cpp`):** AVX2 vectorized `embed_lookup_planes`, `131072`-entry dedup scratch, decode+prefill rank-sharded `row_prefetch`, and rotating rank-quarter slice execution in `embed_planes_impl`.

### Environment knobs

| Knob | Value | Effect on `gfx1030` | Disposition |
|---|---|---|---|
| `RADIANCE_DS41_CHAIN` | `0` (`1` tested) | Enabling `1` regressed decode and prefill | **Keep `0`** |
| `RADIANCE_DS41_STEP_TRIM` | `7` | Trims DSpark draft tree width | **Kept** |
| `RADIANCE_DS41_DEDUP_Q` | `1` | Deduplicates verify query work | **Kept** |
| `RADIANCE_DS41_DSPARK_CAND`, `RADIANCE_DS41_COUPLE_QTEMP` | `32`, `0.95` | Adaptive depth 5 DSpark acceptance (`~0.58–0.64`) | **Kept** |
| `RADIANCE_PREFILL_RING_SCALE` | `1.5` | Balances coalesced prefill staging against VRAM resident count (`1.0` overflows stager; `1.7` evicts residents) | **Kept** |

### Collective wire threshold (`tp-wire: exact` vs `wht6`)

After adding host shared-mailbox rendezvous, 4-rank coalesced exact transfers, `RADIANCE_PREFILL_RING_SCALE=1.5`, and `copyless-residents`, keeping lossless **`tp-wire: exact`** with `num-speculative-tokens: 5` and `draft-depth: adaptive` delivers the highest concurrent decode throughput without quantization loss on collective hops.

### Asymmetric PCIe links (`--profile-ops` and `expert-split`)

When one rank runs on a narrower PCIe link (`8.0 GT/s x8`) while the remaining three ranks run at `8.0 GT/s x16`, shifting routed-expert host allocation off the slower rank with `expert-split: "104,72,104,104"` keeps >70% of Rank 1's experts permanently VRAM-resident (`5.17 GiB` off-card vs `15.6–15.9 GiB` on `x16` ranks) and minimizes single-stream step latency and concurrent PCIe contention. Re-sweeping `100,84,100,100` (`1344.2 tok/s` prefill) and `98,90,98,98` (`1347.3 tok/s` prefill) showed `+7 ms` single-stream step latency regression (`69.8 -> 76.9 ms`); `"104,72,104,104"` remains the best balanced default for `3× x16 + 1× x8`. Symmetric `x16` rigs do not need `expert-split`.

## Observed benchmark progression

| Configuration / Milestone | Card Cap | Context / Wire | Decode `w_eng` (tok/s) | Step (`ms`) | 16K Prefill (`pp16k_eng`) | `c=4` Agg (tok/s) | `c=4` Step (`ms`) |
|---|---|---|---:|---:|---:|---:|---:|
| 150 W Baseline (`T0` stock) | 150 W | 131K / `exact` | 30.54 (`w4`: 31.60) | — | 776.6 | 56.03 | — |
| 150 W PR #28 Tuned (`Final-768K`) | 150 W | 768K / `wht6` | 31.32 | — | 864.8 | 60.08 | — |
| 180 W Baseline (before kernel opt) | 180 W | 768K / `exact` | 32.70 | 82.8 | 796.5 | 50.56 | — |
| + `C1–C12` (`KFD SDMA`, `mailbox AR`, `2D LPT`, `attn/MoE`) | 180 W | 768K / `exact` | ~34.0 | 69.2 | 1,300.7 | ~65.0 | — |
| + `C13–C15` (`tiled8 index_score`, `copyless`, `RING_SCALE=1.5`) | 180 W | 768K / `exact` | 34.05 | 71.3 | 1,321.4 | **70.80** | 124.4 |
| + **`C16a` (final, decode shard + slice Engram)** | **180 W** | **768K / `exact`** | **35.18** | **69.8** | **1,334.0** | **70.32** | **128.4** |

Across 180 W baseline -> final promoted build, **16K prefill improved `+67.5%` (`796.5 -> 1,334.0 tok/s`)**, **4-stream concurrent decode improved `+39.1%` (`50.56 -> 70.32 tok/s`, peaking at `70.80 tok/s`)**, and **single-stream step time dropped `-15.7%` (`82.8 -> 69.8 ms`)** while eliminating `43.9 GiB` of NUMA spill and `2.85 GiB/card` of D2H expert evictions.

## Verification

- **Static & schema checks:** `python3 tests/gpu_kernel_audit.py .` (`573` kernel files clean), `kernel_table_selftest`, `plugin_symbols`, `deepseek41_test` (`3,361` checks across `11` cases).
- **Host AVX oracle (`rad-avx-check --op embed_lookup_planes`):** `0.000e+00` worst relative L2 across scalar, AVX, and AVX2 (`4`-thread byte-identical determinism).
- **`r2d_selftest` on 4× V620 (`gfx1030`, `p2p: off`):** `ds41_attn_sparse_sink_d512_bf16`, `ds41_index_score_d128_bf16`, `ds41_rope_rows_bf16`, `ds41_vit_rope2d_bf16`, `gemm_nt_f32_bf16`, `mhc_post_collapse_rmsnorm_bf16`, `mhc_mix_bf16`, `moe_gemm_mxfp4a8`, `moe_gemm_iqr`, `ar_twoshot_4rank_exact_host`, `ar_twoshot_4rank_exact_lane_host`, `ar_gather_4rank_host`, `--perfar4` (`EXACT`), and `--perfds41` (`attn_sparse_sink` `19.4 ms`, `index_score` `50.3 ms`).
- **End-to-end 768K gates:** `/health` 200, canary exact-match gate, `VmSwap = 0`, `0.00 GiB` NUMA cross-node spill, `fn-fault = clean`.

## Exact IQR MoE prefill specialization

The IQR MoE prefill kernels take a `CompleteRun` form for the measured DeepSeek V4.1 Flash 1214 projections on gfx1030: complete 128-column tiles within a 256-row B2/L15 trellis run, group128 activations, two equal weight classes, skip-tail (`no_zero_tail`) routing, 78–96 local experts and top6. It is restricted to gate/up `(M=2048, N=4608, K=5120, parts=2)` and sorted down `(M=12288, N=5120, K=2304, parts=1)` (`libgfx1030/r2d_moe_complete_run.h`). In that form every 128-column block holds all eight live weight waves, so the kernel drops the inactive predecessor-sharing LDS branch and the weight-wave boundary checks while keeping the direct predecessor fetch and the arithmetic. Every other shape takes the existing kernels.

An earlier revision of this change also carried an opt-in query-row split of the DeepSeek41 indexer (`RADIANCE_DS41_INDEX_SHARDQ`). Upstream Radiance 2.11 added its own exact split of whole index score runs across the attention ranks for the same single-sequence prefill steps (`distribute` / `i_join` in `arch/deepseek41`), on by default, so that part was removed when merging `gfx1030` at v2.13.0.

### Verification

- `gfx1030_moe_run256` fixture (gate and down at E=90, pinned host and device residency, three synthetic routing distributions): complete BF16 output equality with the control build, unowned rows untouched and activations/scales unchanged. On the `gfx1030` `6b7e23a` base the candidate kernel time was 0.5–2.4% lower than the control.
- Engine (same base, 4× V620 at 180 W, TP4, P2P, `tp-wire: exact`, DSpark 5 with a fixed draft window, greedy): the MoE specialization alone returned the same token IDs as the control on 9 prompts from 4K to 131K and prefill +0.2–1.3% above it.
- Full-vocabulary teacher-forced KLD on the earlier matched build (with both changes): 1,201,399,040 raw F32 logits over 9,293 positions, 0 bit-different, argmax 100%, 960 actual `CompleteRun=true` launches per rank.
- `gfx1030_moe_complete_run_test` checks the selector and tile boundaries on the CPU.

### Reproduce the kernel comparison

Build the control and candidate with identical flags for gfx1030 and point `CONTROL_SO` and `CANDIDATE_SO` at their `libgfx1030.so`. The inputs are seeded synthetic data and need no checkpoint.

```sh
c++ -std=c++17 -O2 -ffp-contract=off -D__HIP_PLATFORM_AMD__=1 \
    -Iabi -I/opt/rocm/include tests/benchmarks/gfx1030_moe_run256.cpp \
    -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -o /tmp/gfx1030_moe_run256
for projection in gate down; do
    for residency in host device; do
        /tmp/gfx1030_moe_run256 "$CONTROL_SO" "$CANDIDATE_SO" "$projection" 90 "$residency"
    done
done
```

The fixture aborts on any parity failure and reports five six-launch timing samples for each control/candidate/control arm and routing distribution. Append `--dispatch-only` with `AMD_LOG_LEVEL=4` to see the selected shaders: the 16/32/64-row prefill kernels, with `CompleteRun=true` only in the candidate arm.
