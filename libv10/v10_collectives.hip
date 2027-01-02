/* v10_collectives.hip -- collectives (exact bf16 all_reduce, f32 all_gather) for Vega 10
 * (MI25, gfx900, wave64): the two-rank kernels, and one-shot kernels for three to eight ranks
 * (the section "three to eight ranks") on the same coherence protocol.
 *
 * Supports both direct P2P fine-grained VRAM (device.p2p == 1, v10_ar_init) and pinned coherent
 * host-memory mailbox with a VRAM staging mirror (device.p2p == 0, v10_ar_host_init, or automatic
 * fallback when hipDeviceCanAccessPeer / hipDeviceEnablePeerAccess is unavailable).
 *
 * Key gfx900 (GCN5, wave64) design contracts:
 *   - Strictly wave64 (kWave = 64, 6-stage XOR butterflies 32..1, block sizes multiples of 64).
 *   - NO RDNA-only instructions (no s_wait_storecnt, no ROW_XMASK, no permlanex16).
 *   - System-scope coherence on MI25: every wave runs __threadfence_system() (vmcnt(0) + buffer_wbl2)
 *     before __syncthreads() and the system-scope release flag store; reader polls with system-scope
 *     acquire + __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "") across all waves + MurmurHash3 push
 *     check (archk) retrying behind cache invalidation if any PCIe posted write landed after the flag.
 *   - Exact bf16 reduction in FP32 in strictly ascending rank order (rank 0 + rank 1) with IEEE RTNE
 *     rounding via v10_codecs.h (bit-identical across ranks and to libref under -ffp-contract=off).
 *   - Graph-replay safe: device-resident per-block handshake sequence and launch parity counters.
 */
#include "v10_args.h"
#include "v10_common.h"
#include "v10_fwht.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

constexpr int                kMaxRanks     = 2;
constexpr int                kArMaxBlocks  = 512;
constexpr unsigned long long kArSpinMax    = 4000000000ULL;
constexpr unsigned long long kArchkSpinMax = 50000000ULL;
constexpr unsigned int       kArchkSalt    = 0x6C8E9CF5u;
constexpr long               kWakeBytes    = 64;

/* ================================================================== device coherence & protocol */

__device__ __forceinline__ void v10_store_sys_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned int v10_load_sys_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool v10_ar_seq_behind(unsigned int flag, unsigned int want) {
    return (int)(flag - want) < 0;
}

/* Per-block handshake sequence and per-launch slot parity (device-resident, replay-safe).
 * Counter buffer layout:
 *   [0, nbw)      per-block monotone handshake sequence numbers
 *   [nbw, 2*nbw)  per-block launch parity counters (all nbw incremented once per launch)
 */
__device__ __forceinline__ void v10_ar_seq_take(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                                unsigned int& s_seq, unsigned int& s_slot,
                                                unsigned int steps = 1u) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 64u ? 64u : 0u; /* first lane of second wave64, if present */
    if (tid == 0u) s_seq = atomicAdd(&ctrs[b], steps) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    __syncthreads();
}

/* MurmurHash3 finalizer over (value, index): detects any stale word after a PCIe P2P / host push. */
__device__ __forceinline__ unsigned int v10_archk_mix(unsigned int v, unsigned int e) {
    unsigned int x = v ^ (e * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ unsigned int v10_archk_u4(uint4 v, unsigned int e) {
    return v10_archk_mix(v.x, e) + v10_archk_mix(v.y, e + 1u) +
           v10_archk_mix(v.z, e + 2u) + v10_archk_mix(v.w, e + 3u);
}

__device__ __forceinline__ unsigned int* v10_archk_word(unsigned int* flags, unsigned int nbw,
                                                        unsigned int slot, unsigned int b) {
    return flags + nbw + slot * nbw + b;
}

/* Wave64 6-stage XOR sum of unsigned 32-bit hash terms. */
__device__ __forceinline__ unsigned int v10_archk_wave_sum(unsigned int h) {
    h += v10_xor_lane_u32<32>(h);
    h += v10_xor_lane_u32<16>(h);
    h += v10_xor_lane_u32<8>(h);
    h += v10_xor_lane_u32<4>(h);
    h += v10_xor_lane_u32<2>(h);
    h += v10_xor_lane_u32<1>(h);
    return h;
}

/* Writer: sum block's push-check hash and store into peer's check word for (slot, b). */
__device__ __forceinline__ void v10_archk_put(unsigned int h, unsigned int* peer_flags,
                                              unsigned int nbw, unsigned int slot,
                                              unsigned int b, unsigned int seq) {
    __shared__ unsigned int s_ckp[16]; /* max 1024 threads / 64 = 16 wave64s */
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int nw = (nt + 63u) >> 6;
    h = v10_archk_wave_sum(h);
    if ((tid & 63u) == 0u) s_ckp[tid >> 6] = h;
    __syncthreads();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (unsigned int w = 0u; w < nw; ++w) t += s_ckp[w];
        __hip_atomic_store(v10_archk_word(peer_flags, nbw, slot, b),
                           t + seq * kArchkSalt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Reader: verify all received bytes match the writer's salted check word; retry behind a cache
 * invalidate if any PCIe posted write landed after the release flag. */
template <typename F>
__device__ __forceinline__ void v10_archk_wait(unsigned int* my_flags, unsigned int nbw,
                                               unsigned int slot, unsigned int b,
                                               unsigned int seq, const F& rehash) {
    __shared__ unsigned int s_ckw[16];
    __shared__ unsigned int s_ckok;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int nw = (nt + 63u) >> 6;
    unsigned long long tries = 0ULL;
    for (;;) {
        const unsigned int want =
            tid == 0u ? __hip_atomic_load(v10_archk_word(my_flags, nbw, slot, b),
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                      : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = v10_archk_wave_sum(h);
        if ((tid & 63u) == 0u) s_ckw[tid >> 6] = h;
        __syncthreads();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (unsigned int w = 0u; w < nw; ++w) t += s_ckw[w];
            const bool ok = (t + seq * kArchkSalt == want);
            if (!ok && ++tries > kArchkSpinMax) __builtin_trap();
            s_ckok = ok ? 1u : 0u;
        }
        __syncthreads();
        if (s_ckok) return;
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

/* Host-mailbox VRAM mirror helpers: cross PCIe once during rehash, reduce/copy from HBM2. */
template <typename V>
__device__ __forceinline__ V v10_archk_keep(const V* p, intptr_t md) {
    const V v = *p;
    if (md) *reinterpret_cast<V*>(reinterpret_cast<uintptr_t>(p) + (uintptr_t)md) = v;
    return v;
}

template <typename V>
__device__ __forceinline__ const V* v10_archk_moved(const V* p, intptr_t md) {
    return reinterpret_cast<const V*>(reinterpret_cast<uintptr_t>(p) + (uintptr_t)md);
}

__device__ __forceinline__ intptr_t v10_archk_md(uintptr_t stage, const void* my_scratch) {
    return stage ? (intptr_t)(stage - reinterpret_cast<uintptr_t>(my_scratch)) : 0;
}

/* ================================================================== exact bf16 all-reduce kernels */

/* 8x bf16 vector add in FP32, strictly ascending rank order (rank 0 + rank 1), IEEE RTNE. */
__device__ __forceinline__ uint4 v10_add_bf16x8(uint4 loc, uint4 peer, int rank) {
    const uint4 a = (rank == 0) ? loc : peer;
    const uint4 b = (rank == 0) ? peer : loc;
    uint4 r;
    r.x = bf16x2_rne(bf16w_lo(a.x) + bf16w_lo(b.x), bf16w_hi(a.x) + bf16w_hi(b.x));
    r.y = bf16x2_rne(bf16w_lo(a.y) + bf16w_lo(b.y), bf16w_hi(a.y) + bf16w_hi(b.y));
    r.z = bf16x2_rne(bf16w_lo(a.z) + bf16w_lo(b.z), bf16w_hi(a.z) + bf16w_hi(b.z));
    r.w = bf16x2_rne(bf16w_lo(a.w) + bf16w_lo(b.w), bf16w_hi(a.w) + bf16w_hi(b.w));
    return r;
}

/* Fast 16-byte (8 bf16) one-shot TP2 exact all-reduce kernel. Safe in-place (out4 == in4). */
__global__ void v10_ar_oneshot_2rank_bf16_u4_kernel(
    const uint4* __restrict__ in4, uint4* peer_base, const uint4* my_base,
    uint4* __restrict__ out4, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int n16, int slot_stride16, int rank, unsigned int nbw,
    uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int slot = (int)s_slot;

    uint4* ps = peer_base + (size_t)slot * (size_t)slot_stride16;
    const uint4* ms = my_base + (size_t)slot * (size_t)slot_stride16;
    const intptr_t md = v10_archk_md(stage, my_base);

    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;

    unsigned int hck = 0u;
    {
        int k = start + tid;
        for (; k + 3 * nt < end; k += 4 * nt) {
            const uint4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
            ps[k] = v0;
            ps[k + nt] = v1;
            ps[k + 2 * nt] = v2;
            ps[k + 3 * nt] = v3;
            hck += v10_archk_u4(v0, 4u * (unsigned)k) +
                   v10_archk_u4(v1, 4u * (unsigned)(k + nt)) +
                   v10_archk_u4(v2, 4u * (unsigned)(k + 2 * nt)) +
                   v10_archk_u4(v3, 4u * (unsigned)(k + 3 * nt));
        }
        for (; k < end; k += nt) {
            const uint4 v = in4[k];
            ps[k] = v;
            hck += v10_archk_u4(v, 4u * (unsigned)k);
        }
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        v10_store_sys_rel(&peer_flags[b], s);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), s)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
        for (int k = start + tid; k < end; k += nt)
            h += v10_archk_u4(v10_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    ms = v10_archk_moved(ms, md);

    {
        int k = start + tid;
        for (; k + 3 * nt < end; k += 4 * nt) {
            out4[k]          = v10_add_bf16x8(in4[k],          ms[k],          rank);
            out4[k + nt]     = v10_add_bf16x8(in4[k + nt],     ms[k + nt],     rank);
            out4[k + 2 * nt] = v10_add_bf16x8(in4[k + 2 * nt], ms[k + 2 * nt], rank);
            out4[k + 3 * nt] = v10_add_bf16x8(in4[k + 3 * nt], ms[k + 3 * nt], rank);
        }
        for (; k < end; k += nt) out4[k] = v10_add_bf16x8(in4[k], ms[k], rank);
    }
}

/* Scalar 2-byte fallback for bf16 messages not divisible by 8 elements or not 16B-aligned. */
__global__ void v10_ar_oneshot_2rank_bf16_u16_kernel(
    const uint16_t* __restrict__ inp, uint16_t* peer_base, const uint16_t* my_base,
    uint16_t* __restrict__ outp, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int n, int slot_stride2, int rank, unsigned int nbw,
    uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int slot = (int)s_slot;

    uint16_t* ps = peer_base + (size_t)slot * (size_t)slot_stride2;
    const uint16_t* ms = my_base + (size_t)slot * (size_t)slot_stride2;
    const intptr_t md = v10_archk_md(stage, my_base);

    const int w = (n + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n) end = n;

    unsigned int hck = 0u;
    for (int k = start + tid; k < end; k += nt) {
        const uint16_t v = inp[k];
        ps[k] = v;
        hck += v10_archk_mix((unsigned int)v, (unsigned int)k);
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        v10_store_sys_rel(&peer_flags[b], s);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), s)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
        for (int k = start + tid; k < end; k += nt)
            h += v10_archk_mix((unsigned int)v10_archk_keep(&ms[k], md), (unsigned int)k);
    });
    ms = v10_archk_moved(ms, md);

    for (int k = start + tid; k < end; k += nt) {
        const float lv = bf16_to_f32(inp[k]);
        const float pv = bf16_to_f32(ms[k]);
        outp[k] = f32_to_bf16((rank == 0) ? (lv + pv) : (pv + lv));
    }
}

/* ================================================================== f32 all-gather kernels */

__device__ __forceinline__ int v10_g_dst(int k, int row_w, int n_w, int who, int dp_w) {
    if (row_w <= 0 || row_w >= n_w) return who * n_w + k;
    const int m = k / row_w;
    const int c = k - m * row_w;
    return m * dp_w + who * row_w + c;
}

__device__ __forceinline__ int v10_g_src(int k, int row_w, int n_w, int sp_w) {
    if (row_w <= 0 || row_w >= n_w || sp_w == row_w) return k;
    const int m = k / row_w;
    const int c = k - m * row_w;
    return m * sp_w + c;
}

/* Fast 16-byte (4x f32/u32) one-shot TP2 all-gather kernel. */
__global__ void v10_ar_gather_2rank_u4_kernel(
    const uint4* __restrict__ in4, uint4* peer_base, const uint4* my_base,
    uint4* __restrict__ out4, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int n16, int slot_stride16, int rank, int row16, int dp16, int sp16,
    unsigned int nbw, uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int slot = (int)s_slot;

    uint4* ps = peer_base + (size_t)slot * (size_t)slot_stride16;
    const uint4* ms = my_base + (size_t)slot * (size_t)slot_stride16;
    const intptr_t md = v10_archk_md(stage, my_base);

    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;

    unsigned int hck = 0u;
    {
        int k = start + tid;
        for (; k + 3 * nt < end; k += 4 * nt) {
            const uint4 v0 = in4[v10_g_src(k,          row16, n16, sp16)];
            const uint4 v1 = in4[v10_g_src(k + nt,     row16, n16, sp16)];
            const uint4 v2 = in4[v10_g_src(k + 2 * nt, row16, n16, sp16)];
            const uint4 v3 = in4[v10_g_src(k + 3 * nt, row16, n16, sp16)];
            ps[k] = v0;
            ps[k + nt] = v1;
            ps[k + 2 * nt] = v2;
            ps[k + 3 * nt] = v3;
            hck += v10_archk_u4(v0, 4u * (unsigned)k) +
                   v10_archk_u4(v1, 4u * (unsigned)(k + nt)) +
                   v10_archk_u4(v2, 4u * (unsigned)(k + 2 * nt)) +
                   v10_archk_u4(v3, 4u * (unsigned)(k + 3 * nt));
            out4[v10_g_dst(k,          row16, n16, rank, dp16)] = v0;
            out4[v10_g_dst(k + nt,     row16, n16, rank, dp16)] = v1;
            out4[v10_g_dst(k + 2 * nt, row16, n16, rank, dp16)] = v2;
            out4[v10_g_dst(k + 3 * nt, row16, n16, rank, dp16)] = v3;
        }
        for (; k < end; k += nt) {
            const uint4 v = in4[v10_g_src(k, row16, n16, sp16)];
            ps[k] = v;
            hck += v10_archk_u4(v, 4u * (unsigned)k);
            out4[v10_g_dst(k, row16, n16, rank, dp16)] = v;
        }
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        v10_store_sys_rel(&peer_flags[b], s);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), s)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
        for (int k = start + tid; k < end; k += nt)
            h += v10_archk_u4(v10_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    ms = v10_archk_moved(ms, md);

    {
        const int who = 1 - rank;
        int k = start + tid;
        for (; k + 3 * nt < end; k += 4 * nt) {
            out4[v10_g_dst(k,          row16, n16, who, dp16)] = ms[k];
            out4[v10_g_dst(k + nt,     row16, n16, who, dp16)] = ms[k + nt];
            out4[v10_g_dst(k + 2 * nt, row16, n16, who, dp16)] = ms[k + 2 * nt];
            out4[v10_g_dst(k + 3 * nt, row16, n16, who, dp16)] = ms[k + 3 * nt];
        }
        for (; k < end; k += nt) out4[v10_g_dst(k, row16, n16, who, dp16)] = ms[k];
    }
}

/* 4-byte (f32/u32) fallback for odd row widths, pitches, or 4B-aligned pointers. */
__global__ void v10_ar_gather_2rank_u32_kernel(
    const uint32_t* __restrict__ in32, uint32_t* peer_base, const uint32_t* my_base,
    uint32_t* __restrict__ out32, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int n, int slot_stride4, int rank, int row, int dp, int sp,
    unsigned int nbw, uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int slot = (int)s_slot;

    uint32_t* ps = peer_base + (size_t)slot * (size_t)slot_stride4;
    const uint32_t* ms = my_base + (size_t)slot * (size_t)slot_stride4;
    const intptr_t md = v10_archk_md(stage, my_base);

    const int w = (n + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n) end = n;

    unsigned int hck = 0u;
    for (int k = start + tid; k < end; k += nt) {
        const uint32_t v = in32[v10_g_src(k, row, n, sp)];
        ps[k] = v;
        hck += v10_archk_mix(v, (unsigned int)k);
        out32[v10_g_dst(k, row, n, rank, dp)] = v;
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        v10_store_sys_rel(&peer_flags[b], s);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), s)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& h) {
        for (int k = start + tid; k < end; k += nt)
            h += v10_archk_mix(v10_archk_keep(&ms[k], md), (unsigned int)k);
    });
    ms = v10_archk_moved(ms, md);

    const int who = 1 - rank;
    for (int k = start + tid; k < end; k += nt)
        out32[v10_g_dst(k, row, n, who, dp)] = ms[k];
}

/* ================================================================== fused ar + rmsnorm + had_quant_i8g */

constexpr uint32_t kArNormGroup  = 128;
constexpr float    kArNormTopI8  = 127.0f;
constexpr int      kArNormNbCap  = 24;
constexpr uint32_t kArNormThr256 = 256;
constexpr uint32_t kArNormThr512 = 512;

__device__ __forceinline__ void v10_ar_had_quant_half32(
    float v[4], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp, uint32_t hlane, bool q_align4) {
    v10_fwht128_half32(v, (int)hlane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = v10_xor_max<32>(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kArNormTopI8) : 1.0f;
    if (hlane == 0u) sr[grp] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv) << 8)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv) << 16)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv) << 24);
    uint8_t* const dst = qr + grp * kArNormGroup + hlane * 4u;
    if (q_align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
        dst[2] = (uint8_t)((pk >> 16) & 0xffu);
        dst[3] = (uint8_t)((pk >> 24) & 0xffu);
    }
}

__device__ __forceinline__ void v10_ar_had_quant_wave64(
    float v[2], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp, uint32_t lane, bool q_align2) {
    v10_fwht128_wave64(v, (int)lane);
    float m = fmaxf(fabsf(v[0]), fabsf(v[1]));
    m = wave_max(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kArNormTopI8) : 1.0f;
    if (lane == 0u) sr[grp] = sc;
    const float inv = 1.0f / sc;
    const uint16_t pk = (uint16_t)((uint16_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv)
                      | ((uint16_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv) << 8));
    uint8_t* const dst = qr + grp * kArNormGroup + lane * 2u;
    if (q_align2) {
        *(uint16_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
    }
}

__device__ __forceinline__ void v10_ar_had_quant_g256_wave64(
    float v[4], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp256, uint32_t lane, bool q_align4) {
    const uint32_t half  = (lane >> 5) & 1u;
    const uint32_t hlane = lane & 31u;
    v10_fwht128_half32(v, (int)hlane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kArNormTopI8) : 1.0f;
    if (lane == 0u) sr[grp256] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv) << 8)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv) << 16)
                      | ((uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv) << 24);
    uint8_t* const dst = qr + grp256 * (2u * kArNormGroup) + half * kArNormGroup + hlane * 4u;
    if (q_align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
        dst[2] = (uint8_t)((pk >> 16) & 0xffu);
        dst[3] = (uint8_t)((pk >> 24) & 0xffu);
    }
}

/* ================================================================== Wave64 WHT-64 6-bit + Diff4Diff (arXiv:2611.36272)
 *
 * 2.56x PCIe P2P compression for TP=2 all-reduce and fused ar_rmsnorm_had_quant_i8g (wire=6):
 *   - 8 lanes x 8 elements = 64-element orthonormal WHT-64 group; 8 groups/wave64 = 512 elems/iter.
 *   - Diff4Diff (arXiv:2611.36272): for paired consecutive rows (2p, 2p+1) (e.g. speculative token
 *     pairs (root, d0) and (d1, d2)), applies exact linear transform (m, d) = ((x0+x1)/2, (x0-x1)/2)
 *     BEFORE WHT-64 + 6-bit quant with independent scales for m and d, preserving small token deltas!
 *   - Both ranks quantize symmetrically and sum (local_quant + peer_quant) in WHT domain -> bit-identical
 *     across rank 0 and rank 1 (zero TP rank drift!), storing local copy in the unused second half
 *     of the local VRAM slot (39.1% + 39.1% = 78.2% <= 100% of slot_bytes, zero extra hipMalloc).
 */
__device__ __forceinline__ void v10_wht64_8lane(float v[8], int lig) {
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i ^ h];
                v[i] = a + b;
                v[i ^ h] = a - b;
            }
        }
    }
#define V10_WHT64_XS(M_)                                                                          \
    do {                                                                                          \
        const uint32_t sm_ = (lig & (M_)) ? 0x80000000u : 0u;                                     \
        for (int i = 0; i < 8; ++i) {                                                             \
            const float o_ = __shfl_xor(v[i], (M_), 64);                                          \
            v[i] = __uint_as_float(__float_as_uint(v[i]) ^ sm_) + o_;                             \
        }                                                                                         \
    } while (0)
    V10_WHT64_XS(1);
    V10_WHT64_XS(2);
    V10_WHT64_XS(4);
#undef V10_WHT64_XS
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.125f;
}

__device__ __forceinline__ void v10_wht6_pack8(
    float v[8], int lig, uint32_t& lo32, uint16_t& hi16, uint16_t& sc16) {
    v10_wht64_8lane(v, lig);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, __shfl_xor(a, 1, 64));
    a = fmaxf(a, __shfl_xor(a, 2, 64));
    a = fmaxf(a, __shfl_xor(a, 4, 64));
    uint16_t s16 = (a > 0.0f) ? f32_to_bf16(a * (1.0f / 31.0f)) : (uint16_t)0x3f80u;
    float sc = bf16_to_f32(s16);
    if (!(sc > 0.0f && isfinite(sc))) { s16 = (uint16_t)0x3f80u; sc = 1.0f; }
    sc16 = s16;
    const float inv = 1.0f / sc;
    uint32_t s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = (int)rintf(v[i] * inv);
        q = (q < -32) ? -32 : ((q > 31) ? 31 : q);
        s[i] = (uint32_t)(q + 32);
    }
    lo32 = s[0] | (s[1] << 6) | (s[2] << 12) | (s[3] << 18) | (s[4] << 24) | (s[5] << 30);
    hi16 = (uint16_t)((s[5] >> 2) | (s[6] << 4) | (s[7] << 10));
}

__device__ __forceinline__ void v10_wht6_unpack8_add(
    uint32_t lo_a, uint16_t hi_a, float sc_a,
    uint32_t lo_b, uint16_t hi_b, float sc_b,
    float out[8]) {
    auto u8 = [](uint32_t lo, uint16_t hi, float sc, float d[8]) {
        d[0] = (float)((int)(lo & 63u) - 32) * sc;
        d[1] = (float)((int)((lo >> 6) & 63u) - 32) * sc;
        d[2] = (float)((int)((lo >> 12) & 63u) - 32) * sc;
        d[3] = (float)((int)((lo >> 18) & 63u) - 32) * sc;
        d[4] = (float)((int)((lo >> 24) & 63u) - 32) * sc;
        d[5] = (float)((int)(((lo >> 30) & 3u) | (((uint32_t)hi & 15u) << 2)) - 32) * sc;
        d[6] = (float)((int)(((uint32_t)hi >> 4) & 63u) - 32) * sc;
        d[7] = (float)((int)(((uint32_t)hi >> 10) & 63u) - 32) * sc;
    };
    float va[8], vb[8];
    u8(lo_a, hi_a, sc_a, va);
    u8(lo_b, hi_b, sc_b, vb);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = va[i] + vb[i];
}

__device__ __forceinline__ void v10_wht4_pack8(
    float v[8], int lig, uint32_t& pk32, uint16_t& sc16) {
    v10_wht64_8lane(v, lig);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, __shfl_xor(a, 1, 64));
    a = fmaxf(a, __shfl_xor(a, 2, 64));
    a = fmaxf(a, __shfl_xor(a, 4, 64));
    uint16_t s16 = (a > 0.0f) ? f32_to_bf16(a * (1.0f / 7.0f)) : (uint16_t)0x3f80u;
    float sc = bf16_to_f32(s16);
    if (!(sc > 0.0f && isfinite(sc))) { s16 = (uint16_t)0x3f80u; sc = 1.0f; }
    sc16 = s16;
    const float inv = 1.0f / sc;
    uint32_t pk = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = (int)rintf(v[i] * inv);
        q = (q < -8) ? -8 : ((q > 7) ? 7 : q);
        pk |= (uint32_t)(q + 8) << (i * 4);
    }
    pk32 = pk;
}

__device__ __forceinline__ void v10_wht4_unpack8_add(
    uint32_t pk_a, float sc_a, uint32_t pk_b, float sc_b, float out[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float va = (float)((int)((pk_a >> (i * 4)) & 15u) - 8) * sc_a;
        const float vb = (float)((int)((pk_b >> (i * 4)) & 15u) - 8) * sc_b;
        out[i] = va + vb;
    }
}

__device__ __forceinline__ void v10_bf16x8_load(const uint4* ptr, float out[8]) {
    const uint4 v = *ptr;
    out[0] = bf16_to_f32((uint16_t)(v.x & 0xffffu)); out[1] = bf16_to_f32((uint16_t)(v.x >> 16));
    out[2] = bf16_to_f32((uint16_t)(v.y & 0xffffu)); out[3] = bf16_to_f32((uint16_t)(v.y >> 16));
    out[4] = bf16_to_f32((uint16_t)(v.z & 0xffffu)); out[5] = bf16_to_f32((uint16_t)(v.z >> 16));
    out[6] = bf16_to_f32((uint16_t)(v.w & 0xffffu)); out[7] = bf16_to_f32((uint16_t)(v.w >> 16));
}

/* Standalone TP2 WHT-64 6-bit all-reduce for flat BF16 buffers (numel % 1024 == 0, exact == 0). */
__global__ __launch_bounds__(256) void v10_ar_oneshot_2rank_bf16_wht6_kernel(
    const uint4* __restrict__ in4, uint4* __restrict__ out4,
    uint8_t* peer_base, uint8_t* my_base, uint8_t* local_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int n_chunks1024, size_t slot_bytes, unsigned int nbw) {
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int lig = lane & 7;
    const int gw = lane >> 3;

    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const size_t slot_off = (size_t)s_slot * slot_bytes;
    const size_t half_slot = (slot_bytes >> 1) & ~(size_t)15u;

    const size_t pay_bytes = ((size_t)n_chunks1024 * 192u * 4u + 15u) & ~(size_t)15u;
    uint32_t* const p_pay = reinterpret_cast<uint32_t*>(peer_base + slot_off);
    uint16_t* const p_sc  = reinterpret_cast<uint16_t*>(peer_base + slot_off + pay_bytes);
    const uint32_t* const m_pay = reinterpret_cast<const uint32_t*>(my_base + slot_off);
    const uint16_t* const m_sc  = reinterpret_cast<const uint16_t*>(my_base + slot_off + pay_bytes);
    uint32_t* const l_pay = reinterpret_cast<uint32_t*>(local_base + slot_off + half_slot);
    uint16_t* const l_sc  = reinterpret_cast<uint16_t*>(local_base + slot_off + half_slot + pay_bytes);

    const int c0 = (int)(((long long)b * n_chunks1024) / nb);
    const int c1 = (int)(((long long)(b + 1) * n_chunks1024) / nb);

    unsigned int h_put = 0u;
    for (int c = c0 + wave; c < c1; c += 4) {
        float v0[8], v1[8];
        v10_bf16x8_load(in4 + (size_t)c * 128u + (size_t)lane, v0);
        v10_bf16x8_load(in4 + (size_t)c * 128u + 64u + (size_t)lane, v1);
        uint32_t lo0, lo1; uint16_t hi0, hi1, sc0, sc1;
        v10_wht6_pack8(v0, lig, lo0, hi0, sc0);
        v10_wht6_pack8(v1, lig, lo1, hi1, sc1);
        const uint32_t w0 = lo0;
        const uint32_t w1 = (uint32_t)hi0 | (lo1 << 16);
        const uint32_t w2 = (lo1 >> 16) | ((uint32_t)hi1 << 16);
        const size_t base_w = (size_t)c * 192u;
        p_pay[base_w + 0u   + lane] = w0; l_pay[base_w + 0u   + lane] = w0;
        p_pay[base_w + 64u  + lane] = w1; l_pay[base_w + 64u  + lane] = w1;
        p_pay[base_w + 128u + lane] = w2; l_pay[base_w + 128u + lane] = w2;
        h_put += v10_archk_mix(w0, (unsigned)(base_w + 0u + lane))
               + v10_archk_mix(w1, (unsigned)(base_w + 64u + lane))
               + v10_archk_mix(w2, (unsigned)(base_w + 128u + lane));
        if (lig == 0) {
            const size_t sg = (size_t)c * 16u + (size_t)gw;
            p_sc[sg]      = sc0; l_sc[sg]      = sc0;
            p_sc[sg + 8u] = sc1; l_sc[sg + 8u] = sc1;
            h_put += v10_archk_mix((unsigned)sc0 | ((unsigned)sc1 << 16), (unsigned)sg);
        }
    }

    v10_archk_put(h_put, peer_flags, nbw, s_slot, (unsigned)b, sq);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        v10_store_sys_rel(&peer_flags[b], sq);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), sq)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    v10_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        for (int c = c0 + wave; c < c1; c += 4) {
            const size_t base_w = (size_t)c * 192u;
            h += v10_archk_mix(m_pay[base_w + 0u + lane],   (unsigned)(base_w + 0u + lane))
               + v10_archk_mix(m_pay[base_w + 64u + lane],  (unsigned)(base_w + 64u + lane))
               + v10_archk_mix(m_pay[base_w + 128u + lane], (unsigned)(base_w + 128u + lane));
            if (lig == 0) {
                const size_t sg = (size_t)c * 16u + (size_t)gw;
                h += v10_archk_mix((unsigned)m_sc[sg] | ((unsigned)m_sc[sg + 8u] << 16),
                                   (unsigned)sg);
            }
        }
    });

    auto pack_u4 = [](const float v[8]) -> uint4 {
        auto p2 = [](float a, float b) -> uint32_t {
            return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
        };
        return make_uint4(p2(v[0], v[1]), p2(v[2], v[3]), p2(v[4], v[5]), p2(v[6], v[7]));
    };

    for (int c = c0 + wave; c < c1; c += 4) {
        const size_t base_w = (size_t)c * 192u;
        const uint32_t pw0 = m_pay[base_w + 0u   + lane], lw0 = l_pay[base_w + 0u   + lane];
        const uint32_t pw1 = m_pay[base_w + 64u  + lane], lw1 = l_pay[base_w + 64u  + lane];
        const uint32_t pw2 = m_pay[base_w + 128u + lane], lw2 = l_pay[base_w + 128u + lane];
        const size_t sg = (size_t)c * 16u + (size_t)gw;
        const float psc0 = bf16_to_f32(m_sc[sg]),      lsc0 = bf16_to_f32(l_sc[sg]);
        const float psc1 = bf16_to_f32(m_sc[sg + 8u]), lsc1 = bf16_to_f32(l_sc[sg + 8u]);

        float v0[8], v1[8];
        v10_wht6_unpack8_add(lw0, (uint16_t)(lw1 & 0xffffu), lsc0,
                             pw0, (uint16_t)(pw1 & 0xffffu), psc0, v0);
        v10_wht6_unpack8_add((lw1 >> 16) | (lw2 << 16), (uint16_t)(lw2 >> 16), lsc1,
                             (pw1 >> 16) | (pw2 << 16), (uint16_t)(pw2 >> 16), psc1, v1);
        v10_wht64_8lane(v0, lig);
        v10_wht64_8lane(v1, lig);
        out4[(size_t)c * 128u + (size_t)lane]       = pack_u4(v0);
        out4[(size_t)c * 128u + 64u + (size_t)lane] = pack_u4(v1);
    }
}

/* Fused TP2 WHT-64 6-bit + Diff4Diff (arXiv:2611.36272) all-reduce + optional residual + RMSNorm + FWHT-128 i8g.
 * Uses wave-private LDS staging so EVERY PCIe BAR transfer (both 768B payload AND 32B scales!) is a
 * contiguous 128-bit uint4 burst, and stores local copy in L2-cached VRAM (my_local). */
template <bool WF32, bool RES, uint32_t THR, int WBITS = 6, uint32_t GROUP = 128u>
__global__ __launch_bounds__(THR) void v10_ar_rmsnorm_had_quant_i8g_wht6_kernel(
    uint16_t* x, uint16_t* res, const void* __restrict__ w,
    uint16_t* y, uint8_t* __restrict__ q, float* __restrict__ s,
    uint8_t* peer_base, uint8_t* my_base, uint8_t* local_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int M, uint32_t n, uint32_t nkb, float eps, float wadd,
    uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    size_t slot_bytes, unsigned int nbw,
    int q_align4, int q_align2, int use_diff4diff) {
    constexpr uint32_t kWaves = THR >> 6;
    __shared__ float lds[kWaves * 2u];
    __shared__ unsigned int s_seq, s_slot;
    /* Wave-private staging: 50 uint4s per wave = 48 payload + 2 scale uint4s (800B/wave -> 6.4 KiB for 8 waves).
     * Lockstep wave64 execution requires ZERO __syncthreads() for wave-private staging! */
    __shared__ __align__(16) uint32_t s_pkt[kWaves][200];

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const int lig = (int)(lane & 7u);
    const int gw  = (int)(lane >> 3);

    const int n_pairs = M >> 1;
    const int has_odd = M & 1;
    const int n_units = n_pairs + has_odd;
    const int u0 = (int)(((long long)b * n_units) / nb);
    const int u1 = (int)(((long long)(b + 1) * n_units) / nb);

    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const size_t slot_off  = (size_t)s_slot * slot_bytes;
    const size_t half_slot = (slot_bytes >> 1) & ~(size_t)15u;

    constexpr uint32_t kPairU4 = (WBITS == 4) ? 34u : 50u;
    constexpr uint32_t kOddU4  = (WBITS == 4) ? 17u : 25u;
    constexpr uint32_t kScOff  = (WBITS == 4) ? 128u : 192u;
    const uint32_t c512_per_row = n >> 9;
    const size_t pair_u4_total = (size_t)n_pairs * (size_t)c512_per_row * (size_t)kPairU4;
    uint4* const       p_pair4 = reinterpret_cast<uint4*>(peer_base + slot_off);
    const uint4* const m_pair4 = reinterpret_cast<const uint4*>(my_base + slot_off);
    uint4* const       l_pair4 = reinterpret_cast<uint4*>(local_base + slot_off + half_slot);
    uint4* const       p_odd4  = p_pair4 + pair_u4_total;
    const uint4* const m_odd4  = m_pair4 + pair_u4_total;
    uint4* const       l_odd4  = l_pair4 + pair_u4_total;

    const uint4* const x4 = reinterpret_cast<const uint4*>(x);
    const size_t row_u4 = (size_t)(n >> 3);
    uint32_t* const wpkt = s_pkt[wave];
    uint16_t* const wsc  = reinterpret_cast<uint16_t*>(wpkt + kScOff);

    /* Phase 1: Pack + blast 100% 128-bit uint4 PCIe bursts (payload + scales together!). */
    unsigned int h_put = 0u;
    for (int u = u0; u < u1; ++u) {
        if (u < n_pairs) {
            const int row0 = u * 2;
            const int row1 = row0 + 1;
            const uint4* const xr0 = x4 + (size_t)row0 * row_u4;
            const uint4* const xr1 = x4 + (size_t)row1 * row_u4;
            for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                float a[8], bv[8];
                v10_bf16x8_load(xr0 + (size_t)c * 64u + lane, a);
                v10_bf16x8_load(xr1 + (size_t)c * 64u + lane, bv);
                if (use_diff4diff) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float m = 0.5f * (a[i] + bv[i]);
                        const float d = 0.5f * (a[i] - bv[i]);
                        a[i]  = m;
                        bv[i] = d;
                    }
                }
                uint16_t sc0, sc1;
                if constexpr (WBITS == 4) {
                    uint32_t pk0, pk1;
                    v10_wht4_pack8(a,  lig, pk0, sc0);
                    v10_wht4_pack8(bv, lig, pk1, sc1);
                    wpkt[0u  + lane] = pk0;
                    wpkt[64u + lane] = pk1;
                } else {
                    uint32_t lo0, lo1; uint16_t hi0, hi1;
                    v10_wht6_pack8(a,  lig, lo0, hi0, sc0);
                    v10_wht6_pack8(bv, lig, lo1, hi1, sc1);
                    wpkt[0u   + lane] = lo0;
                    wpkt[64u  + lane] = (uint32_t)hi0 | (lo1 << 16);
                    wpkt[128u + lane] = (lo1 >> 16) | ((uint32_t)hi1 << 16);
                }
                if (lig == 0) {
                    wsc[gw]      = sc0;
                    wsc[gw + 8]  = sc1;
                }
                __builtin_amdgcn_wave_barrier();
                if (lane < kPairU4) {
                    const uint4 q4 = reinterpret_cast<const uint4*>(wpkt)[lane];
                    const size_t dst_u4 = ((size_t)u * (size_t)c512_per_row + (size_t)c) * (size_t)kPairU4 + lane;
                    p_pair4[dst_u4] = q4;
                    l_pair4[dst_u4] = q4;
                    h_put += v10_archk_u4(q4, (unsigned)dst_u4);
                }
                __builtin_amdgcn_wave_barrier();
            }
        } else {
            const int row = M - 1;
            const uint4* const xr = x4 + (size_t)row * row_u4;
            uint16_t* const wh = reinterpret_cast<uint16_t*>(wpkt);
            for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                float a[8];
                v10_bf16x8_load(xr + (size_t)c * 64u + lane, a);
                if constexpr (WBITS == 4) {
                    uint32_t pk0; uint16_t sc0;
                    v10_wht4_pack8(a, lig, pk0, sc0);
                    wpkt[lane] = pk0;
                    if (lig == 0) reinterpret_cast<uint16_t*>(wpkt + 64u)[gw] = sc0;
                } else {
                    uint32_t lo0; uint16_t hi0, sc0;
                    v10_wht6_pack8(a, lig, lo0, hi0, sc0);
                    wh[0u   + lane] = (uint16_t)(lo0 & 0xffffu);
                    wh[64u  + lane] = (uint16_t)(lo0 >> 16);
                    wh[128u + lane] = hi0;
                    if (lig == 0) wh[192u + gw] = sc0;
                }
                __builtin_amdgcn_wave_barrier();
                if (lane < kOddU4) {
                    const uint4 q4 = reinterpret_cast<const uint4*>(wpkt)[lane];
                    const size_t dst_u4 = (size_t)c * (size_t)kOddU4 + lane;
                    p_odd4[dst_u4] = q4;
                    l_odd4[dst_u4] = q4;
                    h_put += v10_archk_u4(q4, (unsigned)(pair_u4_total + dst_u4));
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
    }

    /* Per-block peer handshake + push integrity check. */
    v10_archk_put(h_put, peer_flags, nbw, s_slot, (unsigned)b, sq);
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        v10_store_sys_rel(&peer_flags[b], sq);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), sq)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    v10_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        for (int u = u0; u < u1; ++u) {
            if (u < n_pairs) {
                for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                    if (lane < kPairU4) {
                        const size_t src_u4 = ((size_t)u * (size_t)c512_per_row + (size_t)c) * (size_t)kPairU4 + lane;
                        h += v10_archk_u4(m_pair4[src_u4], (unsigned)src_u4);
                    }
                }
            } else {
                for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                    if (lane < kOddU4) {
                        const size_t src_u4 = (size_t)c * (size_t)kOddU4 + lane;
                        h += v10_archk_u4(m_odd4[src_u4], (unsigned)(pair_u4_total + src_u4));
                    }
                }
            }
        }
    });

    const bool rr_a16 = RES && ((((uintptr_t)res | ((size_t)r_ld * 2u)) & 15u) == 0u);
    auto pack_bf16x2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };
    auto commit_row8 = [&](int row, uint32_t g_u4, const float vals[8], float& ss) {
        uint16_t* const xr = x + (size_t)row * n;
        uint16_t* const rr = RES ? (res + (size_t)row * r_ld) : nullptr;
        uint32_t rws[4] = { 0u, 0u, 0u, 0u };
        if constexpr (RES) {
            if (rr_a16) {
                const uint4 rv4 = reinterpret_cast<const uint4*>(rr)[g_u4];
                rws[0] = rv4.x; rws[1] = rv4.y; rws[2] = rv4.z; rws[3] = rv4.w;
            } else {
                const uint32_t c0 = g_u4 << 3;
                rws[0] = pack_bf16x2(rr[c0 + 0], rr[c0 + 1]);
                rws[1] = pack_bf16x2(rr[c0 + 2], rr[c0 + 3]);
                rws[2] = pack_bf16x2(rr[c0 + 4], rr[c0 + 5]);
                rws[3] = pack_bf16x2(rr[c0 + 6], rr[c0 + 7]);
            }
        }
        uint32_t sws[4], hws[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t s0 = f32_to_bf16(vals[2 * k + 0]);
            const uint16_t s1 = f32_to_bf16(vals[2 * k + 1]);
            sws[k] = pack_bf16x2(s0, s1);
            uint16_t h0 = s0, h1 = s1;
            if constexpr (RES) {
                h0 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] & 0xffffu)) + bf16_to_f32(s0));
                h1 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] >> 16)) + bf16_to_f32(s1));
                hws[k] = pack_bf16x2(h0, h1);
            }
            const float v0 = bf16_to_f32(h0);
            const float v1 = bf16_to_f32(h1);
            ss = __builtin_fmaf(v0, v0, ss);
            ss = __builtin_fmaf(v1, v1, ss);
        }
        reinterpret_cast<uint4*>(xr)[g_u4] = make_uint4(sws[0], sws[1], sws[2], sws[3]);
        if constexpr (RES) {
            const uint4 hv4 = make_uint4(hws[0], hws[1], hws[2], hws[3]);
            if (rr_a16) {
                reinterpret_cast<uint4*>(rr)[g_u4] = hv4;
            } else {
                const uint32_t c0 = g_u4 << 3;
                rr[c0 + 0] = (uint16_t)(hws[0] & 0xffffu); rr[c0 + 1] = (uint16_t)(hws[0] >> 16);
                rr[c0 + 2] = (uint16_t)(hws[1] & 0xffffu); rr[c0 + 3] = (uint16_t)(hws[1] >> 16);
                rr[c0 + 4] = (uint16_t)(hws[2] & 0xffffu); rr[c0 + 5] = (uint16_t)(hws[2] >> 16);
                rr[c0 + 6] = (uint16_t)(hws[3] & 0xffffu); rr[c0 + 7] = (uint16_t)(hws[3] >> 16);
            }
        }
    };

    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    constexpr uint32_t kHalves = THR >> 5;
    const bool nr_a8 = (!RES) || rr_a16;
    const bool w_a16 = WF32 ? ((((uintptr_t)w) & 15u) == 0u)
                            : ((((uintptr_t)w) & 7u) == 0u);
    auto finish_norm_quant = [&](int row, float rs) {
        const uint16_t* const nr = RES ? (res + (size_t)row * r_ld) : (x + (size_t)row * n);
        uint16_t* const yr = y ? (y + (size_t)row * y_ld) : nullptr;
        uint8_t* __restrict__ qr = q + (size_t)row * q_ld;
        float*   __restrict__ sr = s + (size_t)row * s_ld;
        const bool yr_a8 = yr && ((((uintptr_t)yr | ((size_t)y_ld * 2u)) & 7u) == 0u);
        for (uint32_t g = hwave; g < nkb; g += kHalves) {
            const uint32_t c0 = g * kArNormGroup + hlane * 4u;
            float gv[4], xv[4];
            if (w_a16) {
                if constexpr (WF32) {
                    const float4 gw = reinterpret_cast<const float4*>((const float*)w + c0)[0];
                    gv[0] = gw.x; gv[1] = gw.y; gv[2] = gw.z; gv[3] = gw.w;
                } else {
                    const v10_u32x2 gw = reinterpret_cast<const v10_u32x2*>((const uint16_t*)w + c0)[0];
                    gv[0] = bf16w_lo(gw.x); gv[1] = bf16w_hi(gw.x);
                    gv[2] = bf16w_lo(gw.y); gv[3] = bf16w_hi(gw.y);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = c0 + (uint32_t)j;
                    gv[j] = WF32 ? ldg_f32((const float*)w + c)
                                 : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + c));
                }
            }
            if (nr_a8) {
                const v10_u32x2 xw = *(const v10_u32x2*)(nr + c0);
                xv[0] = bf16w_lo(xw.x); xv[1] = bf16w_hi(xw.x);
                xv[2] = bf16w_lo(xw.y); xv[3] = bf16w_hi(xw.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] = bf16_to_f32(nr[c0 + (uint32_t)j]);
            }
            float v[4];
            uint16_t hs[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                hs[j] = f32_to_bf16(xv[j] * rs * (gv[j] + wadd));
                v[j]  = bf16_to_f32(hs[j]);
            }
            if (yr) {
                if (yr_a8) {
                    *(v10_u32x2*)(yr + c0) = v10_u32x2{
                        pack_bf16x2(hs[0], hs[1]), pack_bf16x2(hs[2], hs[3])
                    };
                } else {
                    yr[c0 + 0u] = hs[0]; yr[c0 + 1u] = hs[1];
                    yr[c0 + 2u] = hs[2]; yr[c0 + 3u] = hs[3];
                }
            }
            if constexpr (GROUP == 256u)
                v10_ar_had_quant_g256_wave64(v, qr, sr, g >> 1, lane, q_align4 != 0);
            else
                v10_ar_had_quant_half32(v, qr, sr, g, hlane, q_align4 != 0);
        }
    };

    /* Phase 2: Coalesced 128-bit uint4 peer/local read -> IWHT-64 -> inverse Diff4Diff -> fused RMSNorm+FWHT-128. */
    for (int u = u0; u < u1; ++u) {
        if (u < n_pairs) {
            const int row0 = u * 2;
            const int row1 = row0 + 1;
            float ss0 = 0.0f, ss1 = 0.0f;
            for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                const size_t src_u4 = ((size_t)u * (size_t)c512_per_row + (size_t)c) * (size_t)kPairU4;
                if (lane < kPairU4) reinterpret_cast<uint4*>(wpkt)[lane] = m_pair4[src_u4 + lane];
                __builtin_amdgcn_wave_barrier();
                const uint32_t pw0 = wpkt[0u + lane], pw1 = wpkt[64u + lane];
                const uint32_t pw2 = (WBITS == 6) ? wpkt[128u + lane] : 0u;
                const float psc0 = bf16_to_f32(wsc[gw]), psc1 = bf16_to_f32(wsc[gw + 8]);
                __builtin_amdgcn_wave_barrier();
                if (lane < kPairU4) reinterpret_cast<uint4*>(wpkt)[lane] = l_pair4[src_u4 + lane];
                __builtin_amdgcn_wave_barrier();
                const uint32_t lw0 = wpkt[0u + lane], lw1 = wpkt[64u + lane];
                const uint32_t lw2 = (WBITS == 6) ? wpkt[128u + lane] : 0u;
                const float lsc0 = bf16_to_f32(wsc[gw]), lsc1 = bf16_to_f32(wsc[gw + 8]);
                __builtin_amdgcn_wave_barrier();

                float v0[8], v1[8];
                if constexpr (WBITS == 4) {
                    v10_wht4_unpack8_add(lw0, lsc0, pw0, psc0, v0);
                    v10_wht4_unpack8_add(lw1, lsc1, pw1, psc1, v1);
                } else {
                    v10_wht6_unpack8_add(lw0, (uint16_t)(lw1 & 0xffffu), lsc0,
                                         pw0, (uint16_t)(pw1 & 0xffffu), psc0, v0);
                    v10_wht6_unpack8_add((lw1 >> 16) | (lw2 << 16), (uint16_t)(lw2 >> 16), lsc1,
                                         (pw1 >> 16) | (pw2 << 16), (uint16_t)(pw2 >> 16), psc1, v1);
                }
                v10_wht64_8lane(v0, lig);
                v10_wht64_8lane(v1, lig);
                if (use_diff4diff) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float x0v = v0[i] + v1[i];
                        const float x1v = v0[i] - v1[i];
                        v0[i] = x0v;
                        v1[i] = x1v;
                    }
                }
                const uint32_t g_u4 = c * 64u + lane;
                commit_row8(row0, g_u4, v0, ss0);
                commit_row8(row1, g_u4, v1, ss1);
            }
            /* Fused 1-barrier block_sum for both ss0 and ss1! */
            ss0 = wave_sum(ss0);
            ss1 = wave_sum(ss1);
            if (lane == 0u) { lds[wave] = ss0; lds[kWaves + wave] = ss1; }
            __syncthreads();
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < kWaves; ++k) { tot0 += lds[k]; tot1 += lds[kWaves + k]; }
            const float rs0 = rsqrtf(tot0 / (float)n + eps);
            const float rs1 = rsqrtf(tot1 / (float)n + eps);
            finish_norm_quant(row0, rs0);
            finish_norm_quant(row1, rs1);
        } else {
            const int row = M - 1;
            float ss = 0.0f;
            uint16_t* const wh = reinterpret_cast<uint16_t*>(wpkt);
            for (uint32_t c = wave; c < c512_per_row; c += kWaves) {
                const size_t src_u4 = (size_t)c * (size_t)kOddU4;
                float v0[8];
                if constexpr (WBITS == 4) {
                    if (lane < kOddU4) reinterpret_cast<uint4*>(wpkt)[lane] = m_odd4[src_u4 + lane];
                    __builtin_amdgcn_wave_barrier();
                    const uint32_t ppk = wpkt[lane];
                    const float psc = bf16_to_f32(reinterpret_cast<const uint16_t*>(wpkt + 64u)[gw]);
                    __builtin_amdgcn_wave_barrier();
                    if (lane < kOddU4) reinterpret_cast<uint4*>(wpkt)[lane] = l_odd4[src_u4 + lane];
                    __builtin_amdgcn_wave_barrier();
                    const uint32_t lpk = wpkt[lane];
                    const float lsc = bf16_to_f32(reinterpret_cast<const uint16_t*>(wpkt + 64u)[gw]);
                    __builtin_amdgcn_wave_barrier();
                    v10_wht4_unpack8_add(lpk, lsc, ppk, psc, v0);
                } else {
                    if (lane < kOddU4) reinterpret_cast<uint4*>(wpkt)[lane] = m_odd4[src_u4 + lane];
                    __builtin_amdgcn_wave_barrier();
                    const uint32_t plo = (uint32_t)wh[lane] | ((uint32_t)wh[64u + lane] << 16);
                    const uint16_t phi = wh[128u + lane];
                    const float psc = bf16_to_f32(wh[192u + gw]);
                    __builtin_amdgcn_wave_barrier();
                    if (lane < kOddU4) reinterpret_cast<uint4*>(wpkt)[lane] = l_odd4[src_u4 + lane];
                    __builtin_amdgcn_wave_barrier();
                    const uint32_t llo = (uint32_t)wh[lane] | ((uint32_t)wh[64u + lane] << 16);
                    const uint16_t lhi = wh[128u + lane];
                    const float lsc = bf16_to_f32(wh[192u + gw]);
                    __builtin_amdgcn_wave_barrier();
                    v10_wht6_unpack8_add(llo, lhi, lsc, plo, phi, psc, v0);
                }
                v10_wht64_8lane(v0, lig);
                commit_row8(row, c * 64u + lane, v0, ss);
            }
            const float rs = rsqrtf(block_sum<THR>(ss, lds) / (float)n + eps);
            finish_norm_quant(row, rs);
        }
        if (u + 1 < u1) __syncthreads();
    }
}

/* Fused TP2 exact bf16 all-reduce + optional residual add + RMSNorm + FWHT-128 + symmetric i8g.
 * Partitioned by WHOLE ROWS [r0, r1) per block so each block has one peer flag and owns every
 * row it reduces and normalises. Supports both P2P uncached VRAM and host-mailbox VRAM staging.
 * Note: x, res, and y omit __restrict__ so aliasing (out_bf16 == x or out_bf16 == res) is safe. */
template <bool WF32, bool RES, uint32_t THR, uint32_t GROUP = 128u>
__global__ __launch_bounds__(THR) void v10_ar_rmsnorm_had_quant_i8g_kernel(
    uint16_t* x, uint16_t* res, const void* __restrict__ w,
    uint16_t* y, uint8_t* __restrict__ q, float* __restrict__ s,
    uint4* peer_base, const uint4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int M, uint32_t n, uint32_t nkb, float eps, float wadd,
    uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int slot_stride16, int rank, unsigned int nbw, uintptr_t stage,
    int q_align4, int q_align2) {
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long long)b * M) / nb);
    const int r1 = (int)(((long long)(b + 1) * M) / nb);

    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int slot = (int)s_slot;

    uint4* const ps = peer_base + (size_t)slot * (size_t)slot_stride16;
    const uint4* ms = my_base + (size_t)slot * (size_t)slot_stride16;
    const intptr_t md = v10_archk_md(stage, my_base);

    /* Push this block's rows [r0, r1) into peer's slot as 16B words (n % 128 == 0 => n % 8 == 0). */
    const int wpr = (int)(n >> 3);
    const int wstart = r0 * wpr;
    const int wend = r1 * wpr;
    const uint4* const in4 = reinterpret_cast<const uint4*>(x);
    unsigned int hck = 0u;
    for (int k = wstart + (int)tid; k < wend; k += (int)THR) {
        const uint4 v = in4[k];
        ps[k] = v;
        hck += v10_archk_u4(v, 4u * (unsigned)k);
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, sq);
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        v10_store_sys_rel(&peer_flags[b], sq);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), sq)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, sq, [&](unsigned int& h) {
        for (int k = wstart + (int)tid; k < wend; k += (int)THR)
            h += v10_archk_u4(v10_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    ms = v10_archk_moved(ms, md);

    const uint16_t* const peer_u16 = reinterpret_cast<const uint16_t*>(ms);
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    constexpr uint32_t kHalves = THR >> 5;
    const uint32_t n8 = n >> 3;
    const bool rr_a16 = RES && ((((uintptr_t)res | ((size_t)r_ld * 2u)) & 15u) == 0u);
    auto pack_bf16x2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };

    for (int row = r0; row < r1; ++row) {
        uint16_t*       xr = x + (size_t)row * n;
        const uint16_t* pr = peer_u16 + (size_t)row * n;
        uint16_t*       rr = RES ? (res + (size_t)row * r_ld) : nullptr;
        const uint16_t* nr = RES ? rr : xr;
        uint16_t*       yr = y ? (y + (size_t)row * y_ld) : nullptr;
        uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
        float*    __restrict__ sr = s + (size_t)row * s_ld;

        /* Pass 1: 16-byte vectorized uncached peer read + ascending-rank bf16 sum + optional res. */
        uint4*       xr4 = reinterpret_cast<uint4*>(xr);
        const uint4* pr4 = reinterpret_cast<const uint4*>(pr);
        float ss = 0.0f;
        for (uint32_t g = tid; g < n8; g += THR) {
            const uint4 lv4 = xr4[g];
            const uint4 pv4 = pr4[g];
            const uint32_t lws[4] = { lv4.x, lv4.y, lv4.z, lv4.w };
            const uint32_t pws[4] = { pv4.x, pv4.y, pv4.z, pv4.w };
            uint32_t rws[4] = { 0u, 0u, 0u, 0u };
            if constexpr (RES) {
                if (rr_a16) {
                    const uint4 rv4 = reinterpret_cast<const uint4*>(rr)[g];
                    rws[0] = rv4.x; rws[1] = rv4.y; rws[2] = rv4.z; rws[3] = rv4.w;
                } else {
                    const uint32_t c0 = g << 3;
                    rws[0] = pack_bf16x2(rr[c0 + 0], rr[c0 + 1]);
                    rws[1] = pack_bf16x2(rr[c0 + 2], rr[c0 + 3]);
                    rws[2] = pack_bf16x2(rr[c0 + 4], rr[c0 + 5]);
                    rws[3] = pack_bf16x2(rr[c0 + 6], rr[c0 + 7]);
                }
            }
            uint32_t sws[4], hws[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float l0 = bf16_to_f32((uint16_t)(lws[k] & 0xffffu));
                const float p0 = bf16_to_f32((uint16_t)(pws[k] & 0xffffu));
                const float l1 = bf16_to_f32((uint16_t)(lws[k] >> 16));
                const float p1 = bf16_to_f32((uint16_t)(pws[k] >> 16));
                const uint16_t s0 = f32_to_bf16((rank == 0) ? (l0 + p0) : (p0 + l0));
                const uint16_t s1 = f32_to_bf16((rank == 0) ? (l1 + p1) : (p1 + l1));
                sws[k] = pack_bf16x2(s0, s1);
                uint16_t h0 = s0, h1 = s1;
                if constexpr (RES) {
                    h0 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] & 0xffffu)) + bf16_to_f32(s0));
                    h1 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] >> 16)) + bf16_to_f32(s1));
                    hws[k] = pack_bf16x2(h0, h1);
                }
                const float v0 = bf16_to_f32(h0);
                const float v1 = bf16_to_f32(h1);
                ss = __builtin_fmaf(v0, v0, ss);
                ss = __builtin_fmaf(v1, v1, ss);
            }
            xr4[g] = make_uint4(sws[0], sws[1], sws[2], sws[3]);
            if constexpr (RES) {
                const uint4 hv4 = make_uint4(hws[0], hws[1], hws[2], hws[3]);
                if (rr_a16) {
                    reinterpret_cast<uint4*>(rr)[g] = hv4;
                } else {
                    const uint32_t c0 = g << 3;
                    rr[c0 + 0] = (uint16_t)(hws[0] & 0xffffu); rr[c0 + 1] = (uint16_t)(hws[0] >> 16);
                    rr[c0 + 2] = (uint16_t)(hws[1] & 0xffffu); rr[c0 + 3] = (uint16_t)(hws[1] >> 16);
                    rr[c0 + 4] = (uint16_t)(hws[2] & 0xffffu); rr[c0 + 5] = (uint16_t)(hws[2] >> 16);
                    rr[c0 + 6] = (uint16_t)(hws[3] & 0xffffu); rr[c0 + 7] = (uint16_t)(hws[3] >> 16);
                }
            }
        }
        /* block_sum runs __syncthreads(), publishing pass-1 x/res stores to pass 2. */
        const float rs = rsqrtf(block_sum<THR>(ss, lds) / (float)n + eps);

        /* Pass 2: RMSNorm (bf16 rounded) -> optional unrotated out_bf16 -> FWHT-128 -> i8g. */
        bool single_g128 = false;
        if constexpr (GROUP == 128u) {
            if (nkb == 1u) {
                single_g128 = true;
                if ((tid >> 6) == 0u) {
                    const uint32_t lane = tid & (kWave - 1u);
                    const uint32_t c0   = lane * 2u;
                    float v[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t c  = c0 + (uint32_t)j;
                        const float    gv = WF32 ? ldg_f32((const float*)w + c)
                                                 : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + c));
                        const float    xv = bf16_to_f32(nr[c]);
                        const uint16_t h  = f32_to_bf16(xv * rs * (gv + wadd));
                        if (yr) yr[c] = h;
                        v[j] = bf16_to_f32(h);
                    }
                    v10_ar_had_quant_wave64(v, qr, sr, 0u, lane, q_align2 != 0);
                }
            }
        }
        if (!single_g128) {
            const bool nr_a8 = (!RES) || rr_a16;
            const bool w_a16 = WF32 ? ((((uintptr_t)w) & 15u) == 0u)
                                    : ((((uintptr_t)w) & 7u) == 0u);
            const bool yr_a8 = yr && ((((uintptr_t)yr | ((size_t)y_ld * 2u)) & 7u) == 0u);
            for (uint32_t g = hwave; g < nkb; g += kHalves) {
                const uint32_t c0 = g * kArNormGroup + hlane * 4u;
                float gv[4], xv[4];
                if (w_a16) {
                    if constexpr (WF32) {
                        const float4 gw = reinterpret_cast<const float4*>((const float*)w + c0)[0];
                        gv[0] = gw.x; gv[1] = gw.y; gv[2] = gw.z; gv[3] = gw.w;
                    } else {
                        const v10_u32x2 gw = reinterpret_cast<const v10_u32x2*>(
                            (const uint16_t*)w + c0)[0];
                        gv[0] = bf16w_lo(gw.x); gv[1] = bf16w_hi(gw.x);
                        gv[2] = bf16w_lo(gw.y); gv[3] = bf16w_hi(gw.y);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t c = c0 + (uint32_t)j;
                        gv[j] = WF32 ? ldg_f32((const float*)w + c)
                                     : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + c));
                    }
                }
                if (nr_a8) {
                    const v10_u32x2 xw = *(const v10_u32x2*)(nr + c0);
                    xv[0] = bf16w_lo(xw.x); xv[1] = bf16w_hi(xw.x);
                    xv[2] = bf16w_lo(xw.y); xv[3] = bf16w_hi(xw.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) xv[j] = bf16_to_f32(nr[c0 + (uint32_t)j]);
                }
                float v[4];
                uint16_t hs[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hs[j] = f32_to_bf16(xv[j] * rs * (gv[j] + wadd));
                    v[j]  = bf16_to_f32(hs[j]);
                }
                if (yr) {
                    if (yr_a8) {
                        *(v10_u32x2*)(yr + c0) = v10_u32x2{
                            pack_bf16x2(hs[0], hs[1]), pack_bf16x2(hs[2], hs[3])
                        };
                    } else {
                        yr[c0 + 0u] = hs[0]; yr[c0 + 1u] = hs[1];
                        yr[c0 + 2u] = hs[2]; yr[c0 + 3u] = hs[3];
                    }
                }
                if constexpr (GROUP == 256u)
                    v10_ar_had_quant_g256_wave64(v, qr, sr, g >> 1, tid & (kWave - 1u), q_align4 != 0);
                else
                    v10_ar_had_quant_half32(v, qr, sr, g, hlane, q_align4 != 0);
            }
        }

        /* Synchronise before the next row reuses lds[]. */
        __syncthreads();
    }
}

/* Self-inverse step-order permutation matching v10_quant_i8.hip (swaps bits 2 and 3). */
__device__ __forceinline__ uint32_t v10_ar_i8_step_pos(uint32_t c) {
    return (c & ~12u) | ((c & 4u) << 1) | ((c & 8u) >> 1);
}

__device__ __forceinline__ float v10_ar_gain(const void* w, uint32_t i, bool wf32) {
    return wf32 ? ldg_f32(static_cast<const float*>(w) + i)
                : bf16_to_f32(static_cast<uint16_t>(ldg_u16(static_cast<const uint16_t*>(w) + i)));
}

__device__ __forceinline__ float v10_ar_scalar(const void* sc, uint32_t sc_f32) {
    return sc_f32 ? ldg_f32(static_cast<const float*>(sc))
                  : bf16_to_f32(static_cast<uint16_t>(ldg_u16(static_cast<const uint16_t*>(sc))));
}

/* Fused TP2 exact bf16 all-reduce + Gemma 4 sandwich-norm junction ([post-norm + residual add +
 * layer scalar] + RMSNorm) + optional step-order per-row symmetric int8 quantiser (QUANT). */
template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool QUANT = true>
__global__ __launch_bounds__(THR) void v10_ar_rmsnorm_quant_i8_kernel(
    uint16_t* x, uint16_t* res, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, uint32_t sc_f32,
    signed char* __restrict__ q, float* __restrict__ S, uint16_t* yo,
    uint4* peer_base, const uint4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int M, uint32_t n, float eps, float wadd, uint32_t r_ld, uint32_t y_ld,
    int slot_stride16, int rank, unsigned int nbw, uintptr_t stage) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kWave], l2[THR / kWave], lm[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long long)b * M) / nb);
    const int r1 = (int)(((long long)(b + 1) * M) / nb);

    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int slot = (int)s_slot;

    uint4* const ps = peer_base + (size_t)slot * (size_t)slot_stride16;
    const uint4* ms = my_base + (size_t)slot * (size_t)slot_stride16;
    const intptr_t md = v10_archk_md(stage, my_base);

    const int wpr = (int)(n >> 3);
    const int wstart = r0 * wpr;
    const int wend = r1 * wpr;
    const uint4* const in4 = reinterpret_cast<const uint4*>(x);
    unsigned int hck = 0u;
    for (int k = wstart + (int)tid; k < wend; k += (int)THR) {
        const uint4 v = in4[k];
        ps[k] = v;
        hck += v10_archk_u4(v, 4u * (unsigned)k);
    }

    v10_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, sq);
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        v10_store_sys_rel(&peer_flags[b], sq);
        unsigned long long z = 0ULL;
        while (v10_ar_seq_behind(v10_load_sys_acq(&my_flags[b]), sq)) {
            if (++z > kArSpinMax) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

    v10_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, sq, [&](unsigned int& h) {
        for (int k = wstart + (int)tid; k < wend; k += (int)THR)
            h += v10_archk_u4(v10_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    ms = v10_archk_moved(ms, md);

    const uint16_t* const peer_u16 = reinterpret_cast<const uint16_t*>(ms);
    const float sv = SCL ? v10_ar_scalar(sc, sc_f32) : 1.0f;
    const uint32_t n8 = n >> 3;
    const uint32_t n16 = n >> 4;
    const bool rr_a16 = RES && ((((uintptr_t)res | ((size_t)r_ld * 2u)) & 15u) == 0u);
    const bool yr_a16 = (yo != nullptr) && ((((uintptr_t)yo | ((size_t)y_ld * 2u)) & 15u) == 0u);
    const bool q_a16  = ((((uintptr_t)q | (size_t)n) & 15u) == 0u);

    auto pack_bf16x2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };
    auto pack_i8x4 = [](int a0, int a1, int a2, int a3) -> uint32_t {
        return ((uint32_t)(uint8_t)(int8_t)a0) |
               ((uint32_t)(uint8_t)(int8_t)a1 << 8) |
               ((uint32_t)(uint8_t)(int8_t)a2 << 16) |
               ((uint32_t)(uint8_t)(int8_t)a3 << 24);
    };

    for (int row = r0; row < r1; ++row) {
        uint16_t*       xr = x + (size_t)row * n;
        const uint16_t* pr = peer_u16 + (size_t)row * n;
        uint16_t*       rr = RES ? (res + (size_t)row * r_ld) : nullptr;
        uint16_t*       yr = yo ? (yo + (size_t)row * y_ld) : nullptr;
        signed char* __restrict__ qr = q + (size_t)row * n;

        uint4*       xr4 = reinterpret_cast<uint4*>(xr);
        const uint4* pr4 = reinterpret_cast<const uint4*>(pr);
        uint4*       yb4 = reinterpret_cast<uint4*>(ybuf);

        /* Pass 1: 16-byte vectorized uncached peer read + exact rank-ordered bf16 add. */
        float ss1 = 0.0f;
        for (uint32_t g = tid; g < n8; g += THR) {
            const uint4 lv4 = xr4[g];
            const uint4 pv4 = pr4[g];
            const uint32_t lws[4] = { lv4.x, lv4.y, lv4.z, lv4.w };
            const uint32_t pws[4] = { pv4.x, pv4.y, pv4.z, pv4.w };
            uint32_t ows[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float l0 = bf16_to_f32((uint16_t)(lws[k] & 0xffffu));
                const float p0 = bf16_to_f32((uint16_t)(pws[k] & 0xffffu));
                const float l1 = bf16_to_f32((uint16_t)(lws[k] >> 16));
                const float p1 = bf16_to_f32((uint16_t)(pws[k] >> 16));
                const uint16_t a0 = f32_to_bf16((rank == 0) ? (l0 + p0) : (p0 + l0));
                const uint16_t a1 = f32_to_bf16((rank == 0) ? (l1 + p1) : (p1 + l1));
                ows[k] = pack_bf16x2(a0, a1);
                if constexpr (POST) {
                    const float f0 = bf16_to_f32(a0);
                    const float f1 = bf16_to_f32(a1);
                    ss1 = __builtin_fmaf(f0, f0, ss1);
                    ss1 = __builtin_fmaf(f1, f1, ss1);
                }
            }
            const uint4 ov4 = make_uint4(ows[0], ows[1], ows[2], ows[3]);
            xr4[g] = ov4;
            yb4[g] = ov4;
        }
        float s1 = 0.0f;
        if constexpr (POST) s1 = rsqrtf(block_sum<THR>(ss1, l1) / (float)n + eps);

        /* Pass 2: optional post-norm + residual add + layer scalar, vectorized over 8 bf16/iter. */
        float ss2 = 0.0f;
        for (uint32_t g = tid; g < n8; g += THR) {
            const uint4 vv4 = yb4[g];
            const uint32_t vws[4] = { vv4.x, vv4.y, vv4.z, vv4.w };
            uint32_t rws[4] = { 0u, 0u, 0u, 0u };
            if constexpr (RES) {
                if (rr_a16) {
                    const uint4 rv4 = reinterpret_cast<const uint4*>(rr)[g];
                    rws[0] = rv4.x; rws[1] = rv4.y; rws[2] = rv4.z; rws[3] = rv4.w;
                } else {
                    const uint32_t c0 = g << 3;
                    rws[0] = pack_bf16x2(rr[c0 + 0], rr[c0 + 1]);
                    rws[1] = pack_bf16x2(rr[c0 + 2], rr[c0 + 3]);
                    rws[2] = pack_bf16x2(rr[c0 + 4], rr[c0 + 5]);
                    rws[3] = pack_bf16x2(rr[c0 + 6], rr[c0 + 7]);
                }
            }
            uint32_t ows[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint16_t v0 = (uint16_t)(vws[k] & 0xffffu);
                uint16_t v1 = (uint16_t)(vws[k] >> 16);
                if constexpr (RES) {
                    const uint32_t c0 = (g << 3) + (uint32_t)(k << 1);
                    if constexpr (POST) {
                        v0 = f32_to_bf16(bf16_to_f32(v0) * s1 * (v10_ar_gain(wp, c0 + 0u, WF32) + wadd));
                        v1 = f32_to_bf16(bf16_to_f32(v1) * s1 * (v10_ar_gain(wp, c0 + 1u, WF32) + wadd));
                    }
                    v0 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] & 0xffffu)) + bf16_to_f32(v0));
                    v1 = f32_to_bf16(bf16_to_f32((uint16_t)(rws[k] >> 16)) + bf16_to_f32(v1));
                    if constexpr (SCL) {
                        v0 = f32_to_bf16(bf16_to_f32(v0) * sv);
                        v1 = f32_to_bf16(bf16_to_f32(v1) * sv);
                    }
                }
                ows[k] = pack_bf16x2(v0, v1);
                const float f0 = bf16_to_f32(v0);
                const float f1 = bf16_to_f32(v1);
                ss2 = __builtin_fmaf(f0, f0, ss2);
                ss2 = __builtin_fmaf(f1, f1, ss2);
            }
            if constexpr (RES) {
                const uint4 ov4 = make_uint4(ows[0], ows[1], ows[2], ows[3]);
                yb4[g] = ov4;
                if (rr_a16) {
                    reinterpret_cast<uint4*>(rr)[g] = ov4;
                } else {
                    const uint32_t c0 = g << 3;
                    rr[c0 + 0] = (uint16_t)(ows[0] & 0xffffu); rr[c0 + 1] = (uint16_t)(ows[0] >> 16);
                    rr[c0 + 2] = (uint16_t)(ows[1] & 0xffffu); rr[c0 + 3] = (uint16_t)(ows[1] >> 16);
                    rr[c0 + 4] = (uint16_t)(ows[2] & 0xffffu); rr[c0 + 5] = (uint16_t)(ows[2] >> 16);
                    rr[c0 + 6] = (uint16_t)(ows[3] & 0xffffu); rr[c0 + 7] = (uint16_t)(ows[3] >> 16);
                }
            }
        }
        const float s2 = rsqrtf(block_sum<THR>(ss2, l2) / (float)n + eps);

        /* Pass 3: RMSNorm (+ absmax when QUANT), vectorized 8 bf16/iter. */
        float am = 0.0f;
        for (uint32_t g = tid; g < n8; g += THR) {
            const uint4 vv4 = yb4[g];
            const uint32_t vws[4] = { vv4.x, vv4.y, vv4.z, vv4.w };
            uint32_t ows[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t c0 = (g << 3) + (uint32_t)(k << 1);
                const uint16_t y0 = f32_to_bf16(bf16_to_f32((uint16_t)(vws[k] & 0xffffu)) * s2 *
                                                (v10_ar_gain(w, c0 + 0u, WF32) + wadd));
                const uint16_t y1 = f32_to_bf16(bf16_to_f32((uint16_t)(vws[k] >> 16)) * s2 *
                                                (v10_ar_gain(w, c0 + 1u, WF32) + wadd));
                ows[k] = pack_bf16x2(y0, y1);
                if constexpr (QUANT) {
                    am = fmaxf(am, fabsf(bf16_to_f32(y0)));
                    am = fmaxf(am, fabsf(bf16_to_f32(y1)));
                }
            }
            const uint4 ov4 = make_uint4(ows[0], ows[1], ows[2], ows[3]);
            if constexpr (QUANT) yb4[g] = ov4;
            if (yr) {
                if (yr_a16) {
                    reinterpret_cast<uint4*>(yr)[g] = ov4;
                } else {
                    const uint32_t c0 = g << 3;
                    yr[c0 + 0] = (uint16_t)(ows[0] & 0xffffu); yr[c0 + 1] = (uint16_t)(ows[0] >> 16);
                    yr[c0 + 2] = (uint16_t)(ows[1] & 0xffffu); yr[c0 + 3] = (uint16_t)(ows[1] >> 16);
                    yr[c0 + 4] = (uint16_t)(ows[2] & 0xffffu); yr[c0 + 5] = (uint16_t)(ows[2] >> 16);
                    yr[c0 + 6] = (uint16_t)(ows[3] & 0xffffu); yr[c0 + 7] = (uint16_t)(ows[3] >> 16);
                }
            }
        }

        if constexpr (QUANT) {
            const float scale = fmaxf(block_max<THR>(am, lm), 1e-8f) / 127.0f;
            const float inv = 1.0f / scale;
            if (tid == 0u) S[row] = scale;

            /* Pass 4: step-order i8 quant (bits 2 & 3 swapped -> swap 4-byte lanes 1 & 2 inside
             * each 16-element group) with single 16-byte coalesced store. */
            if (q_a16) {
                uint4* qr4 = reinterpret_cast<uint4*>(qr);
                for (uint32_t g = tid; g < n16; g += THR) {
                    const uint4 a = yb4[2u * g + 0u];
                    const uint4 b = yb4[2u * g + 1u];
                    const uint32_t p0 = pack_i8x4(
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.x & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.x >> 16)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.y & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.y >> 16)) * inv));
                    const uint32_t p1 = pack_i8x4(
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.z & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.z >> 16)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.w & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(a.w >> 16)) * inv));
                    const uint32_t p2 = pack_i8x4(
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.x & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.x >> 16)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.y & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.y >> 16)) * inv));
                    const uint32_t p3 = pack_i8x4(
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.z & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.z >> 16)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.w & 0xffffu)) * inv),
                        f32_to_i8_rtne(bf16_to_f32((uint16_t)(b.w >> 16)) * inv));
                    qr4[g] = make_uint4(p0, p2, p1, p3);
                }
            } else {
                for (uint32_t i = tid; i < n; i += THR) {
                    const uint32_t src = v10_ar_i8_step_pos(i);
                    qr[i] = (signed char)f32_to_i8_rtne(bf16_to_f32(ybuf[src]) * inv);
                }
            }
        }

        __syncthreads();
    }
}

/* ================================================================== host rendezvous & instance cache */

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int       arrived              = 0;
    int       epoch                = 0;
    int       dev[kMaxRanks]       = { 0, 0 };
    int       host_req[kMaxRanks]  = { 0, 0 };
    int       p2p_ok[kMaxRanks]    = { 0, 0 };
    uintptr_t scratch[kMaxRanks]   = { 0, 0 };
    uintptr_t flags[kMaxRanks]     = { 0, 0 };
    int       failed[kMaxRanks]    = { 0, 0 };
};

std::mutex                                       g_rv_mu;
std::map<long long, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    std::unique_ptr<Rendezvous>& r = g_rvs[group];
    if (!r) r.reset(new Rendezvous());
    return *r;
}

int rv_barrier(Rendezvous& rv, int world) {
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    if (++rv.arrived == world) {
        rv.arrived = 0;
        ++rv.epoch;
        rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) --rv.arrived;
    return ok ? RAD_OK : RAD_E_STATE;
}

struct ArInst {
    int       rank         = 0;
    int       world        = 0;
    long long group        = 0;
    uintptr_t my_scratch   = 0;
    uintptr_t my_flags     = 0;
    uintptr_t my_seq       = 0;
    uintptr_t my_stage     = 0;
    mutable uintptr_t my_local = 0;
    uintptr_t peer_scratch = 0;
    uintptr_t peer_flags   = 0;
    long      slot_bytes   = 0;
    long      slot16       = 0;
    long      max_numel    = 0;
    int       esize        = 2;
    int       dtype_code   = 0; /* 0 bf16, 1 f16, 2 f32/u32/i32 */
    int       max_blocks   = kArMaxBlocks;
    int       nb_cap       = 24;
    int       host         = 0; /* 0 fine-grained VRAM P2P, 1 pinned host mailbox + VRAM stage */
};

long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

int ar_dtype_code(const char* s, int* esize_out) {
    if (!s) return -1;
    if (std::strcmp(s, "bf16") == 0) { *esize_out = 2; return 0; }
    if (std::strcmp(s, "f16") == 0 || std::strcmp(s, "fp16") == 0) { *esize_out = 2; return 1; }
    if (std::strcmp(s, "f32") == 0 || std::strcmp(s, "fp32") == 0 ||
        std::strcmp(s, "u32") == 0 || std::strcmp(s, "i32") == 0) {
        *esize_out = 4;
        return 2;
    }
    return -1;
}

long align16(long v) { return (v + 15L) & ~15L; }
long seq_words(long nbw) { return 2L * nbw + 32L; }

uintptr_t dev_alloc_zero(size_t bytes, bool uncached) {
    void* p = nullptr;
    /* On gfx900 (Vega 10 / MI25), hipDeviceMallocFinegrained still allows local L2 caching, so
     * incoming PCIe P2P writes from a peer GPU can sit behind stale local L2 lines (gfx900 has no
     * L2 invalidate instruction). hipDeviceMallocUncached maps VRAM MTYPE_UC (bypassing both L1
     * and L2) so peer P2P writes and flag/check stores are immediately visible to the local GPU. */
    hipError_t e = uncached ? hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached)
                            : hipMalloc(&p, bytes);
    if (e != hipSuccess || !p) {
        (void)hipGetLastError();
        return 0;
    }
    if (hipMemset(p, 0, bytes) != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipFree(p);
        return 0;
    }
    return reinterpret_cast<uintptr_t>(p);
}

uintptr_t host_alloc_zero(size_t bytes) {
    void* p = nullptr;
    hipError_t e = hipHostMalloc(&p, bytes,
                                 hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable);
    if (e != hipSuccess || !p) {
        (void)hipGetLastError();
        return 0;
    }
    std::memset(p, 0, bytes);
    void* d = nullptr;
    e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipGetLastError();
        (void)hipHostFree(p);
        return 0;
    }
    return reinterpret_cast<uintptr_t>(p);
}

/* Lazily allocate L2-cached local VRAM copy buffer for WHT6/WHT4 dispatches (avoids wasting
 * scratch_sz VRAM on exact-mode instances that never run lossy collectives). */
uint8_t* ensure_wht_local(const ArInst* in) {
    if (in->my_stage) return reinterpret_cast<uint8_t*>(in->my_stage);
    if (!in->my_local) {
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        if (!in->my_local) {
            const size_t scratch_sz = (size_t)2 * (size_t)in->slot_bytes;
            in->my_local = dev_alloc_zero(scratch_sz, false);
            if (!in->my_local) (void)hipGetLastError();
        }
    }
    return reinterpret_cast<uint8_t*>(in->my_local ? in->my_local : in->my_scratch);
}

void free_inst_mem(ArInst* in) {
    if (!in) return;
    if (in->host) {
        if (in->my_scratch) (void)hipHostFree(reinterpret_cast<void*>(in->my_scratch));
        if (in->my_flags)   (void)hipHostFree(reinterpret_cast<void*>(in->my_flags));
    } else {
        if (in->my_scratch) (void)hipFree(reinterpret_cast<void*>(in->my_scratch));
        if (in->my_flags)   (void)hipFree(reinterpret_cast<void*>(in->my_flags));
    }
    if (in->my_seq)   (void)hipFree(reinterpret_cast<void*>(in->my_seq));
    if (in->my_stage) (void)hipFree(reinterpret_cast<void*>(in->my_stage));
    if (in->my_local) (void)hipFree(reinterpret_cast<void*>(in->my_local));
    in->my_scratch = in->my_flags = in->my_seq = in->my_stage = in->my_local = 0;
}

int build(ArInst* in, long long group, int rank, int world, long long max_numel, int dtype_code,
          int esize, int host_req) {
    if (world != kMaxRanks) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;

    in->group      = group;
    in->rank       = rank;
    in->world      = world;
    in->dtype_code = dtype_code;
    in->esize      = esize;
    in->max_numel  = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * (long)esize);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = kArMaxBlocks;
    if (const char* e = std::getenv("RAD_V10_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    } else if (const char* e2 = std::getenv("R4D_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e2);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    in->nb_cap = 24;
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    Rendezvous& rv = rv_for(group);
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.dev[rank]      = dev;
        rv.host_req[rank] = host_req;
        rv.p2p_ok[rank]   = 0;
        rv.scratch[rank]  = 0;
        rv.flags[rank]    = 0;
        rv.failed[rank]   = 0;
    }
    int rc = rv_barrier(rv, world);
    if (rc != RAD_OK) return rc;

    /* Negotiate P2P vs host-mailbox symmetrically across both ranks. */
    const int peer_dev = rv.dev[1 - rank];
    const bool want_host = (rv.host_req[0] != 0) || (rv.host_req[1] != 0);
    int p2p_ready = 0;
    if (!want_host) {
        if (peer_dev == dev) {
            p2p_ready = 1;
        } else {
            int can01 = 0, can10 = 0;
            if (hipDeviceCanAccessPeer(&can01, rv.dev[0], rv.dev[1]) == hipSuccess &&
                hipDeviceCanAccessPeer(&can10, rv.dev[1], rv.dev[0]) == hipSuccess &&
                can01 && can10) {
                hipError_t pe = hipDeviceEnablePeerAccess(peer_dev, 0);
                if (pe == hipSuccess || pe == hipErrorPeerAccessAlreadyEnabled) {
                    (void)hipGetLastError();
                    p2p_ready = 1;
                } else {
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.p2p_ok[rank] = p2p_ready;
    }
    rc = rv_barrier(rv, world);
    if (rc != RAD_OK) return rc;

    const int use_host = (want_host || !rv.p2p_ok[0] || !rv.p2p_ok[1]) ? 1 : 0;
    in->host = use_host;

    const size_t scratch_sz = (size_t)2 * (size_t)in->slot_bytes;
    const size_t flags_sz   = (size_t)(3L * (long)kArMaxBlocks) * 4u + (size_t)kWakeBytes;
    const size_t seq_sz     = (size_t)seq_words(kArMaxBlocks) * 4u;

    uintptr_t sc = 0, fl = 0, sq = 0, stg = 0;
    if (use_host) {
        sc  = host_alloc_zero(scratch_sz);
        fl  = host_alloc_zero(flags_sz);
        stg = dev_alloc_zero(scratch_sz, false);
    } else {
        sc = dev_alloc_zero(scratch_sz, true);
        fl = dev_alloc_zero(flags_sz, true);
    }
    sq = dev_alloc_zero(seq_sz, false);

    in->my_scratch = sc;
    in->my_flags   = fl;
    in->my_seq     = sq;
    in->my_stage   = stg;
    in->my_local   = 0; /* Lazily allocated only if wire == 6 (WHT6/WHT4) is actually dispatched. */

    const bool ok_local = sc && fl && sq && (!use_host || stg);
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = sc;
        rv.flags[rank]   = fl;
        rv.failed[rank]  = ok_local ? 0 : 1;
    }
    rc = rv_barrier(rv, world);
    if (rc != RAD_OK) {
        free_inst_mem(in);
        return rc;
    }
    const int fail0 = rv.failed[0];
    const int fail1 = rv.failed[1];
    const uintptr_t p_sc = rv.scratch[1 - rank];
    const uintptr_t p_fl = rv.flags[1 - rank];
    /* Wait until both ranks have copied peer pointers before either can re-enter build() and reset rv. */
    rc = rv_barrier(rv, world);
    if (rc != RAD_OK || fail0 || fail1 || !p_sc || !p_fl) {
        free_inst_mem(in);
        return rc != RAD_OK ? rc : RAD_E_NOMEM;
    }

    in->peer_scratch = p_sc;
    in->peer_flags   = p_fl;
    return RAD_OK;
}

struct CacheKey {
    long long group;
    int       rank;
    int       world;
    int       dtype_code;
    long long numel;
    int       host_req;

    bool operator==(const CacheKey& o) const {
        return group == o.group && rank == o.rank && world == o.world &&
               dtype_code == o.dtype_code && numel == o.numel && host_req == o.host_req;
    }
};

struct CacheSlot {
    CacheKey key;
    ArInst*  in   = nullptr;
    int      refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire(const CacheKey& k, int esize, ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) {
                ++s.refs;
                *out = s.in;
                return RAD_OK;
            }
        }
    }
    ArInst* in = new (std::nothrow) ArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build(in, k.group, k.rank, k.world, k.numel, k.dtype_code, esize, k.host_req);
    if (rc != RAD_OK) {
        delete in;
        return rc;
    }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release(ArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    free_inst_mem(in);
    delete in;
}

int ar_init_common(const RadParam* p, int n_p, int rank, int world_size, int host_req, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world_size);
    if (world_size != kMaxRanks || ws_param != world_size) return RAD_E_SHAPE;

    int esize = 0;
    const int dt = ar_dtype_code(v10_pgets(p, n_p, "dtype"), &esize);
    if (dt < 0) return RAD_E_DTYPE;

    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;

    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    ArInst* in = nullptr;
    const int rc = acquire(CacheKey{ group, rank, world_size, dt, numel, host_req }, esize, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

int ar_ln_init_common(const RadParam* p, int n_p, int rank, int world_size, int host_req,
                      void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world_size);
    if (world_size != kMaxRanks || ws_param != world_size) return RAD_E_SHAPE;

    int esize = 2;
    int dt = 0; /* bf16 */
    if (const char* dt_s = v10_pgets(p, n_p, "dtype")) {
        dt = ar_dtype_code(dt_s, &esize);
        if (dt != 0) return RAD_E_DTYPE;
    }

    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long n = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_INVAL;
    if (M > (0x7fffffffffffffffLL / n)) return RAD_E_SHAPE;
    const long long numel = M * n;

    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    ArInst* in = nullptr;
    const int rc = acquire(CacheKey{ group, rank, world_size, dt, numel, host_req }, esize, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

int choose_nb(long work_items, int max_nb, int max_blocks, int tuned_nb) {
    long nb = tuned_nb > 0 ? (long)tuned_nb : (work_items / 1400L);
    if (tuned_nb <= 0 && nb < 4L) nb = 4L;
    if (nb < 1L) nb = 1L;
    if (nb > (long)max_nb) nb = (long)max_nb;
    if (nb > (long)max_blocks) nb = (long)max_blocks;
    if (nb > work_items) nb = work_items > 0 ? work_items : 1L;
    return (int)nb;
}

int choose_nt(int tuned_nt) {
    int nt = tuned_nt > 0 ? tuned_nt : 256;
    if (nt < kWave) nt = kWave;
    if (nt > 1024) nt = 1024;
    nt &= ~(kWave - 1); /* strictly whole wave64s */
    return nt;
}


/* ================================================================== three to eight ranks
 *
 * The same protocol as the two-rank kernels above, one mailbox slot per source. Each rank's
 * scratch holds [2 parities][world sources][slot]; its flags hold a release word per (source,
 * block) and a push-check word per (source, parity, block). A block pushes its range of the
 * message into slot (parity, own rank) of every peer, raises its flag there, then waits for every
 * peer's flag on itself, checks each source's bytes against that source's hash (retrying behind
 * an invalidate, as above) and reads them. In host-mailbox mode the check's rehash also moves each
 * source's bytes into the VRAM stage, at the same offset, so the reduction reads HBM2.
 *
 * all_reduce sums in f32 from zero in ascending rank order and rounds once (libref's rule), so
 * every rank computes the same bits. all_gather copies bytes. Both are one-shot: every rank sends
 * the whole message to every peer, (world - 1) times the two-rank traffic, the right shape for the
 * decode and verify messages a three-to-eight-card Vega 10 box moves; a prefill chunk's reduce is
 * bound by the same PCIe link either way. */

constexpr int kMaxN = 8;

struct NPeers {
    uintptr_t sc[kMaxN];   /* every rank's scratch (own included; own slots unused) */
    uintptr_t fl[kMaxN];   /* every rank's flags */
};

__device__ __forceinline__ unsigned int* nr_rel_word(uintptr_t fl, unsigned int nbw, int src,
                                                     unsigned int b) {
    return reinterpret_cast<unsigned int*>(fl) + (size_t)src * nbw + b;
}
__device__ __forceinline__ unsigned int* nr_ck_word(uintptr_t fl, unsigned int nbw, int world,
                                                    int src, unsigned int slot, unsigned int b) {
    return reinterpret_cast<unsigned int*>(fl) + (size_t)world * nbw +
           ((size_t)slot * (size_t)world + (size_t)src) * nbw + b;
}

__device__ __forceinline__ unsigned int nr_hash(uint4 v, unsigned int k) {
    return v10_archk_u4(v, 4u * k);
}
__device__ __forceinline__ unsigned int nr_hash(uint32_t v, unsigned int k) {
    return v10_archk_mix(v, k);
}
__device__ __forceinline__ unsigned int nr_hash(uint16_t v, unsigned int k) {
    return v10_archk_mix((unsigned int)v, k);
}

/* The block's total of a per-thread hash term, written to `word` with the salt (v10_archk_put's
 * arithmetic, to an explicit word). */
__device__ __forceinline__ unsigned int nr_block_sum(unsigned int h) {
    __shared__ unsigned int s_part[16];
    const unsigned int tid = threadIdx.x, nw = (blockDim.x + 63u) >> 6;
    h = v10_archk_wave_sum(h);
    if ((tid & 63u) == 0u) s_part[tid >> 6] = h;
    __syncthreads();
    unsigned int t = 0u;
    for (unsigned int w = 0u; w < nw; ++w) t += s_part[w];
    __syncthreads();
    return t;
}

/* Wait until source `src`'s bytes in this block's range match its check word. */
template <typename V>
__device__ __forceinline__ void nr_check(unsigned int* word, unsigned int seq, const V* ms,
                                         intptr_t md, int start, int end) {
    __shared__ unsigned int s_ok;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    unsigned long long tries = 0ULL;
    for (;;) {
        unsigned int h = 0u;
        for (int k = start + tid; k < end; k += nt)
            h += nr_hash(v10_archk_keep(&ms[k], md), (unsigned int)k);
        const unsigned int t = nr_block_sum(h);
        if (tid == 0) {
            const unsigned int want = __hip_atomic_load(word, __ATOMIC_RELAXED,
                                                        __HIP_MEMORY_SCOPE_SYSTEM);
            const bool ok = t + seq * kArchkSalt == want;
            if (!ok && ++tries > kArchkSpinMax) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        __syncthreads();
        if (s_ok) return;
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

/* Push this block's range to every peer and wait for every peer's push to this rank. `get(k)` is
 * the k-th vector of the message. */
template <typename V, typename Get>
__device__ __forceinline__ unsigned int nr_exchange(const NPeers& P, int rank, int world,
                                                    unsigned int* seq_ctrs, unsigned int nbw,
                                                    int slot_stride, int start, int end,
                                                    const Get& get, unsigned int* slot_out) {
    __shared__ unsigned int s_seq, s_slot;
    v10_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int s = s_seq, slot = s_slot;
    const unsigned int b = blockIdx.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;

    unsigned int hck = 0u;
    for (int k = start + tid; k < end; k += nt) {
        const V v = get(k);
        hck += nr_hash(v, (unsigned int)k);
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            V* ps = reinterpret_cast<V*>(P.sc[p]) +
                    ((size_t)slot * (size_t)world + (size_t)rank) * (size_t)slot_stride;
            ps[k] = v;
        }
    }
    const unsigned int t = nr_block_sum(hck);
    if (tid == 0)
        for (int p = 0; p < world; ++p)
            if (p != rank)
                __hip_atomic_store(nr_ck_word(P.fl[p], nbw, world, rank, slot, b),
                                   t + s * kArchkSalt, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        for (int p = 0; p < world; ++p)
            if (p != rank) v10_store_sys_rel(nr_rel_word(P.fl[p], nbw, rank, b), s);
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            unsigned long long z = 0ULL;
            while (v10_ar_seq_behind(v10_load_sys_acq(nr_rel_word(P.fl[rank], nbw, p, b)), s)) {
                if (++z > kArSpinMax) __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    *slot_out = slot;
    return s;
}

template <typename V>
__device__ __forceinline__ const V* nr_src(const NPeers& P, int rank, int world, unsigned int slot,
                                           int src, int slot_stride) {
    return reinterpret_cast<const V*>(P.sc[rank]) +
           ((size_t)slot * (size_t)world + (size_t)src) * (size_t)slot_stride;
}

__device__ __forceinline__ void nr_acc(float (&a)[8], uint4 v) {
    a[0] = __fadd_rn(a[0], bf16w_lo(v.x)); a[1] = __fadd_rn(a[1], bf16w_hi(v.x));
    a[2] = __fadd_rn(a[2], bf16w_lo(v.y)); a[3] = __fadd_rn(a[3], bf16w_hi(v.y));
    a[4] = __fadd_rn(a[4], bf16w_lo(v.z)); a[5] = __fadd_rn(a[5], bf16w_hi(v.z));
    a[6] = __fadd_rn(a[6], bf16w_lo(v.w)); a[7] = __fadd_rn(a[7], bf16w_hi(v.w));
}
__device__ __forceinline__ void nr_acc(float (&a)[8], uint16_t v) {
    a[0] = __fadd_rn(a[0], bf16_to_f32(v));
}
__device__ __forceinline__ void nr_out(const float (&a)[8], uint4* o) {
    *o = make_uint4(bf16x2_rne(a[0], a[1]), bf16x2_rne(a[2], a[3]), bf16x2_rne(a[4], a[5]),
                    bf16x2_rne(a[6], a[7]));
}
__device__ __forceinline__ void nr_out(const float (&a)[8], uint16_t* o) { *o = f32_to_bf16(a[0]); }

/* Exact bf16 all-reduce, V = uint4 (eight values) or uint16_t (one). Safe in place. */
template <typename V>
__global__ void v10_ar_oneshot_nrank_bf16_kernel(const V* __restrict__ in, V* out, NPeers P,
                                                 unsigned int* seq_ctrs, int n, int slot_stride,
                                                 int rank, int world, unsigned int nbw,
                                                 uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int w = (n + nb - 1) / nb, start = b * w, end = start + w < n ? start + w : n;
    unsigned int slot = 0;
    const unsigned int s = nr_exchange<V>(P, rank, world, seq_ctrs, nbw, slot_stride, start, end,
                                          [&](int k) { return in[k]; }, &slot);
    const intptr_t md = v10_archk_md(stage, reinterpret_cast<const void*>(P.sc[rank]));
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        nr_check(nr_ck_word(P.fl[rank], nbw, world, r, slot, (unsigned)b), s,
                 nr_src<V>(P, rank, world, slot, r, slot_stride), md, start, end);
    }
    for (int k = start + tid; k < end; k += nt) {
        float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (int r = 0; r < world; ++r) {
            const V v = r == rank ? in[k]
                                  : v10_archk_moved(nr_src<V>(P, rank, world, slot, r,
                                                              slot_stride), md)[k];
            nr_acc(a, v);
        }
        nr_out(a, &out[k]);
    }
}

/* 32-bit all-gather, V = uint4 (four values) or uint32_t (one): flat, or row-interleaved
 * (v10_g_dst / v10_g_src with the destination pitch `dp` covering every rank's row). */
template <typename V>
__global__ void v10_ar_gather_nrank_kernel(const V* __restrict__ in, V* __restrict__ out, NPeers P,
                                           unsigned int* seq_ctrs, int n, int slot_stride,
                                           int rank, int world, int row, int dp, int sp,
                                           unsigned int nbw, uintptr_t stage) {
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int w = (n + nb - 1) / nb, start = b * w, end = start + w < n ? start + w : n;
    for (int k = start + tid; k < end; k += nt)
        out[v10_g_dst(k, row, n, rank, dp)] = in[v10_g_src(k, row, n, sp)];
    unsigned int slot = 0;
    const unsigned int s = nr_exchange<V>(P, rank, world, seq_ctrs, nbw, slot_stride, start, end,
                                          [&](int k) { return in[v10_g_src(k, row, n, sp)]; },
                                          &slot);
    const intptr_t md = v10_archk_md(stage, reinterpret_cast<const void*>(P.sc[rank]));
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        const V* ms = nr_src<V>(P, rank, world, slot, r, slot_stride);
        nr_check(nr_ck_word(P.fl[rank], nbw, world, r, slot, (unsigned)b), s, ms, md, start, end);
        ms = v10_archk_moved(ms, md);
        for (int k = start + tid; k < end; k += nt) out[v10_g_dst(k, row, n, r, dp)] = ms[k];
    }
}

/* ---- host side: one instance per (group, rank, world, dtype, numel, mailbox kind). */

struct NRendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int       arrived = 0, epoch = 0;
    int       dev[kMaxN] = {}, host_req[kMaxN] = {}, p2p_ok[kMaxN] = {}, failed[kMaxN] = {};
    uintptr_t scratch[kMaxN] = {}, flags[kMaxN] = {};
};

std::mutex                                        g_nrv_mu;
std::map<long long, std::unique_ptr<NRendezvous>> g_nrvs;

NRendezvous& nrv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_nrv_mu);
    std::unique_ptr<NRendezvous>& r = g_nrvs[group];
    if (!r) r.reset(new NRendezvous());
    return *r;
}

int nrv_barrier(NRendezvous& rv, int world) {
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    if (++rv.arrived == world) {
        rv.arrived = 0;
        ++rv.epoch;
        rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60), [&] { return rv.epoch != e; });
    if (!ok) --rv.arrived;
    return ok ? RAD_OK : RAD_E_STATE;
}

struct NInst {
    int       rank = 0, world = 0, esize = 2, dtype_code = 0, host = 0;
    long      slot_bytes = 0, max_numel = 0;
    int       max_blocks = kArMaxBlocks, nb_cap = 24;
    uintptr_t my_seq = 0, my_stage = 0;
    NPeers    peers{};
};

void free_ninst(NInst* in) {
    if (!in) return;
    const uintptr_t sc = in->peers.sc[in->rank], fl = in->peers.fl[in->rank];
    if (in->host) {
        if (sc) (void)hipHostFree(reinterpret_cast<void*>(sc));
        if (fl) (void)hipHostFree(reinterpret_cast<void*>(fl));
    } else {
        if (sc) (void)hipFree(reinterpret_cast<void*>(sc));
        if (fl) (void)hipFree(reinterpret_cast<void*>(fl));
    }
    if (in->my_seq)   (void)hipFree(reinterpret_cast<void*>(in->my_seq));
    if (in->my_stage) (void)hipFree(reinterpret_cast<void*>(in->my_stage));
    in->peers = NPeers{};
    in->my_seq = in->my_stage = 0;
}

int nbuild(NInst* in, long long group, int rank, int world, long long max_numel, int dtype_code,
           int esize, int host_req) {
    if (world < 3 || world > kMaxN || rank < 0 || rank >= world || max_numel <= 0)
        return RAD_E_SHAPE;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    in->rank = rank; in->world = world; in->dtype_code = dtype_code; in->esize = esize;
    in->max_numel  = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * (long)esize);
    if (const char* e = std::getenv("RAD_V10_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    NRendezvous& rv = nrv_for(group);
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.dev[rank] = dev; rv.host_req[rank] = host_req;
        rv.p2p_ok[rank] = 0; rv.failed[rank] = 0; rv.scratch[rank] = 0; rv.flags[rank] = 0;
    }
    int rc = nrv_barrier(rv, world);
    if (rc != RAD_OK) return rc;

    /* P2P only when every rank asked for it and this rank reaches every peer both ways. */
    bool want_host = false;
    for (int r = 0; r < world; ++r) want_host = want_host || rv.host_req[r] != 0;
    int p2p_ready = 0;
    if (!want_host) {
        p2p_ready = 1;
        for (int r = 0; r < world && p2p_ready; ++r) {
            if (r == rank || rv.dev[r] == dev) continue;
            int to = 0, from = 0;
            if (hipDeviceCanAccessPeer(&to, dev, rv.dev[r]) != hipSuccess ||
                hipDeviceCanAccessPeer(&from, rv.dev[r], dev) != hipSuccess || !to || !from) {
                (void)hipGetLastError();
                p2p_ready = 0;
                break;
            }
            const hipError_t pe = hipDeviceEnablePeerAccess(rv.dev[r], 0);
            (void)hipGetLastError();
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) p2p_ready = 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.p2p_ok[rank] = p2p_ready;
    }
    rc = nrv_barrier(rv, world);
    if (rc != RAD_OK) return rc;
    int use_host = want_host ? 1 : 0;
    for (int r = 0; r < world; ++r) use_host = use_host || !rv.p2p_ok[r];
    in->host = use_host;

    const size_t scratch_sz = (size_t)2 * (size_t)world * (size_t)in->slot_bytes;
    const size_t flags_sz   = (size_t)3 * (size_t)world * (size_t)kArMaxBlocks * 4u +
                              (size_t)kWakeBytes;
    const size_t seq_sz     = (size_t)seq_words(kArMaxBlocks) * 4u;
    uintptr_t sc = 0, fl = 0, stg = 0;
    if (use_host) {
        sc  = host_alloc_zero(scratch_sz);
        fl  = host_alloc_zero(flags_sz);
        stg = dev_alloc_zero(scratch_sz, false);
    } else {
        sc = dev_alloc_zero(scratch_sz, true);
        fl = dev_alloc_zero(flags_sz, true);
    }
    const uintptr_t sq = dev_alloc_zero(seq_sz, false);
    in->peers.sc[rank] = sc; in->peers.fl[rank] = fl;
    in->my_seq = sq; in->my_stage = stg;
    const bool ok = sc && fl && sq && (!use_host || stg);
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = sc; rv.flags[rank] = fl; rv.failed[rank] = ok ? 0 : 1;
    }
    rc = nrv_barrier(rv, world);
    bool any_fail = rc != RAD_OK;
    if (!any_fail)
        for (int r = 0; r < world; ++r) {
            any_fail = any_fail || rv.failed[r] || !rv.scratch[r] || !rv.flags[r];
            in->peers.sc[r] = rv.scratch[r];
            in->peers.fl[r] = rv.flags[r];
        }
    /* Every rank has its peers' pointers before any can re-enter and reset the rendezvous. */
    const int rc2 = rc == RAD_OK ? nrv_barrier(rv, world) : rc;
    if (rc2 != RAD_OK || any_fail) {
        for (int r = 0; r < world; ++r) if (r != rank) in->peers.sc[r] = in->peers.fl[r] = 0;
        in->peers.sc[rank] = sc; in->peers.fl[rank] = fl;
        free_ninst(in);
        return rc2 != RAD_OK ? rc2 : RAD_E_NOMEM;
    }
    return RAD_OK;
}

struct NCacheSlot {
    long long group; int rank, world, dtype_code, host_req; long long numel;
    NInst* in; int refs;
};
std::mutex              g_ncache_mu;
std::vector<NCacheSlot> g_ncache;

int nr_init_common(const RadParam* p, int n_p, int rank, int world, int host_req, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    if (world < 3 || world > kMaxN || pgeti_hi(p, n_p, "world_size", world) != world)
        return RAD_E_SHAPE;
    int esize = 0;
    const int dt = ar_dtype_code(v10_pgets(p, n_p, "dtype"), &esize);
    if (dt < 0) return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    {
        std::lock_guard<std::mutex> lk(g_ncache_mu);
        for (NCacheSlot& s : g_ncache)
            if (s.group == group && s.rank == rank && s.world == world && s.dtype_code == dt &&
                s.host_req == host_req && s.numel == numel) {
                ++s.refs;
                *out = s.in;
                return RAD_OK;
            }
    }
    NInst* in = new (std::nothrow) NInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = nbuild(in, group, rank, world, numel, dt, esize, host_req);
    if (rc != RAD_OK) { delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_ncache_mu);
        g_ncache.push_back(NCacheSlot{ group, rank, world, dt, host_req, numel, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void nr_release(NInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_ncache_mu);
        for (size_t i = 0; i < g_ncache.size(); ++i) {
            if (g_ncache[i].in != in) continue;
            if (--g_ncache[i].refs > 0) return;
            g_ncache.erase(g_ncache.begin() + (long)i);
            break;
        }
    }
    free_ninst(in);
    delete in;
}

void nr_close_all() {
    std::vector<NInst*> left;
    {
        std::lock_guard<std::mutex> lk(g_ncache_mu);
        for (NCacheSlot& s : g_ncache) if (s.in) left.push_back(s.in);
        g_ncache.clear();
    }
    for (NInst* in : left) { free_ninst(in); delete in; }
    std::lock_guard<std::mutex> lk(g_nrv_mu);
    g_nrvs.clear();
}

}  /* namespace */

/* ================================================================== exported C ABI */

extern "C" int v10_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return ar_init_common(p, n_p, rank, world_size, 0, out);
}

extern "C" int v10_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return ar_init_common(p, n_p, rank, world_size, 1, out);
}

extern "C" void v10_ar_fini(void* instance) {
    release(static_cast<ArInst*>(instance));
}

extern "C" void v10_collectives_close(void) {
    nr_close_all();
    std::vector<ArInst*> leftover;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.in) leftover.push_back(s.in);
        }
        g_cache.clear();
    }
    for (ArInst* in : leftover) {
        free_inst_mem(in);
        delete in;
    }
    {
        std::lock_guard<std::mutex> lk(g_rv_mu);
        g_rvs.clear();
    }
}

extern "C" int v10_rad_all_reduce_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->world != kMaxRanks) return V10_NO(RAD_E_SHAPE);
    if (in->dtype_code != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* x = v10_opt(a, 0);
    if (!v10_has(x)) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x)) return V10_NO(RAD_E_DTYPE);
    if (!v10_contig(x)) return V10_NO(RAD_E_STRIDE);

    const RadTensor* y = v10_opt(a, 1);
    if (y) {
        if (!v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);
        if (!v10_contig(y)) return V10_NO(RAD_E_STRIDE);
        if (v10_numel(y) != v10_numel(x)) return V10_NO(RAD_E_SHAPE);
    }

    const long long n64 = v10_numel(x);
    if (n64 <= 0 || n64 > (long long)in->max_numel || n64 > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    const long n = (long)n64;
    const void* inp = v10_p(x);
    void* outp = y ? v10_wp(y) : v10_wp(x);

    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    const int nt = choose_nt((int)v10_geti_or(a, "nthreads", 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    const int exact = (int)v10_geti_or(a, "exact", 1);
    const long long min_bytes = v10_geti_or(a, "min_bytes", 131072);
    const bool vec16 = ((n * 2L) % 16L == 0L) && v10_aligned(inp, 16) && v10_aligned(outp, 16);
    if (exact == 0 && vec16 && (n * 2LL) >= min_bytes && (n % 1024L) == 0L) {
        const int n_chunks = (int)(n / 1024L);
        if ((size_t)(n * 2L) > (size_t)in->slot_bytes) return V10_NO(RAD_E_SHAPE);
        const int nb = choose_nb(n_chunks * 4L, in->nb_cap, in->max_blocks, tuned_nb);
        uint8_t* local_b = ensure_wht_local(in);
        hipLaunchKernelGGL(
            v10_ar_oneshot_2rank_bf16_wht6_kernel, dim3((unsigned)nb), dim3(256u), 0, st,
            static_cast<const uint4*>(inp),
            static_cast<uint4*>(outp),
            reinterpret_cast<uint8_t*>(in->peer_scratch),
            reinterpret_cast<uint8_t*>(in->my_scratch),
            local_b,
            reinterpret_cast<unsigned int*>(in->peer_flags),
            reinterpret_cast<unsigned int*>(in->my_flags),
            reinterpret_cast<unsigned int*>(in->my_seq),
            n_chunks, (size_t)in->slot_bytes, (unsigned int)kArMaxBlocks);
        return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
    }
    if (vec16) {
        const int n16 = (int)((n * 2L) / 16L);
        if (n16 > (int)in->slot16) return V10_NO(RAD_E_SHAPE);
        const int nb = choose_nb(n16, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(
            v10_ar_oneshot_2rank_bf16_u4_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0, st,
            static_cast<const uint4*>(inp),
            reinterpret_cast<uint4*>(in->peer_scratch),
            reinterpret_cast<const uint4*>(in->my_scratch),
            static_cast<uint4*>(outp),
            reinterpret_cast<unsigned int*>(in->peer_flags),
            reinterpret_cast<unsigned int*>(in->my_flags),
            reinterpret_cast<unsigned int*>(in->my_seq),
            n16, (int)in->slot16, in->rank, (unsigned int)kArMaxBlocks, in->my_stage);
    } else {
        if (!v10_aligned(inp, 2) || !v10_aligned(outp, 2)) return V10_NO(RAD_E_ALIGN);
        const int slot_stride2 = (int)(in->slot_bytes / 2L);
        if ((int)n > slot_stride2) return V10_NO(RAD_E_SHAPE);
        const int nb = choose_nb((n + 7L) / 8L, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(
            v10_ar_oneshot_2rank_bf16_u16_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0, st,
            static_cast<const uint16_t*>(inp),
            reinterpret_cast<uint16_t*>(in->peer_scratch),
            reinterpret_cast<const uint16_t*>(in->my_scratch),
            static_cast<uint16_t*>(outp),
            reinterpret_cast<unsigned int*>(in->peer_flags),
            reinterpret_cast<unsigned int*>(in->my_flags),
            reinterpret_cast<unsigned int*>(in->my_seq),
            (int)n, slot_stride2, in->rank, (unsigned int)kArMaxBlocks, in->my_stage);
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_all_gather_f32(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->world != kMaxRanks) return V10_NO(RAD_E_SHAPE);
    if (in->esize != 4) return V10_NO(RAD_E_DTYPE);

    const RadTensor* x = v10_opt(a, 0);
    const RadTensor* y = v10_opt(a, 1);
    if (!v10_has(x) || !v10_has(y)) return V10_NO(RAD_E_INVAL);
    if (x->data == y->data) return V10_NO(RAD_E_INVAL);

    const bool x_ok = (x->dtype == RAD_F32 || x->dtype == RAD_U32 || x->dtype == RAD_I32);
    if (!x_ok || y->dtype != x->dtype) return V10_NO(RAD_E_DTYPE);

    const long long n64 = v10_numel(x);
    if (n64 <= 0 || n64 > (long long)in->max_numel || n64 > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(y) != n64 * (long long)in->world) return V10_NO(RAD_E_SHAPE);

    const long long row = v10_geti_or(a, "row", 0);
    if (row < 0 || (row > 0 && (n64 % row) != 0)) return V10_NO(RAD_E_SHAPE);

    long long dpitch = 0;
    if (!v10_contig(y)) {
        const long long p = v10_row_pitch(y);
        if (row <= 0 || y->rank != 2 || p < 2 * row || y->shape[1] != 2 * row)
            return V10_NO(RAD_E_STRIDE);
        dpitch = p;
    }

    long long spitch = 0;
    if (!v10_contig(x)) {
        const long long p = v10_row_pitch(x);
        if (row <= 0 || x->rank != 2 || p < row || x->shape[1] != row)
            return V10_NO(RAD_E_STRIDE);
        spitch = p;
    }

    const long n = (long)n64;
    const void* inp = v10_p(x);
    void* outp = v10_wp(y);

    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    const int nt = choose_nt((int)v10_geti_or(a, "nthreads", 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    const bool vec16 = ((n * 4L) % 16L == 0L) &&
                       ((row * 4L) % 16L == 0L) &&
                       ((dpitch * 4L) % 16L == 0L) &&
                       ((spitch * 4L) % 16L == 0L) &&
                       v10_aligned(inp, 16) && v10_aligned(outp, 16);
    if (vec16) {
        const int n16 = (int)((n * 4L) / 16L);
        if (n16 > (int)in->slot16) return V10_NO(RAD_E_SHAPE);
        const int row16 = row > 0 ? (int)((row * 4L) / 16L) : 0;
        const int dp16  = dpitch > 0 ? (int)((dpitch * 4L) / 16L) : 2 * row16;
        const int sp16  = spitch > 0 ? (int)((spitch * 4L) / 16L) : row16;
        const int nb = choose_nb(n16, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(
            v10_ar_gather_2rank_u4_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0, st,
            static_cast<const uint4*>(inp),
            reinterpret_cast<uint4*>(in->peer_scratch),
            reinterpret_cast<const uint4*>(in->my_scratch),
            static_cast<uint4*>(outp),
            reinterpret_cast<unsigned int*>(in->peer_flags),
            reinterpret_cast<unsigned int*>(in->my_flags),
            reinterpret_cast<unsigned int*>(in->my_seq),
            n16, (int)in->slot16, in->rank, row16, dp16, sp16,
            (unsigned int)kArMaxBlocks, in->my_stage);
    } else {
        if (!v10_aligned(inp, 4) || !v10_aligned(outp, 4)) return V10_NO(RAD_E_ALIGN);
        const int slot_stride4 = (int)(in->slot_bytes / 4L);
        if ((int)n > slot_stride4) return V10_NO(RAD_E_SHAPE);
        const int row4 = (int)row;
        const int dp4  = dpitch > 0 ? (int)dpitch : 2 * row4;
        const int sp4  = spitch > 0 ? (int)spitch : row4;
        const int nb = choose_nb((n + 3L) / 4L, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(
            v10_ar_gather_2rank_u32_kernel, dim3((unsigned)nb), dim3((unsigned)nt), 0, st,
            static_cast<const uint32_t*>(inp),
            reinterpret_cast<uint32_t*>(in->peer_scratch),
            reinterpret_cast<const uint32_t*>(in->my_scratch),
            static_cast<uint32_t*>(outp),
            reinterpret_cast<unsigned int*>(in->peer_flags),
            reinterpret_cast<unsigned int*>(in->my_flags),
            reinterpret_cast<unsigned int*>(in->my_seq),
            (int)n, slot_stride4, in->rank, row4, dp4, sp4,
            (unsigned int)kArMaxBlocks, in->my_stage);
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_ar_ln_init(const RadParam* p, int n_p, int rank, int world, void** ctx) {
    return ar_ln_init_common(p, n_p, rank, world, 0, ctx);
}

extern "C" int v10_ar_ln_host_init(const RadParam* p, int n_p, int rank, int world, void** ctx) {
    return ar_ln_init_common(p, n_p, rank, world, 1, ctx);
}

extern "C" int v10_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->world != kMaxRanks) return V10_NO(RAD_E_SHAPE);
    if (in->dtype_code != 0) return V10_NO(RAD_E_DTYPE);

    const int wire = (int)v10_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return V10_NO(RAD_E_UNSUPPORTED);

    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* rs = v10_opt(a, 1);
    const RadTensor* w  = v10_opt(a, 2);
    const RadTensor* q  = v10_opt(a, 3);
    const RadTensor* sc = v10_opt(a, 4);
    const RadTensor* ob = v10_opt(a, 5);
    if (v10_opt(a, 6) != nullptr) return V10_NO(RAD_E_UNSUPPORTED);
    if (!x || !w || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(x) || !v10_is_i8(q) || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(w) && !v10_is_bf16(w)) return V10_NO(RAD_E_DTYPE);
    if (rs && !v10_is_bf16(rs)) return V10_NO(RAD_E_DTYPE);
    if (ob && !v10_is_bf16(ob)) return V10_NO(RAD_E_DTYPE);

    if (!v10_contig(w)) return V10_NO(RAD_E_STRIDE);
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (rs && rs->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (ob && ob->rank != 2) return V10_NO(RAD_E_SHAPE);

    const long long M = x->shape[0];
    const long long n = x->shape[1];
    if (M < 1 || M > 0x7fffffffLL || n < 1 || n > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);
    if (M * n > (long long)in->max_numel) return V10_NO(RAD_E_SHAPE);

    const long long grp = v10_geti_or(a, "group", V10_ACT_GROUP);
    if ((grp != V10_ACT_GROUP && grp != 2 * V10_ACT_GROUP) || (n % grp) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long nkb = n / V10_ACT_GROUP;
    const long long nsc = n / grp;

    if (v10_numel(w) != n) return V10_NO(RAD_E_SHAPE);
    if (q->shape[0] != M || q->shape[1] != n) return V10_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nsc) return V10_NO(RAD_E_SHAPE);
    if (rs && (rs->shape[0] != M || rs->shape[1] != n)) return V10_NO(RAD_E_SHAPE);
    if (ob && (ob->shape[0] != M || ob->shape[1] != n)) return V10_NO(RAD_E_SHAPE);

    const long long xp = v10_row_pitch(x);
    const long long qp = v10_row_pitch(q);
    const long long sp = v10_row_pitch(sc);
    const long long rp = rs ? v10_row_pitch(rs) : 0;
    const long long yp = ob ? v10_row_pitch(ob) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || rp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);
    if (xp != n) return V10_NO(RAD_E_STRIDE);

    const long long n16 = (M * n * 2LL) / 16LL;
    if (n16 > (long long)in->slot16) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(x), 16)) return V10_NO(RAD_E_ALIGN);

    const float eps  = (float)v10_getf(a, "eps", 1e-6);
    const float wadd = (float)v10_getf(a, "wadd", 0.0);
    const bool  wf32 = v10_is_f32(w) != 0;
    const bool  hasr = rs != nullptr;
    const bool  wide = nkb >= 16;
    const int   q_align4 = (v10_aligned(q->data, 4) && ((qp & 3) == 0)) ? 1 : 0;
    const int   q_align2 = (v10_aligned(q->data, 2) && ((qp & 1) == 0)) ? 1 : 0;

    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    int nb = tuned_nb > 0 ? tuned_nb : (int)M;
    if (nb > (int)M) nb = (int)M;
    if (nb > kArNormNbCap) nb = kArNormNbCap;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    if (wire == 6 && (n % 512LL) == 0) {
        static const int kUseDiff4Diff = []() -> int {
            const char* e = std::getenv("V10_WIRE6_DIFF4DIFF");
            return (e && e[0] == '0') ? 0 : 1;
        }();
        static const int kUseWire4 = []() -> int {
            const char* e = std::getenv("V10_AR_WIRE4");
            return (e && e[0] == '1') ? 1 : 0;
        }();
        const int n_units = (int)((M >> 1) + (M & 1));
        int nb6 = tuned_nb > 0 ? tuned_nb : n_units;
        if (nb6 > n_units) nb6 = n_units;
        if (nb6 > kArNormNbCap) nb6 = kArNormNbCap;
        if (nb6 > in->max_blocks) nb6 = in->max_blocks;
        if (nb6 < 1) nb6 = 1;
        uint8_t* local_b = ensure_wht_local(in);
#define V10_AR_HQ6_LAUNCH_BG(WF, RS, T, WB, G)                                                   \
        hipLaunchKernelGGL(                                                                      \
            (v10_ar_rmsnorm_had_quant_i8g_wht6_kernel<WF, RS, T, WB, G>), dim3((unsigned)nb6), dim3(T), 0, st, \
            static_cast<uint16_t*>(v10_wp(x)),                                                   \
            rs ? static_cast<uint16_t*>(v10_wp(rs)) : nullptr,                                   \
            v10_p(w),                                                                            \
            ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,                                   \
            static_cast<uint8_t*>(v10_wp(q)),                                                    \
            static_cast<float*>(v10_wp(sc)),                                                     \
            reinterpret_cast<uint8_t*>(in->peer_scratch),                                        \
            reinterpret_cast<uint8_t*>(in->my_scratch),                                          \
            local_b,                                                                             \
            reinterpret_cast<unsigned int*>(in->peer_flags),                                     \
            reinterpret_cast<unsigned int*>(in->my_flags),                                       \
            reinterpret_cast<unsigned int*>(in->my_seq),                                         \
            (int)M, (uint32_t)n, (uint32_t)nkb, eps, wadd,                                       \
            (uint32_t)rp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp,                              \
            (size_t)in->slot_bytes, (unsigned int)kArMaxBlocks,                                  \
            q_align4, q_align2, kUseDiff4Diff)
#define V10_AR_HQ6_LAUNCH_B(WF, RS, T, WB)                                                       \
        do {                                                                                     \
            if (grp == 256) V10_AR_HQ6_LAUNCH_BG(WF, RS, T, WB, 256u);                           \
            else            V10_AR_HQ6_LAUNCH_BG(WF, RS, T, WB, 128u);                           \
        } while (0)
#define V10_AR_HQ6_LAUNCH(WF, RS, T)                                                             \
        do {                                                                                     \
            if (kUseWire4) V10_AR_HQ6_LAUNCH_B(WF, RS, T, 4);                                    \
            else           V10_AR_HQ6_LAUNCH_B(WF, RS, T, 6);                                    \
        } while (0)
#define V10_AR_HQ6_T(WF, RS)                                                                     \
        do {                                                                                     \
            if (wide) V10_AR_HQ6_LAUNCH(WF, RS, kArNormThr512);                                  \
            else      V10_AR_HQ6_LAUNCH(WF, RS, kArNormThr256);                                  \
        } while (0)
        if (wf32) {
            if (hasr) V10_AR_HQ6_T(true, true);
            else      V10_AR_HQ6_T(true, false);
        } else {
            if (hasr) V10_AR_HQ6_T(false, true);
            else      V10_AR_HQ6_T(false, false);
        }
#undef V10_AR_HQ6_T
#undef V10_AR_HQ6_LAUNCH
#undef V10_AR_HQ6_LAUNCH_B
#undef V10_AR_HQ6_LAUNCH_BG
        return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
    }

#define V10_AR_HQ_LAUNCH_G(WF, RS, T, G)                                                         \
    hipLaunchKernelGGL(                                                                          \
        (v10_ar_rmsnorm_had_quant_i8g_kernel<WF, RS, T, G>), dim3((unsigned)nb), dim3(T), 0, st, \
        static_cast<uint16_t*>(v10_wp(x)),                                                       \
        rs ? static_cast<uint16_t*>(v10_wp(rs)) : nullptr,                                       \
        v10_p(w),                                                                                \
        ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,                                       \
        static_cast<uint8_t*>(v10_wp(q)),                                                        \
        static_cast<float*>(v10_wp(sc)),                                                         \
        reinterpret_cast<uint4*>(in->peer_scratch),                                              \
        reinterpret_cast<const uint4*>(in->my_scratch),                                          \
        reinterpret_cast<unsigned int*>(in->peer_flags),                                         \
        reinterpret_cast<unsigned int*>(in->my_flags),                                           \
        reinterpret_cast<unsigned int*>(in->my_seq),                                             \
        (int)M, (uint32_t)n, (uint32_t)nkb, eps, wadd,                                           \
        (uint32_t)rp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp,                                  \
        (int)in->slot16, in->rank, (unsigned int)kArMaxBlocks, in->my_stage,                     \
        q_align4, q_align2)
#define V10_AR_HQ_LAUNCH(WF, RS, T)                                                              \
    do {                                                                                         \
        if (grp == 256) V10_AR_HQ_LAUNCH_G(WF, RS, T, 256u);                                     \
        else            V10_AR_HQ_LAUNCH_G(WF, RS, T, 128u);                                     \
    } while (0)
#define V10_AR_HQ_T(WF, RS)                                                                      \
    do {                                                                                         \
        if (wide) V10_AR_HQ_LAUNCH(WF, RS, kArNormThr512);                                       \
        else      V10_AR_HQ_LAUNCH(WF, RS, kArNormThr256);                                       \
    } while (0)
    if (wf32) {
        if (hasr) V10_AR_HQ_T(true, true);
        else      V10_AR_HQ_T(true, false);
    } else {
        if (hasr) V10_AR_HQ_T(false, true);
        else      V10_AR_HQ_T(false, false);
    }
#undef V10_AR_HQ_T
#undef V10_AR_HQ_LAUNCH
#undef V10_AR_HQ_LAUNCH_G
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->world != kMaxRanks) return V10_NO(RAD_E_SHAPE);
    if (in->dtype_code != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* rs = v10_opt(a, 1);
    const RadTensor* w  = v10_opt(a, 2);
    const RadTensor* q  = v10_opt(a, 3);
    const RadTensor* s  = v10_opt(a, 4);
    const RadTensor* y  = v10_opt(a, 5);
    const RadTensor* wp = v10_opt(a, 6);
    const RadTensor* sc = v10_opt(a, 7);
    if (!x || !w || !q || !s) return V10_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x) || !v10_is_i8(q) || !v10_is_f32(s)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(w) && !v10_is_bf16(w)) return V10_NO(RAD_E_DTYPE);
    if (rs && !v10_is_bf16(rs)) return V10_NO(RAD_E_DTYPE);
    if (y && !v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);

    long long M = 0, n = 0;
    if (v10_rows_of(x, &M, &n) != RAD_OK) return V10_NO(RAD_E_SHAPE);
    if ((n % 16) != 0 || M < 1 || M * n > (long long)in->max_numel) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(w) != n || !v10_contig(w)) return V10_NO(RAD_E_SHAPE);
    if (wp && (v10_numel(wp) != n || wp->dtype != w->dtype || !v10_contig(wp)))
        return V10_NO(RAD_E_SHAPE);
    if (sc && (v10_numel(sc) != 1 || (!v10_is_f32(sc) && !v10_is_bf16(sc))))
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(q) != M * n || !v10_contig(q)) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(s) != M || !v10_contig(s)) return V10_NO(RAD_E_SHAPE);
    if (y && v10_numel(y) != M * n) return V10_NO(RAD_E_SHAPE);
    if (rs && v10_numel(rs) != M * n) return V10_NO(RAD_E_SHAPE);

    const long long xp = v10_row_pitch(x);
    const long long rp = rs ? v10_row_pitch(rs) : n;
    const long long yp = y  ? v10_row_pitch(y)  : n;
    if (xp != n || rp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);

    const long long n16 = (M * n * 2LL) / 16LL;
    if (n16 > (long long)in->slot16) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(x), 16)) return V10_NO(RAD_E_ALIGN);

    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return V10_NO(RAD_E_SHAPE);

    const float eps  = (float)v10_getf(a, "eps", 1e-6);
    const float wadd = (float)v10_getf(a, "wadd", 0.0);
    const uint32_t scf = sc ? (uint32_t)(v10_is_f32(sc) ? 1 : 0) : 0u;

    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    int nb = tuned_nb > 0 ? tuned_nb : (int)M;
    if (nb > (int)M) nb = (int)M;
    if (nb > kArNormNbCap) nb = kArNormNbCap;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;

    const bool use512 = (M <= 16 && n >= 2048);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_ARQ8_LAUNCH(WF, RS, PO, SC, T)                                                        \
    hipLaunchKernelGGL(                                                                           \
        (v10_ar_rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T>), dim3((unsigned)nb), dim3(T), lds, st,\
        static_cast<uint16_t*>(v10_wp(x)),                                                        \
        rs ? static_cast<uint16_t*>(v10_wp(rs)) : nullptr,                                        \
        v10_p(w), v10_p(wp), v10_p(sc), scf,                                                      \
        static_cast<signed char*>(v10_wp(q)),                                                     \
        static_cast<float*>(v10_wp(s)),                                                           \
        y ? static_cast<uint16_t*>(v10_wp(y)) : nullptr,                                          \
        reinterpret_cast<uint4*>(in->peer_scratch),                                               \
        reinterpret_cast<const uint4*>(in->my_scratch),                                           \
        reinterpret_cast<unsigned int*>(in->peer_flags),                                          \
        reinterpret_cast<unsigned int*>(in->my_flags),                                            \
        reinterpret_cast<unsigned int*>(in->my_seq),                                              \
        (int)M, (uint32_t)n, eps, wadd, (uint32_t)rp, (uint32_t)yp,                               \
        (int)in->slot16, in->rank, (unsigned int)kArMaxBlocks, in->my_stage)
#define V10_ARQ8_T(WF, RS, PO, SC)                                                                \
    do {                                                                                          \
        if (use512) V10_ARQ8_LAUNCH(WF, RS, PO, SC, kArNormThr512);                               \
        else        V10_ARQ8_LAUNCH(WF, RS, PO, SC, kArNormThr256);                               \
    } while (0)
#define V10_ARQ8_W(WF)                                                                            \
    do {                                                                                          \
        if (!rs)             V10_ARQ8_T(WF, false, false, false);                                 \
        else if (!wp && !sc) V10_ARQ8_T(WF, true,  false, false);                                 \
        else if (wp && !sc)  V10_ARQ8_T(WF, true,  true,  false);                                 \
        else if (wp && sc)   V10_ARQ8_T(WF, true,  true,  true);                                  \
        else                 V10_ARQ8_T(WF, true,  false, true);                                  \
    } while (0)
    if (v10_is_f32(w)) V10_ARQ8_W(true);
    else               V10_ARQ8_W(false);
#undef V10_ARQ8_W
#undef V10_ARQ8_T
#undef V10_ARQ8_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

static int ar_rmsnorm_bf16_launch(const RadArgs* a, RadStream stream, bool allow_sandwich) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->world != kMaxRanks) return V10_NO(RAD_E_SHAPE);
    if (in->dtype_code != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* rs = v10_opt(a, 1);
    const RadTensor* w  = v10_opt(a, 2);
    const RadTensor* y  = v10_opt(a, 3);
    const RadTensor* wp = allow_sandwich ? v10_opt(a, 4) : nullptr;
    const RadTensor* sc = allow_sandwich ? v10_opt(a, 5) : nullptr;
    if (!x || !w || !y) return V10_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x) || !v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(w) && !v10_is_bf16(w)) return V10_NO(RAD_E_DTYPE);
    if (rs && !v10_is_bf16(rs)) return V10_NO(RAD_E_DTYPE);

    long long M = 0, n = 0;
    if (v10_rows_of(x, &M, &n) != RAD_OK) return V10_NO(RAD_E_SHAPE);
    if ((n % 8) != 0 || M < 1 || M * n > (long long)in->max_numel) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(w) != n || !v10_contig(w)) return V10_NO(RAD_E_SHAPE);
    if (wp && (v10_numel(wp) != n || wp->dtype != w->dtype || !v10_contig(wp)))
        return V10_NO(RAD_E_SHAPE);
    if (sc && (v10_numel(sc) != 1 || (!v10_is_f32(sc) && !v10_is_bf16(sc))))
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(y) != M * n) return V10_NO(RAD_E_SHAPE);
    if (rs && v10_numel(rs) != M * n) return V10_NO(RAD_E_SHAPE);

    const long long xp = v10_row_pitch(x);
    const long long rp = rs ? v10_row_pitch(rs) : n;
    const long long yp = v10_row_pitch(y);
    if (xp != n || rp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);

    const long long n16 = (M * n * 2LL) / 16LL;
    if (n16 > (long long)in->slot16) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(x), 16)) return V10_NO(RAD_E_ALIGN);

    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return V10_NO(RAD_E_SHAPE);

    const float eps  = (float)v10_getf(a, "eps", 1e-6);
    const float wadd = (float)v10_getf(a, "wadd", 0.0);
    const uint32_t scf = sc ? (uint32_t)(v10_is_f32(sc) ? 1 : 0) : 0u;

    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    int nb = tuned_nb > 0 ? tuned_nb : (int)M;
    if (nb > (int)M) nb = (int)M;
    if (nb > kArNormNbCap) nb = kArNormNbCap;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;

    const bool use512 = (M <= 16 && n >= 2048);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_ARBF_LAUNCH(WF, RS, PO, SC, T)                                                        \
    hipLaunchKernelGGL(                                                                           \
        (v10_ar_rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T, false>), dim3((unsigned)nb), dim3(T),  \
        lds, st,                                                                                  \
        static_cast<uint16_t*>(v10_wp(x)),                                                        \
        rs ? static_cast<uint16_t*>(v10_wp(rs)) : nullptr,                                        \
        v10_p(w), v10_p(wp), v10_p(sc), scf,                                                      \
        nullptr, nullptr,                                                                         \
        static_cast<uint16_t*>(v10_wp(y)),                                                        \
        reinterpret_cast<uint4*>(in->peer_scratch),                                               \
        reinterpret_cast<const uint4*>(in->my_scratch),                                           \
        reinterpret_cast<unsigned int*>(in->peer_flags),                                          \
        reinterpret_cast<unsigned int*>(in->my_flags),                                            \
        reinterpret_cast<unsigned int*>(in->my_seq),                                              \
        (int)M, (uint32_t)n, eps, wadd, (uint32_t)rp, (uint32_t)yp,                               \
        (int)in->slot16, in->rank, (unsigned int)kArMaxBlocks, in->my_stage)
#define V10_ARBF_T(WF, RS, PO, SC)                                                                \
    do {                                                                                          \
        if (use512) V10_ARBF_LAUNCH(WF, RS, PO, SC, kArNormThr512);                               \
        else        V10_ARBF_LAUNCH(WF, RS, PO, SC, kArNormThr256);                               \
    } while (0)
#define V10_ARBF_W(WF)                                                                            \
    do {                                                                                          \
        if (!rs)             V10_ARBF_T(WF, false, false, false);                                 \
        else if (!wp && !sc) V10_ARBF_T(WF, true,  false, false);                                 \
        else if (wp && !sc)  V10_ARBF_T(WF, true,  true,  false);                                 \
        else if (wp && sc)   V10_ARBF_T(WF, true,  true,  true);                                  \
        else                 V10_ARBF_T(WF, true,  false, true);                                  \
    } while (0)
    if (v10_is_f32(w)) V10_ARBF_W(true);
    else               V10_ARBF_W(false);
#undef V10_ARBF_W
#undef V10_ARBF_T
#undef V10_ARBF_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_ar_rmsnorm(const RadArgs* a, RadStream stream) {
    return ar_rmsnorm_bf16_launch(a, stream, false);
}

extern "C" int v10_rad_ar_sandwich_rmsnorm(const RadArgs* a, RadStream stream) {
    return ar_rmsnorm_bf16_launch(a, stream, true);
}

/* ================================================================== three to eight ranks: C ABI */

extern "C" int v10_arn_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return nr_init_common(p, n_p, rank, world_size, 0, out);
}
extern "C" int v10_arn_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    return nr_init_common(p, n_p, rank, world_size, 1, out);
}
extern "C" void v10_arn_fini(void* instance) { nr_release(static_cast<NInst*>(instance)); }

extern "C" int v10_rad_all_reduce_bf16_nrank(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const NInst* in = static_cast<const NInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->dtype_code != 0) return V10_NO(RAD_E_DTYPE);
    const RadTensor* x = v10_opt(a, 0);
    if (!v10_has(x)) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x)) return V10_NO(RAD_E_DTYPE);
    if (!v10_contig(x)) return V10_NO(RAD_E_STRIDE);
    const RadTensor* y = v10_opt(a, 1);
    if (y) {
        if (!v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);
        if (!v10_contig(y)) return V10_NO(RAD_E_STRIDE);
        if (v10_numel(y) != v10_numel(x)) return V10_NO(RAD_E_SHAPE);
    }
    const long long n64 = v10_numel(x);
    if (n64 <= 0 || n64 > (long long)in->max_numel || n64 > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    const long n = (long)n64;
    const void* inp = v10_p(x);
    void* outp = y ? v10_wp(y) : v10_wp(x);
    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    const int nt = choose_nt((int)v10_geti_or(a, "nthreads", 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    /* exact=0 callers get the exact sum: there is no lossy wire at these widths. */
    const bool vec16 = ((n * 2L) % 16L == 0L) && v10_aligned(inp, 16) && v10_aligned(outp, 16);
    if (vec16) {
        const int n16 = (int)((n * 2L) / 16L);
        const int nb = choose_nb(n16, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(v10_ar_oneshot_nrank_bf16_kernel<uint4>, dim3((unsigned)nb),
                           dim3((unsigned)nt), 0, st, static_cast<const uint4*>(inp),
                           static_cast<uint4*>(outp), in->peers,
                           reinterpret_cast<unsigned int*>(in->my_seq), n16,
                           (int)(in->slot_bytes / 16L), in->rank, in->world,
                           (unsigned int)kArMaxBlocks, in->my_stage);
    } else {
        if (!v10_aligned(inp, 2) || !v10_aligned(outp, 2)) return V10_NO(RAD_E_ALIGN);
        const int nb = choose_nb((n + 7L) / 8L, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(v10_ar_oneshot_nrank_bf16_kernel<uint16_t>, dim3((unsigned)nb),
                           dim3((unsigned)nt), 0, st, static_cast<const uint16_t*>(inp),
                           static_cast<uint16_t*>(outp), in->peers,
                           reinterpret_cast<unsigned int*>(in->my_seq), (int)n,
                           (int)(in->slot_bytes / 2L), in->rank, in->world,
                           (unsigned int)kArMaxBlocks, in->my_stage);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_all_gather_f32_nrank(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const NInst* in = static_cast<const NInst*>(a->instance);
    if (!in) return V10_NO(RAD_E_STATE);
    if (in->esize != 4) return V10_NO(RAD_E_DTYPE);
    const RadTensor* x = v10_opt(a, 0);
    const RadTensor* y = v10_opt(a, 1);
    if (!v10_has(x) || !v10_has(y)) return V10_NO(RAD_E_INVAL);
    if (x->data == y->data) return V10_NO(RAD_E_INVAL);
    const bool x_ok = (x->dtype == RAD_F32 || x->dtype == RAD_U32 || x->dtype == RAD_I32);
    if (!x_ok || y->dtype != x->dtype) return V10_NO(RAD_E_DTYPE);
    const long long n64 = v10_numel(x);
    if (n64 <= 0 || n64 > (long long)in->max_numel || n64 > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(y) != n64 * (long long)in->world) return V10_NO(RAD_E_SHAPE);
    const long long row = v10_geti_or(a, "row", 0);
    if (row < 0 || (row > 0 && (n64 % row) != 0)) return V10_NO(RAD_E_SHAPE);
    const long long W = in->world;
    long long dpitch = 0;
    if (!v10_contig(y)) {
        const long long p = v10_row_pitch(y);
        if (row <= 0 || y->rank != 2 || p < W * row || y->shape[1] != W * row)
            return V10_NO(RAD_E_STRIDE);
        dpitch = p;
    }
    long long spitch = 0;
    if (!v10_contig(x)) {
        const long long p = v10_row_pitch(x);
        if (row <= 0 || x->rank != 2 || p < row || x->shape[1] != row)
            return V10_NO(RAD_E_STRIDE);
        spitch = p;
    }
    const long n = (long)n64;
    const void* inp = v10_p(x);
    void* outp = v10_wp(y);
    const int tuned_nb = (int)v10_geti_or(a, "nblocks", 0);
    const int nt = choose_nt((int)v10_geti_or(a, "nthreads", 256));
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const bool vec16 = ((n * 4L) % 16L == 0L) && ((row * 4L) % 16L == 0L) &&
                       ((dpitch * 4L) % 16L == 0L) && ((spitch * 4L) % 16L == 0L) &&
                       v10_aligned(inp, 16) && v10_aligned(outp, 16);
    if (vec16) {
        const int n16 = (int)((n * 4L) / 16L);
        const int row16 = row > 0 ? (int)((row * 4L) / 16L) : 0;
        const int dp16  = dpitch > 0 ? (int)((dpitch * 4L) / 16L) : (int)W * row16;
        const int sp16  = spitch > 0 ? (int)((spitch * 4L) / 16L) : row16;
        const int nb = choose_nb(n16, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(v10_ar_gather_nrank_kernel<uint4>, dim3((unsigned)nb),
                           dim3((unsigned)nt), 0, st, static_cast<const uint4*>(inp),
                           static_cast<uint4*>(outp), in->peers,
                           reinterpret_cast<unsigned int*>(in->my_seq), n16,
                           (int)(in->slot_bytes / 16L), in->rank, in->world, row16, dp16, sp16,
                           (unsigned int)kArMaxBlocks, in->my_stage);
    } else {
        if (!v10_aligned(inp, 4) || !v10_aligned(outp, 4)) return V10_NO(RAD_E_ALIGN);
        const int row4 = (int)row;
        const int dp4  = dpitch > 0 ? (int)dpitch : (int)W * row4;
        const int sp4  = spitch > 0 ? (int)spitch : row4;
        const int nb = choose_nb((n + 3L) / 4L, in->nb_cap, in->max_blocks, tuned_nb);
        hipLaunchKernelGGL(v10_ar_gather_nrank_kernel<uint32_t>, dim3((unsigned)nb),
                           dim3((unsigned)nt), 0, st, static_cast<const uint32_t*>(inp),
                           static_cast<uint32_t*>(outp), in->peers,
                           reinterpret_cast<unsigned int*>(in->my_seq), (int)n,
                           (int)(in->slot_bytes / 4L), in->rank, in->world, row4, dp4, sp4,
                           (unsigned int)kArMaxBlocks, in->my_stage);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
