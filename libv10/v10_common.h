/* v10_common.h -- Vega 10 (MI25, gfx900, wave64) kernel primitives.
 *
 * Key gfx900 architectural properties:
 *   - Wavefront size: 64 (strictly wave64; 4 rows of 16 lanes).
 *   - 64 CUs, 4 SIMDs/CU, 256 VGPRs/SIMD (granule 4), 10 wave64 slots/SIMD (40 slots/CU).
 *   - 64 KiB LDS per CU.
 *   - Hardware dot products: v_dot4_i32_i8 (__builtin_amdgcn_sdot4), v_dot2_f32_f16 (fdot2).
 *   - NO RDNA-only DPP ROW_XMASK (0x160|N), NO v_permlanex16, NO WMMA/MFMA.
 *   - Cross-lane XOR uses DPP quad_perm (N=1,2), ds_swizzle (N=4,8,16), and __shfl_xor (N=32).
 */
#ifndef V10_COMMON_H
#define V10_COMMON_H

#include "v10_codecs.h"

#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
#if __AMDGCN_WAVEFRONT_SIZE != 64
#error "libv10 kernels are written for wave64 (gfx900)"
#endif
#endif

enum : int { kWave = 64 };
enum : int { kLdsCap = 64 * 1024 };

typedef unsigned int v10_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int v10_u32x2 __attribute__((ext_vector_type(2)));

/* Occupancy hint for gfx900 (256 VGPRs/SIMD: n=4 -> 64 VGPRs, n=2 -> 128 VGPRs, n=1 -> 256 VGPRs). */
#define V10_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

__device__ __forceinline__ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ float rcp(float x) { return __builtin_amdgcn_rcpf(x); }

typedef const uint16_t __attribute__((address_space(1))) *v10_gu16;
__device__ __forceinline__ uint32_t ldg_u16(const uint16_t* p) { return *(v10_gu16)p; }
__device__ __forceinline__ uint32_t ldg_u32(const uint32_t* p) {
    return *(const __attribute__((address_space(1))) uint32_t*)p;
}
__device__ __forceinline__ float ldg_f32(const float* p) {
    return *(const __attribute__((address_space(1))) float*)p;
}

/* ================================================================== wave64 lane maths
 *
 * Descending XOR butterfly over wave64: N in {1, 2, 4, 8, 16, 32}.
 *   N = 1  : DPP quad_perm:[1,0,3,2] (0xB1)
 *   N = 2  : DPP quad_perm:[2,3,0,1] (0x4E)
 *   N = 4,8,16 : ds_swizzle bitmask XOR within each 32-lane half ((N << 10) | 0x1F)
 *   N = 32 : __shfl_xor(v, 32, 64) crossing the two 32-lane halves (ds_bpermute_b32)
 */
template <int N>
__device__ __forceinline__ uint32_t v10_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "lane xor within wave64");
    if constexpr (N == 1) {
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0xB1, 0xf, 0xf, true);
    } else if constexpr (N == 2) {
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x4E, 0xf, 0xf, true);
    } else if constexpr (N < 32) {
        return (uint32_t)__builtin_amdgcn_ds_swizzle((int)v, (N << 10) | 0x1F);
    } else {
        return (uint32_t)__shfl_xor((int)v, 32, 64);
    }
}

template <int N>
__device__ __forceinline__ float v10_xor_lane(float v) {
    return __uint_as_float(v10_xor_lane_u32<N>(__float_as_uint(v)));
}

template <int N>
__device__ __forceinline__ unsigned long long v10_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = v10_xor_lane_u32<N>((uint32_t)v);
    const uint32_t hi = v10_xor_lane_u32<N>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ float wave_sum(float v) {
    v += v10_xor_lane<32>(v);
    v += v10_xor_lane<16>(v);
    v += v10_xor_lane<8>(v);
    v += v10_xor_lane<4>(v);
    v += v10_xor_lane<2>(v);
    v += v10_xor_lane<1>(v);
    return v;
}

/* Zero-LDS DPP wave64 reduction (requires all 64 lanes active):
 *   1. Quad butterfly via mov_dpp (XOR 1 = 0xB1, XOR 2 = 0x4E) -> 4-lane sums.
 *   2. Row reduction via row_shr:4 (0x114) + row_shr:8 (0x118) -> 16-lane sums in lanes 15,31,47,63.
 *   3. 4 scalar readlanes -> exact 64-lane sum with zero ds_swizzle / ds_bpermute / LDS waits. */
__device__ __forceinline__ float wave_sum_dpp(float v) {
    v += __uint_as_float(__builtin_amdgcn_mov_dpp((int)__float_as_uint(v), 0xB1, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp((int)__float_as_uint(v), 0x4E, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp((int)__float_as_uint(v), 0x114, 0xF, 0xF, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp((int)__float_as_uint(v), 0x118, 0xF, 0xF, true));
    const float s0 = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(v), 15));
    const float s1 = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(v), 31));
    const float s2 = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(v), 47));
    const float s3 = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(v), 63));
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, v10_xor_lane<32>(v));
    v = fmaxf(v, v10_xor_lane<16>(v));
    v = fmaxf(v, v10_xor_lane<8>(v));
    v = fmaxf(v, v10_xor_lane<4>(v));
    v = fmaxf(v, v10_xor_lane<2>(v));
    v = fmaxf(v, v10_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ int32_t wave_sum_i32(int32_t v) {
    v += (int32_t)v10_xor_lane_u32<32>((uint32_t)v);
    v += (int32_t)v10_xor_lane_u32<16>((uint32_t)v);
    v += (int32_t)v10_xor_lane_u32<8>((uint32_t)v);
    v += (int32_t)v10_xor_lane_u32<4>((uint32_t)v);
    v += (int32_t)v10_xor_lane_u32<2>((uint32_t)v);
    v += (int32_t)v10_xor_lane_u32<1>((uint32_t)v);
    return v;
}

template <int W>
__device__ __forceinline__ float v10_xor_sum(float v) {
    static_assert(W >= 1 && W <= 64 && (W & (W - 1)) == 0, "power-of-two group within wave64");
    if constexpr (W >= 64) v += v10_xor_lane<32>(v);
    if constexpr (W >= 32) v += v10_xor_lane<16>(v);
    if constexpr (W >= 16) v += v10_xor_lane<8>(v);
    if constexpr (W >= 8)  v += v10_xor_lane<4>(v);
    if constexpr (W >= 4)  v += v10_xor_lane<2>(v);
    if constexpr (W >= 2)  v += v10_xor_lane<1>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float v10_xor_max(float v) {
    static_assert(W >= 1 && W <= 64 && (W & (W - 1)) == 0, "power-of-two group within wave64");
    if constexpr (W >= 64) v = fmaxf(v, v10_xor_lane<32>(v));
    if constexpr (W >= 32) v = fmaxf(v, v10_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, v10_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, v10_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, v10_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, v10_xor_lane<1>(v));
    return v;
}

template <int W>
__device__ __forceinline__ int32_t v10_xor_sum_i32(int32_t v) {
    static_assert(W >= 1 && W <= 64 && (W & (W - 1)) == 0, "power-of-two group within wave64");
    if constexpr (W >= 64) v += (int32_t)v10_xor_lane_u32<32>((uint32_t)v);
    if constexpr (W >= 32) v += (int32_t)v10_xor_lane_u32<16>((uint32_t)v);
    if constexpr (W >= 16) v += (int32_t)v10_xor_lane_u32<8>((uint32_t)v);
    if constexpr (W >= 8)  v += (int32_t)v10_xor_lane_u32<4>((uint32_t)v);
    if constexpr (W >= 4)  v += (int32_t)v10_xor_lane_u32<2>((uint32_t)v);
    if constexpr (W >= 2)  v += (int32_t)v10_xor_lane_u32<1>((uint32_t)v);
    return v;
}

/* Inclusive prefix sum across all 64 lanes (4 rows of 16). Every lane must be active. */
__device__ __forceinline__ uint32_t wave_prefix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true); /* row_shr:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true); /* row_shr:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true); /* row_shr:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true); /* row_shr:8 */
    const uint32_t r0 = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
    const uint32_t r1 = (uint32_t)__builtin_amdgcn_readlane((int)x, 31);
    const uint32_t r2 = (uint32_t)__builtin_amdgcn_readlane((int)x, 47);
    if (lane >= 48) return x + r0 + r1 + r2;
    if (lane >= 32) return x + r0 + r1;
    if (lane >= 16) return x + r0;
    return x;
}

template <int NTHREADS>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    static_assert(NTHREADS >= kWave && (NTHREADS % kWave) == 0, "block must be whole wave64s");
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_sum(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    if constexpr (NWAVES == 1) return lds[0];
    float t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) t += lds[i];
    return t;
}

template <int NTHREADS>
__device__ __forceinline__ float block_max(float v, float* lds) {
    static_assert(NTHREADS >= kWave && (NTHREADS % kWave) == 0, "block must be whole wave64s");
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_max(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    if constexpr (NWAVES == 1) return lds[0];
    float t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) t = fmaxf(t, lds[i]);
    return t;
}

__device__ __forceinline__ void sched_barrier() { __builtin_amdgcn_sched_barrier(0); }
__device__ __forceinline__ void group_barrier() { __syncthreads(); }

/* MI25 (gfx900): 4 SIMDs/CU x 10 wave64 slots/SIMD = 40 wave slots/CU. */
static inline int wave_slot_count() {
    int dev = 0, cu = 0;
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev);
    return 40 * cu;
}

#endif /* V10_COMMON_H */
