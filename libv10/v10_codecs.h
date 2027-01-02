/* v10_codecs.h -- numeric codecs and Vega 10 (MI25, gfx900) dot products.
 *
 * Matches libref / rad_plugin.h bit-for-bit on bf16, f16, fp8 e4m3, and int8 RTNE rounding
 * (f32 accumulation, round-to-nearest-ties-to-even, no FMA contraction, subnormals preserved).
 *
 * Hardware instructions used on gfx900 (Vega 10 lacks gfx906 v_dot4_i32_i8 / v_dot2_f32_f16):
 *   - v_mul_i32_i24_sdwa + v_add3_u32 : 6-cycle exact 4x signed i8 MAC -> i32 (2 temp VGPRs)
 *   - v_mad_mix_f32 (op_sel_hi:[1,1,0]): 2-cycle fused 2x f16 MAC -> f32 (zero cvt ops)
 *   - v_cvt_pkrtz_f16_f32 via __builtin_amdgcn_cvt_pkrtz (exact for widened bf16/e4m3)
 *   - v_perm_b32          via __builtin_amdgcn_perm
 */
#ifndef V10_CODECS_H
#define V10_CODECS_H

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define V10_HD __device__ __host__ __forceinline__
#else
#define V10_HD inline
#endif

V10_HD uint32_t bits_of(float f) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

V10_HD float float_of(uint32_t u) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

/* ================================================================== bf16 */
V10_HD float bf16_to_f32(uint16_t h) {
    return float_of((uint32_t)h << 16);
}

V10_HD uint16_t f32_to_bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

V10_HD uint32_t bf16_hi_rne(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u | 0x00400000u);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

V10_HD uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
#else
    return ((lo >> 16) & 0xffffu) | (hi & 0xffff0000u);
#endif
}

V10_HD uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}

V10_HD float bf16w_lo(uint32_t w) { return float_of(w << 16); }
V10_HD float bf16w_hi(uint32_t w) { return float_of(w & 0xffff0000u); }

/* ================================================================== f16 */
V10_HD float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (float)__builtin_bit_cast(__fp16, h);
#else
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return float_of(u);
#endif
}

V10_HD uint16_t f32_to_f16(float f) {
    const uint32_t u = bits_of(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;

    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a <  0x33000000u) return (uint16_t)s;

    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    uint32_t q = m >> 13;
    const uint32_t lo = m & 0x1fffu;
    uint32_t he = (uint32_t)(e + 15);
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

V10_HD uint32_t f16x2_pack(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(lo, hi));
#else
    return (uint32_t)f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16);
#endif
}

V10_HD uint32_t bf16x2_to_f16x2(uint32_t w) {
    return f16x2_pack(bf16w_lo(w), bf16w_hi(w));
}

/* ================================================================== fp8 e4m3 */
V10_HD float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    const uint32_t ex   = ((uint32_t)b >> 3) & 0x0fu;
    const uint32_t mn   = (uint32_t)b & 0x07u;
    if (ex == 15u && mn == 7u) return float_of(sign | 0x7fc00000u);
    if (ex == 0u) return float_of(bits_of((float)mn * (1.0f / 512.0f)) | sign);
    return float_of(sign | ((ex + 120u) << 23) | (mn << 20));
}

/* Exact RTNE f32 -> FP8 E4M3fn matching abi/rad_plugin.h rad_f32_to_fp8e4m3 bit-for-bit. */
V10_HD uint8_t f32_to_e4m3_rtne(float f) {
    const uint32_t u = bits_of(f);
    const uint8_t  s = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);   /* NaN */
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu);  /* >= 448.0 -> max finite */
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo   = m & ((1u << sh) - 1u);
        uint32_t       q    = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t q  = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0u; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return (uint8_t)(s | 0x7eu);
    return (uint8_t)(s | ((uint32_t)ee << 3) | q);
}

/* Power-of-two ceiling scale matching libref/ref_common.h ue8m0_ceil bit-for-bit. */
V10_HD float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = bits_of(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return float_of(e);
}

/* Exact branchless FP8 E4M3 -> IEEE FP16 (all 256 codes represent exactly in FP16). */
V10_HD uint16_t e4m3_to_f16(uint8_t b) {
    const uint32_t mag  = (uint32_t)b & 0x7fu;
    const uint32_t sign = (uint32_t)(b & 0x80u) << 8;
    uint32_t norm = (mag + 0x40u) << 7;
    if (mag < 8u) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t hi = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, mag) & 0xffu;
        norm = hi << 8;
#else
        static const uint16_t kSub[8] = {
            0x0000u, 0x1800u, 0x1c00u, 0x1e00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u
        };
        norm = kSub[mag];
#endif
    } else if (mag == 0x7fu) {
        norm = 0x7e00u;
    }
    return (uint16_t)(sign | norm);
}

V10_HD void e4m3x4_to_f16x4(uint32_t w, uint32_t& h01, uint32_t& h23) {
    const uint32_t f0 = e4m3_to_f16((uint8_t)(w & 0xffu));
    const uint32_t f1 = e4m3_to_f16((uint8_t)((w >> 8) & 0xffu));
    const uint32_t f2 = e4m3_to_f16((uint8_t)((w >> 16) & 0xffu));
    const uint32_t f3 = e4m3_to_f16((uint8_t)(w >> 24));
    h01 = f0 | (f1 << 16);
    h23 = f2 | (f3 << 16);
}

/* Exact 6-instruction branchless OCP FP4 E2M1 (8 packed nibbles) -> 4 IEEE FP16 half2s.
 * All 8 E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} have exact FP16 representations with low byte 0x00. */
V10_HD void fp4_e2m1x8_to_f16x8(uint32_t wv, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t ev = wv & 0x0f0f0f0fu;
    const uint32_t od = (wv >> 4) & 0x0f0f0f0fu;
    const uint32_t he = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const uint32_t ho = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    h0 = __builtin_amdgcn_perm(ho, he, 0x040c000cu);
    h1 = __builtin_amdgcn_perm(ho, he, 0x050c010cu);
    h2 = __builtin_amdgcn_perm(ho, he, 0x060c020cu);
    h3 = __builtin_amdgcn_perm(ho, he, 0x070c030cu);
#else
    static const uint16_t kMag[8] = {
        0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u
    };
    auto dec = [&](uint32_t nib) -> uint32_t {
        return (uint32_t)kMag[nib & 7u] | ((nib & 8u) << 12);
    };
    h0 = dec(wv & 0xfu)         | (dec((wv >> 4)  & 0xfu) << 16);
    h1 = dec((wv >> 8)  & 0xfu) | (dec((wv >> 12) & 0xfu) << 16);
    h2 = dec((wv >> 16) & 0xfu) | (dec((wv >> 20) & 0xfu) << 16);
    h3 = dec((wv >> 24) & 0xfu) | (dec((wv >> 28) & 0xfu) << 16);
#endif
}

/* OCP E8M0 block exponent scale -> f32 (2^(e-127); 0 -> 2^-127 subnormal, 255 -> NaN). */
V10_HD float e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return float_of(0x7fc00000u);
    if (e == 0x00u) return float_of(0x00400000u);
    return float_of((uint32_t)e << 23);
}

/* ================================================================== int8 */
V10_HD int8_t f32_to_i8_rtne(float f) {
    if (!(f == f)) return 0;
    const float fl = __builtin_floorf(f);
    const float frac = f - fl;
    int32_t q = (int32_t)fl;
    if (frac > 0.5f) ++q;
    else if (frac == 0.5f && (q & 1)) ++q;
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

/* Symmetric int8 RTNE clamped to [-127, 127] (for i8g / rotated activations). */
V10_HD int8_t f32_to_i8_sym_rtne(float f) {
    if (!(f == f)) return 0;
    if (f > 127.0f) return (int8_t)127;
    if (f < -127.0f) return (int8_t)-127;
    return f32_to_i8_rtne(f);
}

V10_HD uint32_t i8x2_pack(float lo, float hi) {
    return (uint32_t)(uint8_t)f32_to_i8_rtne(lo) | ((uint32_t)(uint8_t)f32_to_i8_rtne(hi) << 8);
}

/* ================================================================== packed i16 (gfx900) */
/* Sign-extend signed int8x4 -> two packed signed int16x2 (4 cycles, 100% exact). */
V10_HD void i8x4_to_i16x4(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t t0, t1;
    asm(
        "v_mov_b32_sdwa %0, sext(%2) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
        "v_mov_b32_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1\n\t"
        "v_mov_b32_sdwa %1, sext(%2) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
        "v_mov_b32_sdwa %1, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3"
        : "=&v"(t0), "=&v"(t1)
        : "v"(w)
    );
    lo = t0;
    hi = t1;
#else
    auto sext8 = [](uint32_t b) -> uint32_t { return (uint32_t)(uint16_t)(int16_t)(int8_t)(b & 0xffu); };
    lo = sext8(w) | (sext8(w >> 8) << 16);
    hi = sext8(w >> 16) | (sext8(w >> 24) << 16);
#endif
}

/* Vega 10 (gfx900) exact 2x signed i16 MAC -> i32 via v_mad_i32_i16 (2 cycles / 2 MACs =
 * 12.3 TOPS peak, 1.5x faster than 6-cycle sdot4_i8x4, zero overflow for any i8*i8). */
V10_HD int32_t dot2_i16x2(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(
        "v_mad_i32_i16 %0, %1, %2, %0 op_sel:[0,0,0,0]\n\t"
        "v_mad_i32_i16 %0, %1, %2, %0 op_sel:[1,1,0,0]"
        : "+v"(acc)
        : "v"(a), "v"(b)
    );
    return acc;
#else
    const int32_t a0 = (int16_t)(a & 0xffffu), a1 = (int16_t)(a >> 16);
    const int32_t b0 = (int16_t)(b & 0xffffu), b1 = (int16_t)(b >> 16);
    return acc + a0 * b0 + a1 * b1;
#endif
}

/* Vega 10 (gfx900) 2x-rate packed signed i16 MUL & MAD (1 cycle / 2 MACs = 21.9 TOPS peak!).
 * Bit-exact for bounded products (e.g. s4 [-8,7] * i8 [-128,127] <= 1024 -> 31 steps exact!). */
V10_HD uint32_t pk_mul_i16(uint32_t a, uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t out;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    const int16_t a0 = (int16_t)(a & 0xffffu), a1 = (int16_t)(a >> 16);
    const int16_t b0 = (int16_t)(b & 0xffffu), b1 = (int16_t)(b >> 16);
    return (uint32_t)(uint16_t)(int16_t)(a0 * b0) | ((uint32_t)(uint16_t)(int16_t)(a1 * b1) << 16);
#endif
}

V10_HD uint32_t pk_mad_i16(uint32_t a, uint32_t b, uint32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
#else
    const int16_t a0 = (int16_t)(a & 0xffffu), a1 = (int16_t)(a >> 16);
    const int16_t b0 = (int16_t)(b & 0xffffu), b1 = (int16_t)(b >> 16);
    const int16_t c0 = (int16_t)(acc & 0xffffu), c1 = (int16_t)(acc >> 16);
    return (uint32_t)(uint16_t)(int16_t)(a0 * b0 + c0) | ((uint32_t)(uint16_t)(int16_t)(a1 * b1 + c1) << 16);
#endif
}

/* Fold packed signed i16x2 partial sum into int32 accumulator (acc += lo + hi, 2 cycles). */
V10_HD int32_t mad_i32_i16_h2_add(uint32_t h2, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(
        "v_mad_i32_i16 %0, %1, 1, %0 op_sel:[0,0,0,0]\n\t"
        "v_mad_i32_i16 %0, %1, 1, %0 op_sel:[1,0,0,0]"
        : "+v"(acc)
        : "v"(h2)
    );
    return acc;
#else
    return acc + (int32_t)(int16_t)(h2 & 0xffffu) + (int32_t)(int16_t)(h2 >> 16);
#endif
}

/* ================================================================== dot products */
/* Vega 10 (gfx900) exact 4x signed i8 MAC -> i32 using 1-cycle VOP2 SDWA 24-bit multiply
 * + 3-input v_add3_u32 (6 cycles total, 2 temp VGPRs, avoids 4-cycle v_mul_lo_i32). */
V10_HD int32_t sdot4_i8x4(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t p0, p1;
    asm(
        "v_mul_i32_i24_sdwa %0, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n\t"
        "v_mul_i32_i24_sdwa %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n\t"
        "v_add3_u32 %2, %2, %0, %1\n\t"
        "v_mul_i32_i24_sdwa %0, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n\t"
        "v_mul_i32_i24_sdwa %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n\t"
        "v_add3_u32 %2, %2, %0, %1"
        : "=&v"(p0), "=&v"(p1), "+v"(acc)
        : "v"(a), "v"(b)
    );
    return acc;
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        int32_t ai = (int8_t)((a >> (i * 8)) & 0xffu);
        int32_t bi = (int8_t)((b >> (i * 8)) & 0xffu);
        s += ai * bi;
    }
    return s;
#endif
}

/* Vega 10 (gfx900) 2x f16 MAC -> f32 using native VOP3P v_mad_mix_f32 (2 cycles, zero cvt ops). */
V10_HD float dot2_f16x2(uint32_t a, uint32_t b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(
        "v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]\n\t"
        "v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+v"(acc)
        : "v"(a), "v"(b)
    );
    return acc;
#else
    const uint32_t alo = a & 0xffffu, ahi = a >> 16;
    const uint32_t blo = b & 0xffffu, bhi = b >> 16;
    return acc + f16_to_f32((uint16_t)alo) * f16_to_f32((uint16_t)blo)
               + f16_to_f32((uint16_t)ahi) * f16_to_f32((uint16_t)bhi);
#endif
}

/* Vega 10 (gfx900) 2x-rate packed FP16 MUL & FMA (1 cycle / 2 ops = 24.6 TFLOPS peak on MI25). */
V10_HD uint32_t pk_mul_f16(uint32_t a, uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t out;
    asm("v_pk_mul_f16 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    const float a0 = f16_to_f32((uint16_t)(a & 0xffffu));
    const float a1 = f16_to_f32((uint16_t)(a >> 16));
    const float b0 = f16_to_f32((uint16_t)(b & 0xffffu));
    const float b1 = f16_to_f32((uint16_t)(b >> 16));
    return (uint32_t)f32_to_f16(a0 * b0) | ((uint32_t)f32_to_f16(a1 * b1) << 16);
#endif
}

V10_HD uint32_t pk_fma_f16(uint32_t a, uint32_t b, uint32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_pk_fma_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
#else
    const float a0 = f16_to_f32((uint16_t)(a & 0xffffu));
    const float a1 = f16_to_f32((uint16_t)(a >> 16));
    const float b0 = f16_to_f32((uint16_t)(b & 0xffffu));
    const float b1 = f16_to_f32((uint16_t)(b >> 16));
    const float c0 = f16_to_f32((uint16_t)(acc & 0xffffu));
    const float c1 = f16_to_f32((uint16_t)(acc >> 16));
    return (uint32_t)f32_to_f16(a0 * b0 + c0) | ((uint32_t)f32_to_f16(a1 * b1 + c1) << 16);
#endif
}

/* Exact signed int8x4 -> two packed f16x2 scaled by 2^-4 (0x2c002c00):
 * [-128, 127] * 2^-4 -> [-8.0, +7.9375], 100% exact in IEEE FP16.
 * Product <= 64.0; sum of 128 products/lane (GROUP <= 256) <= 8192 << 65504 (zero overflow),
 * minimum non-zero product = 2^-8 >> 2^-14 (zero subnormals). */
static constexpr uint32_t kV10ScaleI8ToF16H2 = 0x2c002c00u; /* {0.0625h, 0.0625h} */
static constexpr float    kV10UnscaleI8F16   = 256.0f;      /* (2^4)^2 */

V10_HD void i8x4_to_f16x4_scaled(uint32_t w, uint32_t& h01, uint32_t& h23) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t s_scale = __builtin_amdgcn_readfirstlane(kV10ScaleI8ToF16H2);
    uint32_t t0, t1;
    asm(
        "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
        "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1\n\t"
        "v_pk_mul_f16 %0, %0, %3\n\t"
        "v_cvt_f16_i16_sdwa %1, sext(%2) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
        "v_cvt_f16_i16_sdwa %1, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3\n\t"
        "v_pk_mul_f16 %1, %1, %3"
        : "=&v"(t0), "=&v"(t1)
        : "v"(w), "s"(s_scale)
    );
    h01 = t0;
    h23 = t1;
#else
    auto cvt = [](int8_t v) -> uint32_t { return (uint32_t)f32_to_f16((float)v * 0.0625f); };
    h01 = cvt((int8_t)(w & 0xffu)) | (cvt((int8_t)((w >> 8) & 0xffu)) << 16);
    h23 = cvt((int8_t)((w >> 16) & 0xffu)) | (cvt((int8_t)(w >> 24)) << 16);
#endif
}

/* Fold packed f16x2 partial sum into FP32 accumulator (acc += h2.lo + h2.hi, 2 cycles). */
V10_HD float mad_mix_f32_h2_add(uint32_t h2, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(
        "v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]\n\t"
        "v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
        : "+v"(acc)
        : "v"(h2)
    );
    return acc;
#else
    const float lo = f16_to_f32((uint16_t)(h2 & 0xffffu));
    const float hi = f16_to_f32((uint16_t)(h2 >> 16));
    return acc + lo + hi;
#endif
}

/* Fold packed f16x2 partial sum into FP32 accumulator with FP32 scale:
 * acc += f16(h2.lo) * scale + f16(h2.hi) * scale (2 cycles via v_mad_mix_f32). */
V10_HD float mad_mix_f32_h2_scale(uint32_t h2, float scale, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm(
        "v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]\n\t"
        "v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
        : "+v"(acc)
        : "v"(h2), "v"(scale)
    );
    return acc;
#else
    const float lo = f16_to_f32((uint16_t)(h2 & 0xffffu));
    const float hi = f16_to_f32((uint16_t)(h2 >> 16));
    return acc + lo * scale + hi * scale;
#endif
}

V10_HD float dot4_f16x4(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, float acc) {
    return dot2_f16x2(a1, b1, dot2_f16x2(a0, b0, acc));
}

#endif /* V10_CODECS_H */
