/* v10_iqr.h -- IQR (narrow int8-grid) and w2a8 weight layouts for Vega 10 (MI25, gfx900).
 *
 * Pure C++ (no HIP headers), shared by host layout hooks (v10_iqr_layout.cpp) and device kernels
 * (v10_gemm_iqr.hip, v10_iqr_embed.hip, v10_logits_vocab.hip, v10_gemm_w2a8.hip).
 *
 * Byte layout matches libr4d/r4d_iqr.h bit-for-bit on all IQR GEMM, vocab, and embed planes:
 *   - Unit: 16-row x 128-K tile, 32 lane segments of lane_bits() each. For trellis forms
 *     (is_trellis(kind)), each unit appends a 256-byte inline continuation tail (32 lanes x 4
 *     uint16_t words holding bits 0..15 of each column in the predecessor tile rp within the
 *     tail-biting run) and stores all 256*(B+1) bytes in 32-lane interleaved 16B SOA chunks
 *     (with a final 8B tail chunk for even B), enabling zero-LDS, zero-barrier coalesced NT
 *     loads directly into registers on gfx900.
 *   - Trellis segment `sub` (0..31): columns 4*sub + e (e = 0..3), 16 codes per column bottom-up
 *     (row 15 of the tile first, row 0 last), continuing into the tile above (tail-biting per run).
 *   - TrellisMad aux: two uint32 constants (A, B) at aux_off(); value of state st is
 *     bytesum((st * A + B) & 0x3F3F3F3F) - 126.
 *   - Scale buffer: kRowF32 stores N f32 row scales followed at cf_off() by K/128 f32 block factors;
 *     kBf16 / kE4m3* store tile-major [N/16][K/128][16] scales with optional s2_off() / blk_off().
 *   - Embed table: row-major packed codes followed by aux, scales, s2, blk at embed_off().
 */
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define V10_IQR_HD __host__ __device__
#else
#define V10_IQR_HD
#endif

namespace v10_iqr {

enum Kind : uint32_t {
    kSigned     = 1,
    kZero       = 2,
    kTable      = 3,
    kGrid       = 4,
    kTrellis    = 5,
    kTrellisMad = 6,
};

enum Scale : uint32_t {
    kBf16       = 0,
    kE4m3Tensor = 1,
    kE4m3Row    = 2,
    kRowF32     = 3,
};

/* Plugin-private dtype bases (>= RAD_DT_PLUGIN_BASE). */
constexpr uint32_t V10_DT_IQR_W   = 0x40000000u;
constexpr uint32_t V10_DT_IQR_S   = 0x50000000u;
constexpr uint32_t kWordMask      = 0x0FFFFFFFu;

/* Plugin-private dtypes for MTP U2 w2a8 weights (packed u2 codes + (f16 scale, u8 zero) dwords). */
constexpr uint32_t V10_DT_W2_PACK = 0x60000001u;
constexpr uint32_t V10_DT_W2_SZ   = 0x60000002u;

struct Form {
    uint32_t kind  = 0;   /* Kind */
    uint32_t bits  = 0;   /* B: code bits */
    uint32_t lv    = 0;   /* Grid: log2 V */
    uint32_t L     = 0;   /* Trellis: state bits */
    uint32_t lrb   = 0;   /* Trellis: log2 rows per scale (tcq_rb), 0 for per-row */
    uint32_t scale = 0;   /* Scale */
    uint32_t lrun  = 0;   /* Trellis: log2 rows per run */
    uint32_t rot   = 0;   /* Embed: 1 when each 128-K group is fwht128-rotated */
};

V10_IQR_HD constexpr uint32_t word(const Form& f) {
    return (f.kind & 15u) | ((f.bits & 31u) << 4) | ((f.lv & 7u) << 9) | ((f.L & 31u) << 12) |
           ((f.lrb & 7u) << 17) | ((f.scale & 3u) << 20) | ((f.lrun & 15u) << 22) |
           ((f.rot & 1u) << 26);
}

V10_IQR_HD constexpr Form form(uint32_t w) {
    Form f;
    f.kind  = w & 15u;
    f.bits  = (w >> 4) & 31u;
    f.lv    = (w >> 9) & 7u;
    f.L     = (w >> 12) & 31u;
    f.lrb   = (w >> 17) & 7u;
    f.scale = (w >> 20) & 3u;
    f.lrun  = (w >> 22) & 15u;
    f.rot   = (w >> 26) & 1u;
    return f;
}

V10_IQR_HD constexpr bool is_weight_dtype(uint32_t dt) { return (dt & ~kWordMask) == V10_DT_IQR_W; }
V10_IQR_HD constexpr bool is_scale_dtype(uint32_t dt)  { return (dt & ~kWordMask) == V10_DT_IQR_S; }
V10_IQR_HD constexpr bool is_trellis(uint32_t kind)    { return kind == kTrellis || kind == kTrellisMad; }

V10_IQR_HD constexpr uint32_t lane_bits(const Form& f) {
    return f.kind == kGrid ? (64u >> f.lv) * f.bits : 64u * f.bits;
}

V10_IQR_HD constexpr int64_t unit_bytes(const Form& f) {
    return 4 * (int64_t)lane_bits(f) + (is_trellis(f.kind) ? 256 : 0);
}

V10_IQR_HD constexpr int64_t codes_bytes(const Form& f, int64_t N, int64_t K) {
    return (N / 16) * (K / 128) * unit_bytes(f);
}

V10_IQR_HD constexpr int64_t align256(int64_t b) { return (b + 255) / 256 * 256; }

V10_IQR_HD constexpr int64_t aux_off(const Form& f, int64_t N, int64_t K) {
    return align256(codes_bytes(f, N, K) + 16);
}

V10_IQR_HD constexpr int64_t aux_bytes(const Form& f, int64_t N, int64_t K) {
    return f.kind == kTable      ? 256
         : f.kind == kGrid       ? (((int64_t)1 << f.bits) << f.lv)
         : f.kind == kTrellis    ? ((int64_t)1 << f.L)
         : f.kind == kTrellisMad ? 8
         : f.kind == kZero       ? N * (K / 128)
         : 0;
}

V10_IQR_HD constexpr int64_t weight_bytes(const Form& f, int64_t N, int64_t K) {
    return aux_off(f, N, K) + align256(aux_bytes(f, N, K) + 16);
}

V10_IQR_HD constexpr int64_t s1_bytes(const Form& f, int64_t N, int64_t K) {
    return f.scale == kRowF32 ? N * 4 : N * (K / 128) * (f.scale == kBf16 ? 2 : 1);
}

V10_IQR_HD constexpr int64_t cf_off(const Form& f, int64_t N, int64_t K) {
    return align256(s1_bytes(f, N, K));
}

V10_IQR_HD constexpr int64_t s2_off(const Form& f, int64_t N, int64_t K) {
    return align256(s1_bytes(f, N, K));
}

V10_IQR_HD constexpr int64_t s2_bytes(const Form& f, int64_t N) {
    return f.scale == kE4m3Tensor ? 16 : f.scale == kE4m3Row ? 4 * N : 0;
}

V10_IQR_HD constexpr int64_t blk_off(const Form& f, int64_t N, int64_t K) {
    return s2_off(f, N, K) + align256(s2_bytes(f, N));
}

V10_IQR_HD constexpr int64_t scale_bytes(const Form& f, int64_t N, int64_t K) {
    return f.scale == kRowF32
         ? cf_off(f, N, K) + align256((K / 128) * 4)
         : blk_off(f, N, K) + (f.lrb ? align256((N >> f.lrb) * (K / 128) * 2) : 0);
}

V10_IQR_HD constexpr int64_t tile_major(int64_t r, int64_t kb, int64_t nkb) {
    return ((r / 16) * nkb + kb) * 16 + (r % 16);
}

/* Built GEMM forms for Vega 10:
 *   - MAD Trellis (IQ*-V4) across B in 2..7, L in {15,16}, lrb = 0, under kRowF32, kBf16, and
 *     kE4m3Tensor scales (any trellis run length lrun >= 4 via runtime arg).
 *   - Signed rotated integer quants (kSigned) across B in {2, 3, 4} under kBf16 scales.
 *   - Int8 LUT rotated 3-bit / 4-bit quants (kTable, B={3,4}) under kBf16 scales (v_perm_b32 unpack). */
#define V10_IQR_FORMS(X)                                                                          \
    X(kTrellisMad, 2, 0, 16, 0, kRowF32)     X(kTrellisMad, 3, 0, 16, 0, kRowF32)                 \
    X(kTrellisMad, 4, 0, 16, 0, kRowF32)     X(kTrellisMad, 5, 0, 16, 0, kRowF32)                 \
    X(kTrellisMad, 6, 0, 16, 0, kRowF32)     X(kTrellisMad, 7, 0, 16, 0, kRowF32)                 \
    X(kTrellisMad, 2, 0, 15, 0, kRowF32)                                                          \
    X(kTrellisMad, 2, 0, 16, 0, kBf16)       X(kTrellisMad, 3, 0, 16, 0, kBf16)                   \
    X(kTrellisMad, 4, 0, 16, 0, kBf16)       X(kTrellisMad, 5, 0, 16, 0, kBf16)                   \
    X(kTrellisMad, 6, 0, 16, 0, kBf16)       X(kTrellisMad, 7, 0, 16, 0, kBf16)                   \
    X(kTrellisMad, 2, 0, 16, 0, kE4m3Tensor) X(kTrellisMad, 3, 0, 16, 0, kE4m3Tensor)             \
    X(kTrellisMad, 4, 0, 16, 0, kE4m3Tensor) X(kTrellisMad, 5, 0, 16, 0, kE4m3Tensor)             \
    X(kTrellisMad, 6, 0, 16, 0, kE4m3Tensor) X(kTrellisMad, 7, 0, 16, 0, kE4m3Tensor)             \
    X(kSigned, 2, 0, 0, 0, kBf16)            X(kSigned, 3, 0, 0, 0, kBf16)                        \
    X(kSigned, 4, 0, 0, 0, kBf16)            X(kTable, 3, 0, 0, 0, kBf16)                         \
    X(kTable, 4, 0, 0, 0, kBf16)

V10_IQR_HD constexpr bool is_signed_rowmajor(const Form& f) {
    return ((f.kind == kSigned && (f.bits == 2u || f.bits == 4u)) ||
            (f.kind == kTable && f.bits == 4u)) && f.scale == kBf16;
}

V10_IQR_HD constexpr uint32_t kernel_word(uint32_t w) {
    return word(Form{ form(w).kind, form(w).bits, form(w).lv, form(w).L, form(w).lrb,
                      form(w).scale, 0, form(w).rot });
}

V10_IQR_HD constexpr bool built(uint32_t w) {
#define V10_IQR_IS(k, b, lv, l, lrb, sc) \
    kernel_word(w) == word(Form{ k, b, lv, l, lrb, sc, 0, 0 }) ||
    return V10_IQR_FORMS(V10_IQR_IS) false;
#undef V10_IQR_IS
}

/* Embedding forms built in v10_iqr_embed.hip (matches libr4d/r4d_iqr.h). */
#define V10_IQR_EMBED_FORMS(X)                                                                    \
    X(kTable, 2, 0, 0, 0, kBf16, 0) X(kTable, 3, 0, 0, 0, kBf16, 0)                               \
    X(kTable, 4, 0, 0, 0, kBf16, 0) X(kTable, 5, 0, 0, 0, kBf16, 0)                               \
    X(kTable, 2, 0, 0, 0, kBf16, 1) X(kTable, 3, 0, 0, 0, kBf16, 1)                               \
    X(kTable, 4, 0, 0, 0, kBf16, 1) X(kTable, 5, 0, 0, 0, kBf16, 1)                               \
    X(kZero, 6, 0, 0, 0, kBf16, 0)  X(kZero, 7, 0, 0, 0, kBf16, 0)                                \
    X(kZero, 8, 0, 0, 0, kBf16, 0)  X(kSigned, 8, 0, 0, 0, kBf16, 0)                              \
    X(kTrellis, 2, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 3, 0, 12, 0, kE4m3Tensor, 1)             \
    X(kTrellis, 4, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 5, 0, 12, 0, kE4m3Tensor, 1)             \
    X(kTrellis, 6, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 7, 0, 12, 0, kE4m3Tensor, 1)

V10_IQR_HD constexpr bool embed_built(uint32_t w) {
#define V10_IQR_EIS(k, b, lv, l, lrb, sc, r) \
    kernel_word(w) == word(Form{ k, b, lv, l, lrb, sc, 0, r }) ||
    return V10_IQR_EMBED_FORMS(V10_IQR_EIS) false;
#undef V10_IQR_EIS
}

struct EmbedOff {
    int64_t codes_row, aux, sc, s2, blk, bytes;
};

V10_IQR_HD constexpr int64_t code_cols(const Form& f, int64_t K) {
    return f.kind == kGrid ? (K >> f.lv) : K;
}

V10_IQR_HD constexpr EmbedOff embed_off(const Form& f, int64_t rows, int64_t K) {
    EmbedOff o{};
    o.codes_row = (code_cols(f, K) * f.bits + 7) / 8;
    o.aux       = align256(rows * o.codes_row + 16);
    const int64_t aux_b = f.kind == kZero ? rows * (K / 128) : aux_bytes(f, rows, K);
    o.sc        = o.aux + align256(aux_b + 16);
    o.s2        = o.sc + align256(rows * (K / 128) * (f.scale == kBf16 ? 2 : 1));
    o.blk       = o.s2 + align256(s2_bytes(f, rows));
    o.bytes     = o.blk + (f.lrb ? align256((rows >> f.lrb) * (K / 128) * 2) : 0);
    return o;
}

V10_IQR_HD constexpr uint32_t span(const Form& f) { return (f.L + f.bits - 1) / f.bits; }

/* Self-inverse 4x4 2-bit transpose within a 32-bit dword (16 u2 codes):
 * canonical code c_{4*r + col} at bit (8*r + 2*col) <-> packed bit (8*col + 2*r).
 * In packed form: (w >> (2*r)) & 0x03030303u yields [c_{4*r+0}, c_{4*r+1}, c_{4*r+2}, c_{4*r+3}]
 * directly in the four byte lanes as exact unsigned/signed int8x4 for hardware sdot4_i8x4. */
V10_IQR_HD constexpr uint32_t w2_transpose4x4(uint32_t x) {
    uint32_t t = (x ^ (x >> 6)) & 0x00CC00CCu;
    x ^= t ^ (t << 6);
    t = (x ^ (x >> 12)) & 0x0000F0F0u;
    return x ^ t ^ (t << 12);
}

/* Signed kSigned B=4 (RAD_I4) dword packing (8 two's-complement nibbles c0..c7):
 * Bias-encodes u_i = (c_i ^ 8) in [0..15] and de-interleaves into byte j = (u_{j+4} << 4) | u_j.
 * Device unpack into two signed int8x4 dwords takes 7 full-rate VALU ops (0.875 VALU/wt, no perm):
 *   b_lo = (( w       & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;  // [c0, c1, c2, c3]
 *   b_hi = (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;  // [c4, c5, c6, c7] */
V10_IQR_HD constexpr uint32_t i4_pack8(uint32_t x) {
    const uint32_t u  = x ^ 0x88888888u;
    const uint32_t c0 = (u >>  0) & 0xFu;
    const uint32_t c1 = (u >>  4) & 0xFu;
    const uint32_t c2 = (u >>  8) & 0xFu;
    const uint32_t c3 = (u >> 12) & 0xFu;
    const uint32_t c4 = (u >> 16) & 0xFu;
    const uint32_t c5 = (u >> 20) & 0xFu;
    const uint32_t c6 = (u >> 24) & 0xFu;
    const uint32_t c7 = (u >> 28) & 0xFu;
    return (c0 | (c4 << 4))
         | ((c1 | (c5 << 4)) << 8)
         | ((c2 | (c6 << 4)) << 16)
         | ((c3 | (c7 << 4)) << 24);
}

V10_IQR_HD constexpr uint32_t i4_unpack8(uint32_t w) {
    const uint32_t c0 = (w >>  0) & 0xFu;
    const uint32_t c4 = (w >>  4) & 0xFu;
    const uint32_t c1 = (w >>  8) & 0xFu;
    const uint32_t c5 = (w >> 12) & 0xFu;
    const uint32_t c2 = (w >> 16) & 0xFu;
    const uint32_t c6 = (w >> 20) & 0xFu;
    const uint32_t c3 = (w >> 24) & 0xFu;
    const uint32_t c7 = (w >> 28) & 0xFu;
    const uint32_t u  = c0 | (c1 << 4) | (c2 << 8) | (c3 << 12)
                      | (c4 << 16) | (c5 << 20) | (c6 << 24) | (c7 << 28);
    return u ^ 0x88888888u;
}

/* Table-indexed kTable B=4 (RAD_U4 + 16-entry int8 LUT) dword packing (8 unsigned indices c0..c7):
 * Packs (a = c_j, b = c_{j+4}) into byte j as:
 *   byte_j = (a & 7) | ((b & 7) << 3) | ((a & 8) << 3) | ((b & 8) << 4)
 * Exploits gfx900 v_perm_b32's hardware rule (selector >= 13 -> 0xFF) so 16-entry LUT unpack of
 * 8 weights into two signed int8x4 dwords takes only 11 VALU ops (1.375 VALU/wt, 4 table words):
 *   s0_lo =  w        & 0x47474747u;  s0_hi = s0_lo ^ 0x40404040u;
 *   b_lo  = v_perm_b32(t1, t0, s0_lo) & v_perm_b32(t3, t2, s0_hi);
 *   s1_lo = (w >> 3u) & 0x17171717u;  s1_hi = s1_lo ^ 0x10101010u;
 *   b_hi  = v_perm_b32(t1, t0, s1_lo) & v_perm_b32(t3, t2, s1_hi); */
V10_IQR_HD constexpr uint32_t t4_pack8(uint32_t x) {
    uint32_t w = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t a = (x >> (4 * j)) & 0xFu;
        const uint32_t b = (x >> (4 * (j + 4))) & 0xFu;
        const uint32_t by = (a & 7u) | ((b & 7u) << 3) | ((a & 8u) << 3) | ((b & 8u) << 4);
        w |= by << (8 * j);
    }
    return w;
}

V10_IQR_HD constexpr uint32_t t4_unpack8(uint32_t w) {
    uint32_t x = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t by = (w >> (8 * j)) & 0xFFu;
        const uint32_t a  = (by & 7u) | ((by >> 3) & 8u);
        const uint32_t b  = ((by >> 3) & 7u) | ((by >> 4) & 8u);
        x |= (a << (4 * j)) | (b << (4 * (j + 4)));
    }
    return x;
}

/* Signed kSigned B=2 (RAD_I2) dword packing (16 two's-complement 2-bit codes c0..c15):
 * Flips sign bits (u_i = c_i ^ 2 in [0..3]) then applies w2_transpose4x4 so device unpack is:
 *   d_r = (((w >> (2*r)) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;  // 0.9375 VALU/wt */
V10_IQR_HD constexpr uint32_t i2_pack16(uint32_t x) {
    return w2_transpose4x4(x ^ 0xAAAAAAAAu);
}

V10_IQR_HD constexpr uint32_t i2_unpack16(uint32_t w) {
    return w2_transpose4x4(w) ^ 0xAAAAAAAAu;
}

/* Signed kSigned B=3 (RAD_I3) 32-code (12 canonical bytes -> 3 dwords) planar packing:
 * Bias-encodes u_i = (c_i ^ 4) in [0..7] and packs the 8 codes of byte-lane col (u[4*t + col],
 * t=0..7, 24 bits total) into bytes col of (w0, w1, w2). Zero padding, zero v_perm on device! */
V10_IQR_HD inline void i3_pack32(const uint8_t src[12], uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    uint32_t u[32];
    for (int i = 0; i < 32; ++i) {
        const int bit = i * 3;
        const int by  = bit >> 3;
        const int sh  = bit & 7;
        uint32_t v = src[by];
        if (sh + 3 > 8) v |= (uint32_t)src[by + 1] << 8;
        u[i] = ((v >> sh) & 7u) ^ 4u;
    }
    w0 = 0u; w1 = 0u; w2 = 0u;
    for (int col = 0; col < 4; ++col) {
        const uint32_t lane24 = (u[ 0 + col] <<  0) | (u[ 4 + col] <<  3)
                              | (u[ 8 + col] <<  6) | (u[12 + col] <<  9)
                              | (u[16 + col] << 12) | (u[20 + col] << 15)
                              | (u[24 + col] << 18) | (u[28 + col] << 21);
        w0 |= ((lane24 >>  0) & 0xFFu) << (8 * col);
        w1 |= ((lane24 >>  8) & 0xFFu) << (8 * col);
        w2 |= ((lane24 >> 16) & 0xFFu) << (8 * col);
    }
}

V10_IQR_HD inline void i3_unpack32(uint32_t w0, uint32_t w1, uint32_t w2, uint8_t dst[12]) {
    uint32_t c[32];
    for (int col = 0; col < 4; ++col) {
        const uint32_t lane24 = ((w0 >> (8 * col)) & 0xFFu)
                              | (((w1 >> (8 * col)) & 0xFFu) <<  8)
                              | (((w2 >> (8 * col)) & 0xFFu) << 16);
        for (int t = 0; t < 8; ++t) {
            c[4 * t + col] = ((lane24 >> (3 * t)) & 7u) ^ 4u;
        }
    }
    for (int i = 0; i < 12; ++i) dst[i] = 0u;
    for (int i = 0; i < 32; ++i) {
        const int bit = i * 3;
        const int by  = bit >> 3;
        const int sh  = bit & 7;
        const uint32_t v = c[i] << sh;
        dst[by] |= (uint8_t)(v & 0xFFu);
        if (sh + 3 > 8) dst[by + 1] |= (uint8_t)((v >> 8) & 0xFFu);
    }
}

/* Table-indexed kTable B=3 (RAD_U3 + 8-entry int8 LUT) 32-code planar packing:
 * Identical planar lane24 bit layout to i3_pack32 without the signed ^4 bias flip, so device
 * unpack maps each 4-byte index dword u in [0..7] directly via single-op v_perm_b32(tbl_hi, tbl_lo, u). */
V10_IQR_HD inline void t3_pack32(const uint8_t src[12], uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    uint32_t u[32];
    for (int i = 0; i < 32; ++i) {
        const int bit = i * 3;
        const int by  = bit >> 3;
        const int sh  = bit & 7;
        uint32_t v = src[by];
        if (sh + 3 > 8) v |= (uint32_t)src[by + 1] << 8;
        u[i] = (v >> sh) & 7u;
    }
    w0 = 0u; w1 = 0u; w2 = 0u;
    for (int col = 0; col < 4; ++col) {
        const uint32_t lane24 = (u[ 0 + col] <<  0) | (u[ 4 + col] <<  3)
                              | (u[ 8 + col] <<  6) | (u[12 + col] <<  9)
                              | (u[16 + col] << 12) | (u[20 + col] << 15)
                              | (u[24 + col] << 18) | (u[28 + col] << 21);
        w0 |= ((lane24 >>  0) & 0xFFu) << (8 * col);
        w1 |= ((lane24 >>  8) & 0xFFu) << (8 * col);
        w2 |= ((lane24 >> 16) & 0xFFu) << (8 * col);
    }
}

V10_IQR_HD inline void t3_unpack32(uint32_t w0, uint32_t w1, uint32_t w2, uint8_t dst[12]) {
    uint32_t c[32];
    for (int col = 0; col < 4; ++col) {
        const uint32_t lane24 = ((w0 >> (8 * col)) & 0xFFu)
                              | (((w1 >> (8 * col)) & 0xFFu) <<  8)
                              | (((w2 >> (8 * col)) & 0xFFu) << 16);
        for (int t = 0; t < 8; ++t) {
            c[4 * t + col] = (lane24 >> (3 * t)) & 7u;
        }
    }
    for (int i = 0; i < 12; ++i) dst[i] = 0u;
    for (int i = 0; i < 32; ++i) {
        const int bit = i * 3;
        const int by  = bit >> 3;
        const int sh  = bit & 7;
        const uint32_t v = c[i] << sh;
        dst[by] |= (uint8_t)(v & 0xFFu);
        if (sh + 3 > 8) dst[by + 1] |= (uint8_t)((v >> 8) & 0xFFu);
    }
}

}  /* namespace v10_iqr */
