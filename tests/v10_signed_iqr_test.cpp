/* v10_signed_iqr_test.cpp -- Host unit tests for Vega 10 (MI25) kSigned i2/i3/i4 and kTable t3/t4
 * IQR bit-packing and relayout hooks (libv10/v10_iqr.h, libv10/v10_iqr_layout.cpp). */

#include "rad_test.h"
#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "v10_iqr.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int v10_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, RadLayout*);
int v10_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, void*, int64_t);
int v10_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                           const void*, int64_t, const RadTensor*, int);
}

using namespace v10_iqr;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
inline uint32_t rng_u32() {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1Dull) >> 32);
}

/* ================================================================== Test 1: Pack/Unpack roundtrips */

void test_swar_exhaustive() {
    /* B = 4: all 16 codes at every position + corners + 2k random dwords. */
    auto check_i4 = [](uint32_t x) {
        CHECK(i4_unpack8(i4_pack8(x)) == x);
    };
    for (uint32_t c = 0; c < 16u; ++c) {
        check_i4(c * 0x11111111u);
        for (int pos = 0; pos < 8; ++pos) {
            check_i4(c << (4 * pos));
            check_i4((0x88888888u & ~(0xFu << (4 * pos))) | (c << (4 * pos)));
            check_i4((0x77777777u & ~(0xFu << (4 * pos))) | (c << (4 * pos)));
            check_i4((0xFFFFFFFFu & ~(0xFu << (4 * pos))) | (c << (4 * pos)));
        }
    }
    const uint32_t kI4Corners[] = {
        0x00000000u, 0xFFFFFFFFu, 0x88888888u, 0x77777777u, 0x87878787u, 0x78787878u,
        0x0F0F0F0Fu, 0xF0F0F0F0u, 0x80808080u, 0x08080808u, 0x7F7F7F7Fu, 0xF7F7F7F7u,
    };
    for (uint32_t x : kI4Corners) check_i4(x);
    for (int it = 0; it < 2000; ++it) check_i4(rng_u32());

    /* B = 2: all 65536 16-bit half patterns + 2k random dwords. */
    auto check_i2 = [](uint32_t x) {
        CHECK(i2_unpack16(i2_pack16(x)) == x);
    };
    for (uint32_t h = 0; h < 65536u; ++h) check_i2(h | (h << 16));
    for (int it = 0; it < 2000; ++it) check_i2(rng_u32());

    /* B = 3: all 8 codes at every position + corners + 2k random 12-byte chunks. */
    auto check_i3 = [](const uint8_t src[12]) {
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        i3_pack32(src, w0, w1, w2);
        uint8_t back[12];
        i3_unpack32(w0, w1, w2, back);
        CHECK(std::memcmp(src, back, 12) == 0);
    };
    for (uint32_t c = 0; c < 8u; ++c) {
        uint8_t all[12] = {};
        for (int i = 0; i < 32; ++i) rad_store_bits(all, 3, i, c);
        check_i3(all);
        for (int pos = 0; pos < 32; ++pos) {
            uint8_t one[12] = {};
            rad_store_bits(one, 3, pos, c);
            check_i3(one);
            uint8_t neg[12] = {};
            for (int i = 0; i < 32; ++i) rad_store_bits(neg, 3, i, (i == pos) ? c : 4u);
            check_i3(neg);
            uint8_t pos3[12] = {};
            for (int i = 0; i < 32; ++i) rad_store_bits(pos3, 3, i, (i == pos) ? c : 3u);
            check_i3(pos3);
        }
    }
    for (int it = 0; it < 2000; ++it) {
        uint8_t buf[12];
        uint32_t r0 = rng_u32(), r1 = rng_u32(), r2 = rng_u32();
        std::memcpy(buf + 0, &r0, 4);
        std::memcpy(buf + 4, &r1, 4);
        std::memcpy(buf + 8, &r2, 4);
        check_i3(buf);
    }

    std::printf("[PASS] test_swar_exhaustive (i4, i2, i3 pack/unpack & zero-carry SWAR)\n");
}

/* ================================================================== Encoding helpers */

RadEncoding make_signed_enc(uint32_t code_dt, bool rot) {
    RadEncoding e{};
    std::snprintf(e.scheme, sizeof(e.scheme), "affine");
    if (rot) std::snprintf(e.transform, sizeof(e.transform), "fwht128");
    e.n_planes = 2;
    std::snprintf(e.plane[0].role, sizeof(e.plane[0].role), "codes");
    e.plane[0].kind     = RAD_PLANE_TILED;
    e.plane[0].dtype    = code_dt;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    std::snprintf(e.plane[1].role, sizeof(e.plane[1].role), "scale");
    e.plane[1].kind     = RAD_PLANE_TILED;
    e.plane[1].dtype    = RAD_BF16;
    e.plane[1].block[0] = 1;
    e.plane[1].block[1] = 128;
    return e;
}

RadTensor make_tensor_2d(void* data, uint32_t dt, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data      = data;
    t.dtype     = dt;
    t.rank      = 2;
    t.shape[0]  = d0;
    t.shape[1]  = d1;
    t.stride[0] = d1;
    t.stride[1] = 1;
    return t;
}

RadParam p_int(const char* k, int64_t v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

/* ================================================================== Test 2: Relayout round-trip */

void test_relayout_roundtrip_one(uint32_t code_dt, int B, int64_t N, int64_t K, bool rot) {
    const int64_t nkb = K / 128;
    const int64_t rb  = rad_dtype_bytes(code_dt, K);
    CHECK(rb == (K * B) / 8);

    std::vector<uint8_t> codes((size_t)(N * rb));
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t)(rng_u32() & 0xFFu);

    std::vector<uint16_t> scales((size_t)(N * nkb));
    for (size_t i = 0; i < scales.size(); ++i) {
        const float s = ((float)(int)(rng_u32() % 2001) - 1000.0f) * 1e-4f;
        scales[i] = rad_f32_to_bf16(s);
    }

    const RadEncoding enc = make_signed_enc(code_dt, rot);
    const RadParam params[4] = {
        p_int("N", N),
        p_int("K", K),
        p_int("group", 128),
        p_str("dtype", rot ? "i8a8h" : "i8a8"),
    };

    const Form expect_f{ kSigned, (uint32_t)B, 0, 0, 0, kBf16, 0, 0 };
    const int sel_w[1] = { 0 };
    const int sel_s[1] = { 1 };
    const RadTensor tw = make_tensor_2d(codes.data(), code_dt, N, K);
    const RadTensor ts = make_tensor_2d(scales.data(), RAD_BF16, N, nkb);

    /* Layout query */
    RadLayout lw{}, ls{};
    CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, &tw, 1, &lw) == RAD_OK);
    CHECK(v10_rad_layout_iqr(params, 4, 3, &enc, sel_s, &ts, 1, &ls) == RAD_OK);
    CHECK(lw.dtype == (V10_DT_IQR_W | word(expect_f)));
    CHECK(ls.dtype == (V10_DT_IQR_S | word(expect_f)));
    CHECK(lw.bytes == weight_bytes(expect_f, N, K));
    CHECK(ls.bytes == scale_bytes(expect_f, N, K));
    CHECK(lw.align == 256 && ls.align == 256);

    /* Relayout */
    std::vector<uint8_t> dev_w((size_t)lw.bytes, 0xA5u);
    std::vector<uint8_t> dev_s((size_t)ls.bytes, 0x5Au);
    CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, &tw, 1, dev_w.data(), lw.bytes) == RAD_OK);
    CHECK(v10_rad_relayout_iqr(params, 4, 3, &enc, sel_s, &ts, 1, dev_s.data(), ls.bytes) == RAD_OK);

    /* Unrelayout & bit-exact verification */
    std::vector<uint8_t> back_w(codes.size(), 0xCCu);
    std::vector<uint16_t> back_s(scales.size(), 0x3333u);
    const RadTensor tw_back = make_tensor_2d(back_w.data(), code_dt, N, K);
    const RadTensor ts_back = make_tensor_2d(back_s.data(), RAD_BF16, N, nkb);
    CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc, sel_w, dev_w.data(), lw.bytes, &tw_back, 1) == RAD_OK);
    CHECK(v10_rad_unrelayout_iqr(params, 4, 3, &enc, sel_s, dev_s.data(), ls.bytes, &ts_back, 1) == RAD_OK);

    CHECK(std::memcmp(codes.data(), back_w.data(), codes.size()) == 0);
    CHECK(std::memcmp(scales.data(), back_s.data(), scales.size() * 2) == 0);
}

void test_relayout_all() {
    struct Shape { int64_t N, K; };
    const Shape shapes[] = {
        { 16, 128 },
        { 48, 256 },
        { 64, 384 },
        { 256, 256 },
        { 6144, 5120 },   /* Qwen3.8-27B TP2 attn_qg / ssm_inz scale */
        { 5120, 8704 },   /* Qwen3.8-27B TP2 ffn_down */
        { 17408, 5120 },  /* Qwen3.8-27B TP2 ffn_gate_up */
    };
    const uint32_t dts[] = { RAD_I2, RAD_I3, RAD_I4 };
    const int bs[]       = { 2, 3, 4 };
    for (int i = 0; i < 3; ++i) {
        for (const Shape& sh : shapes) {
            test_relayout_roundtrip_one(dts[i], bs[i], sh.N, sh.K, true);
        }
        test_relayout_roundtrip_one(dts[i], bs[i], 48, 256, false);
    }

    /* Guard checks: RAD_I8 and RAD_I5 must be refused by v10_rad_layout_iqr (so RAD_I8 routes to v10_gemm_i8a8). */
    for (uint32_t bad_dt : { (uint32_t)RAD_I8, (uint32_t)RAD_I5 }) {
        const RadEncoding enc = make_signed_enc(bad_dt, true);
        const RadParam params[4] = {
            p_int("N", 64),
            p_int("K", 128),
            p_int("group", 128),
            p_str("dtype", "i8a8h"),
        };
        std::vector<uint8_t> dummy(64 * 128, 0);
        const RadTensor tw = make_tensor_2d(dummy.data(), bad_dt, 64, 128);
        const int sel_w[1] = { 0 };
        RadLayout lw{};
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, &tw, 1, &lw) == RAD_E_DTYPE);
    }

    /* Non-regression check: kTrellisMad (B=4, L=16, kBf16, lrun=4) still round-trips identically. */
    {
        const int64_t N = 32, K = 256, nkb = 2, rb = K / 2;
        RadEncoding enc{};
        std::snprintf(enc.scheme, sizeof(enc.scheme), "trellis");
        std::snprintf(enc.transform, sizeof(enc.transform), "fwht128");
        enc.n_planes = 4;
        std::snprintf(enc.plane[0].role, sizeof(enc.plane[0].role), "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_U4;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        std::snprintf(enc.plane[1].role, sizeof(enc.plane[1].role), "trellis");
        enc.plane[1].kind = RAD_PLANE_TABLE; enc.plane[1].dtype = RAD_I8;
        enc.plane[1].extent[0] = 65536; enc.plane[1].extent[1] = 1;
        enc.plane[1].block[0] = 16; enc.plane[1].block[1] = 1;
        std::snprintf(enc.plane[2].role, sizeof(enc.plane[2].role), "trellis.mad");
        enc.plane[2].kind = RAD_PLANE_TABLE; enc.plane[2].dtype = RAD_U32;
        enc.plane[2].extent[0] = 2; enc.plane[2].extent[1] = 1;
        std::snprintf(enc.plane[3].role, sizeof(enc.plane[3].role), "scale");
        enc.plane[3].kind = RAD_PLANE_TILED; enc.plane[3].dtype = RAD_BF16;
        enc.plane[3].block[0] = 1; enc.plane[3].block[1] = 128;

        std::vector<uint8_t> codes((size_t)(N * rb));
        for (uint8_t& b : codes) b = (uint8_t)(rng_u32() & 0xFFu);
        uint32_t ab[2] = { 0x00123457u, 0x0A0B0C0Du };
        std::vector<int8_t> tab(65536);
        for (uint32_t st = 0; st < 65536u; ++st) {
            const uint32_t h = ((st & 0xFFFFFFu) * (ab[0] & 0xFFFFFFu) + ab[1]) & 0x3F3F3F3Fu;
            tab[st] = (int8_t)((int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126);
        }
        std::vector<uint16_t> sc((size_t)(N * nkb), rad_f32_to_bf16(0.025f));
        const RadParam params[4] = {
            p_int("N", N),
            p_int("K", K),
            p_int("group", 128),
            p_str("dtype", "i8a8h"),
        };
        const int sel_w[3] = { 0, 1, 2 };
        const RadTensor pl_w[3] = {
            make_tensor_2d(codes.data(), RAD_U4, N, K),
            make_tensor_2d(tab.data(), RAD_I8, 65536, 1),
            make_tensor_2d(ab, RAD_U32, 2, 1),
        };
        RadLayout lw{};
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_w, 3, &lw) == RAD_OK);
        std::vector<uint8_t> dev_w((size_t)lw.bytes);
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_w, 3, dev_w.data(), lw.bytes) == RAD_OK);
        std::vector<uint8_t> back_c(codes.size());
        std::vector<int8_t> back_t(65536);
        uint32_t back_ab[2] = { 0, 0 };
        const RadTensor pl_back[3] = {
            make_tensor_2d(back_c.data(), RAD_U4, N, K),
            make_tensor_2d(back_t.data(), RAD_I8, 65536, 1),
            make_tensor_2d(back_ab, RAD_U32, 2, 1),
        };
        CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc, sel_w, dev_w.data(), lw.bytes, pl_back, 3) == RAD_OK);
        CHECK(std::memcmp(codes.data(), back_c.data(), codes.size()) == 0);
        CHECK(std::memcmp(tab.data(), back_t.data(), 65536) == 0);
        CHECK(ab[0] == back_ab[0] && ab[1] == back_ab[1]);
    }

    std::printf("[PASS] test_relayout_all (i2/i3/i4 across 7 shapes incl. Qwen3.8-27B TP2 + trellis non-regression)\n");
}

/* ================================================================== Test 4: kTable B=3 (t3) */

RadEncoding make_table3_enc(int64_t entries, bool rot) {
    RadEncoding e{};
    std::snprintf(e.scheme, sizeof(e.scheme), "affine");
    if (rot) std::snprintf(e.transform, sizeof(e.transform), "fwht128");
    e.n_planes = 3;
    std::snprintf(e.plane[0].role, sizeof(e.plane[0].role), "codes");
    e.plane[0].kind     = RAD_PLANE_TILED;
    e.plane[0].dtype    = RAD_U3;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    std::snprintf(e.plane[1].role, sizeof(e.plane[1].role), "table");
    e.plane[1].kind      = RAD_PLANE_TABLE;
    e.plane[1].dtype     = RAD_I8;
    e.plane[1].extent[0] = 1;
    e.plane[1].extent[1] = entries;
    std::snprintf(e.plane[2].role, sizeof(e.plane[2].role), "scale");
    e.plane[2].kind     = RAD_PLANE_TILED;
    e.plane[2].dtype    = RAD_BF16;
    e.plane[2].block[0] = 1;
    e.plane[2].block[1] = 128;
    return e;
}

void test_table_t3() {
    const int8_t gauss_tbl[8] = { -127, -79, -45, -14, 14, 45, 79, 127 };

    auto check_t3 = [&](const uint8_t src[12]) {
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        t3_pack32(src, w0, w1, w2);
        uint8_t back[12];
        t3_unpack32(w0, w1, w2, back);
        CHECK(std::memcmp(src, back, 12) == 0);
    };
    for (uint32_t c = 0; c < 8u; ++c) {
        uint8_t all[12] = {};
        for (int i = 0; i < 32; ++i) rad_store_bits(all, 3, i, c);
        check_t3(all);
        for (int pos = 0; pos < 32; ++pos) {
            uint8_t one[12] = {};
            rad_store_bits(one, 3, pos, c);
            check_t3(one);
        }
    }
    for (int it = 0; it < 2000; ++it) {
        uint8_t buf[12];
        uint32_t r0 = rng_u32(), r1 = rng_u32(), r2 = rng_u32();
        std::memcpy(buf + 0, &r0, 4);
        std::memcpy(buf + 4, &r1, 4);
        std::memcpy(buf + 8, &r2, 4);
        check_t3(buf);
    }

    /* Relayout / unrelayout bit-exact round-trip + aux_off table check. */
    const int64_t N = 48, K = 256, G = K / 128, rb = (K * 3) / 8;
    std::vector<uint8_t> codes((size_t)N * rb);
    for (uint8_t& b : codes) b = (uint8_t)(rng_u32() & 0xFFu);
    std::vector<uint16_t> scales((size_t)N * G);
    for (uint16_t& s : scales) s = rad_f32_to_bf16(((float)(int)(rng_u32() % 2001) - 1000.0f) * 2e-4f);
    int8_t tbl_in[8];
    std::memcpy(tbl_in, gauss_tbl, 8);

    const RadEncoding enc = make_table3_enc(8, true);
    const RadParam params[4] = {
        p_int("N", N), p_int("K", K), p_int("group", 128), p_str("dtype", "i8a8h"),
    };
    const int sel_w[2] = { 0, 1 };
    const int sel_s[1] = { 2 };
    const RadTensor pl_w[2] = {
        make_tensor_2d(codes.data(), RAD_U3, N, K),
        make_tensor_2d(tbl_in, RAD_I8, 1, 8),
    };
    const RadTensor pl_s[1] = { make_tensor_2d(scales.data(), RAD_BF16, N, G) };

    RadLayout lw{}, ls{};
    CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_w, 2, &lw) == RAD_OK);
    CHECK(v10_rad_layout_iqr(params, 4, 3, &enc, sel_s, pl_s, 1, &ls) == RAD_OK);

    std::vector<uint8_t> dev_w((size_t)lw.bytes), dev_s((size_t)ls.bytes);
    CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_w, 2, dev_w.data(), lw.bytes) == RAD_OK);
    CHECK(v10_rad_relayout_iqr(params, 4, 3, &enc, sel_s, pl_s, 1, dev_s.data(), ls.bytes) == RAD_OK);

    const Form f_t3{ kTable, 3u, 0u, 0u, 0u, kBf16, 0u, 0u };
    CHECK(std::memcmp(dev_w.data() + aux_off(f_t3, N, K), gauss_tbl, 8) == 0);

    std::vector<uint8_t> codes_back((size_t)N * rb, 0);
    std::vector<uint16_t> scales_back((size_t)N * G, 0);
    int8_t tbl_back[8] = {};
    const RadTensor pl_w_back[2] = {
        make_tensor_2d(codes_back.data(), RAD_U3, N, K),
        make_tensor_2d(tbl_back, RAD_I8, 1, 8),
    };
    const RadTensor pl_s_back[1] = { make_tensor_2d(scales_back.data(), RAD_BF16, N, G) };
    CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc, sel_w, dev_w.data(), lw.bytes, pl_w_back, 2) == RAD_OK);
    CHECK(v10_rad_unrelayout_iqr(params, 4, 3, &enc, sel_s, dev_s.data(), ls.bytes, pl_s_back, 1) == RAD_OK);
    CHECK(codes_back == codes);
    CHECK(scales_back == scales);
    CHECK(std::memcmp(tbl_back, gauss_tbl, 8) == 0);

    /* Out-of-range code >= entries must be rejected with RAD_E_FORMAT. */
    const RadEncoding enc6 = make_table3_enc(6, true);
    int8_t tbl6[6] = { -127, -60, -20, 20, 60, 127 };
    const RadTensor pl_w6[2] = {
        make_tensor_2d(codes.data(), RAD_U3, N, K),
        make_tensor_2d(tbl6, RAD_I8, 1, 6),
    };
    CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc6, sel_w, pl_w6, 2, dev_w.data(), lw.bytes) == RAD_E_FORMAT);

    /* Malformed table plane shape or dtype must be rejected with RAD_E_SHAPE before touching data. */
    {
        int8_t short_tbl[4] = { -127, -40, 40, 127 };
        const RadTensor pl_bad_shape[2] = {
            make_tensor_2d(codes.data(), RAD_U3, N, K),
            make_tensor_2d(short_tbl, RAD_I8, 1, 4),
        };
        RadLayout lbad{};
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_bad_shape, 2, &lbad) == RAD_E_SHAPE);
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_bad_shape, 2, dev_w.data(), lw.bytes) == RAD_E_SHAPE);

        uint16_t bf16_tbl[8] = {};
        const RadTensor pl_bad_dtype[2] = {
            make_tensor_2d(codes.data(), RAD_U3, N, K),
            make_tensor_2d(bf16_tbl, RAD_BF16, 1, 8),
        };
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_bad_dtype, 2, &lbad) == RAD_E_SHAPE);
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_bad_dtype, 2, dev_w.data(), lw.bytes) == RAD_E_SHAPE);
    }

    /* LUT entry == -128 must be rejected when referenced, and accepted when unused. */
    {
        int8_t tbl_m128[8] = { -128, -79, -45, -14, 14, 45, 79, 127 };
        std::vector<uint8_t> codes_no0((size_t)N * rb, 0);
        for (int64_t r = 0; r < N; ++r)
            for (int64_t c = 0; c < K; ++c)
                rad_store_bits(codes_no0.data() + r * rb, 3, c, 1u + (uint32_t)((r + c) % 7));
        const RadTensor pl_used[2] = {
            make_tensor_2d(codes.data(), RAD_U3, N, K),
            make_tensor_2d(tbl_m128, RAD_I8, 1, 8),
        };
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_used, 2, dev_w.data(), lw.bytes) == RAD_E_FORMAT);

        const RadTensor pl_unused[2] = {
            make_tensor_2d(codes_no0.data(), RAD_U3, N, K),
            make_tensor_2d(tbl_m128, RAD_I8, 1, 8),
        };
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_unused, 2, dev_w.data(), lw.bytes) == RAD_OK);
    }

    /* Valid 7-entry symmetric LUT (codes strictly in 0..6) round-trips and zero-pads byte 7. */
    {
        const RadEncoding enc7 = make_table3_enc(7, true);
        int8_t tbl7[7] = { -127, -75, -35, 0, 35, 75, 127 };
        std::vector<uint8_t> codes7((size_t)N * rb, 0);
        for (int64_t r = 0; r < N; ++r)
            for (int64_t c = 0; c < K; ++c)
                rad_store_bits(codes7.data() + r * rb, 3, c, (uint32_t)((r * 13 + c * 7) % 7));
        const RadTensor pl7[2] = {
            make_tensor_2d(codes7.data(), RAD_U3, N, K),
            make_tensor_2d(tbl7, RAD_I8, 1, 7),
        };
        std::vector<uint8_t> dev7((size_t)lw.bytes, 0xAA);
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc7, sel_w, pl7, 2, dev7.data(), lw.bytes) == RAD_OK);
        const uint8_t* aux7 = dev7.data() + aux_off(f_t3, N, K);
        CHECK(std::memcmp(aux7, tbl7, 7) == 0);
        CHECK(aux7[7] == 0u);

        std::vector<uint8_t> back7((size_t)N * rb, 0);
        int8_t tbl7_back[7] = {};
        const RadTensor pl7_back[2] = {
            make_tensor_2d(back7.data(), RAD_U3, N, K),
            make_tensor_2d(tbl7_back, RAD_I8, 1, 7),
        };
        CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc7, sel_w, dev7.data(), lw.bytes, pl7_back, 2) == RAD_OK);
        CHECK(back7 == codes7);
        CHECK(std::memcmp(tbl7_back, tbl7, 7) == 0);
    }

    /* Unrotated dtype="i8a8" (rot=false) also round-trips bit-exactly. */
    {
        const RadEncoding enc_norot = make_table3_enc(8, false);
        const RadParam params_norot[4] = {
            p_int("N", N), p_int("K", K), p_int("group", 128), p_str("dtype", "i8a8"),
        };
        RadLayout lw_nr{};
        CHECK(v10_rad_layout_iqr(params_norot, 4, 2, &enc_norot, sel_w, pl_w, 2, &lw_nr) == RAD_OK);
        std::vector<uint8_t> dev_nr((size_t)lw_nr.bytes, 0);
        CHECK(v10_rad_relayout_iqr(params_norot, 4, 2, &enc_norot, sel_w, pl_w, 2, dev_nr.data(), lw_nr.bytes) == RAD_OK);
        std::vector<uint8_t> back_nr((size_t)N * rb, 0);
        int8_t tbl_nr[8] = {};
        const RadTensor pl_nr_back[2] = {
            make_tensor_2d(back_nr.data(), RAD_U3, N, K),
            make_tensor_2d(tbl_nr, RAD_I8, 1, 8),
        };
        CHECK(v10_rad_unrelayout_iqr(params_norot, 4, 2, &enc_norot, sel_w, dev_nr.data(), lw_nr.bytes, pl_nr_back, 2) == RAD_OK);
        CHECK(back_nr == codes);
        CHECK(std::memcmp(tbl_nr, gauss_tbl, 8) == 0);
    }

    std::printf("[PASS] test_table_t3 (t3_pack32/unpack32, v_perm_b32 LUT, relayout round-trip, bounds, aux validation)\n");
}

/* ================================================================== Test 5: kTable B=4 (t4) */

RadEncoding make_table4_enc(int64_t entries, bool rot) {
    RadEncoding e{};
    std::snprintf(e.scheme, sizeof(e.scheme), "affine");
    if (rot) std::snprintf(e.transform, sizeof(e.transform), "fwht128");
    e.n_planes = 3;
    std::snprintf(e.plane[0].role, sizeof(e.plane[0].role), "codes");
    e.plane[0].kind     = RAD_PLANE_TILED;
    e.plane[0].dtype    = RAD_U4;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    std::snprintf(e.plane[1].role, sizeof(e.plane[1].role), "table");
    e.plane[1].kind      = RAD_PLANE_TABLE;
    e.plane[1].dtype     = RAD_I8;
    e.plane[1].extent[0] = 1;
    e.plane[1].extent[1] = entries;
    std::snprintf(e.plane[2].role, sizeof(e.plane[2].role), "scale");
    e.plane[2].kind     = RAD_PLANE_TILED;
    e.plane[2].dtype    = RAD_BF16;
    e.plane[2].block[0] = 1;
    e.plane[2].block[1] = 128;
    return e;
}

void test_table_t4() {
    const int8_t gauss16[16] = {
        -127, -97, -75, -58, -43, -30, -18, -6,
           6,  18,  30,  43,  58,  75,  97, 127,
    };

    auto check_t4 = [&](uint32_t x) {
        CHECK(t4_unpack8(t4_pack8(x)) == x);
    };
    /* Exhaustive all-pairs (c_j, c_{j+4}) across all 16x16 combinations + 2k random dwords. */
    for (uint32_t a = 0; a < 16u; ++a) {
        for (uint32_t b = 0; b < 16u; ++b) {
            const uint32_t x = a | (a << 4) | (a << 8) | (a << 12)
                             | (b << 16) | (b << 20) | (b << 24) | (b << 28);
            check_t4(x);
        }
    }
    for (int it = 0; it < 2000; ++it) check_t4(rng_u32());

    /* Relayout / unrelayout bit-exact round-trip + row-major scale check + aux_off table check. */
    const int64_t N = 48, K = 256, G = K / 128, rb = K / 2;
    std::vector<uint8_t> codes((size_t)(N * rb));
    for (uint8_t& b : codes) b = (uint8_t)(rng_u32() & 0xFFu);
    std::vector<uint16_t> scales((size_t)(N * G));
    for (uint16_t& s : scales) s = rad_f32_to_bf16(((float)(int)(rng_u32() % 2001) - 1000.0f) * 2e-4f);
    int8_t tbl_in[16];
    std::memcpy(tbl_in, gauss16, 16);

    const RadEncoding enc = make_table4_enc(16, true);
    const RadParam params[4] = {
        p_int("N", N), p_int("K", K), p_int("group", 128), p_str("dtype", "i8a8h"),
    };
    const int sel_w[2] = { 0, 1 };
    const int sel_s[1] = { 2 };
    const RadTensor pl_w[2] = {
        make_tensor_2d(codes.data(), RAD_U4, N, K),
        make_tensor_2d(tbl_in, RAD_I8, 1, 16),
    };
    const RadTensor pl_s[1] = { make_tensor_2d(scales.data(), RAD_BF16, N, G) };

    RadLayout lw{}, ls{};
    CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_w, 2, &lw) == RAD_OK);
    CHECK(v10_rad_layout_iqr(params, 4, 3, &enc, sel_s, pl_s, 1, &ls) == RAD_OK);
    const Form f_t4{ kTable, 4u, 0u, 0u, 0u, kBf16, 0u, 0u };
    CHECK(is_signed_rowmajor(f_t4));
    CHECK(lw.dtype == (V10_DT_IQR_W | word(f_t4)));
    CHECK(ls.dtype == (V10_DT_IQR_S | word(f_t4)));

    std::vector<uint8_t> dev_w((size_t)lw.bytes), dev_s((size_t)ls.bytes);
    CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_w, 2, dev_w.data(), lw.bytes) == RAD_OK);
    CHECK(v10_rad_relayout_iqr(params, 4, 3, &enc, sel_s, pl_s, 1, dev_s.data(), ls.bytes) == RAD_OK);
    CHECK(std::memcmp(dev_w.data() + aux_off(f_t4, N, K), gauss16, 16) == 0);
    /* Row-major scale check: row 1 group 0 is directly at offset G*2. */
    CHECK(std::memcmp(dev_s.data(), scales.data(), (size_t)(N * G * 2)) == 0);

    std::vector<uint8_t> codes_back((size_t)(N * rb), 0);
    std::vector<uint16_t> scales_back((size_t)(N * G), 0);
    int8_t tbl_back[16] = {};
    const RadTensor pl_w_back[2] = {
        make_tensor_2d(codes_back.data(), RAD_U4, N, K),
        make_tensor_2d(tbl_back, RAD_I8, 1, 16),
    };
    const RadTensor pl_s_back[1] = { make_tensor_2d(scales_back.data(), RAD_BF16, N, G) };
    CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc, sel_w, dev_w.data(), lw.bytes, pl_w_back, 2) == RAD_OK);
    CHECK(v10_rad_unrelayout_iqr(params, 4, 3, &enc, sel_s, dev_s.data(), ls.bytes, pl_s_back, 1) == RAD_OK);
    CHECK(codes_back == codes);
    CHECK(scales_back == scales);
    CHECK(std::memcmp(tbl_back, gauss16, 16) == 0);

    /* Out-of-range code >= entries rejected with RAD_E_FORMAT. */
    const RadEncoding enc12 = make_table4_enc(12, true);
    int8_t tbl12[12] = { -127, -90, -60, -40, -20, -5, 5, 20, 40, 60, 90, 127 };
    const RadTensor pl_w12[2] = {
        make_tensor_2d(codes.data(), RAD_U4, N, K),
        make_tensor_2d(tbl12, RAD_I8, 1, 12),
    };
    CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc12, sel_w, pl_w12, 2, dev_w.data(), lw.bytes) == RAD_E_FORMAT);

    /* Entry == -128 rejected when used, accepted when unused. */
    {
        int8_t tbl_m128[16];
        std::memcpy(tbl_m128, gauss16, 16);
        tbl_m128[0] = -128;
        const RadTensor pl_used[2] = {
            make_tensor_2d(codes.data(), RAD_U4, N, K),
            make_tensor_2d(tbl_m128, RAD_I8, 1, 16),
        };
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_used, 2, dev_w.data(), lw.bytes) == RAD_E_FORMAT);

        std::vector<uint8_t> codes_no0((size_t)(N * rb), 0);
        for (int64_t r = 0; r < N; ++r)
            for (int64_t c = 0; c < K; ++c)
                rad_store_bits(codes_no0.data() + r * rb, 4, c, 1u + (uint32_t)((r + c) % 15));
        const RadTensor pl_unused[2] = {
            make_tensor_2d(codes_no0.data(), RAD_U4, N, K),
            make_tensor_2d(tbl_m128, RAD_I8, 1, 16),
        };
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc, sel_w, pl_unused, 2, dev_w.data(), lw.bytes) == RAD_OK);
    }

    /* Malformed table plane shape/dtype rejected with RAD_E_SHAPE. */
    {
        RadLayout lbad{};
        const RadTensor pl_bad_shape[2] = {
            make_tensor_2d(codes.data(), RAD_U4, N, K),
            make_tensor_2d(tbl_in, RAD_I8, 1, 4),
        };
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_bad_shape, 2, &lbad) == RAD_E_SHAPE);
        const RadTensor pl_bad_dt[2] = {
            make_tensor_2d(codes.data(), RAD_U4, N, K),
            make_tensor_2d(tbl_in, RAD_BF16, 1, 16),
        };
        CHECK(v10_rad_layout_iqr(params, 4, 2, &enc, sel_w, pl_bad_dt, 2, &lbad) == RAD_E_SHAPE);
    }

    /* Valid 15-entry symmetric LUT (codes in 0..14) round-trips and zero-pads byte 15. */
    {
        const RadEncoding enc15 = make_table4_enc(15, true);
        int8_t tbl15[15] = { -127, -96, -72, -52, -36, -22, -10, 0, 10, 22, 36, 52, 72, 96, 127 };
        std::vector<uint8_t> codes15((size_t)(N * rb), 0);
        for (int64_t r = 0; r < N; ++r)
            for (int64_t c = 0; c < K; ++c)
                rad_store_bits(codes15.data() + r * rb, 4, c, (uint32_t)((r * 13 + c * 7) % 15));
        const RadTensor pl15[2] = {
            make_tensor_2d(codes15.data(), RAD_U4, N, K),
            make_tensor_2d(tbl15, RAD_I8, 1, 15),
        };
        std::vector<uint8_t> dev15((size_t)lw.bytes, 0xAAu);
        CHECK(v10_rad_relayout_iqr(params, 4, 2, &enc15, sel_w, pl15, 2, dev15.data(), lw.bytes) == RAD_OK);
        const uint8_t* aux15 = dev15.data() + aux_off(f_t4, N, K);
        CHECK(std::memcmp(aux15, tbl15, 15) == 0);
        CHECK(aux15[15] == 0u);

        std::vector<uint8_t> back15((size_t)(N * rb), 0);
        int8_t tbl15_back[15] = {};
        const RadTensor pl15_back[2] = {
            make_tensor_2d(back15.data(), RAD_U4, N, K),
            make_tensor_2d(tbl15_back, RAD_I8, 1, 15),
        };
        CHECK(v10_rad_unrelayout_iqr(params, 4, 2, &enc15, sel_w, dev15.data(), lw.bytes, pl15_back, 2) == RAD_OK);
        CHECK(back15 == codes15);
        CHECK(std::memcmp(tbl15_back, tbl15, 15) == 0);
    }

    /* Unrotated dtype="i8a8" (rot=false) also round-trips bit-exactly. */
    {
        const RadEncoding enc_nr = make_table4_enc(16, false);
        const RadParam params_nr[4] = {
            p_int("N", N), p_int("K", K), p_int("group", 128), p_str("dtype", "i8a8"),
        };
        RadLayout lw_nr{};
        CHECK(v10_rad_layout_iqr(params_nr, 4, 2, &enc_nr, sel_w, pl_w, 2, &lw_nr) == RAD_OK);
        std::vector<uint8_t> dev_nr((size_t)lw_nr.bytes, 0);
        CHECK(v10_rad_relayout_iqr(params_nr, 4, 2, &enc_nr, sel_w, pl_w, 2, dev_nr.data(), lw_nr.bytes) == RAD_OK);
        std::vector<uint8_t> back_nr((size_t)(N * rb), 0);
        int8_t tbl_nr[16] = {};
        const RadTensor pl_nr_back[2] = {
            make_tensor_2d(back_nr.data(), RAD_U4, N, K),
            make_tensor_2d(tbl_nr, RAD_I8, 1, 16),
        };
        CHECK(v10_rad_unrelayout_iqr(params_nr, 4, 2, &enc_nr, sel_w, dev_nr.data(), lw_nr.bytes, pl_nr_back, 2) == RAD_OK);
        CHECK(back_nr == codes);
        CHECK(std::memcmp(tbl_nr, gauss16, 16) == 0);
    }

    std::printf("[PASS] test_table_t4 (t4_pack8/unpack8, 11-op v_perm_b32 LUT, relayout round-trip, bounds, aux validation)\n");
}

}  /* namespace */

TEST(v10_swar_pack_unpack_exhaustive) { test_swar_exhaustive(); }
TEST(v10_signed_relayout_roundtrip_and_guards) { test_relayout_all(); }
TEST(v10_table_t3_pack_and_relayout) { test_table_t3(); }
TEST(v10_table_t4_pack_and_relayout) { test_table_t4(); }

RAD_TEST_MAIN()
