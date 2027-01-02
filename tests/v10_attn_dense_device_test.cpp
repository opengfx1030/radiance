/* v10_attn_dense_device_test.cpp -- live gfx900 (MI25) parity & guard test for
 * libv10's v10_attn_dense_bf16 against libref's attn_dense oracle.
 *
 * Usage:
 *   v10_attn_dense_device_test <path/to/libv10.so> <path/to/libref.so>
 *
 * Exits 77 (CTest SKIP_RETURN_CODE) when no gfx900 card is visible.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::tens;

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_EQ(a, b)                                                                             \
    do {                                                                                           \
        const auto _a = (a);                                                                       \
        const auto _b = (b);                                                                       \
        if (!(_a == _b)) {                                                                         \
            std::fprintf(stderr, "  FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__,    \
                         #a, #b, (long long)_a, (long long)_b);                                    \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

std::vector<uint16_t> fill_bf16(size_t n, double seed, double amp = 0.65) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double x = amp * std::sin(0.31 * (double)i + seed) +
                         0.25 * std::cos(0.17 * (double)i - seed * 1.3);
        v[i] = rad_f32_to_bf16((float)x);
    }
    return v;
}

const RadKernelInfo* find_row(const KernelPlugin& p, const char* op, const char* name = nullptr) {
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (!k || !k->op || std::strcmp(k->op, op) != 0) continue;
        if (name && (!k->name || std::strcmp(k->name, name) != 0)) continue;
        return k;
    }
    return nullptr;
}

enum class LayoutMode {
    Contig3D,
    Pitched2DSeparate,
    FusedQKV2D,        /* single shared allocation [total, qw + 2*kw] sliced into Q, K, V */
    Pitched3DSingleKV, /* 3-D pitched {total, nh, hd} with stride[0] > nh*hd (tests hk==1 / nh==1) */
    ZeroStride1_3D,    /* 3-D {total, 1, hd} with stride = {hd, 0, 1} (valid per rad_types.h) */
};

struct CaseSpec {
    const char* name;
    int64_t head_dim;
    int64_t nh;
    int64_t gqa;
    int64_t causal;
    std::vector<int32_t> cu;
    int64_t window;
    int64_t window_right;
    int64_t block;
    int64_t cu_div;
    int64_t max_seqlen;
    bool    has_scale;
    double  scale;
    LayoutMode layout;
};

void run_parity_case(const RadKernelInfo* v10_k, const RadKernelInfo* ref_k, const CaseSpec& cs) {
    const int64_t hk    = cs.nh / cs.gqa;
    const int64_t cdiv  = cs.cu_div > 0 ? cs.cu_div : 1;
    const int64_t total = cs.cu.back() / cdiv;
    const int64_t qw    = cs.nh * cs.head_dim;
    const int64_t kw    = hk * cs.head_dim;

    std::vector<RadParam> ps;
    ps.push_back(RAD_INT("M", total));
    ps.push_back(RAD_INT("head_dim", cs.head_dim));
    ps.push_back(RAD_INT("gqa", cs.gqa));
    ps.push_back(RAD_INT("causal", cs.causal));
    ps.push_back(RAD_STR("dtype", "bf16"));
    if (cs.has_scale)        ps.push_back(RAD_F64("scale", cs.scale));
    if (cs.max_seqlen > 0)   ps.push_back(RAD_INT("max_seqlen", cs.max_seqlen));
    if (cs.window > 0)       ps.push_back(RAD_INT("window", cs.window));
    if (cs.window_right > 0) ps.push_back(RAD_INT("window_right", cs.window_right));
    if (cs.block > 0)        ps.push_back(RAD_INT("block", cs.block));
    if (cs.cu_div > 1)       ps.push_back(RAD_INT("cu_div", cs.cu_div));

    const int64_t o_ld = (cs.layout == LayoutMode::Pitched2DSeparate ||
                          cs.layout == LayoutMode::Pitched3DSingleKV)
                         ? (2 * qw)
                         : qw;
    std::vector<uint16_t> ho_ref((size_t)(total * o_ld), 0xBEEFu);
    std::vector<uint16_t> ho_gpu((size_t)(total * o_ld), 0xBEEFu);

    std::vector<uint16_t> hq, hk_buf, hv_buf, hfused;
    int64_t q_ld = qw, k_ld = kw, v_ld = kw;
    if (cs.layout == LayoutMode::FusedQKV2D) {
        const int64_t qkv_ld = qw + 2 * kw;
        q_ld = k_ld = v_ld = qkv_ld;
        hfused = fill_bf16((size_t)(total * qkv_ld), 1.4);
    } else {
        if (cs.layout == LayoutMode::Pitched2DSeparate ||
            cs.layout == LayoutMode::Pitched3DSingleKV) {
            q_ld = 3 * qw;
            k_ld = 3 * kw;
            v_ld = 3 * kw;
        }
        hq     = fill_bf16((size_t)(total * q_ld), 1.1);
        hk_buf = fill_bf16((size_t)(total * k_ld), 2.3);
        hv_buf = fill_bf16((size_t)(total * v_ld), 3.7);
    }

    auto make_t = [&](void* ptr, int64_t heads, int64_t ld, bool for_ref) -> RadTensor {
        if (cs.layout == LayoutMode::Pitched2DSeparate || cs.layout == LayoutMode::FusedQKV2D) {
            return tens(ptr, RAD_BF16, { total, heads * cs.head_dim }, { ld, 1 });
        }
        if (cs.layout == LayoutMode::Pitched3DSingleKV) {
            /* abi/rad_host_common.h:row_stride reads stride[1] instead of stride[0] on 3-D
             * size-1 head axes, so give libref the equivalent 2-D view while exercising libv10's
             * rank-3 pitched layout directly. */
            if (for_ref && heads == 1)
                return tens(ptr, RAD_BF16, { total, cs.head_dim }, { ld, 1 });
            return tens(ptr, RAD_BF16, { total, heads, cs.head_dim }, { ld, cs.head_dim, 1 });
        }
        if (cs.layout == LayoutMode::ZeroStride1_3D) {
            if (for_ref && heads == 1)
                return tens(ptr, RAD_BF16, { total, cs.head_dim }, { ld, 1 });
            const int64_t s1 = (heads == 1) ? 0 : cs.head_dim;
            return tens(ptr, RAD_BF16, { total, heads, cs.head_dim }, { ld, s1, 1 });
        }
        return tens(ptr, RAD_BF16, { total, heads, cs.head_dim });
    };

    /* Host reference run */
    uint16_t* hq_ptr = (cs.layout == LayoutMode::FusedQKV2D) ? hfused.data() : hq.data();
    uint16_t* hk_ptr = (cs.layout == LayoutMode::FusedQKV2D) ? (hfused.data() + qw) : hk_buf.data();
    uint16_t* hv_ptr = (cs.layout == LayoutMode::FusedQKV2D) ? (hfused.data() + qw + kw) : hv_buf.data();

    RadTensor t_ref[5] = {
        make_t(hq_ptr, cs.nh, q_ld, true),
        make_t(hk_ptr, hk, k_ld, true),
        make_t(hv_ptr, hk, v_ld, true),
        tens(const_cast<int32_t*>(cs.cu.data()), RAD_I32, { (int64_t)cs.cu.size() }),
        make_t(ho_ref.data(), cs.nh, o_ld, true),
    };
    RadArgs a_ref{};
    a_ref.t = t_ref; a_ref.n_t = 5; a_ref.p = ps.data(); a_ref.n_p = (int)ps.size();
    const int rc_ref = ref_k->launch(&a_ref, nullptr);
    CHECK_EQ(rc_ref, (int)RAD_OK);

    /* Device run on MI25 */
    Device<int32_t>  dcu(cs.cu);
    Device<uint16_t> do_buf(ho_gpu);
    double ms = 0.0;
    int rc_gpu = RAD_E_INVAL;

    if (cs.layout == LayoutMode::FusedQKV2D) {
        Device<uint16_t> dfused(hfused);
        RadTensor t_gpu[5] = {
            make_t(dfused.p, cs.nh, q_ld, false),
            make_t(dfused.p + qw, hk, k_ld, false),
            make_t(dfused.p + qw + kw, hk, v_ld, false),
            tens(dcu.p, RAD_I32, { (int64_t)cs.cu.size() }),
            make_t(do_buf.p, cs.nh, o_ld, false),
        };
        RadArgs a_gpu{};
        a_gpu.t = t_gpu; a_gpu.n_t = 5; a_gpu.p = ps.data(); a_gpu.n_p = (int)ps.size();
        hipStream_t st = nullptr;
        hipcheck(hipStreamCreate(&st), "hipStreamCreate");
        const auto t0 = std::chrono::steady_clock::now();
        rc_gpu = v10_k->launch(&a_gpu, reinterpret_cast<RadStream>(st));
        hipcheck(hipStreamSynchronize(st), "hipStreamSynchronize");
        const auto t1 = std::chrono::steady_clock::now();
        hipcheck(hipStreamDestroy(st), "hipStreamDestroy");
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
        Device<uint16_t> dq(hq);
        Device<uint16_t> dk(hk_buf);
        Device<uint16_t> dv(hv_buf);
        RadTensor t_gpu[5] = {
            make_t(dq.p, cs.nh, q_ld, false),
            make_t(dk.p, hk, k_ld, false),
            make_t(dv.p, hk, v_ld, false),
            tens(dcu.p, RAD_I32, { (int64_t)cs.cu.size() }),
            make_t(do_buf.p, cs.nh, o_ld, false),
        };
        RadArgs a_gpu{};
        a_gpu.t = t_gpu; a_gpu.n_t = 5; a_gpu.p = ps.data(); a_gpu.n_p = (int)ps.size();
        hipStream_t st = nullptr;
        hipcheck(hipStreamCreate(&st), "hipStreamCreate");
        const auto t0 = std::chrono::steady_clock::now();
        rc_gpu = v10_k->launch(&a_gpu, reinterpret_cast<RadStream>(st));
        hipcheck(hipStreamSynchronize(st), "hipStreamSynchronize");
        const auto t1 = std::chrono::steady_clock::now();
        hipcheck(hipStreamDestroy(st), "hipStreamDestroy");
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    CHECK_EQ(rc_gpu, (int)RAD_OK);

    ho_gpu = do_buf.get();

    /* Compare active columns + verify pitched padding columns were NOT clobbered */
    float max_abs = 0.0f;
    int bad_pad = 0;
    int nan_cnt = 0;
    for (int64_t r = 0; r < total; ++r) {
        for (int64_t c = 0; c < qw; ++c) {
            const float rf = rad_bf16_to_f32(ho_ref[(size_t)(r * o_ld + c)]);
            const float gf = rad_bf16_to_f32(ho_gpu[(size_t)(r * o_ld + c)]);
            if (!std::isfinite(rf) || !std::isfinite(gf)) { ++nan_cnt; continue; }
            const float d = std::fabs(rf - gf);
            if (d > max_abs) max_abs = d;
        }
        for (int64_t c = qw; c < o_ld; ++c) {
            if (ho_gpu[(size_t)(r * o_ld + c)] != 0xBEEFu) ++bad_pad;
        }
    }
    std::printf("  %-36s hd=%3lld nh=%2lld gqa=%2lld causal=%lld max_abs=%.6f time=%.3f ms\n",
                cs.name, (long long)cs.head_dim, (long long)cs.nh, (long long)cs.gqa,
                (long long)cs.causal, max_abs, ms);
    CHECK_EQ(nan_cnt, 0);
    CHECK_EQ(bad_pad, 0);
    CHECK(max_abs <= 0.015f);
}

void run_guard_checks(const RadKernelInfo* v10_k) {
    const std::vector<uint16_t> zeros(64 * 16 * 128, 0);
    Device<uint16_t> d0(zeros);
    Device<uint16_t> d1(zeros);
    Device<uint16_t> d2(zeros);
    Device<uint16_t> d3(zeros);
    Device<int32_t>  dcu(std::vector<int32_t>{ 0, 8 });

    auto run_bad = [&](const RadTensor ts[5], const std::vector<RadParam>& ps) -> int {
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ps.data(); a.n_p = (int)ps.size();
        return v10_k->launch(&a, nullptr);
    };

    const std::vector<RadParam> base_ps = {
        RAD_INT("M", 8), RAD_INT("head_dim", 72), RAD_INT("gqa", 1),
        RAD_INT("causal", 0), RAD_STR("dtype", "bf16"),
    };
    const RadTensor base_t[5] = {
        tens(d0.p, RAD_BF16, { 8, 4, 72 }),
        tens(d1.p, RAD_BF16, { 8, 4, 72 }),
        tens(d2.p, RAD_BF16, { 8, 4, 72 }),
        tens(dcu.p, RAD_I32, { 2 }),
        tens(d3.p, RAD_BF16, { 8, 4, 72 }),
    };

    /* Aliasing O with Q, K, V, CU, and partial interior overlap */
    {
        RadTensor ts[5];
        std::memcpy(ts, base_t, sizeof(ts));
        ts[4].data = d0.p;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_INVAL);
        ts[4].data = d1.p;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_INVAL);
        ts[4].data = d2.p;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_INVAL);
        ts[4].data = dcu.p;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_INVAL);
        ts[4].data = (uint8_t*)d0.p + 64; /* partial overlap */
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_INVAL);
    }

    /* Invalid causal=2, head_dim=0/1/1153, rank-4 rejection */
    {
        auto ps = base_ps; ps[3] = RAD_INT("causal", 2);
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);

        ps = base_ps; ps[1] = RAD_INT("head_dim", 0);
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);
        ps[1] = RAD_INT("head_dim", 1);
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);
        ps[1] = RAD_INT("head_dim", 1153);
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);

        RadTensor ts4[5];
        std::memcpy(ts4, base_t, sizeof(ts4));
        ts4[0] = tens(d0.p, RAD_BF16, { 2, 4, 4, 72 });
        CHECK_EQ(run_bad(ts4, base_ps), (int)RAD_E_SHAPE);
    }

    /* window_right with causal=1 or window=0 */
    {
        auto ps = base_ps; ps[3] = RAD_INT("causal", 1);
        ps.push_back(RAD_INT("window", 4)); ps.push_back(RAD_INT("window_right", 4));
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);
        auto ps2 = base_ps; ps2.push_back(RAD_INT("window_right", 4));
        CHECK_EQ(run_bad(base_t, ps2), (int)RAD_E_SHAPE);
    }

    /* Non-finite scale (NaN and double->float overflow 1e100) and cu_div=0 */
    {
        auto ps = base_ps; ps.push_back(RAD_F64("scale", NAN));
        CHECK_EQ(run_bad(base_t, ps), (int)RAD_E_SHAPE);
        auto ps_ovf = base_ps; ps_ovf.push_back(RAD_F64("scale", 1e100));
        CHECK_EQ(run_bad(base_t, ps_ovf), (int)RAD_E_SHAPE);
        auto ps2 = base_ps; ps2.push_back(RAD_INT("cu_div", 0));
        CHECK_EQ(run_bad(base_t, ps2), (int)RAD_E_SHAPE);
    }

    /* Wrong dtype and non-contiguous cu_seqlens */
    {
        RadTensor ts[5];
        std::memcpy(ts, base_t, sizeof(ts));
        ts[0].dtype = RAD_F32;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_DTYPE);
        std::memcpy(ts, base_t, sizeof(ts));
        ts[3].stride[0] = 2;
        CHECK_EQ(run_bad(ts, base_ps), (int)RAD_E_SHAPE);
    }

    /* Shape hook verification (including M > max_seqlen -> S + 1 cu entries) */
    {
        CHECK(v10_k->opd_shape != nullptr);
        if (v10_k->opd_shape) {
            RadOpdDesc desc{};
            CHECK_EQ(v10_k->opd_shape(base_ps.data(), (int)base_ps.size(), 0, &desc), (int)RAD_OK);
            CHECK_EQ(desc.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(desc.rank, 3u);
            CHECK_EQ(desc.shape[2], 72);
            CHECK_EQ(v10_k->opd_shape(base_ps.data(), (int)base_ps.size(), 3, &desc), (int)RAD_OK);
            CHECK_EQ(desc.dtype, (uint32_t)RAD_I32);
            CHECK_EQ(desc.shape[0], 2);
            CHECK((desc.flags & RAD_OPD_F_IDX_CU) != 0);

            /* M=640, max_seqlen=256 -> ceil(640/256)=3 segments -> cu length 4 */
            const std::vector<RadParam> msl_ps = {
                RAD_INT("M", 640), RAD_INT("head_dim", 72), RAD_INT("gqa", 1),
                RAD_INT("causal", 0), RAD_STR("dtype", "bf16"), RAD_INT("max_seqlen", 256),
            };
            CHECK_EQ(v10_k->opd_shape(msl_ps.data(), (int)msl_ps.size(), 3, &desc), (int)RAD_OK);
            CHECK_EQ(desc.shape[0], 4);
        }
    }
    std::printf("  guards & shape hook checks completed\n");
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libv10.so> <libref.so>\n", argv[0]);
        return 2;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no HIP card visible: skipped\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess ||
        std::strncmp(prop.gcnArchName, "gfx900", 6) != 0) {
        std::printf("card %s is not gfx900: skipped\n", prop.gcnArchName);
        return 77;
    }

    KernelPlugin v10, ref;
    if (!rad_devtest::open_r4d_and_ref(v10, ref, argv[1], argv[2])) return 1;

    const RadKernelInfo* v10_k = find_row(v10, "attn_dense", "v10_attn_dense_bf16");
    const RadKernelInfo* ref_k = find_row(ref, "attn_dense");
    if (!v10_k || !v10_k->launch) {
        std::fprintf(stderr, "FAIL: v10_attn_dense_bf16 not found in %s\n", argv[1]);
        return 1;
    }
    if (!ref_k || !ref_k->launch) {
        std::fprintf(stderr, "FAIL: attn_dense not found in %s\n", argv[2]);
        return 1;
    }
    CHECK_EQ(v10_k->domain, (int)RAD_DOMAIN_DEVICE);

    std::printf("v10_attn_dense_device_test on %s:\n", prop.gcnArchName);

    const std::vector<CaseSpec> cases = {
        { "qwen35_vit_hd72_varlen",     72, 16,  1, 0, { 0, 196, 452, 640 }, 0,  0,  0, 1, 256, false, 0.0, LayoutMode::Contig3D },
        { "qwen25_vit_hd80_varlen",     80, 16,  1, 0, { 0, 64, 192, 320 },  0,  0,  0, 1, 128, false, 0.0, LayoutMode::Contig3D },
        { "causal_gqa4_win17_hd64",     64,  8,  4, 1, { 0, 37, 100 },      17,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "noncausal_asym_win_hd128",  128,  4,  2, 0, { 0, 53, 95 },       11,  7,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "block16_hd96",               96,  4,  1, 0, { 0, 48, 80 },        0,  0, 16, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "window_plus_block_hd72",     72,  4,  2, 0, { 0, 48, 96 },        9,  5, 16, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "causal_plus_block_hd72",     72,  4,  1, 1, { 0, 40, 72 },        0,  0, 16, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "cu_div2_nondiv_hd72",        72,  8,  1, 0, { 0, 65, 193 },       0,  0,  0, 2,   0, false, 0.0, LayoutMode::Contig3D },
        { "gqa16_multi_wg_hd64",        64, 16, 16, 0, { 0, 19, 35 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "scale_zero_hd72",            72,  4,  1, 0, { 0, 24 },            0,  0,  0, 1,   0, true,  0.0, LayoutMode::Contig3D },
        { "total_one_hd72",             72,  4,  1, 0, { 0, 1 },             0,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "hdp256_gqa2",               256,  4,  2, 0, { 0, 29, 64 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "hdp512_causal",             512,  2,  1, 1, { 0, 33 },            0,  0,  0, 1,   0, true,  0.1, LayoutMode::Contig3D },
        { "hdp1024_vae_mid",          1024,  1,  1, 0, { 0, 32 },            0,  0,  0, 1,   0, false, 0.1, LayoutMode::Contig2D },
        { "odd_tiny_hd3",                3,  4,  2, 0, { 0, 19, 41 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
        { "pitched_2d_sep_hd72",        72,  8,  1, 0, { 0, 32, 96 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::Pitched2DSeparate },
        { "fused_qkv_2d_single_alloc",  72,  8,  2, 0, { 0, 28, 76 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::FusedQKV2D },
        { "pitched_3d_hk1_mqa_hd72",    72,  4,  4, 0, { 0, 23, 55 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::Pitched3DSingleKV },
        { "zero_stride1_3d_nh1_hd72",   72,  1,  1, 0, { 0, 18, 40 },        0,  0,  0, 1,   0, false, 0.0, LayoutMode::ZeroStride1_3D },
        { "empty_segments_hd72",        72,  4,  1, 0, { 0, 0, 17, 17, 35 }, 0,  0,  0, 1,   0, false, 0.0, LayoutMode::Contig3D },
    };

    for (const auto& cs : cases) run_parity_case(v10_k, ref_k, cs);
    run_guard_checks(v10_k);

    if (g_failures > 0) {
        std::fprintf(stderr, "v10_attn_dense_device_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("v10_attn_dense_device_test: ALL PASSED\n");
    return 0;
}
