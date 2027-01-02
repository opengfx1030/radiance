#pragma once
#include <type_traits>
// r2d_ar_twoshot_4rank_coded_u4.h: zero-spill, zero-LDS-barrier 4-rank two-shot all-reduce
// using the 100% bit-exact lossless 12.125-bit BF16 exponent-delta codec packed in
// 4-iteration coalesced uint4 bursts (1,024 BF16 elems = 3 x uint4 + 1 x uint4 bases per wave).
//
// Eliminates LDS ds_bpermute payload transpose shuffles and uses coalesced 16-byte uint4 stores/loads
// across P2P or pinned host-memory exchange buffers while preserving exact BF16 bits
// (bit-identical to rank-ordered exact BF16 all-reduce).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <stdexcept>
#include <string>
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_ar_wide.h"
#include "r2d_ar_shards.h"
#include "r2d_chain.h"
#include "r2d_ar_wres.h"

namespace r2d_coded4 {

static constexpr int kGroup      = 64;
static constexpr int kEpl        = 8;
static constexpr int kLpg        = 8;
static constexpr int kWave       = 32;
static constexpr int kGpw        = 4;
static constexpr int kCg         = 16;          // 16 groups = 1024 BF16 elems = 128 int4 / wave-chunk
static constexpr int kNu4        = 3;           // 3 x uint4 payload per lane
static constexpr int kPayBytes   = kNu4 * kWave * 16;   // 1536 B
static constexpr int kBaseBytes  = kCg;                 // 16 B (1 x uint4 per wave-chunk)
static constexpr int kSpillBytes = 4 * kWave * 4;       // 512 B (128 u32 v.w, touched only on base==0xFF)
static constexpr int kChunkBytes = kPayBytes + kBaseBytes + kSpillBytes; // 2064 B (16.125 B/int4)

struct ShardOff {
  int off[5];
  int sh_max;
  int sc_max;
};

struct Coded4Enc {
  unsigned w[3];
  unsigned base;
};

__device__ __forceinline__ void unpack_bf16_add(int4 raw, float* acc) {
  const unsigned w[4] = {(unsigned)raw.x, (unsigned)raw.y, (unsigned)raw.z, (unsigned)raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[2 * j]     += __uint_as_float((w[j] & 0xFFFFu) << 16);
    acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ int4 pack_bf16_f32(const float* v) {
  int4 o;
  o.x = (int)bf16_pack_hi(bf16_hi_rne_nan(v[0]), bf16_hi_rne_nan(v[1]));
  o.y = (int)bf16_pack_hi(bf16_hi_rne_nan(v[2]), bf16_hi_rne_nan(v[3]));
  o.z = (int)bf16_pack_hi(bf16_hi_rne_nan(v[4]), bf16_hi_rne_nan(v[5]));
  o.w = (int)bf16_pack_hi(bf16_hi_rne_nan(v[6]), bf16_hi_rne_nan(v[7]));
  return o;
}

__device__ __forceinline__ unsigned pack_wave_bases(unsigned base) {
  const unsigned b01 = base | (__shfl_xor(base, 8, 32) << 8);
  return b01 | (__shfl_xor(b01, 16, 32) << 16);
}

// Zero-LDS DPP16 lossless 12-bit BF16 ARC encoder, replacing 9 LDS ds_bpermute round-trips with
// 3 packed DPP16 ROW_XMASK ops.
__device__ __forceinline__ Coded4Enc coded4_enc_dpp(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  unsigned u8[8], e8[8];
  unsigned emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u8[2 * j]     = d[j] & 0xffffu;
    u8[2 * j + 1] = d[j] >> 16;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i];
    const unsigned e = (u >> 7) & 0xffu, m = u & 0x7fu;
    e8[i] = e;
    const unsigned e_lo = e ? e : 255u;
    emin = e_lo < emin ? e_lo : emin;
    emax = e > emax ? e : emax;
    bad |= (unsigned)(e == 0u && m != 0u) | (unsigned)(e == 255u);
  }
  if (!valid) { emin = 255u; emax = 0u; bad = 0u; }
  unsigned pk = (emin << 16) | (emax << 8) | bad;
  auto fold = [&](unsigned o) {
    const unsigned oe = o >> 16, ox = (o >> 8) & 0xffu, ob = o & 1u;
    emin = oe < emin ? oe : emin;
    emax = ox > emax ? ox : emax;
    bad |= ob;
    pk = (emin << 16) | (emax << 8) | bad;
  };
  fold(r2d_xor_lane_u32<1>(pk));
  fold(r2d_xor_lane_u32<2>(pk));
  fold(r2d_xor_lane_u32<4>(pk));
  Coded4Enc r;
  const unsigned base = emin == 255u ? 1u : emin;
  r.base = (bad || emax > base + 14u) ? 0xFFu : base;
  const unsigned one_m_base = 1u - base;
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i], e = e8[i];
    c[i] = ((u & 0x8000u) >> 4) | ((u & 0x7fu) << 4) | (e ? (e + one_m_base) & 15u : 0u);
  }
  r.w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  r.w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  r.w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
  return r;
}

__device__ __forceinline__ int4 coded4_dec_fast(unsigned w0, unsigned w1, unsigned w2,
                                                unsigned base) {
  unsigned c[8];
  c[0] = w0 & 0xfffu; c[1] = (w0 >> 12) & 0xfffu; c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
  c[3] = (w1 >> 4) & 0xfffu; c[4] = (w1 >> 16) & 0xfffu; c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
  c[6] = (w2 >> 8) & 0xfffu; c[7] = w2 >> 20;
  const unsigned bm1 = base - 1u;
  unsigned u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned ci = c[i], off = ci & 15u;
    u[i] = ((ci & 0x800u) << 4) | ((off ? bm1 + off : 0u) << 7) | ((ci >> 4) & 0x7fu);
  }
  int4 v;
  v.x = (int)(u[0] | (u[1] << 16)); v.y = (int)(u[2] | (u[3] << 16));
  v.z = (int)(u[4] | (u[5] << 16)); v.w = (int)(u[6] | (u[7] << 16));
  return v;
}

struct Wres4Args {
  const int4*     u2_4;
  unsigned short* s_buf;
  const void*     wl;
  const void*     rl;
  long            sld;
  long            wst;
  long            rst;
  int             n;
  int             n8;
  uint32_t        inv_n8;
  int             ns;
  int             wbf16;
  int             rbf16;
  float           mf;
  int             u2_rep;
};
static_assert(sizeof(Wres4Args) == 88, "Wres4Args layout padding");

template <bool NS3 = false, class Coeff>
__device__ __forceinline__ void coded4_wres_store_word(
    const Wres4Args& wres, const Coeff& wcoef, uint32_t u, int4 val) {
  const uint32_t n8 = (uint32_t)wres.n8;
  uint32_t row = __umulhi(u, wres.inv_n8);
  if (row * n8 > u) --row;
  while ((row + 1u) * n8 <= u) ++row;
  const int col = (int)((u - row * n8) << 3);
  const int4 wv = (wres.u2_rep && wres.u2_4) ? r2d_ar_wres_add_word(val, wres.u2_4[u]) : val;
  if constexpr (NS3) {
    r2d_ar_wres_word3(wres.s_buf, (int)row, col, wres.n, wres.sld, wv, wcoef);
  } else {
    r2d_ar_wres_word(wres.s_buf, (int)row, col, wres.n, wres.ns, wres.sld, wv, wcoef);
  }
}

template <bool PIECED, bool HOST_BCAST = false, class CH = R2dUnchained, bool WRES = false>
__global__ void twoshot_4rank_coded_u4_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<char, 3> peers, char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, long b_off_bytes, int rank, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr, int pieces_arg, Wres4Args wres = {}) {
  if constexpr (CH::on) r2d_chain_wait();
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;

  const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;
  const int pc = PIECED ? ((cpb + pieces - 1) / pieces) : cpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
  char* const my_bcast = my_base +
                         ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes + b_off_bytes;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int4* my_in  = in4  + (size_t)sh.off[rank] * kLpg;
  int4*       my_out = out4 + (size_t)sh.off[rank] * kLpg;

  R2dArWresCoeff wcoef;
  if constexpr (WRES) {
    r2d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }
  auto wres_store = [&](size_t idx, int4 val) {
    if constexpr (WRES) {
      coded4_wres_store_word<false>(wres, wcoef, (uint32_t)idx, val);
    }
  };

  // ---- Phase 1: streaming lossless 12.125b ARC encode + coalesced uint4 push into Region A
  auto push1 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const int4* src = in4 + (size_t)sh.off[owner] * kLpg;
      uint4* dst_pay = (uint4*)pslot[p];
      uint4* dst_base = (uint4*)(pslot[p] + base_off_bytes);
      unsigned int* dst_spill = (unsigned int*)(pslot[p] + shad_off_bytes);
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (kNu4 * kWave) + lane;
        auto enc_t = [&](int t, unsigned& b32) -> Coded4Enc {
          const int g = c * kCg + t * kGpw + gw;
          const bool live = (g < g_len);
          const int4 v = live
              ? (WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[owner] + g) * kLpg + lig))
                      : src[(size_t)g * kLpg + lig])
              : make_int4(0, 0, 0, 0);
          Coded4Enc e = coded4_enc_dpp(v, live);
          b32 = pack_wave_bases(e.base);
          if (live && e.base == 0xFFu) {
            e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z;
            dst_spill[((size_t)c * 4 + t) * kWave + lane] = (unsigned)v.w;
          }
          return e;
        };
        unsigned b0, b1, b2, b3;
        const Coded4Enc e0 = enc_t(0, b0);
        const Coded4Enc e1 = enc_t(1, b1);
        dst_pay[cbase + 0 * kWave] = make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]);
        const Coded4Enc e2 = enc_t(2, b2);
        dst_pay[cbase + 1 * kWave] = make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]);
        const Coded4Enc e3 = enc_t(3, b3);
        dst_pay[cbase + 2 * kWave] = make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]);
        if (lane == 0) dst_base[c] = make_uint4(b0, b1, b2, b3);
      }
    }
  };

  // ---- Phase 2: lossless decode + rank-ordered FP32 sum + BF16 round + re-encode + push Region B
  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    const int cE = pB < my_c_len ? pB : my_c_len;
    if (pA < cE) {
      const uint4*        peer_pay[WS];
      const uint4*        peer_base[WS];
      const unsigned int* peer_spill[WS];
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
        peer_pay[r]   = (const uint4*)base;
        peer_base[r]  = (const uint4*)(base + base_off_bytes);
        peer_spill[r] = (const unsigned int*)(base + shad_off_bytes);
      }

      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (kNu4 * kWave) + lane;
        uint4 pbase[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) pbase[p] = peer_base[peers.rank[p]][c];

        auto push_u4 = [&](int u, uint4 q) {
          if constexpr (HOST_BCAST) {
            ((uint4*)my_bcast)[cbase + u * kWave] = q;
          } else {
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) {
              const int p = (i + rank) % NPEERS;
              ((uint4*)(pslot[p] + b_off_bytes))[cbase + u * kWave] = q;
            }
          }
        };

        auto do_t = [&](int t, const unsigned int w0[NPEERS], const unsigned int w1[NPEERS],
                        const unsigned int w2[NPEERS], unsigned& b32_out) -> Coded4Enc {
          const int g = c * kCg + t * kGpw + gw;
          const bool live = (g < my_g_len);
          float acc[kEpl];
#pragma unroll
          for (int e = 0; e < kEpl; ++e) acc[e] = 0.f;
          if (live) {
            const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
              int4 v;
              if (r == rank) {
                v = WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[rank] + g) * kLpg + lig))
                         : my_in[(size_t)g * kLpg + lig];
              } else {
                const int pi = (r < rank) ? r : (r - 1);
                const unsigned bw = (t == 0) ? pbase[pi].x :
                                    (t == 1) ? pbase[pi].y :
                                    (t == 2) ? pbase[pi].z : pbase[pi].w;
                const unsigned base = (bw >> (gw * 8)) & 0xFFu;
                if (base == 0xFFu) {
                  v = make_int4((int)w0[pi], (int)w1[pi], (int)w2[pi], (int)peer_spill[r][sh_idx]);
                } else {
                  v = coded4_dec_fast(w0[pi], w1[pi], w2[pi], base);
                }
              }
              unpack_bf16_add(v, acc);
            }
          }
          const int4 o = live ? pack_bf16_f32(acc) : make_int4(0, 0, 0, 0);
          if (live) {
            if constexpr (WRES) wres_store((size_t)(sh.off[rank] + g) * kLpg + lig, o);
            else                my_out[(size_t)g * kLpg + lig] = o;
          }
          Coded4Enc e = coded4_enc_dpp(o, live);
          b32_out = pack_wave_bases(e.base);
          if (live && e.base == 0xFFu) {
            e.w[0] = (unsigned)o.x; e.w[1] = (unsigned)o.y; e.w[2] = (unsigned)o.z;
            const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
            if constexpr (HOST_BCAST) {
              ((unsigned int*)(my_bcast + shad_off_bytes))[sh_idx] = (unsigned)o.w;
            } else {
#pragma unroll
              for (int i = 0; i < NPEERS; ++i) {
                const int p = (i + rank) % NPEERS;
                ((unsigned int*)(pslot[p] + b_off_bytes + shad_off_bytes))[sh_idx] = (unsigned)o.w;
              }
            }
          }
          return e;
        };

        uint4 qA[NPEERS], qB[NPEERS];
        unsigned int w0[NPEERS], w1[NPEERS], w2[NPEERS];
        unsigned b0, b1, b2, b3;
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          qA[p] = peer_pay[peers.rank[p]][cbase + 0 * kWave];
          qB[p] = peer_pay[peers.rank[p]][cbase + 1 * kWave];
        }
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].x; w1[p] = qA[p].y; w2[p] = qA[p].z; }
        const Coded4Enc e0 = do_t(0, w0, w1, w2, b0);
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].w; w1[p] = qB[p].x; w2[p] = qB[p].y; }
        const Coded4Enc e1 = do_t(1, w0, w1, w2, b1);
        push_u4(0, make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]));
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) qA[p] = peer_pay[peers.rank[p]][cbase + 2 * kWave];
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qB[p].z; w1[p] = qB[p].w; w2[p] = qA[p].x; }
        const Coded4Enc e2 = do_t(2, w0, w1, w2, b2);
        push_u4(1, make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]));
        for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].y; w1[p] = qA[p].z; w2[p] = qA[p].w; }
        const Coded4Enc e3 = do_t(3, w0, w1, w2, b3);
        push_u4(2, make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]));
        if (lane == 0) {
          const uint4 bu = make_uint4(b0, b1, b2, b3);
          if constexpr (HOST_BCAST) {
            ((uint4*)(my_bcast + base_off_bytes))[c] = bu;
          } else {
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) {
              const int p = (i + rank) % NPEERS;
              ((uint4*)(pslot[p] + b_off_bytes + base_off_bytes))[c] = bu;
            }
          }
        }
      }
    }
  };

  // ---- Phase 3: streaming local lossless decode -> out4
  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const char* baseB = HOST_BCAST
          ? (peers.scratch[p] + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes +
             b_off_bytes)
          : (my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes);
      const uint4*        src_pay   = (const uint4*)baseB;
      const uint4*        src_base  = (const uint4*)(baseB + base_off_bytes);
      const unsigned int* src_spill = (const unsigned int*)(baseB + shad_off_bytes);
      int4* dst = out4 + (size_t)sh.off[owner] * kLpg;
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (kNu4 * kWave) + lane;
        const uint4 bu = src_base[c];
        auto dec_t = [&](int t, unsigned bw, unsigned int w0, unsigned int w1, unsigned int w2) {
          const int g = c * kCg + t * kGpw + gw;
          if (g < g_len) {
            const unsigned base = (bw >> (gw * 8)) & 0xFFu;
            int4 v;
            if (base == 0xFFu) {
              v = make_int4((int)w0, (int)w1, (int)w2,
                            (int)src_spill[((size_t)c * 4 + t) * kWave + lane]);
            } else {
              v = coded4_dec_fast(w0, w1, w2, base);
            }
            if constexpr (WRES) wres_store((size_t)(sh.off[owner] + g) * kLpg + lig, v);
            else                dst[(size_t)g * kLpg + lig] = v;
          }
        };
        const uint4 q0 = src_pay[cbase + 0 * kWave];
        const uint4 q1 = src_pay[cbase + 1 * kWave];
        dec_t(0, bu.x, q0.x, q0.y, q0.z);
        dec_t(1, bu.y, q0.w, q1.x, q1.y);
        const uint4 q2 = src_pay[cbase + 2 * kWave];
        dec_t(2, bu.z, q1.z, q1.w, q2.x);
        dec_t(3, bu.w, q2.y, q2.z, q2.w);
      }
    }
  };

  push1(0);
  r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r2d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = cA + (j - 1) * pc;
        const int aB = aA + pc < cB ? aA + pc : cB;
        assemble_range(aA, aB);
        r2d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = cA + (pieces - 1) * pc;
    const int aB = aA + pc < cB ? aA + pc : cB;
    assemble_range(aA, aB);
  } else {
    assemble_range(cA, cB);
  }
  if constexpr (CH::on) r2d_chain_done();
}

static inline bool coded_u4_fits_slot(long n_elem, long slot_stride_bytes,
                                      const int* shard_weights = nullptr) {
  if (n_elem < kGroup || n_elem % kGroup != 0) return false;
  long off[5];
  const long sg_l = r2d_ar_shard_table(n_elem / kGroup, 4, shard_weights, off);
  const long sc_max = (sg_l + kCg - 1) / kCg;
  const long b_off = ((sc_max * (long)kChunkBytes) + 255L) & ~255L;
  return 2 * b_off <= slot_stride_bytes;
}

// ---- Q6 (6.25-bit symmetric block-quantized) 4-rank two-shot with HOST_BCAST + shard_w + WRES.
// 1.94x fewer wire bytes than lossless coded_u4 (768 B payload + 32 B FP16 scales = 800 B per
// 1,024-elem chunk vs 1,536+64+512 B), zero spill region. Opt-in via RADIANCE_AR4_PREFILL_Q6=1
// for prefill messages >= 256 KiB; decode (< 256 KiB) always stays on lossless coded_u4.
struct Q6Enc {
  unsigned lo32;
  unsigned hi16;
  unsigned scale_h; // fp16 bits in low 16
};

__device__ __forceinline__ Q6Enc q6_enc_dpp(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  float xf[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f0 = valid ? __uint_as_float((d[i] & 0xFFFFu) << 16) : 0.0f;
    const float f1 = valid ? __uint_as_float(d[i] & 0xFFFF0000u) : 0.0f;
    xf[2 * i]     = f0;
    xf[2 * i + 1] = f1;
    amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
  }
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<1>(__float_as_uint(amax))));
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<2>(__float_as_uint(amax))));
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<4>(__float_as_uint(amax))));
  const __half sh = __float2half(fminf(amax * (1.0f / 31.0f), 65504.0f));
  const float sf = __half2float(sh);
  const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  unsigned q[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(fmaxf(-31.0f, fminf(31.0f, xf[i] * inv))) + 32;
    q[i] = (unsigned)qi;
  }
  Q6Enc r;
  r.lo32 = q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18) | (q[4] << 24) | ((q[5] & 3u) << 30);
  r.hi16 = (q[5] >> 2) | (q[6] << 4) | (q[7] << 10);
  r.scale_h = (unsigned)__half_as_ushort(sh);
  return r;
}

__device__ __forceinline__ unsigned long long pack_wave_scales_q6(unsigned sh) {
  // 4 groups in wave (gw = 0..3 -> lanes 0, 8, 16, 24). Pack 4 x fp16 into 64 bits at lane 0.
  const unsigned s01 = sh | (__shfl_xor(sh, 8, 32) << 16);
  const unsigned s23 = __shfl_xor(s01, 16, 32);
  return (unsigned long long)s01 | ((unsigned long long)s23 << 32);
}

__device__ __forceinline__ void q6_dec_add(unsigned lo32, unsigned hi16, float sf, float* acc) {
  const unsigned q0 = lo32 & 63u;
  const unsigned q1 = (lo32 >> 6) & 63u;
  const unsigned q2 = (lo32 >> 12) & 63u;
  const unsigned q3 = (lo32 >> 18) & 63u;
  const unsigned q4 = (lo32 >> 24) & 63u;
  const unsigned q5 = ((lo32 >> 30) & 3u) | ((hi16 & 15u) << 2);
  const unsigned q6 = (hi16 >> 4) & 63u;
  const unsigned q7 = (hi16 >> 10) & 63u;
  acc[0] += (float)((int)q0 - 32) * sf;
  acc[1] += (float)((int)q1 - 32) * sf;
  acc[2] += (float)((int)q2 - 32) * sf;
  acc[3] += (float)((int)q3 - 32) * sf;
  acc[4] += (float)((int)q4 - 32) * sf;
  acc[5] += (float)((int)q5 - 32) * sf;
  acc[6] += (float)((int)q6 - 32) * sf;
  acc[7] += (float)((int)q7 - 32) * sf;
}

__device__ __forceinline__ int4 q6_dec_bf16(unsigned lo32, unsigned hi16, float sf) {
  float v[8];
  v[0] = (float)((int)(lo32 & 63u) - 32) * sf;
  v[1] = (float)((int)((lo32 >> 6) & 63u) - 32) * sf;
  v[2] = (float)((int)((lo32 >> 12) & 63u) - 32) * sf;
  v[3] = (float)((int)((lo32 >> 18) & 63u) - 32) * sf;
  v[4] = (float)((int)((lo32 >> 24) & 63u) - 32) * sf;
  v[5] = (float)((int)(((lo32 >> 30) & 3u) | ((hi16 & 15u) << 2)) - 32) * sf;
  v[6] = (float)((int)((hi16 >> 4) & 63u) - 32) * sf;
  v[7] = (float)((int)((hi16 >> 10) & 63u) - 32) * sf;
  return pack_bf16_f32(v);
}

static constexpr int kQ6PayLoBytes = kWave * 16; // 512 B (uint4 per lane: lo0,lo1,lo2,lo3)
static constexpr int kQ6PayHiBytes = kWave * 8;  // 256 B (uint2 per lane: hi01,hi23)
static constexpr int kQ6ScaleBytes = 32;         // 16 x fp16 (2 x uint4)
static constexpr int kQ6ChunkBytes = kQ6PayLoBytes + kQ6PayHiBytes + kQ6ScaleBytes; // 800 B

template <bool PIECED, bool HOST_BCAST = false, class CH = R2dUnchained, bool WRES = false>
__global__ void twoshot_4rank_q6_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<char, 3> peers, char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long hi_off_bytes, long sc_off_bytes, long b_off_bytes, int rank, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr, int pieces_arg, Wres4Args wres = {}) {
  if constexpr (CH::on) r2d_chain_wait();
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;
  const int pc = PIECED ? ((cpb + pieces - 1) / pieces) : cpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
  char* const my_bcast = my_base +
                         ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes + b_off_bytes;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int4* my_in  = in4  + (size_t)sh.off[rank] * kLpg;
  int4*       my_out = out4 + (size_t)sh.off[rank] * kLpg;

  R2dArWresCoeff wcoef;
  if constexpr (WRES) {
    r2d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }
  auto wres_store = [&](size_t idx, int4 val) {
    if constexpr (WRES) {
      coded4_wres_store_word<false>(wres, wcoef, (uint32_t)idx, val);
    }
  };

  // Phase 1: Q6 encode + coalesced uint4 + uint2 push
  auto push1 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const int4* src = in4 + (size_t)sh.off[owner] * kLpg;
      uint4* dst_lo = (uint4*)pslot[p];
      uint2* dst_hi = (uint2*)(pslot[p] + hi_off_bytes);
      ulonglong4* dst_sc = (ulonglong4*)(pslot[p] + sc_off_bytes);
      for (int c = pA + wid; c < cE; c += nwarp) {
        auto enc_t = [&](int t, unsigned long long& s64) -> Q6Enc {
          const int g = c * kCg + t * kGpw + gw;
          const bool live = (g < g_len);
          const int4 v = live
              ? (WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[owner] + g) * kLpg + lig))
                      : src[(size_t)g * kLpg + lig])
              : make_int4(0, 0, 0, 0);
          Q6Enc e = q6_enc_dpp(v, live);
          s64 = pack_wave_scales_q6(e.scale_h);
          return e;
        };
        unsigned long long s0, s1, s2, s3;
        const Q6Enc e0 = enc_t(0, s0);
        const Q6Enc e1 = enc_t(1, s1);
        const Q6Enc e2 = enc_t(2, s2);
        const Q6Enc e3 = enc_t(3, s3);
        const long cbase = (long)c * kWave + lane;
        dst_lo[cbase] = make_uint4(e0.lo32, e1.lo32, e2.lo32, e3.lo32);
        dst_hi[cbase] = make_uint2(e0.hi16 | (e1.hi16 << 16), e2.hi16 | (e3.hi16 << 16));
        if (lane == 0) dst_sc[c] = make_ulonglong4(s0, s1, s2, s3);
      }
    }
  };

  // Phase 2: reduce my shard + Q6 encode + HOST_BCAST/push Region B
  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    const int cE = pB < my_c_len ? pB : my_c_len;
    if (pA >= cE) return;
    const uint4*      peer_lo[WS];
    const uint2*      peer_hi[WS];
    const ulonglong4* peer_sc[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
      peer_lo[r] = (const uint4*)base;
      peer_hi[r] = (const uint2*)(base + hi_off_bytes);
      peer_sc[r] = (const ulonglong4*)(base + sc_off_bytes);
    }
    for (int c = pA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * kWave + lane;
      uint4      plo[NPEERS];
      uint2      phi[NPEERS];
      ulonglong4 psc[NPEERS];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        const int pr = peers.rank[p];
        plo[p] = peer_lo[pr][cbase];
        phi[p] = peer_hi[pr][cbase];
        psc[p] = peer_sc[pr][c];
      }
      auto do_t = [&](int t, unsigned long long& s64_out) -> Q6Enc {
        const int g = c * kCg + t * kGpw + gw;
        const bool live = (g < my_g_len);
        float acc[kEpl];
#pragma unroll
        for (int e = 0; e < kEpl; ++e) acc[e] = 0.0f;
        if (live) {
#pragma unroll
          for (int r = 0; r < WS; ++r) {
            if (r == rank) {
              const int4 v = WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[rank] + g) * kLpg + lig))
                                  : my_in[(size_t)g * kLpg + lig];
              unpack_bf16_add(v, acc);
            } else {
              const int pi = (r < rank) ? r : (r - 1);
              const unsigned lo32 = (t == 0) ? plo[pi].x : (t == 1) ? plo[pi].y : (t == 2) ? plo[pi].z : plo[pi].w;
              const unsigned hi16 = (t == 0) ? (phi[pi].x & 0xFFFFu) : (t == 1) ? (phi[pi].x >> 16)
                                  : (t == 2) ? (phi[pi].y & 0xFFFFu) : (phi[pi].y >> 16);
              const unsigned long long sw = (t == 0) ? psc[pi].x : (t == 1) ? psc[pi].y
                                          : (t == 2) ? psc[pi].z : psc[pi].w;
              const unsigned short sh_u = (unsigned short)((sw >> (gw * 16)) & 0xFFFFu);
              q6_dec_add(lo32, hi16, __half2float(__ushort_as_half(sh_u)), acc);
            }
          }
        }
        const int4 o = live ? pack_bf16_f32(acc) : make_int4(0, 0, 0, 0);
        Q6Enc e = q6_enc_dpp(o, live);
        const int4 od = live
            ? q6_dec_bf16(e.lo32, e.hi16, __half2float(__ushort_as_half((unsigned short)e.scale_h)))
            : make_int4(0, 0, 0, 0);
        if (live) {
          if constexpr (WRES) wres_store((size_t)(sh.off[rank] + g) * kLpg + lig, od);
          else                my_out[(size_t)g * kLpg + lig] = od;
        }
        s64_out = pack_wave_scales_q6(e.scale_h);
        return e;
      };
      unsigned long long s0, s1, s2, s3;
      const Q6Enc e0 = do_t(0, s0);
      const Q6Enc e1 = do_t(1, s1);
      const Q6Enc e2 = do_t(2, s2);
      const Q6Enc e3 = do_t(3, s3);
      const uint4 out_lo = make_uint4(e0.lo32, e1.lo32, e2.lo32, e3.lo32);
      const uint2 out_hi = make_uint2(e0.hi16 | (e1.hi16 << 16), e2.hi16 | (e3.hi16 << 16));
      if constexpr (HOST_BCAST) {
        ((uint4*)my_bcast)[cbase] = out_lo;
        ((uint2*)(my_bcast + hi_off_bytes))[cbase] = out_hi;
        if (lane == 0) ((ulonglong4*)(my_bcast + sc_off_bytes))[c] = make_ulonglong4(s0, s1, s2, s3);
      } else {
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((uint4*)(pslot[p] + b_off_bytes))[cbase] = out_lo;
          ((uint2*)(pslot[p] + b_off_bytes + hi_off_bytes))[cbase] = out_hi;
          if (lane == 0) ((ulonglong4*)(pslot[p] + b_off_bytes + sc_off_bytes))[c] = make_ulonglong4(s0, s1, s2, s3);
        }
      }
    }
  };

  // Phase 3: Q6 decode -> out4 / wres
  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const char* baseB = HOST_BCAST
          ? (peers.scratch[p] + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes)
          : (my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes);
      const uint4*      src_lo = (const uint4*)baseB;
      const uint2*      src_hi = (const uint2*)(baseB + hi_off_bytes);
      const ulonglong4* src_sc = (const ulonglong4*)(baseB + sc_off_bytes);
      int4* dst = out4 + (size_t)sh.off[owner] * kLpg;
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * kWave + lane;
        const uint4      lo = src_lo[cbase];
        const uint2      hi = src_hi[cbase];
        const ulonglong4 sc = src_sc[c];
        auto dec_t = [&](int t, unsigned lo32, unsigned hi16, unsigned long long sw) {
          const int g = c * kCg + t * kGpw + gw;
          if (g < g_len) {
            const unsigned short sh_u = (unsigned short)((sw >> (gw * 16)) & 0xFFFFu);
            const int4 v = q6_dec_bf16(lo32, hi16, __half2float(__ushort_as_half(sh_u)));
            if constexpr (WRES) wres_store((size_t)(sh.off[owner] + g) * kLpg + lig, v);
            else                dst[(size_t)g * kLpg + lig] = v;
          }
        };
        dec_t(0, lo.x, hi.x & 0xFFFFu, sc.x);
        dec_t(1, lo.y, hi.x >> 16,     sc.y);
        dec_t(2, lo.z, hi.y & 0xFFFFu, sc.z);
        dec_t(3, lo.w, hi.y >> 16,     sc.w);
      }
    }
  };

  push1(0);
  r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r2d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = cA + (j - 1) * pc;
        const int aB = aA + pc < cB ? aA + pc : cB;
        assemble_range(aA, aB);
        r2d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = cA + (pieces - 1) * pc;
    const int aB = aA + pc < cB ? aA + pc : cB;
    assemble_range(aA, aB);
  } else {
    assemble_range(cA, cB);
  }
  if constexpr (CH::on) r2d_chain_done();
}

// ---- Q4 (4.25-bit single-uint4 symmetric block-quantized) 4-rank two-shot with HOST_BCAST + shard_w + WRES.
// 2.85x fewer wire bytes than lossless coded_u4 (512 B single-uint4 payload + 32 B FP16 scales = 544 B
// per 1,024-elem chunk). Opt-in via RADIANCE_AR4_PREFILL_Q4=1 for prefill >= 256 KiB; decode stays exact.
struct Q4Enc {
  unsigned w32;
  unsigned scale_h;
};

__device__ __forceinline__ Q4Enc q4_enc_dpp(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  float xf[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f0 = valid ? __uint_as_float((d[i] & 0xFFFFu) << 16) : 0.0f;
    const float f1 = valid ? __uint_as_float(d[i] & 0xFFFF0000u) : 0.0f;
    xf[2 * i]     = f0;
    xf[2 * i + 1] = f1;
    amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
  }
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<1>(__float_as_uint(amax))));
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<2>(__float_as_uint(amax))));
  amax = fmaxf(amax, __uint_as_float(r2d_xor_lane_u32<4>(__float_as_uint(amax))));
  const __half sh = __float2half(fminf(amax * (1.0f / 7.0f), 65504.0f));
  const float sf = __half2float(sh);
  const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  unsigned w = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, xf[i] * inv))) + 8;
    w |= ((unsigned)qi & 15u) << (4 * i);
  }
  Q4Enc r;
  r.w32 = w;
  r.scale_h = (unsigned)__half_as_ushort(sh);
  return r;
}

__device__ __forceinline__ void q4_dec_add(unsigned w, float sf, float* acc) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc[i] += (float)((int)((w >> (4 * i)) & 15u) - 8) * sf;
}

__device__ __forceinline__ int4 q4_dec_bf16(unsigned w, float sf) {
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = (float)((int)((w >> (4 * i)) & 15u) - 8) * sf;
  return pack_bf16_f32(v);
}

static constexpr int kQ4PayBytes   = kWave * 16; // 512 B (single uint4 per lane)
static constexpr int kQ4ScaleBytes = 32;         // 16 x fp16

template <bool PIECED, bool HOST_BCAST = false, class CH = R2dUnchained, bool WRES = false>
__global__ void twoshot_4rank_q4_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<char, 3> peers, char* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long sc_off_bytes, long b_off_bytes, int rank, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr, int pieces_arg, Wres4Args wres = {}) {
  if constexpr (CH::on) r2d_chain_wait();
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;
  const int pc = PIECED ? ((cpb + pieces - 1) / pieces) : cpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
  char* const my_bcast = my_base +
                         ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes + b_off_bytes;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int4* my_in  = in4  + (size_t)sh.off[rank] * kLpg;
  int4*       my_out = out4 + (size_t)sh.off[rank] * kLpg;

  R2dArWresCoeff wcoef;
  if constexpr (WRES) {
    r2d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }
  auto wres_store = [&](size_t idx, int4 val) {
    if constexpr (WRES) {
      coded4_wres_store_word<false>(wres, wcoef, (uint32_t)idx, val);
    }
  };

  auto push1 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const int4* src = in4 + (size_t)sh.off[owner] * kLpg;
      uint4* dst_lo = (uint4*)pslot[p];
      ulonglong4* dst_sc = (ulonglong4*)(pslot[p] + sc_off_bytes);
      for (int c = pA + wid; c < cE; c += nwarp) {
        auto enc_t = [&](int t, unsigned long long& s64) -> unsigned {
          const int g = c * kCg + t * kGpw + gw;
          const bool live = (g < g_len);
          const int4 v = live
              ? (WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[owner] + g) * kLpg + lig))
                      : src[(size_t)g * kLpg + lig])
              : make_int4(0, 0, 0, 0);
          Q4Enc e = q4_enc_dpp(v, live);
          s64 = pack_wave_scales_q6(e.scale_h);
          return e.w32;
        };
        unsigned long long s0, s1, s2, s3;
        const unsigned w0 = enc_t(0, s0);
        const unsigned w1 = enc_t(1, s1);
        const unsigned w2 = enc_t(2, s2);
        const unsigned w3 = enc_t(3, s3);
        dst_lo[(long)c * kWave + lane] = make_uint4(w0, w1, w2, w3);
        if (lane == 0) dst_sc[c] = make_ulonglong4(s0, s1, s2, s3);
      }
    }
  };

  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    const int cE = pB < my_c_len ? pB : my_c_len;
    if (pA >= cE) return;
    const uint4*      peer_lo[WS];
    const ulonglong4* peer_sc[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
      peer_lo[r] = (const uint4*)base;
      peer_sc[r] = (const ulonglong4*)(base + sc_off_bytes);
    }
    for (int c = pA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * kWave + lane;
      uint4      plo[NPEERS];
      ulonglong4 psc[NPEERS];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        const int pr = peers.rank[p];
        plo[p] = peer_lo[pr][cbase];
        psc[p] = peer_sc[pr][c];
      }
      auto do_t = [&](int t, unsigned long long& s64_out) -> unsigned {
        const int g = c * kCg + t * kGpw + gw;
        const bool live = (g < my_g_len);
        float acc[kEpl];
#pragma unroll
        for (int e = 0; e < kEpl; ++e) acc[e] = 0.0f;
        if (live) {
#pragma unroll
          for (int r = 0; r < WS; ++r) {
            if (r == rank) {
              const int4 v = WRES ? r2d_ar_wres_u_word(in4, wres.u2_rep ? nullptr : wres.u2_4, (int)((size_t)(sh.off[rank] + g) * kLpg + lig))
                                  : my_in[(size_t)g * kLpg + lig];
              unpack_bf16_add(v, acc);
            } else {
              const int pi = (r < rank) ? r : (r - 1);
              const unsigned w32 = (t == 0) ? plo[pi].x : (t == 1) ? plo[pi].y : (t == 2) ? plo[pi].z : plo[pi].w;
              const unsigned long long sw = (t == 0) ? psc[pi].x : (t == 1) ? psc[pi].y
                                          : (t == 2) ? psc[pi].z : psc[pi].w;
              const unsigned short sh_u = (unsigned short)((sw >> (gw * 16)) & 0xFFFFu);
              q4_dec_add(w32, __half2float(__ushort_as_half(sh_u)), acc);
            }
          }
        }
        const int4 o = live ? pack_bf16_f32(acc) : make_int4(0, 0, 0, 0);
        Q4Enc e = q4_enc_dpp(o, live);
        const int4 od = live
            ? q4_dec_bf16(e.w32, __half2float(__ushort_as_half((unsigned short)e.scale_h)))
            : make_int4(0, 0, 0, 0);
        if (live) {
          if constexpr (WRES) wres_store((size_t)(sh.off[rank] + g) * kLpg + lig, od);
          else                my_out[(size_t)g * kLpg + lig] = od;
        }
        s64_out = pack_wave_scales_q6(e.scale_h);
        return e.w32;
      };
      unsigned long long s0, s1, s2, s3;
      const unsigned w0 = do_t(0, s0);
      const unsigned w1 = do_t(1, s1);
      const unsigned w2 = do_t(2, s2);
      const unsigned w3 = do_t(3, s3);
      const uint4 out_lo = make_uint4(w0, w1, w2, w3);
      if constexpr (HOST_BCAST) {
        ((uint4*)my_bcast)[cbase] = out_lo;
        if (lane == 0) ((ulonglong4*)(my_bcast + sc_off_bytes))[c] = make_ulonglong4(s0, s1, s2, s3);
      } else {
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((uint4*)(pslot[p] + b_off_bytes))[cbase] = out_lo;
          if (lane == 0) ((ulonglong4*)(pslot[p] + b_off_bytes + sc_off_bytes))[c] = make_ulonglong4(s0, s1, s2, s3);
        }
      }
    }
  };

  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const char* baseB = HOST_BCAST
          ? (peers.scratch[p] + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes)
          : (my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes);
      const uint4*      src_lo = (const uint4*)baseB;
      const ulonglong4* src_sc = (const ulonglong4*)(baseB + sc_off_bytes);
      int4* dst = out4 + (size_t)sh.off[owner] * kLpg;
      for (int c = pA + wid; c < cE; c += nwarp) {
        const uint4      lo = src_lo[(long)c * kWave + lane];
        const ulonglong4 sc = src_sc[c];
        auto dec_t = [&](int t, unsigned w32, unsigned long long sw) {
          const int g = c * kCg + t * kGpw + gw;
          if (g < g_len) {
            const unsigned short sh_u = (unsigned short)((sw >> (gw * 16)) & 0xFFFFu);
            const int4 v = q4_dec_bf16(w32, __half2float(__ushort_as_half(sh_u)));
            if constexpr (WRES) wres_store((size_t)(sh.off[owner] + g) * kLpg + lig, v);
            else                dst[(size_t)g * kLpg + lig] = v;
          }
        };
        dec_t(0, lo.x, sc.x);
        dec_t(1, lo.y, sc.y);
        dec_t(2, lo.z, sc.z);
        dec_t(3, lo.w, sc.w);
      }
    }
  };

  push1(0);
  r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r2d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = cA + (j - 1) * pc;
        const int aB = aA + pc < cB ? aA + pc : cB;
        assemble_range(aA, aB);
        r2d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = cA + (pieces - 1) * pc;
    const int aB = aA + pc < cB ? aA + pc : cB;
    assemble_range(aA, aB);
  } else {
    assemble_range(cA, cB);
  }
  if constexpr (CH::on) r2d_chain_done();
}

static inline bool q4_prefill_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("RADIANCE_AR4_PREFILL_Q4");
    return e && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

static inline bool q6_prefill_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("RADIANCE_AR4_PREFILL_Q6");
    return e && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

static void launch_4rank_coded_u4(const long* peer_scratch, const long* peer_flags,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride_bytes, long inp, long out, long n_elem,
                                  long dtype, long rank, long stream_i, long nblocks,
                                  long nthreads, long drain, long acq, long pub, long gate,
                                  long gate_ctr, const int* shard_weights, long pieces,
                                  bool chain = false, bool host_bcast = false,
                                  bool use_wres = false, Wres4Args wres = {}) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS) throw std::runtime_error("coded_u4 ar: rank out of range");
  if (dtype != 0) throw std::runtime_error("coded_u4 ar: only bf16 payloads");
  if (n_elem % kGroup != 0) throw std::runtime_error("coded_u4 ar: n_elem must be multiple of 64");
  const long n_groups = n_elem / kGroup;
  if (n_groups < 1) throw std::runtime_error("coded_u4 ar: empty message");

  long off[WS + 1];
  const long sg_l = r2d_ar_shard_table(n_groups, WS, shard_weights, off);
  ShardOff sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  sh.sc_max = (int)((sg_l + kCg - 1) / kCg);

  const long pay_bytes  = (long)sh.sc_max * kPayBytes;
  const long base_off   = pay_bytes;
  const long base_bytes = (long)sh.sc_max * kBaseBytes;
  const long shad_off   = base_off + base_bytes;
  const long shad_bytes = (long)sh.sc_max * kSpillBytes;
  const long b_off      = (shad_off + shad_bytes + 255L) & ~255L;
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("coded_u4 ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small (needs " + std::to_string(2 * b_off) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = R2D_AR_NB_DESIGN;
  if (nb > sh.sc_max) nb = sh.sc_max;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt = (nt / 32) * 32;

  if (pieces < 1 || pieces > R2D_AR_TS_MAX_PIECES)
    throw std::runtime_error("coded_u4 ar: pieces out of range");
  const long chunks_a_block = (sh.sc_max + nb - 1) / nb;
  const int np = (int)(pieces < chunks_a_block ? pieces : chunks_a_block);

  R2dArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("coded_u4 ar: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i]   = (unsigned int*)peer_flags[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "coded_u4 ar", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "coded_u4 ar", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "coded_u4 ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(peer_scratch[i], slot_bytes, "coded_u4 ar", "peer scratch");
    r2d_ar_check_extent(peer_flags[i], flag_bytes, "coded_u4 ar", "peer flags");
  }

  RadStream st = (RadStream)(uintptr_t)stream_i;
  if (use_wres && q4_prefill_enabled() && n_elem >= 131072L) {
    const long q4_sc_off = (long)sh.sc_max * kQ4PayBytes;
    const long q4_b_off  = (q4_sc_off + (long)sh.sc_max * kQ4ScaleBytes + 255L) & ~255L;
    if (2 * q4_b_off <= slot_stride_bytes) {
#define R2D_Q4_EMIT(PIECED_, HB_, CH_, WR_, NP_)                                                   \
      R2D_EMIT(st, (twoshot_4rank_q4_kernel<PIECED_, HB_, CH_, WR_>), dim3((unsigned)nb),          \
               dim3((unsigned)nt), 0, (const int4*)inp, peers, (char*)my_scratch,                  \
               (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh, slot_stride_bytes,\
               q4_sc_off, q4_b_off, (int)rank, (int)drain, (int)acq, (int)pub,                     \
               (long long*)gate, (unsigned int*)gate_ctr, (int)(NP_), wres)
#define R2D_Q4_DISPATCH2(PIECED_, HB_, WR_, NP_)                                                   \
      (chain ? R2D_Q4_EMIT(PIECED_, HB_, r4dchain, WR_, NP_)                                       \
             : R2D_Q4_EMIT(PIECED_, HB_, R2dUnchained, WR_, NP_))
#define R2D_Q4_DISPATCH(PIECED_, HB_, NP_)                                                         \
      (use_wres ? R2D_Q4_DISPATCH2(PIECED_, HB_, true, NP_)                                        \
                : R2D_Q4_DISPATCH2(PIECED_, HB_, false, NP_))
      const int rc = (np > 1)
          ? (host_bcast ? R2D_Q4_DISPATCH(true, true, np) : R2D_Q4_DISPATCH(true, false, np))
          : (host_bcast ? R2D_Q4_DISPATCH(false, true, 1) : R2D_Q4_DISPATCH(false, false, 1));
#undef R2D_Q4_DISPATCH
#undef R2D_Q4_DISPATCH2
#undef R2D_Q4_EMIT
      if (rc != RAD_OK) throw std::runtime_error("q4 ar: R2D_EMIT failed");
      return;
    }
  }
  if (use_wres && q6_prefill_enabled() && n_elem >= 131072L) {
    const long q6_hi_off = (long)sh.sc_max * kQ6PayLoBytes;
    const long q6_sc_off = q6_hi_off + (long)sh.sc_max * kQ6PayHiBytes;
    const long q6_b_off  = (q6_sc_off + (long)sh.sc_max * kQ6ScaleBytes + 255L) & ~255L;
    if (2 * q6_b_off <= slot_stride_bytes) {
#define R2D_Q6_EMIT(PIECED_, HB_, CH_, WR_, NP_)                                                   \
      R2D_EMIT(st, (twoshot_4rank_q6_kernel<PIECED_, HB_, CH_, WR_>), dim3((unsigned)nb),          \
               dim3((unsigned)nt), 0, (const int4*)inp, peers, (char*)my_scratch,                  \
               (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh, slot_stride_bytes,\
               q6_hi_off, q6_sc_off, q6_b_off, (int)rank, (int)drain, (int)acq, (int)pub,          \
               (long long*)gate, (unsigned int*)gate_ctr, (int)(NP_), wres)
#define R2D_Q6_DISPATCH2(PIECED_, HB_, WR_, NP_)                                                   \
      (chain ? R2D_Q6_EMIT(PIECED_, HB_, r4dchain, WR_, NP_)                                       \
             : R2D_Q6_EMIT(PIECED_, HB_, R2dUnchained, WR_, NP_))
#define R2D_Q6_DISPATCH(PIECED_, HB_, NP_)                                                         \
      (use_wres ? R2D_Q6_DISPATCH2(PIECED_, HB_, true, NP_)                                        \
                : R2D_Q6_DISPATCH2(PIECED_, HB_, false, NP_))
      const int rc = (np > 1)
          ? (host_bcast ? R2D_Q6_DISPATCH(true, true, np) : R2D_Q6_DISPATCH(true, false, np))
          : (host_bcast ? R2D_Q6_DISPATCH(false, true, 1) : R2D_Q6_DISPATCH(false, false, 1));
#undef R2D_Q6_DISPATCH
#undef R2D_Q6_DISPATCH2
#undef R2D_Q6_EMIT
      if (rc != RAD_OK) throw std::runtime_error("q6 ar: R2D_EMIT failed");
      return;
    }
  }
#define R2D_CODED4_EMIT(PIECED_, HB_, CH_, WR_, NP_)                                               \
  R2D_EMIT(st, (twoshot_4rank_coded_u4_kernel<PIECED_, HB_, CH_, WR_>), dim3((unsigned)nb),        \
           dim3((unsigned)nt), 0, (const int4*)inp, peers, (char*)my_scratch,                      \
           (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh, slot_stride_bytes,    \
           base_off, shad_off, b_off, (int)rank, (int)drain, (int)acq, (int)pub,                   \
           (long long*)gate, (unsigned int*)gate_ctr, (int)(NP_), wres)
#define R2D_CODED4_DISPATCH2(PIECED_, HB_, WR_, NP_)                                               \
  (chain ? R2D_CODED4_EMIT(PIECED_, HB_, r4dchain, WR_, NP_)                                       \
         : R2D_CODED4_EMIT(PIECED_, HB_, R2dUnchained, WR_, NP_))
#define R2D_CODED4_DISPATCH(PIECED_, HB_, NP_)                                                     \
  (use_wres ? R2D_CODED4_DISPATCH2(PIECED_, HB_, true, NP_)                                        \
            : R2D_CODED4_DISPATCH2(PIECED_, HB_, false, NP_))
  const int rc = (np > 1)
      ? (host_bcast ? R2D_CODED4_DISPATCH(true, true, np) : R2D_CODED4_DISPATCH(true, false, np))
      : (host_bcast ? R2D_CODED4_DISPATCH(false, true, 1) : R2D_CODED4_DISPATCH(false, false, 1));
#undef R2D_CODED4_DISPATCH
#undef R2D_CODED4_DISPATCH2
#undef R2D_CODED4_EMIT
  if (rc != RAD_OK) throw std::runtime_error("coded_u4 ar: R2D_EMIT failed");
}

// ---- Split-kernel 5-stage coarse coded_u4 (GL2 write-combining + 12.125 b/elem) ----

__device__ __forceinline__ int fast_div_u32(int g, unsigned mul, unsigned sh) {
  return mul ? (int)(__umulhi((unsigned)g, mul) >> sh)
             : (int)((unsigned)g >> sh);
}

__global__ __launch_bounds__(512) void coded4_coarse_push1_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<char, 3> peers,
    const unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, int rank,
    int row_g = 0, int pitch_g = 0, int off_g = 0,
    unsigned int row_mul = 0u, unsigned int row_sh = 0u,
    const int4* __restrict__ u2_4 = nullptr,
    long full_shard_i4 = 0, long part_off_i4 = 0) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int parity = (int)((__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT) + 1u) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;

  const int kOff[NPEERS] = {1, 3, 2};
  for (int i = 0; i < NPEERS; ++i) {
    const int dst_rank = (rank + kOff[i]) & 3;
    const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
    const int owner = peers.rank[p];
    const int g_len = sh.off[owner + 1] - sh.off[owner];
    const int c_len = (g_len + kCg - 1) / kCg;
    const int cE = cB < c_len ? cB : c_len;
    if (cA >= cE) continue;
    char* pslot = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;
    const int4* src = (full_shard_i4 > 0)
        ? (in4 + (size_t)owner * (size_t)full_shard_i4 + (size_t)part_off_i4)
        : ((row_g > 0)
               ? (in4 + (size_t)fast_div_u32(sh.off[owner], row_mul, row_sh) * (size_t)pitch_g * kLpg)
               : (in4 + (size_t)sh.off[owner] * kLpg));
    const int4* u2_base = u2_4
        ? ((row_g > 0)
               ? (u2_4 + (size_t)fast_div_u32(sh.off[owner], row_mul, row_sh) * (size_t)pitch_g * kLpg)
               : (u2_4 + (size_t)sh.off[owner] * kLpg))
        : nullptr;
    uint4* dst_pay = (uint4*)pslot;
    uint4* dst_base = (uint4*)(pslot + base_off_bytes);
    unsigned int* dst_spill = (unsigned int*)(pslot + shad_off_bytes);
    for (int c = cA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * (kNu4 * kWave) + lane;
      auto enc_t = [&](int t, unsigned& b32) -> Coded4Enc {
        const int g = c * kCg + t * kGpw + gw;
        const bool live = (g < g_len);
        size_t sidx = (size_t)g * kLpg + lig;
        if (row_g > 0 && live) {
          const int r_loc = fast_div_u32(g, row_mul, row_sh);
          const int c_loc = g - r_loc * row_g;
          sidx = ((size_t)r_loc * (size_t)pitch_g + (size_t)(off_g + c_loc)) * kLpg + lig;
        }
        const int4 v = live ? (u2_base ? r2d_ar_wres_u_word(src, u2_base, (int)sidx)
                                       : r2d_ar_load_nt_i4(&src[sidx]))
                            : make_int4(0, 0, 0, 0);
        Coded4Enc e = coded4_enc_dpp(v, live);
        b32 = pack_wave_bases(e.base);
        if (live && e.base == 0xFFu) {
          e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z;
          r2d_ar_store_nt_u1(&dst_spill[((size_t)c * 4 + t) * kWave + lane], (unsigned)v.w);
        }
        return e;
      };
      unsigned b0, b1, b2, b3;
      const Coded4Enc e0 = enc_t(0, b0);
      const Coded4Enc e1 = enc_t(1, b1);
      r2d_ar_store_nt_u4(&dst_pay[cbase + 0 * kWave], make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]));
      const Coded4Enc e2 = enc_t(2, b2);
      r2d_ar_store_nt_u4(&dst_pay[cbase + 1 * kWave], make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]));
      const Coded4Enc e3 = enc_t(3, b3);
      r2d_ar_store_nt_u4(&dst_pay[cbase + 2 * kWave], make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]));
      if (lane == 0) r2d_ar_store_nt_u4(&dst_base[c], make_uint4(b0, b1, b2, b3));
    }
  }
}

struct EmptyWresCoeff {};

template <bool WRES = false, bool NS3 = false, bool WRITE_SELF_B = false>
__global__ __launch_bounds__(512) void coded4_coarse_reduce2_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<char, 3> peers,
    char* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, long b_off_bytes, int rank,
    const int4* __restrict__ u2_4 = nullptr, Wres4Args wres = {}) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int cE = cB < my_c_len ? cB : my_c_len;
  if (cA >= cE) return;

  const int4* my_in  = in4  + (size_t)sh.off[rank] * kLpg;
  const int4* my_u2  = (u2_4 && !wres.u2_rep) ? (u2_4 + (size_t)sh.off[rank] * kLpg) : nullptr;
  int4*       my_out = out4 + (size_t)sh.off[rank] * kLpg;

  typename std::conditional<WRES && NS3, R2dArWresCoeff3,
      typename std::conditional<WRES, R2dArWresCoeff, EmptyWresCoeff>::type>::type wcoef{};
  if constexpr (WRES && NS3) {
    r2d_ar_wres_load_coeffs3(wres.wl, wres.rl, wres.wbf16, wres.wst,
                             wres.rbf16, wres.rst, wres.mf, wcoef);
  } else if constexpr (WRES) {
    r2d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes + b_off_bytes;
  char* my_bslot = nullptr;
  if constexpr (WRITE_SELF_B)
    my_bslot = my_base + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes + b_off_bytes;

  const uint4*        peer_pay[WS];
  const uint4*        peer_base[WS];
  const unsigned int* peer_spill[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r) {
    const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
    peer_pay[r]   = (const uint4*)base;
    peer_base[r]  = (const uint4*)(base + base_off_bytes);
    peer_spill[r] = (const unsigned int*)(base + shad_off_bytes);
  }

  for (int c = cA + wid; c < cE; c += nwarp) {
    const long cbase = (long)c * (kNu4 * kWave) + lane;
    uint4 pbase[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) pbase[p] = r2d_ar_load_nt_u4(&peer_base[peers.rank[p]][c]);

    auto push_u4 = [&](int u, uint4 q) {
      const int kOff[NPEERS] = {1, 3, 2};
#pragma unroll
      for (int i = 0; i < NPEERS; ++i) {
        const int dst_rank = (rank + kOff[i]) & 3;
        const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
        r2d_ar_store_nt_u4(&((uint4*)pslot[p])[cbase + u * kWave], q);
      }
      if constexpr (WRITE_SELF_B)
        r2d_ar_store_nt_u4(&((uint4*)my_bslot)[cbase + u * kWave], q);
    };

    auto do_t = [&](int t, const unsigned int w0[NPEERS], const unsigned int w1[NPEERS],
                    const unsigned int w2[NPEERS], unsigned& b32_out) -> Coded4Enc {
      const int g = c * kCg + t * kGpw + gw;
      const bool live = (g < my_g_len);
      float acc[kEpl];
#pragma unroll
      for (int e = 0; e < kEpl; ++e) acc[e] = 0.f;
      if (live) {
        const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
#pragma unroll
        for (int r = 0; r < WS; ++r) {
          int4 v;
          if (r == rank) {
            v = my_u2 ? r2d_ar_wres_u_word(my_in, my_u2, (int)((size_t)g * kLpg + lig))
                      : my_in[(size_t)g * kLpg + lig];
          } else {
            const int pi = (r < rank) ? r : (r - 1);
            const unsigned bw = (t == 0) ? pbase[pi].x :
                                (t == 1) ? pbase[pi].y :
                                (t == 2) ? pbase[pi].z : pbase[pi].w;
            const unsigned base = (bw >> (gw * 8)) & 0xFFu;
            if (base == 0xFFu) {
              v = make_int4((int)w0[pi], (int)w1[pi], (int)w2[pi], (int)r2d_ar_load_nt_u1(&peer_spill[r][sh_idx]));
            } else {
              v = coded4_dec_fast(w0[pi], w1[pi], w2[pi], base);
            }
          }
          unpack_bf16_add(v, acc);
        }
      }
      const int4 o = live ? pack_bf16_f32(acc) : make_int4(0, 0, 0, 0);
      if (live) {
        if constexpr (WRES) {
          const uint32_t u = (uint32_t)((size_t)(sh.off[rank] + g) * kLpg + lig);
          coded4_wres_store_word<NS3>(wres, wcoef, u, o);
        } else if constexpr (!WRITE_SELF_B) {
          my_out[(size_t)g * kLpg + lig] = o;
        }
      }
      Coded4Enc e = coded4_enc_dpp(o, live);
      b32_out = pack_wave_bases(e.base);
      if (live && e.base == 0xFFu) {
        e.w[0] = (unsigned)o.x; e.w[1] = (unsigned)o.y; e.w[2] = (unsigned)o.z;
        const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
        const int kOff[NPEERS] = {1, 3, 2};
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int dst_rank = (rank + kOff[i]) & 3;
          const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
          r2d_ar_store_nt_u1(&((unsigned int*)(pslot[p] + shad_off_bytes))[sh_idx], (unsigned)o.w);
        }
        if constexpr (WRITE_SELF_B)
          r2d_ar_store_nt_u1(&((unsigned int*)(my_bslot + shad_off_bytes))[sh_idx], (unsigned)o.w);
      }
      return e;
    };

    uint4 qA[NPEERS], qB[NPEERS];
    unsigned int w0[NPEERS], w1[NPEERS], w2[NPEERS];
    unsigned b0, b1, b2, b3;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      qA[p] = r2d_ar_load_nt_u4(&peer_pay[peers.rank[p]][cbase + 0 * kWave]);
      qB[p] = r2d_ar_load_nt_u4(&peer_pay[peers.rank[p]][cbase + 1 * kWave]);
    }
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].x; w1[p] = qA[p].y; w2[p] = qA[p].z; }
    const Coded4Enc e0 = do_t(0, w0, w1, w2, b0);
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].w; w1[p] = qB[p].x; w2[p] = qB[p].y; }
    const Coded4Enc e1 = do_t(1, w0, w1, w2, b1);
    push_u4(0, make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]));
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) qA[p] = r2d_ar_load_nt_u4(&peer_pay[peers.rank[p]][cbase + 2 * kWave]);
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qB[p].z; w1[p] = qB[p].w; w2[p] = qA[p].x; }
    const Coded4Enc e2 = do_t(2, w0, w1, w2, b2);
    push_u4(1, make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]));
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].y; w1[p] = qA[p].z; w2[p] = qA[p].w; }
    const Coded4Enc e3 = do_t(3, w0, w1, w2, b3);
    push_u4(2, make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]));
    if (lane == 0) {
      const uint4 bu = make_uint4(b0, b1, b2, b3);
      const int kOff[NPEERS] = {1, 3, 2};
#pragma unroll
      for (int i = 0; i < NPEERS; ++i) {
        const int dst_rank = (rank + kOff[i]) & 3;
        const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
        r2d_ar_store_nt_u4(&((uint4*)(pslot[p] + base_off_bytes))[c], bu);
      }
      if constexpr (WRITE_SELF_B)
        r2d_ar_store_nt_u4(&((uint4*)(my_bslot + base_off_bytes))[c], bu);
    }
  }
}

template <bool WRES = false, bool NS3 = false>
__global__ __launch_bounds__(512) void coded4_coarse_assemble_kernel(
    const char* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, long b_off_bytes, int rank,
    Wres4Args wres = {}) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;

  typename std::conditional<WRES && NS3, R2dArWresCoeff3,
      typename std::conditional<WRES, R2dArWresCoeff, EmptyWresCoeff>::type>::type wcoef{};
  if constexpr (WRES && NS3) {
    r2d_ar_wres_load_coeffs3(wres.wl, wres.rl, wres.wbf16, wres.wst,
                             wres.rbf16, wres.rst, wres.mf, wcoef);
  } else if constexpr (WRES) {
    r2d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }

  for (int i = 0; i < NPEERS; ++i) {
    const int owner = (rank + 1 + i) % WS;
    const int g_len = sh.off[owner + 1] - sh.off[owner];
    const int c_len = (g_len + kCg - 1) / kCg;
    const int cE = cB < c_len ? cB : c_len;
    if (cA >= cE) continue;
    const char* baseB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
    const uint4*        src_pay   = (const uint4*)baseB;
    const uint4*        src_base  = (const uint4*)(baseB + base_off_bytes);
    const unsigned int* src_spill = (const unsigned int*)(baseB + shad_off_bytes);
    int4* dst = out4 + (size_t)sh.off[owner] * kLpg;
    for (int c = cA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * (kNu4 * kWave) + lane;
      const uint4 bu = r2d_ar_load_nt_u4(&src_base[c]);
      auto dec_t = [&](int t, unsigned bw, unsigned int w0, unsigned int w1, unsigned int w2) {
        const int g = c * kCg + t * kGpw + gw;
        if (g < g_len) {
          const unsigned base = (bw >> (gw * 8)) & 0xFFu;
          int4 v;
          if (base == 0xFFu) {
            v = make_int4((int)w0, (int)w1, (int)w2,
                          (int)r2d_ar_load_nt_u1(&src_spill[((size_t)c * 4 + t) * kWave + lane]));
          } else {
            v = coded4_dec_fast(w0, w1, w2, base);
          }
          if constexpr (WRES) {
            const uint32_t u = (uint32_t)((size_t)(sh.off[owner] + g) * kLpg + lig);
            coded4_wres_store_word<NS3>(wres, wcoef, u, v);
          } else {
            dst[(size_t)g * kLpg + lig] = v;
          }
        }
      };
      const uint4 q0 = r2d_ar_load_nt_u4(&src_pay[cbase + 0 * kWave]);
      const uint4 q1 = r2d_ar_load_nt_u4(&src_pay[cbase + 1 * kWave]);
      dec_t(0, bu.x, q0.x, q0.y, q0.z);
      dec_t(1, bu.y, q0.w, q1.x, q1.y);
      const uint4 q2 = r2d_ar_load_nt_u4(&src_pay[cbase + 2 * kWave]);
      dec_t(2, bu.z, q1.z, q1.w, q2.x);
      dec_t(3, bu.w, q2.y, q2.z, q2.w);
    }
  }
}

__global__ __launch_bounds__(512) void coded4_coarse_reduce_local_kernel(
    const int4* __restrict__ in4, const char* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, int rank,
    int row_g = 0, int pitch_g = 0, int off_g = 0,
    unsigned int row_mul = 0u, unsigned int row_sh = 0u,
    long full_shard_i4 = 0, long part_off_i4 = 0) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int cE = cB < my_c_len ? cB : my_c_len;
  if (cA >= cE) return;

  const int4* my_in = (full_shard_i4 > 0)
      ? (in4 + (size_t)rank * (size_t)full_shard_i4 + (size_t)part_off_i4)
      : ((row_g > 0)
             ? (in4 + (size_t)fast_div_u32(sh.off[rank], row_mul, row_sh) * (size_t)pitch_g * kLpg)
             : (in4 + (size_t)sh.off[rank] * kLpg));

  const uint4*        peer_pay[WS];
  const uint4*        peer_base[WS];
  const unsigned int* peer_spill[WS];
  int peer_ranks[NPEERS];
#pragma unroll
  for (int i = 0; i < NPEERS; ++i) peer_ranks[i] = (i < rank) ? i : (i + 1);
#pragma unroll
  for (int r = 0; r < WS; ++r) {
    const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
    peer_pay[r]   = (const uint4*)base;
    peer_base[r]  = (const uint4*)(base + base_off_bytes);
    peer_spill[r] = (const unsigned int*)(base + shad_off_bytes);
  }

  for (int c = cA + wid; c < cE; c += nwarp) {
    const long cbase = (long)c * (kNu4 * kWave) + lane;
    uint4 pbase[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) pbase[p] = r2d_ar_load_nt_u4(&peer_base[peer_ranks[p]][c]);

    auto do_t = [&](int t, const unsigned int w0[NPEERS], const unsigned int w1[NPEERS],
                    const unsigned int w2[NPEERS]) {
      const int g = c * kCg + t * kGpw + gw;
      if (g >= my_g_len) return;
      size_t gidx = (size_t)g * kLpg + lig;
      if (row_g > 0) {
        const int r_loc = fast_div_u32(g, row_mul, row_sh);
        const int c_loc = g - r_loc * row_g;
        gidx = ((size_t)r_loc * (size_t)pitch_g + (size_t)(off_g + c_loc)) * kLpg + lig;
      }
      float acc[kEpl];
#pragma unroll
      for (int e = 0; e < kEpl; ++e) acc[e] = 0.f;
      const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        int4 v;
        if (r == rank) {
          v = my_in[gidx];
        } else {
          const int pi = (r < rank) ? r : (r - 1);
          const unsigned bw = (t == 0) ? pbase[pi].x :
                              (t == 1) ? pbase[pi].y :
                              (t == 2) ? pbase[pi].z : pbase[pi].w;
          const unsigned base = (bw >> (gw * 8)) & 0xFFu;
          if (base == 0xFFu) {
            v = make_int4((int)w0[pi], (int)w1[pi], (int)w2[pi], (int)r2d_ar_load_nt_u1(&peer_spill[r][sh_idx]));
          } else {
            v = coded4_dec_fast(w0[pi], w1[pi], w2[pi], base);
          }
        }
        unpack_bf16_add(v, acc);
      }
      out4[gidx] = pack_bf16_f32(acc);
    };

    uint4 qA[NPEERS], qB[NPEERS];
    unsigned int w0[NPEERS], w1[NPEERS], w2[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
      qA[p] = r2d_ar_load_nt_u4(&peer_pay[peer_ranks[p]][cbase + 0 * kWave]);
      qB[p] = r2d_ar_load_nt_u4(&peer_pay[peer_ranks[p]][cbase + 1 * kWave]);
    }
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].x; w1[p] = qA[p].y; w2[p] = qA[p].z; }
    do_t(0, w0, w1, w2);
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].w; w1[p] = qB[p].x; w2[p] = qB[p].y; }
    do_t(1, w0, w1, w2);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) qA[p] = r2d_ar_load_nt_u4(&peer_pay[peer_ranks[p]][cbase + 2 * kWave]);
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qB[p].z; w1[p] = qB[p].w; w2[p] = qA[p].x; }
    do_t(2, w0, w1, w2);
    for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].y; w1[p] = qA[p].z; w2[p] = qA[p].w; }
    do_t(3, w0, w1, w2);
  }
}

} // namespace r2d_coded4
