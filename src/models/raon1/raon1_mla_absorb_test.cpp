// raon1_mla_absorb_test.cpp — unit gate for the MLA absorb matvecs
// (gpu::mla_absorb_q / gpu::mla_absorb_out) against the split-K decode
// path (ling3::mla_attn_splitk with the prep q absorption and the reduce
// wv de-absorption), on synthetic tensors at this family's MLA geometry
// (n_head 40, kv 512, kv_a 576, nope 128, head_v 128).
//
// The absorb arm is exactly what the engine runs behind
// SUPERROC_RAON1_MLA_ABSORB=1:
//   q_abs = mla_absorb_q(wk_b transposed, q)
//   lat,1/sum = mla_attn_splitk(..., q_abs_pre, lat_out, inv_out)
//   out = mla_absorb_out(wv_b transposed, lat, 1/sum, gate)
// The split-K arm is mla_attn_splitk with wk_b / wv_b and no precomputed q.
// Every output is accumulated in the same ascending dot order; the two
// kernels' fma contraction is chosen independently by the compiler, so the
// gate is a 1e-9 absolute bound on the residual (one rounding of the
// largest outputs, smaller than the split-K path's own difference vs
// serial 5.9e-9) and the bitwise comparison is printed as a diagnostic.
//
// Also gates the two properties the engine relies on beyond that equality:
//   * the BF16 copy of the weights (taken only when every value is
//     BF16-exact) produces the F32 copy's bits: ABSORB_BF16;
//   * the m-row batched matvec equals m copies of the m=1 matvec:
//     ABSORB_BATCH_M (the verify chunk's "one weight read per call").
//
// n_pos sweeps 2048 / 8192 (the 2K operating point and the 8K gate depth).
// Run on an otherwise idle GPU.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/ling3/kernels/ling3_mla.hpp"
#include "src/models/raon1/raon1_kernels.hpp"
#include "tests/testing/or_inf.hpp"

namespace rk = superroc::models::raon1::gpu;

namespace {

int g_fail = 0;
unsigned g_state = 20261130u;

unsigned Rnd() {
  g_state = g_state * 1664525u + 1013904223u;
  return g_state;
}

float Frnd(float lo, float hi) {
  return lo + (hi - lo) * (static_cast<float>(Rnd() & 0xffffu) / 65535.0f);
}

// The low 16 mantissa bits cleared: a value a BF16 copy stores exactly.
float Bf16Exact(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  bits &= 0xffff0000u;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

std::uint16_t Bf16Bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

#define HIPCK(expr)                                                       \
  do {                                                                    \
    hipError_t e_ = (expr);                                               \
    if (e_ != hipSuccess) {                                               \
      std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_)); \
      std::exit(9);                                                       \
    }                                                                     \
  } while (0)

void* DevAlloc(std::size_t bytes) {
  void* p = nullptr;
  HIPCK(hipMalloc(&p, bytes + 64));
  return p;
}

void DevCopy(void* dst, const void* src, std::size_t bytes) {
  HIPCK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

}  // namespace

int main() {
  std::setbuf(stdout, nullptr);

  // Raon-1 mini MLA geometry: attention.key_length_mla 192 (128 absorbed +
  // 64 raw dims), value 128, kv_lora 512, Never-rotated q/k.
  ::ling3::MlaShape sh;
  sh.n_embd = 2560;
  sh.n_head = 40;
  sh.head_k = 192;
  sh.head_v = 128;
  sh.nope = 128;
  sh.rot = 64;
  sh.kv = 512;
  ::ling3::MlaScalars sc;
  sc.kq_scale = 0.0F;  // 0 => 1/sqrt(192), the decode default

  const int heads = sh.n_head;
  const int kvl = sh.kv;
  const int nope = sh.nope;
  const int head_k = sh.head_k;
  const int head_v = sh.head_v;
  const int q_dim = sh.q_dim();  // 7680
  const int kv_a = sh.kv_a();    // 576
  const int o_dim = sh.o_dim();  // 5120
  const int max_pos = 8192;
  const std::size_t slots =
      static_cast<std::size_t>(::ling3::kMlaSplitkMaxSlices);

  std::printf(
      "ABSORB_SHAPE n_head %d kv %d kv_a %d nope %d head_k %d head_v %d "
      "o_dim %d\n",
      heads, kvl, kv_a, nope, head_k, head_v, o_dim);

  const std::size_t wk_n = static_cast<std::size_t>(heads) * kvl * nope;
  const std::size_t wv_n = static_cast<std::size_t>(heads) * head_v * kvl;
  const std::size_t qabs_n = static_cast<std::size_t>(heads) * kvl;
  const std::size_t lat_n = static_cast<std::size_t>(heads) * kvl;

  std::vector<float> wk(wk_n);
  std::vector<float> wv(wv_n);
  std::vector<float> q(static_cast<std::size_t>(4) * q_dim);
  std::vector<float> gate(static_cast<std::size_t>(4) * heads);
  std::vector<float> gate4(static_cast<std::size_t>(4) * heads);
  std::vector<float> cache(static_cast<std::size_t>(kv_a) * max_pos);
  std::vector<float> latm(static_cast<std::size_t>(4) * lat_n);
  std::vector<float> invm(static_cast<std::size_t>(4) * heads);
  for (float& v : wk) {
    v = Frnd(-0.05F, 0.05F);
  }
  for (float& v : wv) {
    v = Frnd(-0.05F, 0.05F);
  }
  for (float& v : q) {
    v = Frnd(-0.5F, 0.5F);
  }
  for (float& v : gate) {
    v = Frnd(-2.0F, 2.0F);
  }
  for (float& v : gate4) {
    v = Frnd(-2.0F, 2.0F);
  }
  for (float& v : cache) {
    v = Frnd(-0.5F, 0.5F);
  }
  for (float& v : latm) {
    v = Frnd(-0.5F, 0.5F);
  }
  for (float& v : invm) {
    v = Frnd(1.0F, 2.0F);
  }

  // Row-transposed copies, [h][i][r] for wk_b ([h][r][i], r < kv) and
  // [h][j][r] for wv_b ([h][r][j], r < head_v) -- the load-time layout the
  // absorb kernels read. The two r ranges differ (kv 512 vs head_v 128).
  std::vector<float> wkT(wk_n);
  std::vector<float> wvT(wv_n);
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < kvl; ++r) {
      for (int i = 0; i < nope; ++i) {
        wkT[(static_cast<std::size_t>(h) * nope + i) * kvl + r] =
            wk[(static_cast<std::size_t>(h) * kvl + r) * nope + i];
      }
    }
    for (int r = 0; r < head_v; ++r) {
      for (int j = 0; j < kvl; ++j) {
        wvT[(static_cast<std::size_t>(h) * kvl + j) * head_v + r] =
            wv[(static_cast<std::size_t>(h) * head_v + r) * kvl + j];
      }
    }
  }

  // BF16-exact rounded copies, F32 and 16-bit, for the load-path gate.
  std::vector<float> wkx(wk_n);
  std::vector<float> wvx(wv_n);
  for (std::size_t e = 0; e < wk_n; ++e) {
    wkx[e] = Bf16Exact(wk[e]);
  }
  for (std::size_t e = 0; e < wv_n; ++e) {
    wvx[e] = Bf16Exact(wv[e]);
  }
  std::vector<float> wkTx(wk_n);
  std::vector<float> wvTx(wv_n);
  std::vector<std::uint16_t> wkT16(wk_n);
  std::vector<std::uint16_t> wvT16(wv_n);
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < kvl; ++r) {
      for (int i = 0; i < nope; ++i) {
        const std::size_t src =
            (static_cast<std::size_t>(h) * kvl + r) * nope + i;
        const std::size_t dst =
            (static_cast<std::size_t>(h) * nope + i) * kvl + r;
        wkTx[dst] = wkx[src];
        wkT16[dst] = Bf16Bits(wkx[src]);
      }
    }
    for (int r = 0; r < head_v; ++r) {
      for (int j = 0; j < kvl; ++j) {
        const std::size_t src =
            (static_cast<std::size_t>(h) * head_v + r) * kvl + j;
        const std::size_t dst =
            (static_cast<std::size_t>(h) * kvl + j) * head_v + r;
        wvTx[dst] = wvx[src];
        wvT16[dst] = Bf16Bits(wvx[src]);
      }
    }
  }

  void* d_wk = DevAlloc(wk.size() * sizeof(float));
  void* d_wv = DevAlloc(wv.size() * sizeof(float));
  void* d_wkT = DevAlloc(wkT.size() * sizeof(float));
  void* d_wvT = DevAlloc(wvT.size() * sizeof(float));
  void* d_wkTx = DevAlloc(wkTx.size() * sizeof(float));
  void* d_wvTx = DevAlloc(wvTx.size() * sizeof(float));
  void* d_wkT16 = DevAlloc(wkT16.size() * sizeof(std::uint16_t));
  void* d_wvT16 = DevAlloc(wvT16.size() * sizeof(std::uint16_t));
  void* d_q = DevAlloc(q.size() * sizeof(float));
  void* d_gate = DevAlloc(gate.size() * sizeof(float));
  void* d_gate4 = DevAlloc(gate4.size() * sizeof(float));
  void* d_cache = DevAlloc(cache.size() * sizeof(float));
  void* d_latm = DevAlloc(latm.size() * sizeof(float));
  void* d_invm = DevAlloc(invm.size() * sizeof(float));
  DevCopy(d_wk, wk.data(), wk.size() * sizeof(float));
  DevCopy(d_wv, wv.data(), wv.size() * sizeof(float));
  DevCopy(d_wkT, wkT.data(), wkT.size() * sizeof(float));
  DevCopy(d_wvT, wvT.data(), wvT.size() * sizeof(float));
  DevCopy(d_wkTx, wkTx.data(), wkTx.size() * sizeof(float));
  DevCopy(d_wvTx, wvTx.data(), wvTx.size() * sizeof(float));
  DevCopy(d_wkT16, wkT16.data(), wkT16.size() * sizeof(std::uint16_t));
  DevCopy(d_wvT16, wvT16.data(), wvT16.size() * sizeof(std::uint16_t));
  DevCopy(d_q, q.data(), q.size() * sizeof(float));
  DevCopy(d_gate, gate.data(), gate.size() * sizeof(float));
  DevCopy(d_gate4, gate4.data(), gate4.size() * sizeof(float));
  DevCopy(d_cache, cache.data(), cache.size() * sizeof(float));
  DevCopy(d_latm, latm.data(), latm.size() * sizeof(float));
  DevCopy(d_invm, invm.data(), invm.size() * sizeof(float));

  const float* dq = static_cast<const float*>(d_q);

  // The split-K arm: the serial weights, no transposed copies, no q
  // precomputed.
  ::ling3::MlaWeights w_e8;
  w_e8.wk_b = static_cast<const float*>(d_wk);
  w_e8.wv_b = static_cast<const float*>(d_wv);
  w_e8.kv_a_norm = nullptr;
  w_e8.wk_bT = nullptr;
  w_e8.wv_bT = nullptr;

  // The absorb arm: the absorbed matvecs own both weight reads, so the
  // split-K entry never touches a weight tensor.
  ::ling3::MlaWeights w_abs;
  w_abs.wk_b = nullptr;
  w_abs.wv_b = nullptr;
  w_abs.kv_a_norm = nullptr;
  w_abs.wk_bT = nullptr;
  w_abs.wv_bT = nullptr;

  ::ling3::MlaCache ch;
  ch.kv = static_cast<float*>(d_cache);
  ch.s_pos = kv_a;
  ch.s_seq = static_cast<std::int64_t>(kv_a) * max_pos;
  ch.max_pos = max_pos;

  ::ling3::MlaInputs in;
  in.q = ::ling3::make_view(dq, q_dim, 1);
  in.kv_a = ::ling3::make_view(dq, kv_a, 1);
  in.gate = ::ling3::make_view(static_cast<const float*>(d_gate), heads, 1);
  in.n_tokens = 1;
  in.n_seqs = 1;

  void* d_qabs_e8 = DevAlloc(qabs_n * sizeof(float));
  void* d_qabs_abs = DevAlloc(qabs_n * sizeof(float));
  void* d_qabs_bat = DevAlloc(4 * qabs_n * sizeof(float));
  void* d_qabs_row = DevAlloc(4 * qabs_n * sizeof(float));
  void* d_qabs_f = DevAlloc(qabs_n * sizeof(float));
  void* d_qabs_b = DevAlloc(qabs_n * sizeof(float));
  void* d_pm =
      DevAlloc(static_cast<std::size_t>(heads) * slots * sizeof(float));
  void* d_pl =
      DevAlloc(static_cast<std::size_t>(heads) * slots * sizeof(float));
  void* d_pa = DevAlloc(static_cast<std::size_t>(heads) * slots *
                        static_cast<std::size_t>(kvl) * sizeof(float));
  void* d_scores =
      DevAlloc(static_cast<std::size_t>(heads) * max_pos * sizeof(float));
  void* d_e8 = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_abs = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_abs2 = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_lat = DevAlloc(lat_n * sizeof(float));
  void* d_inv = DevAlloc(static_cast<std::size_t>(heads) * sizeof(float));
  void* d_out_f = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_out_b = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_outm = DevAlloc(4 * static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_outm_row =
      DevAlloc(4 * static_cast<std::size_t>(o_dim) * sizeof(float));

  std::vector<float> out_e8(static_cast<std::size_t>(o_dim));
  std::vector<float> out_abs(static_cast<std::size_t>(o_dim));
  std::vector<float> out_abs2(static_cast<std::size_t>(o_dim));
  std::vector<float> qabs_e8(qabs_n);
  std::vector<float> qabs_abs(qabs_n);
  std::vector<float> qabs_f(qabs_n);
  std::vector<float> qabs_b(qabs_n);
  std::vector<float> out_f(static_cast<std::size_t>(o_dim));
  std::vector<float> out_b(static_cast<std::size_t>(o_dim));
  std::vector<float> outm(static_cast<std::size_t>(4) * o_dim);
  std::vector<float> outm_row(static_cast<std::size_t>(4) * o_dim);
  std::vector<float> qabs_bat(4 * qabs_n);
  std::vector<float> qabs_row(4 * qabs_n);

  const ::ling3::View e8_view =
      ::ling3::make_view(static_cast<float*>(d_e8), o_dim, 1);
  const ::ling3::View abs_view =
      ::ling3::make_view(static_cast<float*>(d_abs), o_dim, 1);
  const ::ling3::View abs2_view =
      ::ling3::make_view(static_cast<float*>(d_abs2), o_dim, 1);

  for (const int n_pos : {2048, 8192}) {
    const int slice = ::ling3::mla_splitk_slice_auto(n_pos, 120);
    const int k_slices = (n_pos + slice - 1) / slice;

    // ---- split-K: prep absorbs q from wk_b, reduce de-absorbs through wv_b
    // ----
    HIPCK(hipMemset(d_e8, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    ::ling3::mla_attn_splitk(
        sh, sc, w_e8, ch, n_pos, in, e8_view, static_cast<float*>(d_qabs_e8),
        static_cast<float*>(d_pm), static_cast<float*>(d_pl),
        static_cast<float*>(d_pa), slice, 2, nullptr);
    HIPCK(hipDeviceSynchronize());

    // ---- the absorb arm the engine runs ----
    HIPCK(hipMemset(d_abs, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    rk::mla_absorb_q(d_wkT, 0, dq, static_cast<float*>(d_qabs_abs), heads, nope,
                     kvl, head_k, q_dim, 1, nullptr);
    ::ling3::mla_attn_splitk(
        sh, sc, w_abs, ch, n_pos, in, abs_view, static_cast<float*>(d_qabs_abs),
        static_cast<float*>(d_pm), static_cast<float*>(d_pl),
        static_cast<float*>(d_pa), slice, 2, nullptr, /*wo_qs=*/nullptr,
        /*wo_ds=*/nullptr,
        /*q_abs_pre=*/static_cast<const float*>(d_qabs_abs),
        /*lat_out=*/static_cast<float*>(d_lat),
        /*inv_out=*/static_cast<float*>(d_inv));
    rk::mla_absorb_out(d_wvT, 0, static_cast<const float*>(d_lat),
                       static_cast<const float*>(d_inv),
                       static_cast<const float*>(d_gate),
                       static_cast<float*>(d_abs), heads, head_v, kvl, 1, heads,
                       o_dim, nullptr);
    HIPCK(hipDeviceSynchronize());

    // second identical absorb run, for the determinism line
    HIPCK(
        hipMemset(d_abs2, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    rk::mla_absorb_q(d_wkT, 0, dq, static_cast<float*>(d_qabs_abs), heads, nope,
                     kvl, head_k, q_dim, 1, nullptr);
    ::ling3::mla_attn_splitk(
        sh, sc, w_abs, ch, n_pos, in, abs2_view,
        static_cast<float*>(d_qabs_abs), static_cast<float*>(d_pm),
        static_cast<float*>(d_pl), static_cast<float*>(d_pa), slice, 2, nullptr,
        /*wo_qs=*/nullptr, /*wo_ds=*/nullptr,
        /*q_abs_pre=*/static_cast<const float*>(d_qabs_abs),
        /*lat_out=*/static_cast<float*>(d_lat),
        /*inv_out=*/static_cast<float*>(d_inv));
    rk::mla_absorb_out(d_wvT, 0, static_cast<const float*>(d_lat),
                       static_cast<const float*>(d_inv),
                       static_cast<const float*>(d_gate),
                       static_cast<float*>(d_abs2), heads, head_v, kvl, 1,
                       heads, o_dim, nullptr);
    HIPCK(hipDeviceSynchronize());

    HIPCK(hipMemcpy(out_e8.data(), d_e8,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_abs.data(), d_abs,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_abs2.data(), d_abs2,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(qabs_e8.data(), d_qabs_e8, qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(qabs_abs.data(), d_qabs_abs, qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));

    // Host de-absorption of the published latent: wv_b's ascending j, the
    // gate and 1/sum exactly as the reduce's epilogue. If this matches the
    // absorb arm's out but not the split-K arm's, the latent publication is at
    // fault; if it matches the split-K arm's, the absorb_out kernel is.
    std::vector<float> lat_h(lat_n);
    std::vector<float> inv_h(static_cast<std::size_t>(heads));
    HIPCK(hipMemcpy(lat_h.data(), d_lat, lat_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(inv_h.data(), d_inv,
                    static_cast<std::size_t>(heads) * sizeof(float),
                    hipMemcpyDeviceToHost));
    std::vector<float> out_host(static_cast<std::size_t>(o_dim));
    for (int h = 0; h < heads; ++h) {
      const float g = 1.0F / (1.0F + std::exp(-gate[h]));
      for (int r = 0; r < head_v; ++r) {
        float a = 0.0F;
        for (int j = 0; j < kvl; ++j) {
          a += wv[(static_cast<std::size_t>(h) * head_v + r) * kvl + j] *
               lat_h[static_cast<std::size_t>(h) * kvl + j];
        }
        out_host[static_cast<std::size_t>(h) * head_v + r] = g * (a * inv_h[h]);
      }
    }
    double host_vs_abs = 0.0;
    double host_vs_e8 = 0.0;
    for (int i = 0; i < o_dim; ++i) {
      // A NaN difference must fail the gate, not read as zero.
      host_vs_abs = std::max(
          host_vs_abs, superroc::test::OrInf(std::fabs(
                           static_cast<double>(out_host[i]) - out_abs[i])));
      // A NaN difference must fail the gate, not read as zero.
      host_vs_e8 = std::max(host_vs_e8,
                            superroc::test::OrInf(std::fabs(
                                static_cast<double>(out_host[i]) - out_e8[i])));
    }
    std::printf(
        "ABSORB_LAT_HOST n_pos %d host_vs_absorb %.9e host_vs_e8 %.9e "
        "lat0 %.9e inv0 %.9e out_abs0 %.9e out_e8_0 %.9e\n",
        n_pos, host_vs_abs, host_vs_e8, lat_h[0], inv_h[0], out_abs[0],
        out_e8[0]);
    std::fflush(stdout);

    double max_abs = 0.0;
    double ref_max = 0.0;
    int n_diff = 0;
    int argmax = -1;
    for (int i = 0; i < o_dim; ++i) {
      const double d = std::fabs(static_cast<double>(out_abs[i]) -
                                 static_cast<double>(out_e8[i]));
      // A NaN difference must fail the gate, not read as zero.
      if (superroc::test::OrInf(d) > max_abs) {
        max_abs = superroc::test::OrInf(d);
        argmax = i;
      }
      if (d > 1e-6) {
        ++n_diff;
      }
      ref_max = std::max(ref_max, std::fabs(static_cast<double>(out_e8[i])));
    }
    std::printf(
        "ABSORB_DIFFSTAT n_pos %d n_diff %d of %d argmax %d (h %d r %d) "
        "abs %.9e e8 %.9e host %.9e\n",
        n_pos, n_diff, o_dim, argmax, argmax >= 0 ? argmax / head_v : -1,
        argmax >= 0 ? argmax % head_v : -1, argmax >= 0 ? out_abs[argmax] : 0.0,
        argmax >= 0 ? out_e8[argmax] : 0.0,
        argmax >= 0 ? out_host[argmax] : 0.0);
    std::fflush(stdout);
    const double max_rel = ref_max > 0.0 ? max_abs / ref_max : 0.0;
    const bool out_identical = std::memcmp(out_abs.data(), out_e8.data(),
                                           out_abs.size() * sizeof(float)) == 0;
    const bool qabs_identical =
        std::memcmp(qabs_abs.data(), qabs_e8.data(),
                    qabs_abs.size() * sizeof(float)) == 0;
    const bool det_identical = std::memcmp(out_abs.data(), out_abs2.data(),
                                           out_abs.size() * sizeof(float)) == 0;
    std::printf(
        "ABSORB_VS_SPLITK n_pos %d slice %d k_slices %d max_abs %.9e "
        "max_rel %.9e ref_max %.9e out_identical %s qabs_identical %s\n",
        n_pos, slice, k_slices, max_abs, max_rel, ref_max,
        out_identical ? "yes" : "no", qabs_identical ? "yes" : "no");
    std::printf("ABSORB_DETERMINISM n_pos %d identical %s\n", n_pos,
                det_identical ? "yes" : "no");
    // out_identical is reported, not gated: the dot orders agree but the two
    // kernels' fma contraction need not (see the header).
    if (!qabs_identical || !det_identical || max_abs > 1e-9) {
      ++g_fail;
    }
    std::fflush(stdout);

    // ---- BF16 load path: the 16-bit copy's bits equal the F32 copy's ----
    HIPCK(hipMemset(d_qabs_f, 0, qabs_n * sizeof(float)));
    HIPCK(hipMemset(d_qabs_b, 0, qabs_n * sizeof(float)));
    rk::mla_absorb_q(d_wkTx, 0, dq, static_cast<float*>(d_qabs_f), heads, nope,
                     kvl, head_k, q_dim, 1, nullptr);
    rk::mla_absorb_q(d_wkT16, 1, dq, static_cast<float*>(d_qabs_b), heads, nope,
                     kvl, head_k, q_dim, 1, nullptr);
    HIPCK(
        hipMemset(d_out_f, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    HIPCK(
        hipMemset(d_out_b, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    rk::mla_absorb_out(d_wvTx, 0, static_cast<const float*>(d_lat),
                       static_cast<const float*>(d_inv),
                       static_cast<const float*>(d_gate),
                       static_cast<float*>(d_out_f), heads, head_v, kvl, 1,
                       heads, o_dim, nullptr);
    rk::mla_absorb_out(d_wvT16, 1, static_cast<const float*>(d_lat),
                       static_cast<const float*>(d_inv),
                       static_cast<const float*>(d_gate),
                       static_cast<float*>(d_out_b), heads, head_v, kvl, 1,
                       heads, o_dim, nullptr);
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipMemcpy(qabs_f.data(), d_qabs_f, qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(qabs_b.data(), d_qabs_b, qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_f.data(), d_out_f,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_b.data(), d_out_b,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    const bool bf16_q = std::memcmp(qabs_f.data(), qabs_b.data(),
                                    qabs_f.size() * sizeof(float)) == 0;
    const bool bf16_o = std::memcmp(out_f.data(), out_b.data(),
                                    out_f.size() * sizeof(float)) == 0;
    std::printf("ABSORB_BF16 n_pos %d q_abs_identical %s out_identical %s\n",
                n_pos, bf16_q ? "yes" : "no", bf16_o ? "yes" : "no");
    if (!bf16_q || !bf16_o) {
      ++g_fail;
    }
    std::fflush(stdout);
  }

  // ---- the absorb_out kv unroll (loads in flight) keeps every byte ----
  for (const int m : {1, 2, 4}) {
    const std::size_t on = static_cast<std::size_t>(m) * o_dim;
    std::vector<float> ref(on);
    for (const int unroll : {4, 8, 16}) {
      HIPCK(hipMemset(d_outm, 0, on * sizeof(float)));
      HIPCK(hipMemset(d_outm_row, 0, on * sizeof(float)));
      rk::mla_absorb_out(d_wvT, 0, static_cast<const float*>(d_latm),
                         static_cast<const float*>(d_invm),
                         static_cast<const float*>(d_gate4),
                         static_cast<float*>(d_outm), heads, head_v, kvl, m,
                         heads, o_dim, nullptr, /*unroll=*/1);
      rk::mla_absorb_out(d_wvT, 0, static_cast<const float*>(d_latm),
                         static_cast<const float*>(d_invm),
                         static_cast<const float*>(d_gate4),
                         static_cast<float*>(d_outm_row), heads, head_v, kvl, m,
                         heads, o_dim, nullptr, unroll);
      HIPCK(hipDeviceSynchronize());
      HIPCK(hipMemcpy(ref.data(), d_outm, on * sizeof(float),
                      hipMemcpyDeviceToHost));
      HIPCK(hipMemcpy(outm_row.data(), d_outm_row, on * sizeof(float),
                      hipMemcpyDeviceToHost));
      const bool same =
          std::memcmp(ref.data(), outm_row.data(), on * sizeof(float)) == 0;
      std::printf(
          "ABSORB_OUT_UNROLL m %d unroll %d identical %s of %zu floats\n", m,
          unroll, same ? "yes" : "no", on);
      if (!same) {
        ++g_fail;
      }
    }
    // The BF16 copy's unroll 1 vs 8 must match as well.
    HIPCK(hipMemset(d_outm, 0, on * sizeof(float)));
    HIPCK(hipMemset(d_outm_row, 0, on * sizeof(float)));
    rk::mla_absorb_out(d_wvT16, 1, static_cast<const float*>(d_latm),
                       static_cast<const float*>(d_invm),
                       static_cast<const float*>(d_gate4),
                       static_cast<float*>(d_outm), heads, head_v, kvl, m,
                       heads, o_dim, nullptr, /*unroll=*/1);
    rk::mla_absorb_out(d_wvT16, 1, static_cast<const float*>(d_latm),
                       static_cast<const float*>(d_invm),
                       static_cast<const float*>(d_gate4),
                       static_cast<float*>(d_outm_row), heads, head_v, kvl, m,
                       heads, o_dim, nullptr, /*unroll=*/8);
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipMemcpy(ref.data(), d_outm, on * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(outm_row.data(), d_outm_row, on * sizeof(float),
                    hipMemcpyDeviceToHost));
    const bool same16 =
        std::memcmp(ref.data(), outm_row.data(), on * sizeof(float)) == 0;
    std::printf("ABSORB_OUT_UNROLL m %d bf16 unroll 1 vs 8 identical %s\n", m,
                same16 ? "yes" : "no");
    if (!same16) {
      ++g_fail;
    }
  }
  std::fflush(stdout);

  // ---- m-row batching: the m-row matvec equals m copies of the m=1 one ----
  for (const int m : {2, 4}) {
    rk::mla_absorb_q(d_wkT, 0, dq, static_cast<float*>(d_qabs_bat), heads, nope,
                     kvl, head_k, q_dim, m, nullptr);
    for (int row = 0; row < m; ++row) {
      rk::mla_absorb_q(d_wkT, 0, dq + static_cast<std::size_t>(row) * q_dim,
                       static_cast<float*>(d_qabs_row) +
                           static_cast<std::size_t>(row) * qabs_n,
                       heads, nope, kvl, head_k, q_dim, 1, nullptr);
    }
    rk::mla_absorb_out(d_wvT, 0, static_cast<const float*>(d_latm),
                       static_cast<const float*>(d_invm),
                       static_cast<const float*>(d_gate4),
                       static_cast<float*>(d_outm), heads, head_v, kvl, m,
                       heads, o_dim, nullptr);
    for (int row = 0; row < m; ++row) {
      rk::mla_absorb_out(d_wvT, 0,
                         static_cast<const float*>(d_latm) +
                             static_cast<std::size_t>(row) * lat_n,
                         static_cast<const float*>(d_invm) +
                             static_cast<std::size_t>(row) * heads,
                         static_cast<const float*>(d_gate4) +
                             static_cast<std::size_t>(row) * heads,
                         static_cast<float*>(d_outm_row) +
                             static_cast<std::size_t>(row) * o_dim,
                         heads, head_v, kvl, 1, heads, o_dim, nullptr);
    }
    HIPCK(hipDeviceSynchronize());
    HIPCK(hipMemcpy(qabs_bat.data(), d_qabs_bat,
                    static_cast<std::size_t>(m) * qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(qabs_row.data(), d_qabs_row,
                    static_cast<std::size_t>(m) * qabs_n * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(outm.data(), d_outm,
                    static_cast<std::size_t>(m) * o_dim * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(outm_row.data(), d_outm_row,
                    static_cast<std::size_t>(m) * o_dim * sizeof(float),
                    hipMemcpyDeviceToHost));
    const bool q_ok =
        std::memcmp(qabs_bat.data(), qabs_row.data(),
                    static_cast<std::size_t>(m) * qabs_n * sizeof(float)) == 0;
    const bool o_ok =
        std::memcmp(outm.data(), outm_row.data(),
                    static_cast<std::size_t>(m) * o_dim * sizeof(float)) == 0;
    std::printf("ABSORB_BATCH_M m %d q_abs_identical %s out_identical %s\n", m,
                q_ok ? "yes" : "no", o_ok ? "yes" : "no");
    if (!q_ok || !o_ok) {
      ++g_fail;
    }
    std::fflush(stdout);
  }

  HIPCK(hipFree(d_wk));
  HIPCK(hipFree(d_wv));
  HIPCK(hipFree(d_wkT));
  HIPCK(hipFree(d_wvT));
  HIPCK(hipFree(d_wkTx));
  HIPCK(hipFree(d_wvTx));
  HIPCK(hipFree(d_wkT16));
  HIPCK(hipFree(d_wvT16));
  HIPCK(hipFree(d_q));
  HIPCK(hipFree(d_gate));
  HIPCK(hipFree(d_gate4));
  HIPCK(hipFree(d_cache));
  HIPCK(hipFree(d_latm));
  HIPCK(hipFree(d_invm));
  HIPCK(hipFree(d_qabs_e8));
  HIPCK(hipFree(d_qabs_abs));
  HIPCK(hipFree(d_qabs_bat));
  HIPCK(hipFree(d_qabs_row));
  HIPCK(hipFree(d_qabs_f));
  HIPCK(hipFree(d_qabs_b));
  HIPCK(hipFree(d_pm));
  HIPCK(hipFree(d_pl));
  HIPCK(hipFree(d_pa));
  HIPCK(hipFree(d_scores));
  HIPCK(hipFree(d_e8));
  HIPCK(hipFree(d_abs));
  HIPCK(hipFree(d_abs2));
  HIPCK(hipFree(d_lat));
  HIPCK(hipFree(d_inv));
  HIPCK(hipFree(d_out_f));
  HIPCK(hipFree(d_out_b));
  HIPCK(hipFree(d_outm));
  HIPCK(hipFree(d_outm_row));
  std::printf("ABSORB_ALL %s\n", g_fail == 0 ? "yes" : "no");
  return g_fail == 0 ? 0 : 1;
}
