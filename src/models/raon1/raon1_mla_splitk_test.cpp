// raon1_mla_splitk_test.cpp — unit gate for the split-K decode attention
// (ling3::mla_attn_splitk) against the serial mla_attn at this family's MLA
// geometry (n_head 40, kv 512, kv_a 576), on synthetic tensors.
//
// n_pos sweeps 64 / 2048 / 8192 / 30000: the short-context case, the 2K
// operating point, a 64-multiple slice boundary and the largest context the
// partial slots cover (192 slices x 1024). The cache / weights / q are the
// same buffers for both arms, so only the attention geometry differs.
//
// Prints one line per depth (the numbers the gate quotes):
//   SPLITK_VS_SERIAL n_pos <n> slice <s> k_slices <k> max_abs <..> max_rel <..>
//   ref_max <..>
// and a determinism line (the split-K arm run twice, byte-compared):
//   SPLITK_DETERMINISM n_pos <n> identical <yes|no>
// Run on an otherwise idle GPU.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/ling3/kernels/ling3_mla.hpp"
#include "tests/testing/or_inf.hpp"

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

}  // namespace

int main() {
  std::setbuf(stdout, nullptr);

  // Raon-1 mini MLA geometry (the file's attention.key_length_mla 192 =
  // 128 absorbed + 64 raw dims, value 128, kv_lora 512, Never-rotated q/k).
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

  const int q_dim = sh.q_dim();  // 7680
  const int kv_a = sh.kv_a();    // 576
  const int o_dim = sh.o_dim();  // 5120
  const int max_pos = 30000;
  const std::size_t slots =
      static_cast<std::size_t>(::ling3::kMlaSplitkMaxSlices);

  std::printf("SPLITK_SHAPE n_head %d kv %d kv_a %d head_k %d head_v %d\n",
              sh.n_head, sh.kv, kv_a, sh.head_k, sh.head_v);

  // Synthetic tensors at those shapes; values small enough that no softmax
  // row can overflow on any depth.
  std::vector<float> wk(static_cast<std::size_t>(sh.n_head) * sh.kv * sh.nope);
  std::vector<float> wv(static_cast<std::size_t>(sh.n_head) * sh.head_v *
                        sh.kv);
  std::vector<float> q(static_cast<std::size_t>(q_dim));
  std::vector<float> gate(static_cast<std::size_t>(sh.n_head));
  std::vector<float> cache(static_cast<std::size_t>(kv_a) * max_pos);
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
  for (float& v : cache) {
    v = Frnd(-0.5F, 0.5F);
  }

  void* d_wk = DevAlloc(wk.size() * sizeof(float));
  void* d_wv = DevAlloc(wv.size() * sizeof(float));
  void* d_q = DevAlloc(q.size() * sizeof(float));
  void* d_gate = DevAlloc(gate.size() * sizeof(float));
  void* d_cache = DevAlloc(cache.size() * sizeof(float));
  HIPCK(hipMemcpy(d_wk, wk.data(), wk.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(d_wv, wv.data(), wv.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(d_q, q.data(), q.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(d_cache, cache.data(), cache.size() * sizeof(float),
                  hipMemcpyHostToDevice));

  // The engine's decode arm leaves the transposed copies unset.
  ::ling3::MlaWeights w;
  w.wk_b = static_cast<const float*>(d_wk);
  w.wv_b = static_cast<const float*>(d_wv);
  w.kv_a_norm = nullptr;  // unused by mla_attn / mla_attn_splitk
  w.wk_bT = nullptr;
  w.wv_bT = nullptr;

  ::ling3::MlaCache ch;
  ch.kv = static_cast<float*>(d_cache);
  ch.s_pos = kv_a;
  ch.s_seq = static_cast<std::int64_t>(kv_a) * max_pos;
  ch.max_pos = max_pos;

  ::ling3::MlaInputs in;
  in.q = ::ling3::make_view(static_cast<const float*>(d_q), q_dim, 1);
  in.kv_a = ::ling3::make_view(static_cast<const float*>(d_q), kv_a, 1);
  in.gate = ::ling3::make_view(static_cast<const float*>(d_gate), sh.n_head, 1);
  in.n_tokens = 1;
  in.n_seqs = 1;

  void* d_qabs =
      DevAlloc(static_cast<std::size_t>(sh.n_head) * sh.kv * sizeof(float));
  void* d_pm =
      DevAlloc(static_cast<std::size_t>(sh.n_head) * slots * sizeof(float));
  void* d_pl =
      DevAlloc(static_cast<std::size_t>(sh.n_head) * slots * sizeof(float));
  void* d_pa = DevAlloc(static_cast<std::size_t>(sh.n_head) * slots *
                        static_cast<std::size_t>(sh.kv) * sizeof(float));
  void* d_scores =
      DevAlloc(static_cast<std::size_t>(sh.n_head) * max_pos * sizeof(float));
  void* d_serial = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_split = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));
  void* d_split2 = DevAlloc(static_cast<std::size_t>(o_dim) * sizeof(float));

  std::vector<float> out_serial(static_cast<std::size_t>(o_dim));
  std::vector<float> out_split(static_cast<std::size_t>(o_dim));
  std::vector<float> out_split2(static_cast<std::size_t>(o_dim));

  const ::ling3::View serial_view =
      ::ling3::make_view(static_cast<float*>(d_serial), o_dim, 1);
  const ::ling3::View split_view =
      ::ling3::make_view(static_cast<float*>(d_split), o_dim, 1);
  const ::ling3::View split2_view =
      ::ling3::make_view(static_cast<float*>(d_split2), o_dim, 1);

  for (const int n_pos : {64, 2048, 8192, 30000}) {
    const int slice = ::ling3::mla_splitk_slice_auto(n_pos, 120);
    const int k_slices = (n_pos + slice - 1) / slice;
    HIPCK(hipMemset(d_serial, 0,
                    static_cast<std::size_t>(o_dim) * sizeof(float)));
    HIPCK(
        hipMemset(d_split, 0, static_cast<std::size_t>(o_dim) * sizeof(float)));
    HIPCK(hipMemset(d_split2, 0,
                    static_cast<std::size_t>(o_dim) * sizeof(float)));

    ::ling3::mla_attn(sh, sc, w, ch, n_pos, in, serial_view,
                      static_cast<float*>(d_scores), nullptr);
    HIPCK(hipDeviceSynchronize());
    ::ling3::mla_attn_splitk(
        sh, sc, w, ch, n_pos, in, split_view, static_cast<float*>(d_qabs),
        static_cast<float*>(d_pm), static_cast<float*>(d_pl),
        static_cast<float*>(d_pa), slice, 2, nullptr);
    HIPCK(hipDeviceSynchronize());
    ::ling3::mla_attn_splitk(
        sh, sc, w, ch, n_pos, in, split2_view, static_cast<float*>(d_qabs),
        static_cast<float*>(d_pm), static_cast<float*>(d_pl),
        static_cast<float*>(d_pa), slice, 2, nullptr);
    HIPCK(hipDeviceSynchronize());

    HIPCK(hipMemcpy(out_serial.data(), d_serial,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_split.data(), d_split,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));
    HIPCK(hipMemcpy(out_split2.data(), d_split2,
                    static_cast<std::size_t>(o_dim) * sizeof(float),
                    hipMemcpyDeviceToHost));

    double max_abs = 0.0;
    double ref_max = 0.0;
    for (int i = 0; i < o_dim; ++i) {
      const double d = std::fabs(static_cast<double>(out_split[i]) -
                                 static_cast<double>(out_serial[i]));
      // A NaN difference must fail the gate, not read as zero.
      max_abs = std::max(max_abs, superroc::test::OrInf(d));
      ref_max =
          std::max(ref_max, std::fabs(static_cast<double>(out_serial[i])));
    }
    const double max_rel = ref_max > 0.0 ? max_abs / ref_max : 0.0;
    const bool close = max_rel <= 1e-4;
    if (!close) {
      ++g_fail;
    }
    const bool identical = std::memcmp(out_split.data(), out_split2.data(),
                                       out_split.size() * sizeof(float)) == 0;
    std::printf(
        "SPLITK_VS_SERIAL n_pos %d slice %d k_slices %d max_abs %.9e "
        "max_rel %.9e ref_max %.9e %s\n",
        n_pos, slice, k_slices, max_abs, max_rel, ref_max,
        close ? "PASS" : "FAIL");
    std::printf("SPLITK_DETERMINISM n_pos %d identical %s\n", n_pos,
                identical ? "yes" : "no");
    if (!identical) {
      ++g_fail;
    }
    std::fflush(stdout);
  }

  HIPCK(hipFree(d_wk));
  HIPCK(hipFree(d_wv));
  HIPCK(hipFree(d_q));
  HIPCK(hipFree(d_gate));
  HIPCK(hipFree(d_cache));
  HIPCK(hipFree(d_qabs));
  HIPCK(hipFree(d_pm));
  HIPCK(hipFree(d_pl));
  HIPCK(hipFree(d_pa));
  HIPCK(hipFree(d_scores));
  HIPCK(hipFree(d_serial));
  HIPCK(hipFree(d_split));
  HIPCK(hipFree(d_split2));
  std::printf("SPLITK_DETERMINISM_ALL %s\n", g_fail == 0 ? "yes" : "no");
  return g_fail == 0 ? 0 : 1;
}
