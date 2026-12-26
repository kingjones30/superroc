// Flint MoE layer launches merged without changing a bit:
// - SUPERROC_FLINT_FFN_HEAD: LaunchFlintFfnHead must write the same logits,
//   ids, weights and shared-expert activations as LaunchFlintFusedRouterF16
//   followed by LaunchFusedSwiGLUGEMV on Q8_0 gate/up matrices.
// - SUPERROC_FLINT_FFN_TAIL: superroc_fp4_expert_ffn_dev_xq_side must write
//   the same routed output as superroc_fp4_expert_ffn_dev_xq and the same side
//   output as LaunchGEMV on the Q8_0 side matrix, report side_done = 1 on the
//   pairs16 down path and side_done = 0 (side untouched) elsewhere.
// - SUPERROC_FLINT_MOE_FOLD: the same entry with fold_hq = 1 (with and
//   without a side, called twice so the group counters must reset) must
//   write the same routed output.
// - SUPERROC_FLINT_OPROJ_NORM: LaunchFlintOprojNormQ8 must write the same
//   projection, hidden, normed output and Q8_1 codes/scales as LaunchGEMV on
//   the Q8_0 matrix followed by LaunchLfm2AddRMSNormQ8.
// Shapes: Flint 1.1's (2048 hidden, 256 experts, 8 used, 512 expert rows)
// with several shared-expert widths, plus small odd ones. Exit 0 pass,
// 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::cerr << "FAIL flint_ffn_fuse_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr std::size_t kQ8Bytes = 34;  // fp16 scale + 32 int8

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

std::mt19937& Rng() {
  static std::mt19937 rng(20261206);
  return rng;
}

std::vector<float> Normal(std::size_t n, float scale) {
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (float& f : v) {
    f = dist(Rng());
  }
  return v;
}

std::vector<unsigned char> Q8Matrix(std::size_t rows, std::size_t k) {
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::vector<unsigned char> h(rows * (k / 32) * kQ8Bytes);
  for (std::size_t b = 0; b < rows * (k / 32); ++b) {
    unsigned char* blk = h.data() + b * kQ8Bytes;
    const __half d = __float2half(0.002F + 0.004F * std::fabs(dist(Rng())));
    std::memcpy(blk, &d, 2);
    for (int j = 0; j < 32; ++j) {
      blk[2 + j] =
          static_cast<unsigned char>(static_cast<std::int8_t>(qdist(Rng())));
    }
  }
  return h;
}

// ROCmFP4 rows: random code nibbles, scale bytes in a finite range.
std::vector<unsigned char> Fp4Matrix(int qtype, std::size_t rows, int k) {
  const int tsz = superroc_fp4_type_size(qtype);
  const std::size_t nb = static_cast<std::size_t>(k) / 32U;
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> sdist(0x30, 0x40);
  std::vector<unsigned char> h(rows * nb * static_cast<std::size_t>(tsz));
  for (std::size_t b = 0; b < rows * nb; ++b) {
    unsigned char* blk = h.data() + b * static_cast<std::size_t>(tsz);
    for (int j = 0; j < 16; ++j) {
      blk[j] = static_cast<unsigned char>(bdist(Rng()));
    }
    for (int j = 16; j < tsz; ++j) {
      blk[j] = static_cast<unsigned char>(sdist(Rng()));
    }
  }
  return h;
}

template<typename T>
T* Upload(const std::vector<T>& h) {
  T* d = nullptr;
  if (!HipOk(hipMalloc(&d, h.size() * sizeof(T) + 16), "malloc") ||
      !HipOk(
          hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
          "upload")) {
    return nullptr;
  }
  return d;
}

template<typename T>
T* Filled(std::size_t n) {
  T* d = nullptr;
  if (!HipOk(hipMalloc(&d, n * sizeof(T) + 16), "malloc") ||
      !HipOk(hipMemset(d, 0xFF, n * sizeof(T) + 16), "fill")) {
    return nullptr;
  }
  return d;
}

template<typename T>
std::size_t Differ(const T* a, const T* b, std::size_t n) {
  std::vector<T> ha(n);
  std::vector<T> hb(n);
  if (!HipOk(hipMemcpy(ha.data(), a, n * sizeof(T), hipMemcpyDeviceToHost),
             "read a") ||
      !HipOk(hipMemcpy(hb.data(), b, n * sizeof(T), hipMemcpyDeviceToHost),
             "read b")) {
    return n + 1;
  }
  std::size_t diff = 0;
  for (std::size_t i = 0; i < n; ++i) {
    diff += std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0 ? 1U : 0U;
  }
  return diff;
}

struct HeadShape {
  std::uint32_t k;
  std::uint32_t n_expert;
  std::uint32_t n_used;
  std::size_t shexp_ff;
};

int CheckHead(const HeadShape& sh) {
  using superroc::core::GgmlType;
  const std::vector<float> h_x = Normal(sh.k, 1.0F);
  std::vector<__half> h_g(static_cast<std::size_t>(sh.n_expert) * sh.k);
  {
    const std::vector<float> g = Normal(h_g.size(), 0.05F);
    for (std::size_t i = 0; i < g.size(); ++i) {
      h_g[i] = __float2half(g[i]);
    }
  }
  const std::vector<float> h_bias = Normal(sh.n_expert, 0.01F);
  float* d_x = Upload(h_x);
  __half* d_g = Upload(h_g);
  float* d_bias = Upload(h_bias);
  unsigned char* d_wg = Upload(Q8Matrix(sh.shexp_ff, sh.k));
  unsigned char* d_wu = Upload(Q8Matrix(sh.shexp_ff, sh.k));
  float* r_logits = Filled<float>(sh.n_expert);
  int* r_ids = Filled<int>(sh.n_used);
  float* r_w = Filled<float>(sh.n_used);
  float* r_act = Filled<float>(sh.shexp_ff);
  float* n_logits = Filled<float>(sh.n_expert);
  int* n_ids = Filled<int>(sh.n_used);
  float* n_w = Filled<float>(sh.n_used);
  float* n_act = Filled<float>(sh.shexp_ff);
  if (d_x == nullptr || d_g == nullptr || d_bias == nullptr ||
      d_wg == nullptr || d_wu == nullptr || r_logits == nullptr ||
      r_ids == nullptr || r_w == nullptr || r_act == nullptr ||
      n_logits == nullptr || n_ids == nullptr || n_w == nullptr ||
      n_act == nullptr) {
    return 1;
  }
  // Reference: the two launches of today's decode step.
  if (!superroc::hip::LaunchFlintFusedRouterF16(d_x, d_g, d_bias, sh.k,
                                                sh.n_expert, sh.n_used,
                                                r_logits, r_ids, r_w, nullptr)
           .ok) {
    std::cout << "FAIL reference router refused\n";
    return 1;
  }
  superroc::hip::LaunchFusedSwiGLUGEMV(d_wg, GgmlType::kQ8_0, d_wu,
                                       GgmlType::kQ8_0, d_x, r_act, sh.shexp_ff,
                                       sh.k, nullptr);
  // Merged launch, twice (the in-kernel counter must reset for the next use).
  for (int rep = 0; rep < 2; ++rep) {
    if (!superroc::hip::LaunchFlintFfnHead(
             d_x, d_g, d_bias, sh.k, sh.n_expert, sh.n_used, n_logits, n_ids,
             n_w, d_wg, d_wu, n_act, sh.shexp_ff, nullptr)
             .ok) {
      std::cout << "FAIL head refused k=" << sh.k << "\n";
      return 1;
    }
  }
  if (!HipOk(hipDeviceSynchronize(), "sync")) {
    return 1;
  }
  const std::size_t dl = Differ(r_logits, n_logits, sh.n_expert);
  const std::size_t di = Differ(r_ids, n_ids, sh.n_used);
  const std::size_t dw = Differ(r_w, n_w, sh.n_used);
  const std::size_t da = Differ(r_act, n_act, sh.shexp_ff);
  const bool pass = dl == 0 && di == 0 && dw == 0 && da == 0;
  std::cout << (pass ? "PASS" : "FAIL") << " head k=" << sh.k
            << " n_expert=" << sh.n_expert << " n_used=" << sh.n_used
            << " shexp_ff=" << sh.shexp_ff << " logits_diff=" << dl
            << " ids_diff=" << di << " weights_diff=" << dw
            << " act_diff=" << da << "\n";
  // Refusals: odd shared width, k not a multiple of 32.
  const bool refused =
      !superroc::hip::LaunchFlintFfnHead(d_x, d_g, d_bias, sh.k, sh.n_expert,
                                         sh.n_used, n_logits, n_ids, n_w, d_wg,
                                         d_wu, n_act, sh.shexp_ff + 1U, nullptr)
           .ok &&
      !superroc::hip::LaunchFlintFfnHead(
           d_x, d_g, d_bias, sh.k + 8U, sh.n_expert, sh.n_used, n_logits, n_ids,
           n_w, d_wg, d_wu, n_act, sh.shexp_ff, nullptr)
           .ok;
  std::cout << (refused ? "PASS" : "FAIL") << " head refusals k=" << sh.k
            << "\n";
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_g),
                  static_cast<void*>(d_bias), static_cast<void*>(d_wg),
                  static_cast<void*>(d_wu), static_cast<void*>(r_logits),
                  static_cast<void*>(r_ids), static_cast<void*>(r_w),
                  static_cast<void*>(r_act), static_cast<void*>(n_logits),
                  static_cast<void*>(n_ids), static_cast<void*>(n_w),
                  static_cast<void*>(n_act)}) {
    (void)hipFree(p);
  }
  return pass && refused ? 0 : 1;
}

struct TailShape {
  int fold;
  int qtype;
  int k;     // hidden: expert input / down output width, side rows
  int n_ff;  // expert rows
  int n_expert;
  int n_used;
  int side_m;
  int side_k;
  bool expect_side;
};

int CheckTail(const TailShape& sh) {
  using superroc::core::GgmlType;
  const std::size_t rows_gu =
      static_cast<std::size_t>(sh.n_expert) * static_cast<std::size_t>(sh.n_ff);
  const std::size_t rows_dn =
      static_cast<std::size_t>(sh.n_expert) * static_cast<std::size_t>(sh.k);
  unsigned char* d_gate = Upload(Fp4Matrix(sh.qtype, rows_gu, sh.k));
  unsigned char* d_up = Upload(Fp4Matrix(sh.qtype, rows_gu, sh.k));
  unsigned char* d_down = Upload(Fp4Matrix(sh.qtype, rows_dn, sh.n_ff));
  const std::vector<float> h_x = Normal(static_cast<std::size_t>(sh.k), 1.0F);
  float* d_x = Upload(h_x);
  std::vector<int> h_ids(static_cast<std::size_t>(sh.n_used));
  std::vector<float> h_wt(static_cast<std::size_t>(sh.n_used));
  for (int s = 0; s < sh.n_used; ++s) {
    h_ids[s] = (s * 5 + 3) % sh.n_expert;
    h_wt[s] = 0.05F + 0.1F * static_cast<float>(s);
  }
  int* d_ids = Upload(h_ids);
  float* d_wt = Upload(h_wt);
  unsigned char* d_sa = Upload(Q8Matrix(sh.side_m, sh.side_k));
  float* d_sx = Upload(Normal(static_cast<std::size_t>(sh.side_k), 1.0F));
  float* r_y = Filled<float>(sh.k);
  float* n_y = Filled<float>(sh.k);
  float* r_sy = Filled<float>(sh.side_m);
  float* n_sy = Filled<float>(sh.side_m);
  float* u_sy = Filled<float>(sh.side_m);  // stays 0xFF when not run
  if (d_gate == nullptr || d_up == nullptr || d_down == nullptr ||
      d_x == nullptr || d_ids == nullptr || d_wt == nullptr ||
      d_sa == nullptr || d_sx == nullptr || r_y == nullptr || n_y == nullptr ||
      r_sy == nullptr || n_sy == nullptr || u_sy == nullptr) {
    return 1;
  }
  // Reference: quantise x into FFN_X, routed experts, then the side GEMV.
  if (superroc_fp4_quant_q8(d_x, sh.k, SUPERROC_FP4_Q8_SLOT_FFN_X, nullptr) !=
          SUPERROC_FP4_OK ||
      superroc_fp4_expert_ffn_dev_xq(
          sh.qtype, d_gate, d_up, d_down, d_x, d_ids, d_wt, sh.n_used,
          sh.n_expert, sh.k, sh.n_ff, 0.0F, r_y, nullptr) != SUPERROC_FP4_OK) {
    std::cout << "FAIL reference experts qtype=" << sh.qtype << "\n";
    return 1;
  }
  superroc::hip::LaunchGEMV(d_sa, GgmlType::kQ8_0, d_sx, r_sy,
                            static_cast<std::size_t>(sh.side_m),
                            static_cast<std::size_t>(sh.side_k), nullptr);
  const superroc_fp4_q8_0_side side{d_sa, d_sx, n_sy, sh.side_m, sh.side_k};
  int side_done = -1;
  if (superroc_fp4_quant_q8(d_x, sh.k, SUPERROC_FP4_Q8_SLOT_FFN_X, nullptr) !=
          SUPERROC_FP4_OK ||
      superroc_fp4_expert_ffn_dev_xq_side(
          sh.qtype, d_gate, d_up, d_down, d_x, d_ids, d_wt, sh.n_used,
          sh.n_expert, sh.k, sh.n_ff, 0.0F, n_y, &side, &side_done, sh.fold,
          nullptr) != SUPERROC_FP4_OK) {
    std::cout << "FAIL side entry qtype=" << sh.qtype << "\n";
    return 1;
  }
  // No side, fold as above, twice into its own output.
  float* f_y = Filled<float>(sh.k);
  int none_done = -1;
  for (int rep = 0; rep < 2; ++rep) {
    if (f_y == nullptr ||
        superroc_fp4_quant_q8(d_x, sh.k, SUPERROC_FP4_Q8_SLOT_FFN_X, nullptr) !=
            SUPERROC_FP4_OK ||
        superroc_fp4_expert_ffn_dev_xq_side(
            sh.qtype, d_gate, d_up, d_down, d_x, d_ids, d_wt, sh.n_used,
            sh.n_expert, sh.k, sh.n_ff, 0.0F, f_y, nullptr, &none_done, sh.fold,
            nullptr) != SUPERROC_FP4_OK) {
      std::cout << "FAIL no-side entry qtype=" << sh.qtype << "\n";
      return 1;
    }
  }
  // A side with an odd row count is never run.
  const superroc_fp4_q8_0_side odd{d_sa, d_sx, u_sy, sh.side_m - 1, sh.side_k};
  int odd_done = -1;
  if (superroc_fp4_expert_ffn_dev_xq_side(
          sh.qtype, d_gate, d_up, d_down, d_x, d_ids, d_wt, sh.n_used,
          sh.n_expert, sh.k, sh.n_ff, 0.0F, n_y, &odd, &odd_done, sh.fold,
          nullptr) != SUPERROC_FP4_OK) {
    std::cout << "FAIL odd side entry\n";
    return 1;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync")) {
    return 1;
  }
  const std::size_t dy = Differ(r_y, n_y, static_cast<std::size_t>(sh.k));
  const std::size_t df = Differ(r_y, f_y, static_cast<std::size_t>(sh.k));
  std::size_t ds = 0;
  if (side_done == 1) {
    ds = Differ(r_sy, n_sy, static_cast<std::size_t>(sh.side_m));
  } else {
    // Not run: n_sy must still hold the fill bytes.
    ds = Differ(u_sy, n_sy, static_cast<std::size_t>(sh.side_m));
  }
  std::vector<unsigned char> untouched(static_cast<std::size_t>(sh.side_m) * 4);
  bool odd_ok = odd_done == 0;
  if (HipOk(hipMemcpy(untouched.data(), u_sy, untouched.size(),
                      hipMemcpyDeviceToHost),
            "read odd")) {
    for (unsigned char c : untouched) {
      odd_ok = odd_ok && c == 0xFF;
    }
  } else {
    odd_ok = false;
  }
  const bool done_ok = side_done == (sh.expect_side ? 1 : 0);
  const bool pass =
      dy == 0 && df == 0 && ds == 0 && done_ok && odd_ok && none_done == 0;
  std::cout << (pass ? "PASS" : "FAIL") << " tail fold=" << sh.fold
            << " qtype=" << sh.qtype << " k=" << sh.k << " n_ff=" << sh.n_ff
            << " n_used=" << sh.n_used << " side=" << sh.side_m << "x"
            << sh.side_k << " side_done=" << side_done << " expert_diff=" << dy
            << " noside_diff=" << df << " side_diff=" << ds
            << " odd_side_untouched=" << (odd_ok ? 1 : 0) << "\n";
  for (void* p : {static_cast<void*>(d_gate), static_cast<void*>(d_up),
                  static_cast<void*>(d_down), static_cast<void*>(d_x),
                  static_cast<void*>(d_ids), static_cast<void*>(d_wt),
                  static_cast<void*>(d_sa), static_cast<void*>(d_sx),
                  static_cast<void*>(r_y), static_cast<void*>(n_y),
                  static_cast<void*>(r_sy), static_cast<void*>(n_sy),
                  static_cast<void*>(u_sy), static_cast<void*>(f_y)}) {
    (void)hipFree(p);
  }
  return pass ? 0 : 1;
}

struct OprojShape {
  std::size_t m;  // hidden width
  std::size_t k;  // attention width
};

int CheckOproj(const OprojShape& sh) {
  using superroc::core::GgmlType;
  unsigned char* d_a = Upload(Q8Matrix(sh.m, sh.k));
  float* d_x = Upload(Normal(sh.k, 1.0F));
  const std::vector<float> h_hidden = Normal(sh.m, 2.0F);
  float* r_hidden = Upload(h_hidden);
  float* n_hidden = Upload(h_hidden);
  std::vector<float> h_w = Normal(sh.m, 0.3F);
  for (float& w : h_w) {
    w += 1.0F;
  }
  float* d_w = Upload(h_w);
  float* r_y = Filled<float>(sh.m);
  float* n_y = Filled<float>(sh.m);
  float* r_out = Filled<float>(sh.m);
  float* n_out = Filled<float>(sh.m);
  std::int8_t* r_qs = Filled<std::int8_t>(sh.m);
  std::int8_t* n_qs = Filled<std::int8_t>(sh.m);
  float* r_ds = Filled<float>(sh.m / 32U);
  float* n_ds = Filled<float>(sh.m / 32U);
  if (d_a == nullptr || d_x == nullptr || r_hidden == nullptr ||
      n_hidden == nullptr || d_w == nullptr || r_y == nullptr ||
      n_y == nullptr || r_out == nullptr || n_out == nullptr ||
      r_qs == nullptr || n_qs == nullptr || r_ds == nullptr ||
      n_ds == nullptr) {
    return 1;
  }
  const float eps = 1e-5F;
  superroc::hip::LaunchGEMV(d_a, GgmlType::kQ8_0, d_x, r_y, sh.m, sh.k,
                            nullptr);
  if (!superroc::hip::LaunchLfm2AddRMSNormQ8(
           r_hidden, r_y, d_w, r_out, r_qs, r_ds,
           static_cast<std::uint32_t>(sh.m), eps, nullptr)
           .ok ||
      !superroc::hip::LaunchFlintOprojNormQ8(d_a, d_x, n_y, sh.m, sh.k,
                                             n_hidden, d_w, n_out, n_qs, n_ds,
                                             eps, nullptr)
           .ok) {
    std::cout << "FAIL oproj launch m=" << sh.m << "\n";
    return 1;
  }
  // First call compared on its own, then a second call on fresh copies (the
  // in-kernel counter must have reset).
  if (!HipOk(hipDeviceSynchronize(), "sync")) {
    return 1;
  }
  const std::size_t first = Differ(r_out, n_out, sh.m) +
                            Differ(r_qs, n_qs, sh.m) +
                            Differ(r_ds, n_ds, sh.m / 32U);
  float* r2_hidden = Upload(h_hidden);
  float* n2_hidden = Upload(h_hidden);
  if (r2_hidden == nullptr || n2_hidden == nullptr ||
      !superroc::hip::LaunchLfm2AddRMSNormQ8(
           r2_hidden, r_y, d_w, r_out, r_qs, r_ds,
           static_cast<std::uint32_t>(sh.m), eps, nullptr)
           .ok ||
      !superroc::hip::LaunchFlintOprojNormQ8(d_a, d_x, n_y, sh.m, sh.k,
                                             n2_hidden, d_w, n_out, n_qs, n_ds,
                                             eps, nullptr)
           .ok ||
      !HipOk(hipDeviceSynchronize(), "sync")) {
    return 1;
  }
  const std::size_t dy = Differ(r_y, n_y, sh.m);
  const std::size_t dh =
      Differ(r_hidden, n_hidden, sh.m) + Differ(r2_hidden, n2_hidden, sh.m);
  const std::size_t dout = Differ(r_out, n_out, sh.m);
  const std::size_t dq = Differ(r_qs, n_qs, sh.m);
  const std::size_t dd = Differ(r_ds, n_ds, sh.m / 32U);
  const bool refused = !superroc::hip::LaunchFlintOprojNormQ8(
                            d_a, d_x, n_y, sh.m + 2U, sh.k, n_hidden, d_w,
                            n_out, n_qs, n_ds, eps, nullptr)
                            .ok;
  const bool pass = first == 0 && dy == 0 && dh == 0 && dout == 0 && dq == 0 &&
                    dd == 0 && refused;
  std::cout << (pass ? "PASS" : "FAIL") << " oproj m=" << sh.m << " k=" << sh.k
            << " first_call_diff=" << first << " y_diff=" << dy
            << " hidden_diff=" << dh << " out_diff=" << dout
            << " qs_diff=" << dq << " ds_diff=" << dd
            << " refusal=" << (refused ? 1 : 0) << "\n";
  for (void* p : {static_cast<void*>(d_a), static_cast<void*>(d_x),
                  static_cast<void*>(r_hidden), static_cast<void*>(n_hidden),
                  static_cast<void*>(r2_hidden), static_cast<void*>(n2_hidden),
                  static_cast<void*>(d_w), static_cast<void*>(r_y),
                  static_cast<void*>(n_y), static_cast<void*>(r_out),
                  static_cast<void*>(n_out), static_cast<void*>(r_qs),
                  static_cast<void*>(n_qs), static_cast<void*>(r_ds),
                  static_cast<void*>(n_ds)}) {
    (void)hipFree(p);
  }
  return pass ? 0 : 1;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_ffn_fuse_test");
  if (gate != 0) {
    return gate;
  }
  int fail = 0;
  const HeadShape heads[] = {
      {2048, 256, 8, 512},  {2048, 256, 8, 1024}, {2048, 256, 8, 2048},
      {2048, 256, 8, 1536}, {64, 37, 3, 6},       {32, 1, 1, 2},
      {96, 255, 8, 10},
  };
  for (const HeadShape& sh : heads) {
    fail |= CheckHead(sh);
  }
  const TailShape tails[] = {
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 512, 16, 8, 2048, 512, true},
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 512, 16, 8, 2048, 1024, true},
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 512, 16, 8, 2048, 2048, true},
      {0, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, 2048, 512, 16, 8, 2048, 1024, true},
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 64, 512, 5, 3, 6, 32, true},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 512, 16, 8, 2048, 1024, true},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, 2048, 512, 16, 8, 2048, 512, true},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4, 64, 512, 5, 3, 6, 32, true},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4, 96, 512, 7, 1, 2, 64, true},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4, 96, 512, 7, 1, 96, 64, true},
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 64, 512, 5, 3, 64, 32, true},
      // Not the pairs16 shape: the side is left to the caller.
      {0, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 256, 16, 8, 2048, 1024, false},
      {1, SUPERROC_FP4_Q4_0_ROCMFP4, 2048, 256, 16, 8, 2048, 1024, false},
  };
  for (const TailShape& sh : tails) {
    fail |= CheckTail(sh);
  }
  const OprojShape oprojs[] = {
      {2048, 4096}, {2048, 2048}, {64, 32}, {96, 128}, {4096, 4096}};
  for (const OprojShape& sh : oprojs) {
    fail |= CheckOproj(sh);
  }
  std::cout << (fail == 0 ? "ALL FLINT_FFN_FUSE OK" : "FLINT_FFN_FUSE FAILED")
            << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
