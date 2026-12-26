// Fused control and norm chains against the current kernels.
// Exit 0 when every compared tensor has rel <= 1e-6, else 1.
#include "src/models/inkling2/hip/inkling2_ctrl_fused.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_ctrl_fused_test built without HIP\n";
  return 1;
}
#else

int g_fails = 0;

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cout << "FAIL " << message << "\n";
    ++g_fails;
  }
}

struct DevMem {
  void* p = nullptr;
  explicit DevMem(std::size_t bytes) {
    HIP_CHECK(hipMalloc(&p, bytes == 0 ? 16 : bytes));
  }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& other) noexcept : p(other.p) { other.p = nullptr; }
  DevMem& operator=(DevMem&&) = delete;
  template<class T>
  T* as() {
    return static_cast<T*>(p);
  }
};

void CopyHtoD(void* dst, const void* src, std::size_t bytes) {
  HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

std::vector<float> CopyDtoH(const float* src, std::size_t n) {
  std::vector<float> out(n);
  HIP_CHECK(
      hipMemcpy(out.data(), src, n * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

void Fill(std::mt19937& rng, std::vector<float>* v) {
  std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
  for (float& x : *v) {
    x = dist(rng);
  }
}

struct Cmp {
  int bits = 0;
  double max_rel = 0.0;
  double max_abs = 0.0;
};

Cmp Compare(const char* name, const std::vector<float>& got,
            const std::vector<float>& ref) {
  Cmp cmp;
  Expect(got.size() == ref.size(), std::string(name) + " size");
  const std::size_t n = std::min(got.size(), ref.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double abs = std::fabs(static_cast<double>(got[i]) - ref[i]);
    const double rel =
        abs / std::max(std::fabs(static_cast<double>(ref[i])), 1.0e-12);
    cmp.max_abs = std::max(cmp.max_abs, abs);
    cmp.max_rel = std::max(cmp.max_rel, OrInf(rel));
    if (got[i] != ref[i]) {
      ++cmp.bits;
    }
  }
  const bool ok = cmp.max_rel <= 1.0e-6;
  std::cout << (ok ? "PASS " : "FAIL ") << name << " max_rel=" << cmp.max_rel
            << " max_abs=" << cmp.max_abs << " bit_mismatch=" << cmp.bits
            << " n=" << n << "\n";
  if (!ok) {
    ++g_fails;
  }
  return cmp;
}

void RunControl(std::mt19937& rng, std::uint32_t hidden, std::uint32_t rank,
                std::uint32_t count) {
  const std::size_t pair_n = static_cast<std::size_t>(hidden) * 2;
  const std::size_t down_n = static_cast<std::size_t>(rank) * pair_n;
  const std::size_t gf_n = static_cast<std::size_t>(hidden) * rank;
  std::vector<std::vector<float>> h_cur(count, std::vector<float>(hidden));
  std::vector<std::vector<float>> h_msg(count, std::vector<float>(hidden));
  std::vector<std::vector<float>> h_down(count, std::vector<float>(down_n));
  std::vector<std::vector<float>> h_gain(count, std::vector<float>(gf_n));
  std::vector<std::vector<float>> h_forget(count, std::vector<float>(gf_n));
  for (std::uint32_t c = 0; c < count; ++c) {
    Fill(rng, &h_cur[c]);
    Fill(rng, &h_msg[c]);
    Fill(rng, &h_down[c]);
    Fill(rng, &h_gain[c]);
    Fill(rng, &h_forget[c]);
  }
  std::vector<DevMem> d_cur_ref;
  std::vector<DevMem> d_cur_fused;
  std::vector<DevMem> d_msg;
  std::vector<DevMem> d_down;
  std::vector<DevMem> d_gain;
  std::vector<DevMem> d_forget;
  d_cur_ref.reserve(count);
  d_cur_fused.reserve(count);
  d_msg.reserve(count);
  d_down.reserve(count);
  d_gain.reserve(count);
  d_forget.reserve(count);
  for (std::uint32_t c = 0; c < count; ++c) {
    d_cur_ref.emplace_back(hidden * sizeof(float));
    d_cur_fused.emplace_back(hidden * sizeof(float));
    d_msg.emplace_back(hidden * sizeof(float));
    d_down.emplace_back(down_n * sizeof(float));
    d_gain.emplace_back(gf_n * sizeof(float));
    d_forget.emplace_back(gf_n * sizeof(float));
    CopyHtoD(d_cur_ref.back().as<float>(), h_cur[c].data(),
             hidden * sizeof(float));
    CopyHtoD(d_cur_fused.back().as<float>(), h_cur[c].data(),
             hidden * sizeof(float));
    CopyHtoD(d_msg.back().as<float>(), h_msg[c].data(), hidden * sizeof(float));
    CopyHtoD(d_down.back().as<float>(), h_down[c].data(),
             down_n * sizeof(float));
    CopyHtoD(d_gain.back().as<float>(), h_gain[c].data(), gf_n * sizeof(float));
    CopyHtoD(d_forget.back().as<float>(), h_forget[c].data(),
             gf_n * sizeof(float));
  }
  DevMem pair_ref(pair_n * sizeof(float));
  DevMem gate_ref(rank * sizeof(float));
  DevMem gain_ref(hidden * sizeof(float));
  DevMem forget_ref(hidden * sizeof(float));
  DevMem pair_fused(pair_n * sizeof(float));
  DevMem gate_fused(rank * sizeof(float));
  DevMem gain_fused(hidden * sizeof(float));
  DevMem forget_fused(hidden * sizeof(float));
  const std::string tag = "ctrl h=" + std::to_string(hidden) +
                          " r=" + std::to_string(rank) +
                          " n=" + std::to_string(count);
  for (int rep = 0; rep < 2; ++rep) {
    if (rep == 1) {
      for (std::uint32_t c = 0; c < count; ++c) {
        CopyHtoD(d_cur_ref[c].as<float>(), h_cur[c].data(),
                 hidden * sizeof(float));
        CopyHtoD(d_cur_fused[c].as<float>(), h_cur[c].data(),
                 hidden * sizeof(float));
      }
    }
    for (std::uint32_t c = 0; c < count; ++c) {
      superroc::hip::LaunchInkling2RmsNorm(d_cur_ref[c].as<float>(),
                                           pair_ref.as<float>(), hidden,
                                           1.0e-6F, nullptr);
      superroc::hip::LaunchInkling2RmsNorm(d_msg[c].as<float>(),
                                           pair_ref.as<float>() + hidden,
                                           hidden, 1.0e-6F, nullptr);
      superroc::hip::LaunchGEMV(
          d_down[c].as<float>(), superroc::core::GgmlType::kF32,
          pair_ref.as<float>(), gate_ref.as<float>(), rank, pair_n, nullptr);
      superroc::hip::LaunchGEMV(
          d_gain[c].as<float>(), superroc::core::GgmlType::kF32,
          gate_ref.as<float>(), gain_ref.as<float>(), hidden, rank, nullptr);
      superroc::hip::LaunchGEMV(
          d_forget[c].as<float>(), superroc::core::GgmlType::kF32,
          gate_ref.as<float>(), forget_ref.as<float>(), hidden, rank, nullptr);
      superroc::hip::LaunchInkling2ControlCombine(
          d_cur_ref[c].as<float>(), d_msg[c].as<float>(), gain_ref.as<float>(),
          forget_ref.as<float>(), d_cur_ref[c].as<float>(), hidden, nullptr);
    }
    const float* down_p[4];
    const float* gain_p[4];
    const float* forget_p[4];
    float* cur_p[4];
    const float* msg_p[4];
    for (std::uint32_t c = 0; c < count; ++c) {
      down_p[c] = d_down[c].as<float>();
      gain_p[c] = d_gain[c].as<float>();
      forget_p[c] = d_forget[c].as<float>();
      cur_p[c] = d_cur_fused[c].as<float>();
      msg_p[c] = d_msg[c].as<float>();
    }
    superroc::hip::LaunchInkling2ControlFused(
        down_p, gain_p, forget_p, cur_p, msg_p, count, pair_fused.as<float>(),
        gate_fused.as<float>(), gain_fused.as<float>(),
        forget_fused.as<float>(), rank, hidden, 1.0e-6F, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    for (std::uint32_t c = 0; c < count; ++c) {
      Compare((tag + " cur" + std::to_string(c) + " rep" + std::to_string(rep))
                  .c_str(),
              CopyDtoH(d_cur_fused[c].as<float>(), hidden),
              CopyDtoH(d_cur_ref[c].as<float>(), hidden));
    }
    Compare((tag + " pair rep" + std::to_string(rep)).c_str(),
            CopyDtoH(pair_fused.as<float>(), pair_n),
            CopyDtoH(pair_ref.as<float>(), pair_n));
    Compare((tag + " gate rep" + std::to_string(rep)).c_str(),
            CopyDtoH(gate_fused.as<float>(), rank),
            CopyDtoH(gate_ref.as<float>(), rank));
    Compare((tag + " gain rep" + std::to_string(rep)).c_str(),
            CopyDtoH(gain_fused.as<float>(), hidden),
            CopyDtoH(gain_ref.as<float>(), hidden));
    Compare((tag + " forget rep" + std::to_string(rep)).c_str(),
            CopyDtoH(forget_fused.as<float>(), hidden),
            CopyDtoH(forget_ref.as<float>(), hidden));
  }
}

void RunNorms(std::mt19937& rng, std::uint32_t dim, std::uint32_t states) {
  superroc::hip::Inkling2MixArgs args{};
  std::vector<std::vector<float>> h_state(states, std::vector<float>(dim));
  std::vector<float> h_query(dim);
  std::vector<float> h_gamma(dim, 1.0F);
  Fill(rng, &h_query);
  Fill(rng, &h_gamma);
  std::vector<DevMem> d_state;
  for (std::uint32_t s = 0; s < states; ++s) {
    Fill(rng, &h_state[s]);
    d_state.emplace_back(dim * sizeof(float));
    CopyHtoD(d_state.back().as<float>(), h_state[s].data(),
             dim * sizeof(float));
    args.state[s] = d_state.back().as<float>();
  }
  args.count = states;
  DevMem d_query(dim * sizeof(float));
  DevMem d_gamma(dim * sizeof(float));
  CopyHtoD(d_query.as<float>(), h_query.data(), dim * sizeof(float));
  CopyHtoD(d_gamma.as<float>(), h_gamma.data(), dim * sizeof(float));
  DevMem d_one(dim * sizeof(float));
  DevMem d_copies(3 * dim * sizeof(float));
  DevMem d_ref0(dim * sizeof(float));
  DevMem d_ref1(dim * sizeof(float));
  DevMem d_ref2(dim * sizeof(float));
  superroc::hip::LaunchInkling2DepthMixCopies(args, d_query.as<float>(),
                                              d_copies.as<float>(), dim, 3,
                                              1.0e-6F, nullptr);
  superroc::hip::LaunchInkling2DepthMix(
      args, d_query.as<float>(), d_ref0.as<float>(), dim, 1, 1.0e-6F, nullptr);
  superroc::hip::LaunchInkling2DepthMix(
      args, d_query.as<float>(), d_ref1.as<float>(), dim, 1, 1.0e-6F, nullptr);
  superroc::hip::LaunchInkling2DepthMix(
      args, d_query.as<float>(), d_ref2.as<float>(), dim, 1, 1.0e-6F, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const std::string tag =
      "mix dim=" + std::to_string(dim) + " states=" + std::to_string(states);
  const auto copies = CopyDtoH(d_copies.as<float>(), 3 * dim);
  const auto ref0 = CopyDtoH(d_ref0.as<float>(), dim);
  const auto ref1 = CopyDtoH(d_ref1.as<float>(), dim);
  const auto ref2 = CopyDtoH(d_ref2.as<float>(), dim);
  Compare((tag + " c0").c_str(),
          std::vector<float>(copies.begin(), copies.begin() + dim), ref0);
  Compare((tag + " c1").c_str(),
          std::vector<float>(copies.begin() + dim, copies.begin() + 2 * dim),
          ref1);
  Compare((tag + " c2").c_str(),
          std::vector<float>(copies.begin() + 2 * dim, copies.end()), ref2);

  DevMem x0(dim * sizeof(float));
  DevMem x1(dim * sizeof(float));
  DevMem x2(dim * sizeof(float));
  DevMem y0(dim * sizeof(float));
  DevMem y1(dim * sizeof(float));
  DevMem y2(dim * sizeof(float));
  DevMem g0(dim * sizeof(float));
  DevMem g1(dim * sizeof(float));
  DevMem g2(dim * sizeof(float));
  std::vector<float> a(dim), b(dim), c(dim), ga(dim), gb(dim), gc(dim);
  Fill(rng, &a);
  Fill(rng, &b);
  Fill(rng, &c);
  Fill(rng, &ga);
  Fill(rng, &gb);
  Fill(rng, &gc);
  CopyHtoD(x0.as<float>(), a.data(), dim * sizeof(float));
  CopyHtoD(y0.as<float>(), a.data(), dim * sizeof(float));
  CopyHtoD(x1.as<float>(), b.data(), dim * sizeof(float));
  CopyHtoD(y1.as<float>(), b.data(), dim * sizeof(float));
  CopyHtoD(x2.as<float>(), c.data(), dim * sizeof(float));
  CopyHtoD(y2.as<float>(), c.data(), dim * sizeof(float));
  CopyHtoD(g0.as<float>(), ga.data(), dim * sizeof(float));
  CopyHtoD(g1.as<float>(), gb.data(), dim * sizeof(float));
  CopyHtoD(g2.as<float>(), gc.data(), dim * sizeof(float));
  superroc::hip::LaunchInkling2RmsNormRows(
      x0.as<float>(), g0.as<float>(), x1.as<float>(), g1.as<float>(),
      x2.as<float>(), g2.as<float>(), 3, dim, 1.0e-6F, nullptr);
  superroc::hip::LaunchRMSNorm(y0.as<float>(), g0.as<float>(), y0.as<float>(),
                               dim, 1.0e-6F, nullptr);
  superroc::hip::LaunchRMSNorm(y1.as<float>(), g1.as<float>(), y1.as<float>(),
                               dim, 1.0e-6F, nullptr);
  superroc::hip::LaunchRMSNorm(y2.as<float>(), g2.as<float>(), y2.as<float>(),
                               dim, 1.0e-6F, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  Compare((tag + " rms0").c_str(), CopyDtoH(x0.as<float>(), dim),
          CopyDtoH(y0.as<float>(), dim));
  Compare((tag + " rms1").c_str(), CopyDtoH(x1.as<float>(), dim),
          CopyDtoH(y1.as<float>(), dim));
  Compare((tag + " rms2").c_str(), CopyDtoH(x2.as<float>(), dim),
          CopyDtoH(y2.as<float>(), dim));

  DevMem mixed(dim * sizeof(float));
  DevMem mixed_rms(dim * sizeof(float));
  DevMem seq(dim * sizeof(float));
  superroc::hip::LaunchInkling2DepthMix(
      args, d_query.as<float>(), seq.as<float>(), dim, 1, 1.0e-6F, nullptr);
  superroc::hip::LaunchRMSNorm(seq.as<float>(), d_gamma.as<float>(),
                               seq.as<float>(), dim, 1.0e-6F, nullptr);
  superroc::hip::LaunchInkling2DepthMixRms(
      args, d_query.as<float>(), mixed_rms.as<float>(), d_gamma.as<float>(),
      dim, 1.0e-6F, nullptr);
  (void)mixed;
  HIP_CHECK(hipDeviceSynchronize());
  Compare((tag + " mix_rms").c_str(), CopyDtoH(mixed_rms.as<float>(), dim),
          CopyDtoH(seq.as<float>(), dim));
}

bool ThrewRank() {
  try {
    const float* down[1] = {nullptr};
    const float* gain[1] = {nullptr};
    const float* forget[1] = {nullptr};
    float* cur[1] = {nullptr};
    const float* msg[1] = {nullptr};
    superroc::hip::LaunchInkling2ControlFused(
        down, gain, forget, cur, msg, 1, nullptr, nullptr, nullptr, nullptr,
        132, 256, 1.0e-6F, nullptr);
  } catch (const std::runtime_error& ex) {
    const std::string text(ex.what());
    return text.find("inkling2 fused control:") != std::string::npos;
  }
  return false;
}

int main() {
  try {
    Expect(ThrewRank(), "rank 132 must throw before launch");
    std::mt19937 rng(20261122);
    RunControl(rng, 256, 32, 1);
    RunControl(rng, 2304, 64, 1);
    RunControl(rng, 2304, 64, 3);
    RunNorms(rng, 128, 1);
    RunNorms(rng, 2304, 4);
  } catch (const std::exception& ex) {
    std::cout << "FAIL exception " << ex.what() << "\n";
    return 1;
  }
  if (g_fails != 0) {
    std::cout << "INKFUSE_U2B FAIL fails=" << g_fails << "\n";
    return 1;
  }
  std::cout << "INKFUSE_U2B PASS\n";
  return 0;
}

#endif
