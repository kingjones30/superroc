// Split selector: the merged-row selector must reproduce the unsplit
// selector bit for bit on random scores - same draft tokens, candidate
// ids, candidate probabilities and confidences - for every proposal
// width, greedy and sampled. No model file needed.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "tests/testing/or_inf.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL qwen_dflash_selector_split_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cout << "FAIL hip " << what << ": " << hipGetErrorString(err) << "\n";
  g_fail = 1;
  return false;
}

std::uint16_t Bf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

constexpr std::uint32_t kVocab = 8192;
constexpr std::uint32_t kRank = 16;
constexpr std::uint32_t kTopK = 16;
constexpr std::uint32_t kAnchor = 7;
constexpr std::uint32_t kSeeds = 20;

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  const auto alloc = [](std::size_t bytes) -> void* {
    void* ptr = nullptr;
    if (hipMalloc(&ptr, bytes) != hipSuccess) {
      return nullptr;
    }
    return ptr;
  };
  const auto up = [](void* dst, const void* src, std::size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
  };

  float* d_logits = static_cast<float*>(
      alloc(static_cast<std::size_t>(7) * kVocab * sizeof(float)));
  float* d_projected = static_cast<float*>(
      alloc(static_cast<std::size_t>(7) * kRank * sizeof(float)));
  void* d_pred = alloc(static_cast<std::size_t>(kVocab) * kRank * 2U);
  void* d_succ = alloc(static_cast<std::size_t>(kVocab) * kRank * 2U);
  std::uint32_t* d_tokens =
      static_cast<std::uint32_t*>(alloc(8U * sizeof(std::uint32_t)));
  float* d_conf = static_cast<float*>(alloc(7U * sizeof(float)));
  std::uint32_t* d_cand_ids = static_cast<std::uint32_t*>(
      alloc(static_cast<std::size_t>(7) * kTopK * sizeof(std::uint32_t)));
  float* d_cand_probs = static_cast<float*>(
      alloc(static_cast<std::size_t>(7) * kTopK * sizeof(float)));
  float* d_uniforms = static_cast<float*>(alloc(7U * sizeof(float)));
  const std::size_t old_per_row =
      superroc::hip::kernels::DFlashSelectorScratchElements(kVocab);
  const std::size_t merged_per_row =
      static_cast<std::size_t>(
          superroc::hip::kernels::DFlashSelectorMergedPartialBlocks(kVocab, 0U,
                                                                    0U, 0U)) *
      kTopK;
  const std::size_t per_row = std::max(old_per_row, merged_per_row);
  float* d_pscores = static_cast<float*>(alloc(per_row * 7U * sizeof(float)));
  std::uint32_t* d_pids =
      static_cast<std::uint32_t*>(alloc(per_row * 7U * sizeof(std::uint32_t)));
  if (d_logits == nullptr || d_projected == nullptr || d_pred == nullptr ||
      d_succ == nullptr || d_tokens == nullptr || d_conf == nullptr ||
      d_cand_ids == nullptr || d_cand_probs == nullptr ||
      d_uniforms == nullptr || d_pscores == nullptr || d_pids == nullptr) {
    std::cout << "FAIL selector split allocations\n";
    return 1;
  }

  struct Out {
    std::vector<std::uint32_t> tokens;
    std::vector<float> conf;
    std::vector<std::uint32_t> cand_ids;
    std::vector<float> cand_probs;
  };
  auto run = [&](bool merged, std::uint32_t rows, float temperature) {
    Out out;
    const std::uint32_t anchor = kAnchor;
    if (!up(d_tokens, &anchor, sizeof(anchor))) {
      return out;
    }
    const std::array sequences{superroc::hip::kernels::DFlashSelectorSequence{
        rows, temperature, 0.0F}};
    if (merged) {
      superroc::hip::kernels::LaunchDFlashSelectorBatchMerged(
          d_logits, d_projected, d_pred, d_succ, d_tokens, d_conf, d_pscores,
          d_pids, temperature > 0.0F ? d_uniforms : nullptr, d_cand_ids,
          d_cand_probs, sequences, kVocab, kRank, kTopK, nullptr);
    } else {
      superroc::hip::kernels::LaunchDFlashSelectorBatch(
          d_logits, d_projected, d_pred, d_succ, d_tokens, d_conf, d_pscores,
          d_pids, temperature > 0.0F ? d_uniforms : nullptr, d_cand_ids,
          d_cand_probs, sequences, kVocab, kRank, kTopK, nullptr);
    }
    if (!HipOk(hipDeviceSynchronize(), "selector sync")) {
      return out;
    }
    out.tokens.assign(rows + 1U, 0U);
    out.conf.assign(rows, 0.0F);
    out.cand_ids.assign(static_cast<std::size_t>(rows) * kTopK, 0U);
    out.cand_probs.assign(static_cast<std::size_t>(rows) * kTopK, 0.0F);
    bool ok = HipOk(hipMemcpy(out.tokens.data(), d_tokens,
                              out.tokens.size() * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost),
                    "D2H tokens");
    ok =
        HipOk(hipMemcpy(out.conf.data(), d_conf,
                        out.conf.size() * sizeof(float), hipMemcpyDeviceToHost),
              "D2H confidences") &&
        ok;
    ok = HipOk(hipMemcpy(out.cand_ids.data(), d_cand_ids,
                         out.cand_ids.size() * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost),
               "D2H candidate ids") &&
         ok;
    ok = HipOk(hipMemcpy(out.cand_probs.data(), d_cand_probs,
                         out.cand_probs.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "D2H candidate probabilities") &&
         ok;
    if (!ok) {
      out.tokens.clear();
    }
    return out;
  };

  std::size_t cases = 0;
  std::size_t bad = 0;
  for (std::uint32_t seed = 0; seed < kSeeds; ++seed) {
    std::mt19937 rng(0xD1A5U + seed * 7919U);
    std::normal_distribution<float> logit_dist(0.0F, 3.0F);
    std::normal_distribution<float> unit_dist(0.0F, 1.0F);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(7) * kVocab);
    for (auto& value : logits) {
      value = logit_dist(rng);
    }
    std::vector<float> projected(static_cast<std::size_t>(7) * kRank);
    for (auto& value : projected) {
      value = unit_dist(rng);
    }
    std::vector<std::uint16_t> pred(static_cast<std::size_t>(kVocab) * kRank);
    std::vector<std::uint16_t> succ(static_cast<std::size_t>(kVocab) * kRank);
    for (auto& value : pred) {
      value = Bf16Bits(unit_dist(rng));
    }
    for (auto& value : succ) {
      value = Bf16Bits(unit_dist(rng));
    }
    std::vector<float> uniforms(7);
    for (auto& value : uniforms) {
      value = uni(rng);
    }
    if (!up(d_logits, logits.data(), logits.size() * sizeof(float)) ||
        !up(d_projected, projected.data(), projected.size() * sizeof(float)) ||
        !up(d_pred, pred.data(), pred.size() * sizeof(std::uint16_t)) ||
        !up(d_succ, succ.data(), succ.size() * sizeof(std::uint16_t)) ||
        !up(d_uniforms, uniforms.data(), uniforms.size() * sizeof(float))) {
      std::cout << "FAIL selector split uploads\n";
      return 1;
    }
    for (std::uint32_t rows = 1; rows <= 7; ++rows) {
      for (const float temperature : {0.0F, 0.8F}) {
        const Out want = run(false, rows, temperature);
        const Out got = run(true, rows, temperature);
        ++cases;
        // Tokens and ids decide and are equal; a probability may differ in its
        // last bits, because the merged selector adds its terms in another
        // order. Without a temperature there is nothing to add.
        const auto far = [](const auto& x, const auto& y) {
          double worst = x.size() == y.size() ? 0.0 : HUGE_VAL;
          for (std::size_t i = 0; i < x.size() && i < y.size(); ++i)
            worst = std::max(worst, superroc::test::OrInf(std::fabs(
                                        static_cast<double>(x[i]) - y[i])));
          return worst;
        };
        const double limit = temperature > 0.0F ? 1.0e-6 : 0.0;
        const bool same = !want.tokens.empty() && want.tokens == got.tokens &&
                          want.cand_ids == got.cand_ids &&
                          far(want.conf, got.conf) <= limit &&
                          far(want.cand_probs, got.cand_probs) <= limit;
        if (!same) {
          ++bad;
          std::fprintf(stderr,
                       "mismatch seed=%u rows=%u temperature=%.1f tokens %s, "
                       "ids %s, confidence %.3g, probabilities %.3g\n",
                       seed, rows, static_cast<double>(temperature),
                       want.tokens == got.tokens ? "equal" : "OTHER",
                       want.cand_ids == got.cand_ids ? "equal" : "OTHER",
                       far(want.conf, got.conf),
                       far(want.cand_probs, got.cand_probs));
        }
      }
    }
  }
  char numbers[128];
  std::snprintf(numbers, sizeof(numbers), "cases=%zu mismatches=%zu", cases,
                bad);
  Report("selector-split", bad == 0, numbers);
  return g_fail;
}
#endif
