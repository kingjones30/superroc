// DFlash2 head shortlist: the draft-only Q4_K copy
// of a Q8_0 head dequantizes close to the Q8_0 weights, and the shortlist
// selector (per-chunk top-16 over approximate logits, exact Q8_0 rescore of
// those ids, then the usual finalize) reproduces the full selector when the
// approximate logits are the exact ones. No model file needed.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_shortlist_test built without HIP\n";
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

// float -> IEEE half bits, round to nearest even; normal range only is
// exercised here (scales of the synthetic head).
std::uint16_t F32ToF16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  int exp = static_cast<int>((bits >> 23U) & 0xFFU) - 112;
  std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  const std::uint32_t lsb = (mant >> 13U) & 1U;
  mant += 0x0FFFU + lsb;
  if ((mant & 0x800000U) != 0U) {
    mant = 0;
    ++exp;
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(exp) << 10U) | (mant >> 13U));
}

float F16ToF32(std::uint16_t half) {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
  const int exp = static_cast<int>((half >> 10U) & 0x1FU);
  const std::uint32_t mant = half & 0x3FFU;
  std::uint32_t bits = sign;
  if (exp == 0) {
    bits |= 0;  // synthetic scales are normal; zero stays zero
  } else {
    bits |= static_cast<std::uint32_t>(exp + 112) << 23U;
    bits |= mant << 13U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

constexpr std::uint32_t kVocab = 8192;
constexpr std::uint32_t kHidden = 512;
constexpr std::uint32_t kRows = 3;
constexpr std::uint32_t kRank = 16;
constexpr std::uint32_t kTopK = 16;
constexpr std::uint32_t kAnchor = 7;

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  std::mt19937 rng(20261214);
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);

  // Synthetic head in floats, then host Q8_0 (the format the served setup head
  // is).
  std::vector<float> head_f(static_cast<std::size_t>(kVocab) * kHidden);
  for (float& v : head_f) {
    v = uni(rng);
  }
  // Edge rows: all-zero and constant-positive weights.
  std::fill_n(head_f.begin() + static_cast<std::size_t>(kVocab - 2U) * kHidden,
              kHidden, 0.0F);
  std::fill_n(head_f.begin() + static_cast<std::size_t>(kVocab - 1U) * kHidden,
              kHidden, 0.5F);
  const std::size_t q8_row_bytes = (kHidden / 32U) * 34U;
  std::vector<std::uint8_t> head_q8(static_cast<std::size_t>(kVocab) *
                                    q8_row_bytes);
  for (std::uint32_t row = 0; row < kVocab; ++row) {
    const float* src = head_f.data() + static_cast<std::size_t>(row) * kHidden;
    std::uint8_t* dst =
        head_q8.data() + static_cast<std::size_t>(row) * q8_row_bytes;
    for (std::uint32_t blk = 0; blk < kHidden / 32U; ++blk) {
      float amax = 0.0F;
      for (std::uint32_t j = 0; j < 32U; ++j) {
        amax = std::max(amax, std::fabs(src[blk * 32U + j]));
      }
      const std::uint16_t d = F32ToF16(amax / 127.0F);
      const float df = F16ToF32(d);
      std::memcpy(dst + blk * 34U, &d, sizeof(d));
      for (std::uint32_t j = 0; j < 32U; ++j) {
        long q = 0;
        if (df > 0.0F) {
          q = std::lrint(src[blk * 32U + j] / df);
          q = std::max(-127L, std::min(127L, q));
        }
        dst[blk * 34U + 2U + j] =
            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      }
    }
  }
  // The exact weights are the dequantized Q8_0 values.
  std::vector<float> head_exact(head_f.size());
  for (std::uint32_t row = 0; row < kVocab; ++row) {
    superroc::quant::DequantizeQ8_0(
        head_q8.data() + static_cast<std::size_t>(row) * q8_row_bytes,
        head_exact.data() + static_cast<std::size_t>(row) * kHidden, kHidden);
  }

  std::vector<float> hidden(static_cast<std::size_t>(kRows) * kHidden);
  for (float& v : hidden) {
    v = uni(rng);
  }
  std::vector<float> logits_exact(static_cast<std::size_t>(kRows) * kVocab);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    for (std::uint32_t tok = 0; tok < kVocab; ++tok) {
      double acc = 0.0;
      const float* w =
          head_exact.data() + static_cast<std::size_t>(tok) * kHidden;
      const float* x = hidden.data() + static_cast<std::size_t>(r) * kHidden;
      for (std::uint32_t j = 0; j < kHidden; ++j) {
        acc += static_cast<double>(w[j]) * static_cast<double>(x[j]);
      }
      logits_exact[static_cast<std::size_t>(r) * kVocab + tok] =
          static_cast<float>(acc);
    }
  }

  // Selector side inputs: small BF16 codebooks (as raw bits) and
  // projected rows.
  const auto bf16_bits = [](float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                      16U);
  };
  std::vector<std::uint16_t> pred_cb(static_cast<std::size_t>(kVocab) * kRank);
  std::vector<std::uint16_t> succ_cb(static_cast<std::size_t>(kVocab) * kRank);
  for (std::uint16_t& v : pred_cb) {
    v = bf16_bits(uni(rng) * 0.25F);
  }
  for (std::uint16_t& v : succ_cb) {
    v = bf16_bits(uni(rng) * 0.25F);
  }
  std::vector<float> projected(static_cast<std::size_t>(kRows) * kRank);
  for (float& v : projected) {
    v = uni(rng);
  }

  // Device buffers.
  auto alloc = [](std::size_t bytes) {
    void* p = nullptr;
    if (!HipOk(hipMalloc(&p, bytes), "hipMalloc")) {
      return static_cast<void*>(nullptr);
    }
    return p;
  };
  auto up = [](void* dst, const void* src, std::size_t bytes) {
    return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice),
                 "hipMemcpy H2D");
  };
  const std::size_t q4_row_bytes = (kHidden / 256U) * 144U;
  void* d_q8 = alloc(head_q8.size());
  void* d_q4 = alloc(static_cast<std::size_t>(kVocab) * q4_row_bytes);
  float* d_hidden = static_cast<float*>(alloc(hidden.size() * sizeof(float)));
  float* d_logits =
      static_cast<float*>(alloc(logits_exact.size() * sizeof(float)));
  float* d_projected =
      static_cast<float*>(alloc(projected.size() * sizeof(float)));
  void* d_pred = alloc(pred_cb.size() * sizeof(std::uint16_t));
  void* d_succ = alloc(succ_cb.size() * sizeof(std::uint16_t));
  if (d_q8 == nullptr || d_q4 == nullptr || d_hidden == nullptr ||
      d_logits == nullptr || d_projected == nullptr || d_pred == nullptr ||
      d_succ == nullptr) {
    return 1;
  }
  if (!up(d_q8, head_q8.data(), head_q8.size()) ||
      !up(d_hidden, hidden.data(), hidden.size() * sizeof(float)) ||
      !up(d_logits, logits_exact.data(), logits_exact.size() * sizeof(float)) ||
      !up(d_projected, projected.data(), projected.size() * sizeof(float)) ||
      !up(d_pred, pred_cb.data(), pred_cb.size() * sizeof(std::uint16_t)) ||
      !up(d_succ, succ_cb.data(), succ_cb.size() * sizeof(std::uint16_t))) {
    return 1;
  }

  // 1. The Q8_0 -> Q4_K draft copy dequantizes close to the Q8_0 weights.
  superroc::hip::kernels::LaunchDFlashQuantizeQ8_0ToQ4K(d_q8, d_q4, kVocab,
                                                        kHidden, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "quantize sync")) {
    return 1;
  }
  std::vector<std::uint8_t> head_q4(static_cast<std::size_t>(kVocab) *
                                    q4_row_bytes);
  if (!HipOk(hipMemcpy(head_q4.data(), d_q4, head_q4.size(),
                       hipMemcpyDeviceToHost),
             "hipMemcpy D2H q4")) {
    return 1;
  }
  std::vector<float> head_approx(head_exact.size());
  for (std::uint32_t row = 0; row < kVocab; ++row) {
    superroc::quant::DequantizeQ4_K(
        head_q4.data() + static_cast<std::size_t>(row) * q4_row_bytes,
        head_approx.data() + static_cast<std::size_t>(row) * kHidden, kHidden);
  }
  double err2 = 0.0;
  double ref2 = 0.0;
  for (std::size_t i = 0; i < head_exact.size(); ++i) {
    const double d = static_cast<double>(head_approx[i]) -
                     static_cast<double>(head_exact[i]);
    err2 += d * d;
    ref2 +=
        static_cast<double>(head_exact[i]) * static_cast<double>(head_exact[i]);
  }
  const double rel_l2 = std::sqrt(err2 / ref2);
  char nums[192];
  std::snprintf(nums, sizeof(nums), "rel_l2=%.4f (limit 0.08)", rel_l2);
  Report("quantize-q4k-close", rel_l2 < 0.08, nums);
  const float* zero_row =
      head_approx.data() + static_cast<std::size_t>(kVocab - 2U) * kHidden;
  const float* const_row =
      head_approx.data() + static_cast<std::size_t>(kVocab - 1U) * kHidden;
  float zero_max = 0.0F;
  float const_err = 0.0F;
  for (std::uint32_t j = 0; j < kHidden; ++j) {
    zero_max = std::max(zero_max, std::fabs(zero_row[j]));
    const_err = std::max(const_err, OrInf(std::fabs(const_row[j] - 0.5F)));
  }
  std::snprintf(nums, sizeof(nums),
                "zero_row_max=%.6f const_row_err=%.4f (limit 0.05)", zero_max,
                const_err);
  Report("quantize-q4k-edges", zero_max == 0.0F && const_err < 0.05F, nums);

  // Selector outputs and scratch, shared by both routes.
  const std::size_t scratch_per_row =
      superroc::hip::kernels::DFlashSelectorScratchElements(kVocab);
  std::uint32_t* d_tokens =
      static_cast<std::uint32_t*>(alloc((kRows + 1U) * sizeof(std::uint32_t)));
  float* d_conf = static_cast<float*>(alloc(kRows * sizeof(float)));
  float* d_pscores =
      static_cast<float*>(alloc(scratch_per_row * kRows * sizeof(float)));
  std::uint32_t* d_pids = static_cast<std::uint32_t*>(
      alloc(scratch_per_row * kRows * sizeof(std::uint32_t)));
  std::uint32_t* d_cand_ids = static_cast<std::uint32_t*>(
      alloc(static_cast<std::size_t>(kRows) * kTopK * sizeof(std::uint32_t)));
  float* d_cand_probs = static_cast<float*>(
      alloc(static_cast<std::size_t>(kRows) * kTopK * sizeof(float)));
  float* d_uniforms = static_cast<float*>(alloc(kRows * sizeof(float)));
  if (d_tokens == nullptr || d_conf == nullptr || d_pscores == nullptr ||
      d_pids == nullptr || d_cand_ids == nullptr || d_cand_probs == nullptr ||
      d_uniforms == nullptr) {
    return 1;
  }
  const std::vector<float> uniforms = {0.13F, 0.57F, 0.91F};
  if (!up(d_uniforms, uniforms.data(), uniforms.size() * sizeof(float))) {
    return 1;
  }

  struct SelectorOut {
    std::vector<std::uint32_t> tokens;
    std::vector<std::uint32_t> cand_ids;
    std::vector<float> cand_probs;
  };
  auto run_selector = [&](bool shortlist, float temperature) {
    SelectorOut out;
    const std::uint32_t anchor = kAnchor;
    if (!up(d_tokens, &anchor, sizeof(anchor))) {
      return out;
    }
    const std::array sequences{superroc::hip::kernels::DFlashSelectorSequence{
        kRows, temperature, 0.0F}};
    if (shortlist) {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_logits, d_q8, d_hidden, d_projected, d_pred, d_succ, d_tokens,
          d_conf, d_pscores, d_pids, temperature > 0.0F ? d_uniforms : nullptr,
          d_cand_ids, d_cand_probs, sequences, kVocab, kHidden, kRank, kTopK,
          nullptr, nullptr, nullptr);
    } else {
      superroc::hip::kernels::LaunchDFlashSelectorBatch(
          d_logits, d_projected, d_pred, d_succ, d_tokens, d_conf, d_pscores,
          d_pids, temperature > 0.0F ? d_uniforms : nullptr, d_cand_ids,
          d_cand_probs, sequences, kVocab, kRank, kTopK, nullptr);
    }
    if (!HipOk(hipDeviceSynchronize(), "selector sync")) {
      return out;
    }
    out.tokens.resize(kRows + 1U);
    out.cand_ids.resize(static_cast<std::size_t>(kRows) * kTopK);
    out.cand_probs.resize(static_cast<std::size_t>(kRows) * kTopK);
    bool ok = HipOk(hipMemcpy(out.tokens.data(), d_tokens,
                              out.tokens.size() * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost),
                    "D2H tokens");
    ok = HipOk(hipMemcpy(out.cand_ids.data(), d_cand_ids,
                         out.cand_ids.size() * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost),
               "D2H cand ids") &&
         ok;
    ok = HipOk(hipMemcpy(out.cand_probs.data(), d_cand_probs,
                         out.cand_probs.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "D2H cand probs") &&
         ok;
    if (!ok) {
      out.tokens.clear();
    }
    return out;
  };

  // 2. With the exact logits as the approximate buffer, the shortlist route
  //    must reproduce the full selector (rescore restores the same scores).
  const SelectorOut full = run_selector(false, 0.0F);
  const SelectorOut short_greedy = run_selector(true, 0.0F);
  bool greedy_same = !full.tokens.empty() && !short_greedy.tokens.empty();
  for (std::uint32_t r = 0; r < kRows && greedy_same; ++r) {
    const std::set<std::uint32_t> want(
        full.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        full.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    const std::set<std::uint32_t> got(
        short_greedy.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        short_greedy.cand_ids.begin() +
            static_cast<std::size_t>(r + 1U) * kTopK);
    greedy_same =
        want == got && full.tokens[r + 1U] == short_greedy.tokens[r + 1U];
  }
  std::snprintf(nums, sizeof(nums),
                "rows=%u tokens_full=%u,%u,%u short=%u,%u,%u", kRows,
                full.tokens.empty() ? 0U : full.tokens[1],
                full.tokens.empty() ? 0U : full.tokens[2],
                full.tokens.empty() ? 0U : full.tokens[3],
                short_greedy.tokens.empty() ? 0U : short_greedy.tokens[1],
                short_greedy.tokens.empty() ? 0U : short_greedy.tokens[2],
                short_greedy.tokens.empty() ? 0U : short_greedy.tokens[3]);
  Report("shortlist-equals-full-greedy", greedy_same, nums);

  // 3. Sampled rows from the shortlist route are valid proposal rows.
  const SelectorOut short_sampled = run_selector(true, 1.0F);
  bool sampled_ok = !short_sampled.tokens.empty();
  float worst_sum_err = 0.0F;
  for (std::uint32_t r = 0; r < kRows && sampled_ok; ++r) {
    double sum = 0.0;
    bool token_in = false;
    for (std::uint32_t c = 0; c < kTopK; ++c) {
      const std::size_t at = static_cast<std::size_t>(r) * kTopK + c;
      sum += static_cast<double>(short_sampled.cand_probs[at]);
      if (short_sampled.cand_ids[at] == short_sampled.tokens[r + 1U]) {
        token_in = true;
      }
      if (!(short_sampled.cand_probs[at] >= 0.0F) ||
          short_sampled.cand_ids[at] >= kVocab) {
        sampled_ok = false;
      }
    }
    worst_sum_err = std::max(worst_sum_err,
                             OrInf(static_cast<float>(std::fabs(sum - 1.0))));
    sampled_ok = sampled_ok && token_in && std::fabs(sum - 1.0) < 1e-5;
  }
  std::snprintf(nums, sizeof(nums), "worst_prob_sum_err=%.7f (limit 1e-5)",
                worst_sum_err);
  Report("shortlist-sampled-rows-valid", sampled_ok, nums);

  // 4. With the log-sum-exp outputs a sampled slot reports the top-1
  //    probability of its logits, whatever was drawn; without them, the share
  //    of the drawn candidate.
  const std::size_t sums =
      static_cast<std::size_t>(kRows) *
      superroc::hip::kernels::DFlashSelectorPartialBlocks(kVocab, 0U, 0U);
  float* d_max = static_cast<float*>(alloc(sums * sizeof(float)));
  float* d_sum = static_cast<float*>(alloc(sums * sizeof(float)));
  const auto sampled_confidence = [&](bool shortlist,
                                      const std::vector<float>& draw) {
    std::vector<float> out(kRows, -1.0F);
    const std::uint32_t anchor = kAnchor;
    if (d_max == nullptr || d_sum == nullptr ||
        !up(d_tokens, &anchor, sizeof(anchor)) ||
        !up(d_uniforms, draw.data(), draw.size() * sizeof(float))) {
      return out;
    }
    const std::array sequences{
        superroc::hip::kernels::DFlashSelectorSequence{kRows, 1.0F, 0.0F}};
    if (shortlist) {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_logits, d_q8, d_hidden, d_projected, d_pred, d_succ, d_tokens,
          d_conf, d_pscores, d_pids, d_uniforms, d_cand_ids, d_cand_probs,
          sequences, kVocab, kHidden, kRank, kTopK, nullptr, d_max, d_sum);
    } else {
      superroc::hip::kernels::LaunchDFlashSelectorBatch(
          d_logits, d_projected, d_pred, d_succ, d_tokens, d_conf, d_pscores,
          d_pids, d_uniforms, d_cand_ids, d_cand_probs, sequences, kVocab,
          kRank, kTopK, nullptr, 0U, nullptr, 0U, d_max, d_sum);
    }
    if (!HipOk(hipDeviceSynchronize(), "confidence sync") ||
        !HipOk(hipMemcpy(out.data(), d_conf, out.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "D2H confidence")) {
      out.assign(kRows, -1.0F);
    }
    return out;
  };
  for (const bool shortlist : {false, true}) {
    const std::vector<float> one = sampled_confidence(shortlist, uniforms);
    const std::vector<float> two =
        sampled_confidence(shortlist, {0.98F, 0.02F, 0.40F});
    float worst = 0.0F;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const auto row = logits_exact.begin() +
                       static_cast<std::ptrdiff_t>(std::size_t{r} * kVocab);
      const double top = *std::max_element(row, row + kVocab);
      double sum = 0.0;
      for (auto it = row; it != row + kVocab; ++it) {
        sum += std::exp(static_cast<double>(*it) - top);
      }
      worst = std::max(
          worst, OrInf(static_cast<float>(std::fabs(one[r] * sum - 1.0))));
    }
    std::snprintf(nums, sizeof(nums),
                  "worst_rel_err=%.7f (limit 1e-4) same_for_two_draws=%d",
                  worst, one == two ? 1 : 0);
    Report(shortlist ? "shortlist-sampled-certainty" : "full-sampled-certainty",
           worst < 1e-4F && one == two, nums);
  }

  std::cout << (g_fail ? "FAIL inkling2_dflash_shortlist_test\n"
                       : "PASS inkling2_dflash_shortlist_test\n");
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
