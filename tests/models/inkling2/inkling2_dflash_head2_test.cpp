// DFlash2 2-bit shortlist head: the draft-only
// Q2_K copy of a Q8_0 head dequantizes close enough to rank rows, the
// custom Q2_K GEMV matches a host dot of the dequantized copy, and the
// top-64-capped shortlist selector (merge partials to 64, exact rescore,
// finalize) reproduces the full selector when the approximate logits are
// the exact ones. Also prints the GEMV time when served head shape.
// No model file needed. Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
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
  std::cerr << "FAIL inkling2_dflash_head2_test built without HIP\n";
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
  if (exp != 0) {
    bits |= static_cast<std::uint32_t>(exp + 112) << 23U;
    bits |= mant << 13U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Host dequant of one standard ggml block_q2_K row stream (84 bytes per
// 256 values: scales[16], qs[64], half d, half dmin), written from the
// block layout: element e takes byte qs[32*(e/128) + e%32] at bit shift
// 2*((e%128)/32), group e/16, value = d*(sc&15)*q - dmin*(sc>>4).
void DequantQ2K(const std::uint8_t* src, float* dst, std::uint32_t k) {
  for (std::uint32_t sb = 0; sb < k / 256U; ++sb) {
    const std::uint8_t* block = src + static_cast<std::size_t>(sb) * 84U;
    std::uint16_t d_bits = 0;
    std::uint16_t dmin_bits = 0;
    std::memcpy(&d_bits, block + 80U, sizeof(d_bits));
    std::memcpy(&dmin_bits, block + 82U, sizeof(dmin_bits));
    const float d = F16ToF32(d_bits);
    const float dmin = F16ToF32(dmin_bits);
    for (std::uint32_t e = 0; e < 256U; ++e) {
      const std::uint8_t sc = block[e / 16U];
      const std::uint32_t byte = block[16U + 32U * (e / 128U) + (e % 32U)];
      const std::uint32_t q = (byte >> (2U * ((e % 128U) / 32U))) & 3U;
      dst[sb * 256U + e] =
          d * static_cast<float>(sc & 0xFU) * static_cast<float>(q) -
          dmin * static_cast<float>(sc >> 4U);
    }
  }
}

constexpr std::uint32_t kVocab = 8192;
constexpr std::uint32_t kHidden = 512;
constexpr std::uint32_t kRows = 3;
constexpr std::uint32_t kRank = 16;
constexpr std::uint32_t kTopK = 16;
constexpr std::uint32_t kAnchor = 7;

void* Alloc(std::size_t bytes) {
  void* p = nullptr;
  if (!HipOk(hipMalloc(&p, bytes), "hipMalloc")) {
    return nullptr;
  }
  return p;
}

bool Up(void* dst, const void* src, std::size_t bytes) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice),
               "hipMemcpy H2D");
}

// Builds the host Q8_0 bytes of a float head (the format the served setup head
// is).
std::vector<std::uint8_t> ToQ8(const std::vector<float>& head,
                               std::uint32_t vocab, std::uint32_t hidden) {
  const std::size_t row_bytes = (hidden / 32U) * 34U;
  std::vector<std::uint8_t> out(static_cast<std::size_t>(vocab) * row_bytes);
  for (std::uint32_t row = 0; row < vocab; ++row) {
    const float* src = head.data() + static_cast<std::size_t>(row) * hidden;
    std::uint8_t* dst = out.data() + static_cast<std::size_t>(row) * row_bytes;
    for (std::uint32_t blk = 0; blk < hidden / 32U; ++blk) {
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
  return out;
}

std::vector<float> ExactWeights(const std::vector<std::uint8_t>& head_q8,
                                std::uint32_t vocab, std::uint32_t hidden) {
  const std::size_t row_bytes = (hidden / 32U) * 34U;
  std::vector<float> out(static_cast<std::size_t>(vocab) * hidden);
  for (std::uint32_t row = 0; row < vocab; ++row) {
    superroc::quant::DequantizeQ8_0(
        head_q8.data() + static_cast<std::size_t>(row) * row_bytes,
        out.data() + static_cast<std::size_t>(row) * hidden, hidden);
  }
  return out;
}

// Host port of the plain (max-min)/3 Q2_K quantizer (the device copy's
// rounding before the scale/min search), superblock 4-bit
// scale rounding included, returning dequantized floats directly. The
// searched device copy must beat this baseline, not just look close.
std::vector<float> PlainQ2Weights(const std::vector<float>& exact,
                                  std::uint32_t vocab, std::uint32_t hidden) {
  std::vector<float> out(exact.size());
  for (std::uint32_t row = 0; row < vocab; ++row) {
    const float* src = exact.data() + static_cast<std::size_t>(row) * hidden;
    float* dst = out.data() + static_cast<std::size_t>(row) * hidden;
    for (std::uint32_t sb = 0; sb < hidden / 256U; ++sb) {
      const float* block = src + sb * 256U;
      float* oblock = dst + sb * 256U;
      float gscale[16];
      float gmin[16];
      float max_scale = 0.0F;
      float max_min = 0.0F;
      for (std::uint32_t g = 0; g < 16U; ++g) {
        float mn = block[g * 16U];
        float mx = block[g * 16U];
        for (std::uint32_t j = 1; j < 16U; ++j) {
          mn = std::min(mn, block[g * 16U + j]);
          mx = std::max(mx, block[g * 16U + j]);
        }
        mn = std::min(mn, 0.0F);
        gscale[g] = (mx - mn) / 3.0F;
        gmin[g] = -mn;
        max_scale = std::max(max_scale, gscale[g]);
        max_min = std::max(max_min, gmin[g]);
      }
      const float d = F16ToF32(F32ToF16(max_scale / 15.0F));
      const float dmin = F16ToF32(F32ToF16(max_min / 15.0F));
      for (std::uint32_t g = 0; g < 16U; ++g) {
        const float sq =
            d > 0.0F
                ? std::min(15.0F, static_cast<float>(std::rint(gscale[g] / d)))
                : 0.0F;
        const float mq =
            dmin > 0.0F
                ? std::min(15.0F, static_cast<float>(std::rint(gmin[g] / dmin)))
                : 0.0F;
        const float es = d * sq;
        const float em = dmin * mq;
        for (std::uint32_t j = 0; j < 16U; ++j) {
          const float x = block[g * 16U + j];
          const float q =
              es > 0.0F
                  ? std::min(3.0F, std::max(0.0F, static_cast<float>(std::rint(
                                                      (x + em) / es))))
                  : 0.0F;
          oblock[g * 16U + j] = es * q - em;
        }
      }
    }
  }
  return out;
}

std::vector<float> HostLogits(const std::vector<float>& weights,
                              const std::vector<float>& hidden_rows,
                              std::uint32_t rows, std::uint32_t vocab,
                              std::uint32_t hidden) {
  std::vector<float> out(static_cast<std::size_t>(rows) * vocab);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t tok = 0; tok < vocab; ++tok) {
      double acc = 0.0;
      const float* w = weights.data() + static_cast<std::size_t>(tok) * hidden;
      const float* x =
          hidden_rows.data() + static_cast<std::size_t>(r) * hidden;
      for (std::uint32_t j = 0; j < hidden; ++j) {
        acc += static_cast<double>(w[j]) * static_cast<double>(x[j]);
      }
      out[static_cast<std::size_t>(r) * vocab + tok] = static_cast<float>(acc);
    }
  }
  return out;
}

// Host oracle for the int8 WMMA form of the GEMV: the
// activations are quantized per 32 values (scale max/127, round to
// nearest even) for the code term dl*code*x, while the affine minimum
// term ml*sum(x) keeps the exact activations. Written from the Q2_K
// block layout, independently of DequantQ2K above.
std::vector<float> HostLogitsWmma(const std::vector<std::uint8_t>& head_q2,
                                  const std::vector<float>& hidden_rows,
                                  std::uint32_t rows, std::uint32_t vocab,
                                  std::uint32_t hidden) {
  const std::size_t row_bytes = (hidden / 256U) * 84U;
  std::vector<float> out(static_cast<std::size_t>(rows) * vocab);
  std::vector<float> xq(hidden);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* x = hidden_rows.data() + static_cast<std::size_t>(r) * hidden;
    for (std::uint32_t b = 0; b < hidden / 32U; ++b) {
      float mx = 0.0F;
      for (std::uint32_t j = 0; j < 32U; ++j) {
        mx = std::max(mx, std::fabs(x[b * 32U + j]));
      }
      const float sa = mx > 0.0F ? mx / 127.0F : 0.0F;
      const float inv = mx > 0.0F ? 127.0F / mx : 0.0F;
      for (std::uint32_t j = 0; j < 32U; ++j) {
        xq[b * 32U + j] = std::nearbyint(x[b * 32U + j] * inv) * sa;
      }
    }
    for (std::uint32_t tok = 0; tok < vocab; ++tok) {
      const std::uint8_t* src =
          head_q2.data() + static_cast<std::size_t>(tok) * row_bytes;
      double acc = 0.0;
      for (std::uint32_t sb = 0; sb < hidden / 256U; ++sb) {
        const std::uint8_t* block = src + static_cast<std::size_t>(sb) * 84U;
        std::uint16_t d_bits = 0;
        std::uint16_t dmin_bits = 0;
        std::memcpy(&d_bits, block + 80U, sizeof(d_bits));
        std::memcpy(&dmin_bits, block + 82U, sizeof(dmin_bits));
        const float d = F16ToF32(d_bits);
        const float dmin = F16ToF32(dmin_bits);
        for (std::uint32_t e = 0; e < 256U; ++e) {
          const std::uint8_t sc = block[e / 16U];
          const std::uint32_t byte = block[16U + 32U * (e / 128U) + (e % 32U)];
          const std::uint32_t q = (byte >> (2U * ((e % 128U) / 32U))) & 3U;
          const std::uint32_t k = sb * 256U + e;
          acc +=
              static_cast<double>(d * static_cast<float>(sc & 0xFU) *
                                  static_cast<float>(q) * xq[k]) -
              static_cast<double>(dmin * static_cast<float>(sc >> 4U) * x[k]);
        }
      }
      out[static_cast<std::size_t>(r) * vocab + tok] = static_cast<float>(acc);
    }
  }
  return out;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  std::mt19937 rng(20261215);
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
  char nums[256];

  // Synthetic head, its Q8_0 bytes and the exact (dequantized Q8_0) weights.
  std::vector<float> head_f(static_cast<std::size_t>(kVocab) * kHidden);
  for (float& v : head_f) {
    v = uni(rng);
  }
  std::fill_n(head_f.begin() + static_cast<std::size_t>(kVocab - 2U) * kHidden,
              kHidden, 0.0F);
  std::fill_n(head_f.begin() + static_cast<std::size_t>(kVocab - 1U) * kHidden,
              kHidden, 0.5F);
  const std::vector<std::uint8_t> head_q8 = ToQ8(head_f, kVocab, kHidden);
  const std::vector<float> head_exact = ExactWeights(head_q8, kVocab, kHidden);
  std::vector<float> hidden(static_cast<std::size_t>(kRows) * kHidden);
  for (float& v : hidden) {
    v = uni(rng);
  }
  const std::vector<float> logits_exact =
      HostLogits(head_exact, hidden, kRows, kVocab, kHidden);

  const std::size_t q2_row_bytes = (kHidden / 256U) * 84U;
  void* d_q8 = Alloc(head_q8.size());
  void* d_q2 = Alloc(static_cast<std::size_t>(kVocab) * q2_row_bytes);
  float* d_hidden = static_cast<float*>(Alloc(hidden.size() * sizeof(float)));
  if (d_q8 == nullptr || d_q2 == nullptr || d_hidden == nullptr ||
      !Up(d_q8, head_q8.data(), head_q8.size()) ||
      !Up(d_hidden, hidden.data(), hidden.size() * sizeof(float))) {
    return 1;
  }

  // 1. The Q8_0 -> Q2_K draft copy dequantizes close to the Q8_0 weights.
  superroc::hip::kernels::LaunchDFlashQuantizeQ8_0ToQ2K(d_q8, d_q2, kVocab,
                                                        kHidden, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "quantize q2k sync")) {
    return 1;
  }
  std::vector<std::uint8_t> head_q2(static_cast<std::size_t>(kVocab) *
                                    q2_row_bytes);
  if (!HipOk(hipMemcpy(head_q2.data(), d_q2, head_q2.size(),
                       hipMemcpyDeviceToHost),
             "hipMemcpy D2H q2")) {
    return 1;
  }
  std::vector<float> head_approx(head_exact.size());
  for (std::uint32_t row = 0; row < kVocab; ++row) {
    DequantQ2K(head_q2.data() + static_cast<std::size_t>(row) * q2_row_bytes,
               head_approx.data() + static_cast<std::size_t>(row) * kHidden,
               kHidden);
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
  // Limit from the format, not from the measured value: 16 uniform draws
  // span about 1.76 of the [-1,1] range, so the 2-bit step is about 0.59,
  // the plain-rounding rms error about step/sqrt(12) = 0.17 against a
  // weight rms of 0.577, i.e. a relative L2 near 0.30 before the 4-bit
  // scale rounding. A packing error would land near 1.0.
  std::snprintf(nums, sizeof(nums),
                "rel_l2=%.4f (limit 0.35) zero_row_max=%.6f "
                "const_row_err=%.4f (limit 0.05)",
                rel_l2, zero_max, const_err);
  Report("quantize-q2k-close",
         rel_l2 < 0.35 && zero_max == 0.0F && const_err < 0.05F, nums);

  // 1b. The scale/min search must beat plain rounding on
  //     the same weights. Host simulation of both quantizers on this
  //     distribution gives plain 0.277 and searched 0.223 (ratio 0.81);
  //     the limits keep margin for half/float rounding paths while a
  //     plain-rounded copy (ratio 1.0, absolute 0.277) fails both.
  const std::vector<float> head_plain =
      PlainQ2Weights(head_exact, kVocab, kHidden);
  double plain_err2 = 0.0;
  for (std::size_t i = 0; i < head_exact.size(); ++i) {
    const double d =
        static_cast<double>(head_plain[i]) - static_cast<double>(head_exact[i]);
    plain_err2 += d * d;
  }
  const double plain_rel_l2 = std::sqrt(plain_err2 / ref2);
  std::snprintf(nums, sizeof(nums),
                "rel_l2=%.4f (limit 0.25) plain_rel_l2=%.4f ratio=%.3f "
                "(limit 0.90)",
                rel_l2, plain_rel_l2, rel_l2 / plain_rel_l2);
  Report("quantize-q2k-search-beats-plain",
         rel_l2 < 0.25 && rel_l2 < 0.90 * plain_rel_l2, nums);

  // 2. The Q2_K GEMV matches a host dot of the dequantized copy, and its
  //    top-64 per row holds most of the exact top-16 (the shortlist job).
  float* d_logits = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kRows) * kVocab * sizeof(float)));
  if (d_logits == nullptr) {
    return 1;
  }
  superroc::hip::kernels::LaunchDFlashQ2KHeadGemv(
      d_q2, d_hidden, d_logits, kRows, kVocab, kHidden, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "q2k gemv sync")) {
    return 1;
  }
  std::vector<float> logits_gemv(static_cast<std::size_t>(kRows) * kVocab);
  if (!HipOk(
          hipMemcpy(logits_gemv.data(), d_logits,
                    logits_gemv.size() * sizeof(float), hipMemcpyDeviceToHost),
          "hipMemcpy D2H logits")) {
    return 1;
  }
  const std::vector<float> logits_approx =
      HostLogits(head_approx, hidden, kRows, kVocab, kHidden);
  float worst_diff = 0.0F;
  for (std::size_t i = 0; i < logits_gemv.size(); ++i) {
    worst_diff = std::max(worst_diff,
                          OrInf(std::fabs(logits_gemv[i] - logits_approx[i])));
  }
  std::snprintf(nums, sizeof(nums), "max_abs_diff=%.6f (limit 0.005)",
                worst_diff);
  Report("gemv-matches-dequant", worst_diff < 0.005F, nums);

  const auto top_ids = [](const float* row, std::uint32_t vocab,
                          std::uint32_t count) {
    std::vector<std::uint32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0U);
    std::partial_sort(
        ids.begin(), ids.begin() + count, ids.end(),
        [&](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
    ids.resize(count);
    return std::set<std::uint32_t>(ids.begin(), ids.end());
  };
  std::uint32_t kept = 0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const auto want =
        top_ids(logits_exact.data() + static_cast<std::size_t>(r) * kVocab,
                kVocab, kTopK);
    const auto got = top_ids(
        logits_gemv.data() + static_cast<std::size_t>(r) * kVocab, kVocab, 64U);
    for (const std::uint32_t id : want) {
      kept += got.count(id) != 0U ? 1U : 0U;
    }
  }
  const double recall =
      static_cast<double>(kept) / static_cast<double>(kRows * kTopK);
  std::snprintf(nums, sizeof(nums),
                "exact_top16_in_approx_top64=%u/%u recall=%.3f (limit 0.75)",
                kept, kRows * kTopK, recall);
  Report("gemv-top64-recall", recall >= 0.75, nums);

  // 2b. The int8 WMMA form of the GEMV matches the host
  //     oracle that quantizes the activations per 32 values the same way,
  //     and stays close to the FP32-activation GEMV: per-32 int8 steps are
  //     at most max/127 of each block, so the logit relative error sits
  //     near 0.01; the limits keep margin while a lane-map or scale error
  //     lands near 1.0. Runs at the full 8 proposal rows the launcher
  //     accepts; the last row is all zeros (the mx = 0 quantizer edge).
  constexpr std::uint32_t kWmmaRows = 8;
  std::vector<float> hidden8(static_cast<std::size_t>(kWmmaRows) * kHidden);
  for (float& v : hidden8) {
    v = uni(rng);
  }
  std::fill_n(
      hidden8.begin() + static_cast<std::size_t>(kWmmaRows - 1U) * kHidden,
      kHidden, 0.0F);
  float* d_hidden8 = static_cast<float*>(Alloc(hidden8.size() * sizeof(float)));
  float* d_logits8 = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kWmmaRows) * kVocab * sizeof(float)));
  const std::size_t wmma_scratch_bytes =
      superroc::hip::kernels::DFlashQ2KWmmaScratchBytes(kHidden);
  void* d_wmma_scratch = Alloc(wmma_scratch_bytes);
  if (d_hidden8 == nullptr || d_logits8 == nullptr ||
      d_wmma_scratch == nullptr ||
      !Up(d_hidden8, hidden8.data(), hidden8.size() * sizeof(float))) {
    return 1;
  }
  superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
      d_q2, d_hidden8, d_logits8, kWmmaRows, kVocab, kHidden, d_wmma_scratch,
      wmma_scratch_bytes, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "q2k wmma gemv sync")) {
    return 1;
  }
  std::vector<float> logits_wmma(static_cast<std::size_t>(kWmmaRows) * kVocab);
  if (!HipOk(
          hipMemcpy(logits_wmma.data(), d_logits8,
                    logits_wmma.size() * sizeof(float), hipMemcpyDeviceToHost),
          "hipMemcpy D2H wmma logits")) {
    return 1;
  }
  const std::vector<float> logits_wmma_host =
      HostLogitsWmma(head_q2, hidden8, kWmmaRows, kVocab, kHidden);
  const std::vector<float> logits_fp32_8 =
      HostLogits(head_approx, hidden8, kWmmaRows, kVocab, kHidden);
  float wmma_worst = 0.0F;
  double wmma_err2 = 0.0;
  double wmma_ref2 = 0.0;
  for (std::size_t i = 0; i < logits_wmma.size(); ++i) {
    wmma_worst = std::max(
        wmma_worst, OrInf(std::fabs(logits_wmma[i] - logits_wmma_host[i])));
    const double d = static_cast<double>(logits_wmma[i]) -
                     static_cast<double>(logits_fp32_8[i]);
    wmma_err2 += d * d;
    wmma_ref2 += static_cast<double>(logits_fp32_8[i]) *
                 static_cast<double>(logits_fp32_8[i]);
  }
  const double wmma_rel = std::sqrt(wmma_err2 / wmma_ref2);
  std::snprintf(nums, sizeof(nums),
                "max_abs_diff_vs_oracle=%.6f (limit 0.02) "
                "rel_l2_vs_fp32=%.4f (limit 0.05)",
                wmma_worst, wmma_rel);
  Report("gemv-wmma-matches-host", wmma_worst < 0.02F && wmma_rel < 0.05, nums);
  std::uint32_t kept_wmma = 0;
  for (std::uint32_t r = 0; r < kWmmaRows; ++r) {
    const std::vector<float> exact_row = HostLogits(
        head_exact,
        std::vector<float>(
            hidden8.begin() + static_cast<std::size_t>(r) * kHidden,
            hidden8.begin() + static_cast<std::size_t>(r + 1U) * kHidden),
        1U, kVocab, kHidden);
    const auto want = top_ids(exact_row.data(), kVocab, kTopK);
    const auto got = top_ids(
        logits_wmma.data() + static_cast<std::size_t>(r) * kVocab, kVocab, 64U);
    for (const std::uint32_t id : want) {
      kept_wmma += got.count(id) != 0U ? 1U : 0U;
    }
  }
  const double recall_wmma =
      static_cast<double>(kept_wmma) / static_cast<double>(kWmmaRows * kTopK);
  std::snprintf(nums, sizeof(nums),
                "exact_top16_in_wmma_top64=%u/%u recall=%.3f (limit 0.75)",
                kept_wmma, kWmmaRows * kTopK, recall_wmma);
  Report("gemv-wmma-top64-recall", recall_wmma >= 0.75, nums);

  // 3. Top-64-capped shortlist selector at a vocab whose per-chunk partials
  //    (16 chunks x 16 = 256 per row) exceed the cap, so the merge and
  //    compact stages really run. With exact logits as the approximate
  //    buffer it must reproduce the full selector, confidences included
  //    (the log-sum-exp stride stays the uncapped partial count).
  constexpr std::uint32_t kVocab2 = 32768;
  std::vector<float> head2_f(static_cast<std::size_t>(kVocab2) * kHidden);
  for (float& v : head2_f) {
    v = uni(rng);
  }
  const std::vector<std::uint8_t> head2_q8 = ToQ8(head2_f, kVocab2, kHidden);
  const std::vector<float> head2_exact =
      ExactWeights(head2_q8, kVocab2, kHidden);
  const std::vector<float> logits2 =
      HostLogits(head2_exact, hidden, kRows, kVocab2, kHidden);
  const auto bf16_bits = [](float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                      16U);
  };
  std::vector<std::uint16_t> pred_cb(static_cast<std::size_t>(kVocab2) * kRank);
  std::vector<std::uint16_t> succ_cb(static_cast<std::size_t>(kVocab2) * kRank);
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
  void* d_q8b = Alloc(head2_q8.size());
  float* d_logits2 = static_cast<float*>(Alloc(logits2.size() * sizeof(float)));
  float* d_projected =
      static_cast<float*>(Alloc(projected.size() * sizeof(float)));
  void* d_pred = Alloc(pred_cb.size() * sizeof(std::uint16_t));
  void* d_succ = Alloc(succ_cb.size() * sizeof(std::uint16_t));
  const std::size_t scratch2 =
      superroc::hip::kernels::DFlashSelectorScratchElements(kVocab2);
  const std::uint32_t blocks2 =
      superroc::hip::kernels::DFlashSelectorPartialBlocks(kVocab2, 0U, 0U);
  std::uint32_t* d_tokens =
      static_cast<std::uint32_t*>(Alloc((kRows + 1U) * sizeof(std::uint32_t)));
  float* d_conf = static_cast<float*>(Alloc(kRows * sizeof(float)));
  float* d_pscores =
      static_cast<float*>(Alloc(scratch2 * kRows * sizeof(float)));
  std::uint32_t* d_pids = static_cast<std::uint32_t*>(
      Alloc(scratch2 * kRows * sizeof(std::uint32_t)));
  std::uint32_t* d_cand_ids = static_cast<std::uint32_t*>(
      Alloc(static_cast<std::size_t>(kRows) * kTopK * sizeof(std::uint32_t)));
  float* d_cand_probs = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kRows) * kTopK * sizeof(float)));
  float* d_uniforms = static_cast<float*>(Alloc(kRows * sizeof(float)));
  float* d_pmax = static_cast<float*>(
      Alloc(static_cast<std::size_t>(blocks2) * kRows * sizeof(float)));
  float* d_psum = static_cast<float*>(
      Alloc(static_cast<std::size_t>(blocks2) * kRows * sizeof(float)));
  const std::size_t radix_scratch_bytes =
      superroc::hip::kernels::DFlashSelectorRadixScratchBytes(kRows);
  void* d_radix_scratch = Alloc(radix_scratch_bytes);
  const std::vector<float> uniforms = {0.13F, 0.57F, 0.91F};
  if (d_q8b == nullptr || d_logits2 == nullptr || d_projected == nullptr ||
      d_pred == nullptr || d_succ == nullptr || d_tokens == nullptr ||
      d_conf == nullptr || d_pscores == nullptr || d_pids == nullptr ||
      d_cand_ids == nullptr || d_cand_probs == nullptr ||
      d_uniforms == nullptr || d_pmax == nullptr || d_psum == nullptr ||
      d_radix_scratch == nullptr ||
      !Up(d_q8b, head2_q8.data(), head2_q8.size()) ||
      !Up(d_logits2, logits2.data(), logits2.size() * sizeof(float)) ||
      !Up(d_projected, projected.data(), projected.size() * sizeof(float)) ||
      !Up(d_pred, pred_cb.data(), pred_cb.size() * sizeof(std::uint16_t)) ||
      !Up(d_succ, succ_cb.data(), succ_cb.size() * sizeof(std::uint16_t)) ||
      !Up(d_uniforms, uniforms.data(), uniforms.size() * sizeof(float))) {
    return 1;
  }
  struct SelectorOut {
    std::vector<std::uint32_t> tokens;
    std::vector<float> confidences;
    std::vector<std::uint32_t> cand_ids;
    std::vector<float> cand_probs;
  };
  auto run_selector = [&](bool capped, float temperature,
                          std::uint32_t cap = 64U, bool radix = false) {
    SelectorOut out;
    const std::uint32_t anchor = kAnchor;
    if (!Up(d_tokens, &anchor, sizeof(anchor))) {
      return out;
    }
    const std::array sequences{superroc::hip::kernels::DFlashSelectorSequence{
        kRows, temperature, 0.0F}};
    if (capped) {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_logits2, d_q8b, d_hidden, d_projected, d_pred, d_succ, d_tokens,
          d_conf, d_pscores, d_pids, temperature > 0.0F ? d_uniforms : nullptr,
          d_cand_ids, d_cand_probs, sequences, kVocab2, kHidden, kRank, kTopK,
          nullptr, d_pmax, d_psum, cap, radix ? d_radix_scratch : nullptr,
          radix ? radix_scratch_bytes : 0U);
    } else {
      superroc::hip::kernels::LaunchDFlashSelectorBatch(
          d_logits2, d_projected, d_pred, d_succ, d_tokens, d_conf, d_pscores,
          d_pids, temperature > 0.0F ? d_uniforms : nullptr, d_cand_ids,
          d_cand_probs, sequences, kVocab2, kRank, kTopK, nullptr, 0U, nullptr,
          0U, d_pmax, d_psum);
    }
    if (!HipOk(hipDeviceSynchronize(), "selector sync")) {
      return out;
    }
    out.tokens.resize(kRows + 1U);
    out.confidences.resize(kRows);
    out.cand_ids.resize(static_cast<std::size_t>(kRows) * kTopK);
    out.cand_probs.resize(static_cast<std::size_t>(kRows) * kTopK);
    bool ok = HipOk(hipMemcpy(out.tokens.data(), d_tokens,
                              out.tokens.size() * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost),
                    "D2H tokens");
    ok = HipOk(hipMemcpy(out.confidences.data(), d_conf,
                         out.confidences.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "D2H confidences") &&
         ok;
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
  const SelectorOut full = run_selector(false, 0.0F);
  const SelectorOut capped = run_selector(true, 0.0F);
  bool greedy_same = !full.tokens.empty() && !capped.tokens.empty();
  float worst_conf = 0.0F;
  for (std::uint32_t r = 0; r < kRows && greedy_same; ++r) {
    const std::set<std::uint32_t> want(
        full.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        full.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    const std::set<std::uint32_t> got(
        capped.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        capped.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    greedy_same = want == got && full.tokens[r + 1U] == capped.tokens[r + 1U];
    worst_conf =
        std::max(worst_conf,
                 OrInf(std::fabs(full.confidences[r] - capped.confidences[r])));
  }
  std::snprintf(nums, sizeof(nums), "rows=%u worst_conf_diff=%.8f (limit 1e-6)",
                kRows, worst_conf);
  Report("selector-top64-equals-full-greedy", greedy_same && worst_conf < 1e-6F,
         nums);

  // A cap above 64 (the served setup's cap-256 A/B runs 1,568 partials per row;
  // here 256 partials, so 128 engages the same merge + wide compact).
  const SelectorOut capped128 = run_selector(true, 0.0F, 128U);
  bool greedy128_same = !full.tokens.empty() && !capped128.tokens.empty();
  float worst_conf128 = 0.0F;
  for (std::uint32_t r = 0; r < kRows && greedy128_same; ++r) {
    const std::set<std::uint32_t> want(
        full.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        full.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    const std::set<std::uint32_t> got(
        capped128.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        capped128.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    greedy128_same =
        want == got && full.tokens[r + 1U] == capped128.tokens[r + 1U];
    worst_conf128 = std::max(
        worst_conf128,
        OrInf(std::fabs(full.confidences[r] - capped128.confidences[r])));
  }
  std::snprintf(nums, sizeof(nums), "rows=%u worst_conf_diff=%.8f (limit 1e-6)",
                kRows, worst_conf128);
  Report("selector-top128-equals-full-greedy",
         greedy128_same && worst_conf128 < 1e-6F, nums);

  const SelectorOut sampled = run_selector(true, 1.0F);
  bool sampled_ok = !sampled.tokens.empty();
  float worst_sum_err = 0.0F;
  for (std::uint32_t r = 0; r < kRows && sampled_ok; ++r) {
    double sum = 0.0;
    bool token_in = false;
    for (std::uint32_t c = 0; c < kTopK; ++c) {
      const std::size_t at = static_cast<std::size_t>(r) * kTopK + c;
      sum += static_cast<double>(sampled.cand_probs[at]);
      token_in = token_in || sampled.cand_ids[at] == sampled.tokens[r + 1U];
      if (!(sampled.cand_probs[at] >= 0.0F) ||
          sampled.cand_ids[at] >= kVocab2) {
        sampled_ok = false;
      }
    }
    worst_sum_err = std::max(worst_sum_err,
                             OrInf(static_cast<float>(std::fabs(sum - 1.0))));
    sampled_ok = sampled_ok && token_in && std::fabs(sum - 1.0) < 1e-5;
  }
  std::snprintf(nums, sizeof(nums), "worst_prob_sum_err=%.7f (limit 1e-5)",
                worst_sum_err);
  Report("selector-top64-sampled-rows-valid", sampled_ok, nums);

  // Radix top-k form of the capped route: the exact global
  // top-64 by radix select over the approximate logits must reproduce the
  // full selector on exact logits, like the partial-scan cap above. The
  // confidence limit is looser (1e-4 vs 1e-6): the radix scan groups the
  // log-sum-exp by its own wider chunks, so the float sum rounds in a
  // different order; a missing chunk or wrong max lands orders higher.
  const SelectorOut radix_greedy = run_selector(true, 0.0F, 64U, true);
  bool radix_same = !full.tokens.empty() && !radix_greedy.tokens.empty();
  float worst_conf_radix = 0.0F;
  for (std::uint32_t r = 0; r < kRows && radix_same; ++r) {
    const std::set<std::uint32_t> want(
        full.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        full.cand_ids.begin() + static_cast<std::size_t>(r + 1U) * kTopK);
    const std::set<std::uint32_t> got(
        radix_greedy.cand_ids.begin() + static_cast<std::size_t>(r) * kTopK,
        radix_greedy.cand_ids.begin() +
            static_cast<std::size_t>(r + 1U) * kTopK);
    radix_same =
        want == got && full.tokens[r + 1U] == radix_greedy.tokens[r + 1U];
    worst_conf_radix = std::max(
        worst_conf_radix,
        OrInf(std::fabs(full.confidences[r] - radix_greedy.confidences[r])));
  }
  std::snprintf(nums, sizeof(nums), "rows=%u worst_conf_diff=%.8f (limit 1e-4)",
                kRows, worst_conf_radix);
  Report("selector-radix-top64-equals-full-greedy",
         radix_same && worst_conf_radix < 1e-4F, nums);

  const SelectorOut radix_sampled = run_selector(true, 1.0F, 64U, true);
  bool radix_sampled_ok = !radix_sampled.tokens.empty();
  float worst_sum_err_radix = 0.0F;
  for (std::uint32_t r = 0; r < kRows && radix_sampled_ok; ++r) {
    double sum = 0.0;
    bool token_in = false;
    for (std::uint32_t c = 0; c < kTopK; ++c) {
      const std::size_t at = static_cast<std::size_t>(r) * kTopK + c;
      sum += static_cast<double>(radix_sampled.cand_probs[at]);
      token_in = token_in ||
                 radix_sampled.cand_ids[at] == radix_sampled.tokens[r + 1U];
      if (!(radix_sampled.cand_probs[at] >= 0.0F) ||
          radix_sampled.cand_ids[at] >= kVocab2) {
        radix_sampled_ok = false;
      }
    }
    worst_sum_err_radix = std::max(
        worst_sum_err_radix, OrInf(static_cast<float>(std::fabs(sum - 1.0))));
    radix_sampled_ok =
        radix_sampled_ok && token_in && std::fabs(sum - 1.0) < 1e-5;
  }
  std::snprintf(nums, sizeof(nums), "worst_prob_sum_err=%.7f (limit 1e-5)",
                worst_sum_err_radix);
  Report("selector-radix-top64-sampled-rows-valid", radix_sampled_ok, nums);

  // 4. Bench print when served head shape (200,058 x 2,304, 7 rows): the
  //    bytes are synthetic, only finiteness is asserted; the timing line is
  //    the sizing evidence for the A/B runs.
  constexpr std::uint32_t kSeatVocab = 200058;
  constexpr std::uint32_t kSeatHidden = 2304;
  constexpr std::uint32_t kSeatRows = 7;
  const std::size_t seat_bytes =
      static_cast<std::size_t>(kSeatVocab) * (kSeatHidden / 256U) * 84U;
  void* d_seat = Alloc(seat_bytes);
  float* d_seat_hidden = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kSeatRows) * kSeatHidden * sizeof(float)));
  float* d_seat_logits = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kSeatRows) * kSeatVocab * sizeof(float)));
  std::vector<float> seat_hidden(static_cast<std::size_t>(kSeatRows) *
                                 kSeatHidden);
  for (float& v : seat_hidden) {
    v = uni(rng) * 0.1F;
  }
  if (d_seat == nullptr || d_seat_hidden == nullptr ||
      d_seat_logits == nullptr ||
      !HipOk(hipMemset(d_seat, 0x3F, seat_bytes), "hipMemset seat") ||
      !Up(d_seat_hidden, seat_hidden.data(),
          seat_hidden.size() * sizeof(float))) {
    return 1;
  }
  for (int i = 0; i < 5; ++i) {
    superroc::hip::kernels::LaunchDFlashQ2KHeadGemv(
        d_seat, d_seat_hidden, d_seat_logits, kSeatRows, kSeatVocab,
        kSeatHidden, nullptr);
  }
  if (!HipOk(hipDeviceSynchronize(), "seat bench warm")) {
    return 1;
  }
  constexpr int kBenchIters = 100;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kBenchIters; ++i) {
    superroc::hip::kernels::LaunchDFlashQ2KHeadGemv(
        d_seat, d_seat_hidden, d_seat_logits, kSeatRows, kSeatVocab,
        kSeatHidden, nullptr);
  }
  if (!HipOk(hipDeviceSynchronize(), "seat bench sync")) {
    return 1;
  }
  const double bench_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count() /
                          kBenchIters;
  float first = 0.0F;
  if (!HipOk(hipMemcpy(&first, d_seat_logits, sizeof(first),
                       hipMemcpyDeviceToHost),
             "D2H seat logit")) {
    return 1;
  }
  std::snprintf(nums, sizeof(nums),
                "seat_gemv_ms=%.3f bytes=%zu GB/s=%.1f first=%.4f", bench_ms,
                seat_bytes, static_cast<double>(seat_bytes) / (bench_ms * 1e6),
                first);
  Report("gemv-seat-shape-bench", std::isfinite(first), nums);

  // 4b. Same serving-shape bench for the WMMA form, same buffers and byte
  //     pattern, so the two timing lines compare directly.
  const std::size_t seat_scratch_bytes =
      superroc::hip::kernels::DFlashQ2KWmmaScratchBytes(kSeatHidden);
  void* d_seat_scratch = Alloc(seat_scratch_bytes);
  if (d_seat_scratch == nullptr) {
    return 1;
  }
  for (int i = 0; i < 5; ++i) {
    superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
        d_seat, d_seat_hidden, d_seat_logits, kSeatRows, kSeatVocab,
        kSeatHidden, d_seat_scratch, seat_scratch_bytes, nullptr);
  }
  if (!HipOk(hipDeviceSynchronize(), "seat wmma bench warm")) {
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < kBenchIters; ++i) {
    superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
        d_seat, d_seat_hidden, d_seat_logits, kSeatRows, kSeatVocab,
        kSeatHidden, d_seat_scratch, seat_scratch_bytes, nullptr);
  }
  if (!HipOk(hipDeviceSynchronize(), "seat wmma bench sync")) {
    return 1;
  }
  const double bench_wmma_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t1)
                                   .count() /
                               kBenchIters;
  float first_wmma = 0.0F;
  if (!HipOk(hipMemcpy(&first_wmma, d_seat_logits, sizeof(first_wmma),
                       hipMemcpyDeviceToHost),
             "D2H seat wmma logit")) {
    return 1;
  }
  std::snprintf(nums, sizeof(nums),
                "seat_gemv_wmma_ms=%.3f bytes=%zu GB/s=%.1f first=%.4f",
                bench_wmma_ms, seat_bytes,
                static_cast<double>(seat_bytes) / (bench_wmma_ms * 1e6),
                first_wmma);
  Report("gemv-wmma-seat-shape-bench", std::isfinite(first_wmma), nums);

  // 5. Serving-shape selector benches (a split of the in-server
  //    markov span): same logits buffer, rank 256 codebooks and Q8_0 head
  //    filled with finite byte patterns - only timing and token range are
  //    read. cap64 vs cap64-no-LSE isolates the log-sum-exp scan cost;
  //    cap0 adds the uncapped rescore/finalize; the plain batch is the
  //    partial-scan + finalize floor without merge/rescore.
  {
    constexpr std::uint32_t kSeatRank = 256;
    const std::size_t seat_q8_bytes =
        static_cast<std::size_t>(kSeatVocab) * (kSeatHidden / 32U) * 34U;
    const std::size_t seat_cb_bytes = static_cast<std::size_t>(kSeatVocab) *
                                      kSeatRank * sizeof(std::uint16_t);
    void* d_seat_q8 = Alloc(seat_q8_bytes);
    void* d_seat_pred = Alloc(seat_cb_bytes);
    void* d_seat_succ = Alloc(seat_cb_bytes);
    float* d_seat_proj = static_cast<float*>(
        Alloc(static_cast<std::size_t>(kSeatRows) * kSeatRank * sizeof(float)));
    const std::size_t seat_scratch =
        superroc::hip::kernels::DFlashSelectorScratchElements(kSeatVocab);
    const std::uint32_t seat_blocks =
        superroc::hip::kernels::DFlashSelectorPartialBlocks(kSeatVocab, 0U, 0U);
    std::uint32_t* d_seat_tokens = static_cast<std::uint32_t*>(
        Alloc((kSeatRows + 1U) * sizeof(std::uint32_t)));
    float* d_seat_conf = static_cast<float*>(Alloc(kSeatRows * sizeof(float)));
    float* d_seat_ps =
        static_cast<float*>(Alloc(seat_scratch * kSeatRows * sizeof(float)));
    std::uint32_t* d_seat_pi = static_cast<std::uint32_t*>(
        Alloc(seat_scratch * kSeatRows * sizeof(std::uint32_t)));
    std::uint32_t* d_seat_ci = static_cast<std::uint32_t*>(Alloc(
        static_cast<std::size_t>(kSeatRows) * kTopK * sizeof(std::uint32_t)));
    float* d_seat_cp = static_cast<float*>(
        Alloc(static_cast<std::size_t>(kSeatRows) * kTopK * sizeof(float)));
    float* d_seat_pmax = static_cast<float*>(Alloc(
        static_cast<std::size_t>(seat_blocks) * kSeatRows * sizeof(float)));
    float* d_seat_psum = static_cast<float*>(Alloc(
        static_cast<std::size_t>(seat_blocks) * kSeatRows * sizeof(float)));
    std::vector<float> seat_proj(
        static_cast<std::size_t>(kSeatRows) * kSeatRank, 0.01F);
    // Varied logits, not the GEMV bench's uniform-pattern output (equal
    // rows take the partial scan's reject-at-first-compare path and
    // understate it): uniform draws over a realistic logit range.
    std::vector<float> seat_logits(static_cast<std::size_t>(kSeatRows) *
                                   kSeatVocab);
    std::uniform_real_distribution<float> logit_uni(-8.0F, 8.0F);
    for (float& v : seat_logits) {
      v = logit_uni(rng);
    }
    const std::uint32_t seat_anchor = 7;
    if (d_seat_q8 == nullptr || d_seat_pred == nullptr ||
        d_seat_succ == nullptr || d_seat_proj == nullptr ||
        d_seat_tokens == nullptr || d_seat_conf == nullptr ||
        d_seat_ps == nullptr || d_seat_pi == nullptr || d_seat_ci == nullptr ||
        d_seat_cp == nullptr || d_seat_pmax == nullptr ||
        d_seat_psum == nullptr ||
        !HipOk(hipMemset(d_seat_q8, 0x3F, seat_q8_bytes), "memset q8") ||
        !HipOk(hipMemset(d_seat_pred, 0x3C, seat_cb_bytes), "memset pred") ||
        !HipOk(hipMemset(d_seat_succ, 0x3C, seat_cb_bytes), "memset succ") ||
        !Up(d_seat_proj, seat_proj.data(), seat_proj.size() * sizeof(float)) ||
        !Up(d_seat_logits, seat_logits.data(),
            seat_logits.size() * sizeof(float)) ||
        !Up(d_seat_tokens, &seat_anchor, sizeof(seat_anchor))) {
      return 1;
    }
    const std::array seat_seqs{
        superroc::hip::kernels::DFlashSelectorSequence{kSeatRows, 0.0F, 0.0F}};
    auto bench_selector = [&](const char* name, auto launch) {
      for (int i = 0; i < 5; ++i) {
        launch();
      }
      if (!HipOk(hipDeviceSynchronize(), "selector bench warm")) {
        return;
      }
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kBenchIters; ++i) {
        launch();
      }
      if (!HipOk(hipDeviceSynchronize(), "selector bench sync")) {
        return;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count() /
                        kBenchIters;
      std::uint32_t tok = 0;
      const bool ok = HipOk(hipMemcpy(&tok, d_seat_tokens + 1, sizeof(tok),
                                      hipMemcpyDeviceToHost),
                            "D2H seat token");
      std::snprintf(nums, sizeof(nums), "%s_ms=%.3f token=%u blocks=%u", name,
                    ms, tok, seat_blocks);
      Report(std::string("selector-bench-") + name, ok && tok < kSeatVocab,
             nums);
    };
    bench_selector("shortlist-cap64", [&] {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_seat_logits, d_seat_q8, d_seat_hidden, d_seat_proj, d_seat_pred,
          d_seat_succ, d_seat_tokens, d_seat_conf, d_seat_ps, d_seat_pi,
          nullptr, d_seat_ci, d_seat_cp, seat_seqs, kSeatVocab, kSeatHidden,
          kSeatRank, kTopK, nullptr, d_seat_pmax, d_seat_psum, 64U);
    });
    bench_selector("shortlist-cap64-nolse", [&] {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_seat_logits, d_seat_q8, d_seat_hidden, d_seat_proj, d_seat_pred,
          d_seat_succ, d_seat_tokens, d_seat_conf, d_seat_ps, d_seat_pi,
          nullptr, d_seat_ci, d_seat_cp, seat_seqs, kSeatVocab, kSeatHidden,
          kSeatRank, kTopK, nullptr, nullptr, nullptr, 64U);
    });
    bench_selector("shortlist-cap0", [&] {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_seat_logits, d_seat_q8, d_seat_hidden, d_seat_proj, d_seat_pred,
          d_seat_succ, d_seat_tokens, d_seat_conf, d_seat_ps, d_seat_pi,
          nullptr, d_seat_ci, d_seat_cp, seat_seqs, kSeatVocab, kSeatHidden,
          kSeatRank, kTopK, nullptr, d_seat_pmax, d_seat_psum, 0U);
    });
    bench_selector("plain-batch", [&] {
      superroc::hip::kernels::LaunchDFlashSelectorBatch(
          d_seat_logits, d_seat_proj, d_seat_pred, d_seat_succ, d_seat_tokens,
          d_seat_conf, d_seat_ps, d_seat_pi, nullptr, d_seat_ci, d_seat_cp,
          seat_seqs, kSeatVocab, kSeatRank, kTopK, nullptr, 0U, nullptr, 0U,
          d_seat_pmax, d_seat_psum);
    });
    const std::size_t seat_radix_bytes =
        superroc::hip::kernels::DFlashSelectorRadixScratchBytes(kSeatRows);
    void* d_seat_radix = Alloc(seat_radix_bytes);
    if (d_seat_radix == nullptr) {
      return 1;
    }
    bench_selector("shortlist-radix-cap64", [&] {
      superroc::hip::kernels::LaunchDFlashSelectorShortlistBatch(
          d_seat_logits, d_seat_q8, d_seat_hidden, d_seat_proj, d_seat_pred,
          d_seat_succ, d_seat_tokens, d_seat_conf, d_seat_ps, d_seat_pi,
          nullptr, d_seat_ci, d_seat_cp, seat_seqs, kSeatVocab, kSeatHidden,
          kSeatRank, kTopK, nullptr, d_seat_pmax, d_seat_psum, 64U,
          d_seat_radix, seat_radix_bytes);
    });
  }

  std::cout << (g_fail ? "FAIL inkling2_dflash_head2_test\n"
                       : "PASS inkling2_dflash_head2_test\n");
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
