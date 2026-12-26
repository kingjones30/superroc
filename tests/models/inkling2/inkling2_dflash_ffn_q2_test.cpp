// DFlash2 fused producer+GEMV pilot): a draft-only
// Q2_K copy of an ffn_down weight (built from FP32 rows at load) dequantizes
// close to the source, and the head-shape WMMA GEMV pointed at the ffn shape
// (out rows = hidden, reduction = intermediate) matches the WMMA host oracle.
// Also prints the GEMV time when served ffn shape. No model file needed.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_ffn_q2_test built without HIP\n";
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
  std::uint32_t mant = half & 0x3FFU;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -14;
      while ((mant & 0x400U) == 0U) {
        mant <<= 1U;
        --e;
      }
      mant &= 0x3FFU;
      bits =
          sign | (static_cast<std::uint32_t>(e + 112) << 23U) | (mant << 13U);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits =
        sign | (static_cast<std::uint32_t>(exp + 112) << 23U) | (mant << 13U);
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Host dequant of one standard ggml block_q2_K row stream (84 bytes per
// 256 values: scales[16], qs[64], half d, half dmin).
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

// Host port of the plain (max-min)/3 Q2_K quantizer, scale rounding
// included, returning dequantized floats directly.
std::vector<float> PlainQ2Weights(const std::vector<float>& exact,
                                  std::uint32_t rows, std::uint32_t cols) {
  std::vector<float> out(exact.size());
  for (std::uint32_t row = 0; row < rows; ++row) {
    const float* src = exact.data() + static_cast<std::size_t>(row) * cols;
    float* dst = out.data() + static_cast<std::size_t>(row) * cols;
    for (std::uint32_t sb = 0; sb < cols / 256U; ++sb) {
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

// Host oracle for the int8 WMMA GEMV: activations quantized per 32 values,
// affine minimum term exact. Written from the Q2_K block layout.
std::vector<float> HostLogitsWmma(const std::vector<std::uint8_t>& w_q2,
                                  const std::vector<float>& x_rows,
                                  std::uint32_t rows, std::uint32_t out_dim,
                                  std::uint32_t red_dim) {
  const std::size_t row_bytes = (red_dim / 256U) * 84U;
  std::vector<float> out(static_cast<std::size_t>(rows) * out_dim);
  std::vector<float> xq(red_dim);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* x = x_rows.data() + static_cast<std::size_t>(r) * red_dim;
    for (std::uint32_t b = 0; b < red_dim / 32U; ++b) {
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
    for (std::uint32_t o = 0; o < out_dim; ++o) {
      const std::uint8_t* src =
          w_q2.data() + static_cast<std::size_t>(o) * row_bytes;
      double acc = 0.0;
      for (std::uint32_t sb = 0; sb < red_dim / 256U; ++sb) {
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
      out[static_cast<std::size_t>(r) * out_dim + o] = static_cast<float>(acc);
    }
  }
  return out;
}

void* Alloc(std::size_t bytes) {
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) {
    std::cout << "FAIL hip hipMalloc\n";
    g_fail = 1;
    return nullptr;
  }
  return p;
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

  constexpr std::uint32_t kOut = 512;
  constexpr std::uint32_t kRed = 512;
  constexpr std::uint32_t kRows = 3;

  // Synthetic ffn_down-like weight (out rows x red cols), FP32 source.
  std::vector<float> w_f(static_cast<std::size_t>(kOut) * kRed);
  for (float& v : w_f) {
    v = uni(rng);
  }
  std::fill_n(w_f.begin() + static_cast<std::size_t>(kOut - 2U) * kRed, kRed,
              0.0F);
  std::fill_n(w_f.begin() + static_cast<std::size_t>(kOut - 1U) * kRed, kRed,
              0.5F);
  std::vector<float> x_rows(static_cast<std::size_t>(kRows) * kRed);
  for (float& v : x_rows) {
    v = uni(rng);
  }

  const std::size_t q2_row_bytes = (kRed / 256U) * 84U;
  float* d_w = static_cast<float*>(Alloc(w_f.size() * sizeof(float)));
  void* d_q2 = Alloc(static_cast<std::size_t>(kOut) * q2_row_bytes);
  float* d_x = static_cast<float*>(Alloc(x_rows.size() * sizeof(float)));
  if (d_w == nullptr || d_q2 == nullptr || d_x == nullptr) {
    return 1;
  }
  if (hipMemcpy(d_w, w_f.data(), w_f.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(d_x, x_rows.data(), x_rows.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    std::cout << "FAIL hip H2D\n";
    return 1;
  }

  // 1. The FP32 -> Q2_K copy dequantizes close to the source.
  superroc::hip::kernels::LaunchDFlashQuantizeFp32ToQ2K(d_w, d_q2, kOut, kRed,
                                                        nullptr);
  if (hipDeviceSynchronize() != hipSuccess) {
    std::cout << "FAIL hip quantize fp32->q2k sync\n";
    return 1;
  }
  std::vector<std::uint8_t> w_q2(static_cast<std::size_t>(kOut) * q2_row_bytes);
  if (hipMemcpy(w_q2.data(), d_q2, w_q2.size(), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    std::cout << "FAIL hip D2H q2\n";
    return 1;
  }
  std::vector<float> w_approx(w_f.size());
  for (std::uint32_t row = 0; row < kOut; ++row) {
    DequantQ2K(w_q2.data() + static_cast<std::size_t>(row) * q2_row_bytes,
               w_approx.data() + static_cast<std::size_t>(row) * kRed, kRed);
  }
  double err2 = 0.0;
  double ref2 = 0.0;
  for (std::size_t i = 0; i < w_f.size(); ++i) {
    const double d =
        static_cast<double>(w_approx[i]) - static_cast<double>(w_f[i]);
    err2 += d * d;
    ref2 += static_cast<double>(w_f[i]) * static_cast<double>(w_f[i]);
  }
  const double rel_l2 = std::sqrt(err2 / ref2);
  const float* zero_row =
      w_approx.data() + static_cast<std::size_t>(kOut - 2U) * kRed;
  const float* const_row =
      w_approx.data() + static_cast<std::size_t>(kOut - 1U) * kRed;
  float zero_max = 0.0F;
  float const_err = 0.0F;
  for (std::uint32_t j = 0; j < kRed; ++j) {
    zero_max = std::max(zero_max, std::fabs(zero_row[j]));
    const_err = std::max(const_err, OrInf(std::fabs(const_row[j] - 0.5F)));
  }
  std::snprintf(nums, sizeof(nums),
                "rel_l2=%.4f (limit 0.35) zero_row_max=%.6f "
                "const_row_err=%.4f (limit 0.05)",
                rel_l2, zero_max, const_err);
  Report("fp32-to-q2k-close",
         rel_l2 < 0.35 && zero_max == 0.0F && const_err < 0.05F, nums);

  // 1b. The scale/min search must beat plain rounding on the same weights.
  const std::vector<float> w_plain = PlainQ2Weights(w_f, kOut, kRed);
  double plain_err2 = 0.0;
  for (std::size_t i = 0; i < w_f.size(); ++i) {
    const double d =
        static_cast<double>(w_plain[i]) - static_cast<double>(w_f[i]);
    plain_err2 += d * d;
  }
  const double plain_rel_l2 = std::sqrt(plain_err2 / ref2);
  std::snprintf(nums, sizeof(nums),
                "rel_l2=%.4f (limit 0.25) plain_rel_l2=%.4f ratio=%.3f "
                "(limit 0.90)",
                rel_l2, plain_rel_l2, rel_l2 / plain_rel_l2);
  Report("fp32-to-q2k-search-beats-plain",
         rel_l2 < 0.25 && rel_l2 < 0.90 * plain_rel_l2, nums);

  // 2. The head-shape WMMA GEMV pointed at the ffn shape matches the host
  //    WMMA oracle (same Q2 bytes, activation rounding included).
  const std::size_t scratch_bytes =
      superroc::hip::kernels::DFlashQ2KWmmaScratchBytes(kRed);
  void* d_scratch = Alloc(scratch_bytes);
  float* d_y = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kRows) * kOut * sizeof(float)));
  if (d_scratch == nullptr || d_y == nullptr) {
    return 1;
  }
  superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
      d_q2, d_x, d_y, kRows, kOut, kRed, d_scratch, scratch_bytes, nullptr);
  if (hipDeviceSynchronize() != hipSuccess) {
    std::cout << "FAIL hip wmma gemv sync\n";
    return 1;
  }
  std::vector<float> y_gemv(static_cast<std::size_t>(kRows) * kOut);
  if (hipMemcpy(y_gemv.data(), d_y, y_gemv.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    std::cout << "FAIL hip D2H y\n";
    return 1;
  }
  const std::vector<float> y_oracle =
      HostLogitsWmma(w_q2, x_rows, kRows, kOut, kRed);
  float worst_diff = 0.0F;
  for (std::size_t i = 0; i < y_gemv.size(); ++i) {
    worst_diff =
        std::max(worst_diff, OrInf(std::fabs(y_gemv[i] - y_oracle[i])));
  }
  std::snprintf(nums, sizeof(nums), "max_abs_diff=%.6f (limit 0.01)",
                worst_diff);
  Report("wmma-ffn-gemv-matches-oracle", worst_diff < 0.01F, nums);

  // 3. Serving-shape bench (info only): out 2304 x red 6912, 7 rows.
  constexpr std::uint32_t kSeatOut = 2304;
  constexpr std::uint32_t kSeatRed = 6912;
  constexpr std::uint32_t kSeatRows = 7;
  const std::size_t seat_q2_bytes =
      static_cast<std::size_t>(kSeatOut) * (kSeatRed / 256U) * 84U;
  const std::size_t seat_scratch_bytes =
      superroc::hip::kernels::DFlashQ2KWmmaScratchBytes(kSeatRed);
  void* d_seat_q2 = Alloc(seat_q2_bytes);
  float* d_seat_x = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kSeatRows) * kSeatRed * sizeof(float)));
  float* d_seat_y = static_cast<float*>(
      Alloc(static_cast<std::size_t>(kSeatRows) * kSeatOut * sizeof(float)));
  void* d_seat_scratch = Alloc(seat_scratch_bytes);
  if (d_seat_q2 == nullptr || d_seat_x == nullptr || d_seat_y == nullptr ||
      d_seat_scratch == nullptr) {
    return 1;
  }
  if (hipMemset(d_seat_q2, 0, seat_q2_bytes) != hipSuccess ||
      hipMemset(d_seat_x, 0,
                static_cast<std::size_t>(kSeatRows) * kSeatRed *
                    sizeof(float)) != hipSuccess) {
    std::cout << "FAIL hip seat memset\n";
    return 1;
  }
  superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
      d_seat_q2, d_seat_x, d_seat_y, kSeatRows, kSeatOut, kSeatRed,
      d_seat_scratch, seat_scratch_bytes, nullptr);
  if (hipDeviceSynchronize() != hipSuccess) {
    std::cout << "FAIL hip seat warmup sync\n";
    return 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  constexpr int kIters = 50;
  for (int i = 0; i < kIters; ++i) {
    superroc::hip::kernels::LaunchDFlashQ2KHeadGemvWmma(
        d_seat_q2, d_seat_x, d_seat_y, kSeatRows, kSeatOut, kSeatRed,
        d_seat_scratch, seat_scratch_bytes, nullptr);
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::cout << "FAIL hip seat bench sync\n";
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
  const double bytes =
      static_cast<double>(seat_q2_bytes) +
      static_cast<double>(kSeatRows) * kSeatRed * sizeof(float);
  std::snprintf(nums, sizeof(nums), "seat ffn q2-wmma %.3f ms (%.1f GB/s)", ms,
                bytes / ms / 1.0e6);
  Report("wmma-ffn-seat-bench", true, nums);

  std::cout << (g_fail == 0 ? "PASS inkling2_dflash_ffn_q2_test\n"
                            : "FAIL inkling2_dflash_ffn_q2_test\n");
  return g_fail;
}
#endif
