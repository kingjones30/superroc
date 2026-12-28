#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemm.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/fp4_f16.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/q4route74.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/order_rounding.hpp"
#include "tests/testing/parallel_ranges.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

std::vector<float> Floats(const std::vector<__half>& halves) {
  std::vector<float> out(halves.size());
  std::transform(halves.begin(), halves.end(), out.begin(),
                 [](__half h) { return __half2float(h); });
  return out;
}

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

template<typename T>
T* Upload(const std::vector<T>& host, std::size_t extra_bytes = 0) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + extra_bytes + 4096),
           "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

/// Packed expert weights plus their dequantized values [e][m][k].
struct Experts {
  std::vector<std::uint8_t> packed;
  std::vector<float> values;
};

/// Random Q4_K blocks with the real 6-bit scale/min packing.
Experts MakeQ4K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 144);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 144;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qs = blk + 16;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code = (qs[base] >> shift) & 0xF;
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_K blocks: the Q4_K header, 32 high-bit bytes, 128 nibble bytes.
Experts MakeQ5K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 176);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 176;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qh = blk + 16;
    for (int i = 0; i < 32; ++i) {
      qh[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    std::uint8_t* qs = blk + 48;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code =
          ((qs[base] >> shift) & 0xF) | (((qh[j % 32] >> sb32) & 1) << 4);
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_1 blocks: d, m, 32 high bits, 16 packed low nibbles.
Experts MakeQ5_1(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half mn = __float2half(Uniform(&seed, 0.5F));
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    const std::uint32_t qh = NextRandom(&seed);
    std::memcpy(blk + 4, &qh, 4);
    std::uint8_t* qs = blk + 8;
    for (int i = 0; i < 16; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      const int low = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
      const int code = low | (static_cast<int>((qh >> j) & 1U) << 4);
      w.values[b * 32 + j] = df * static_cast<float>(code) + mf;
    }
  }
  return w;
}

/// Q5_1 blocks quantized from Gaussian weights as llama.cpp's
/// quantize_row_q5_1 does (m = block minimum, d = (max - min) / 31), so the
/// dequantized values centre on zero like a model's weights.
Experts MakeQuantizedQ5_1(std::size_t e, std::size_t m, std::size_t k,
                          std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  constexpr float kTwoPi = 6.28318530717958647692F;
  for (std::size_t b = 0; b < blocks; ++b) {
    float x[32];
    for (float& v : x) {
      const float u1 =
          (static_cast<float>(NextRandom(&seed) >> 8) + 1.0F) / 16777217.0F;
      const float u2 = static_cast<float>(NextRandom(&seed) >> 8) / 16777216.0F;
      v = 0.02F * std::sqrt(-2.0F * std::log(u1)) * std::cos(kTwoPi * u2);
    }
    const float lo = *std::min_element(x, x + 32);
    const float hi = *std::max_element(x, x + 32);
    const float scale = (hi - lo) / 31.0F;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(scale);
    const __half mn = __float2half(lo);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    std::uint32_t qh = 0;
    std::uint8_t* qs = blk + 8;
    int codes[32];
    for (int j = 0; j < 32; ++j) {
      codes[j] = std::min(31, static_cast<int>((x[j] - lo) * inverse + 0.5F));
      qh |= static_cast<std::uint32_t>(codes[j] >> 4) << j;
    }
    for (int j = 0; j < 16; ++j) {
      qs[j] = static_cast<std::uint8_t>((codes[j] & 0xF) |
                                        ((codes[j + 16] & 0xF) << 4));
    }
    std::memcpy(blk + 4, &qh, 4);
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      w.values[b * 32 + j] = df * static_cast<float>(codes[j]) + mf;
    }
  }
  return w;
}

/// Random Q8_0 blocks: d and 32 signed codes.
Experts MakeQ8_0(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 34);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 34;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk, &d, 2);
    const float df = __half2float(d);
    for (int j = 0; j < 32; ++j) {
      const auto q = static_cast<std::int8_t>(NextRandom(&seed) & 0xFF);
      blk[2 + j] = static_cast<std::uint8_t>(q);
      w.values[b * 32 + j] = df * static_cast<float>(q);
    }
  }
  return w;
}

/// Random Q6_K blocks (210 bytes: ql[128], qh[64], scales[16], d).
/// Packs random 6-bit codes so w.values matches the Q6Value dequant
/// (d * scale[scale_index] * quant, quant in [-32, 31]).
Experts MakeQ6K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 210);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 210;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk + 208, &d, 2);
    const float df = __half2float(d);
    std::int8_t scales[16];
    for (int i = 0; i < 16; ++i) {
      int s = static_cast<int>(NextRandom(&seed) % 16) - 8;
      if (s == 0)
        s = 1;
      scales[i] = static_cast<std::int8_t>(s);
      blk[192 + i] = static_cast<std::uint8_t>(scales[i]);
    }
    std::uint8_t* ql = blk;
    std::uint8_t* qh = blk + 128;
    for (std::size_t half = 0; half < 2; ++half) {
      for (std::size_t lane = 0; lane < 32; ++lane) {
        std::uint8_t code[4];
        for (std::size_t seg = 0; seg < 4; ++seg) {
          const std::size_t index = half * 128 + seg * 32 + lane;
          const std::size_t scale_index = half * 8 + lane / 16 + seg * 2;
          const int quant = static_cast<int>(NextRandom(&seed) % 64) - 32;
          code[seg] = static_cast<std::uint8_t>(quant + 32);
          w.values[b * 256 + index] = df *
                                      static_cast<float>(scales[scale_index]) *
                                      static_cast<float>(quant);
        }
        ql[half * 64 + lane] = static_cast<std::uint8_t>(
            (code[0] & 0x0FU) | ((code[2] & 0x0FU) << 4U));
        ql[half * 64 + 32 + lane] = static_cast<std::uint8_t>(
            (code[1] & 0x0FU) | ((code[3] & 0x0FU) << 4U));
        qh[half * 32 + lane] = static_cast<std::uint8_t>(
            ((code[0] >> 4U) & 0x03U) | (((code[1] >> 4U) & 0x03U) << 2U) |
            (((code[2] >> 4U) & 0x03U) << 4U) |
            (((code[3] >> 4U) & 0x03U) << 6U));
      }
    }
  }
  return w;
}

struct Result {
  double vs_mmq;
  double vs_ref;
  double mmq_vs_ref;
  double scale;
  double mmq_sq_error = 0.0;
  double ref_sq = 0.0;
  double cosine = 0.0;
};

const char* TypeName(q::WeightType type) {
  return type == q::WeightType::kQ4_K   ? "Q4_K"
         : type == q::WeightType::kQ5_K ? "Q5_K"
         : type == q::WeightType::kQ5_1 ? "Q5_1"
                                        : "Q8_0";
}

/// Runs the MMQ tier and the F16 route over the same routing and reports
/// the worst absolute errors of the F16 route against the tier and against
/// an F64 reference over the dequantized weights (the tier's own F64 gap is
/// its activation quantization).
Result Run(q::WeightType type, std::size_t n_tokens, std::size_t used,
           std::size_t experts, std::size_t m, std::size_t k,
           std::uint32_t seed, std::uint32_t tile_rows = 48,
           float input_scale = 2.0F) {
  const Experts w =
      type == q::WeightType::kQ4_K   ? MakeQ4K(experts, m, k, seed)
      : type == q::WeightType::kQ5_K ? MakeQ5K(experts, m, k, seed)
      : type == q::WeightType::kQ5_1 ? MakeQ5_1(experts, m, k, seed)
                                     : MakeQ8_0(experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  // Skewed top-k without replacement: the low experts see most rows.
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, input_scale);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::uint32_t max_bucket = 0;
  for (std::uint32_t c : counts) {
    max_bucket = std::max(max_bucket, (c + 15u) / 16u * 16u);
  }

  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::vector<float> zero_out(slots * m, 0.0F);
  float* d_mmq = Upload(zero_out);

  const auto mmq_raw = type == q::WeightType::kQ4_K   ? qfn_mmq_q4_K_moe_raw
                       : type == q::WeightType::kQ5_K ? qfn_mmq_q5_K_moe_raw
                       : type == q::WeightType::kQ5_1 ? qfn_mmq_q5_1_moe_raw
                                                      : qfn_mmq_q8_0_moe_raw;
  const int rc =
      mmq_raw(d_w, d_x, d_ids, d_mmq, static_cast<int>(m), static_cast<int>(k),
              static_cast<int>(n_tokens), static_cast<int>(experts),
              static_cast<int>(used), nullptr);
  if (rc != 0) {
    throw std::runtime_error("MMQ routed GEMM failed");
  }
  // The F16 route over the same assignments: F16 activation rows and the
  // host-built tile map. `used == 1` (the down projection's view) gathers
  // slot rows; the gate/up view gathers tokens.
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  const auto bounds = Download(d_bounds, experts + 1);
  const auto token_rows = Download(d_rows_token, compact);
  const auto slot_rows = Download(d_rows_slot, compact);
  std::vector<bool> seen(slots, false);
  for (std::size_t e = 0; e < experts; ++e) {
    for (auto row = bounds[e]; row < bounds[e + 1]; ++row) {
      const auto slot = slot_rows[row];
      if (static_cast<std::uint32_t>(row - bounds[e]) >= counts[e]) {
        if (slot != -1 || token_rows[row] != -1)
          throw std::runtime_error(
              "routed padding retained a stale assignment");
      } else {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots || seen[slot] ||
            ids[slot] != static_cast<std::int32_t>(e) ||
            token_rows[row] != slot / static_cast<std::int32_t>(used))
          throw std::runtime_error("routed compaction lost an assignment");
        seen[slot] = true;
      }
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::runtime_error("routed compaction omitted a slot");
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t j = 0; j < (padded + tile_rows - 1) / tile_rows; ++j) {
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
  }
  __half* d_x_half = nullptr;
  CheckHip(hipMalloc(&d_x_half, x_half.size() * sizeof(__half)),
           "exact F16 input allocation");
  CheckHip(hipMemcpy(d_x_half, x_half.data(), x_half.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "F16 input upload");
  std::int32_t* d_tiles = Upload(tiles);
  float* d_f16 = Upload(zero_out);
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), tile_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM rejected the shape");
  }
  // The F16-output route (the up and down projections' rows) must match
  // the F32 output to F16 rounding.
  constexpr std::size_t kHalfGuard = 16;
  const __half half_guard = __float2half(123.0F);
  __half* d_f16_half =
      Upload(std::vector<__half>(slots * m + kHalfGuard, half_guard));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), tile_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, nullptr,
                        d_f16_half, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM (F16 out) rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "routed GEMMs");
  const auto mmq = Download(d_mmq, slots * m);
  const auto f16 = Download(d_f16, slots * m);
  const auto f16_half = Download(d_f16_half, slots * m);
  if (tile_rows == 64) {
    std::vector<std::int32_t> narrow_tiles;
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + 47u) / 48u; ++j) {
        narrow_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
      }
    }
    auto* d_narrow_tiles = Upload(narrow_tiles);
    if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_narrow_tiles,
                          static_cast<std::uint32_t>(narrow_tiles.size()), 48,
                          d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                          nullptr, m, k, nullptr)) {
      throw std::runtime_error("routed reference tile rejected");
    }
    CheckHip(hipDeviceSynchronize(), "routed tile comparison");
    const auto narrow = Download(d_f16, slots * m);
    if (std::memcmp(narrow.data(), f16.data(), f16.size() * sizeof(float)) !=
        0) {
      throw std::runtime_error("routed tile widths change output bits");
    }
    CheckHip(hipFree(d_narrow_tiles), "free reference tiles");
  }
  for (std::size_t i = 0; i < slots * m; ++i) {
    const __half expected = __float2half(f16[i]);
    if (std::memcmp(&expected, &f16_half[i], sizeof(__half)) != 0) {
      throw std::runtime_error("routed F16 output changed rounding");
    }
  }
  const auto half_tail = Download(d_f16_half + slots * m, kHalfGuard);
  for (__half value : half_tail) {
    if (std::memcmp(&value, &half_guard, sizeof(__half)) != 0)
      throw std::runtime_error("routed F16 output overwrote its guard");
  }

  if (tile_rows == 48 &&
      (type == q::WeightType::kQ4_K || type == q::WeightType::kQ5_K)) {
    // Different gate/up weights, with the up scale small enough that these
    // deliberately large synthetic weights do not overflow the F16 output.
    auto up = w.packed;
    const std::size_t block_bytes = type == q::WeightType::kQ4_K ? 144 : 176;
    for (std::size_t b = 0; b < up.size(); b += block_bytes) {
      for (std::size_t offset : {0U, 2U}) {
        __half scale;
        std::memcpy(&scale, up.data() + b + offset, sizeof(scale));
        scale = __float2half(__half2float(scale) / 1024.0F);
        std::memcpy(up.data() + b + offset, &scale, sizeof(scale));
      }
    }
    auto* d_up = Upload(up);
    __half* d_pair = nullptr;
    CheckHip(hipMalloc(&d_pair, (slots * m + kHalfGuard) * sizeof(__half)),
             "paired output allocation");
    const std::vector<__half> pair_initial(slots * m + kHalfGuard, half_guard);
    CheckHip(
        hipMemcpy(d_pair, pair_initial.data(),
                  pair_initial.size() * sizeof(__half), hipMemcpyHostToDevice),
        "paired output upload");
    if (!q::RoutedF16Gemm(d_up, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, d_f16, nullptr,
                          d_f16_half, m, k, nullptr)) {
      throw std::runtime_error("separate routed SwiGLU launch failed");
    }
    const auto separate = Download(d_f16_half, slots * m);
    {
      constexpr std::uint32_t pair_rows = 128;
      std::vector<std::int32_t> gate_tiles;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + pair_rows - 1) / pair_rows;
             ++j) {
          gate_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        }
      }
      auto* d_gate_tiles = Upload(gate_tiles);
      auto launch_pair = [&] {
        if (!q::RoutedGatedF16Gemm(
                d_w, d_up, type, d_x_half, d_gate_tiles,
                static_cast<std::uint32_t>(gate_tiles.size()), d_bounds,
                d_rows_token, d_rows_slot, d_pair, m, k, nullptr)) {
          throw std::runtime_error("paired routed SwiGLU launch failed");
        }
      };
      // The paired launch must write the whole output itself; stale results
      // can hide an incomplete launch grid.
      CheckHip(hipMemcpy(d_pair, pair_initial.data(),
                         pair_initial.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "paired output reset");
      launch_pair();
      const auto paired = Download(d_pair, slots * m);
      const std::size_t outside = superroc::test::FirstOutsideOrderRounding(
          Floats(separate), Floats(paired));
      if (outside < separate.size()) {
        throw std::runtime_error(
            "paired routed SwiGLU differs at " + std::to_string(outside) +
            ": " + std::to_string(__half2float(separate[outside])) + " vs " +
            std::to_string(__half2float(paired[outside])));
      }
      const auto guard = Download(d_pair + slots * m, kHalfGuard);
      if (std::memcmp(guard.data(), pair_initial.data() + slots * m,
                      kHalfGuard * sizeof(__half)) != 0)
        throw std::runtime_error("paired output overwrote its guard");
      launch_pair();
      const auto replay = Download(d_pair, slots * m);
      if (std::memcmp(paired.data(), replay.data(),
                      paired.size() * sizeof(__half)) != 0) {
        throw std::runtime_error("paired routed SwiGLU replay changed bits");
      }
      // The prompt pass's split: every bucket's last 1..64 rows on 64-token
      // tiles, the rest on 128-token tiles. Same bits as whole tiles.
      std::vector<std::int32_t> wide, tail;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + 63) / 128; ++j)
          wide.push_back(static_cast<std::int32_t>(e | (j << 16)));
        const std::uint32_t rest = counts[e] % 128;
        if (rest >= 1 && rest <= 64)
          tail.push_back(
              static_cast<std::int32_t>(e | ((counts[e] / 128 * 2) << 16)));
      }
      CheckHip(hipMemcpy(d_pair, pair_initial.data(),
                         pair_initial.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "split output reset");
      for (const int rows : {128, 64}) {
        const auto& list = rows == 128 ? wide : tail;
        if (list.empty())
          continue;
        auto* d_list = Upload(list);
        if (!q::RoutedGatedF16Gemm(d_w, d_up, type, d_x_half, d_list,
                                   static_cast<std::uint32_t>(list.size()),
                                   d_bounds, d_rows_token, d_rows_slot, d_pair,
                                   m, k, nullptr, 1, rows))
          throw std::runtime_error("split routed SwiGLU launch failed");
        CheckHip(hipDeviceSynchronize(), "split routed SwiGLU");
        CheckHip(hipFree(d_list), "split tile map free");
      }
      const auto split = Download(d_pair, slots * m + kHalfGuard);
      if (std::memcmp(paired.data(), split.data(),
                      paired.size() * sizeof(__half)) != 0 ||
          std::memcmp(split.data() + slots * m, pair_initial.data() + slots * m,
                      kHalfGuard * sizeof(__half)) != 0)
        throw std::runtime_error("split gate/up tiles changed output bits");
      std::cout << "split gate/up tiles exact: " << wide.size() << " wide, "
                << tail.size() << " tail\n";
      CheckHip(hipFree(d_gate_tiles), "paired tile map free");
    }
    CheckHip(hipFree(d_up), "paired up free");
    CheckHip(hipFree(d_pair), "paired output free");
  }

  Result r{0.0, 0.0, 0.0, 0.0};
  const std::vector<double> refs = superroc::test::RoutedReferences(
      w.values.data(), ids, used, m, k, x.data());
  for (std::size_t s = 0; s < slots; ++s) {
    for (std::size_t row = 0; row < m; ++row) {
      const double ref = refs[s * m + row];
      const float f = f16[s * m + row];
      if (!std::isfinite(f)) {
        throw std::runtime_error("routed F16 output is not finite");
      }
      const float v = mmq[s * m + row];
      r.vs_mmq =
          std::max(r.vs_mmq, OrInf(std::abs(static_cast<double>(v - f))));
      r.vs_ref = std::max(r.vs_ref, OrInf(std::abs(ref - f)));
      r.mmq_vs_ref = std::max(r.mmq_vs_ref, OrInf(std::abs(ref - v)));
      r.scale = std::max(r.scale, std::abs(ref));
      r.mmq_sq_error += (ref - v) * (ref - v);
      r.ref_sq += ref * ref;
    }
  }
  std::cout << TypeName(type) << " routed n=" << n_tokens << " used=" << used
            << " E=" << experts << " m=" << m << " k=" << k
            << ": worst |F16 - MMQ| " << r.vs_mmq << ", worst |F16 - F64| "
            << r.vs_ref << ", worst |MMQ - F64| " << r.mmq_vs_ref
            << ", MMQ NMSE " << r.mmq_sq_error / r.ref_sq << " (scale "
            << r.scale << ", widest bucket " << max_bucket << ")\n";
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_x),
                  static_cast<void*>(d_ids), static_cast<void*>(d_counts),
                  static_cast<void*>(d_bounds), static_cast<void*>(d_cursors),
                  static_cast<void*>(d_rows_token),
                  static_cast<void*>(d_rows_slot), static_cast<void*>(d_mmq),
                  static_cast<void*>(d_x_half), static_cast<void*>(d_tiles),
                  static_cast<void*>(d_f16), static_cast<void*>(d_f16_half)}) {
    (void)hipFree(p);
  }
  return r;
}

bool Ok(const Result& r) {
  // The tier quantizes the activations to 8 bits per 32-wide block, the F16
  // route rounds them (and the dequantized weights) to F16, so the two
  // agree to the tier's quantization; the F16 route sits well inside it.
  return r.vs_mmq < 1e-2 * r.scale && r.vs_ref < 2e-3 * r.scale &&
         r.mmq_vs_ref < 1e-2 * r.scale;
}

/// The activations as quantize_q8_1 hands them to the dot products: each
/// 32-wide block becomes its F16 scale times the rounded codes.
std::vector<float> Q8_1Activations(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      amax = std::max(amax, std::abs(x[i]));
    const float d = amax / 127.0F;
    const float dh = __half2float(__float2half(d));
    for (std::size_t i = b; i < b + 32; ++i)
      out[i] = amax == 0.0F ? 0.0F : dh * std::round(x[i] / d);
  }
  return out;
}

/// Reports the vector tier (decode and verify widths) against F64 dots over
/// the dequantized weights, for the gate/up (640 x 2560) and down
/// (2560 x 640) shapes: with the exact activations (the tier's error is its
/// activation quantization, so this reports rather than gates) and with the
/// q8_1 activations it consumes (ggml's q8_1 contract; only F16 scale and sum
/// rounding remain). "Q5_1 quantized" blocks centre like a model's weights.
void ReportVectorAccuracy() {
  constexpr int experts = 8;
  struct Case {
    q::WeightType type;
    bool quantized;
  };
  for (const bool down : {false, true}) {
    const int rows = down ? 2560 : 640;
    const int cols = down ? 640 : 2560;
    const int used = down ? 1 : 2;
    const std::vector<Case> cases =
        down ? std::vector<Case>{{q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}}
             : std::vector<Case>{{q::WeightType::kQ4_K, false},
                                 {q::WeightType::kQ5_K, false},
                                 {q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}};
    for (const auto [type, quantized] : cases) {
      for (const int n : {1, 4, 8}) {
        const std::uint32_t seed =
            0x7EC70000U + 256U * static_cast<int>(type) + (down ? 64U : 0U) + n;
        const Experts w =
            quantized ? MakeQuantizedQ5_1(experts, rows, cols, seed)
            : type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_K ? MakeQ5K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_1
                ? MakeQ5_1(experts, rows, cols, seed)
                : MakeQ8_0(experts, rows, cols, seed);
        std::uint32_t state = seed ^ 0xA5A5A5A5U;
        std::vector<float> x(static_cast<std::size_t>(n) * cols);
        for (float& v : x)
          v = Uniform(&state, 2.0F);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
        for (std::size_t i = 0; i < ids.size(); ++i)
          ids[i] = static_cast<std::int32_t>((3 * i + 1) % experts);
        auto* dw = Upload(w.packed);
        auto* dx = Upload(x);
        auto* di = Upload(ids);
        auto* dout = Upload(std::vector<float>(ids.size() * rows, 0.0F));
        if (qfn_mmq_moe_vec(static_cast<int>(type), dw, dx, di, dout, rows,
                            cols, n, experts, used, nullptr))
          throw std::runtime_error("vector accuracy launch failed");
        const auto out = Download(dout, ids.size() * rows);
        const auto xq = Q8_1Activations(x);
        double worst = 0.0, error = 0.0, norm = 0.0;
        double worst_q = 0.0, error_q = 0.0;
        const std::vector<double> refs = superroc::test::RoutedReferences(
            w.values.data(), ids, used, rows, cols, x.data());
        const std::vector<double> refs_q = superroc::test::RoutedReferences(
            w.values.data(), ids, used, rows, cols, xq.data());
        for (std::size_t s = 0; s < ids.size(); ++s) {
          for (int row = 0; row < rows; ++row) {
            const double ref = refs[s * rows + row];
            const double ref_q = refs_q[s * rows + row];
            const double e = ref - out[s * rows + row];
            const double eq = ref_q - out[s * rows + row];
            worst = std::max(worst, OrInf(std::abs(e)));
            worst_q = std::max(worst_q, OrInf(std::abs(eq)));
            error += e * e;
            error_q += eq * eq;
            norm += ref * ref;
          }
        }
        std::cout << TypeName(type) << (quantized ? " quantized" : "")
                  << " vector n=" << n << " m=" << rows << " k=" << cols
                  << ": worst |vector - F64| " << worst << ", NMSE "
                  << error / norm << "; against the q8_1 activations: worst "
                  << worst_q << ", NMSE " << error_q / norm << '\n';
        for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                        static_cast<void*>(di), static_cast<void*>(dout)})
          (void)hipFree(p);
      }
    }
  }
}

void CheckVectorGrouping(bool down = false) {
  constexpr int experts = 8;
  const int cols = down ? 640 : 2560;
  const int tokens = down ? 640 : 64;
  const int used = down ? 1 : 3;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats =
      down ? std::vector{q::WeightType::kQ5_1, q::WeightType::kQ8_0}
           : std::vector{q::WeightType::kQ4_K, q::WeightType::kQ5_K,
                         q::WeightType::kQ5_1, q::WeightType::kQ8_0};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  // Mix ordinary and small activations: saturated SwiGLU alone misses
  // rounding changes that appear in real predictor inputs.
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, !down && (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] =
          j == 1 || (down && t % 11 == 1) ? -1 : (t + j) % experts;
  if (!down) {
    // Exercise both repeated experts across tokens and duplicate slots
    // within one token; each output must retain its original slot.
    ids[2] = ids[0];
    ids[6 * used + 2] = ids[6 * used];
  }
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  for (int rows : {down ? 2560 : 64, down ? 2561 : 65}) {
    std::vector<Experts> weights, paired_weights;
    if (down) {
      weights = {MakeQ5_1(experts, rows, cols, 17),
                 MakeQ8_0(experts, rows, cols, 23)};
      paired_weights = {MakeQ5_1(experts, rows, cols, 79),
                        MakeQ8_0(experts, rows, cols, 83)};
    } else {
      weights = {
          MakeQ4K(experts, rows, cols, 11), MakeQ5K(experts, rows, cols, 13),
          MakeQ5_1(experts, rows, cols, 17), MakeQ8_0(experts, rows, cols, 23)};
      paired_weights = {
          MakeQ4K(experts, rows, cols, 71), MakeQ5K(experts, rows, cols, 73),
          MakeQ5_1(experts, rows, cols, 79), MakeQ8_0(experts, rows, cols, 83)};
    }
    const std::size_t count = tokens * used * rows;
    const std::vector<float> dirty(count + 2 * guard, poison);
    auto* scalar = Upload(dirty);
    auto* batch = Upload(dirty);
    auto* paired_scalar = Upload(dirty);
    auto* paired_batch = Upload(dirty);
    const auto check_output = [&](const float* device, int n) {
      const auto output = Download(device, dirty.size());
      for (std::size_t i = 0; i < output.size(); ++i) {
        if (i < guard || i >= guard + n * used * rows) {
          if (output[i] != poison)
            throw std::runtime_error("routed vector output guard changed");
          continue;
        }
        const std::size_t slot = (i - guard) / rows;
        const bool zero =
            ids[slot] < 0 || (ids[slot] == 0 && (i - guard) % rows == 0);
        if (!std::isfinite(output[i]) || output[i] == poison ||
            (zero && output[i] != 0.0F))
          throw std::runtime_error("routed vector did not write a valid row");
      }
      return output;
    };
    for (std::size_t f = 0; f < weights.size(); ++f) {
      // Every format starts with an F16 scale. A nonfinite projection must
      // still produce zero, just as an inactive expert does.
      const __half infinite_scale = __float2half(INFINITY);
      std::memcpy(weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      std::memcpy(paired_weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      auto* wb = Upload(paired_weights[f].packed);
      auto* w = Upload(weights[f].packed);
      CheckHip(hipMemcpy(scalar, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison scalar output");
      for (int t = 0; t < tokens; ++t)
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx + t * cols,
                            di + t * used, scalar + guard + t * used * rows,
                            rows, cols, 1, experts, used, nullptr))
          throw std::runtime_error("scalar routed vector launch failed");
      const auto reference = check_output(scalar, tokens);
      CheckHip(hipMemcpy(paired_scalar, dirty.data(),
                         dirty.size() * sizeof(float), hipMemcpyHostToDevice),
               "poison paired reference");
      if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), wb, dx, di,
                          paired_scalar + guard, rows, cols, tokens, experts,
                          used, nullptr))
        throw std::runtime_error("paired reference projection failed");
      const auto reference_b = check_output(paired_scalar, tokens);
      const auto widths =
          down ? std::vector{2,  3,  4,  7,  8,   10,  20, 21,
                             30, 40, 79, 80, 160, 319, 640}
               : std::vector{2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 64};
      for (int n : widths) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison batched output");
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                            batch + guard, rows, cols, n, experts, used,
                            nullptr))
          throw std::runtime_error("batched routed vector launch failed");
        const auto output = check_output(batch, n);
        if (std::memcmp(reference.data() + guard, output.data() + guard,
                        n * used * rows * sizeof(float)) != 0)
          throw std::runtime_error("routed vector grouping changed format " +
                                   std::to_string(f) + " width " +
                                   std::to_string(n));
      }
      for (int n : {1, 4, 7}) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison paired gate");
        CheckHip(hipMemcpy(paired_batch, dirty.data(),
                           dirty.size() * sizeof(float), hipMemcpyHostToDevice),
                 "poison paired up");
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                            batch + guard, rows, cols, n, experts, used,
                            nullptr, wb, paired_batch + guard))
          throw std::runtime_error("paired vector projection failed");
        const auto gate = check_output(batch, n);
        const auto up = check_output(paired_batch, n);
        const std::size_t bytes = n * used * rows * sizeof(float);
        if (std::memcmp(reference.data() + guard, gate.data() + guard, bytes) ||
            std::memcmp(reference_b.data() + guard, up.data() + guard, bytes))
          throw std::runtime_error(
              "paired vector differs from separate projections");
      }
      if (formats[f] == q::WeightType::kQ4_K ||
          formats[f] == q::WeightType::kQ5_K ||
          formats[f] == q::WeightType::kQ8_0) {
        // Compare the fused vector path with the original GPU SwiGLU too:
        // inactive experts, nonfinite scales and a ragged last row must
        // retain their exact values and output guards.
        q::Swiglu(scalar + guard, paired_scalar + guard, count, nullptr);
        const auto gated_reference = Download(scalar, dirty.size());
        const auto gated_widths =
            !down && formats[f] == q::WeightType::kQ4_K
                ? std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 31, 32, 33, 64}
                : std::vector{1, 2, 3, 4, 5, 6, 7, 8};
        for (int n : gated_widths) {
          CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                             hipMemcpyHostToDevice),
                   "poison gated output");
          if (qfn_mmq_moe_gated_vec(static_cast<int>(formats[f]), w, wb, dx, di,
                                    batch + guard, rows, cols, n, experts, used,
                                    nullptr))
            throw std::runtime_error("gated vector launch failed");
          const auto gated = check_output(batch, n);
          if (std::memcmp(gated_reference.data() + guard, gated.data() + guard,
                          n * used * rows * sizeof(float)) != 0) {
            for (int i = 0; i < n * used * rows; ++i) {
              if (std::memcmp(&gated_reference[guard + i], &gated[guard + i],
                              sizeof(float)) != 0) {
                std::cerr << "first changed slot/row=" << i
                          << " expected=" << std::hexfloat
                          << gated_reference[guard + i]
                          << " actual=" << gated[guard + i] << std::defaultfloat
                          << '\n';
                break;
              }
            }
            throw std::runtime_error(
                "gated vector changed SwiGLU output for format " +
                std::to_string(f) + " width " + std::to_string(n) +
                (down ? " down rows" : " gate rows"));
          }
        }
      }
      CheckHip(hipFree(wb), "paired weight free");
      CheckHip(hipFree(w), "grouping weight free");
    }
    CheckHip(hipFree(scalar), "scalar output free");
    CheckHip(hipFree(batch), "batch output free");
    CheckHip(hipFree(paired_scalar), "paired reference free");
    CheckHip(hipFree(paired_batch), "paired output free");
  }
  CheckHip(hipFree(dx), "grouping input free");
  CheckHip(hipFree(di), "grouping IDs free");
}

void CheckPairedMmq() {
  constexpr int experts = 8, rows = 64, cols = 512, tokens = 65, used = 3;
  const auto a = MakeQ4K(experts, rows, cols, 11);
  const auto b = MakeQ4K(experts, rows, cols, 23);
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] = (t + j) % experts;
  auto* wa = Upload(a.packed);
  auto* wb = Upload(b.packed);
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  const std::vector<float> zeros(tokens * used * rows);
  auto* ra = Upload(zeros);
  auto* rb = Upload(zeros);
  auto* pa = Upload(zeros);
  auto* pb = Upload(zeros);
  if (qfn_mmq_q4_K_moe_raw(wa, dx, di, ra, rows, cols, tokens, experts, used,
                           nullptr) ||
      qfn_mmq_q4_K_moe_raw(wb, dx, di, rb, rows, cols, tokens, experts, used,
                           nullptr) ||
      qfn_mmq_q4_K_moe_pair_unique(wa, wb, dx, di, pa, pb, rows, cols, tokens,
                                   experts, used, nullptr)) {
    throw std::runtime_error("paired MMQ launch failed");
  }
  const bool equal = Download(ra, zeros.size()) == Download(pa, zeros.size()) &&
                     Download(rb, zeros.size()) == Download(pb, zeros.size());
  for (void* ptr :
       {static_cast<void*>(wa), static_cast<void*>(wb), static_cast<void*>(dx),
        static_cast<void*>(di), static_cast<void*>(ra), static_cast<void*>(rb),
        static_cast<void*>(pa), static_cast<void*>(pb)})
    CheckHip(hipFree(ptr), "paired MMQ free");
  if (!equal)
    throw std::runtime_error("paired MMQ differs from separate projections");
}

/// The paired gate/up K loop runs 256 K elements per pass with no tail, so
/// both paired entry points refuse FP4 at k % 64 == 0 but k % 256 != 0 (the
/// loop would add the last K pair again) and still take k % 256 == 0. Empty
/// buckets keep any accepted launch from touching rows.
void CheckPairedK256Contract() {
  constexpr std::size_t m = 128;
  auto* d_buf = Upload(std::vector<std::uint8_t>(1 << 20, 0));
  auto* d_ids = Upload(std::vector<std::int32_t>(1024, 0));
  auto* d_out = Upload(std::vector<__half>(m * 128, __float2half(0.0F)));
  const auto* x = reinterpret_cast<const __half*>(d_buf);
  for (auto type :
       {q::WeightType::kQ4_0_ROCMFP4, q::WeightType::kQ4_0_ROCMFP4_FAST}) {
    for (std::size_t k : {320U, 384U, 448U, 2880U}) {
      if (q::RoutedGatedF16Gemm(d_buf, d_buf, type, x, d_ids, 1, d_ids, d_ids,
                                d_ids, d_out, m, k, nullptr) ||
          q::RoutedGatedF16Gemm(d_buf, d_buf, type, x, d_ids, 1, d_ids, d_ids,
                                d_ids, d_out, m, k, nullptr, 1, 128, true, 0.0F,
                                0.0F, 0, 128) ||
          q::RoutedGatedF16GemmPacked(d_buf, d_buf, type, x, d_ids, 1, d_ids,
                                      d_ids, d_ids, d_out, m, k, nullptr, 128,
                                      false, 0.0F, 0.0F) ||
          q::RoutedGatedF16GemmPacked(d_buf, d_buf, type, x, d_ids, 1, d_ids,
                                      d_ids, d_ids, d_out, m, k, nullptr, 64,
                                      true, 0.0F, 0.0F, 256)) {
        throw std::runtime_error("paired FP4 accepted k=" + std::to_string(k) +
                                 " (k % 256 != 0)");
      }
    }
    if (!q::RoutedGatedF16Gemm(d_buf, d_buf, type, x, d_ids, 1, d_ids, d_ids,
                               d_ids, d_out, m, 256, nullptr) ||
        !q::RoutedGatedF16GemmPacked(d_buf, d_buf, type, x, d_ids, 1, d_ids,
                                     d_ids, d_ids, d_out, m, 256, nullptr, 128,
                                     false, 0.0F, 0.0F)) {
      throw std::runtime_error("paired FP4 refused k=256");
    }
  }
  CheckHip(hipDeviceSynchronize(), "paired K contract");
  for (void* ptr : {static_cast<void*>(d_buf), static_cast<void*>(d_ids),
                    static_cast<void*>(d_out)})
    CheckHip(hipFree(ptr), "paired K contract free");
}

/// Q6_K MoE coverage at the 35B-A3B expert shapes: gate/up M=512 K=2048 and
/// down M=2048 K=512. moe_vec and moe_gated_vec at tokens 1,4,8 (same
/// bit-exact harness as Q4_K/Q5_K in CheckVectorGrouping: scalar vs batched,
/// gated vs SwiGLU) and moe_raw at tokens 64 (same Ok tolerance as Run:
/// worst |MMQ-F64| < 1e-2 * scale, NMSE reported).
void CheckQ6KMoE() {
  constexpr int kType = 14;  // ggml GGML_TYPE_Q6_K, == core::GgmlType::kQ6_K
  constexpr int kExperts = 8;
  constexpr int kUsed = 2;
  for (const bool down : {false, true}) {
    const int m = down ? 2048 : 512;
    const int k = down ? 512 : 2048;
    const int used = down ? 1 : kUsed;
    for (const int n : {1, 4, 8}) {
      const std::uint32_t seed =
          static_cast<std::uint32_t>(0x6B6000U + (down ? 0x100U : 0U) + n);
      const Experts w = MakeQ6K(kExperts, m, k, seed);
      const Experts w2 = MakeQ6K(kExperts, m, k, seed ^ 0x9E3779B9U);
      std::uint32_t st = seed ^ 0xA5A5A5A5U;
      std::vector<float> x(static_cast<std::size_t>(n) * k);
      for (float& v : x)
        v = Uniform(&st, 2.0F);
      std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
      for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<std::int32_t>((3 * i + 1) % kExperts);
      auto* dw = Upload(w.packed);
      auto* dw2 = Upload(w2.packed);
      auto* dx = Upload(x);
      auto* di = Upload(ids);
      const std::size_t slots = static_cast<std::size_t>(n) * used;
      auto* dout = Upload(std::vector<float>(slots * m, 0.0F));
      auto* gout = Upload(std::vector<float>(slots * m, 0.0F));
      if (qfn_mmq_moe_vec(kType, dw, dx, di, dout, m, k, n, kExperts, used,
                          nullptr))
        throw std::runtime_error("Q6_K moe_vec launch failed");
      CheckHip(hipDeviceSynchronize(), "Q6_K moe_vec");
      const auto out = Download(dout, slots * m);
      // Scalar (per-token) reference: bit-exact vs the batched call.
      for (int t = 0; t < n; ++t) {
        auto* sref = Upload(std::vector<float>(used * m, 0.0F));
        if (qfn_mmq_moe_vec(kType, dw, dx + t * k, di + t * used, sref, m, k, 1,
                            kExperts, used, nullptr))
          throw std::runtime_error("Q6_K scalar moe_vec launch failed");
        CheckHip(hipDeviceSynchronize(), "Q6_K scalar moe_vec");
        const auto s = Download(sref, used * m);
        for (int i = 0; i < used * m; ++i) {
          if (std::memcmp(&s[i], &out[t * used * m + i], sizeof(float)) != 0)
            throw std::runtime_error("Q6_K batched moe_vec differs");
        }
        CheckHip(hipFree(sref), "Q6_K scalar free");
      }
      // F64 reference over the dequantized weights (same tolerance as Run).
      double scale = 0.0, sq_err = 0.0, ref_sq = 0.0, worst = 0.0;
      const std::vector<double> refs = superroc::test::RoutedReferences(
          w.values.data(), ids, used, m, k, x.data());
      for (std::size_t s = 0; s < slots; ++s) {
        for (int row = 0; row < m; ++row) {
          const double ref = refs[s * m + row];
          const double e = ref - out[s * m + row];
          worst = std::max(worst, OrInf(std::abs(e)));
          sq_err += e * e;
          ref_sq += ref * ref;
          scale = std::max(scale, std::abs(ref));
        }
      }
      std::cout << "Q6_K " << (down ? "down" : "gate/up") << " moe_vec n=" << n
                << " m=" << m << " k=" << k << ": worst " << worst << ", NMSE "
                << sq_err / ref_sq << " (scale " << scale << ")\n";
      if (!(worst < 1e-2 * scale))
        throw std::runtime_error("Q6_K moe_vec exceeds Run tolerance");
      // Gated vector vs GPU SwiGLU over the separate projections (same
      // device-side harness as CheckVectorGrouping: bit-exact).
      if (qfn_mmq_moe_gated_vec(kType, dw, dw2, dx, di, gout, m, k, n, kExperts,
                                used, nullptr))
        throw std::runtime_error("Q6_K moe_gated_vec launch failed");
      CheckHip(hipDeviceSynchronize(), "Q6_K moe_gated_vec");
      const auto gated = Download(gout, slots * m);
      auto* gref = Upload(std::vector<float>(slots * m, 0.0F));
      auto* uref = Upload(std::vector<float>(slots * m, 0.0F));
      if (qfn_mmq_moe_vec(kType, dw, dx, di, gref, m, k, n, kExperts, used,
                          nullptr) ||
          qfn_mmq_moe_vec(kType, dw2, dx, di, uref, m, k, n, kExperts, used,
                          nullptr))
        throw std::runtime_error("Q6_K gated reference launch failed");
      CheckHip(hipDeviceSynchronize(), "Q6_K gated reference");
      q::Swiglu(gref, uref, slots * m, nullptr);
      CheckHip(hipDeviceSynchronize(), "Q6_K SwiGLU reference");
      const auto gate = Download(gref, slots * m);
      for (std::size_t i = 0; i < gate.size(); ++i) {
        if (std::memcmp(&gate[i], &gated[i], sizeof(float)) != 0)
          throw std::runtime_error("Q6_K gated vector changed SwiGLU output");
      }
      for (void* p : {static_cast<void*>(dw), static_cast<void*>(dw2),
                      static_cast<void*>(dx), static_cast<void*>(di),
                      static_cast<void*>(dout), static_cast<void*>(gout),
                      static_cast<void*>(gref), static_cast<void*>(uref)})
        CheckHip(hipFree(p), "Q6_K vec free");
    }
    // Prefill-tier raw GEMM at tokens 64 vs the F64 reference.
    {
      constexpr int n = 64;
      const std::uint32_t seed =
          static_cast<std::uint32_t>(0x6B6400U + (down ? 0x100U : 0U));
      const Experts w = MakeQ6K(kExperts, m, k, seed);
      std::uint32_t st = seed ^ 0x5A5A5A5AU;
      std::vector<float> x(static_cast<std::size_t>(n) * k);
      for (float& v : x)
        v = Uniform(&st, 2.0F);
      std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
      for (std::size_t t = 0; t < static_cast<std::size_t>(n); ++t) {
        std::vector<std::int32_t> chosen;
        while (chosen.size() < static_cast<std::size_t>(used)) {
          const std::uint32_t r = NextRandom(&st);
          const auto e = static_cast<std::int32_t>(r % kExperts);
          if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
            chosen.push_back(e);
        }
        std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
      }
      auto* dw = Upload(w.packed);
      auto* dx = Upload(x);
      auto* di = Upload(ids);
      const std::size_t slots = static_cast<std::size_t>(n) * used;
      auto* dout = Upload(std::vector<float>(slots * m, 0.0F));
      if (qfn_mmq_q6_K_moe_raw(dw, dx, di, dout, m, k, n, kExperts, used,
                               nullptr))
        throw std::runtime_error("Q6_K moe_raw launch failed");
      CheckHip(hipDeviceSynchronize(), "Q6_K moe_raw");
      const auto out = Download(dout, slots * m);
      double scale = 0.0, sq_err = 0.0, ref_sq = 0.0, worst = 0.0;
      const std::vector<double> refs = superroc::test::RoutedReferences(
          w.values.data(), ids, used, m, k, x.data());
      for (std::size_t s = 0; s < slots; ++s) {
        for (int row = 0; row < m; ++row) {
          const double ref = refs[s * m + row];
          const double e = ref - out[s * m + row];
          worst = std::max(worst, OrInf(std::abs(e)));
          sq_err += e * e;
          ref_sq += ref * ref;
          scale = std::max(scale, std::abs(ref));
        }
      }
      std::cout << "Q6_K " << (down ? "down" : "gate/up") << " moe_raw n=64"
                << " m=" << m << " k=" << k << ": worst " << worst << ", NMSE "
                << sq_err / ref_sq << " (scale " << scale << ")\n";
      if (!(worst < 1e-2 * scale))
        throw std::runtime_error("Q6_K moe_raw exceeds Run tolerance");
      for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                      static_cast<void*>(di), static_cast<void*>(dout)})
        CheckHip(hipFree(p), "Q6_K raw free");
    }
  }
}

}  // namespace

namespace {

void CheckFp4DecodeExact() {
  double max_abs = 0.0;
  std::uint64_t cases = 0;
  for (int fast = 0; fast <= 1; ++fast) {
    const int qtype =
        fast ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST : SUPERROC_FP4_Q4_0_ROCMFP4;
    for (int s0 = 0; s0 < 256; ++s0) {
      for (int s1 = 0; s1 < (fast ? 1 : 256); ++s1) {
        for (int nib = 0; nib < 16; ++nib) {
          for (int half = 0; half < 2; ++half) {
            std::uint8_t blk[18];
            for (int i = 0; i < 16; ++i) {
              blk[i] = static_cast<std::uint8_t>(nib | (nib << 4));
            }
            blk[16] = static_cast<std::uint8_t>(s0);
            blk[17] = static_cast<std::uint8_t>(s1);
            const int j = half ? 16 : 0;
            const float expected = superroc_fp4_elem(qtype, blk, j);
            const int code =
                static_cast<int>(q::fp4_f16::Fp4CodeBiased(nib)) - 32;
            const std::uint8_t sb = (half && !fast) ? blk[17] : blk[16];
            const std::uint16_t hbits = q::fp4_f16::Fp4Ue4m3ToHalfU16(sb);
            __half h;
            std::memcpy(&h, &hbits, 2);
            const float got = static_cast<float>(code) * __half2float(h);
            max_abs = std::max(
                max_abs, OrInf(std::abs(static_cast<double>(expected - got))));
            if (__half2float(__float2half(got)) != got) {
              throw std::runtime_error("FP4 product is not F16-exact");
            }
            ++cases;
          }
        }
      }
    }
  }
  if (max_abs != 0.0) {
    throw std::runtime_error("FP4 scalar decode differs from the oracle");
  }
  // The device LUT words, derived here from the scalar table: they must
  // equal the header's kBias0..3 (13121110 1a181614 0d0e0f10 06080a0c).
  std::uint32_t words[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) {
    words[0] |= std::uint32_t(q::fp4_f16::Fp4CodeBiased(i)) << (8 * i);
    words[1] |= std::uint32_t(q::fp4_f16::Fp4CodeBiased(4 + i)) << (8 * i);
    words[2] |= std::uint32_t(q::fp4_f16::Fp4CodeBiased(8 + i)) << (8 * i);
    words[3] |= std::uint32_t(q::fp4_f16::Fp4CodeBiased(12 + i)) << (8 * i);
  }
  const auto& steps = superroc::core::HostFp4Steps();
  if (!std::equal(std::begin(words), std::end(words), steps.biased)) {
    throw std::runtime_error("FP4 LUT words do not match the header");
  }
  // Simulated perm (the in-repo convention both shipped users rely on):
  // sel 0-3 picks the second arg's bytes, sel 4-7 the first arg's.
  auto sim_perm = [](std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t s = (sel >> (8 * i)) & 7U;
      const std::uint32_t src = s < 4 ? b : a;
      out |= ((src >> (8 * (s & 3))) & 0xFFU) << (8 * i);
    }
    return out;
  };
  for (std::uint32_t packed = 0; packed < 65536; ++packed) {
    std::uint32_t nib = 0;
    for (int i = 0; i < 4; ++i) {
      nib |= ((packed >> (4 * i)) & 0xFU) << (8 * i);
    }
    const std::uint32_t idx = nib & 0x07070707U;
    const std::uint32_t v_low = sim_perm(words[1], words[0], idx);
    const std::uint32_t v_high = sim_perm(words[3], words[2], idx);
    const std::uint32_t mask = 0x03020100U | ((nib & 0x08080808U) >> 1);
    const std::uint32_t out = sim_perm(v_high, v_low, mask);
    for (int i = 0; i < 4; ++i) {
      const int n = (packed >> (4 * i)) & 0xF;
      if (((out >> (8 * i)) & 0xFFU) != q::fp4_f16::Fp4CodeBiased(n)) {
        throw std::runtime_error("FP4 perm LUT differs from scalar");
      }
    }
  }
  // The kernel's commit stage converts scale bytes through
  // the constant table; it must equal the scalar twin for every byte.
  for (int i = 0; i < 256; ++i) {
    const auto sb = static_cast<std::uint8_t>(i);
    if (q::fp4_f16::Fp4ScaleByteToHalf(sb, steps.half_exponent) !=
        q::fp4_f16::Fp4Ue4m3ToHalfU16(sb)) {
      throw std::runtime_error("FP4 scale table differs from scalar twin");
    }
  }
  std::cout << "FP4 decode exact: max_abs 0 over " << cases
            << " oracle cases + 65536 perm cases\n";
}

Experts MakeFP4(std::size_t e, std::size_t m, std::size_t k, std::uint32_t seed,
                bool fast, int exp_hi = 8, bool edges = true) {
  Experts w;
  const std::size_t stride = fast ? 17 : 18;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * stride);
  w.values.resize(e * m * k);
  const std::uint8_t kEdges[] = {0x00, 0x01, 0x05, 0x07, 0x08, 0x40,
                                 0x78, 0x7C, 0x7E, 0x7F, 0x80, 0xFF};
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * stride;
    for (int i = 0; i < 16; ++i) {
      blk[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    auto scale = [&]() -> std::uint8_t {
      if (edges && b % 16 == 15) {
        return kEdges[(b / 16) % 12];
      }
      const int exp = 1 + static_cast<int>(NextRandom(&seed) % exp_hi);
      return static_cast<std::uint8_t>((exp << 3) | (NextRandom(&seed) % 8));
    };
    blk[16] = scale();
    if (!fast) {
      blk[17] = scale();
    }
  }
  superroc::test::ParallelRanges(blocks, [&](std::size_t begin,
                                             std::size_t end) {
    for (std::size_t b = begin; b < end; ++b) {
      const std::uint8_t* blk = w.packed.data() + b * stride;
      for (int j = 0; j < 32; ++j) {
        const int byte = j < 16 ? blk[j] : blk[j - 16];
        const int nib = j < 16 ? (byte & 0xF) : (byte >> 4);
        const int code = static_cast<int>(q::fp4_f16::Fp4CodeBiased(nib)) - 32;
        const std::uint8_t sb = (j < 16 || fast) ? blk[16] : blk[17];
        const std::uint16_t hbits = q::fp4_f16::Fp4Ue4m3ToHalfU16(sb);
        __half h;
        std::memcpy(&h, &hbits, 2);
        w.values[b * 32 + j] = static_cast<float>(code) * __half2float(h);
      }
    }
  });
  return w;
}

Result RunFp4(q::WeightType type, bool fast, std::size_t n_tokens,
              std::size_t used, std::size_t experts, std::size_t m,
              std::size_t k, std::uint32_t seed, std::uint32_t tile_rows) {
  const Experts w = MakeFP4(experts, m, k, seed, fast);
  const std::size_t slots = n_tokens * used;
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::uint32_t max_bucket = 0;
  for (std::uint32_t c : counts) {
    max_bucket = std::max(max_bucket, (c + 15u) / 16u * 16u);
  }

  std::uint8_t* d_w = Upload(w.packed);
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::vector<float> zero_out(slots * m, 0.0F);

  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t j = 0; j < (padded + tile_rows - 1) / tile_rows; ++j) {
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
  }
  __half* d_x_half = Upload(x_half);
  std::int32_t* d_tiles = Upload(tiles);
  float* d_f16 = Upload(zero_out);
  float* d_f16b = Upload(zero_out);
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), tile_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed FP4 F16 GEMM rejected the shape");
  }
  constexpr std::size_t kHalfGuard = 16;
  const __half half_guard = __float2half(123.0F);
  __half* d_f16_half =
      Upload(std::vector<__half>(slots * m + kHalfGuard, half_guard));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), tile_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, nullptr,
                        d_f16_half, m, k, nullptr)) {
    throw std::runtime_error("routed FP4 F16 GEMM (F16 out) rejected");
  }
  CheckHip(hipDeviceSynchronize(), "routed FP4 GEMMs");
  const auto f16 = Download(d_f16, slots * m);
  const auto f16_half = Download(d_f16_half, slots * m);
  // Tile-width bit-equality: a narrower map over the same buckets must
  // reproduce every output bit.
  const std::uint32_t narrow = tile_rows == 64 ? 48 : 16;
  if (tile_rows != 16) {
    std::vector<std::int32_t> narrow_tiles;
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + narrow - 1) / narrow; ++j) {
        narrow_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
      }
    }
    auto* d_narrow_tiles = Upload(narrow_tiles);
    if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_narrow_tiles,
                          static_cast<std::uint32_t>(narrow_tiles.size()),
                          narrow, d_bounds, d_rows_token, d_rows_slot, nullptr,
                          d_f16b, nullptr, m, k, nullptr)) {
      throw std::runtime_error("routed FP4 reference tile rejected");
    }
    CheckHip(hipDeviceSynchronize(), "routed FP4 tile comparison");
    const auto ref = Download(d_f16b, slots * m);
    if (std::memcmp(ref.data(), f16.data(), f16.size() * sizeof(float)) != 0) {
      throw std::runtime_error("routed FP4 tile widths change output bits");
    }
    CheckHip(hipFree(d_narrow_tiles), "free FP4 reference tiles");
  }
  // Determinism: the same launch twice is bitwise identical.
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), tile_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16b,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed FP4 replay launch failed");
  }
  CheckHip(hipDeviceSynchronize(), "routed FP4 replay");
  const auto replay = Download(d_f16b, slots * m);
  if (std::memcmp(replay.data(), f16.data(), f16.size() * sizeof(float)) != 0) {
    throw std::runtime_error("routed FP4 replay changed bits");
  }
  for (std::size_t i = 0; i < slots * m; ++i) {
    const __half expected = __float2half(f16[i]);
    if (std::memcmp(&expected, &f16_half[i], sizeof(__half)) != 0) {
      throw std::runtime_error("routed FP4 F16 output changed rounding");
    }
  }
  const auto half_tail = Download(d_f16_half + slots * m, kHalfGuard);
  for (__half value : half_tail) {
    if (std::memcmp(&value, &half_guard, sizeof(__half)) != 0)
      throw std::runtime_error("routed FP4 F16 output overwrote its guard");
  }

  // The pair kernel fuses gate/up (its only executor use): small dedicated
  // weights keep the F16 SwiGLU product finite, like the stock test's /1024
  // on its deliberately large synthetic weights.
  if (tile_rows == 48 && m == 640 && k == 2560) {
    const Experts pgate =
        MakeFP4(experts, m, k, seed ^ 0x51AB1E0U, fast, 3, false);
    const Experts pup =
        MakeFP4(experts, m, k, seed ^ 0x9E3779B9U, fast, 3, false);
    auto* d_pg = Upload(pgate.packed);
    auto* d_up = Upload(pup.packed);
    auto* d_pg_f32 = Upload(std::vector<float>(slots * m, 0.0F));
    auto* d_pair = Upload(std::vector<__half>(slots * m, __float2half(0.0F)));
    if (!q::RoutedF16Gemm(d_pg, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, nullptr,
                          d_pg_f32, nullptr, m, k, nullptr)) {
      throw std::runtime_error("separate FP4 pair-gate launch failed");
    }
    if (!q::RoutedF16Gemm(d_up, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, d_pg_f32,
                          nullptr, d_f16_half, m, k, nullptr)) {
      throw std::runtime_error("separate FP4 SwiGLU launch failed");
    }
    const auto separate = Download(d_f16_half, slots * m);
    {
      constexpr std::uint32_t pair_rows = 128;
      std::vector<std::int32_t> gate_tiles;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + pair_rows - 1) / pair_rows;
             ++j) {
          gate_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        }
      }
      auto* d_gate_tiles = Upload(gate_tiles);
      auto launch_pair = [&] {
        if (!q::RoutedGatedF16Gemm(
                d_pg, d_up, type, d_x_half, d_gate_tiles,
                static_cast<std::uint32_t>(gate_tiles.size()), d_bounds,
                d_rows_token, d_rows_slot, d_pair, m, k, nullptr)) {
          throw std::runtime_error("paired FP4 SwiGLU launch failed");
        }
      };
      launch_pair();
      CheckHip(hipDeviceSynchronize(), "paired FP4 SwiGLU");
      const auto paired = Download(d_pair, slots * m);
      const std::size_t outside = superroc::test::FirstOutsideOrderRounding(
          Floats(separate), Floats(paired));
      if (outside < separate.size()) {
        throw std::runtime_error(
            "paired FP4 SwiGLU differs at " + std::to_string(outside) + ": " +
            std::to_string(__half2float(separate[outside])) + " vs " +
            std::to_string(__half2float(paired[outside])));
      }
      // Token rows with a pitch, as a prompt pass leaves them: the same bits.
      constexpr std::size_t kPad = 64;
      std::vector<__half> spaced(n_tokens * (k + kPad), half_guard);
      for (std::size_t t = 0; t < n_tokens; ++t) {
        std::copy_n(
            x_half.begin() + static_cast<std::ptrdiff_t>(t * k), k,
            spaced.begin() + static_cast<std::ptrdiff_t>(t * (k + kPad)));
      }
      auto* d_spaced = Upload(spaced);
      if (!q::RoutedGatedF16Gemm(d_pg, d_up, type, d_spaced, d_gate_tiles,
                                 static_cast<std::uint32_t>(gate_tiles.size()),
                                 d_bounds, d_rows_token, d_rows_slot, d_pair, m,
                                 k, nullptr, 1, 128, false, 0.0F, 0.0F, 0, 128,
                                 k + kPad)) {
        throw std::runtime_error("paired FP4 launch refused a row pitch");
      }
      CheckHip(hipDeviceSynchronize(), "paired FP4 with a row pitch");
      const auto pitched = Download(d_pair, slots * m);
      if (std::memcmp(paired.data(), pitched.data(),
                      paired.size() * sizeof(__half)) != 0) {
        throw std::runtime_error("a row pitch changed the paired FP4 bits");
      }
      CheckHip(hipFree(d_spaced), "spaced rows free");
      launch_pair();
      CheckHip(hipDeviceSynchronize(), "paired FP4 replay");
      const auto replay_pair = Download(d_pair, slots * m);
      if (std::memcmp(paired.data(), replay_pair.data(),
                      paired.size() * sizeof(__half)) != 0) {
        throw std::runtime_error("paired FP4 SwiGLU replay changed bits");
      }
      CheckHip(hipFree(d_gate_tiles), "paired FP4 tile map free");
    }
    CheckHip(hipFree(d_up), "paired FP4 up free");
    CheckHip(hipFree(d_pg), "paired FP4 gate free");
    CheckHip(hipFree(d_pg_f32), "paired FP4 gate F32 free");
    CheckHip(hipFree(d_pair), "paired FP4 output free");
  }

  Result r{0.0, 0.0, 0.0, 0.0, 0.0};
  double num = 0.0, den_a = 0.0, den_b = 0.0;
  const std::vector<double> refs = superroc::test::RoutedReferences(
      w.values.data(), ids, used, m, k, x.data());
  for (std::size_t s = 0; s < slots; ++s) {
    for (std::size_t row = 0; row < m; ++row) {
      const double ref = refs[s * m + row];
      const float f = f16[s * m + row];
      if (!std::isfinite(f)) {
        throw std::runtime_error("routed FP4 output is not finite");
      }
      r.vs_ref = std::max(r.vs_ref, OrInf(std::abs(ref - f)));
      r.scale = std::max(r.scale, std::abs(ref));
      num += f * ref;
      den_a += static_cast<double>(f) * f;
      den_b += ref * ref;
    }
  }
  r.cosine = num / std::sqrt(den_a * den_b);
  std::cout << (fast ? "FP4-101" : "FP4-100") << " routed n=" << n_tokens
            << " used=" << used << " E=" << experts << " m=" << m << " k=" << k
            << " tile=" << tile_rows << ": worst |F16 - F64| " << r.vs_ref
            << ", cosine " << r.cosine << " (scale " << r.scale
            << ", widest bucket " << max_bucket << ")\n";
  for (void* p :
       {static_cast<void*>(d_w), static_cast<void*>(d_ids),
        static_cast<void*>(d_counts), static_cast<void*>(d_bounds),
        static_cast<void*>(d_cursors), static_cast<void*>(d_rows_token),
        static_cast<void*>(d_rows_slot), static_cast<void*>(d_x_half),
        static_cast<void*>(d_tiles), static_cast<void*>(d_f16),
        static_cast<void*>(d_f16b), static_cast<void*>(d_f16_half)}) {
    (void)hipFree(p);
  }
  return r;
}

bool OkFp4(const Result& r) {
  // Same absolute bar as the stock types (the FP4 weights are exact in F16,
  // so only the F16 activations round), plus near-perfect correlation.
  return r.vs_ref < 2e-3 * r.scale && r.cosine > 1.0 - 1e-6;
}

struct PathCmp {
  double max_abs;
  double cosine;
  double scale;
};

PathCmp RunFp4VsW8A8(std::uint32_t seed, bool fast) {
  const std::size_t n = 2048, used = 10, experts = 512;
  const std::size_t hidden = 2560, ff = 640;
  const int qtype =
      fast ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST : SUPERROC_FP4_Q4_0_ROCMFP4;
  const q::WeightType wt =
      fast ? q::WeightType::kQ4_0_ROCMFP4_FAST : q::WeightType::kQ4_0_ROCMFP4;
  const std::size_t slots = n * used;
  const int group_cap = 256;
  const std::size_t grp_cap = slots / group_cap + experts + 2;
  const std::size_t tiles_cap = slots / 16 + slots / group_cap + experts + 2;
  const std::size_t stride_b = fast ? 17 : 18;
  const std::size_t rb_k = (hidden / 32) * stride_b;
  const std::size_t rb_ff = (ff / 32) * stride_b;
  const std::size_t stride_k = ff * rb_k;
  const std::size_t stride_ff = hidden * rb_ff;
  // Realistic magnitudes (exp<=3, no edges): the F16 up bottleneck would
  // overflow on the 4(b) edge scales (0x7E -> weights of +-2240), and
  // std::max silently ignores the resulting NaN. Edges stay covered by 4(b).
  const Experts gateW = MakeFP4(experts, ff, hidden, seed, fast, 3, false);
  const Experts upW =
      MakeFP4(experts, ff, hidden, seed ^ 0x11U, fast, 3, false);
  const Experts downW =
      MakeFP4(experts, hidden, ff, seed ^ 0x22U, fast, 3, false);
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> wts(slots);
  for (std::size_t t = 0; t < n; ++t) {
    float sum = 0.0F;
    for (std::size_t j = 0; j < used; ++j) {
      const float v =
          static_cast<float>(NextRandom(&state) & 0xFFFFU) / 65535.0F + 0.01F;
      wts[t * used + j] = v;
      sum += v;
    }
    for (std::size_t j = 0; j < used; ++j) {
      wts[t * used + j] /= sum;
    }
  }
  std::vector<float> x(n * hidden);
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }

  auto* d_gateW = Upload(gateW.packed);
  auto* d_upW = Upload(upW.packed);
  auto* d_downW = Upload(downW.packed);
  auto* d_x = Upload(x);
  auto* d_ids = Upload(ids);
  auto* d_wts = Upload(wts);
  // Path A: today's grouped W8A8 chain, verbatim from Fp4MoePrefill.
  auto* d_slot_tok = Upload(std::vector<std::int32_t>(slots, 0));
  auto* d_token_slots = Upload(std::vector<std::int32_t>(slots, 0));
  auto* d_slot_dest = Upload(std::vector<std::int32_t>(slots, 0));
  auto* d_slot_w = Upload(std::vector<float>(slots, 0.0F));
  auto* d_grp_e = Upload(std::vector<std::int32_t>(grp_cap, 0));
  auto* d_grp_off = Upload(std::vector<std::int32_t>(grp_cap, 0));
  auto* d_grp_cnt = Upload(std::vector<std::int32_t>(grp_cap, 0));
  auto* d_grp_zp = Upload(std::vector<std::int32_t>(grp_cap + 1, 0));
  auto* d_q8_e =
      Upload(std::vector<std::uint8_t>(tiles_cap * (hidden / 32) * 576, 0));
  auto* d_q8_h =
      Upload(std::vector<std::uint8_t>(tiles_cap * (ff / 32) * 576, 0));
  auto* d_gate_e = Upload(std::vector<float>(slots * ff, 0.0F));
  auto* d_up_e = Upload(std::vector<float>(slots * ff, 0.0F));
  auto* d_down_e = Upload(std::vector<float>(slots * hidden, 0.0F));
  auto* d_out_a = Upload(std::vector<float>(n * hidden, 0.0F));
  int hdr[4] = {0, 0, 0, 0};
  if (superroc_fp4_moe_group_batch(
          d_ids, d_wts, nullptr, static_cast<int>(n), static_cast<int>(used),
          static_cast<int>(used), static_cast<int>(experts), group_cap,
          d_slot_tok, d_slot_w, d_token_slots, d_grp_e, d_grp_off, d_grp_cnt,
          d_grp_zp, d_slot_dest, static_cast<int>(grp_cap),
          static_cast<int>(slots), hdr) != SUPERROC_FP4_OK ||
      hdr[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK || hdr[0] <= 0 ||
      hdr[2] <= 0 || static_cast<std::size_t>(hdr[2]) > tiles_cap) {
    throw std::runtime_error("FP4 path-A grouping failed");
  }
  if (superroc_fp4_wmma_quant(d_x, d_slot_tok, d_slot_dest, d_q8_e,
                              static_cast<int>(slots),
                              static_cast<int>(hidden)) != SUPERROC_FP4_OK ||
      superroc_fp4_wmma_gemm_grp(qtype, d_gateW, stride_k, d_grp_e, d_grp_off,
                                 d_grp_cnt, d_grp_zp, hdr[0], hdr[2], d_q8_e,
                                 d_gate_e, nullptr, static_cast<int>(hidden),
                                 static_cast<int>(ff)) != SUPERROC_FP4_OK ||
      superroc_fp4_wmma_gemm_grp(qtype, d_upW, stride_k, d_grp_e, d_grp_off,
                                 d_grp_cnt, d_grp_zp, hdr[0], hdr[2], d_q8_e,
                                 d_up_e, nullptr, static_cast<int>(hidden),
                                 static_cast<int>(ff)) != SUPERROC_FP4_OK) {
    throw std::runtime_error("FP4 path-A gate/up failed");
  }
  q::Swiglu(d_gate_e, d_up_e, slots * ff, nullptr);
  if (superroc_fp4_wmma_quant(d_gate_e, nullptr, d_slot_dest, d_q8_h,
                              static_cast<int>(slots),
                              static_cast<int>(ff)) != SUPERROC_FP4_OK ||
      superroc_fp4_wmma_gemm_grp(qtype, d_downW, stride_ff, d_grp_e, d_grp_off,
                                 d_grp_cnt, d_grp_zp, hdr[0], hdr[2], d_q8_h,
                                 d_down_e, d_slot_w, static_cast<int>(ff),
                                 static_cast<int>(hidden)) != SUPERROC_FP4_OK ||
      superroc_fp4_slot_gather_sum(
          d_down_e, d_token_slots, d_out_a, static_cast<int>(used),
          static_cast<int>(hidden), static_cast<int>(n)) != SUPERROC_FP4_OK) {
    throw std::runtime_error("FP4 path-A down/gather failed");
  }
  // Path B: the new F16 chain (executor's separate-projection layout).
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::uint32_t* d_counts = Upload(counts);
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  __half* d_x_half = Upload(x_half);
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t j = 0; j < (padded + 47u) / 48u; ++j) {
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
  }
  std::int32_t* d_tiles = Upload(tiles);
  float* d_gate_f32 = Upload(std::vector<float>(slots * ff, 0.0F));
  __half* d_up_half = Upload(std::vector<__half>(slots * ff, __half()));
  float* d_down_f32 = Upload(std::vector<float>(slots * hidden, 0.0F));
  if (!q::RoutedF16Gemm(d_gateW, wt, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), 48, d_bounds,
                        d_rows_token, d_rows_slot, nullptr, d_gate_f32, nullptr,
                        ff, hidden, nullptr) ||
      !q::RoutedF16Gemm(d_upW, wt, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), 48, d_bounds,
                        d_rows_token, d_rows_slot, d_gate_f32, nullptr,
                        d_up_half, ff, hidden, nullptr) ||
      !q::RoutedF16Gemm(d_downW, wt, d_up_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), 48, d_bounds,
                        d_rows_slot, d_rows_slot, nullptr, d_down_f32, nullptr,
                        hidden, ff, nullptr)) {
    throw std::runtime_error("routed FP4 path-B launch failed");
  }
  CheckHip(hipDeviceSynchronize(), "FP4 path comparison");
  const auto out_a = Download(d_out_a, n * hidden);
  const auto down_b = Download(d_down_f32, slots * hidden);
  for (float v : down_b) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("FP4 path-B down output is not finite");
    }
  }
  PathCmp r{0.0, 0.0, 0.0};
  double num = 0.0, den_a = 0.0, den_b = 0.0;
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t row = 0; row < hidden; ++row) {
      double acc = 0.0;
      for (std::size_t j = 0; j < used; ++j) {
        acc += static_cast<double>(down_b[(t * used + j) * hidden + row]) *
               wts[t * used + j];
      }
      const float a = out_a[t * hidden + row];
      if (!std::isfinite(a)) {
        throw std::runtime_error("FP4 path-A output is not finite");
      }
      if (!std::isfinite(acc)) {
        throw std::runtime_error("FP4 path-B gather is not finite");
      }
      r.max_abs = std::max(r.max_abs, OrInf(std::abs(acc - a)));
      r.scale = std::max(r.scale, std::abs(acc));
      num += acc * a;
      den_a += acc * acc;
      den_b += static_cast<double>(a) * a;
    }
  }
  r.cosine = num / std::sqrt(den_a * den_b);
  std::cout << (fast ? "FP4-101" : "FP4-100")
            << " path W8A8-vs-F16 n=2048: max_abs " << r.max_abs << ", cosine "
            << r.cosine << " (scale " << r.scale << ")\n";
  for (void* p :
       {static_cast<void*>(d_gateW),      static_cast<void*>(d_upW),
        static_cast<void*>(d_downW),      static_cast<void*>(d_x),
        static_cast<void*>(d_ids),        static_cast<void*>(d_wts),
        static_cast<void*>(d_slot_tok),   static_cast<void*>(d_token_slots),
        static_cast<void*>(d_slot_dest),  static_cast<void*>(d_slot_w),
        static_cast<void*>(d_grp_e),      static_cast<void*>(d_grp_off),
        static_cast<void*>(d_grp_cnt),    static_cast<void*>(d_grp_zp),
        static_cast<void*>(d_q8_e),       static_cast<void*>(d_q8_h),
        static_cast<void*>(d_gate_e),     static_cast<void*>(d_up_e),
        static_cast<void*>(d_down_e),     static_cast<void*>(d_out_a),
        static_cast<void*>(d_bounds),     static_cast<void*>(d_cursors),
        static_cast<void*>(d_rows_token), static_cast<void*>(d_rows_slot),
        static_cast<void*>(d_counts),     static_cast<void*>(d_x_half),
        static_cast<void*>(d_tiles),      static_cast<void*>(d_gate_f32),
        static_cast<void*>(d_up_half),    static_cast<void*>(d_down_f32)}) {
    (void)hipFree(p);
  }
  return r;
}

bool OkFp4VsW8A8(const PathCmp& r) {
  // int8 activation quantization vs F16 rounding: the paths agree far
  // inside either one's distance from exact arithmetic.
  return r.max_abs < 0.05 * r.scale && r.cosine > 0.999;
}

}  // namespace

#include "src/models/qwen38_flash_next/kernels/rocm/route67.hpp"

static void CheckRoute74() {
  using I = std::int32_t;
  constexpr unsigned one = q::route74::kOne;
  constexpr auto type = q::WeightType::kQ4_0_ROCMFP4_FAST;
  std::uint32_t seed = 0x74fa1bU;
  auto weights = [&]() {
    std::vector<std::uint8_t> data(one);
    for (unsigned i = 0; i < one; i += 17) {
      for (int j = 0; j < 16; j += 4) {
        const auto r = NextRandom(&seed);
        std::memcpy(data.data() + i + j, &r, 4);
      }
      data[i + 16] = 14 + NextRandom(&seed) % 26;
    }
    return Upload(data);
  };
  auto* gate = weights();
  auto* up = weights();
  auto* down = weights();
  void *pair74 = nullptr, *down74 = nullptr;
  CheckHip(hipMalloc(&pair74, 2 * one), "pack pair");
  CheckHip(hipMalloc(&down74, one), "pack down");
  hipStream_t st{};
  hipEvent_t start, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  if (!q::Q4Pack74(gate, up, pair74, st) ||
      !q::Q4Pack74(down, nullptr, down74, st))
    throw std::runtime_error("ROUTE74 pack");
  CheckHip(hipStreamSynchronize(st), "pack sync");
  // 1,024 slots per 16 experts, including fragment edges and multi-tile tails.
  constexpr unsigned pattern[] = {1,  8,  15, 16, 17, 41,  32,  55,
                                  48, 55, 63, 65, 91, 127, 150, 240};
  for (unsigned n : {2048u, 8192u}) {
    const unsigned slots = 8 * n;
    unsigned counts[256];
    std::vector<I> bounds(257), tokens, order;
    std::vector<__half> input(std::size_t(n) * 2048);
    for (auto& v : input)
      v = __float2half(Uniform(&seed, .16f));
    unsigned next = 0;
    for (unsigned e = 0; e < 256; ++e) {
      counts[e] = pattern[e % 16] * (n / 2048);
      for (unsigned j = 0; j < counts[e]; ++j) {
        const unsigned index = (719 * next + 31) % slots;
        tokens.push_back(index / 8);
        order.push_back(index);
        ++next;
      }
      while (order.size() % 16) {
        tokens.push_back(-1);
        order.push_back(-1);
      }
      bounds[e + 1] = static_cast<I>(order.size());
    }
    if (next != slots)
      throw std::runtime_error("ROUTE74 routing");
    auto* x = Upload(input);
    auto* rows = Upload(tokens);
    auto* ids = Upload(order);
    auto* bd = Upload(bounds);
    __half* middle = nullptr;
    for (bool pair : {true, false}) {
      const unsigned channels = pair ? 8 : 16, width = pair ? 128 : 64;
      std::vector<I> blocks(channels * (slots / width + 256));
      const unsigned count =
          q::Q4Map67(blocks.data(), counts, width, channels, true);
      blocks.resize(count);
      auto* map = Upload(blocks);
      const std::size_t live = std::size_t(slots) * (pair ? 512 : 2048);
      const auto bytes = (live + 64) * sizeof(__half);
      __half *ref = nullptr, *got = nullptr;
      CheckHip(hipMalloc(&ref, bytes), "reference output");
      CheckHip(hipMalloc(&got, bytes), "packed output");
      auto run = [&](bool test) {
        const bool ok =
            test
                ? q::Q4Mapped74(pair ? pair74 : down74, pair, pair ? x : middle,
                                map, count, bd, pair ? rows : ids, ids, got, st)
            : pair ? q::RoutedMappedGatedF16Gemm(gate, up, type, x, map, count,
                                                 bd, rows, ids, ref, 512, 2048,
                                                 st, 2, 0, 128)
                   : q::RoutedMappedF16Gemm(down, type, middle, map, count, bd,
                                            ids, ids, ref, 2048, 512, st, 2,
                                            false);
        if (!ok)
          throw std::runtime_error("ROUTE74 launch");
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "mapped sync");
        const auto a =
            Download(reinterpret_cast<const std::uint16_t*>(ref), live + 64);
        const auto b =
            Download(reinterpret_cast<const std::uint16_t*>(got), live + 64);
        for (std::size_t j = 0; j < live + 64; ++j) {
          if (a[j] != b[j] ||
              (j < live ? (a[j] & 0x7c00u) == 0x7c00u : a[j] != 0xffffu)) {
            std::fprintf(
                stderr,
                "ROUTE74 failure n=%u pair=%d index=%zu ref=%04x got=%04x\n", n,
                int(pair), j, unsigned(a[j]), unsigned(b[j]));
            throw std::runtime_error("ROUTE74 mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(ref, 255, bytes, st), "reference poison");
      CheckHip(hipMemsetAsync(got, 255, bytes, st), "output poison");
      run(false);
      run(true);
      check();
      float times[2][7];
      for (int j = 0; j < 7; ++j) {
        for (int r = 0; r < 2; ++r) {
          const int p = (j + r) & 1;
          CheckHip(hipEventRecord(start, st), "start");
          for (int s = 0; s < 3; ++s)
            run(p != 0);
          CheckHip(hipEventRecord(end, st), "end");
          CheckHip(hipEventSynchronize(end), "stop");
          CheckHip(hipEventElapsedTime(&times[p][j], start, end), "time");
        }
      }
      check();
      for (auto& v : times)
        std::sort(v, v + 7);
      std::printf(
          "ROUTE74 n=%u %s exact blocks=%u base_us=%.3f packed_us=%.3f\n", n,
          pair ? "pair" : "down", count, times[0][3] * 1000.f / 3.f,
          times[1][3] * 1000.f / 3.f);
      if (pair)
        middle = ref;
      else
        CheckHip(hipFree(ref), "free ref");
      CheckHip(hipFree(got), "free got");
      CheckHip(hipFree(map), "free map");
    }
    for (void* p : std::vector<void*>{x, rows, ids, bd, middle})
      CheckHip(hipFree(p), "free data");
  }
  for (void* p : std::vector<void*>{gate, up, down, pair74, down74})
    CheckHip(hipFree(p), "free weight");
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckTiles81(unsigned mode) {
  using I = std::int32_t;
  constexpr unsigned one = q::route74::kOne;
  constexpr auto type = q::WeightType::kQ4_0_ROCMFP4_FAST;
  std::uint32_t seed = 0x74fa1bU;
  auto weights = [&]() {
    std::vector<std::uint8_t> data(one);
    for (unsigned i = 0; i < one; i += 17) {
      for (int j = 0; j < 16; j += 4) {
        const auto r = NextRandom(&seed);
        std::memcpy(data.data() + i + j, &r, 4);
      }
      data[i + 16] = 14 + NextRandom(&seed) % 26;
    }
    return Upload(data);
  };
  auto* gate = weights();
  auto* up = weights();
  auto* down = weights();
  hipStream_t st{};
  hipEvent_t start, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  // 1,024 slots per 16 experts, including fragment edges and multi-tile tails.
  constexpr unsigned pattern[] = {1,  8,  15, 16, 17, 41,  32,  55,
                                  48, 55, 63, 65, 91, 127, 150, 240};
  for (unsigned n : {2048u, 8192u}) {
    const unsigned slots = 8 * n;
    unsigned counts[256];
    std::vector<I> bounds(257), tokens, order;
    std::vector<__half> input(std::size_t(n) * 2048);
    for (auto& v : input)
      v = __float2half(Uniform(&seed, .16f));
    unsigned next = 0;
    for (unsigned e = 0; e < 256; ++e) {
      counts[e] = pattern[e % 16] * (n / 2048);
      for (unsigned j = 0; j < counts[e]; ++j) {
        const unsigned index = (719 * next + 31) % slots;
        tokens.push_back(index / 8);
        order.push_back(index);
        ++next;
      }
      while (order.size() % 16) {
        tokens.push_back(-1);
        order.push_back(-1);
      }
      bounds[e + 1] = static_cast<I>(order.size());
    }
    if (next != slots)
      throw std::runtime_error("TILES81 routing");
    auto* x = Upload(input);
    auto* rows = Upload(tokens);
    auto* ids = Upload(order);
    auto* bd = Upload(bounds);
    __half* middle = nullptr;
    for (bool pair : {true, false}) {
      const unsigned channels = pair ? 8 : 16, width = pair ? 128 : 64;
      std::vector<I> blocks(channels * (slots / width + 256));
      const unsigned count =
          q::Q4Map67(blocks.data(), counts, width, channels, true);
      blocks.resize(count);
      auto* map = Upload(blocks);
      unsigned wide = 0;
      std::vector<I> newmap(count);
      const unsigned total =
          q::Q4Map81(newmap.data(), counts, pair, mode, true, wide);
      if (!wide || wide > total || total >= count ||
          (mode == 1 && wide == total) || (mode == 2 && wide != total))
        throw std::runtime_error("TILES81 map did not exercise both paths");
      newmap.resize(total);
      auto* tiles = Upload(newmap);
      const std::size_t live = std::size_t(slots) * (pair ? 512 : 2048);
      const auto bytes = (live + 64) * sizeof(__half);
      __half *ref = nullptr, *got = nullptr;
      CheckHip(hipMalloc(&ref, bytes), "reference output");
      CheckHip(hipMalloc(&got, bytes), "packed output");
      auto run = [&](bool test) {
        const bool ok =
            test ? q::Q4Mapped81(pair ? gate : down, pair ? up : nullptr,
                                 pair ? x : middle, tiles, total, wide, bd,
                                 pair ? rows : ids, ids, got, st, 2)
            : pair ? q::RoutedMappedGatedF16Gemm(gate, up, type, x, map, count,
                                                 bd, rows, ids, ref, 512, 2048,
                                                 st, 2, 0, 128)
                   : q::RoutedMappedF16Gemm(down, type, middle, map, count, bd,
                                            ids, ids, ref, 2048, 512, st, 2,
                                            false);
        if (!ok)
          throw std::runtime_error("TILES81 launch");
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "mapped sync");
        const auto a =
            Download(reinterpret_cast<const std::uint16_t*>(ref), live + 64);
        const auto b =
            Download(reinterpret_cast<const std::uint16_t*>(got), live + 64);
        for (std::size_t j = 0; j < live + 64; ++j) {
          if (a[j] != b[j] ||
              (j < live ? (a[j] & 0x7c00u) == 0x7c00u : a[j] != 0xffffu)) {
            std::fprintf(
                stderr,
                "TILES81 failure n=%u pair=%d index=%zu ref=%04x got=%04x\n", n,
                int(pair), j, unsigned(a[j]), unsigned(b[j]));
            throw std::runtime_error("TILES81 mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(ref, 255, bytes, st), "reference poison");
      CheckHip(hipMemsetAsync(got, 255, bytes, st), "output poison");
      run(false);
      run(true);
      check();
      float times[2][7];
      for (int j = 0; j < 7; ++j) {
        for (int r = 0; r < 2; ++r) {
          const int p = (j + r) & 1;
          CheckHip(hipEventRecord(start, st), "start");
          for (int s = 0; s < 3; ++s)
            run(p != 0);
          CheckHip(hipEventRecord(end, st), "end");
          CheckHip(hipEventSynchronize(end), "stop");
          CheckHip(hipEventElapsedTime(&times[p][j], start, end), "time");
        }
      }
      check();
      for (int t = 0; t < 7; ++t)
        std::printf(
            "TILES81 trial=%d mode=%u n=%u %s base_us=%.3f new_us=%.3f\n", t,
            mode, n, pair ? "pair" : "down", times[0][t] * 1000.f / 3.f,
            times[1][t] * 1000.f / 3.f);
      for (auto& v : times)
        std::sort(v, v + 7);
      std::printf(
          "TILES81 mode=%u n=%u %s exact blocks=%u wide=%u tail=%u "
          "base_us=%.3f new_us=%.3f\n",
          mode, n, pair ? "pair" : "down", count, wide, total - wide,
          times[0][3] * 1000.f / 3.f, times[1][3] * 1000.f / 3.f);
      if (pair)
        middle = ref;
      else
        CheckHip(hipFree(ref), "free ref");
      CheckHip(hipFree(got), "free got");
      CheckHip(hipFree(map), "free map");
      CheckHip(hipFree(tiles), "free wide map");
    }
    for (void* p : std::vector<void*>{x, rows, ids, bd, middle})
      CheckHip(hipFree(p), "free data");
  }
  for (void* p : std::vector<void*>{gate, up, down})
    CheckHip(hipFree(p), "free weight");
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckPipe89(unsigned mode) {
  using I = std::int32_t;
  constexpr unsigned one = q::route74::kOne;
  constexpr auto type = q::WeightType::kQ4_0_ROCMFP4_FAST;
  std::uint32_t seed = 0x74fa1bU;
  auto weights = [&]() {
    std::vector<std::uint8_t> data(one);
    for (unsigned i = 0; i < one; i += 17) {
      for (int j = 0; j < 16; j += 4) {
        const auto r = NextRandom(&seed);
        std::memcpy(data.data() + i + j, &r, 4);
      }
      data[i + 16] = 14 + NextRandom(&seed) % 26;
    }
    return Upload(data);
  };
  auto* gate = weights();
  auto* up = weights();
  auto* down = weights();
  hipStream_t st{};
  hipEvent_t start, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  // 1,024 slots per 16 experts, including fragment edges and multi-tile tails.
  constexpr unsigned pattern[] = {1,  8,  15, 16, 17, 41,  32,  55,
                                  48, 55, 63, 65, 91, 127, 150, 240};
  for (unsigned n : {2048u, 8192u}) {
    const unsigned slots = 8 * n;
    unsigned counts[256];
    std::vector<I> bounds(257), tokens, order;
    std::vector<__half> input(std::size_t(n) * 2048);
    for (auto& v : input)
      v = __float2half(Uniform(&seed, .16f));
    unsigned next = 0;
    for (unsigned e = 0; e < 256; ++e) {
      counts[e] = pattern[e % 16] * (n / 2048);
      for (unsigned j = 0; j < counts[e]; ++j) {
        const unsigned index = (719 * next + 31) % slots;
        tokens.push_back(index / 8);
        order.push_back(index);
        ++next;
      }
      while (order.size() % 16) {
        tokens.push_back(-1);
        order.push_back(-1);
      }
      bounds[e + 1] = static_cast<I>(order.size());
    }
    if (next != slots)
      throw std::runtime_error("PIPE89 routing");
    auto* x = Upload(input);
    auto* rows = Upload(tokens);
    auto* ids = Upload(order);
    auto* bd = Upload(bounds);
    __half* middle = nullptr;
    for (bool pair : {true, false}) {
      const unsigned channels = pair ? 8 : 16, width = pair ? 128 : 64;
      std::vector<I> blocks(channels * (slots / width + 256));
      const unsigned count =
          q::Q4Map67(blocks.data(), counts, width, channels, true);
      blocks.resize(count);
      auto* map = Upload(blocks);
      const std::size_t live = std::size_t(slots) * (pair ? 512 : 2048);
      const auto bytes = (live + 64) * sizeof(__half);
      __half *ref = nullptr, *got = nullptr;
      CheckHip(hipMalloc(&ref, bytes), "reference output");
      CheckHip(hipMalloc(&got, bytes), "packed output");
      auto run = [&](bool test) {
        const bool ok =
            test ? q::Q4Pipe89(pair ? gate : down, pair ? up : nullptr,
                               pair ? x : middle, map, count, bd,
                               pair ? rows : ids, ids, got, st, mode)
            : pair ? q::RoutedMappedGatedF16Gemm(gate, up, type, x, map, count,
                                                 bd, rows, ids, ref, 512, 2048,
                                                 st, 2, 0, 128)
                   : q::RoutedMappedF16Gemm(down, type, middle, map, count, bd,
                                            ids, ids, ref, 2048, 512, st, 2,
                                            false);
        if (!ok)
          throw std::runtime_error("PIPE89 launch");
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "mapped sync");
        const auto a =
            Download(reinterpret_cast<const std::uint16_t*>(ref), live + 64);
        const auto b =
            Download(reinterpret_cast<const std::uint16_t*>(got), live + 64);
        for (std::size_t j = 0; j < live + 64; ++j) {
          if (a[j] != b[j] ||
              (j < live ? (a[j] & 0x7c00u) == 0x7c00u : a[j] != 0xffffu)) {
            std::fprintf(
                stderr,
                "PIPE89 failure n=%u pair=%d index=%zu ref=%04x got=%04x\n", n,
                int(pair), j, unsigned(a[j]), unsigned(b[j]));
            throw std::runtime_error("PIPE89 mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(ref, 255, bytes, st), "reference poison");
      CheckHip(hipMemsetAsync(got, 255, bytes, st), "output poison");
      run(false);
      run(true);
      check();
      float times[2][7];
      for (int j = 0; j < 7; ++j) {
        for (int r = 0; r < 2; ++r) {
          const int p = (j + r) & 1;
          CheckHip(hipEventRecord(start, st), "start");
          for (int s = 0; s < 3; ++s)
            run(p != 0);
          CheckHip(hipEventRecord(end, st), "end");
          CheckHip(hipEventSynchronize(end), "stop");
          CheckHip(hipEventElapsedTime(&times[p][j], start, end), "time");
        }
      }
      check();
      for (int t = 0; t < 7; ++t)
        std::printf(
            "PIPE89 trial=%d mode=%u n=%u %s base_us=%.3f new_us=%.3f\n", t,
            mode, n, pair ? "pair" : "down", times[0][t] * 1000.f / 3.f,
            times[1][t] * 1000.f / 3.f);
      for (auto& v : times)
        std::sort(v, v + 7);
      std::printf(
          "PIPE89 mode=%u n=%u %s exact blocks=%u base_us=%.3f new_us=%.3f\n",
          mode, n, pair ? "pair" : "down", count, times[0][3] * 1000.f / 3.f,
          times[1][3] * 1000.f / 3.f);
      if (pair)
        middle = ref;
      else
        CheckHip(hipFree(ref), "free ref");
      CheckHip(hipFree(got), "free got");
      CheckHip(hipFree(map), "free map");
    }
    for (void* p : std::vector<void*>{x, rows, ids, bd, middle})
      CheckHip(hipFree(p), "free data");
  }
  for (void* p : std::vector<void*>{gate, up, down})
    CheckHip(hipFree(p), "free weight");
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckPF97(unsigned mode) {
  using I = std::int32_t;
  constexpr unsigned one = q::route74::kOne;
  constexpr auto type = q::WeightType::kQ4_0_ROCMFP4_FAST;
  std::uint32_t seed = 0x74fa1bU;
  auto weights = [&]() {
    std::vector<std::uint8_t> data(one);
    for (unsigned i = 0; i < one; i += 17) {
      for (int j = 0; j < 16; j += 4) {
        const auto r = NextRandom(&seed);
        std::memcpy(data.data() + i + j, &r, 4);
      }
      data[i + 16] = 14 + NextRandom(&seed) % 26;
    }
    return Upload(data);
  };
  auto* gate = weights();
  auto* up = weights();
  auto* down = weights();
  hipStream_t st{};
  hipEvent_t start, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  // 1,024 slots per 16 experts, including fragment edges and multi-tile tails.
  constexpr unsigned pattern[] = {1,  8,  15, 16, 17, 41,  32,  55,
                                  48, 55, 63, 65, 91, 127, 150, 240};
  for (unsigned n : {2048u, 8192u}) {
    const unsigned slots = 8 * n;
    unsigned counts[256];
    std::vector<I> bounds(257), tokens, order;
    std::vector<__half> input(std::size_t(n) * 2048);
    for (auto& v : input)
      v = __float2half(Uniform(&seed, .16f));
    unsigned next = 0;
    for (unsigned e = 0; e < 256; ++e) {
      counts[e] = pattern[e % 16] * (n / 2048);
      for (unsigned j = 0; j < counts[e]; ++j) {
        const unsigned index = (719 * next + 31) % slots;
        tokens.push_back(index / 8);
        order.push_back(index);
        ++next;
      }
      while (order.size() % 16) {
        tokens.push_back(-1);
        order.push_back(-1);
      }
      bounds[e + 1] = static_cast<I>(order.size());
    }
    if (next != slots)
      throw std::runtime_error("PF97 routing");
    auto* x = Upload(input);
    auto* rows = Upload(tokens);
    auto* ids = Upload(order);
    auto* bd = Upload(bounds);
    __half* middle = nullptr;
    for (bool pair : {true, false}) {
      const unsigned channels = pair ? 8 : 16, width = pair ? 128 : 64;
      std::vector<I> blocks(channels * (slots / width + 256));
      const unsigned count =
          q::Q4Map67(blocks.data(), counts, width, channels, true);
      blocks.resize(count);
      auto* map = Upload(blocks);
      const std::size_t live = std::size_t(slots) * (pair ? 512 : 2048);
      const auto bytes = (live + 64) * sizeof(__half);
      __half *ref = nullptr, *got = nullptr;
      CheckHip(hipMalloc(&ref, bytes), "reference output");
      CheckHip(hipMalloc(&got, bytes), "packed output");
      auto run = [&](bool test) {
        const bool ok =
            test ? q::Q4PF97(pair ? gate : down, pair ? up : nullptr,
                             pair ? x : middle, map, count, bd,
                             pair ? rows : ids, ids, got, st, mode)
            : pair ? q::RoutedMappedGatedF16Gemm(gate, up, type, x, map, count,
                                                 bd, rows, ids, ref, 512, 2048,
                                                 st, 2, 0, 128)
                   : q::RoutedMappedF16Gemm(down, type, middle, map, count, bd,
                                            ids, ids, ref, 2048, 512, st, 2,
                                            false);
        if (!ok)
          throw std::runtime_error("PF97 launch");
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "mapped sync");
        const auto a =
            Download(reinterpret_cast<const std::uint16_t*>(ref), live + 64);
        const auto b =
            Download(reinterpret_cast<const std::uint16_t*>(got), live + 64);
        for (std::size_t j = 0; j < live + 64; ++j) {
          if (a[j] != b[j] ||
              (j < live ? (a[j] & 0x7c00u) == 0x7c00u : a[j] != 0xffffu)) {
            std::fprintf(
                stderr,
                "PF97 failure n=%u pair=%d index=%zu ref=%04x got=%04x\n", n,
                int(pair), j, unsigned(a[j]), unsigned(b[j]));
            throw std::runtime_error("PF97 mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(ref, 255, bytes, st), "reference poison");
      CheckHip(hipMemsetAsync(got, 255, bytes, st), "output poison");
      run(false);
      run(true);
      check();
      float times[2][7];
      for (int j = 0; j < 7; ++j) {
        for (int r = 0; r < 2; ++r) {
          const int p = (j + r) & 1;
          CheckHip(hipEventRecord(start, st), "start");
          for (int s = 0; s < 3; ++s)
            run(p != 0);
          CheckHip(hipEventRecord(end, st), "end");
          CheckHip(hipEventSynchronize(end), "stop");
          CheckHip(hipEventElapsedTime(&times[p][j], start, end), "time");
        }
      }
      check();
      for (int t = 0; t < 7; ++t)
        std::printf("PF97 trial=%d mode=%u n=%u %s base_us=%.3f new_us=%.3f\n",
                    t, mode, n, pair ? "pair" : "down",
                    times[0][t] * 1000.f / 3.f, times[1][t] * 1000.f / 3.f);
      for (auto& v : times)
        std::sort(v, v + 7);
      std::printf(
          "PF97 mode=%u n=%u %s exact blocks=%u base_us=%.3f new_us=%.3f\n",
          mode, n, pair ? "pair" : "down", count, times[0][3] * 1000.f / 3.f,
          times[1][3] * 1000.f / 3.f);
      if (pair)
        middle = ref;
      else
        CheckHip(hipFree(ref), "free ref");
      CheckHip(hipFree(got), "free got");
      CheckHip(hipFree(map), "free map");
    }
    for (void* p : std::vector<void*>{x, rows, ids, bd, middle})
      CheckHip(hipFree(p), "free data");
  }
  for (void* p : std::vector<void*>{gate, up, down})
    CheckHip(hipFree(p), "free weight");
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckPP98(unsigned mode) {
  using I = std::int32_t;
  constexpr unsigned one = q::route74::kOne;
  std::uint32_t seed = 0x74fa1bU;
  auto weights = [&]() {
    std::vector<std::uint8_t> data(one);
    for (unsigned i = 0; i < one; i += 17) {
      for (int j = 0; j < 16; j += 4) {
        const auto r = NextRandom(&seed);
        std::memcpy(data.data() + i + j, &r, 4);
      }
      data[i + 16] = 14 + NextRandom(&seed) % 26;
    }
    return Upload(data);
  };
  auto* gate = weights();
  auto* up = weights();
  auto* down = weights();
  hipStream_t st{};
  hipEvent_t start, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&start), "start");
  CheckHip(hipEventCreate(&end), "end");
  // 1,024 slots per 16 experts, including fragment edges and multi-tile tails.
  constexpr unsigned pattern[] = {1,  8,  15, 16, 17, 41,  32,  55,
                                  48, 55, 63, 65, 91, 127, 150, 240};
  for (unsigned n : {1600u, 1602u, 2048u, 8192u}) {
    const unsigned slots = 8 * n;
    unsigned counts[256];
    std::vector<I> bounds(257), tokens, order;
    std::vector<__half> input(std::size_t(n) * 2048);
    for (auto& v : input)
      v = __float2half(Uniform(&seed, .16f));
    unsigned next = 0, cumulative = 0;
    for (unsigned e = 0; e < 256; ++e) {
      cumulative += pattern[e % 16];
      counts[e] = cumulative * n / 2048 - next;
      for (unsigned j = 0; j < counts[e]; ++j) {
        const unsigned index = (719 * next + 31) % slots;
        tokens.push_back(index / 8);
        order.push_back(index);
        ++next;
      }
      while (order.size() % 16) {
        tokens.push_back(-1);
        order.push_back(-1);
      }
      bounds[e + 1] = static_cast<I>(order.size());
    }
    if (next != slots)
      throw std::runtime_error("PP98 routing");
    auto* x = Upload(input);
    auto* rows = Upload(tokens);
    auto* ids = Upload(order);
    auto* bd = Upload(bounds);
    __half* middle = nullptr;
    for (bool pair : {true, false}) {
      const unsigned channels = pair ? 8 : 16, width = pair ? 128 : 64;
      std::vector<I> blocks(channels * (slots / width + 256));
      const unsigned count =
          q::Q4Map67(blocks.data(), counts, width, channels, true);
      blocks.resize(count);
      auto* map = Upload(blocks);
      unsigned small = 0;
      if (q::Q4Map98(blocks.data(), counts, pair, mode, small) != count ||
          small == 0 || small >= count)
        throw std::runtime_error("PP98 map");
      auto* split = Upload(blocks);
      std::printf("PP98 plan mode=%u n=%u %s blocks=%u short=%u\n", mode, n,
                  pair ? "pair" : "down", count, small);
      const std::size_t live = std::size_t(slots) * (pair ? 512 : 2048);
      const auto bytes = (live + 64) * sizeof(__half);
      __half *ref = nullptr, *got = nullptr;
      CheckHip(hipMalloc(&ref, bytes), "reference output");
      CheckHip(hipMalloc(&got, bytes), "packed output");
      auto run = [&](bool test) {
        const bool ok =
            test ? q::Q4PP98(pair ? gate : down, pair ? up : nullptr,
                             pair ? x : middle, split, count, bd,
                             pair ? rows : ids, ids, got, st, mode, small)
                 : q::Q4PF97(pair ? gate : down, pair ? up : nullptr,
                             pair ? x : middle, map, count, bd,
                             pair ? rows : ids, ids, ref, st, pair ? 2 : 1);
        if (!ok)
          throw std::runtime_error("PP98 launch");
      };
      auto check = [&]() {
        CheckHip(hipStreamSynchronize(st), "mapped sync");
        const auto a =
            Download(reinterpret_cast<const std::uint16_t*>(ref), live + 64);
        const auto b =
            Download(reinterpret_cast<const std::uint16_t*>(got), live + 64);
        for (std::size_t j = 0; j < live + 64; ++j) {
          if (a[j] != b[j] ||
              (j < live ? (a[j] & 0x7c00u) == 0x7c00u : a[j] != 0xffffu)) {
            std::fprintf(
                stderr,
                "PP98 failure n=%u pair=%d index=%zu ref=%04x got=%04x\n", n,
                int(pair), j, unsigned(a[j]), unsigned(b[j]));
            throw std::runtime_error("PP98 mismatch");
          }
        }
      };
      CheckHip(hipMemsetAsync(ref, 255, bytes, st), "reference poison");
      CheckHip(hipMemsetAsync(got, 255, bytes, st), "output poison");
      run(false);
      run(true);
      check();
      float times[2][7];
      for (int j = 0; j < 7; ++j) {
        for (int r = 0; r < 2; ++r) {
          const int p = (j + r) & 1;
          CheckHip(hipEventRecord(start, st), "start");
          for (int s = 0; s < 3; ++s)
            run(p != 0);
          CheckHip(hipEventRecord(end, st), "end");
          CheckHip(hipEventSynchronize(end), "stop");
          CheckHip(hipEventElapsedTime(&times[p][j], start, end), "time");
        }
      }
      check();
      for (int t = 0; t < 7; ++t)
        std::printf("PP98 trial=%d mode=%u n=%u %s base_us=%.3f new_us=%.3f\n",
                    t, mode, n, pair ? "pair" : "down",
                    times[0][t] * 1000.f / 3.f, times[1][t] * 1000.f / 3.f);
      for (auto& v : times)
        std::sort(v, v + 7);
      std::printf(
          "PP98 mode=%u n=%u %s exact blocks=%u base_us=%.3f new_us=%.3f\n",
          mode, n, pair ? "pair" : "down", count, times[0][3] * 1000.f / 3.f,
          times[1][3] * 1000.f / 3.f);
      if (pair)
        middle = ref;
      else
        CheckHip(hipFree(ref), "free ref");
      CheckHip(hipFree(got), "free got");
      CheckHip(hipFree(map), "free map");
      CheckHip(hipFree(split), "free split");
    }
    for (void* p : std::vector<void*>{x, rows, ids, bd, middle})
      CheckHip(hipFree(p), "free data");
  }
  for (void* p : std::vector<void*>{gate, up, down})
    CheckHip(hipFree(p), "free weight");
  CheckHip(hipEventDestroy(start), "free start");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

// Group-two pack: rows 2g and 2g+1 interleave their K blocks.
std::size_t GroupedBlockOff(std::size_t expert, std::size_t row, std::size_t kb,
                            std::size_t m, std::size_t k, int stride) {
  const std::size_t row_bytes = (k / 32) * static_cast<std::size_t>(stride);
  const std::size_t group = row & ~std::size_t{1};
  const std::size_t in = row & 1;
  return expert * m * row_bytes + group * row_bytes +
         (in + kb * 2) * static_cast<std::size_t>(stride);
}

struct GroupedExperts {
  std::vector<std::uint8_t> packed;
  std::vector<float> values;
};

GroupedExperts MakeGrouped101(std::size_t e, std::size_t m, std::size_t k,
                              std::uint32_t seed) {
  GroupedExperts w;
  constexpr int stride = 17;
  w.packed.assign(e * m * (k / 32) * stride, 0);
  w.values.resize(e * m * k);
  for (std::size_t expert = 0; expert < e; ++expert) {
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t kb = 0; kb < k / 32; ++kb) {
        std::uint8_t* blk =
            w.packed.data() + GroupedBlockOff(expert, row, kb, m, k, stride);
        for (int i = 0; i < 16; ++i)
          blk[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
        blk[16] = static_cast<std::uint8_t>(14 + NextRandom(&seed) % 26);
        float* dst = w.values.data() + ((expert * m + row) * k) + kb * 32;
        for (int j = 0; j < 32; ++j) {
          const int byte = j < 16 ? blk[j] : blk[j - 16];
          const int nib = j < 16 ? (byte & 0xF) : (byte >> 4);
          const int code =
              static_cast<int>(q::fp4_f16::Fp4CodeBiased(nib)) - 32;
          const std::uint16_t hbits = q::fp4_f16::Fp4Ue4m3ToHalfU16(blk[16]);
          __half h;
          std::memcpy(&h, &hbits, 2);
          dst[j] = static_cast<float>(code) * __half2float(h);
        }
      }
    }
  }
  return w;
}

GroupedExperts MakeGrouped141(std::size_t e, std::size_t m, std::size_t k,
                              std::uint32_t seed) {
  GroupedExperts w;
  constexpr int stride = 21;
  w.packed.assign(e * m * (k / 32) * stride, 0);
  w.values.resize(e * m * k);
  for (std::size_t expert = 0; expert < e; ++expert) {
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t kb = 0; kb < k / 32; ++kb) {
        std::uint8_t* blk =
            w.packed.data() + GroupedBlockOff(expert, row, kb, m, k, stride);
        std::uint32_t high = 0;
        for (int j = 0; j < 32; ++j) {
          const int u = static_cast<int>(NextRandom(&seed) % 32);
          if (j < 16)
            blk[j] = static_cast<std::uint8_t>((blk[j] & 0xF0) | (u & 15));
          else
            blk[j - 16] = static_cast<std::uint8_t>((blk[j - 16] & 0x0F) |
                                                    ((u & 15) << 4));
          if (u & 16)
            high |= 1U << j;
        }
        std::memcpy(blk + 16, &high, 4);
        blk[20] = static_cast<std::uint8_t>(60 + NextRandom(&seed) % 31);
        float* dst = w.values.data() + ((expert * m + row) * k) + kb * 32;
        const double scale = superroc::core::Fp5ScaleOf(blk[20]);
        for (int j = 0; j < 32; ++j)
          dst[j] =
              static_cast<float>(superroc::core::Fp5CodeAt(blk, j) * scale);
      }
    }
  }
  return w;
}

void HostGemm(const float* weights, std::size_t m, std::size_t k,
              const float* x, double* out) {
  for (std::size_t row = 0; row < m; ++row) {
    double sum = 0.0;
    const float* w = weights + row * k;
    for (std::size_t i = 0; i < k; ++i)
      sum += static_cast<double>(w[i]) * static_cast<double>(x[i]);
    out[row] = sum;
  }
}

void HostGemm141(const std::uint8_t* packed, std::size_t expert, std::size_t m,
                 std::size_t k, const float* x, double* out) {
  constexpr int stride = 21;
  for (std::size_t row = 0; row < m; ++row) {
    double sum = 0.0;
    for (std::size_t kb = 0; kb < k / 32; ++kb) {
      const std::uint8_t* blk =
          packed + GroupedBlockOff(expert, row, kb, m, k, stride);
      const double scale = superroc::core::Fp5ScaleOf(blk[20]);
      for (int j = 0; j < 32; ++j) {
        sum += static_cast<double>(superroc::core::Fp5CodeAt(blk, j)) * scale *
               static_cast<double>(x[kb * 32 + static_cast<std::size_t>(j)]);
      }
    }
    out[row] = sum;
  }
}

bool CheckFp5Shape(q::WeightType type, bool pair, std::uint32_t seed) {
  constexpr std::size_t experts = 256;
  constexpr std::size_t used = 8;
  constexpr std::size_t tokens = 32;
  const std::size_t m = pair ? 512 : 2048;
  const std::size_t k = pair ? 2048 : 512;
  const bool fp5 = type == q::WeightType::kQ5_0_ROCMFP5;
  GroupedExperts gate = fp5 ? MakeGrouped141(experts, m, k, seed)
                            : MakeGrouped101(experts, m, k, seed);
  GroupedExperts up =
      pair ? (fp5 ? MakeGrouped141(experts, m, k, seed ^ 0x9E3779B9U)
                  : MakeGrouped101(experts, m, k, seed ^ 0x9E3779B9U))
           : GroupedExperts{};
  const std::size_t slots = tokens * used;
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const auto e = static_cast<std::int32_t>(NextRandom(&state) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
        chosen.push_back(e);
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(tokens * k);
  for (float& v : x)
    v = Uniform(&state, 0.16F);
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids)
    ++counts[e];
  std::uint8_t* d_w = Upload(gate.packed);
  std::uint8_t* d_up = pair ? Upload(up.packed) : nullptr;
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x_half[i] = __float2half(x[i]);
  const std::uint32_t tile_rows = pair ? 128 : 64;
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t j = 0; j < (padded + tile_rows - 1) / tile_rows; ++j)
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
  }
  __half* d_x = Upload(x_half);
  std::int32_t* d_tiles = Upload(tiles);
  std::vector<__half> zero_out(slots * m, __float2half(0.0F));
  __half* d_out = Upload(zero_out);
  const bool launched =
      pair ? q::RoutedGatedF16Gemm(d_w, d_up, type, d_x, d_tiles,
                                   static_cast<std::uint32_t>(tiles.size()),
                                   d_bounds, d_rows_token, d_rows_slot, d_out,
                                   m, k, nullptr, 2)
           : q::RoutedF16Gemm(d_w, type, d_x, d_tiles,
                              static_cast<std::uint32_t>(tiles.size()),
                              tile_rows, d_bounds, d_rows_token, d_rows_slot,
                              nullptr, nullptr, d_out, m, k, nullptr, 2, 128,
                              true);
  if (!launched)
    throw std::runtime_error("FP5 prompt launch rejected the shape");
  CheckHip(hipDeviceSynchronize(), "FP5 prompt GEMM");
  const auto got = Download(d_out, slots * m);
  double worst = 0.0, scale = 0.0, num = 0.0, den_a = 0.0, den_b = 0.0;
  std::vector<double> gate_row(m), up_row(m);
  for (std::size_t s = 0; s < slots; ++s) {
    const float* xv = x.data() + (s / used) * k;
    const auto expert = static_cast<std::size_t>(ids[s]);
    if (fp5) {
      HostGemm141(gate.packed.data(), expert, m, k, xv, gate_row.data());
      if (pair)
        HostGemm141(up.packed.data(), expert, m, k, xv, up_row.data());
    } else {
      const float* gw = gate.values.data() + expert * m * k;
      HostGemm(gw, m, k, xv, gate_row.data());
      if (pair) {
        const float* uw = up.values.data() + expert * m * k;
        HostGemm(uw, m, k, xv, up_row.data());
      }
    }
    for (std::size_t row = 0; row < m; ++row) {
      double ref = gate_row[row];
      if (pair) {
        const double g = gate_row[row];
        ref = (g / (1.0 + std::exp(-g))) * up_row[row];
      }
      const float f = __half2float(got[s * m + row]);
      if (!std::isfinite(f) || !std::isfinite(ref))
        throw std::runtime_error("FP5 prompt output is not finite");
      worst = std::max(worst, OrInf(std::abs(ref - f)));
      scale = std::max(scale, std::abs(ref));
      num += f * ref;
      den_a += static_cast<double>(f) * f;
      den_b += ref * ref;
    }
  }
  const double cosine = num / std::sqrt(den_a * den_b);
  std::cout << (fp5 ? "FP5-141" : "FP4-101") << " prompt "
            << (pair ? "pair" : "down") << " E=" << experts << " m=" << m
            << " k=" << k << " group=2: worst |F16 - F64| " << worst
            << ", cosine " << cosine << " (scale " << scale << ")\n";
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_up),
                  static_cast<void*>(d_ids), static_cast<void*>(d_counts),
                  static_cast<void*>(d_bounds), static_cast<void*>(d_cursors),
                  static_cast<void*>(d_rows_token),
                  static_cast<void*>(d_rows_slot), static_cast<void*>(d_x),
                  static_cast<void*>(d_tiles), static_cast<void*>(d_out)}) {
    if (p)
      (void)hipFree(p);
  }
  Result r{0.0, worst, 0.0, scale, 0.0, 0.0, cosine};
  return OkFp4(r);
}

bool CheckFp5Prompt() {
  bool ok = true;
  ok = CheckFp5Shape(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 0xF51001U) && ok;
  ok = CheckFp5Shape(q::WeightType::kQ4_0_ROCMFP4_FAST, false, 0xF51002U) && ok;
  ok = CheckFp5Shape(q::WeightType::kQ5_0_ROCMFP5, true, 0xF51401U) && ok;
  ok = CheckFp5Shape(q::WeightType::kQ5_0_ROCMFP5, false, 0xF51402U) && ok;
  return ok;
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    if (const char* v = std::getenv("SUPERROC_TEST_PP98")) {
      if (*v < '1' || *v > '3' || v[1])
        return 2;
      CheckPP98(*v - '0');
      return 0;
    }
    if (const char* v = std::getenv("SUPERROC_TEST_PF97")) {
      if (*v < '1' || *v > '4' || v[1])
        return 2;
      CheckPF97(*v - '0');
      return 0;
    }
    if (const char* v = std::getenv("SUPERROC_TEST_PIPE89")) {
      if (*v < '1' || *v > '4' || v[1])
        return 2;
      CheckPipe89(*v - '0');
      return 0;
    }
    if (const char* v = std::getenv("SUPERROC_TEST_TILES81")) {
      if ((*v != '1' && *v != '2') || v[1])
        return 2;
      CheckTiles81(*v - '0');
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_Q4ROUTE74")) {
      CheckRoute74();
      return 0;
    }
    ReportVectorAccuracy();
    CheckVectorGrouping();
    CheckVectorGrouping(true);
    CheckPairedMmq();
    CheckPairedK256Contract();
    CheckQ6KMoE();
    bool ok = true;
    // Gate/up view: 64 experts, top-10, 640 x 2560 Q4_K.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x1234ABCDU)) &&
         ok;
    // Down view: single-expert slot rows, 2560 x 640 Q5_1.
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x0BADF00DU,
                64)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 97, 1, 8, 129, 640, 0x51516464U, 64)) &&
         ok;
    // Q5_K gate/up view (one layer).
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x5A5A0001U)) &&
         ok;
    // Q8_0 down view (five layers keep Q8_0 down projections).
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x0C0FFEE0U,
                64)) &&
         ok;
    // Ragged rows against the 128-row tile and a tiny batch.
    ok = Ok(Run(q::WeightType::kQ4_K, 40, 4, 8, 201, 512, 0xDEADBEEFU)) && ok;
    // Paired waves must retain unsaturated SiLU arithmetic and protect the
    // last odd output row in short and partial token groups.
    for (auto type : {q::WeightType::kQ4_K, q::WeightType::kQ5_K}) {
      for (std::size_t rows : {1U, 8U, 9U, 32U, 33U, 65U, 129U}) {
        ok = Ok(Run(type, rows, 1, 1, 65, 256, 0x5A1711U, 48, 0.002F)) && ok;
      }
    }
    // The 16-row tile (small buckets) on every type.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x16161616U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x16160002U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x16160003U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x16160004U,
                16)) &&
         ok;
    // FP4 routed experts, 512 experts, top-10.
    CheckFp4DecodeExact();
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 16, 10, 512, 640,
                      2560, 0xF40116U, 16)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 96, 10, 512, 640,
                      2560, 0xF40196U, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 1024, 10, 512,
                      640, 2560, 0xF41024U, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 2048, 10, 512,
                      640, 2560, 0xF42048U, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 2048, 10, 512,
                      640, 2560, 0xF42016U, 16)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4, false, 1024, 10, 512, 640,
                      2560, 0xF01024U, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 16, 10, 512,
                      2560, 640, 0xF40116DU, 16)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 96, 10, 512,
                      2560, 640, 0xF40196DU, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 1024, 10, 512,
                      2560, 640, 0xF41024DU, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 2048, 10, 512,
                      2560, 640, 0xF42048DU, 64)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4_FAST, true, 2048, 10, 512,
                      2560, 640, 0xF42048DEU, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4, false, 1024, 10, 512, 2560,
                      640, 0xF01024DU, 48)) &&
         ok;
    ok = OkFp4(RunFp4(q::WeightType::kQ4_0_ROCMFP4, false, 2048, 10, 512, 2560,
                      640, 0xF02048DU, 64)) &&
         ok;
    // Matched-geometry stock runs for the side-by-side error comparison.
    ok = Ok(Run(q::WeightType::kQ4_K, 2048, 10, 512, 640, 2560, 0xF4AA2048U,
                48)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 2048, 10, 512, 2560, 640, 0xF4AA2048DU,
                64)) &&
         ok;
    ok = OkFp4VsW8A8(RunFp4VsW8A8(0xF41C0DEU, true)) && ok;
    ok = CheckFp5Prompt() && ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
