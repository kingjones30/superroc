#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc85.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/pack63.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62_api.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;
namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

constexpr std::uint32_t kTokens = 19;
constexpr std::uint32_t kHidden = 2560;
constexpr std::uint32_t kStreams = 4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

// Fusing the projection must preserve every downstream representation,
// including the inject partials' reduction order and quantization ties.
void CheckFusedProjection(std::uint32_t tokens, std::size_t hidden,
                          std::size_t rank) {
  const std::size_t kDim = kStreams * hidden;
  const std::size_t mixed_count = static_cast<std::size_t>(tokens) * hidden;
  const std::size_t inject_count = static_cast<std::size_t>(tokens) * kStreams *
                                   q::HcInjectPartsVec4(hidden);
  const std::size_t q8_bytes = q::Q8TiledBytes(tokens, hidden);
  const auto low =
      MakeValues(static_cast<std::size_t>(tokens) * rank, 0x12345678U, 1.0F);
  const auto norm =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, 0x87654321U, 0.5F);
  std::vector<__half> low_half(low.size()), norm_half(norm.size());
  std::transform(low.begin(), low.end(), low_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::transform(norm.begin(), norm.end(), norm_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::vector<std::uint8_t> weights(kDim * (rank / 32) * 34);
  std::uint32_t seed = 0xABCD0123U;
  for (std::size_t block = 0; block < weights.size() / 34; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  HipBuffer<std::uint8_t> d_up(weights.size());
  HipBuffer<__half> d_low(low.size()), d_norm(norm.size());
  HipBuffer<float> d_inject_w(kStreams * kDim);
  HipBuffer<float> d_gate(norm.size()), d_ref(mixed_count), d_out(mixed_count);
  HipBuffer<__half> d_ref_half(mixed_count), d_out_half(mixed_count);
  HipBuffer<std::uint8_t> d_ref_q8(q8_bytes), d_out_q8(q8_bytes);
  HipBuffer<float> d_ref_inject(inject_count), d_out_inject(inject_count);
  CheckHip(hipMemcpy(d_up.get(), weights.data(), d_up.bytes(),
                     hipMemcpyHostToDevice),
           "up weights");
  CheckHip(hipMemcpy(d_low.get(), low_half.data(), d_low.bytes(),
                     hipMemcpyHostToDevice),
           "low rank input");
  CheckHip(hipMemcpy(d_norm.get(), norm_half.data(), d_norm.bytes(),
                     hipMemcpyHostToDevice),
           "normalized streams");
  Upload(&d_inject_w, MakeValues(kStreams * kDim, 0xDEADBEEFU, 0.1F));
  CheckHip(hipMemset(d_ref_q8.get(), 0, q8_bytes), "clear reference Q8");
  CheckHip(hipMemset(d_out_q8.get(), 0, q8_bytes), "clear fused Q8");
  if (!q::DenseF16Gemm(d_up.get(), d_low.get(), d_gate.get(), tokens, kDim,
                       rank, nullptr)) {
    throw std::runtime_error("HC reference projection rejected");
  }
  q::HcMixEpilogueVec4F16(d_norm.get(), d_gate.get(), d_inject_w.get(),
                          d_ref.get(), d_ref_half.get(), d_ref_q8.get(),
                          d_ref_inject.get(), tokens, hidden, nullptr);
  const auto exact = [](auto& reference, auto& actual, const char* name) {
    std::vector<std::uint8_t> a(reference.bytes()), b(actual.bytes());
    CheckHip(
        hipMemcpy(a.data(), reference.get(), a.size(), hipMemcpyDeviceToHost),
        "reference download");
    CheckHip(hipMemcpy(b.data(), actual.get(), b.size(), hipMemcpyDeviceToHost),
             "fused download");
    if (a != b) {
      throw std::runtime_error(std::string("HC fusion changed ") + name);
    }
  };
  // Small case covers all optional outputs; the large ragged case also
  // replays the full path to catch cross-block races and tail writes.
  const unsigned first = tokens == 96 ? 0 : 7;
  const unsigned end = tokens == 96 ? 8 : 9;
  for (unsigned iteration = first; iteration < end; ++iteration) {
    const unsigned outputs = std::min(iteration, 7U);
    if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(),
                         outputs & 4 ? d_inject_w.get() : nullptr, d_out.get(),
                         outputs & 1 ? d_out_half.get() : nullptr,
                         outputs & 2 ? d_out_q8.get() : nullptr,
                         outputs & 4 ? d_out_inject.get() : nullptr, tokens,
                         hidden, rank, nullptr)) {
      throw std::runtime_error("HC fused projection rejected");
    }
    exact(d_ref, d_out, "F32 mixed row");
    if (outputs & 1)
      exact(d_ref_half, d_out_half, "F16 mixed row");
    if (outputs & 2)
      exact(d_ref_q8, d_out_q8, "Q8 mixed row");
    if (outputs & 4)
      exact(d_ref_inject, d_out_inject, "inject partials");
  }
  if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(), d_inject_w.get(),
                       nullptr, d_out_half.get(), nullptr, d_out_inject.get(),
                       tokens, hidden, rank, nullptr))
    throw std::runtime_error("HC F16-only projection rejected");
  exact(d_ref_half, d_out_half, "F16-only mixed row");
  exact(d_ref_inject, d_out_inject, "F16-only inject partials");
  if (hidden == 2560) {
    // Norm rows with NaN between them: the same rows, the same output.
    const std::size_t pitch = kDim + 128;
    std::vector<std::uint16_t> spaced(tokens * pitch, 0x7E00);
    for (std::size_t t = 0; t < tokens; ++t)
      std::memcpy(&spaced[t * pitch], &norm_half[t * kDim], kDim * 2);
    HipBuffer<std::uint16_t> d_spaced(spaced.size());
    CheckHip(hipMemcpy(d_spaced.get(), spaced.data(), d_spaced.bytes(),
                       hipMemcpyHostToDevice),
             "spaced norm rows");
    const auto* xn = reinterpret_cast<const __half*>(d_spaced.get());
    for (const bool fused : {true, false}) {
      for (void* p : {static_cast<void*>(d_out.get()),
                      static_cast<void*>(d_out_half.get())})
        CheckHip(hipMemset(p, 0, mixed_count * 2), "clear spaced output");
      if (!fused) {
        q::HcMixEpilogueVec4F16(
            xn, d_gate.get(), d_inject_w.get(), d_out.get(), d_out_half.get(),
            d_out_q8.get(), d_out_inject.get(), tokens, hidden, nullptr, pitch);
      } else if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), xn, d_inject_w.get(),
                                  d_out.get(), d_out_half.get(), d_out_q8.get(),
                                  d_out_inject.get(), tokens, hidden, rank,
                                  nullptr, q::kTokGroupDefault, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, 0,
                                  nullptr, pitch)) {
        throw std::runtime_error("HC projection of spaced rows rejected");
      }
      exact(d_ref, d_out, "F32 mixed row of spaced norms");
      exact(d_ref_half, d_out_half, "F16 mixed row of spaced norms");
      exact(d_ref_q8, d_out_q8, "Q8 mixed row of spaced norms");
      exact(d_ref_inject, d_out_inject, "inject partials of spaced norms");
    }
  }
  if (std::getenv("SUPERROC_TEST_HC90") && tokens == 2048) {
    hipEvent_t start, stop;
    CheckHip(hipEventCreate(&start), "start");
    CheckHip(hipEventCreate(&stop), "stop");
    for (int variant = 0; variant < 2; ++variant) {
      for (int round = 0; round < 8; ++round) {
        CheckHip(hipEventRecord(start, nullptr), "begin");
        for (int rep = 0; rep < 15; ++rep)
          if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(), nullptr,
                               nullptr, d_out_half.get(),
                               variant ? d_out_q8.get() : nullptr, nullptr,
                               tokens, hidden, rank, nullptr))
            throw std::runtime_error("HC90 timing rejected");
        CheckHip(hipEventRecord(stop, nullptr), "end");
        CheckHip(hipEventSynchronize(stop), "sync");
        float ms{};
        CheckHip(hipEventElapsedTime(&ms, start, stop), "duration");
        if (round)
          std::printf("HC90 case=%d rep=%d us=%.4f\n", variant, round,
                      ms * 1000 / 15);
      }
      exact(d_ref_half, d_out_half, "HC90 half");
      if (variant)
        exact(d_ref_q8, d_out_q8, "HC90 quant");
    }
    CheckHip(hipEventDestroy(start), "drop");
    CheckHip(hipEventDestroy(stop), "drop");
  }
  std::cerr << "HC projection fusion exact at " << tokens << " tokens\n";
}

}  // namespace

// The deferring combine that also writes the next mixer's inject partials
// (HcCombineF16 with defer_w and inject_w) runs with them written in place
// over the logits it reads. Each token's block reads and writes only its own
// rows when both layouts hold the same number of partials, so the in-place
// result must equal the result into a separate buffer bit for bit. The
// executor fuses the next inject only then (Executor::Combine).
void CheckInPlaceInjectPartials(std::uint32_t tokens, std::uint32_t hidden) {
  const std::size_t hc_dim = static_cast<std::size_t>(hidden) * kStreams;
  const std::uint32_t parts = q::HcInjectPartsVec4(hidden);
  const std::size_t logits =
      static_cast<std::size_t>(tokens) * kStreams * parts;
  const auto res = MakeValues(tokens * hc_dim, 0x13579BDFU, 1.0F);
  const auto block_out =
      MakeValues(tokens * std::size_t{hidden}, 0x2468ACE0U, 1.0F);
  const auto gamma = MakeValues(hc_dim, 0x0BADF00DU, 0.5F);
  const auto inject = MakeValues(logits, 0x51EDB00FU, 0.5F);
  const auto inject_w = MakeValues(kStreams * hc_dim, 0xFACEFEEDU, 0.05F);
  HipBuffer<float> d_res(tokens * hc_dim);
  HipBuffer<float> d_block(tokens * std::size_t{hidden});
  HipBuffer<float> d_gamma(hc_dim);
  HipBuffer<float> d_weight(kStreams * hc_dim);
  HipBuffer<float> d_in_place(logits);
  HipBuffer<float> d_logits(logits);
  HipBuffer<float> d_separate(logits);
  HipBuffer<float> d_defer(tokens * std::size_t{kStreams});
  HipBuffer<__half> d_xn(tokens * hc_dim);
  HipBuffer<std::uint8_t> d_xn_q8(q::Q8TiledBytes(tokens, hc_dim));
  Upload(&d_block, block_out);
  Upload(&d_gamma, gamma);
  Upload(&d_weight, inject_w);
  Upload(&d_res, res);
  Upload(&d_logits, inject);
  if (!q::HcCombineF16(d_res.get(), d_block.get(), d_logits.get(), parts,
                       d_gamma.get(), d_xn.get(), d_xn_q8.get(), tokens, hidden,
                       kStreams, 1e-6F, nullptr, d_defer.get(),
                       d_separate.get(), d_weight.get())) {
    throw std::runtime_error("deferring combine with inject declined");
  }
  Upload(&d_res, res);
  Upload(&d_in_place, inject);
  if (!q::HcCombineF16(d_res.get(), d_block.get(), d_in_place.get(), parts,
                       d_gamma.get(), d_xn.get(), d_xn_q8.get(), tokens, hidden,
                       kStreams, 1e-6F, nullptr, d_defer.get(),
                       d_in_place.get(), d_weight.get())) {
    throw std::runtime_error("deferring combine with inject declined");
  }
  CheckHip(hipDeviceSynchronize(), "in-place inject synchronization");
  const auto separate = Download(&d_separate, logits);
  const auto in_place = Download(&d_in_place, logits);
  if (std::memcmp(separate.data(), in_place.data(), logits * sizeof(float)) !=
      0) {
    throw std::runtime_error("in-place inject partials differ");
  }
  std::cerr << "in-place inject partials: " << tokens << " tokens, hidden "
            << hidden << ", " << parts << " parts, bit-identical\n";
}

// Compares FP4-form codes and scales from the producers' lane quantizer
// with superroc_fp4_k_q8_1_quant over the same values. A block may differ
// only by a sign on every code and its scale (a magnitude tie picks the
// other maximum), which leaves every product unchanged; `allow_sign` says
// whether the values can hold such ties. Returns the number of sign flips.
std::size_t CompareFp4Forms(const float* d_x, std::size_t n, bool allow_sign,
                            const std::string& what) {
  HipBuffer<std::uint8_t> d_q1(n), d_q2(n);
  HipBuffer<float> d_d1(n / 32), d_d2(n / 32);
  q::QuantizeFp4Q8Rows(d_x, n, reinterpret_cast<std::int8_t*>(d_q1.get()),
                       d_d1.get(), nullptr);
  if (superroc_fp4_quant_to(d_x, 1, static_cast<int>(n),
                            reinterpret_cast<std::int8_t*>(d_q2.get()),
                            d_d2.get(), nullptr) != 0) {
    throw std::runtime_error("stand-alone FP4 quantization failed");
  }
  CheckHip(hipDeviceSynchronize(), "FP4 form synchronization");
  std::vector<std::int8_t> q1(n), q2(n);
  std::vector<float> d1(n / 32), d2(n / 32);
  CheckHip(hipMemcpy(q1.data(), d_q1.get(), n, hipMemcpyDeviceToHost), "q");
  CheckHip(hipMemcpy(q2.data(), d_q2.get(), n, hipMemcpyDeviceToHost), "q");
  CheckHip(hipMemcpy(d1.data(), d_d1.get(), d1.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "d");
  CheckHip(hipMemcpy(d2.data(), d_d2.get(), d2.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "d");
  std::size_t flips = 0;
  for (std::size_t b = 0; b < d1.size(); ++b) {
    const bool same = std::memcmp(&d1[b], &d2[b], sizeof(float)) == 0 &&
                      std::memcmp(&q1[b * 32], &q2[b * 32], 32) == 0;
    if (same) {
      continue;
    }
    bool negated = allow_sign && d1[b] == -d2[b];
    for (std::size_t i = 0; negated && i < 32; ++i) {
      negated = q1[b * 32 + i] == -q2[b * 32 + i];
    }
    if (!negated) {
      std::uint32_t b1, b2;
      std::memcpy(&b1, &d1[b], 4);
      std::memcpy(&b2, &d2[b], 4);
      std::string codes;
      for (std::size_t i = 0; i < 32; ++i) {
        if (q1[b * 32 + i] != q2[b * 32 + i]) {
          codes += " [" + std::to_string(i) + "] " +
                   std::to_string(int(q1[b * 32 + i])) + "/" +
                   std::to_string(int(q2[b * 32 + i]));
        }
      }
      throw std::runtime_error("FP4 lane quantization differs (" + what +
                               ") at block " + std::to_string(b) +
                               " scale bits " + std::to_string(b1) + "/" +
                               std::to_string(b2) + " codes" + codes);
    }
    ++flips;
  }
  return flips;
}

// Every float mantissa as a block maximum, in four binades and both signs;
// the other 31 values are fixed fractions below it, so codes vary too.
void CheckFp4LaneQuantExhaustive() {
  constexpr std::size_t kChunkBlocks = std::size_t{1} << 20;
  constexpr std::size_t kChunk = kChunkBlocks * 32;
  std::vector<float> x(kChunk);
  HipBuffer<float> d_x(kChunk);
  float frac[32];
  for (int i = 0; i < 32; ++i) {
    frac[i] = static_cast<float>((i * 37) % 63 - 31) / 32.0F;
  }
  for (const int exponent : {0, -40, 40, -100}) {
    for (const std::uint32_t sign : {0U, 0x80000000U}) {
      for (std::uint32_t m0 = 0; m0 < (1U << 23); m0 += kChunkBlocks) {
        for (std::size_t b = 0; b < kChunkBlocks; ++b) {
          const std::uint32_t bits =
              sign | (static_cast<std::uint32_t>(exponent + 127) << 23) |
              (m0 + static_cast<std::uint32_t>(b));
          float top;
          std::memcpy(&top, &bits, sizeof(top));
          const std::size_t at = b % 32;
          for (std::size_t i = 0; i < 32; ++i) {
            x[b * 32 + i] = i == at ? top : top * frac[(i + 32 - at) % 32];
          }
        }
        Upload(&d_x, x);
        (void)CompareFp4Forms(d_x.get(), kChunk, false,
                              "exponent " + std::to_string(exponent));
      }
    }
  }
  // Magnitude ties: the maximum also appears negated, or twice.
  std::uint32_t seed = 0x7E57F00DU;
  std::vector<float> ties = MakeValues(kChunk, seed, 3.0F);
  for (std::size_t b = 0; b < kChunkBlocks; ++b) {
    float* blk = ties.data() + b * 32;
    float big = 0.0F;
    for (int i = 0; i < 32; ++i) {
      big = std::max(big, std::abs(blk[i]));
    }
    blk[b % 32] = big * 2.0F;
    blk[(b * 7 + 3) % 32] = (b % 3 == 0 ? 2.0F : -2.0F) * big;
  }
  Upload(&d_x, ties);
  const std::size_t flips = CompareFp4Forms(d_x.get(), kChunk, true, "ties");
  std::cerr << "FP4 lane quantization: every mantissa equal; ties flipped "
            << flips << " of " << kChunkBlocks << '\n';
}

// The mix epilogue's FP4-form rows against the stand-alone quantization of
// the rows it stored.
void CheckMixFp4Rows(std::uint32_t tokens, std::uint32_t hidden,
                     std::uint32_t seed) {
  const std::size_t rows = std::size_t(tokens) * hidden * kStreams;
  const std::size_t mixed_n = std::size_t(tokens) * hidden;
  const auto xn = MakeValues(rows, seed, 0.5F);
  const auto gate = MakeValues(rows, seed ^ 0x55AA55AAU, 2.0F);
  HipBuffer<float> d_xn(rows), d_gate(rows), d_mixed(mixed_n);
  HipBuffer<float> d_d1(mixed_n / 32), d_d2(mixed_n / 32);
  HipBuffer<std::uint8_t> d_q1(mixed_n), d_q2(mixed_n);
  Upload(&d_xn, xn);
  Upload(&d_gate, gate);
  q::HcMixEpilogue(d_xn.get(), d_gate.get(), nullptr, d_mixed.get(), nullptr,
                   tokens, hidden, kStreams, nullptr, nullptr,
                   reinterpret_cast<std::int8_t*>(d_q1.get()), d_d1.get());
  if (superroc_fp4_quant_to(d_mixed.get(), 1, static_cast<int>(mixed_n),
                            reinterpret_cast<std::int8_t*>(d_q2.get()),
                            d_d2.get(), nullptr) != 0) {
    throw std::runtime_error("stand-alone FP4 quantization failed");
  }
  CheckHip(hipDeviceSynchronize(), "mix FP4 synchronization");
  std::vector<std::uint8_t> q1(mixed_n), q2(mixed_n);
  std::vector<float> d1(mixed_n / 32), d2(mixed_n / 32);
  CheckHip(hipMemcpy(q1.data(), d_q1.get(), mixed_n, hipMemcpyDeviceToHost),
           "q");
  CheckHip(hipMemcpy(q2.data(), d_q2.get(), mixed_n, hipMemcpyDeviceToHost),
           "q");
  CheckHip(hipMemcpy(d1.data(), d_d1.get(), d1.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "d");
  CheckHip(hipMemcpy(d2.data(), d_d2.get(), d2.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "d");
  if (q1 != q2 ||
      std::memcmp(d1.data(), d2.data(), d1.size() * sizeof(float)) != 0) {
    throw std::runtime_error("mix epilogue FP4 rows differ: hidden " +
                             std::to_string(hidden));
  }
}

// Export residual, normalized activation and every byte of the activation
// pack. Compare both the ordinary and the one-slot expert cases.
void CheckNorm34(bool fused) {
  std::ofstream file("norm.bin", std::ios::binary);
  for (unsigned n = 1; n <= 8; ++n) {
    const auto count = n * 10240;
    HipBuffer<float> res(count), xn(count), gamma(10240), y(n * 2560),
        x(n * 2560), shared(n * 2560), gate(n * 513), inj(n * 40), ones(n);
    HipBuffer<unsigned char> q8(count / 32 * 36 + 128);
    Upload(&gamma, MakeValues(10240, 41, 1.f));
    Upload(&x, MakeValues(n * 2560, 42 + n, 0.5f));
    Upload(&shared, MakeValues(n * 2560, 43 + n, 0.5f));
    Upload(&inj, MakeValues(n * 40, 44 + n, 0.7f));
    Upload(&gate, MakeValues(n * 513, 45 + n, 3.f));
    Upload(&ones, std::vector<float>(n, 1.f));
    for (int expert = 0; expert < 2; expert++) {
      Upload(&res, MakeValues(count, 22 + n, 0.25f));
      CheckHip(hipMemset(q8.get(), 0xa5, q8.bytes()), "guard");
      if (expert && fused) {
        q::HcCombineMoeQ8_1(res.get(), x.get(), shared.get(), gate.get(), 513,
                            inj.get(), 10, gamma.get(), xn.get(), q8.get(), n,
                            2560, 4, 1e-6f, nullptr);
      } else {
        if (expert)
          q::MoeEpilogue(x.get(), ones.get(), shared.get(), gate.get(), 513,
                         y.get(), n, 1, 2560, nullptr);
        if (!q::HcCombineQ8_1(res.get(), expert ? y.get() : x.get(), inj.get(),
                              10, gamma.get(), xn.get(), q8.get(), n, 2560, 4,
                              1e-6f, nullptr))
          throw std::runtime_error("norm declined");
      }
      CheckHip(hipGetLastError(), "NORM34 launch");
      auto dump = [&](auto& buf) {
        std::vector<char> data(buf.bytes());
        CheckHip(hipMemcpy(data.data(), buf.get(), buf.bytes(),
                           hipMemcpyDeviceToHost),
                 "dump");
        file.write(data.data(), data.size());
      };
      dump(res);
      dump(xn);
      dump(q8);
    }
    if (fused && std::getenv("SUPERROC_TEST_NORM60")) {
      hipStream_t stream;
      hipEvent_t a, b;
      CheckHip(hipStreamCreate(&stream), "stream");
      CheckHip(hipEventCreate(&a), "a");
      CheckHip(hipEventCreate(&b), "b");
      hipGraph_t graph;
      hipGraphExec_t exec;
      // Warm captured loops mimic 48 alternating attention and FFN
      // combines. The prior one-shot exports are the byte reference.
      CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
               "capture");
      for (int layer = 0; layer < 48; ++layer) {
        if (!q::HcCombineQ8_1(res.get(), x.get(), inj.get(), 10, gamma.get(),
                              xn.get(), q8.get(), n, 2560, 4, 1e-6f, stream))
          throw std::runtime_error("NORM60 declined");
        q::HcCombineMoeQ8_1(res.get(), x.get(), shared.get(), gate.get(), 513,
                            inj.get(), 10, gamma.get(), xn.get(), q8.get(), n,
                            2560, 4, 1e-6f, stream);
      }
      CheckHip(hipStreamEndCapture(stream, &graph), "end capture");
      size_t nodes = 0;
      CheckHip(hipGraphGetNodes(graph, nullptr, &nodes), "nodes");
      if (nodes != 96)
        throw std::runtime_error("NORM60 graph count");
      CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
               "instantiate");
      for (int i = 0; i < 3; ++i)
        CheckHip(hipGraphLaunch(exec, stream), "warm");
      float samples[5];
      for (auto& ms : samples) {
        CheckHip(hipEventRecord(a, stream), "start");
        for (int i = 0; i < 12; ++i)
          CheckHip(hipGraphLaunch(exec, stream), "replay");
        CheckHip(hipEventRecord(b, stream), "stop");
        CheckHip(hipEventSynchronize(b), "sync");
        CheckHip(hipEventElapsedTime(&ms, a, b), "timer");
        ms /= 12;
      }
      std::sort(samples, samples + 5);
      std::printf("NORM60 n=%u nodes=%zu median_ms=%.6f low=%.6f high=%.6f\n",
                  n, nodes, samples[2], samples[0], samples[4]);
      CheckHip(hipGraphExecDestroy(exec), "exec");
      CheckHip(hipGraphDestroy(graph), "graph");
      CheckHip(hipEventDestroy(a), "a");
      CheckHip(hipEventDestroy(b), "b");
      CheckHip(hipStreamDestroy(stream), "stream");
    }
  }
  file.close();
  if (!file)
    throw std::runtime_error("norm write");
}

void CheckQ4Norm62() {
  std::ofstream file("q4norm62.bin", std::ios::binary);
  for (unsigned n = 1; n <= 8; ++n) {
    const auto count = n * 8192;
    HipBuffer<float> res(count), xn(count), gamma(8192), y(n * 2048),
        x(n * 2048), shared(n * 2048), gate(n * 257), inj(n * 32), ones(n);
    HipBuffer<unsigned char> q8(count / 32 * 36 + 128);
    Upload(&gamma, MakeValues(8192, 41, 1.f));
    Upload(&x, MakeValues(n * 2048, 42 + n, 0.5f));
    Upload(&shared, MakeValues(n * 2048, 43 + n, 0.5f));
    Upload(&inj, MakeValues(n * 32, 44 + n, 0.7f));
    Upload(&gate, MakeValues(n * 257, 45 + n, 3.f));
    Upload(&ones, std::vector<float>(n, 1.f));
    auto run = [&](bool expert, hipStream_t stream) {
      if (q4mix62::Norm(n)) {
        if (!q::Q4Norm62(res.get(), x.get(), inj.get(), gamma.get(), xn.get(),
                         q8.get(), 1e-6f, expert ? shared.get() : nullptr,
                         expert ? gate.get() : nullptr, expert, n, stream))
          throw std::runtime_error("Q4NORM62 declined");
      } else if (expert) {
        q::HcCombineMoeQ8_1(res.get(), x.get(), shared.get(), gate.get(), 257,
                            inj.get(), 8, gamma.get(), xn.get(), q8.get(), n,
                            2048, 4, 1e-6f, stream);
      } else if (!q::HcCombineQ8_1(res.get(), x.get(), inj.get(), 8,
                                   gamma.get(), xn.get(), q8.get(), n, 2048, 4,
                                   1e-6f, stream))
        throw std::runtime_error("Q4NORM62 baseline declined");
    };
    for (int expert = 0; expert < 2; expert++) {
      Upload(&res, MakeValues(count, 22 + n, 0.25f));
      CheckHip(hipMemset(q8.get(), 0xa5, q8.bytes()), "guard");
      run(expert, nullptr);
      CheckHip(hipGetLastError(), "Q4NORM62 launch");
      auto dump = [&](auto& buf) {
        std::vector<char> data(buf.bytes());
        CheckHip(hipMemcpy(data.data(), buf.get(), buf.bytes(),
                           hipMemcpyDeviceToHost),
                 "dump");
        file.write(data.data(), data.size());
      };
      dump(res);
      dump(xn);
      dump(q8);
    }
    {
      hipStream_t stream;
      hipEvent_t a, b;
      CheckHip(hipStreamCreate(&stream), "stream");
      CheckHip(hipEventCreate(&a), "a");
      CheckHip(hipEventCreate(&b), "b");
      hipGraph_t graph;
      hipGraphExec_t exec;
      // Warm captured loops mimic 40 alternating attention and FFN
      // combines. The prior one-shot exports are the byte reference.
      CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
               "capture");
      for (int layer = 0; layer < 40; ++layer) {
        run(false, stream);
        run(true, stream);
      }
      CheckHip(hipStreamEndCapture(stream, &graph), "end capture");
      size_t nodes = 0;
      CheckHip(hipGraphGetNodes(graph, nullptr, &nodes), "nodes");
      if (nodes != 80)
        throw std::runtime_error("Q4NORM62 graph count");
      CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
               "instantiate");
      for (int i = 0; i < 3; ++i)
        CheckHip(hipGraphLaunch(exec, stream), "warm");
      float samples[5];
      for (auto& ms : samples) {
        CheckHip(hipEventRecord(a, stream), "start");
        for (int i = 0; i < 12; ++i)
          CheckHip(hipGraphLaunch(exec, stream), "replay");
        CheckHip(hipEventRecord(b, stream), "stop");
        CheckHip(hipEventSynchronize(b), "sync");
        CheckHip(hipEventElapsedTime(&ms, a, b), "timer");
        ms /= 12;
      }
      std::sort(samples, samples + 5);
      std::printf("Q4NORM62 n=%u nodes=%zu median_ms=%.6f low=%.6f high=%.6f\n",
                  n, nodes, samples[2], samples[0], samples[4]);
      CheckHip(hipGraphExecDestroy(exec), "exec");
      CheckHip(hipGraphDestroy(graph), "graph");
      CheckHip(hipEventDestroy(a), "a");
      CheckHip(hipEventDestroy(b), "b");
      CheckHip(hipStreamDestroy(stream), "stream");
    }
  }
  file.close();
  if (!file)
    throw std::runtime_error("norm write");
}

// Exact private transport and activation checks. The two input arms share the
// same buffers, but restore all overwritten values before the second call.
void Check95() {
  std::vector<float4> x = {{0.f, -0.f, 127.f, -127.f},
                           {0.5f, -0.5f, 1.5f, -1.5f}};
  for (int i = -127; i < 127; ++i) {
    float m = float(i) + 0.5f;
    x.push_back(float4{std::nextafter(m, -128.f), m, std::nextafter(m, 128.f),
                       float(i)});
  }
  HipBuffer<float4> a(x.size());
  HipBuffer<unsigned> b(x.size());
  CheckHip(hipMemcpy(a.get(), x.data(), a.bytes(), hipMemcpyHostToDevice),
           "edge values");
  q::pack63::Edge95(a.get(), b.get(), static_cast<unsigned>(x.size()));
  CheckHip(hipGetLastError(), "edge kernel");
  CheckHip(hipDeviceSynchronize(), "edge sync");
  std::vector<unsigned> y(x.size());
  CheckHip(hipMemcpy(y.data(), b.get(), b.bytes(), hipMemcpyDeviceToHost),
           "edge copy");
  for (unsigned i = 0; i < x.size(); ++i) {
    const auto q8 = [](float v) { return unsigned(int(std::round(v))) & 255u; };
    unsigned want = q8(x[i].x) | (q8(x[i].y) << 8) | (q8(x[i].z) << 16) |
                    (q8(x[i].w) << 24);
    if (want != y[i])
      throw std::runtime_error("PF96 edge mismatch at word " +
                               std::to_string(i));
  }
  std::puts("PF96 all 256 edge words exact");
  std::vector<float4> points;
  std::vector<float> inv;
  for (unsigned j = 0; j < 128; ++j) {
    const float reciprocal = 0.25f + float((j * 2269u) % 1021u) * 0.137217f;
    for (int i = -127; i < 127; ++i) {
      const float center = (float(i) + 0.5f) / reciprocal;
      points.push_back(float4{std::nextafter(center, -1024.f), center,
                              std::nextafter(center, 1024.f), -center});
      inv.push_back(reciprocal);
    }
  }
  const unsigned count = static_cast<unsigned>(inv.size());
  HipBuffer<float4> px(count);
  HipBuffer<float> pi(count);
  HipBuffer<unsigned> pred(count), native(count), prior(count);
  CheckHip(
      hipMemcpy(px.get(), points.data(), px.bytes(), hipMemcpyHostToDevice),
      "scaled values");
  Upload(&pi, inv);
  q::pack63::Scaled96(px.get(), pi.get(), pred.get(), native.get(), prior.get(),
                      count);
  CheckHip(hipGetLastError(), "scaled kernel");
  CheckHip(hipDeviceSynchronize(), "scaled sync");
  auto read = [](HipBuffer<unsigned>& src, unsigned n) {
    std::vector<unsigned> v(n);
    CheckHip(hipMemcpy(v.data(), src.get(), src.bytes(), hipMemcpyDeviceToHost),
             "scaled copy");
    return v;
  };
  const auto goal = read(native, count), got = read(pred, count),
             old = read(prior, count);
  unsigned changed = 0;
  for (unsigned i = 0; i < count; ++i) {
    changed += old[i] != goal[i];
    if (got[i] != goal[i])
      throw std::runtime_error("PF96 scaled mismatch at word " +
                               std::to_string(i));
  }
  std::printf("PF96 scaled words=%u exact old_mismatches=%u\n", count, changed);
}

void CheckPack63(unsigned n, bool moe, bool q8 = false, bool pf95 = false) {
  constexpr unsigned H = 2048, K = H * 4, used = 8, stride = 257;
  const std::size_t nc = std::size_t(n) * K;
  const auto res = MakeValues(nc, 0x1a, 0.5f);
  const auto inject = MakeValues(n * 8, 0x2b, 0.5f);
  HipBuffer<float> r(nc), b(n * H), inj(n * 8), gm(K), iw(4 * K), defer(n * 4);
  HipBuffer<float> route(n * 8), sh(n * H), gate(n * stride);
  HipBuffer<__half> experts(n * 8 * H), xn(nc), y(n * 256);
  HipBuffer<unsigned char> act(nc / 32 * 36), weights(256 * 256 * 34);
  Upload(&b, MakeValues(n * H, 42, 0.25f));
  Upload(&gm, MakeValues(K, 27, 1.0f));
  HipBuffer<unsigned char> packed85(q8 ? q::hc85::kBytes : 1);
  if (q8) {
    std::vector<unsigned char> src(q::hc85::kBytes), dst(src.size());
    std::vector<float> expanded(4 * K);
    std::uint32_t seed85 = 8501;
    for (unsigned k = 0; k < 4 * K / 32; ++k) {
      float val = (k % 2 ? -1.f : 1.f) * ((k % 31) + 1) * 0.000013f;
      if (k % 53 == 0)
        val = 0;
      const auto scale = __float2half(val);
      std::memcpy(src.data() + 34 * k, &scale, 2);
      for (unsigned i = 0; i < 32; ++i) {
        const auto code = static_cast<std::int8_t>(NextRandom(&seed85));
        src[k * 34 + 2 + i] = static_cast<unsigned char>(code);
        expanded[32 * k + i] = __half2float(scale) * float(code);
      }
    }
    if (!q::hc85::Pack(dst.data(), src.data()))
      throw std::runtime_error("HC85 pack");
    Upload(&iw, expanded);
    CheckHip(hipMemcpy(packed85.get(), dst.data(), dst.size(),
                       hipMemcpyHostToDevice),
             "HC85 view");
  } else {
    Upload(&iw, MakeValues(4 * K, 58, 0.025f));
  }
  Upload(&route, MakeValues(n * 8, 99, 0.2f));
  Upload(&sh, MakeValues(n * H, 95, 0.2f));
  Upload(&gate, MakeValues(n * stride, 22, 0.2f));
  auto seed = std::uint32_t{997};
  std::vector<__half> ex(n * 8 * H);
  for (auto& x : ex)
    x = __float2half(static_cast<float>(NextRandom(&seed) % 2048) / 1024.f -
                     1.f);
  CheckHip(hipMemcpy(experts.get(), ex.data(), experts.bytes(),
                     hipMemcpyHostToDevice),
           "pack63 experts");
  std::vector<unsigned char> raw(weights.bytes());
  for (unsigned i = 0; i < 256 * 256; ++i) {
    auto scale = __float2half(0.001f * float(i % 11 + 1));
    std::memcpy(raw.data() + 34 * i, &scale, 2);
    for (unsigned j = 0; j < 32; j++)
      raw[34 * i + 2 + j] = static_cast<unsigned char>(NextRandom(&seed));
  }
  CheckHip(hipMemcpy(weights.get(), raw.data(), weights.bytes(),
                     hipMemcpyHostToDevice),
           "pack63 weights");
  const auto bytes = [](auto& buf) {
    std::vector<unsigned char> x(buf.bytes());
    CheckHip(hipMemcpy(x.data(), buf.get(), x.size(), hipMemcpyDeviceToHost),
             "pack63 result");
    return x;
  };
  auto run = [&](bool packed, bool reference95 = false) {
    Upload(&r, res);
    Upload(&inj, inject);
    Upload(&defer, MakeValues(n * 4, 101, 0.5f));
    CheckHip(hipMemset(act.get(), packed ? 0xAA : 0x55, act.bytes()), "poison");
    CheckHip(hipMemset(y.get(), packed ? 0xAA : 0x55, y.bytes()),
             "poison result");
    CheckHip(hipMemset(xn.get(), packed ? 0xAA : 0x55, xn.bytes()),
             "poison xn");
    if (moe) {
      if (packed)
        q::pack63::Moe(r.get(), experts.get(), route.get(), sh.get(),
                       gate.get(), inj.get(), gm.get(), xn.get(), act.get(), n,
                       1e-5f, nullptr, b.get(), defer.get(), iw.get(),
                       inj.get(), q8 && !pf95 ? packed85.get() : nullptr,
                       reference95);
      else if (!q::HcCombineMoeF16(r.get(), experts.get(), route.get(),
                                   sh.get(), gate.get(), stride, used,
                                   inj.get(), 2, gm.get(), xn.get(), act.get(),
                                   n, H, 4, 1e-5f, nullptr, b.get(),
                                   defer.get(), inj.get(), iw.get()))
        throw std::runtime_error("control moe");
    } else {
      if (packed)
        q::pack63::Vec(r.get(), b.get(), inj.get(), gm.get(), xn.get(),
                       act.get(), n, 1e-5f, nullptr, defer.get(), inj.get(),
                       iw.get(), q8 && !pf95 ? packed85.get() : nullptr,
                       reference95);
      else if (!q::HcCombineF16(r.get(), b.get(), inj.get(), 2, gm.get(),
                                xn.get(), act.get(), n, H, 4, 1e-5f, nullptr,
                                defer.get(), inj.get(), iw.get()))
        throw std::runtime_error("control vec");
    }
    if (packed)
      q::pack63::Down(weights.get(), act.get(), y.get(), n, nullptr);
    else if (!q::HcDownF16Gemm(weights.get(), act.get(), y.get(), n, nullptr,
                               256, K))
      throw std::runtime_error("control down");
    CheckHip(hipDeviceSynchronize(), "pack63 sync");
    const auto copy = bytes(act);
    auto normal = copy;
    if (packed) {
      for (unsigned t = 0; t < n; t++)
        for (unsigned k = 0; k < 256; k++) {
          auto* dest = normal.data() + ((t / 16) * 256 + k) * 576;
          const auto* src = copy.data() + ((t / 16) * 256 + (k & ~3u)) * 576;
          const auto rec = (t % 16) * 4 + (k % 4);
          for (unsigned i = 0; i < 2; i++)
            std::memcpy(dest + (t % 16) * 16 + i * 256, src + 32 * rec + 16 * i,
                        16);
          std::memcpy(dest + 512 + (t % 16) * 4, src + 2048 + rec * 4, 4);
        }
    }
    return std::vector<std::vector<unsigned char>>{
        bytes(r), bytes(inj), bytes(defer), bytes(xn), normal, bytes(y)};
  };
  auto ref = run(false);
  if (pf95 && ref != run(true, true))
    throw std::runtime_error("PF96 joint92 reference mismatch");
  auto got = run(true);
  const char* names[] = {"res", "inject", "defer", "F16", "Q8 codes and scales",
                         "down"};
  bool failed = false;
  for (unsigned i = 0; i < 6; i++) {
    const auto& x = ref[i];
    const auto& z = got[i];
    if (x.size() != z.size())
      throw std::runtime_error("pack63 length mismatch");
    if (x == z)
      continue;
    failed = true;
    std::size_t changed = 0;
    for (std::size_t j = 0; j < x.size(); j++)
      changed += x[j] != z[j];
    auto first = std::size_t(
        std::mismatch(x.begin(), x.end(), z.begin()).first - x.begin());
    std::cerr << "HC73 " << names[i] << " first_byte=" << first
              << " changed_bytes=" << changed;
    if (i == 1 || i == 2) {
      const auto k = first / 4;
      float want, gotValue;
      std::memcpy(&want, x.data() + 4 * k, 4);
      std::memcpy(&gotValue, z.data() + 4 * k, 4);
      std::cerr << " token=" << k / (i == 1 ? 8 : 4)
                << " stream=" << ((i == 1 ? k / 2 : k) % 4);
      if (i == 1)
        std::cerr << " part=" << k % 2;
      std::cerr << " expected=" << std::hexfloat << want << " got=" << gotValue
                << std::defaultfloat;
    } else if (i == 3) {
      const auto k = first / 2;
      unsigned want = x[2 * k] + 256u * x[2 * k + 1],
               actual = z[2 * k] + 256u * z[2 * k + 1];
      std::cerr << " token=" << k / K << " stream=" << (k / H) % 4
                << " channel=" << k % H << " part=" << (k % H) / 1024
                << " expected_bits=" << want << " got_bits=" << actual;
    } else if (i == 4) {
      auto k = first / 576;
      auto b = first % 576;
      auto t = (k / 256) * 16 + (b >= 512 ? (b - 512) / 4 : (b % 256) / 16);
      std::cerr << " token=" << t << " stream=" << (k % 256) / 64
                << " k32=" << k % 64
                << " field=" << (b >= 512 ? "scale" : "code");
    }
    std::cerr << "\n";
  }
  if (failed)
    throw std::runtime_error("pack63 buffer mismatch");
  if (q8 && n == 2048) {
    // Refresh in-place inputs between samples, outside the timed interval.
    HipBuffer<float> saved(nc), logits(n * 8);
    Upload(&saved, res);
    Upload(&logits, inject);
    hipEvent_t start, end;
    CheckHip(hipEventCreate(&start), "start");
    CheckHip(hipEventCreate(&end), "end");
    auto sample = [&](bool compact) {
      const void* view = compact && !pf95 ? packed85.get() : nullptr;
      CheckHip(hipMemcpyAsync(r.get(), saved.get(), r.bytes(),
                              hipMemcpyDeviceToDevice, nullptr),
               "reset r");
      CheckHip(hipMemcpyAsync(inj.get(), logits.get(), inj.bytes(),
                              hipMemcpyDeviceToDevice, nullptr),
               "reset inject");
      CheckHip(hipEventRecord(start, nullptr), "start");
      if (moe)
        q::pack63::Moe(r.get(), experts.get(), route.get(), sh.get(),
                       gate.get(), inj.get(), gm.get(), xn.get(), act.get(), n,
                       1e-5f, nullptr, b.get(), defer.get(), iw.get(),
                       inj.get(), view, pf95 && !compact);
      else
        q::pack63::Vec(r.get(), b.get(), inj.get(), gm.get(), xn.get(),
                       act.get(), n, 1e-5f, nullptr, defer.get(), inj.get(),
                       iw.get(), view, pf95 && !compact);
      CheckHip(hipGetLastError(), "timed combine");
      CheckHip(hipEventRecord(end, nullptr), "end");
      CheckHip(hipEventSynchronize(end), "sync");
      float ms = 0;
      CheckHip(hipEventElapsedTime(&ms, start, end), "elapsed");
      return ms * 1000.f;
    };
    sample(false);
    sample(true);
    float base[9], trial[9];
    for (unsigned i = 0; i < 9; ++i) {
      if (i & 1) {
        trial[i] = sample(true);
        base[i] = sample(false);
      } else {
        base[i] = sample(false);
        trial[i] = sample(true);
      }
      std::printf("%s %s n=%u pair=%u base_us=%.3f view_us=%.3f\n",
                  pf95 ? "PF96" : "HC85", moe ? "moe" : "vec", n, i, base[i],
                  trial[i]);
    }
    std::sort(base, base + 9);
    std::sort(trial, trial + 9);
    std::printf("%s %s n=%u median base_us=%.3f view_us=%.3f\n",
                pf95 ? "PF96" : "HC85", moe ? "moe" : "vec", n, base[4],
                trial[4]);
    CheckHip(hipEventDestroy(start), "destroy start");
    CheckHip(hipEventDestroy(end), "destroy end");
  }
  std::cerr << "PASS pack63 " << (moe ? "moe" : "vec") << " n=" << n
            << " 6 buffers exact\n";
}

// The combine reads each row's injection sums in other work groups than it
// writes xn in. With both in one memory the groups that start late read what
// the first one wrote, which an idle GPU hides: such a call must not launch.
void CheckOverlapIsRefused() {
  constexpr std::uint32_t kRowCount = 8, kWide = 2048, kLanes = 4;
  const std::uint32_t parts = q::HcInjectParts(kWide);
  constexpr std::size_t kState = std::size_t{kRowCount} * kLanes * kWide;
  HipBuffer<float> res(kState), xn(kState + kWide), gate(kState), gamma(kWide);
  HipBuffer<float> block(std::size_t{kRowCount} * kWide), mixed(kState);
  HipBuffer<float> weight(std::size_t{kWide} * kLanes * kLanes);
  const auto refused = [](auto&& call) {
    try {
      call();
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  const auto combine = [&](const float* inject, const float* block_out) {
    return refused([&] {
      q::HcCombine(res.get(), block_out, inject, parts, gamma.get(), xn.get(),
                   kRowCount, kWide, kLanes, 1e-6F, nullptr, true);
    });
  };
  const auto epilogue = [&](float* out, float* inject) {
    return refused([&] {
      q::HcMixEpilogue(xn.get(), gate.get(), weight.get(), out, inject,
                       kRowCount, kWide, kLanes, nullptr);
    });
  };
  float* const last = xn.get() + kState - 1;
  float* const behind = xn.get() + kState;  // room for the sums of 8 rows
  static_assert(kRowCount * kLanes * 8 <= kWide);
  if (!combine(xn.get(), block.get()) || !combine(last, block.get()) ||
      !combine(res.get(), block.get()) || !combine(behind, xn.get()) ||
      !epilogue(mixed.get(), xn.get()) || !epilogue(last, behind))
    throw std::runtime_error("an overlapping launch was not refused");
  if (combine(behind, block.get()) || epilogue(mixed.get(), behind))
    throw std::runtime_error("neighbouring buffers were refused");
  CheckHip(hipDeviceSynchronize(), "overlap check");
}

int main() {
  try {
    if (const auto* arm = std::getenv("SUPERROC_TEST_PF96")) {
      if ((*arm != 'v' && *arm != 'm') || arm[1])
        return 2;
      Check95();
      for (unsigned n : {128u, 384u, 2048u})
        CheckPack63(n, *arm == 'm', true, true);
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_HC90")) {
      for (auto n : {96U, 131U, 2048U})
        CheckFusedProjection(n, 2048, 256);
      std::puts("HC90_EQUAL");
      return 0;
    }
    if (const auto* v = std::getenv("SUPERROC_TEST_HC85")) {
      if ((v[0] != 'm' && v[0] != 'v') || v[1] || !q::hc85::Mode(v[0]))
        return 2;
      for (unsigned n : {128u, 384u, 2048u})
        CheckPack63(n, *v == 'm', true);
      return 0;
    }
    if (const auto* arm = std::getenv("SUPERROC_TEST_PACK63")) {
      for (unsigned n : {128U, 384U}) {
        if (*arm != '3')
          CheckPack63(n, true);
        if (*arm != '1')
          CheckPack63(n, false);
      }
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_Q4MIX62")) {
      CheckQ4Norm62();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_NORM34")) {
      CheckNorm34(std::getenv("SUPERROC_TEST_FUSED34") != nullptr);
      return 0;
    }
    CheckOverlapIsRefused();
    CheckFp4LaneQuantExhaustive();
    // Qwen4 (2048 wide, a three-row verify) and the 2560-wide profile.
    CheckMixFp4Rows(3, 2048, 0x11U);
    CheckMixFp4Rows(1, 2048, 0x22U);
    CheckMixFp4Rows(19, 2560, 0x33U);
    CheckFusedProjection(96, kHidden, 320);
    CheckFusedProjection(2049, kHidden, 320);
    // Qwen4's hidden 2048 / rank 256 takes the same fused route; the switch
    // does not affect this direct operator call.
    CheckFusedProjection(96, 2048, 256);
    CheckFusedProjection(2049, 2048, 256);
    constexpr std::size_t kHcDim = static_cast<std::size_t>(kHidden) * kStreams;
    constexpr std::size_t kRows = static_cast<std::size_t>(kTokens) * kHcDim;
    constexpr std::size_t kMixed = static_cast<std::size_t>(kTokens) * kHidden;
    const std::uint32_t scalar_parts = q::HcInjectParts(kHidden);
    const std::uint32_t vec_parts = q::HcInjectPartsVec4(kHidden);
    const std::size_t scalar_inject =
        static_cast<std::size_t>(kTokens) * kStreams * scalar_parts;
    const std::size_t vec_inject =
        static_cast<std::size_t>(kTokens) * kStreams * vec_parts;

    const auto xn = MakeValues(kRows, 0x1234ABCDU, 0.5F);
    const auto gate = MakeValues(kRows, 0xBADC0FFEU, 2.0F);
    const auto inject_w = MakeValues(kStreams * kHcDim, 0xDEADBEEFU, 0.1F);
    HipBuffer<float> d_xn(kRows);
    HipBuffer<float> d_gate(kRows);
    HipBuffer<float> d_weight(kStreams * kHcDim);
    HipBuffer<float> d_mixed_scalar(kMixed);
    HipBuffer<float> d_mixed_vec(kMixed);
    HipBuffer<float> d_inject_scalar(scalar_inject);
    HipBuffer<float> d_inject_vec(vec_inject);
    Upload(&d_xn, xn);
    Upload(&d_gate, gate);
    Upload(&d_weight, inject_w);

    q::HcMixEpilogue(d_xn.get(), d_gate.get(), d_weight.get(),
                     d_mixed_scalar.get(), d_inject_scalar.get(), kTokens,
                     kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4(d_xn.get(), d_gate.get(), d_weight.get(),
                         d_mixed_vec.get(), d_inject_vec.get(), kTokens,
                         kHidden, kStreams, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC mix synchronization");

    const auto mixed_scalar = Download(&d_mixed_scalar, kMixed);
    const auto mixed_vec = Download(&d_mixed_vec, kMixed);
    const auto inject_scalar = Download(&d_inject_scalar, scalar_inject);
    const auto inject_vec = Download(&d_inject_vec, vec_inject);
    double worst_mixed = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed = std::max(
          worst_mixed,
          OrInf(std::abs(static_cast<double>(mixed_scalar[i] - mixed_vec[i]))));
    }
    double worst_inject = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double scalar = 0.0;
        double vectorized = 0.0;
        const std::size_t scalar_base =
            (static_cast<std::size_t>(t) * kStreams + s) * scalar_parts;
        const std::size_t vec_base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < scalar_parts; ++p) {
          scalar += inject_scalar[scalar_base + p];
        }
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          vectorized += inject_vec[vec_base + p];
        }
        const double scale = std::max(1.0, std::abs(scalar));
        worst_inject = std::max(worst_inject,
                                OrInf(std::abs(scalar - vectorized) / scale));
      }
    }
    std::cerr << "HC mix vec4 worst mixed absolute error " << worst_mixed
              << ", inject relative error " << worst_inject << std::endl;
    if (worst_mixed > 1e-6 || worst_inject > 5e-5) {
      return 1;
    }

    // F16 mixer input route: the combine writes the next mixer's norm as
    // F16 and the epilogue reads it back. The residual update must stay
    // bit-identical; the norm and the mixed output carry F16 rounding.
    constexpr float kEps = 1e-6F;
    const auto res = MakeValues(kRows, 0x0F0F0F0FU, 1.0F);
    const auto block_out = MakeValues(kMixed, 0xF0F0F0F0U, 1.0F);
    const auto gamma = MakeValues(kHcDim, 0x600DCAFEU, 0.5F);
    HipBuffer<float> d_res_ref(kRows);
    HipBuffer<float> d_res_f16(kRows);
    HipBuffer<float> d_block_out(kMixed);
    HipBuffer<float> d_gamma(kHcDim);
    HipBuffer<float> d_xn_ref(kRows);
    HipBuffer<__half> d_xn_f16(kRows);
    HipBuffer<float> d_inject_ref(vec_inject);
    Upload(&d_res_ref, res);
    Upload(&d_res_f16, res);
    Upload(&d_block_out, block_out);
    Upload(&d_gamma, gamma);
    q::HcCombine(d_res_ref.get(), d_block_out.get(), d_inject_vec.get(),
                 vec_parts, d_gamma.get(), d_xn_ref.get(), kTokens, kHidden,
                 kStreams, kEps, nullptr);
    const std::size_t q8_bytes = q::Q8TiledBytes(kTokens, kHcDim);
    HipBuffer<std::uint8_t> d_xn_q8(q8_bytes);
    q::HcCombineF16(d_res_f16.get(), d_block_out.get(), d_inject_vec.get(),
                    vec_parts, d_gamma.get(), d_xn_f16.get(), d_xn_q8.get(),
                    kTokens, kHidden, kStreams, kEps, nullptr);
    q::HcMixEpilogueVec4(d_xn_ref.get(), d_gate.get(), d_weight.get(),
                         d_mixed_scalar.get(), d_inject_ref.get(), kTokens,
                         kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(), d_weight.get(),
                            d_mixed_vec.get(), nullptr, nullptr,
                            d_inject_vec.get(), kTokens, kHidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC F16 synchronization");
    const auto res_ref = Download(&d_res_ref, kRows);
    const auto res_f16 = Download(&d_res_f16, kRows);
    const auto xn_ref = Download(&d_xn_ref, kRows);
    // CPU reference of the combine (residual update and grouped norm) over
    // the same inject partials.
    {
      double worst_cpu_res = 0.0;
      double worst_cpu_xn = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
          double logit = 0.0;
          for (std::uint32_t p = 0; p < vec_parts; ++p) {
            logit += inject_vec[(static_cast<std::size_t>(t) * kStreams + s) *
                                    vec_parts +
                                p];
          }
          const double w =
              2.0 / (1.0 + std::exp(-logit / static_cast<double>(kStreams)));
          const std::size_t base =
              (static_cast<std::size_t>(t) * kStreams + s) * kHidden;
          std::vector<double> v(kHidden);
          double ss = 0.0;
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            v[i] = res[base + i] +
                   block_out[static_cast<std::size_t>(t) * kHidden + i] * w;
            ss += v[i] * v[i];
          }
          const double scale = 1.0 / std::sqrt(ss / kHidden + kEps);
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            worst_cpu_res = std::max(worst_cpu_res,
                                     OrInf(std::abs(v[i] - res_ref[base + i])));
            const double n = v[i] * scale * gamma[s * kHidden + i];
            worst_cpu_xn =
                std::max(worst_cpu_xn, OrInf(std::abs(n - xn_ref[base + i]) /
                                             std::max(1e-2, std::abs(n))));
          }
        }
      }
      std::cerr << "HC combine vs CPU: residual " << worst_cpu_res << ", norm "
                << worst_cpu_xn << std::endl;
      if (worst_cpu_res > 1e-4 || worst_cpu_xn > 1e-3) {
        return 1;
      }
    }
    std::vector<__half> xn_f16(kRows);
    CheckHip(hipMemcpy(xn_f16.data(), d_xn_f16.get(), kRows * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "download");
    const auto mixed_ref = Download(&d_mixed_scalar, kMixed);
    const auto mixed_f16 = Download(&d_mixed_vec, kMixed);
    const auto inject_ref = Download(&d_inject_ref, vec_inject);
    const auto inject_f16 = Download(&d_inject_vec, vec_inject);
    double worst_res = 0.0;
    double worst_xn = 0.0;
    for (std::size_t i = 0; i < kRows; ++i) {
      worst_res = std::max(
          worst_res,
          OrInf(std::abs(static_cast<double>(res_ref[i] - res_f16[i]))));
      const double scale =
          std::max(1e-2, std::abs(static_cast<double>(xn_ref[i])));
      worst_xn =
          std::max(worst_xn, OrInf(std::abs(static_cast<double>(
                                       xn_ref[i] - __half2float(xn_f16[i]))) /
                                   scale));
    }
    // The mix sums four streams of either sign, so it is scored absolutely
    // on values of order one.
    double worst_mixed_f16 = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed_f16 = std::max(
          worst_mixed_f16,
          OrInf(std::abs(static_cast<double>(mixed_ref[i] - mixed_f16[i]))));
    }
    double worst_inject_f16 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double reference = 0.0;
        double candidate = 0.0;
        const std::size_t base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          reference += inject_ref[base + p];
          candidate += inject_f16[base + p];
        }
        const double scale = std::max(1.0, std::abs(reference));
        worst_inject_f16 = std::max(
            worst_inject_f16, OrInf(std::abs(reference - candidate) / scale));
      }
    }
    // The fused tiled-Q8 norm: dequantize each 32-block back and compare
    // with the F32 norm (8-bit rounding of the block's absmax).
    std::vector<std::uint8_t> xn_q8(q8_bytes);
    CheckHip(
        hipMemcpy(xn_q8.data(), d_xn_q8.get(), q8_bytes, hipMemcpyDeviceToHost),
        "download");
    double worst_q8 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::size_t kb = 0; kb < kHcDim / 32; ++kb) {
        const std::uint8_t* tile =
            xn_q8.data() + (((t / 16) * (kHcDim / 32)) + kb) * 576;
        float d = 0.0F;
        std::memcpy(&d, tile + 512 + (t % 16) * 4, 4);
        for (std::size_t j = 0; j < 32; ++j) {
          const auto code = static_cast<std::int8_t>(
              tile[((j / 16) * 256) + ((t % 16) * 16) + (j % 16)]);
          const double ref =
              xn_ref[static_cast<std::size_t>(t) * kHcDim + kb * 32 + j];
          const double err = std::abs(ref - d * static_cast<double>(code));
          // One rounding step of the block's absmax / 127 grid.
          worst_q8 = std::max(
              worst_q8,
              OrInf(err / std::max(1e-3, static_cast<double>(std::abs(d)))));
        }
      }
    }
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", tiled Q8 norm worst error " << worst_q8
              << " quantization steps\n";
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", norm relative error " << worst_xn
              << ", mixed absolute error " << worst_mixed_f16
              << ", inject relative error " << worst_inject_f16 << '\n';
    if (worst_res != 0.0 || worst_xn > 2e-3 || worst_mixed_f16 > 1e-3 ||
        worst_inject_f16 > 4e-3 || worst_q8 > 0.51) {
      return 1;
    }

    // Side outputs are independent: Q8 must also work without an F16
    // output or inject weights, including a one-token batch.
    for (const auto count : {1U, kTokens}) {
      const std::size_t mixed_count = static_cast<std::size_t>(count) * kHidden;
      const auto bytes = q::Q8TiledBytes(count, kHidden);
      HipBuffer<__half> d_half(mixed_count);
      HipBuffer<std::uint8_t> d_q8(bytes);
      for (unsigned outputs = 0; outputs < 8; ++outputs) {
        const bool half_output = (outputs & 1U) != 0;
        const bool q8_output = (outputs & 2U) != 0;
        const bool inject_output = (outputs & 4U) != 0;
        CheckHip(hipMemset(d_q8.get(), 0xA5, bytes), "poison Q8 output");
        q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(),
                                inject_output ? d_weight.get() : nullptr,
                                d_mixed_vec.get(),
                                half_output ? d_half.get() : nullptr,
                                q8_output ? d_q8.get() : nullptr,
                                inject_output ? d_inject_vec.get() : nullptr,
                                count, kHidden, nullptr);
        const auto actual = Download(&d_mixed_vec, kMixed);
        if (std::memcmp(actual.data(), mixed_f16.data(),
                        mixed_count * sizeof(float)) != 0) {
          throw std::runtime_error("optional outputs changed the mixed row");
        }
        if (inject_output) {
          const auto actual_inject = Download(&d_inject_vec, vec_inject);
          if (std::memcmp(actual_inject.data(), inject_f16.data(),
                          static_cast<std::size_t>(count) * kStreams *
                              vec_parts * sizeof(float)) != 0) {
            throw std::runtime_error("mixer replay changed inject partials");
          }
        }
        if (half_output) {
          std::vector<__half> half(mixed_count);
          CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                             hipMemcpyDeviceToHost),
                   "download mixed F16");
          for (std::size_t i = 0; i < mixed_count; ++i) {
            if (__half2float(half[i]) !=
                __half2float(__float2half(mixed_f16[i]))) {
              throw std::runtime_error("mixed F16 rounding differs");
            }
          }
        }
        if (q8_output) {
          std::vector<std::uint8_t> packed(bytes);
          CheckHip(hipMemcpy(packed.data(), d_q8.get(), bytes,
                             hipMemcpyDeviceToHost),
                   "download mixed Q8");
          for (std::uint32_t t = 0; t < count; ++t) {
            for (std::uint32_t kb = 0; kb < kHidden / 32; ++kb) {
              const auto* tile =
                  packed.data() + ((t / 16) * (kHidden / 32) + kb) * 576;
              float scale;
              std::memcpy(&scale, tile + 512 + (t % 16) * 4, 4);
              if (!std::isfinite(scale) || scale < 0.0F) {
                throw std::runtime_error("invalid mixed Q8 scale");
              }
              for (std::uint32_t j = 0; j < 32; ++j) {
                const auto code = static_cast<std::int8_t>(
                    tile[(j / 16) * 256 + (t % 16) * 16 + j % 16]);
                const float expected =
                    mixed_f16[static_cast<std::size_t>(t) * kHidden + kb * 32 +
                              j];
                if (std::abs(expected - scale * code) >
                    0.501F * scale + 1e-7F) {
                  throw std::runtime_error("mixed Q8 rounding differs");
                }
              }
            }
          }
        }
      }
    }
    for (const std::uint32_t chunk : {1U, 8U, 9U, 16U}) {
      Upload(&d_res_f16, res);
      Upload(&d_inject_vec, inject_vec);
      for (std::uint32_t off = 0; off < kTokens; off += chunk) {
        q::HcCombineF16(
            d_res_f16.get() + std::size_t(off) * kHcDim,
            d_block_out.get() + std::size_t(off) * kHidden,
            d_inject_vec.get() + std::size_t(off) * kStreams * vec_parts,
            vec_parts, d_gamma.get(),
            d_xn_f16.get() + std::size_t(off) * kHcDim, nullptr,
            std::min(chunk, kTokens - off), kHidden, kStreams, kEps, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "short HC prefill");
      const auto actual_res = Download(&d_res_f16, kRows);
      std::vector<__half> actual_norm(kRows);
      CheckHip(hipMemcpy(actual_norm.data(), d_xn_f16.get(),
                         kRows * sizeof(__half), hipMemcpyDeviceToHost),
               "short HC norm");
      if (actual_res != res_f16 ||
          std::memcmp(actual_norm.data(), xn_f16.data(),
                      kRows * sizeof(__half)) != 0)
        throw std::runtime_error("HC prefill depends on chunk width");
    }
    CheckInPlaceInjectPartials(2049, 2560);
    CheckInPlaceInjectPartials(2049, 2048);
    CheckInPlaceInjectPartials(96, 2048);
    std::cout << "HC mixed outputs and short prefill chunks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
