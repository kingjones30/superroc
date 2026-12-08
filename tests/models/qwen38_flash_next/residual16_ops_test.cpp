// The BF16 residual combines (SUPERROC_FN_PF_RES_BF16) against the F32
// combines over the same values: the stored residual is the F32 result
// rounded to nearest even, and the norms, Q8 rows and inject partials agree
// (within one unit in the last place where the compiler may order the F32
// sums differently in the separate kernels).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

// The 2048-wide profile: four streams, eight routed slots, router row
// stride num_experts + 1; a ragged token count.
constexpr std::uint32_t kTokens = 37;
constexpr std::uint32_t kSlots = 8;
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kGateStride = 257;
constexpr std::size_t kOut = std::size_t{kTokens} * kHidden;
constexpr std::size_t kResidual = kOut * kStreams;
constexpr float kEps = 1e-6F;

/// The two 16-bit forms the test decodes: the BF16 residual, the F16 norm.
enum class Form { kBf16, kF16 };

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
                              float scale, float offset = 0.0F) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = offset +
            scale *
                static_cast<float>(
                    static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                32768.0F;
  }
  return values;
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> Download(HipBuffer<T>* source) {
  std::vector<T> values(source->bytes() / sizeof(T));
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

template<typename T>
void Copy(HipBuffer<T>* destination, HipBuffer<T>* source) {
  CheckHip(hipMemcpy(destination->get(), source->get(), source->bytes(),
                     hipMemcpyDeviceToDevice),
           "copy");
}

template<typename T>
void ExpectBytes(HipBuffer<T>* actual, HipBuffer<T>* expected,
                 const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "synchronize");
  const auto a = Download(actual);
  const auto e = Download(expected);
  if (std::memcmp(a.data(), e.data(), actual->bytes()) != 0) {
    throw std::runtime_error(what + " differs");
  }
}

/// The float a 16-bit value holds.
float Decode16(std::uint16_t bits, Form format) {
  if (format == Form::kF16) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
  }
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

/// 16-bit values (residual or F16 norm) within one unit in the last place,
/// relative, plus 1e-5 absolute near zero (where F16 steps are finer than
/// an F32 rounding difference of the operands); prints the exact matches.
void ExpectNear16(HipBuffer<std::uint16_t>* actual,
                  HipBuffer<std::uint16_t>* expected, Form format,
                  const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "synchronize");
  const auto a = Download(actual);
  const auto e = Download(expected);
  const float ulp = format == Form::kF16 ? 1.0F / 1024.0F : 1.0F / 128.0F;
  std::size_t equal = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] == e[i]) {
      ++equal;
      continue;
    }
    const float x = Decode16(a[i], format);
    const float y = Decode16(e[i], format);
    if (!(std::abs(x - y) <= ulp * std::abs(y) + 1e-5F)) {
      throw std::runtime_error(what + " differs at " + std::to_string(i) +
                               ": " + std::to_string(x) + " vs " +
                               std::to_string(y));
    }
  }
  std::cout << what << ": " << equal << " of " << a.size() << " equal\n";
}

/// Floats equal within a relative 1e-4 (inject partials, stream weights).
void ExpectNearF32(HipBuffer<float>* actual, HipBuffer<float>* expected,
                   const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "synchronize");
  const auto a = Download(actual);
  const auto e = Download(expected);
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::abs(a[i] - e[i]) > 1e-4F * (1.0F + std::abs(e[i]))) {
      throw std::runtime_error(what + " differs at " + std::to_string(i));
    }
  }
}

/// Tiled Q8 rows: at most one byte in a hundred differs.
void ExpectNearQ8(HipBuffer<std::uint8_t>* actual,
                  HipBuffer<std::uint8_t>* expected, std::uint32_t tokens,
                  std::size_t k, const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "synchronize");
  const auto a = Download(actual);
  const auto e = Download(expected);
  if (a.size() != q::Q8TiledBytes(tokens, k)) {
    throw std::runtime_error(what + " size");
  }
  std::size_t equal = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    equal += a[i] == e[i] ? 1 : 0;
  }
  // At most one byte in a hundred may differ (a code one step apart, or a
  // block scale from a reordered sum).
  if (equal + a.size() / 100 < a.size()) {
    throw std::runtime_error(what + " differs in " +
                             std::to_string(a.size() - equal) + " bytes");
  }
  std::cout << what << ": " << equal << " of " << a.size()
            << " bytes equal\n";
}

/// Host BF16 round to nearest even, as the kernels store it.
std::uint16_t HostRound(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

void CheckBf16() {
  const char* const name = "BF16";
  const Form format = Form::kBf16;
  const auto parts = q::HcInjectPartsVec4(kHidden);
  const auto residual = MakeValues(kResidual, 0x13579U, 6.0F);
  HipBuffer<float> d_values(kResidual);
  HipBuffer<std::uint16_t> d_res16(kResidual);
  HipBuffer<float> d_wide(kResidual);
  Upload(&d_values, residual);
  q::NarrowResidual(d_values.get(), d_res16.get(), kResidual, nullptr);
  q::WidenResidual(d_res16.get(), d_wide.get(), kResidual, nullptr);
  CheckHip(hipDeviceSynchronize(), "cast synchronization");
  {
    const auto bits = Download(&d_res16);
    for (std::size_t i = 0; i < kResidual; ++i) {
      if (bits[i] != HostRound(residual[i])) {
        throw std::runtime_error(std::string(name) + " narrowing at " +
                                 std::to_string(i));
      }
    }
    HipBuffer<std::uint16_t> d_again(kResidual);
    q::NarrowResidual(d_wide.get(), d_again.get(), kResidual, nullptr);
    ExpectBytes(&d_again, &d_res16, std::string(name) + " round trip");
  }

  // Shared inputs: block output, inject logits, norm weights, the next
  // mixer's inject weights, the MoE rows and a deferred update.
  HipBuffer<float> d_block(kOut);
  HipBuffer<float> d_inject(std::size_t{kTokens} * kStreams * parts);
  HipBuffer<float> d_gamma(std::size_t{kStreams} * kHidden);
  HipBuffer<float> d_inject_w(std::size_t{kHidden} * kStreams * kStreams);
  Upload(&d_block, MakeValues(kOut, 0xB10C0U, 2.0F));
  Upload(&d_inject, MakeValues(std::size_t{kTokens} * kStreams * parts,
                               0x24680U, 0.5F));
  Upload(&d_gamma,
         MakeValues(std::size_t{kStreams} * kHidden, 0x98765U, 0.5F, 1.0F));
  Upload(&d_inject_w,
         MakeValues(std::size_t{kHidden} * kStreams * kStreams, 0xDED1U, 0.1F));
  const std::size_t q8_bytes = q::Q8TiledBytes(kTokens, kStreams * kHidden);
  HipBuffer<float> d_ref(kResidual);
  HipBuffer<std::uint16_t> d_ref16(kResidual);
  HipBuffer<std::uint16_t> d_act16(kResidual);
  HipBuffer<std::uint16_t> d_xn_ref(kResidual);  // F16 norm bits
  HipBuffer<std::uint16_t> d_xn_act(kResidual);
  auto* const xn_ref = reinterpret_cast<__half*>(d_xn_ref.get());
  auto* const xn_act = reinterpret_cast<__half*>(d_xn_act.get());
  HipBuffer<std::uint8_t> d_q8_ref(q8_bytes);
  HipBuffer<std::uint8_t> d_q8_act(q8_bytes);
  HipBuffer<float> d_w_ref(std::size_t{kTokens} * kStreams);
  HipBuffer<float> d_w_act(std::size_t{kTokens} * kStreams);
  HipBuffer<float> d_inj_ref(std::size_t{kTokens} * kStreams * parts);
  HipBuffer<float> d_inj_act(std::size_t{kTokens} * kStreams * parts);
  const auto clear = [&] {
    for (void* p : {static_cast<void*>(d_q8_ref.get()),
                    static_cast<void*>(d_q8_act.get())}) {
      CheckHip(hipMemset(p, 0, q8_bytes), "clear Q8");
    }
    CheckHip(hipMemset(d_w_ref.get(), 0, d_w_ref.bytes()), "clear weights");
    CheckHip(hipMemset(d_w_act.get(), 0, d_w_act.bytes()), "clear weights");
    CheckHip(hipMemset(d_inj_ref.get(), 0, d_inj_ref.bytes()), "clear inj");
    CheckHip(hipMemset(d_inj_act.get(), 0, d_inj_act.bytes()), "clear inj");
  };

  // The attention-side combine: plain, deferred, deferred with inject.
  for (unsigned mode = 0; mode < 3; ++mode) {
    const bool defer = mode != 0;
    const bool inject_next = mode == 2;
    const std::string what = std::string(name) + " combine mode " +
                             std::to_string(mode);
    clear();
    Copy(&d_ref, &d_wide);
    Copy(&d_act16, &d_res16);
    q::HcCombineF16(d_ref.get(), d_block.get(), d_inject.get(), parts,
                    d_gamma.get(), xn_ref, d_q8_ref.get(), kTokens, kHidden,
                    kStreams, kEps, nullptr,
                    defer ? d_w_ref.get() : nullptr,
                    inject_next ? d_inj_ref.get() : nullptr,
                    inject_next ? d_inject_w.get() : nullptr);
    if (!q::HcCombineF16Res(d_act16.get(), d_block.get(), d_inject.get(),
                            parts, d_gamma.get(), xn_act, d_q8_act.get(),
                            kTokens, kHidden, kStreams, kEps, nullptr,
                            defer ? d_w_act.get() : nullptr,
                            inject_next ? d_inj_act.get() : nullptr,
                            inject_next ? d_inject_w.get() : nullptr)) {
      throw std::runtime_error(what + " rejected");
    }
    q::NarrowResidual(d_ref.get(), d_ref16.get(), kResidual, nullptr);
    ExpectNear16(&d_act16, &d_ref16, format, what + " residual");
    ExpectNear16(&d_xn_act, &d_xn_ref, Form::kF16, what + " F16 norm");
    ExpectNearQ8(&d_q8_act, &d_q8_ref, kTokens, kStreams * kHidden,
                 what + " Q8 norm");
    ExpectNearF32(&d_w_act, &d_w_ref, what + " stream weights");
    ExpectNearF32(&d_inj_act, &d_inj_ref, what + " inject partials");

    // The deferred update applied on its own, rounded once on store.
    if (defer) {
      HipBuffer<float> d_sep(kResidual);
      Copy(&d_sep, &d_wide);
      q::HcApplyDeferred(d_sep.get(), d_block.get(), d_w_ref.get(), kTokens,
                         kHidden, nullptr);
      q::HcApplyDeferredRes(d_act16.get(), d_block.get(), d_w_act.get(),
                            kTokens, kHidden, nullptr);
      q::NarrowResidual(d_sep.get(), d_ref16.get(), kResidual, nullptr);
      ExpectNear16(&d_act16, &d_ref16, format, what + " applied update");
    }
  }

  // The MoE combine: without and with a deferred prior update (which the
  // 16-bit form rounds as its own store would have), with and without the
  // norm, and with the next mixer's inject partials. The reference runs
  // the F32 kernel over the rounded residual with a zero prior.
  constexpr std::size_t kExpert = kOut * kSlots;
  HipBuffer<float> d_expert(kExpert);
  HipBuffer<__half> d_half(kExpert);
  HipBuffer<float> d_weights(std::size_t{kTokens} * kSlots);
  HipBuffer<float> d_shared(kOut);
  HipBuffer<float> d_gate(std::size_t{kTokens} * kGateStride);
  HipBuffer<float> d_prior(kOut);
  HipBuffer<float> d_prior_w(std::size_t{kTokens} * kStreams);
  HipBuffer<float> d_zero_out(kOut);
  HipBuffer<float> d_zero_w(std::size_t{kTokens} * kStreams);
  Upload(&d_expert, MakeValues(kExpert, 0x1234ABCDU, 1.0F));
  Upload(&d_weights,
         MakeValues(std::size_t{kTokens} * kSlots, 0xBADC0FFEU, 0.5F, 0.5F));
  Upload(&d_shared, MakeValues(kOut, 0xDEADBEEFU, 1.0F));
  Upload(&d_gate,
         MakeValues(std::size_t{kTokens} * kGateStride, 0xC0FFEE11U, 3.0F));
  Upload(&d_prior, MakeValues(kOut, 0xFEED123U, 0.23F));
  Upload(&d_prior_w,
         MakeValues(std::size_t{kTokens} * kStreams, 0xABC789U, 0.75F, 1.0F));
  CheckHip(hipMemset(d_zero_out.get(), 0, d_zero_out.bytes()), "zero prior");
  CheckHip(hipMemset(d_zero_w.get(), 0, d_zero_w.bytes()), "zero weights");
  q::NarrowActivations(d_expert.get(), d_half.get(), false, kExpert, nullptr);
  for (unsigned mode = 0; mode < 5; ++mode) {
    // 0: residual only; 1: norm; 2: prior, residual only; 3: prior + norm;
    // 4: prior + norm + inject partials.
    const bool normalize = mode == 1 || mode >= 3;
    const bool prior = mode >= 2;
    const bool inject_next = mode == 4;
    const std::string what = std::string(name) + " MoE combine mode " +
                             std::to_string(mode);
    clear();
    Copy(&d_ref, &d_wide);
    Copy(&d_act16, &d_res16);
    if (prior) {
      // The update the 16-bit route applies in registers, as a store.
      q::HcApplyDeferred(d_ref.get(), d_prior.get(), d_prior_w.get(), kTokens,
                         kHidden, nullptr);
      q::NarrowResidual(d_ref.get(), d_ref16.get(), kResidual, nullptr);
      q::WidenResidual(d_ref16.get(), d_ref.get(), kResidual, nullptr);
    }
    if (!q::HcCombineMoeF16(
            d_ref.get(), d_half.get(), d_weights.get(), d_shared.get(),
            d_gate.get(), kGateStride, kSlots, d_inject.get(), parts,
            normalize ? d_gamma.get() : nullptr,
            normalize ? xn_ref : nullptr,
            normalize ? d_q8_ref.get() : nullptr, kTokens, kHidden, kStreams,
            kEps, nullptr, prior ? d_zero_out.get() : nullptr,
            prior ? d_zero_w.get() : nullptr,
            inject_next ? d_inj_ref.get() : nullptr,
            inject_next ? d_inject_w.get() : nullptr)) {
      throw std::runtime_error(what + " reference rejected");
    }
    if (!q::HcCombineMoeF16Res(
            d_act16.get(), d_half.get(), d_weights.get(),
            d_shared.get(), d_gate.get(), kGateStride, kSlots, d_inject.get(),
            parts, normalize ? d_gamma.get() : nullptr,
            normalize ? xn_act : nullptr,
            normalize ? d_q8_act.get() : nullptr, kTokens, kHidden, kStreams,
            kEps, nullptr, prior ? d_prior.get() : nullptr,
            prior ? d_prior_w.get() : nullptr,
            inject_next ? d_inj_act.get() : nullptr,
            inject_next ? d_inject_w.get() : nullptr)) {
      throw std::runtime_error(what + " rejected");
    }
    q::NarrowResidual(d_ref.get(), d_ref16.get(), kResidual, nullptr);
    ExpectNear16(&d_act16, &d_ref16, format, what + " residual");
    if (normalize) {
      ExpectNear16(&d_xn_act, &d_xn_ref, Form::kF16, what + " F16 norm");
      ExpectNearQ8(&d_q8_act, &d_q8_ref, kTokens, kStreams * kHidden,
                 what + " Q8 norm");
    }
    ExpectNearF32(&d_inj_act, &d_inj_ref, what + " inject partials");
  }
  std::cout << name << " residual combines agree with the F32 combines\n";
}

}  // namespace

int main() {
  try {
    CheckBf16();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
