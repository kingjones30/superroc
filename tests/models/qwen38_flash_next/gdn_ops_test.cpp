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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

// The model's linear-attention geometry: 16 key heads, 48 value heads,
// 128-wide state, kernel-4 causal conv.

constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kVHeads = 48;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;
constexpr std::uint32_t kChannels = 2 * kKHeads * kDim + kVHeads * kDim;
constexpr std::uint32_t kZ = kVHeads * kDim;
constexpr float kEps = 1e-6F;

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

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  if (count > source->bytes() / sizeof(float))
    throw std::runtime_error("invalid test download size");
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

double WorstRelative(const std::vector<float>& reference,
                     const std::vector<float>& candidate) {
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double scale =
        std::max(1e-3, std::abs(static_cast<double>(reference[i])));
    worst = std::max(
        worst,
        OrInf(std::abs(static_cast<double>(reference[i] - candidate[i])) /
              scale));
  }
  return worst;
}

/// Worst absolute difference over the reference's RMS: the chunked route
/// rounds its operands to F16, so near-zero elements carry the row's
/// rounding noise.
double WorstOverRms(const std::vector<float>& reference,
                    const std::vector<float>& candidate) {
  double ss = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    ss += static_cast<double>(reference[i]) * reference[i];
    worst = std::max(worst, OrInf(std::abs(static_cast<double>(reference[i]) -
                                           candidate[i])));
  }
  return worst / std::sqrt(ss / static_cast<double>(reference.size()));
}

template<unsigned VHeads = 48>
int RunCase(std::uint32_t kTokens, bool extreme_gates = false) {
  constexpr std::uint32_t kVHeads = VHeads;
  constexpr std::uint32_t kChannels = (2 * kKHeads + VHeads) * kDim;
  constexpr std::uint32_t kZ = VHeads * kDim;
  {
    const std::size_t kQkvCount = static_cast<std::size_t>(kTokens) * kChannels;
    const std::size_t kStateCount =
        static_cast<std::size_t>(kVHeads) * kDim * kDim;
    const std::size_t kConvState =
        static_cast<std::size_t>(kKernel - 1) * kChannels;
    const std::size_t kScratch =
        static_cast<std::size_t>(kTokens + kKernel) * kChannels;
    const std::size_t kQn = static_cast<std::size_t>(kTokens) * kKHeads * kDim;
    const std::size_t kRaw = static_cast<std::size_t>(kTokens) * kVHeads * kDim;
    const std::size_t kOut = static_cast<std::size_t>(kTokens) * kZ;

    const auto qkv = MakeValues(kQkvCount, 0x1234ABCDU, 1.0F);
    const auto z = MakeValues(kOut, 0x0BADF00DU, 2.0F);
    auto alpha_beta = MakeValues(
        static_cast<std::size_t>(kTokens) * 2 * kVHeads, 0xBADC0FFEU, 2.0F);
    const auto conv_w = MakeValues(
        static_cast<std::size_t>(kChannels) * kKernel, 0xDEADBEEFU, 0.5F);
    auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
    auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
    if (extreme_gates) {
      // Finite gates on both sides of the softplus threshold and expf overflow.
      constexpr float gates[] = {-100.0F, 19.9F, 20.1F, 88.8F, 100.0F, 1000.0F};
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        a[h] = -0.01F;
        dt[h] = 0.0F;
        for (std::uint32_t t = 0; t < kTokens; ++t)
          alpha_beta[t * 2 * kVHeads + h] = gates[h % 6];
      }
    }
    const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
    const auto conv_state = MakeValues(kConvState, 0x13579BDFU, 1.0F);
    const auto state = MakeValues(kStateCount, 0x2468ACE0U, 0.1F);

    HipBuffer<float> d_qkv(kQkvCount);
    HipBuffer<float> d_z(kOut);
    HipBuffer<float> d_alpha_beta(alpha_beta.size());
    HipBuffer<float> d_conv_w(conv_w.size());
    HipBuffer<float> d_a(kVHeads);
    HipBuffer<float> d_dt(kVHeads);
    HipBuffer<float> d_norm_w(kDim);
    HipBuffer<float> d_scratch(kScratch);
    HipBuffer<float> d_qn(kQn);
    HipBuffer<float> d_kn(kQn);
    HipBuffer<float> d_raw(kRaw);
    Upload(&d_qkv, qkv);
    Upload(&d_z, z);
    Upload(&d_alpha_beta, alpha_beta);
    Upload(&d_conv_w, conv_w);
    Upload(&d_a, a);
    Upload(&d_dt, dt);
    Upload(&d_norm_w, norm_w);

    std::vector<float> outs[2];
    std::vector<float> states[2];
    std::vector<float> raws[2];
    std::vector<float> conv_out;
    std::vector<float> ref_q, ref_k, ref_scratch;
    for (int route = 0; route < 2; ++route) {
      HipBuffer<float> d_conv_state(kConvState);
      HipBuffer<float> d_state(kStateCount);
      HipBuffer<float> d_out(kOut);
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(
          d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
          d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
          d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
          d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
          kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps, nullptr);
      CheckHip(hipDeviceSynchronize(), "GDN synchronization");
      outs[route] = Download(&d_out, kOut);
      states[route] = Download(&d_state, kStateCount);
      raws[route] = Download(&d_raw, kRaw);
      if (route == 0 && kTokens <= 8) {
        ref_q = Download(&d_qn, kQn);
        ref_k = Download(&d_kn, kQn);
        ref_scratch = Download(&d_scratch, kQkvCount);
      }
      constexpr std::size_t kCheckpointGuard = 16;
      constexpr float kCheckpointSentinel = 12345.0F;
      HipBuffer<float> checkpoint_state(kStateCount + kCheckpointGuard);
      HipBuffer<float> checkpoint_conv(kConvState + kCheckpointGuard);
      const auto forward = [&](std::uint32_t count,
                               q::GdnCheckpoint checkpoint) {
        Upload(&d_conv_state, conv_state);
        Upload(&d_state, state);
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         d_state.get(), d_out.get(), nullptr, {}, {}, count,
                         kKHeads, kVHeads, kDim, kKernel, route == 1, false,
                         kEps, nullptr, nullptr, checkpoint);
      };
      for (const auto prefix : {1U, std::max(1U, kTokens / 2), kTokens}) {
        Upload(&checkpoint_state,
               std::vector<float>(kStateCount + kCheckpointGuard,
                                  kCheckpointSentinel));
        Upload(&checkpoint_conv,
               std::vector<float>(kConvState + kCheckpointGuard,
                                  kCheckpointSentinel));
        forward(kTokens,
                {checkpoint_state.get(), checkpoint_conv.get(), prefix});
        const auto final_state = Download(&d_state, kStateCount);
        const auto final_out = Download(&d_out, kOut);
        if (std::memcmp(final_state.data(), states[route].data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(final_out.data(), outs[route].data(),
                        kOut * sizeof(float)))
          throw std::runtime_error(
              "GDN checkpoint changed full-pass arithmetic");
        const auto captured =
            Download(&checkpoint_state, kStateCount + kCheckpointGuard);
        const auto history =
            Download(&checkpoint_conv, kConvState + kCheckpointGuard);
        forward(prefix, {});
        const auto expected_state = Download(&d_state, kStateCount);
        const auto expected_conv = Download(&d_conv_state, kConvState);
        if (std::memcmp(captured.data(), expected_state.data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(history.data(), expected_conv.data(),
                        kConvState * sizeof(float)))
          throw std::runtime_error("GDN checkpoint changed boundary state");
        for (std::size_t i = 0; i < kCheckpointGuard; ++i)
          if (captured[kStateCount + i] != kCheckpointSentinel ||
              history[kConvState + i] != kCheckpointSentinel)
            throw std::runtime_error(
                "GDN checkpoint wrote beyond its boundary");
      }
      // Dual in-pass checkpoints: one pass with both
      // boundaries set must freeze exactly the states (and conv histories)
      // of passes ending at each boundary, and keep every live row identical.
      // GPU gate for step 2: built here, run only on the GPU box.
      const std::uint32_t pair_first =
          kTokens == 1 ? 1U : std::max(1U, kTokens / 3U);
      const std::uint32_t pair_second =
          kTokens <= 2 ? kTokens : std::max(pair_first + 1U, kTokens / 2U);
      HipBuffer<float> pair_first_state(kStateCount + kCheckpointGuard);
      HipBuffer<float> pair_first_conv(kConvState + kCheckpointGuard);
      HipBuffer<float> pair_second_state(kStateCount + kCheckpointGuard);
      HipBuffer<float> pair_second_conv(kConvState + kCheckpointGuard);
      Upload(&pair_first_state,
             std::vector<float>(kStateCount + kCheckpointGuard,
                                kCheckpointSentinel));
      Upload(&pair_first_conv, std::vector<float>(kConvState + kCheckpointGuard,
                                                  kCheckpointSentinel));
      Upload(&pair_second_state,
             std::vector<float>(kStateCount + kCheckpointGuard,
                                kCheckpointSentinel));
      Upload(&pair_second_conv,
             std::vector<float>(kConvState + kCheckpointGuard,
                                kCheckpointSentinel));
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(
          d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
          d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
          d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
          d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
          kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps, nullptr,
          nullptr,
          {pair_second_state.get(), pair_second_conv.get(), pair_second}, 0,
          nullptr, {pair_first_state.get(), pair_first_conv.get(), pair_first});
      CheckHip(hipDeviceSynchronize(), "GDN synchronization");
      const auto pair_live_state = Download(&d_state, kStateCount);
      const auto pair_live_out = Download(&d_out, kOut);
      if (std::memcmp(pair_live_state.data(), states[route].data(),
                      kStateCount * sizeof(float)) ||
          std::memcmp(pair_live_out.data(), outs[route].data(),
                      kOut * sizeof(float)))
        throw std::runtime_error("GDN pair changed full-pass arithmetic");
      const auto pair_first_state_host =
          Download(&pair_first_state, kStateCount + kCheckpointGuard);
      const auto pair_first_conv_host =
          Download(&pair_first_conv, kConvState + kCheckpointGuard);
      const auto pair_second_state_host =
          Download(&pair_second_state, kStateCount + kCheckpointGuard);
      const auto pair_second_conv_host =
          Download(&pair_second_conv, kConvState + kCheckpointGuard);
      forward(pair_first, {});
      const auto expected_first_state = Download(&d_state, kStateCount);
      const auto expected_first_conv = Download(&d_conv_state, kConvState);
      forward(pair_second, {});
      const auto expected_second_state = Download(&d_state, kStateCount);
      const auto expected_second_conv = Download(&d_conv_state, kConvState);
      if (std::memcmp(pair_first_state_host.data(), expected_first_state.data(),
                      kStateCount * sizeof(float)) ||
          std::memcmp(pair_first_conv_host.data(), expected_first_conv.data(),
                      kConvState * sizeof(float)))
        throw std::runtime_error("GDN pair changed the earlier boundary");
      if (std::memcmp(pair_second_state_host.data(),
                      expected_second_state.data(),
                      kStateCount * sizeof(float)) ||
          std::memcmp(pair_second_conv_host.data(), expected_second_conv.data(),
                      kConvState * sizeof(float)))
        throw std::runtime_error("GDN pair changed the later boundary");
      for (std::size_t i = 0; i < kCheckpointGuard; ++i)
        if (pair_first_state_host[kStateCount + i] != kCheckpointSentinel ||
            pair_first_conv_host[kConvState + i] != kCheckpointSentinel ||
            pair_second_state_host[kStateCount + i] != kCheckpointSentinel ||
            pair_second_conv_host[kConvState + i] != kCheckpointSentinel)
          throw std::runtime_error("GDN pair wrote beyond its boundary");
      // Grid checkpoints: several rows of one wide pass beside the pair must
      // freeze the states and histories of passes ending there, and keep
      // every live row identical.
      if (route == 1 && kTokens >= 128) {
        std::vector<std::uint32_t> rows;
        for (std::uint32_t i = 1; i <= 4; ++i) {
          const auto row = kTokens * i / 5 / 32 * 32;
          if (row != 0 && (rows.empty() || row > rows.back()))
            rows.push_back(row);
        }
        std::vector<std::unique_ptr<HipBuffer<float>>> grid_buffers;
        std::vector<q::GdnCheckpoint> grid;
        for (const auto row : rows) {
          for (const auto count : {kStateCount, kConvState}) {
            grid_buffers.push_back(
                std::make_unique<HipBuffer<float>>(count + kCheckpointGuard));
            Upload(grid_buffers.back().get(),
                   std::vector<float>(count + kCheckpointGuard,
                                      kCheckpointSentinel));
          }
          grid.push_back({grid_buffers[grid_buffers.size() - 2]->get(),
                          grid_buffers.back()->get(), row});
        }
        const std::uint32_t late = kTokens - 8;
        const std::uint32_t stable = kTokens - 3;
        Upload(&d_conv_state, conv_state);
        Upload(&d_state, state);
        q::GatedDeltaNet(
            d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
            d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
            d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
            d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
            kKHeads, kVHeads, kDim, kKernel, true, false, kEps, nullptr,
            nullptr, {pair_second_state.get(), pair_second_conv.get(), stable},
            0, nullptr, {pair_first_state.get(), pair_first_conv.get(), late},
            nullptr, nullptr, nullptr, grid.data(),
            static_cast<std::uint32_t>(grid.size()));
        CheckHip(hipDeviceSynchronize(), "GDN synchronization");
        const auto live_state = Download(&d_state, kStateCount);
        const auto live_out = Download(&d_out, kOut);
        const auto live_raw = Download(&d_raw, kRaw);
        if (std::memcmp(live_state.data(), states[route].data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(live_out.data(), outs[route].data(),
                        kOut * sizeof(float)) ||
            std::memcmp(live_raw.data(), raws[route].data(),
                        kRaw * sizeof(float)))
          throw std::runtime_error("GDN grid changed full-pass arithmetic");
        const auto same_as_pass = [&](std::uint32_t row,
                                      HipBuffer<float>* view_state,
                                      HipBuffer<float>* view_conv) {
          const auto got_state =
              Download(view_state, kStateCount + kCheckpointGuard);
          const auto got_conv =
              Download(view_conv, kConvState + kCheckpointGuard);
          forward(row, {});
          const auto want_state = Download(&d_state, kStateCount);
          const auto want_conv = Download(&d_conv_state, kConvState);
          if (std::memcmp(got_state.data(), want_state.data(),
                          kStateCount * sizeof(float)) ||
              std::memcmp(got_conv.data(), want_conv.data(),
                          kConvState * sizeof(float)))
            throw std::runtime_error("GDN grid changed a boundary");
          for (std::size_t i = 0; i < kCheckpointGuard; ++i)
            if (got_state[kStateCount + i] != kCheckpointSentinel ||
                got_conv[kConvState + i] != kCheckpointSentinel)
              throw std::runtime_error("GDN grid wrote beyond a boundary");
        };
        for (std::size_t i = 0; i < rows.size(); ++i)
          same_as_pass(rows[i], grid_buffers[2 * i].get(),
                       grid_buffers[2 * i + 1].get());
        same_as_pass(late, &pair_first_state, &pair_first_conv);
        same_as_pass(stable, &pair_second_state, &pair_second_conv);
      }
      // Direct F16 output must equal narrowing the independently checked
      // F32 epilogue and must not change the recurrent state.
      constexpr std::size_t kHalfGuard = 16;
      HipBuffer<__half> d_half(kOut + kHalfGuard);
      CheckHip(hipMemset(d_half.get(), 0x7F, d_half.bytes()), "half guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, d_half.get());
      std::vector<__half> half(kOut + kHalfGuard);
      CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                         hipMemcpyDeviceToHost),
               "half output");
      for (std::size_t i = 0; i < kOut; ++i) {
        const __half expected = __float2half_rn(outs[route][i]);
        if (std::memcmp(&expected, &half[i], sizeof(__half)) != 0)
          throw std::runtime_error("GDN F16 epilogue changed rounding");
      }
      for (std::size_t i = kOut; i < half.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, &half[i], sizeof(bits));
        if (bits != 0x7F7F)
          throw std::runtime_error("GDN F16 epilogue wrote past its output");
      }
      const auto half_state = Download(&d_state, kStateCount);
      if (std::memcmp(half_state.data(), states[route].data(),
                      kStateCount * sizeof(float)) != 0)
        throw std::runtime_error("GDN F16 epilogue changed the state");
      constexpr std::size_t kHalfStride = kZ + 32;
      const auto padded_count = (kTokens - 1) * kHalfStride + kZ + kHalfGuard;
      HipBuffer<__half> padded(padded_count);
      CheckHip(hipMemset(padded.get(), 0x7F, padded.bytes()), "padded guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, padded.get(), {}, kHalfStride);
      std::vector<__half> padded_host(padded_count);
      CheckHip(hipMemcpy(padded_host.data(), padded.get(), padded.bytes(),
                         hipMemcpyDeviceToHost),
               "padded half output");
      for (std::size_t i = 0; i < padded_count; ++i) {
        const auto token = i / kHalfStride;
        const auto channel = i % kHalfStride;
        if (token < kTokens && channel < kZ) {
          const auto expected = half[token * kZ + channel];
          if (std::memcmp(&expected, &padded_host[i], sizeof(__half)))
            throw std::runtime_error("padded GDN output changed rounding");
        } else {
          std::uint16_t bits;
          std::memcpy(&bits, &padded_host[i], sizeof(bits));
          if (bits != 0x7F7F)
            throw std::runtime_error("padded GDN output overwrote padding");
        }
      }
      // The causal conv's output (the scratch's first rows) against a CPU
      // reference over the same history.
      conv_out = Download(&d_scratch, kScratch);
      double worst_conv = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t c = 0; c < kChannels; ++c) {
          double acc = 0.0;
          for (std::uint32_t k = 0; k < kKernel; ++k) {
            const std::int32_t src = static_cast<std::int32_t>(t + k) -
                                     static_cast<std::int32_t>(kKernel - 1);
            const double v =
                src >= 0
                    ? qkv[static_cast<std::size_t>(src) * kChannels + c]
                    : conv_state[static_cast<std::size_t>(kKernel - 1 + src) *
                                     kChannels +
                                 c];
            acc += static_cast<double>(conv_w[c * kKernel + k]) * v;
          }
          const double ref = acc / (1.0 + std::exp(-acc));
          worst_conv = std::max(
              worst_conv,
              OrInf(std::abs(
                        ref -
                        conv_out[static_cast<std::size_t>(t) * kChannels + c]) /
                    std::max(1e-3, std::abs(ref))));
        }
      }
      std::cout << "GDN conv vs CPU worst relative error " << worst_conv
                << '\n';
      if (worst_conv > 1e-4) {
        return 1;
      }
    }
    if (kTokens <= q::kMaxCopyVerifyRows) {
      // The batched kernels take at most 8 rows; longer (copy-verify) batches
      // check the single-request path only.
      const bool batchable = kTokens <= 8;
      // Every rollback prefix must match a fresh forward of that prefix.
      // The final token's update is never needed, so no row is written for
      // it. Rollback replays the saved updates onto the state before the
      // batch; a separate final-state buffer leaves that state unchanged.
      constexpr std::size_t kGuard = 32;
      constexpr float kSentinel = 12345.0F;
      const std::size_t saved = kTokens - 1;
      std::vector<std::size_t> state_offsets(saved);
      std::size_t state_storage = kGuard;
      for (std::size_t i = saved; i-- > 0;) {
        state_offsets[i] = state_storage;
        state_storage +=
            q::GdnRollbackRowFloats(i, kKHeads, kVHeads, kDim) + kGuard;
      }
      HipBuffer<float> state_snaps(state_storage);
      HipBuffer<float> conv_snaps(saved * kConvState + kGuard);
      Upload(&state_snaps, std::vector<float>(state_storage, kSentinel));
      Upload(&conv_snaps,
             std::vector<float>(saved * kConvState + kGuard, kSentinel));
      HipBuffer<float> current_state(kStateCount), current_conv(kConvState);
      HipBuffer<float> current_out(kOut), next_state(kStateCount);
      HipBuffer<q::GdnBatchItem> batch_items(3);
      auto forward = [&](std::uint32_t n, float* ss, float* cs,
                         bool batch = false, float* state_out = nullptr) {
        q::RollbackRows states, convs;
        // Reverse the physical rows to prove that the kernel honors independent
        // prefix addresses rather than relying on a contiguous allocation.
        for (std::size_t i = 0; i < saved; ++i) {
          states.rows[i] = ss ? ss + state_offsets[i] : nullptr;
          convs.rows[i] = cs ? cs + (saved - 1 - i) * kConvState : nullptr;
        }
        Upload(&current_state, state);
        Upload(&current_conv, conv_state);
        if (batch) {
          // Cancelled peers have no valid pointers. Every batch stage must
          // skip them before reading or mutating any request-local state.
          std::array<q::GdnBatchItem, 3> items{};
          items[1] = {d_qkv.get(),
                      d_z.get(),
                      d_alpha_beta.get(),
                      current_conv.get(),
                      d_scratch.get(),
                      d_qn.get(),
                      d_kn.get(),
                      d_raw.get(),
                      current_state.get(),
                      current_out.get(),
                      states,
                      convs,
                      n,
                      state_out};
          CheckHip(hipMemcpy(batch_items.get(), items.data(),
                             batch_items.bytes(), hipMemcpyHostToDevice),
                   "batch descriptors");
          if (!q::GatedDeltaNetBatch(batch_items.get(), items.size(), kTokens,
                                     2U, kChannels, kZ, d_conv_w.get(),
                                     d_a.get(), d_dt.get(), d_norm_w.get(),
                                     kKHeads, kVHeads, kEps, nullptr))
            throw std::runtime_error("GDN batch launch failed");
          return;
        }
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), current_conv.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         current_state.get(), current_out.get(), nullptr,
                         states, convs, n, kKHeads, kVHeads, kDim, kKernel,
                         false, false, kEps, nullptr, nullptr, {}, 0, nullptr,
                         {}, nullptr, nullptr, state_out);
      };
      forward(kTokens, state_snaps.get(), conv_snaps.get());
      const auto saved_states = Download(&state_snaps, state_storage);
      const auto saved_convs =
          Download(&conv_snaps, saved * kConvState + kGuard);
      const auto final_state = Download(&current_state, kStateCount);
      const auto final_out = Download(&current_out, kOut);
      if (kTokens <= 8) {
        const auto inspect = [&](const char* name, const auto& ref,
                                 const auto& got, bool v_only = false) {
          std::size_t first = ref.size(), changed = 0;
          for (std::size_t j = 0; j < ref.size(); ++j) {
            if (v_only && j % kChannels < 2 * kKHeads * kDim)
              continue;
            if (std::memcmp(&ref[j], &got[j], sizeof(float))) {
              if (!changed)
                first = j;
              ++changed;
            }
          }
          if (changed)
            std::cerr << "GDN_FUSE30_DIFF n=" << kTokens << " part=" << name
                      << " count=" << changed << " first=" << first
                      << " expected=" << std::hexfloat << ref[first]
                      << " got=" << got[first] << std::defaultfloat << '\n';
          return changed;
        };
        auto changed =
            inspect("v", ref_scratch, Download(&d_scratch, kQkvCount), true);
        changed += inspect("q", ref_q, Download(&d_qn, kQn));
        changed += inspect("k", ref_k, Download(&d_kn, kQn));
        changed += inspect("raw", raws[0], Download(&d_raw, kRaw));
        if (changed)
          throw std::runtime_error(
              "GDN changed convolved V, Q/K norm or recurrence");
      }
      if (std::memcmp(final_state.data(), states[0].data(),
                      kStateCount * sizeof(float)) ||
          std::memcmp(final_out.data(), outs[0].data(), kOut * sizeof(float))) {
        throw std::runtime_error("GDN snapshots changed the full forward");
      }
      const auto exact = [](const auto& a, const auto& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      if (batchable)
        forward(kTokens, state_snaps.get(), conv_snaps.get(), true);
      if (batchable &&
          (!exact(Download(&current_state, kStateCount), final_state) ||
           !exact(Download(&current_out, kOut), final_out) ||
           !exact(Download(&state_snaps, state_storage), saved_states) ||
           !exact(Download(&conv_snaps, saved * kConvState + kGuard),
                  saved_convs)))
        throw std::runtime_error("GDN batch changed output or rollback state");
      // The second state buffer: same final state, rows and output, and the
      // state before the batch stays where it was, alone and batched.
      for (const bool batch : {false, true}) {
        if (batch && !batchable)
          continue;
        Upload(&next_state, std::vector<float>(kStateCount, kSentinel));
        forward(kTokens, state_snaps.get(), conv_snaps.get(), batch,
                next_state.get());
        if (!exact(Download(&next_state, kStateCount), final_state) ||
            !exact(Download(&current_state, kStateCount), state) ||
            !exact(Download(&current_out, kOut), final_out) ||
            !exact(Download(&state_snaps, state_storage), saved_states) ||
            !exact(Download(&conv_snaps, saved * kConvState + kGuard),
                   saved_convs))
          throw std::runtime_error("GDN second state buffer changed results");
      }
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_states[i] != kSentinel ||
            saved_convs[saved * kConvState + i] != kSentinel) {
          throw std::runtime_error("GDN wrote an unused final snapshot");
        }
      }
      for (std::size_t row = 0; row < saved; ++row) {
        const auto end = state_offsets[row] +
                         q::GdnRollbackRowFloats(row, kKHeads, kVHeads, kDim);
        for (std::size_t i = 0; i < kGuard; ++i)
          if (saved_states[end + i] != kSentinel)
            throw std::runtime_error("GDN overwrote a compact rollback row");
      }
      // Every prefix of a short batch; four prefixes of a long one (the host
      // oracle is quadratic in the prefix).
      std::vector<std::uint32_t> keeps;
      for (std::uint32_t keep = 1; keep < kTokens; ++keep)
        if (batchable || keep <= 2 || keep == kTokens / 2 ||
            keep == kTokens - 1)
          keeps.push_back(keep);
      for (const std::uint32_t keep : keeps) {
        forward(keep, nullptr, nullptr, batchable);
        const auto expected_state = Download(&current_state, kStateCount);
        const auto expected_conv = Download(&current_conv, kConvState);
        // An independent host FMA oracle fixes the rounded-product contract.
        // Comparing only two GPU executions misses compiler reassociation.
        const auto product = [](float a, float b) {
          volatile float rounded = a * b;
          return rounded;
        };
        for (std::size_t index = 0; index < kStateCount; ++index) {
          const auto h = index / (kDim * kDim);
          const auto j = (index / kDim) % kDim;
          const auto k = index % kDim;
          float value = state[index];
          for (std::uint32_t t = 0; t < keep; ++t) {
            const auto* update = saved_states.data() + state_offsets[t];
            const float key = update[(h % kKHeads) * kDim + k];
            const float decay = update[kKHeads * kDim + h];
            const float beta = update[kKHeads * kDim + kVHeads + h];
            const float error =
                update[kKHeads * kDim + 2 * kVHeads + h * kDim + j];
            const float correction = product(error, key);
            value = (k + 1) % 32 == 0
                        ? std::fma(value, decay, product(beta, correction))
                        : std::fma(beta, correction, product(value, decay));
          }
          if (std::memcmp(&value, &expected_state[index], sizeof(float)))
            throw std::runtime_error(
                "GDN changed its rounded-product contract");
        }
        q::RollbackRows replay;
        for (std::size_t i = 0; i < saved; ++i)
          replay.rows[i] = state_snaps.get() + state_offsets[i];
        Upload(&current_state, state);
        q::RestoreGdnState(current_state.get(), replay, keep, kKHeads, kVHeads,
                           nullptr);
        const auto restored_state = Download(&current_state, kStateCount);
        if (std::memcmp(expected_state.data(), restored_state.data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(expected_conv.data(),
                        saved_convs.data() + (saved - keep) * kConvState,
                        kConvState * sizeof(float))) {
          throw std::runtime_error("GDN rollback prefix changed state");
        }
        if (kTokens == 8 && (keep == 1 || keep == 7)) {
          // A misaligned prefix destination must select the scalar fallback.
          // Compare it with the aligned result and guard both ends.
          HipBuffer<float> shifted(kStateCount + 2);
          std::vector<float> guarded(kStateCount + 2, kSentinel);
          std::copy(state.begin(), state.end(), guarded.begin() + 1);
          Upload(&shifted, guarded);
          q::RestoreGdnState(shifted.get() + 1, replay, keep, kKHeads, kVHeads,
                             nullptr);
          const auto got = Download(&shifted, kStateCount + 2);
          if (got.front() != kSentinel || got.back() != kSentinel ||
              std::memcmp(got.data() + 1, restored_state.data(),
                          kStateCount * sizeof(float)))
            throw std::runtime_error("GDN misaligned state replay changed");
        }
        if constexpr (VHeads == 32) {
          if (kTokens <= 8) {
            HipBuffer<float> other_state(kStateCount), other_conv(kConvState);
            Upload(&current_state, state);
            Upload(&other_state, state);
            q::GdnGroup79 g{};
            g.count = 2;
            g.layers[0].state = current_state.get();
            g.layers[0].conv = current_conv.get();
            g.layers[0].saved_conv =
                conv_snaps.get() + (saved - keep) * kConvState;
            for (unsigned j = 0; j < keep; ++j)
              g.layers[0].rows[j] = replay.rows[j];
            g.layers[1] = g.layers[0];
            g.layers[1].state = other_state.get();
            g.layers[1].conv = other_conv.get();
            if (!q::Restore79(g, keep, nullptr))
              throw std::runtime_error("replay declined");
            for (auto* target : {&current_state, &other_state}) {
              const auto got = Download(target, kStateCount);
              if (std::memcmp(got.data(), expected_state.data(),
                              kStateCount * sizeof(float)))
                throw std::runtime_error("replay79 state");
            }
            for (auto* target : {&current_conv, &other_conv}) {
              const auto got = Download(target, kConvState);
              if (std::memcmp(got.data(), expected_conv.data(),
                              kConvState * sizeof(float)))
                throw std::runtime_error("replay79 conv");
            }
            if (kTokens == 8)
              std::printf("REPLAY79 equal keep=%u\n", unsigned(keep));
          }
        }
        if (keep <= 2 && kTokens <= 8) {
          // Two distinct destinations exercise the layer axis. Compare to
          // the fresh forward checked by the independent FMA oracle above.
          HipBuffer<float> other_state(kStateCount), other_conv(kConvState);
          Upload(&current_state, state);
          Upload(&other_state, state);
          q::GdnRestoreGroup group{};
          group.count = 2;
          group.layers[0] = {current_state.get(),
                             {replay.rows[0], replay.rows[1]},
                             current_conv.get(),
                             conv_snaps.get() + (saved - keep) * kConvState};
          group.layers[1] = group.layers[0];
          group.layers[1].state = other_state.get();
          group.layers[1].conv = other_conv.get();
          if (!q::RestoreGdnGrouped(group, keep, kKHeads, kVHeads, kConvState,
                                    nullptr))
            throw std::runtime_error("GDN grouped rollback declined");
          for (auto* target : {&current_state, &other_state}) {
            const auto got = Download(target, kStateCount);
            if (std::memcmp(got.data(), expected_state.data(),
                            kStateCount * sizeof(float)))
              throw std::runtime_error("GDN grouped rollback changed state");
          }
          for (auto* target : {&current_conv, &other_conv}) {
            const auto got = Download(target, kConvState);
            if (std::memcmp(got.data(), expected_conv.data(),
                            kConvState * sizeof(float)))
              throw std::runtime_error("GDN grouped rollback changed history");
          }
        }
      }

      // The PLE convolution has a dilated history and the same prefix contract.
      constexpr std::uint32_t kDilation = 2;
      constexpr std::size_t kPleHistory = (kKernel - 1) * kDilation * kChannels;
      const auto ple_history = MakeValues(kPleHistory, 0x12873491U, 1.0F);
      HipBuffer<float> ple_current(kPleHistory), ple_scratch(kPleHistory);
      HipBuffer<float> ple_out(kQkvCount),
          ple_snaps(saved * kPleHistory + kGuard);
      Upload(&ple_snaps,
             std::vector<float>(saved * kPleHistory + kGuard, kSentinel));
      auto ple = [&](std::uint32_t n, float* snapshots) {
        q::RollbackRows rows;
        for (std::size_t i = 0; i < saved; ++i)
          rows.rows[i] =
              snapshots ? snapshots + (saved - 1 - i) * kPleHistory : nullptr;
        Upload(&ple_current, ple_history);
        q::PleConv(d_qkv.get(), d_conv_w.get(), ple_current.get(),
                   ple_scratch.get(), ple_out.get(), rows, n, kChannels,
                   kKernel, kDilation, nullptr);
      };
      ple(kTokens, ple_snaps.get());
      const auto saved_ple = Download(&ple_snaps, saved * kPleHistory + kGuard);
      const auto full_ple = Download(&ple_current, kPleHistory);
      const auto full_ple_out = Download(&ple_out, kQkvCount);
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_ple[saved * kPleHistory + i] != kSentinel)
          throw std::runtime_error("PLE wrote an unused final snapshot");
      }
      for (std::uint32_t keep = 1; keep <= kTokens; ++keep) {
        ple(keep, nullptr);
        const auto expected = Download(&ple_current, kPleHistory);
        const float* actual =
            keep == kTokens ? full_ple.data()
                            : saved_ple.data() + (saved - keep) * kPleHistory;
        if (std::memcmp(expected.data(), actual, kPleHistory * sizeof(float)))
          throw std::runtime_error("PLE rollback prefix changed history");
      }
      const auto plain_ple_out = Download(&ple_out, kQkvCount);
      if (std::memcmp(full_ple_out.data(), plain_ple_out.data(),
                      kQkvCount * sizeof(float)))
        throw std::runtime_error("PLE snapshots changed the full forward");
    }
    for (float v : outs[1]) {
      if (!std::isfinite(v)) {
        std::cerr << "row-split output is not finite\n";
        return 1;
      }
    }
    {
      // Double-precision recurrence over the conv output: the raw rows and
      // the final state of both routes against it.
      std::vector<float> raw_ref(kRaw);
      std::vector<float> state_ref(kStateCount);
      std::vector<double> S(static_cast<std::size_t>(kDim) * kDim);
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        const std::uint32_t kh = h % kKHeads;
        for (std::size_t i = 0; i < S.size(); ++i) {
          S[i] = state[h * S.size() + i];
        }
        for (std::uint32_t t = 0; t < kTokens; ++t) {
          const float* row = conv_out.data() + t * kChannels;
          const float* q = row + kh * kDim;
          const float* k = row + (kKHeads + kh) * kDim;
          const float* v = row + 2 * kKHeads * kDim + h * kDim;
          double qs = 0.0;
          double ks = 0.0;
          for (std::uint32_t i = 0; i < kDim; ++i) {
            qs += static_cast<double>(q[i]) * q[i];
            ks += static_cast<double>(k[i]) * k[i];
          }
          const double q_scale = 1.0 / std::sqrt(qs + kEps) / std::sqrt(128.0);
          const double inv_k = 1.0 / std::sqrt(ks + kEps);
          const double alpha = alpha_beta[t * 2 * kVHeads + h];
          const double beta_raw = alpha_beta[t * 2 * kVHeads + kVHeads + h];
          const double x = alpha + dt[h];
          const double softplus =
              std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
          const double g = std::exp(a[h] * softplus);
          const double beta = 1.0 / (1.0 + std::exp(-beta_raw));
          for (std::uint32_t r = 0; r < kDim; ++r) {
            double u = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] *= g;
              u += S[r * kDim + c] * k[c] * inv_k;
            }
            const double delta = (v[r] - u) * beta;
            double o = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] += delta * k[c] * inv_k;
              o += S[r * kDim + c] * q[c] * q_scale;
            }
            raw_ref[(t * kVHeads + h) * kDim + r] = static_cast<float>(o);
          }
        }
        for (std::size_t i = 0; i < S.size(); ++i) {
          state_ref[h * S.size() + i] = static_cast<float>(S[i]);
        }
      }
      // Per (token, head) row and per-head state: worst error over that
      // row's / head's own RMS (heads decay at very different rates).
      double worst_row[2] = {0.0, 0.0};
      double worst_head[2] = {0.0, 0.0};
      for (int route = 0; route < 2; ++route) {
        for (std::uint32_t tt = 0; tt < kTokens; ++tt) {
          for (std::uint32_t h = 0; h < kVHeads; ++h) {
            double ss = 0.0;
            double worst = 0.0;
            for (std::uint32_t v = 0; v < kDim; ++v) {
              const std::size_t idx = (tt * kVHeads + h) * kDim + v;
              ss += static_cast<double>(raw_ref[idx]) * raw_ref[idx];
              worst = std::max(
                  worst, OrInf(std::abs(static_cast<double>(raw_ref[idx]) -
                                        raws[route][idx])));
            }
            worst_row[route] = std::max(
                worst_row[route], OrInf(worst / std::sqrt(ss / kDim + 1e-30)));
          }
        }
        for (std::uint32_t h = 0; h < kVHeads; ++h) {
          double ss = 0.0;
          double worst = 0.0;
          for (std::uint32_t i = 0; i < kDim * kDim; ++i) {
            const std::size_t idx = h * kDim * kDim + i;
            ss += static_cast<double>(state_ref[idx]) * state_ref[idx];
            worst = std::max(
                worst, OrInf(std::abs(static_cast<double>(state_ref[idx]) -
                                      states[route][idx])));
          }
          worst_head[route] =
              std::max(worst_head[route],
                       OrInf(worst / std::sqrt(ss / (kDim * kDim) + 1e-30)));
        }
      }
      std::cout << "  per row / head over own RMS: raw route0 " << worst_row[0]
                << " route1 " << worst_row[1] << "; state route0 "
                << worst_head[0] << " route1 " << worst_head[1] << '\n';
      // Both routes accumulate in F32: F64 agreement to accumulation order.
      if (std::max(std::max(worst_row[0], worst_row[1]),
                   std::max(worst_head[0], worst_head[1])) > 1e-3) {
        return 1;
      }
    }
    const double worst_out = WorstRelative(outs[0], outs[1]);
    const double worst_state = WorstRelative(states[0], states[1]);
    std::cout << "GDN row-split worst relative error: output " << worst_out
              << ", state " << worst_state << "; over RMS: output "
              << WorstOverRms(outs[0], outs[1]) << ", state "
              << WorstOverRms(states[0], states[1]) << '\n';
    if (worst_out > 1e-3 || worst_state > 1e-3) {
      return 1;
    }
    return 0;
  }
}

}  // namespace

static void CheckQ4Short82() {
  constexpr unsigned heads = 32, keys = 16, d = 128, channels = 8192;
  constexpr unsigned history = 3 * channels, state_size = heads * d * d;
  constexpr unsigned record = q::GdnRollbackRowFloats(0, keys, heads, d);
  constexpr unsigned guard = 32;
  hipStream_t st{};
  hipEvent_t begin, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&begin), "begin");
  CheckHip(hipEventCreate(&end), "end");
  for (unsigned id = 1; id <= 9; ++id) {
    // Case 9 has no rollback rows, so both switches must fall back.
    const unsigned n = id == 9 ? 4 : id;
    const unsigned stride = n % 2 ? channels : 12288;
    const unsigned zstride = n % 2 ? 4096 : stride;
    const bool spec = id > 1 && id <= 8;
    std::string name = "short82-" + std::to_string(id) + ".bin";
    std::FILE* f = std::fopen(name.c_str(), "wb");
    if (!f)
      throw std::runtime_error(name);
    HipBuffer<float> qkv(n * stride), z(n * zstride), ab(n * 2 * heads);
    HipBuffer<float> conv_w(channels * 4), a(heads), dt(heads), norm(d);
    HipBuffer<float> conv(history + guard), scratch((n + 4) * channels);
    HipBuffer<float> qn(n * keys * d + guard), kn(n * keys * d + guard);
    HipBuffer<float> raw(n * heads * d + guard), out(n * heads * d + guard);
    HipBuffer<float> state(state_size + guard), next(state_size + guard);
    HipBuffer<float> ss(n * (record + guard)), cs(n * (history + guard));
    Upload(&qkv, MakeValues(n * stride, 821, .42f));
    Upload(&z, MakeValues(n * zstride, 822, 1.7f));
    Upload(&ab, MakeValues(n * 2 * heads, 823, .75f));
    Upload(&conv_w, MakeValues(4 * channels, 824, .8f));
    Upload(&a, MakeValues(heads, 825, .15f, -.2f));
    Upload(&dt, MakeValues(heads, 826, .6f));
    Upload(&norm, MakeValues(d, 827, .15f, 1.f));
    const auto initial_history = MakeValues(history, 828, .3f);
    const auto initial_state = MakeValues(state_size, 829, .1f);
    q::RollbackRows states{}, convs{};
    if (spec) {
      for (unsigned t = 0; t < n; ++t) {
        states.rows[t] = ss.get() + (n - 1 - t) * (record + guard);
        convs.rows[t] = cs.get() + (n - 1 - t) * (history + guard);
      }
    }
    auto reset = [&]() {
      for (auto* buf :
           {&state, &next, &conv, &qn, &kn, &raw, &out, &ss, &cs, &scratch})
        CheckHip(hipMemsetAsync(buf->get(), 255, buf->bytes(), st), "poison");
      CheckHip(hipMemcpyAsync(state.get(), initial_state.data(), state_size * 4,
                              hipMemcpyHostToDevice, st),
               "seed state");
      CheckHip(hipMemcpyAsync(conv.get(), initial_history.data(), history * 4,
                              hipMemcpyHostToDevice, st),
               "seed history");
    };
    auto run = [&]() {
      q::GatedDeltaNet(
          qkv.get(), stride, z.get(), zstride, ab.get(), conv_w.get(), a.get(),
          dt.get(), norm.get(), conv.get(), scratch.get(), qn.get(), kn.get(),
          raw.get(), state.get(), out.get(), nullptr, states, convs, n, keys,
          heads, d, 4, false, false, kEps, st, nullptr, {}, 0, nullptr, {},
          nullptr, nullptr, spec ? next.get() : nullptr);
      CheckHip(hipGetLastError(), "SHORT82 launch");
    };
    auto save = [&](const float* src, unsigned count, unsigned pad = 32,
                    bool untouched = false) {
      std::vector<std::uint32_t> v(count + pad);
      CheckHip(hipMemcpy(v.data(), src, v.size() * 4, hipMemcpyDeviceToHost),
               "save");
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (untouched || i >= count) {
          if (v[i] != 0xffffffffu)
            throw std::runtime_error("SHORT82 guard");
        } else if ((v[i] & 0x7f800000u) == 0x7f800000u) {
          throw std::runtime_error("SHORT82 missing/nonfinite output");
        }
      }
      if (!untouched && std::fwrite(v.data(), 4, count, f) != count)
        throw std::runtime_error("SHORT82 write");
    };
    auto snapshot = [&]() {
      CheckHip(hipStreamSynchronize(st), "snapshot");
      if (spec) {
        auto old = Download(&state, state_size + guard);
        if (std::memcmp(old.data(), initial_state.data(), state_size * 4))
          throw std::runtime_error("SHORT82 source state");
        save(state.get() + state_size, 0, guard, true);
      }
      save(qn.get(), n * keys * d);
      save(kn.get(), n * keys * d);
      for (unsigned t = 0; t < n; ++t)
        save(scratch.get() + t * channels + 2 * keys * d, heads * d, 0);
      save(conv.get(), history);
      save(spec ? next.get() : state.get(), state_size);
      save(raw.get(), n * heads * d);
      save(out.get(), n * heads * d);
      if (spec) {
        for (unsigned t = 0; t < n; ++t) {
          save(states.rows[t], record, guard, t + 1 == n);
          save(convs.rows[t], history, guard, t + 1 == n);
        }
      }
    };
    reset();
    run();
    snapshot();
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CheckHip(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal),
             "capture");
    run();
    CheckHip(hipStreamEndCapture(st, &graph), "end capture");
    std::size_t nodes = 0;
    CheckHip(hipGraphGetNodes(graph, nullptr, &nodes), "node count");
    CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
             "instantiate");
    reset();
    CheckHip(hipGraphLaunch(exec, st), "warm");
    snapshot();
    if (std::fclose(f))
      throw std::runtime_error("SHORT82 close");
    float times[9];
    for (auto& ms : times) {
      reset();
      CheckHip(hipEventRecord(begin, st), "begin event");
      for (int rep = 0; rep < 25; ++rep)
        CheckHip(hipGraphLaunch(exec, st), "timed");
      CheckHip(hipEventRecord(end, st), "end event");
      CheckHip(hipEventSynchronize(end), "timing");
      CheckHip(hipEventElapsedTime(&ms, begin, end), "elapsed");
    }
    std::sort(times, times + 9);
    std::printf("SHORT82 case=%u n=%u nodes=%zu guards=ok median_us=%.3f\n", id,
                n, nodes, times[4] * 40.f);
    CheckHip(hipGraphExecDestroy(exec), "free graph exec");
    CheckHip(hipGraphDestroy(graph), "free graph");
  }
  CheckHip(hipEventDestroy(begin), "free begin");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
}

static void CheckQ4Gdn76() {
  std::FILE* f = std::fopen("gdn76.bin", "wb");
  if (!f)
    throw std::runtime_error("open gdn76.bin");
  constexpr unsigned heads = 32, keys = 16, d = 128, channels = 8192;
  constexpr unsigned history = 3 * channels, state_size = heads * d * d;
  constexpr unsigned guard = 32;
  hipStream_t st{};
  hipEvent_t begin, end;
  CheckHip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
  CheckHip(hipEventCreate(&begin), "begin");
  CheckHip(hipEventCreate(&end), "end");
  for (unsigned n : {128u, 131u, 2048u}) {
    const bool packed = (n % 16) == 0;
    const bool convolved = n == 2048;
    const unsigned rows = n * heads * d;
    const unsigned zstride = convolved ? 12288 : 4096;
    HipBuffer<float> qkv(n * channels), z(n * zstride), ab(n * 2 * heads);
    HipBuffer<float> conv_w(channels * 4), a(heads), dt(heads), norm(d);
    HipBuffer<float> conv(history + guard), scratch((n + 4) * channels);
    HipBuffer<float> qn(n * keys * d), kn(n * keys * d);
    HipBuffer<float> raw(rows + guard), state(state_size + guard);
    HipBuffer<float> c0(history + guard), c1(history + guard);
    HipBuffer<float> s0(state_size + guard), s1(state_size + guard);
    HipBuffer<float> out(rows + guard);
    HipBuffer<std::uint8_t> q8(q::Q8TiledBytes(n, 4096) + guard * 4);
    Upload(&qkv, MakeValues(n * channels, 761, .42f));
    Upload(&z, MakeValues(n * zstride, 762, 1.7f));
    Upload(&ab, MakeValues(n * 2 * heads, 763, .75f));
    Upload(&conv_w, MakeValues(4 * channels, 764, .8f));
    Upload(&a, MakeValues(heads, 765, .15f, -.2f));
    Upload(&dt, MakeValues(heads, 766, .6f));
    Upload(&norm, MakeValues(d, 767, .15f, 1.f));
    Upload(&scratch, MakeValues((n + 4) * channels, 768, .2f));
    const auto initial_history = MakeValues(history, 769, .3f);
    const auto initial_state = MakeValues(state_size, 770, .1f);
    auto reset = [&]() {
      for (auto* buffer : {&state, &conv, &raw, &out, &s0, &s1, &c0, &c1})
        CheckHip(hipMemsetAsync(buffer->get(), 255, buffer->bytes(), st),
                 "poison");
      CheckHip(hipMemsetAsync(q8.get(), 255, q8.bytes(), st), "Q8 guard");
      CheckHip(hipMemcpyAsync(state.get(), initial_state.data(), state_size * 4,
                              hipMemcpyHostToDevice, st),
               "seed state");
      CheckHip(hipMemcpyAsync(conv.get(), initial_history.data(), history * 4,
                              hipMemcpyHostToDevice, st),
               "seed history");
    };
    auto run = [&]() {
      const auto cp0 = convolved ? q::GdnCheckpoint{}
                                 : q::GdnCheckpoint{s0.get(), c0.get(), n - 2};
      const auto cp1 = convolved ? q::GdnCheckpoint{}
                                 : q::GdnCheckpoint{s1.get(), c1.get(), 5};
      q::GatedDeltaNet(qkv.get(), channels, z.get(), zstride, ab.get(),
                       conv_w.get(), a.get(), dt.get(), norm.get(), conv.get(),
                       scratch.get(), qn.get(), kn.get(), raw.get(),
                       state.get(), out.get(), packed ? q8.get() : nullptr, {},
                       {}, n, keys, heads, d, 4, true, convolved, kEps, st,
                       nullptr, cp0, 0, nullptr, cp1);
      CheckHip(hipGetLastError(), "GDN76 launch");
    };
    auto save = [&](const void* src, std::size_t bytes, bool floats) {
      std::vector<std::uint32_t> v(bytes / 4);
      CheckHip(hipMemcpy(v.data(), src, bytes, hipMemcpyDeviceToHost),
               "download");
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (i + guard >= v.size()) {
          if (v[i] != 0xffffffffu)
            throw std::runtime_error("GDN76 guard");
        } else if (floats && (v[i] & 0x7f800000u) == 0x7f800000u) {
          throw std::runtime_error("GDN76 missing or nonfinite output");
        } else if (!floats && i % 144 >= 128 &&
                   (v[i] & 0x7f800000u) == 0x7f800000u) {
          throw std::runtime_error("GDN76 missing or nonfinite Q8 scale");
        }
      }
      if (std::fwrite(v.data(), 1, bytes, f) != bytes)
        throw std::runtime_error("write gdn76.bin");
    };
    auto snapshot = [&]() {
      CheckHip(hipStreamSynchronize(st), "snapshot");
      for (auto* buffer : {&state, &conv, &raw})
        save(buffer->get(), buffer->bytes(), true);
      if (!convolved)
        for (auto* buffer : {&s0, &s1, &c0, &c1})
          save(buffer->get(), buffer->bytes(), true);
      if (packed)
        save(q8.get(), q8.bytes(), false);
      else
        save(out.get(), out.bytes(), true);
    };
    reset();
    run();
    snapshot();
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CheckHip(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal),
             "capture");
    run();
    CheckHip(hipStreamEndCapture(st, &graph), "end capture");
    std::size_t nodes = 0;
    CheckHip(hipGraphGetNodes(graph, nullptr, &nodes), "node count");
    CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
             "instantiate");
    reset();
    CheckHip(hipGraphLaunch(exec, st), "warm");
    snapshot();
    float times[7];
    for (auto& ms : times) {
      CheckHip(hipEventRecord(begin, st), "begin event");
      for (int rep = 0; rep < 5; ++rep)
        CheckHip(hipGraphLaunch(exec, st), "timed");
      CheckHip(hipEventRecord(end, st), "end event");
      CheckHip(hipEventSynchronize(end), "timing");
      CheckHip(hipEventElapsedTime(&ms, begin, end), "elapsed");
    }
    std::sort(times, times + 7);
    std::printf("GDN76 n=%u nodes=%zu guards=ok median_us=%.3f\n", n, nodes,
                times[3] * 200.f);
    CheckHip(hipGraphExecDestroy(exec), "free graph exec");
    CheckHip(hipGraphDestroy(graph), "free graph");
  }
  CheckHip(hipEventDestroy(begin), "free begin");
  CheckHip(hipEventDestroy(end), "free end");
  CheckHip(hipStreamDestroy(st), "free stream");
  if (std::fclose(f))
    throw std::runtime_error("close gdn76.bin");
}

int main() {
  try {
    if (std::getenv("SUPERROC_TEST_Q4REPLAY79")) {
      for (unsigned n = 2; n <= 8; ++n)
        if (RunCase<32>(n))
          return 1;
      return RunCase<32>(8, true);
    }
    if (std::getenv("SUPERROC_TEST_Q4SHORT82")) {
      CheckQ4Short82();
      return 0;
    }
    if (std::getenv("SUPERROC_TEST_Q4GDN76")) {
      CheckQ4Gdn76();
      return 0;
    }
    // Short batches cover every rollback prefix and the no-snapshot case;
    // 128 rows is the widest copy verify.
    // Longer batches exercise full and ragged recurrence windows.
    for (std::uint32_t n : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 37u, 99u, 128u}) {
      std::cout << "n=" << n << '\n';
      if (RunCase(n) != 0) {
        return 1;
      }
    }
    if (RunCase(1, true) != 0 || RunCase(8, true) != 0)
      return 1;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
