// Single-token fused delta-rule timing tool: event-timed averages over 32
// layers for the fused two-launch path against the four separate launchers
// it replaces. Buffers are the model's real shapes; contents are arbitrary.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/decode.hpp"
#include "src/models/nemochonk/kernels/rocm/gdp.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"

namespace rocm = superroc::models::nemochonk::rocm;

namespace {

constexpr int kLayers = 32;
constexpr std::size_t kStatePerLayer = static_cast<std::size_t>(rocm::kGdpHeads) *
                                       rocm::kGdpKeyDim * rocm::kGdpValueDim;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template <typename T>
class HipBuffer {
 public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

 private:
  T* data_{nullptr};
  std::size_t count_{0};
};

HipBuffer<float> x(rocm::kGdpChannels);
HipBuffer<float> weight(static_cast<std::size_t>(rocm::kGdpChannels) *
                        rocm::kGdpConvTaps);
HipBuffer<float> conv_state(static_cast<std::size_t>(kLayers) *
                            rocm::kGdpConvStateRows * rocm::kGdpChannels);
HipBuffer<float> mixed(rocm::kGdpChannels);
HipBuffer<float> conved(rocm::kGdpChannels);
HipBuffer<float> beta_in(rocm::kGdpBetaWidth);
HipBuffer<float> alpha_in(rocm::kGdpHeads);
HipBuffer<float> dt_b(rocm::kGdpHeads);
HipBuffer<float> ssm_a(rocm::kGdpHeads);
HipBuffer<float> beta(rocm::kGdpBetaWidth);
HipBuffer<float> g(rocm::kGdpHeads);
HipBuffer<float> state(static_cast<std::size_t>(kLayers) * kStatePerLayer);
HipBuffer<float> o(rocm::kGdpHeads * rocm::kGdpValueDim);
HipBuffer<float> gate(rocm::kGdpGateWidth);
HipBuffer<float> norm_w(rocm::kGdpGateWidth);
HipBuffer<float> epi(rocm::kGdpGateWidth);

void RunFused(int layer) {
  float* conv = conv_state.get() + static_cast<std::size_t>(layer) *
                                       rocm::kGdpConvStateRows *
                                       rocm::kGdpChannels;
  float* layer_state =
      state.get() + static_cast<std::size_t>(layer) * kStatePerLayer;
  rocm::GdpFrontFused(x.get(), weight.get(), conv, mixed.get(), beta_in.get(),
                      alpha_in.get(), dt_b.get(), ssm_a.get(), beta.get(),
                      g.get(), nullptr);
  rocm::GdpRecurrentEpilogue(mixed.get(), beta.get(), g.get(), layer_state,
                             gate.get(), norm_w.get(), epi.get(), nullptr);
}

void RunSeparate(int layer) {
  float* conv = conv_state.get() + static_cast<std::size_t>(layer) *
                                       rocm::kGdpConvStateRows *
                                       rocm::kGdpChannels;
  float* layer_state =
      state.get() + static_cast<std::size_t>(layer) * kStatePerLayer;
  rocm::GdpConvSiluLauncher(mixed.get(), weight.get(), conv, conved.get(),
                            conv, 1, nullptr);
  rocm::GdpPrepLauncher(conved.get(), beta_in.get(), alpha_in.get(),
                        dt_b.get(), ssm_a.get(), beta.get(), g.get(), 1,
                        nullptr);
  rocm::GdpRecurrentLauncher(conved.get(), beta.get(), g.get(), layer_state,
                             o.get(), 1, nullptr);
  rocm::GdpEpilogueLauncher(o.get(), gate.get(), norm_w.get(), epi.get(), 1,
                            nullptr);
}

double TimeSteps(bool fused, int repeats) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  auto run = [&]() {
    for (int layer = 0; layer < kLayers; ++layer) {
      if (fused) {
        RunFused(layer);
      } else {
        RunSeparate(layer);
      }
    }
  };
  for (int i = 0; i < 10; ++i) {
    run();
  }
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  CheckHip(hipEventRecord(start), "event record start");
  for (int i = 0; i < repeats; ++i) {
    run();
  }
  CheckHip(hipEventRecord(stop), "event record stop");
  CheckHip(hipEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
  CheckHip(hipEventDestroy(start), "event destroy");
  CheckHip(hipEventDestroy(stop), "event destroy");
  return static_cast<double>(ms) * 1000.0 / static_cast<double>(repeats);
}

double TimeRouter(const float* sc, const float* gate, const __half* gate16,
                  const float* bias, std::int32_t* ids, float* weights,
                  int mode, int repeats) {
  // mode 0: generic F32 router; mode 1: decode router exact F32 pass;
  // mode 2: decode router with the half gate copy.
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  auto run = [&]() {
    if (mode == 0) {
      if (!rocm::MoeRouter(sc, gate, bias, ids, weights, 1, nullptr)) {
        throw std::runtime_error("MoeRouter launch failed");
      }
    } else if (!rocm::MoeRouterDecode(sc, gate, mode == 2 ? gate16 : nullptr,
                                      bias, ids, weights, nullptr)) {
      throw std::runtime_error("MoeRouterDecode launch failed");
    }
  };
  for (int i = 0; i < 10; ++i) {
    run();
  }
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  CheckHip(hipEventRecord(start), "event record start");
  for (int i = 0; i < repeats; ++i) {
    run();
  }
  CheckHip(hipEventRecord(stop), "event record stop");
  CheckHip(hipEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
  CheckHip(hipEventDestroy(start), "event destroy");
  CheckHip(hipEventDestroy(stop), "event destroy");
  return static_cast<double>(ms) * 1000.0 / static_cast<double>(repeats);
}

}  // namespace

int main() {
  try {
    int devices = 0;
    CheckHip(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices <= 0) {
      std::printf("SKIP: no HIP device\n");
      return 77;
    }
    const int repeats = 200;
    const double separate = TimeSteps(false, repeats);
    const double fused = TimeSteps(true, repeats);
    std::printf(
        "decode 32 layers T=1: separate %.2f us fused %.2f us saved %.2f us\n",
        separate, fused, separate - fused);
    HipBuffer<float> r_sc(rocm::kMoeRouterIn);
    HipBuffer<float> r_gate(static_cast<std::size_t>(rocm::kMoeExperts) *
                            rocm::kMoeRouterIn);
    HipBuffer<float> r_bias(rocm::kMoeExperts);
    std::vector<float> h_sc(rocm::kMoeRouterIn);
    std::vector<float> h_gate(static_cast<std::size_t>(rocm::kMoeExperts) *
                              rocm::kMoeRouterIn);
    std::vector<float> h_bias(rocm::kMoeExperts);
    std::mt19937 rng(0x5EED1234u);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (auto& v : h_sc) v = static_cast<float>(normal(rng));
    for (auto& v : h_gate) v = static_cast<float>(normal(rng) * 0.0277);
    for (auto& v : h_bias) v = static_cast<float>(normal(rng) * 0.02);
    CheckHip(hipMemcpy(r_sc.get(), h_sc.data(), r_sc.bytes(),
                       hipMemcpyHostToDevice),
             "upload router sc");
    CheckHip(hipMemcpy(r_gate.get(), h_gate.data(), r_gate.bytes(),
                       hipMemcpyHostToDevice),
             "upload router gate");
    CheckHip(hipMemcpy(r_bias.get(), h_bias.data(), r_bias.bytes(),
                       hipMemcpyHostToDevice),
             "upload router bias");
    HipBuffer<__half> r_gate16(h_gate.size());
    if (!rocm::RouterToFp16(r_gate.get(), r_gate16.get(), h_gate.size(),
                            nullptr)) {
      throw std::runtime_error("RouterToFp16 launch failed");
    }
    CheckHip(hipDeviceSynchronize(), "sync router fp16");
    HipBuffer<std::int32_t> r_ids(rocm::kMoeTopK);
    HipBuffer<float> r_w(rocm::kMoeTopK);
    const double r_generic = TimeRouter(
        r_sc.get(), r_gate.get(), r_gate16.get(), r_bias.get(), r_ids.get(),
        r_w.get(), 0, repeats);
    const double r_decode = TimeRouter(
        r_sc.get(), r_gate.get(), r_gate16.get(), r_bias.get(), r_ids.get(),
        r_w.get(), 1, repeats);
    const double r_fp16 = TimeRouter(
        r_sc.get(), r_gate.get(), r_gate16.get(), r_bias.get(), r_ids.get(),
        r_w.get(), 2, repeats);
    std::printf(
        "router 512x3072 T=1: generic %.2f us decode %.2f us decode-fp16 "
        "%.2f us saved %.2f us\n",
        r_generic, r_decode, r_fp16, r_generic - r_fp16);
    return 0;
  } catch (const std::exception& error) {
    std::printf("FAIL decode bench: %s\n", error.what());
    return 1;
  }
}
