// GDP layer speed tool: one decode step (T = 1) for all 32 layers' worth of
// the launchers, and one layer at T = 512 / 2048 / 8192 for prefill, with
// the per-token and the chunked recurrences side by side plus a per-launcher
// breakdown (fused front end, chunk, sequential, epilogue). Event timed; the
// buffers are the model's real shapes. Values are never printed, only
// microsecond averages and the device properties the occupancy question
// turns on, so the contents can be arbitrary.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk/kernels/rocm/gdp.hpp"

namespace rocm = superroc::models::nemochonk::rocm;

namespace {

constexpr int kLayers = 32;
constexpr int kMaxTokens = 8192;
constexpr std::size_t kStatePerLayer = static_cast<std::size_t>(rocm::kGdpHeads) *
                                       rocm::kGdpKeyDim * rocm::kGdpValueDim;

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

HipBuffer<float> x(static_cast<std::size_t>(kMaxTokens) * rocm::kGdpChannels);
HipBuffer<float> weight(static_cast<std::size_t>(rocm::kGdpChannels) *
                        rocm::kGdpConvTaps);
HipBuffer<float> conv_state(static_cast<std::size_t>(kLayers) *
                            rocm::kGdpConvStateRows * rocm::kGdpChannels);
HipBuffer<char> packed(rocm::GdpPackedBytes(kMaxTokens));
HipBuffer<float> beta_in(static_cast<std::size_t>(kMaxTokens) *
                         rocm::kGdpBetaWidth);
HipBuffer<float> alpha_in(static_cast<std::size_t>(kMaxTokens) *
                          rocm::kGdpHeads);
HipBuffer<float> dt_b(rocm::kGdpHeads);
HipBuffer<float> ssm_a(rocm::kGdpHeads);
HipBuffer<float> beta(static_cast<std::size_t>(kMaxTokens) *
                      rocm::kGdpBetaWidth);
HipBuffer<float> g(static_cast<std::size_t>(kMaxTokens) * rocm::kGdpHeads);
HipBuffer<float> state(static_cast<std::size_t>(kLayers) * kStatePerLayer);
HipBuffer<float> o(static_cast<std::size_t>(kMaxTokens) * rocm::kGdpHeads *
                   rocm::kGdpValueDim);
HipBuffer<float> gate(static_cast<std::size_t>(kMaxTokens) *
                      rocm::kGdpGateWidth);
HipBuffer<float> norm_w(rocm::kGdpGateWidth);
HipBuffer<float> epi(static_cast<std::size_t>(kMaxTokens) *
                     rocm::kGdpGateWidth);

__half* Packed() { return reinterpret_cast<__half*>(packed.get()); }

enum class Mode { kSequential, kChunked };

// The three launchers for one layer over `count` tokens.
void RunLayer(int layer, int count, hipStream_t stream, Mode mode) {
  float* conv =
      conv_state.get() +
      static_cast<std::size_t>(layer) * rocm::kGdpConvStateRows *
          rocm::kGdpChannels;
  float* layer_state =
      state.get() + static_cast<std::size_t>(layer) * kStatePerLayer;
  rocm::GdpConvPrepLauncher(x.get(), weight.get(), conv, beta_in.get(),
                            alpha_in.get(), dt_b.get(), ssm_a.get(), Packed(),
                            conv, beta.get(), g.get(), count, stream);
  if (mode == Mode::kChunked) {
    // Fused epilogue; the pre-epilogue rows are not written.
    rocm::GdpChunkPrefillLauncher(Packed(), beta.get(), g.get(), gate.get(),
                                  norm_w.get(), layer_state, nullptr,
                                  epi.get(), count, stream);
  } else {
    rocm::GdpRecurrentLauncher(Packed(), beta.get(), g.get(), layer_state,
                               o.get(), count, stream);
    rocm::GdpEpilogueLauncher(o.get(), gate.get(), norm_w.get(), epi.get(),
                              count, stream);
  }
}

double TimeDecodeStep(int repeats) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  // Warm-up.
  for (int layer = 0; layer < kLayers; ++layer) {
    RunLayer(layer, 1, nullptr, Mode::kSequential);
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  CheckHip(hipEventRecord(start), "hipEventRecord");
  for (int repeat = 0; repeat < repeats; ++repeat) {
    for (int layer = 0; layer < kLayers; ++layer) {
      RunLayer(layer, 1, nullptr, Mode::kSequential);
    }
  }
  CheckHip(hipEventRecord(stop), "hipEventRecord");
  CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
  float milliseconds = 0.0f;
  CheckHip(hipEventElapsedTime(&milliseconds, start, stop),
           "hipEventElapsedTime");
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(stop), "hipEventDestroy");
  return static_cast<double>(milliseconds) * 1000.0 / repeats;
}

double TimePrefillLayer(int count, int repeats, Mode mode) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  RunLayer(0, count, nullptr, mode);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  CheckHip(hipEventRecord(start), "hipEventRecord");
  for (int repeat = 0; repeat < repeats; ++repeat) {
    RunLayer(0, count, nullptr, mode);
  }
  CheckHip(hipEventRecord(stop), "hipEventRecord");
  CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
  float milliseconds = 0.0f;
  CheckHip(hipEventElapsedTime(&milliseconds, start, stop),
           "hipEventElapsedTime");
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(stop), "hipEventDestroy");
  return static_cast<double>(milliseconds) * 1000.0 / repeats;
}

// Times a single launcher caught in a lambda over `repeats` launches.
template<typename F>
double TimeOne(int repeats, F&& fn) {
  fn();
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  CheckHip(hipEventRecord(start), "hipEventRecord");
  for (int repeat = 0; repeat < repeats; ++repeat) {
    fn();
  }
  CheckHip(hipEventRecord(stop), "hipEventRecord");
  CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
  float milliseconds = 0.0f;
  CheckHip(hipEventElapsedTime(&milliseconds, start, stop),
           "hipEventElapsedTime");
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(stop), "hipEventDestroy");
  return static_cast<double>(milliseconds) * 1000.0 / repeats;
}

// Per-launcher split of one layer at `count` tokens, layer 0.
void PrintBreakdown(int count, int repeats) {
  float* conv = conv_state.get();
  const double t_prep = TimeOne(repeats, [&] {
    rocm::GdpConvPrepLauncher(x.get(), weight.get(), conv, beta_in.get(),
                              alpha_in.get(), dt_b.get(), ssm_a.get(), Packed(),
                              conv, beta.get(), g.get(), count, nullptr);
  });
  const double t_chunk = TimeOne(repeats, [&] {
    rocm::GdpChunkPrefillLauncher(Packed(), beta.get(), g.get(), gate.get(),
                                  norm_w.get(), state.get(), nullptr,
                                  epi.get(), count, nullptr);
  });
  const double t_seq = TimeOne(repeats, [&] {
    rocm::GdpRecurrentLauncher(Packed(), beta.get(), g.get(), state.get(),
                               o.get(), count, nullptr);
  });
  const double t_epi = TimeOne(repeats, [&] {
    rocm::GdpEpilogueLauncher(o.get(), gate.get(), norm_w.get(), epi.get(),
                              count, nullptr);
  });
  const double sum = t_prep + t_chunk;
  std::printf(
      "break T=%d: convprep %.2f chunk+epi %.2f seq %.2f epi-alone %.2f "
      "sum(chunk) %.2f us per layer\n",
      count, t_prep, t_chunk, t_seq, t_epi, sum);
}

}  // namespace

int main() {
  try {
    int cus = 0;
    int lds_per_cu = 0;
    CheckHip(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount,
                                   0),
             "hipDeviceGetAttribute CUs");
    CheckHip(hipDeviceGetAttribute(&lds_per_cu,
                                   hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
                                   0),
             "hipDeviceGetAttribute LDS");
    std::printf("device: %d CUs, %d B LDS per CU\n", cus, lds_per_cu);
    PrintBreakdown(512, 10);
    PrintBreakdown(2048, 5);
    PrintBreakdown(8192, 3);

    const double decode_step = TimeDecodeStep(100);
    const double prefill_512 = TimePrefillLayer(512, 20, Mode::kSequential);
    const double prefill_2048 = TimePrefillLayer(2048, 10, Mode::kSequential);
    const double chunked_512 = TimePrefillLayer(512, 20, Mode::kChunked);
    const double chunked_2048 = TimePrefillLayer(2048, 10, Mode::kChunked);
    const double chunked_8192 = TimePrefillLayer(8192, 5, Mode::kChunked);
    std::printf("decode T=1: %.2f us per 32-layer step, %.3f us per layer\n",
                decode_step, decode_step / kLayers);
    std::printf("prefill T=512: sequential %.2f us per layer, chunked %.2f "
                "us per layer\n",
                prefill_512, chunked_512);
    std::printf("prefill T=2048: sequential %.2f us per layer, chunked %.2f "
                "us per layer\n",
                prefill_2048, chunked_2048);
    std::printf("prefill T=8192: chunked %.2f us per layer\n", chunked_8192);
    std::printf("decode %.2f us/layer; prefill512 %.2f/%.2f; "
                "prefill2048 %.2f/%.2f; prefill8192 %.2f us/layer "
                "(sequential/chunked)\n",
                decode_step / kLayers, prefill_512, chunked_512, prefill_2048,
                chunked_2048, chunked_8192);
    return 0;
  } catch (const std::exception& error) {
    std::printf("FAIL gdp bench: %s\n", error.what());
    return 1;
  }
}
