// Qwen3-TTS layer norm: one process, many launches on rows built so that a
// late read of the shared mean changes the output. The kernel reduces the
// row sum into a shared array, every thread reads slot 0 (the mean), then
// thread 0 stores its partial sum of squared deviations into slot 0. Every
// row alternates 1 and 3, so the mean is 2, the variance 1 and the exact
// output is -1 or +1 (weight 1, bias 0). Thread 0 owns columns 0, 256, 512
// and 768, all 1, so its partial is 4. A wave that read slot 0 after that
// store would use 4 / 1024 as the mean and write values near 1 and 3 (scaled
// by a different inverse deviation) instead of -1 and +1. Every launch is
// compared with the exact answer. Optional argument: the number of launches.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "src/models/qwen3_tts/hip/speech_decoder_ops.hpp"

namespace {

namespace qwen3_tts_hip = superroc::models::qwen3_tts::hip;

bool HipOk(hipError_t status, const char* what) {
  if (status == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << ": " << hipGetErrorString(status) << "\n";
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cout << "SKIP qwen3_tts_layer_norm_repeat_hip_test: no HIP device\n";
    return 77;
  }
  const int launches = argc > 1 ? std::atoi(argv[1]) : 200;
  if (launches <= 0) {
    std::cerr << "usage: " << argv[0] << " [launches]\n";
    return 1;
  }
  constexpr std::size_t kRows = 256;
  constexpr std::size_t kColumns = 1024;
  constexpr float kEpsilon = 1.0e-6F;
  const std::size_t count = kRows * kColumns;
  std::vector<float> input(count);
  for (std::size_t index = 0; index < count; ++index) {
    input[index] = index % 2 == 0 ? 1.0F : 3.0F;
  }
  const std::vector<float> weight(kColumns, 1.0F);
  const std::vector<float> bias(kColumns, 0.0F);
  const float deviation = 1.0F / std::sqrt(1.0F + kEpsilon);

  float* d_input = nullptr;
  float* d_weight = nullptr;
  float* d_bias = nullptr;
  float* d_output = nullptr;
  if (!HipOk(hipMalloc(&d_input, count * sizeof(float)), "malloc input") ||
      !HipOk(hipMalloc(&d_weight, kColumns * sizeof(float)), "malloc weight") ||
      !HipOk(hipMalloc(&d_bias, kColumns * sizeof(float)), "malloc bias") ||
      !HipOk(hipMalloc(&d_output, count * sizeof(float)), "malloc output") ||
      !HipOk(hipMemcpy(d_input, input.data(), count * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy input") ||
      !HipOk(hipMemcpy(d_weight, weight.data(), kColumns * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy weight") ||
      !HipOk(hipMemcpy(d_bias, bias.data(), kColumns * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bias")) {
    return 1;
  }
  std::vector<float> output(count);
  long wrong = 0;
  for (int launch = 0; launch < launches; ++launch) {
    qwen3_tts_hip::LaunchLayerNorm(d_input, d_weight, d_bias, d_output, kRows,
                                   kColumns, kEpsilon, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync") ||
        !HipOk(hipMemcpy(output.data(), d_output, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy output")) {
      return 1;
    }
    bool ok = true;
    for (std::size_t index = 0; index < count && ok; ++index) {
      const float want = index % 2 == 0 ? -deviation : deviation;
      ok = std::fabs(output[index] - want) <= 1.0e-4F;
    }
    wrong += ok ? 0 : 1;
  }
  (void)hipFree(d_input);
  (void)hipFree(d_weight);
  (void)hipFree(d_bias);
  (void)hipFree(d_output);
  std::cout << (wrong == 0 ? "PASS" : "FAIL")
            << " layer-norm-repeat launches=" << launches << " wrong=" << wrong
            << "\n";
  return wrong == 0 ? 0 : 1;
}
