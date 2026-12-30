#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/modules/ffn.hpp"
#include "src/models/qwen/modules/layer_view.hpp"
#include "src/models/qwen/modules/module_ctx.hpp"
#include "src/models/qwen/modules/norm.hpp"
#include "src/models/qwen/modules/quant_gemm.hpp"
#include "src/models/qwen/modules/residual.hpp"
#include "tests/models/qwen/hip/support/bfloat16.hpp"
#include "tests/models/qwen/hip/support/comparisons.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

void TestBatchedFusedProjectionsEquivalence() {
  constexpr std::size_t batch = 4;
  constexpr std::size_t hidden_size = 256;
  constexpr std::size_t qkv_size = 10240;
  constexpr std::size_t inner_size = 6144;
  constexpr std::size_t time_step_rank = 48;

  std::vector<float> h_x(batch * hidden_size, 0.5F);
  std::vector<float> h_qkv_w(qkv_size * hidden_size, 0.01F);
  std::vector<float> h_gate_w(inner_size * hidden_size, 0.02F);
  std::vector<float> h_alpha_w(time_step_rank * hidden_size, 0.03F);
  std::vector<float> h_beta_w(time_step_rank * hidden_size, 0.04F);

  float *d_x = nullptr, *d_qkv_w = nullptr, *d_gate_w = nullptr,
        *d_alpha_w = nullptr, *d_beta_w = nullptr;
  float *d_qkv_seq = nullptr, *d_qkv_batch = nullptr;
  float *d_gate_seq = nullptr, *d_gate_batch = nullptr;
  float *d_alpha_seq = nullptr, *d_alpha_batch = nullptr;
  float *d_beta_seq = nullptr, *d_beta_batch = nullptr;

  HIP_CHECK(hipMalloc(&d_x, batch * hidden_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_qkv_w, qkv_size * hidden_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate_w, inner_size * hidden_size * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_alpha_w, time_step_rank * hidden_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_beta_w, time_step_rank * hidden_size * sizeof(float)));

  HIP_CHECK(hipMalloc(&d_qkv_seq, batch * qkv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_qkv_batch, batch * qkv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate_seq, batch * inner_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate_batch, batch * inner_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_alpha_seq, batch * time_step_rank * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_alpha_batch, batch * time_step_rank * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_beta_seq, batch * time_step_rank * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_beta_batch, batch * time_step_rank * sizeof(float)));

  HIP_CHECK(hipMemcpy(d_x, h_x.data(), batch * hidden_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_qkv_w, h_qkv_w.data(),
                      qkv_size * hidden_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate_w, h_gate_w.data(),
                      inner_size * hidden_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_alpha_w, h_alpha_w.data(),
                      time_step_rank * hidden_size * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_beta_w, h_beta_w.data(),
                      time_step_rank * hidden_size * sizeof(float),
                      hipMemcpyHostToDevice));

  // Sequential
  for (std::size_t t = 0; t < batch; ++t) {
    superroc::hip::LaunchFusedSSMInputProjections(
        d_qkv_w, superroc::core::GgmlType::kF32, d_gate_w,
        superroc::core::GgmlType::kF32, d_alpha_w,
        superroc::core::GgmlType::kF32, d_beta_w,
        superroc::core::GgmlType::kF32, d_x + t * hidden_size,
        d_qkv_seq + t * qkv_size, d_gate_seq + t * inner_size,
        d_alpha_seq + t * time_step_rank, d_beta_seq + t * time_step_rank,
        hidden_size, qkv_size, inner_size, time_step_rank);
  }

  // Batched
  superroc::hip::LaunchBatchedFusedSSMInputProjections(
      d_qkv_w, false, d_gate_w, false, d_alpha_w, false, d_beta_w, false, d_x,
      d_qkv_batch, d_gate_batch, d_alpha_batch, d_beta_batch, batch,
      hidden_size, qkv_size, inner_size, time_step_rank);

  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> qkv_seq(batch * qkv_size);
  std::vector<float> qkv_batch(batch * qkv_size);
  std::vector<float> gate_seq(batch * inner_size);
  std::vector<float> gate_batch(batch * inner_size);
  std::vector<float> alpha_seq(batch * time_step_rank);
  std::vector<float> alpha_batch(batch * time_step_rank);
  std::vector<float> beta_seq(batch * time_step_rank);
  std::vector<float> beta_batch(batch * time_step_rank);
  HIP_CHECK(hipMemcpy(qkv_seq.data(), d_qkv_seq, qkv_seq.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(qkv_batch.data(), d_qkv_batch,
                      qkv_batch.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(gate_seq.data(), d_gate_seq,
                      gate_seq.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(gate_batch.data(), d_gate_batch,
                      gate_batch.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(alpha_seq.data(), d_alpha_seq,
                      alpha_seq.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(alpha_batch.data(), d_alpha_batch,
                      alpha_batch.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(beta_seq.data(), d_beta_seq,
                      beta_seq.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(beta_batch.data(), d_beta_batch,
                      beta_batch.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  superroc::test::ExpectSpanNear(qkv_seq, qkv_batch, 1e-4F,
                                 "batched SSM QKV projection mismatch");
  superroc::test::ExpectSpanNear(gate_seq, gate_batch, 1e-4F,
                                 "batched SSM gate projection mismatch");
  superroc::test::ExpectSpanNear(alpha_seq, alpha_batch, 1e-4F,
                                 "batched SSM alpha projection mismatch");
  superroc::test::ExpectSpanNear(beta_seq, beta_batch, 1e-4F,
                                 "batched SSM beta projection mismatch");

  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_qkv_w));
  HIP_CHECK(hipFree(d_gate_w));
  HIP_CHECK(hipFree(d_alpha_w));
  HIP_CHECK(hipFree(d_beta_w));
  HIP_CHECK(hipFree(d_qkv_seq));
  HIP_CHECK(hipFree(d_qkv_batch));
  HIP_CHECK(hipFree(d_gate_seq));
  HIP_CHECK(hipFree(d_gate_batch));
  HIP_CHECK(hipFree(d_alpha_seq));
  HIP_CHECK(hipFree(d_alpha_batch));
  HIP_CHECK(hipFree(d_beta_seq));
  HIP_CHECK(hipFree(d_beta_batch));
}

// Several rows must get the alpha and beta bits that each row gets when it is
// decoded alone (one launch for all four projections). The general F32 product
// adds in another order; the data has to show that, or the test says nothing.
void TestControlRowsMatchOneRow(std::size_t hidden_size) {
  using superroc::core::GgmlType;
  constexpr std::size_t kRows = 8;
  constexpr std::size_t kQkv = 64;
  constexpr std::size_t kGate = 32;
  constexpr std::size_t kControls = 32;
  std::uint32_t seed = 0x2545F491U;
  const auto random = [&seed](std::size_t count) {
    std::vector<float> values(count);
    for (float& value : values) {
      seed = (seed * 1664525U) + 1013904223U;
      value = (static_cast<float>(seed >> 8U) / 8388608.0F) - 1.0F;
    }
    return values;
  };
  const auto upload = [](const std::vector<float>& values) {
    float* device = nullptr;
    HIP_CHECK(hipMalloc(&device, values.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(device, values.data(), values.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    return device;
  };
  float* const x = upload(random(kRows * hidden_size));
  float* const qkv_w = upload(random(kQkv * hidden_size));
  float* const gate_w = upload(random(kGate * hidden_size));
  float* const control_w[2] = {upload(random(kControls * hidden_size)),
                               upload(random(kControls * hidden_size))};
  const std::vector<float> zeros(kRows * kQkv, 0.0F);
  float* const qkv = upload(zeros);
  float* const gate = upload(zeros);
  float* alone[2];
  float* together[2];
  float* general[2];
  for (int c = 0; c < 2; ++c) {
    alone[c] = upload(zeros);
    together[c] = upload(zeros);
    general[c] = upload(zeros);
  }
  for (std::size_t row = 0; row < kRows; ++row) {
    superroc::hip::LaunchFusedSSMInputProjections(
        qkv_w, GgmlType::kF32, gate_w, GgmlType::kF32, control_w[0],
        GgmlType::kF32, control_w[1], GgmlType::kF32, x + row * hidden_size,
        qkv + row * kQkv, gate + row * kGate, alone[0] + row * kControls,
        alone[1] + row * kControls, hidden_size, kQkv, kGate, kControls);
    for (int c = 0; c < 2; ++c) {
      superroc::hip::LaunchGEMV(
          control_w[c], GgmlType::kF32, x + row * hidden_size,
          general[c] + row * kControls, kControls, hidden_size);
    }
  }
  superroc::hip::LaunchSsmControlRows(
      control_w[0], GgmlType::kF32, control_w[1], GgmlType::kF32, x,
      together[0], together[1], kRows, hidden_size, kControls);
  // Controls in blocks are refused, not read as floats.
  bool refused = false;
  try {
    superroc::hip::LaunchSsmControlRows(
        control_w[0], GgmlType::kF32, control_w[1], GgmlType::kQ8_0, x,
        together[0], together[1], kRows, hidden_size, kControls);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  if (!refused) {
    std::cerr << "controls in blocks were taken as floats\n";
    std::exit(1);
  }
  HIP_CHECK(hipDeviceSynchronize());
  const auto download = [&](const float* device) {
    std::vector<float> values(kRows * kControls);
    HIP_CHECK(hipMemcpy(values.data(), device, values.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    return values;
  };
  for (int c = 0; c < 2; ++c) {
    const auto want = download(alone[c]);
    const auto got = download(together[c]);
    const auto other = download(general[c]);
    std::size_t wrong = 0;
    std::size_t other_order = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      wrong += std::memcmp(&want[i], &got[i], sizeof(float)) != 0 ? 1U : 0U;
      other_order += want[i] != other[i] ? 1U : 0U;
    }
    std::cout << "hidden " << hidden_size << (c == 0 ? " alpha" : " beta")
              << ": " << wrong << " of " << want.size()
              << " values differ from the row alone; the general product: "
              << other_order << "\n";
    superroc::test::Expect(wrong == 0,
                           "control rows differ from the row decoded alone");
    superroc::test::Expect(other_order > 0,
                           "the data does not show the order of the additions");
  }
  for (float* const device :
       {x, qkv_w, gate_w, control_w[0], control_w[1], qkv, gate, alone[0],
        alone[1], together[0], together[1], general[0], general[1]}) {
    HIP_CHECK(hipFree(device));
  }
}

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "Qwen attention projection ops test");
  if (device_status != superroc::test::kHipTestSuccess) {
    return device_status;
  }

  TestBatchedFusedProjectionsEquivalence();
  TestControlRowsMatchOneRow(2048);
  TestControlRowsMatchOneRow(2052);
  std::cout << "Qwen attention projection ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen attention projection ops test.\n";
  return 77;
#endif
}
