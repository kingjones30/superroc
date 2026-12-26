// DFlash2 layers: producer-quantized int8 FFN input.
// SwiGLU writes tiled Q8_1 (LaunchBatchedFusedSwiGLUQuantizeQ8_1) and the
// ffn_down GEMM consumes it through the pre-quantized route
// (LaunchBatchedQuantGEMMPreQuantized) instead of the FP32 route. The device
// results must stay close to the FP32 route on synthetic Q8_0 and Q6_K
// weights at draft width. No model file needed. Exit 0 pass, 1 fail,
// 77 no HIP device.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/kernels/prefill_quant_gemm.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/or_inf.hpp"
#include "tools/superroc-quant/vendored_quantize.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_ffn_int8_test built without HIP\n";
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

bool Down(void* dst, const void* src, std::size_t bytes) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost),
               "hipMemcpy D2H");
}

// Tiled Q8_1 host decode: tile (tt, kb) holds 16 tokens x 32 codes, then
// 16 float scales. Matches Q8ActTile/Q8ActTiledBytes in
// prefill_quant_gemm.hpp (kQ8ActTileTokens=16, kQ8ActTileBytes=576,
// kQ8ActScaleOffset=512).
float DecodeQ8Act(const std::uint8_t* base, std::size_t num_blocks,
                  std::size_t tok, std::size_t blk, std::size_t lane) {
  const std::size_t tt = tok / 16U;
  const std::size_t ti = tok % 16U;
  const std::uint8_t* tile = base + ((tt * num_blocks + blk) * 576U);
  // Swizzled lane layout of StoreQ8ActLane: half=lane/16, pos=lane%16.
  const std::size_t at = ((lane >> 4U) * 256U) + (ti * 16U) + (lane & 15U);
  const std::int8_t q = static_cast<std::int8_t>(tile[at]);
  float d = 0.0F;
  std::memcpy(&d, tile + 512U + ti * 4U, sizeof(d));
  return static_cast<float>(q) * d;
}

double RelL2(const std::vector<float>& got, const std::vector<float>& ref) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
  }
  return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  char nums[256];

  // 1. The eligibility predicate mirrors the prefill reads_q8_act gate plus
  //    the draft-width and per-32-shape limits of the tiled Q8_1 layout.
  {
    using superroc::core::GgmlType;
    using superroc::hip::QwenDflashFfnDownInt8Eligible;
    const bool q8_ok = QwenDflashFfnDownInt8Eligible(GgmlType::kQ8_0, 8, 256);
    const bool q6_ok = QwenDflashFfnDownInt8Eligible(GgmlType::kQ6_K, 3, 7168);
    const bool bf16_no =
        !QwenDflashFfnDownInt8Eligible(GgmlType::kBF16, 8, 256);
    const bool wide_no =
        !QwenDflashFfnDownInt8Eligible(GgmlType::kQ6_K, 9, 256);
    const bool ragged_no =
        !QwenDflashFfnDownInt8Eligible(GgmlType::kQ8_0, 8, 100);
    std::snprintf(nums, sizeof(nums), "q8=%d q6=%d bf16_no=%d wide_no=%d",
                  q8_ok, q6_ok, bf16_no, wide_no);
    Report("ffn-int8-eligible",
           q8_ok && q6_ok && bf16_no && wide_no && ragged_no, nums);
  }

  std::mt19937 rng(20261215);
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
  constexpr std::size_t kBatch = 3;
  constexpr std::size_t kK = 256;  // intermediate (whole 32-blocks)
  constexpr std::size_t kM = 128;  // hidden (m < 3k branch of the kernels)

  std::vector<float> gate(kBatch * kK);
  std::vector<float> up(kBatch * kK);
  for (float& v : gate) {
    v = uni(rng);
  }
  for (float& v : up) {
    v = uni(rng);
  }
  std::vector<float> swiglu_ref(kBatch * kK);
  for (std::size_t i = 0; i < swiglu_ref.size(); ++i) {
    const float g = gate[i];
    swiglu_ref[i] = g / (1.0F + std::exp(-g)) * up[i];
  }

  float* d_gate = static_cast<float*>(Alloc(gate.size() * sizeof(float)));
  float* d_up = static_cast<float*>(Alloc(up.size() * sizeof(float)));
  if (d_gate == nullptr || d_up == nullptr ||
      !Up(d_gate, gate.data(), gate.size() * sizeof(float)) ||
      !Up(d_up, up.data(), up.size() * sizeof(float))) {
    return 1;
  }
  const std::size_t q8_bytes =
      superroc::hip::QuantizedActivationBytes(kBatch, kK);
  void* d_q8 = Alloc(q8_bytes);
  if (d_q8 == nullptr) {
    return 1;
  }

  // 2. The fused SwiGLU-quantize kernel writes the tiled Q8_1 encoding of
  //    the exact SiLU(gate)*up values.
  superroc::hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(d_gate, d_up, d_q8,
                                                      kBatch, kK, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "swiglu quant sync")) {
    return 1;
  }
  std::vector<std::uint8_t> q8_host(q8_bytes);
  if (!Down(q8_host.data(), d_q8, q8_bytes)) {
    return 1;
  }
  {
    double num = 0.0;
    double den = 0.0;
    double worst = 0.0;
    for (std::size_t t = 0; t < kBatch; ++t) {
      for (std::size_t b = 0; b < kK / 32U; ++b) {
        for (std::size_t l = 0; l < 32U; ++l) {
          const float got = DecodeQ8Act(q8_host.data(), kK / 32U, t, b, l);
          const float ref = swiglu_ref[t * kK + b * 32U + l];
          const double d = static_cast<double>(got) - ref;
          num += d * d;
          den += static_cast<double>(ref) * ref;
          worst = std::max(worst, OrInf(std::fabs(d)));
        }
      }
    }
    const double rel = std::sqrt(num / (den > 0.0 ? den : 1.0));
    std::snprintf(nums, sizeof(nums), "rel_l2=%.4f (limit 0.02) worst=%.4f",
                  rel, worst);
    Report("swiglu-quant-close", rel < 0.02, nums);
  }

  // 3. The int8 ffn_down route stays close to the FP32 route on Q8_0 and
  //    Q6_K weights: SwiGLU-quant + PreQuantized vs SiLUMul + Fp32.
  const std::vector<superroc::core::GgmlType> types = {
      superroc::core::GgmlType::kQ8_0, superroc::core::GgmlType::kQ6_K};
  for (const auto type : types) {
    // Synthetic weights through the vendored reference quantizers.
    std::vector<float> w_f(kM * kK);
    for (float& v : w_f) {
      v = uni(rng);
    }
    std::vector<std::uint8_t> w_q;
    if (type == superroc::core::GgmlType::kQ8_0) {
      w_q.resize(kM * (kK / 32U) * 34U);
      for (std::size_t r = 0; r < kM; ++r) {
        for (std::size_t b = 0; b < kK / 32U; ++b) {
          ::quantize_row_q8_0_ref(w_f.data() + r * kK + b * 32U,
                                  reinterpret_cast<::block_q8_0*>(
                                      w_q.data() + (r * (kK / 32U) + b) * 34U),
                                  32);
        }
      }
    } else {
      w_q.resize(kM * (kK / 256U) * 210U);
      for (std::size_t r = 0; r < kM; ++r) {
        ::quantize_row_q6_K_ref(w_f.data() + r * kK,
                                reinterpret_cast<::block_q6_K*>(
                                    w_q.data() + r * (kK / 256U) * 210U),
                                kK);
      }
    }
    void* d_w = Alloc(w_q.size());
    float* d_fp32 = static_cast<float*>(Alloc(gate.size() * sizeof(float)));
    float* d_y_int8 = static_cast<float*>(Alloc(kBatch * kM * sizeof(float)));
    float* d_y_fp32 = static_cast<float*>(Alloc(kBatch * kM * sizeof(float)));
    if (d_w == nullptr || d_fp32 == nullptr || d_y_int8 == nullptr ||
        d_y_fp32 == nullptr || !Up(d_w, w_q.data(), w_q.size())) {
      return 1;
    }
    superroc::hip::kernels::LaunchDFlashSiLUMul(
        d_gate, d_up, static_cast<std::uint32_t>(kBatch * kK), nullptr);
    if (!HipOk(hipDeviceSynchronize(), "silu sync")) {
      return 1;
    }
    if (!Down(d_fp32, d_gate, gate.size() * sizeof(float))) {
      return 1;
    }
    // Re-upload gate/up: SiLUMul ran in place.
    if (!Up(d_gate, gate.data(), gate.size() * sizeof(float)) ||
        !Up(d_up, up.data(), up.size() * sizeof(float))) {
      return 1;
    }
    superroc::hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(d_gate, d_up, d_q8,
                                                        kBatch, kK, nullptr);
    superroc::hip::LaunchBatchedQuantGEMMPreQuantized(type, d_w, d_q8, d_y_int8,
                                                      kBatch, kM, kK, nullptr);
    superroc::hip::LaunchBatchedQuantGEMMFp32(type, d_w, d_fp32, d_y_fp32,
                                              kBatch, kM, kK, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "ffn gemm sync")) {
      return 1;
    }
    std::vector<float> y_int8(kBatch * kM);
    std::vector<float> y_fp32(kBatch * kM);
    if (!Down(y_int8.data(), d_y_int8, y_int8.size() * sizeof(float)) ||
        !Down(y_fp32.data(), d_y_fp32, y_fp32.size() * sizeof(float))) {
      return 1;
    }
    const double rel = RelL2(y_int8, y_fp32);
    const bool is_q8 = type == superroc::core::GgmlType::kQ8_0;
    std::snprintf(nums, sizeof(nums), "rel_l2=%.4f (limit 0.03)", rel);
    Report(is_q8 ? "ffn-down-q8-int8-close" : "ffn-down-q6-int8-close",
           rel < 0.03, nums);
    (void)hipFree(d_w);
    (void)hipFree(d_fp32);
    (void)hipFree(d_y_int8);
    (void)hipFree(d_y_fp32);
  }

  std::cout << (g_fail ? "FAIL inkling2_dflash_ffn_int8_test\n"
                       : "PASS inkling2_dflash_ffn_int8_test\n");
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
