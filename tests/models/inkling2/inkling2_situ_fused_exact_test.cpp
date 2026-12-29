// /exactness: the fused gate/up+SITU kernels vs the old three steps.
// (adds the remap leg: InkMoeGateUpSituRemap, the exact non-paired
// gate/up row remap kernel, must also match the old leg.)
//
// On the REAL model's first layer (blk.0.ffn_gate_up_exps.weight,
// blk.0.ffn_down_exps.weight from SUPERROC_INK_GGUF): for n in {37, 2048}
// and tr in {16, 48, 64, 128}, compares
//   old: RoutedF16Gemm (F32 gu, position-major) + SituRefKernel (an exact
//        transcription of SituMergedKernel) + NarrowActivations -> h16
//   new: InkMoeGateUpSituFused (the kPair InkSitu kernel) -> h16
//   remap: InkMoeGateUpSituRemap (exact non-paired remap) -> h16
// within the rounding of sums that run in another order
// (tests/testing/order_rounding.hpp; the differing bytes are printed).
// A y-level check at (n=2048, tr=64)
// validates the SituRefKernel transcription: situ_ex with the old hooks vs
// the reconstructed old leg + down GEMM + CPU gather must also be bit for
// bit identical. Skips (77) without SUPERROC_INK_GGUF.
//
// A Q8_0 synthetic leg (no model file needed, always runs) compares the
// fused remap kernel for Q8_0 weights against the unfused route (device F32
// gate/up GEMM + SituRef + Narrow) at tile_rows 16, 48, 64, 128 with finite
// random half scales and non-zero rows; SUPERROC_INK_Q8_NOEPILOGUE=1 leaves
// the epilogue out of the reference and must FAIL.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/order_rounding.hpp"
#include "tests/testing/step_set.hpp"

namespace {

namespace f16 = ::superroc::models::qwen38_flash_next::rocm;

int g_failures = 0;

std::vector<float> Widen(const std::vector<unsigned short>& halves,
                         std::size_t n) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    __half h;
    std::memcpy(&h, &halves[i], sizeof(h));
    out[i] = __half2float(h);
  }
  return out;
}

bool SameButForOrder(const std::vector<unsigned short>& want,
                     const std::vector<unsigned short>& got, std::size_t n) {
  return superroc::test::FirstOutsideOrderRounding(Widen(want, n),
                                                   Widen(got, n)) == n;
}

#define T_REQUIRE_HIP(e)                                     \
  do {                                                       \
    const hipError_t _e = (e);                               \
    if (_e != hipSuccess) {                                  \
      std::printf("FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                  hipGetErrorString(_e));                    \
      return 1;                                              \
    }                                                        \
  } while (0)

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

// Exact transcription of SituMergedKernel
// (src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hip:31): same expressions,
// same order.
__global__ void SituRefKernel(const float* __restrict__ gu,
                              float* __restrict__ h, int n_ff, float beta,
                              float lb, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const int t = i / n_ff;
    const int j = i - t * n_ff;
    const std::size_t row =
        static_cast<std::size_t>(t) * (2 * static_cast<std::size_t>(n_ff));
    const float g = gu[row + static_cast<std::size_t>(j)];
    const float u =
        gu[row + static_cast<std::size_t>(n_ff) + static_cast<std::size_t>(j)];
    const float s = 1.0f / (1.0f + expf(-g));
    const float a = beta * tanhf(g / beta);
    const float v = (lb > 0.0f) ? lb * tanhf(u / lb) : u;
    h[i] = a * s * v;
  }
}

}  // namespace

// Q8_0 synthetic leg: the fused SituRemap kernel against an unfused host
// reference (exact Q8_0 dequant + F32 dot, device SituRefKernel +
// NarrowActivations so the transcendental spelling is identical) at
// tile_rows 16, 48, 64, 128. Scales are finite random halves made from
// floats (never random bytes); every weight and activation row is forced
// non-zero. SUPERROC_INK_Q8_NOEPILOGUE=1 leaves the epilogue out of the
// reference on purpose, which must FAIL.
int TestQ8SituRemap() {
  const int k = 256;
  const int n_ff = 128;
  const int n_expert = 4;
  const int n = 48;
  const int n_used = 2;
  const float beta = 2.0f;
  const float lb = 1.0f;
  const std::size_t slots = static_cast<std::size_t>(n) * n_used;
  const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * 34;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(2 * n_ff) * row_bytes;
  const bool no_epilogue = std::getenv("SUPERROC_INK_Q8_NOEPILOGUE") != nullptr;
  std::printf(
      "situ-remap-q8 synthetic k=%d n_ff=%d experts=%d n=%d used=%d %s\n", k,
      n_ff, n_expert, n, n_used, no_epilogue ? "(no epilogue)" : "");

  std::vector<std::uint8_t> w_host(static_cast<std::size_t>(n_expert) *
                                   expert_bytes);
  std::vector<int> ids(slots);
  std::vector<float> x(static_cast<std::size_t>(n) * k);
  std::uint32_t rs = 0x51AB7u;
  for (int e = 0; e < n_expert; ++e) {
    for (int r = 0; r < 2 * n_ff; ++r) {
      std::uint8_t* row =
          w_host.data() +
          (static_cast<std::size_t>(e) * 2 * n_ff + r) * row_bytes;
      for (int b = 0; b < k / 32; ++b) {
        const float s = 0.05f + static_cast<float>(NextRandom(&rs) & 0xFFFFu) /
                                    65535.0f * 0.95f;
        __half hs(s);
        std::memcpy(row + b * 34, &hs, sizeof(hs));
        bool any = false;
        for (int i = 0; i < 32; ++i) {
          const std::int8_t q =
              static_cast<std::int8_t>(NextRandom(&rs) & 0xFFu);
          row[b * 34 + 2 + i] = static_cast<std::uint8_t>(q);
          any = any || (q != 0);
        }
        if (!any)
          row[b * 34 + 2] = 1;
      }
    }
  }
  for (std::size_t j = 0; j < slots; ++j) {
    ids[j] = static_cast<int>((NextRandom(&rs) >> 8) % n_expert);
  }
  for (int t = 0; t < n; ++t) {
    for (int i = 0; i < k; ++i) {
      x[static_cast<std::size_t>(t) * k + i] =
          static_cast<float>(static_cast<int>(NextRandom(&rs) & 0xFFFFu) -
                             32768) /
          32768.0f * 2.0f;
    }
    x[static_cast<std::size_t>(t) * k] = 1.5f;
  }

  uint8_t* d_w = nullptr;
  int* d_ids = nullptr;
  float* d_x = nullptr;
  std::uint32_t* d_counts = nullptr;
  int* d_pad = nullptr;
  int* d_cursors = nullptr;
  int* d_rows_token = nullptr;
  int* d_rows_slot = nullptr;
  int* d_rows_pos = nullptr;
  int* d_tiles = nullptr;
  __half* d_x16 = nullptr;
  float* d_gu_out = nullptr;
  float* d_h = nullptr;
  __half* d_h16_old = nullptr;
  __half* d_h16_new = nullptr;
  const std::size_t compact_rows =
      f16::RoutedCompactRows(slots, static_cast<std::size_t>(n_expert));
  const std::size_t tiles_cap = compact_rows / 16 + n_expert + 1;
  T_REQUIRE_HIP(hipMalloc(&d_w, w_host.size()));
  T_REQUIRE_HIP(hipMalloc(&d_ids, slots * sizeof(int)));
  T_REQUIRE_HIP(
      hipMalloc(&d_x, static_cast<std::size_t>(n) * k * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_counts, n_expert * sizeof(std::uint32_t)));
  T_REQUIRE_HIP(hipMalloc(&d_pad, (n_expert + 1) * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_cursors, n_expert * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_token, compact_rows * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_slot, compact_rows * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_pos, compact_rows * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_tiles, tiles_cap * sizeof(int)));
  T_REQUIRE_HIP(
      hipMalloc(&d_x16, static_cast<std::size_t>(n) * k * sizeof(__half)));
  const std::size_t h_n = slots * static_cast<std::size_t>(n_ff);
  const std::size_t gu_n = slots * static_cast<std::size_t>(2 * n_ff);
  T_REQUIRE_HIP(hipMalloc(&d_gu_out, gu_n * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_h, h_n * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_h16_old, h_n * sizeof(__half)));
  T_REQUIRE_HIP(hipMalloc(&d_h16_new, h_n * sizeof(__half)));
  T_REQUIRE_HIP(
      hipMemcpy(d_w, w_host.data(), w_host.size(), hipMemcpyHostToDevice));
  T_REQUIRE_HIP(
      hipMemcpy(d_ids, ids.data(), slots * sizeof(int), hipMemcpyHostToDevice));
  T_REQUIRE_HIP(hipMemcpy(d_x, x.data(),
                          static_cast<std::size_t>(n) * k * sizeof(float),
                          hipMemcpyHostToDevice));

  superroc::hip::InkMoeF16Ctx q8ctx;
  q8ctx.w = d_w;
  q8ctx.type = f16::WeightType::kQ8_0;
  q8ctx.situ_beta = beta;
  q8ctx.situ_linear_beta = lb;
  std::vector<std::uint32_t> counts_h(n_expert);
  std::vector<int> tiles_h;
  tiles_h.reserve(tiles_cap);
  std::vector<int> rows_slot_h(compact_rows);
  std::vector<int> rows_token_h(compact_rows);
  std::vector<int> rows_pos_h(compact_rows);
  std::vector<unsigned short> h_old(h_n);
  std::vector<unsigned short> h_new(h_n);
  std::vector<float> href_f32(h_n);
  const int kTRs[4] = {16, 48, 64, 128};
  int failures = 0;
  for (int ti = 0; ti < 4; ++ti) {
    const int tr = kTRs[ti];
    f16::ExpertCounts(d_ids, d_counts, static_cast<std::uint32_t>(n),
                      static_cast<std::uint32_t>(n_expert),
                      static_cast<std::uint32_t>(n_used), nullptr);
    T_REQUIRE_HIP(hipMemcpy(counts_h.data(), d_counts,
                            n_expert * sizeof(std::uint32_t),
                            hipMemcpyDeviceToHost));
    tiles_h.clear();
    for (int e = 0; e < n_expert; ++e) {
      const std::uint32_t cnt = counts_h[e];
      for (std::uint32_t j = 0; j < (cnt + tr - 1) / tr; ++j) {
        tiles_h.push_back(e | (static_cast<int>(j) << 16));
      }
    }
    const std::uint32_t n_tiles = static_cast<std::uint32_t>(tiles_h.size());
    if (n_tiles == 0) {
      std::printf("FAIL situ-remap-q8 tr=%d no tiles\n", tr);
      return 1;
    }
    T_REQUIRE_HIP(hipMemcpy(d_tiles, tiles_h.data(),
                            static_cast<std::size_t>(n_tiles) * sizeof(int),
                            hipMemcpyHostToDevice));
    f16::RoutedCompact(d_ids, d_counts, d_pad, d_cursors, d_rows_token,
                       d_rows_slot, static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(n_used),
                       static_cast<std::uint32_t>(n_expert), nullptr);
    T_REQUIRE_HIP(hipMemcpy(rows_slot_h.data(), d_rows_slot,
                            compact_rows * sizeof(int), hipMemcpyDeviceToHost));
    T_REQUIRE_HIP(hipMemcpy(rows_token_h.data(), d_rows_token,
                            compact_rows * sizeof(int), hipMemcpyDeviceToHost));
    for (std::size_t c = 0; c < compact_rows; ++c) {
      const int s = rows_slot_h[c];
      rows_pos_h[c] = (s >= 0 && static_cast<std::size_t>(s) < slots) ? s : -1;
    }
    T_REQUIRE_HIP(hipMemcpy(d_rows_pos, rows_pos_h.data(),
                            compact_rows * sizeof(int), hipMemcpyHostToDevice));
    f16::NarrowActivations(d_x, d_x16, false, static_cast<std::size_t>(n) * k,
                           nullptr);
    T_REQUIRE_HIP(hipMemset(d_h16_new, 0, h_n * sizeof(__half)));
    q8ctx.tile_rows = static_cast<std::uint32_t>(tr);
    if (superroc::hip::InkMoeGateUpSituRemap(
            &q8ctx, d_x16, d_tiles, n_tiles, d_pad, d_rows_token, d_rows_pos,
            d_h16_new, k, n_ff, nullptr) != SUPERROC_FP4_OK) {
      std::printf("FAIL situ-remap-q8 tr=%d remap refused\n", tr);
      return 1;
    }
    T_REQUIRE_HIP(hipDeviceSynchronize());

    if (!no_epilogue) {
      // Old leg: the unfused route (device F32 gate/up GEMM over the merged
      // Q8_0 stack) + the SituRef transcription + Narrow, the same comparison
      // the 4-bit types make. Q8_0 has no 128-wide plain launch, so tr=128
      // compares against a 64-wide old leg: same values, another summation
      // order, which the test's tolerance allows.
      const int tr_ref = (tr == 128) ? 64 : tr;
      std::uint32_t n_tiles_ref = n_tiles;
      if (tr_ref != tr) {
        tiles_h.clear();
        for (int e = 0; e < n_expert; ++e) {
          const std::uint32_t cnt = counts_h[e];
          for (std::uint32_t j = 0; j < (cnt + tr_ref - 1) / tr_ref; ++j) {
            tiles_h.push_back(e | (static_cast<int>(j) << 16));
          }
        }
        n_tiles_ref = static_cast<std::uint32_t>(tiles_h.size());
        T_REQUIRE_HIP(
            hipMemcpy(d_tiles, tiles_h.data(),
                      static_cast<std::size_t>(n_tiles_ref) * sizeof(int),
                      hipMemcpyHostToDevice));
      }
      T_REQUIRE_HIP(hipMemset(d_gu_out, 0, gu_n * sizeof(float)));
      if (!f16::RoutedF16Gemm(d_w, f16::WeightType::kQ8_0, d_x16, d_tiles,
                              n_tiles_ref, static_cast<std::uint32_t>(tr_ref),
                              d_pad, d_rows_token, d_rows_pos, nullptr,
                              d_gu_out, nullptr,
                              static_cast<std::size_t>(2 * n_ff),
                              static_cast<std::size_t>(k), nullptr, 1)) {
        std::printf("FAIL situ-remap-q8 tr=%d old gemm refused\n", tr);
        return 1;
      }
      const int situ_blocks = (static_cast<int>(h_n) + 255) / 256;
      SituRefKernel<<<static_cast<unsigned>(situ_blocks), 256, 0, nullptr>>>(
          d_gu_out, d_h, n_ff, beta, lb, static_cast<int>(h_n));
      T_REQUIRE_HIP(hipGetLastError());
      f16::NarrowActivations(d_h, d_h16_old, false, h_n, nullptr);
      T_REQUIRE_HIP(hipDeviceSynchronize());
    } else {
      // No epilogue on purpose: the reference holds the raw gate dots, so
      // the SITU-fused result must mismatch and the test must FAIL.
      for (std::size_t s = 0; s < slots; ++s) {
        const int t = static_cast<int>(s) / n_used;
        const int e = ids[s];
        for (int j = 0; j < n_ff; ++j) {
          const std::uint8_t* grow =
              w_host.data() +
              (static_cast<std::size_t>(e) * 2 * n_ff + j) * row_bytes;
          double g = 0.0;
          for (int b = 0; b < k / 32; ++b) {
            __half hs;
            std::memcpy(&hs, grow + b * 34, sizeof(hs));
            const float ds = __half2float(hs);
            for (int i = 0; i < 32; ++i) {
              const float q = static_cast<float>(
                  static_cast<std::int8_t>(grow[b * 34 + 2 + i]));
              g += static_cast<double>(
                  ds * q * x[static_cast<std::size_t>(t) * k + b * 32 + i]);
            }
          }
          href_f32[s * n_ff + j] = static_cast<float>(g);
        }
      }
      T_REQUIRE_HIP(hipMemcpy(d_h, href_f32.data(), h_n * sizeof(float),
                              hipMemcpyHostToDevice));
      f16::NarrowActivations(d_h, d_h16_old, false, h_n, nullptr);
      T_REQUIRE_HIP(hipDeviceSynchronize());
    }
    T_REQUIRE_HIP(hipMemcpy(h_old.data(), d_h16_old,
                            h_n * sizeof(unsigned short),
                            hipMemcpyDeviceToHost));
    T_REQUIRE_HIP(hipMemcpy(h_new.data(), d_h16_new,
                            h_n * sizeof(unsigned short),
                            hipMemcpyDeviceToHost));
    std::size_t diffbytes = 0;
    std::size_t diffarg = 0;
    const std::size_t nbytes = h_n * sizeof(unsigned short);
    const auto* bo = reinterpret_cast<const unsigned char*>(h_old.data());
    const auto* bn_ = reinterpret_cast<const unsigned char*>(h_new.data());
    for (std::size_t i = 0; i < nbytes; ++i) {
      if (bo[i] != bn_[i]) {
        if (diffbytes == 0)
          diffarg = i;
        ++diffbytes;
      }
    }
    const bool pass = SameButForOrder(h_old, h_new, h_n);
    std::printf("situ-remap-q8 n=%d tr=%d diffbytes=%zu arg=%zu %s\n", n, tr,
                diffbytes, diffarg, pass ? "PASS" : "FAIL");
    if (!pass) {
      ++failures;
      const std::size_t e = diffarg / sizeof(unsigned short);
      std::printf("  first elem=%zu old=%.9g new=%.9g\n", e,
                  __half2float(*reinterpret_cast<const __half*>(&h_old[e])),
                  __half2float(*reinterpret_cast<const __half*>(&h_new[e])));
    }
  }
  T_REQUIRE_HIP(hipFree(d_w));
  T_REQUIRE_HIP(hipFree(d_ids));
  T_REQUIRE_HIP(hipFree(d_x));
  T_REQUIRE_HIP(hipFree(d_counts));
  T_REQUIRE_HIP(hipFree(d_pad));
  T_REQUIRE_HIP(hipFree(d_cursors));
  T_REQUIRE_HIP(hipFree(d_rows_token));
  T_REQUIRE_HIP(hipFree(d_rows_slot));
  T_REQUIRE_HIP(hipFree(d_rows_pos));
  T_REQUIRE_HIP(hipFree(d_tiles));
  T_REQUIRE_HIP(hipFree(d_x16));
  T_REQUIRE_HIP(hipFree(d_gu_out));
  T_REQUIRE_HIP(hipFree(d_h));
  T_REQUIRE_HIP(hipFree(d_h16_old));
  T_REQUIRE_HIP(hipFree(d_h16_new));
  std::printf("%s inkling2-situ-fused-q8-synthetic\n",
              failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  // The y-validation leg drives situ_ex with the old hooks; force the old
  // path even if the outer environment opts into the fused kernel (the
  // read-once env switch is evaluated on first hook use).
#if defined(__linux__)
  unsetenv("SUPERROC_INK_MOE_SITU_FUSED");
#endif
  // The Q8_0 synthetic leg needs no model file and always runs.
  if (TestQ8SituRemap() != 0) {
    return 1;
  }
  const char* gguf = std::getenv("SUPERROC_INK_GGUF");
  if (gguf == nullptr || gguf[0] == '\0') {
    std::printf("SKIP inkling2-situ-fused-exact-test (no SUPERROC_INK_GGUF)\n");
    return 77;
  }
  std::string error;
  std::unique_ptr<superroc::core::GgufReader> reader(
      superroc::core::GgufReader::OpenFile(gguf, &error));
  if (reader == nullptr) {
    std::printf("FAIL gguf open %s: %s\n", gguf, error.c_str());
    return 1;
  }
  std::optional<superroc::core::ModelConfig> config =
      reader->ExtractModelConfig(&error);
  if (!config.has_value()) {
    std::printf("FAIL model config: %s\n", error.c_str());
    return 1;
  }
  const int k = static_cast<int>(config->hidden_size);
  const int n_ff = static_cast<int>(config->expert_feed_forward_length);
  const int n_expert = static_cast<int>(config->expert_count);
  const int n_used = static_cast<int>(config->expert_used_count);
  const float beta = config->situ_beta;
  const float lb = config->situ_linear_beta;
  std::printf("config k=%d n_ff=%d n_expert=%d n_used=%d beta=%.6g lb=%.6g\n",
              k, n_ff, n_expert, n_used, beta, lb);
  if (k <= 0 || n_ff <= 0 || n_expert <= 0 || n_used <= 0 || beta <= 0.0f) {
    std::printf("FAIL bad model config\n");
    return 1;
  }
  const superroc::core::GgufTensorInfo* gu_info =
      reader->FindTensor("blk.0.ffn_gate_up_exps.weight");
  const superroc::core::GgufTensorInfo* dn_info =
      reader->FindTensor("blk.0.ffn_down_exps.weight");
  if (gu_info == nullptr || dn_info == nullptr || gu_info->data == nullptr ||
      dn_info->data == nullptr) {
    std::printf("FAIL missing layer-0 expert tensors\n");
    return 1;
  }
  if (gu_info->type != superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
      dn_info->type != superroc::core::GgmlType::kQ4_0_ROCMFP4) {
    std::printf("FAIL expert types gu=%d dn=%d (need type 100)\n",
                static_cast<int>(gu_info->type),
                static_cast<int>(dn_info->type));
    return 1;
  }
  std::printf("tensors gu_bytes=%zu dn_bytes=%zu\n", gu_info->size_bytes,
              dn_info->size_bytes);

  uint8_t* d_gu = nullptr;
  uint8_t* d_dn = nullptr;
  T_REQUIRE_HIP(hipMalloc(&d_gu, gu_info->size_bytes));
  T_REQUIRE_HIP(hipMalloc(&d_dn, dn_info->size_bytes));
  T_REQUIRE_HIP(hipMemcpy(d_gu, gu_info->data, gu_info->size_bytes,
                          hipMemcpyHostToDevice));
  T_REQUIRE_HIP(hipMemcpy(d_dn, dn_info->data, dn_info->size_bytes,
                          hipMemcpyHostToDevice));

  const int kNs[2] = {37, 2048};
  const int kTRs[4] = {16, 48, 64, 128};
  const int kNMax = 2048;
  const std::size_t slots_max = static_cast<std::size_t>(kNMax) * n_used;
  const std::size_t compact_max =
      f16::RoutedCompactRows(slots_max, static_cast<std::size_t>(n_expert));
  const std::size_t tiles_cap = compact_max / 16 + n_expert + 1;

  int* d_ids = nullptr;
  float* d_wts = nullptr;
  float* d_x = nullptr;
  uint32_t* d_counts = nullptr;
  int* d_pad = nullptr;
  int* d_cursors = nullptr;
  int* d_rows_token = nullptr;
  int* d_rows_slot = nullptr;
  int* d_rows_pos = nullptr;
  int* d_tiles = nullptr;
  __half* d_x16 = nullptr;
  float* d_gu_out = nullptr;
  float* d_h = nullptr;
  __half* d_h16_old = nullptr;
  __half* d_h16_new = nullptr;
  T_REQUIRE_HIP(hipMalloc(&d_ids, slots_max * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_wts, slots_max * sizeof(float)));
  T_REQUIRE_HIP(
      hipMalloc(&d_x, static_cast<std::size_t>(kNMax) * k * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_counts, n_expert * sizeof(uint32_t)));
  T_REQUIRE_HIP(hipMalloc(&d_pad, (n_expert + 1) * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_cursors, n_expert * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_token, compact_max * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_slot, compact_max * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_rows_pos, compact_max * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_tiles, tiles_cap * sizeof(int)));
  T_REQUIRE_HIP(
      hipMalloc(&d_x16, static_cast<std::size_t>(kNMax) * k * sizeof(__half)));
  T_REQUIRE_HIP(hipMalloc(&d_gu_out, slots_max * 2 * n_ff * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_h, slots_max * n_ff * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_h16_old, slots_max * n_ff * sizeof(__half)));
  T_REQUIRE_HIP(hipMalloc(&d_h16_new, slots_max * n_ff * sizeof(__half)));

  std::vector<int> ids(slots_max);
  std::vector<float> wts(slots_max);
  std::vector<float> x(static_cast<std::size_t>(kNMax) * k);
  std::vector<std::uint32_t> counts_h(n_expert);
  std::vector<int> tiles_h;
  tiles_h.reserve(tiles_cap);
  std::vector<unsigned short> h_old(slots_max * n_ff);
  std::vector<unsigned short> h_new(slots_max * n_ff);

  superroc::hip::InkMoeF16Ctx fused_ctx;
  fused_ctx.w = d_gu;
  fused_ctx.type = f16::WeightType::kQ4_0_ROCMFP4;
  fused_ctx.situ_beta = beta;
  fused_ctx.situ_linear_beta = lb;

  for (int ni = 0; ni < 2; ++ni) {
    const int n = kNs[ni];
    const std::size_t slots = static_cast<std::size_t>(n) * n_used;
    const std::size_t compact_rows =
        f16::RoutedCompactRows(slots, static_cast<std::size_t>(n_expert));
    std::uint32_t rs = 0x1A2B3Cu + static_cast<std::uint32_t>(n);
    for (std::size_t j = 0; j < slots; ++j) {
      const std::uint32_t r = NextRandom(&rs);
      ids[j] = (r % 100 < 70) ? static_cast<int>((r >> 8) % 16)
                              : static_cast<int>((r >> 8) % n_expert);
      wts[j] = static_cast<float>(NextRandom(&rs) & 0xFFFFFFu) / 16777216.0f;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(n) * k; ++i) {
      x[i] = static_cast<float>(static_cast<int>(NextRandom(&rs) & 0xFFFFu) -
                                32768) /
             32768.0f * 2.0f;
    }
    T_REQUIRE_HIP(hipMemcpy(d_ids, ids.data(), slots * sizeof(int),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_wts, wts.data(), slots * sizeof(float),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_x, x.data(),
                            static_cast<std::size_t>(n) * k * sizeof(float),
                            hipMemcpyHostToDevice));

    for (int ti = 0; ti < 4; ++ti) {
      const int tr = kTRs[ti];
      f16::ExpertCounts(d_ids, d_counts, static_cast<std::uint32_t>(n),
                        static_cast<std::uint32_t>(n_expert),
                        static_cast<std::uint32_t>(n_used), nullptr);
      T_REQUIRE_HIP(hipMemcpy(counts_h.data(), d_counts,
                              n_expert * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost));
      tiles_h.clear();
      for (int e = 0; e < n_expert; ++e) {
        const std::uint32_t cnt = counts_h[e];
        for (std::uint32_t j = 0; j < (cnt + tr - 1) / tr; ++j) {
          tiles_h.push_back(e | (static_cast<int>(j) << 16));
        }
      }
      const std::uint32_t n_tiles = static_cast<std::uint32_t>(tiles_h.size());
      if (n_tiles == 0) {
        std::printf("FAIL n=%d tr=%d no tiles\n", n, tr);
        return 1;
      }
      T_REQUIRE_HIP(hipMemcpy(d_tiles, tiles_h.data(),
                              static_cast<std::size_t>(n_tiles) * sizeof(int),
                              hipMemcpyHostToDevice));
      f16::RoutedCompact(d_ids, d_counts, d_pad, d_cursors, d_rows_token,
                         d_rows_slot, static_cast<std::uint32_t>(n),
                         static_cast<std::uint32_t>(n_used),
                         static_cast<std::uint32_t>(n_expert), nullptr);
      // Identity position map: compact row c covers slot rows_slot[c], and
      // position == slot. Valid (a permutation) and shared by both legs.
      T_REQUIRE_HIP(hipMemcpy(d_rows_pos, d_rows_slot,
                              compact_rows * sizeof(int),
                              hipMemcpyDeviceToDevice));
      f16::NarrowActivations(d_x, d_x16, false, static_cast<std::size_t>(n) * k,
                             nullptr);
      const std::size_t gu_n = slots * 2 * static_cast<std::size_t>(n_ff);
      const std::size_t h_n = slots * static_cast<std::size_t>(n_ff);
      T_REQUIRE_HIP(hipMemset(d_gu_out, 0, gu_n * sizeof(float)));
      T_REQUIRE_HIP(hipMemset(d_h, 0, h_n * sizeof(float)));
      T_REQUIRE_HIP(hipMemset(d_h16_old, 0, h_n * sizeof(__half)));
      T_REQUIRE_HIP(hipMemset(d_h16_new, 0, h_n * sizeof(__half)));

      // Old leg: F32 gate/up GEMM, SituRef, Narrow.
      if (!f16::RoutedF16Gemm(
              d_gu, f16::WeightType::kQ4_0_ROCMFP4, d_x16, d_tiles, n_tiles,
              static_cast<std::uint32_t>(tr), d_pad, d_rows_token, d_rows_pos,
              nullptr, d_gu_out, nullptr, static_cast<std::size_t>(2 * n_ff),
              static_cast<std::size_t>(k), nullptr, 1)) {
        std::printf("FAIL n=%d tr=%d old gemm refused\n", n, tr);
        return 1;
      }
      const int situ_blocks = (static_cast<int>(h_n) + 255) / 256;
      SituRefKernel<<<static_cast<unsigned>(situ_blocks), 256, 0, nullptr>>>(
          d_gu_out, d_h, n_ff, beta, lb, static_cast<int>(h_n));
      T_REQUIRE_HIP(hipGetLastError());
      f16::NarrowActivations(d_h, d_h16_old, false, h_n, nullptr);
      T_REQUIRE_HIP(hipDeviceSynchronize());

      // Fused leg: the kPair InkSitu kernel straight into h16.
      fused_ctx.tile_rows = static_cast<std::uint32_t>(tr);
      if (superroc::hip::InkMoeGateUpSituFused(
              &fused_ctx, d_x16, d_tiles, n_tiles, d_pad, d_rows_token,
              d_rows_pos, d_h16_new, k, n_ff, nullptr) != SUPERROC_FP4_OK) {
        std::printf("FAIL n=%d tr=%d fused refused\n", n, tr);
        return 1;
      }
      T_REQUIRE_HIP(hipDeviceSynchronize());
      T_REQUIRE_HIP(hipMemcpy(h_old.data(), d_h16_old,
                              h_n * sizeof(unsigned short),
                              hipMemcpyDeviceToHost));
      T_REQUIRE_HIP(hipMemcpy(h_new.data(), d_h16_new,
                              h_n * sizeof(unsigned short),
                              hipMemcpyDeviceToHost));
      std::size_t diffbytes = 0;
      std::size_t diffarg = 0;
      const std::size_t nbytes = h_n * sizeof(unsigned short);
      const auto* bo = reinterpret_cast<const unsigned char*>(h_old.data());
      const auto* bn_ = reinterpret_cast<const unsigned char*>(h_new.data());
      for (std::size_t i = 0; i < nbytes; ++i) {
        if (bo[i] != bn_[i]) {
          if (diffbytes == 0)
            diffarg = i;
          ++diffbytes;
        }
      }
      // Both legs give their columns to tiles of their own, so the sums run in
      // another order than in the old leg.
      const bool pass = SameButForOrder(h_old, h_new, h_n);
      std::printf("situ-fused n=%d tr=%d diffbytes=%zu arg=%zu %s\n", n, tr,
                  diffbytes, diffarg, pass ? "PASS" : "FAIL");
      if (!pass) {
        ++g_failures;
        const std::size_t e = diffarg / sizeof(unsigned short);
        const std::size_t p = e / static_cast<std::size_t>(n_ff);
        const std::size_t j = e % static_cast<std::size_t>(n_ff);
        std::vector<float> gu_one(gu_n);
        T_REQUIRE_HIP(hipMemcpy(gu_one.data(), d_gu_out, gu_n * sizeof(float),
                                hipMemcpyDeviceToHost));
        const float g = gu_one[p * 2 * n_ff + j];
        const float u = gu_one[p * 2 * n_ff + n_ff + j];
        std::printf(
            "  first elem=%zu (pos=%zu j=%zu) g=%.9g u=%.9g "
            "old_bits=%u new_bits=%u\n",
            e, p, j, g, u, h_old[e], h_new[e]);
      }

      // remap leg: the exact non-paired kernel straight into h16.
      // Must be 0 differing bytes vs the old leg above (d_gu_out is
      // untouched by the remap launch, so first-diff details reuse it).
      T_REQUIRE_HIP(hipMemset(d_h16_new, 0, h_n * sizeof(__half)));
      if (superroc::hip::InkMoeGateUpSituRemap(
              &fused_ctx, d_x16, d_tiles, n_tiles, d_pad, d_rows_token,
              d_rows_pos, d_h16_new, k, n_ff, nullptr) != SUPERROC_FP4_OK) {
        std::printf("FAIL n=%d tr=%d remap refused\n", n, tr);
        return 1;
      }
      T_REQUIRE_HIP(hipDeviceSynchronize());
      T_REQUIRE_HIP(hipMemcpy(h_new.data(), d_h16_new,
                              h_n * sizeof(unsigned short),
                              hipMemcpyDeviceToHost));
      std::size_t rdiffbytes = 0;
      std::size_t rdiffarg = 0;
      for (std::size_t i = 0; i < nbytes; ++i) {
        if (bo[i] != bn_[i]) {
          if (rdiffbytes == 0)
            rdiffarg = i;
          ++rdiffbytes;
        }
      }
      const bool rpass = SameButForOrder(h_old, h_new, h_n);
      std::printf("situ-remap n=%d tr=%d diffbytes=%zu arg=%zu %s\n", n, tr,
                  rdiffbytes, rdiffarg, rpass ? "PASS" : "FAIL");
      if (!rpass) {
        ++g_failures;
        const std::size_t e = rdiffarg / sizeof(unsigned short);
        const std::size_t p = e / static_cast<std::size_t>(n_ff);
        const std::size_t j = e % static_cast<std::size_t>(n_ff);
        std::vector<float> gu_one(gu_n);
        T_REQUIRE_HIP(hipMemcpy(gu_one.data(), d_gu_out, gu_n * sizeof(float),
                                hipMemcpyDeviceToHost));
        const float g = gu_one[p * 2 * n_ff + j];
        const float u = gu_one[p * 2 * n_ff + n_ff + j];
        std::printf(
            "  first remap elem=%zu (pos=%zu j=%zu) g=%.9g u=%.9g "
            "old_bits=%u new_bits=%u\n",
            e, p, j, g, u, h_old[e], h_new[e]);
      }
    }
  }

  // Y-level validation of the SituRefKernel transcription at (n=2048,
  // tr=64): situ_ex with the old hooks vs the reconstructed old leg (same
  // GEMM + SituRef + Narrow) + down GEMM + host gather. Bit-identical y
  // proves SituRef == SituMerged, so any h16 diff above is the GEMM order.
  {
    const int n = 2048;
    const int tr = 64;
    const std::size_t slots = static_cast<std::size_t>(n) * n_used;
    const std::size_t compact_rows =
        f16::RoutedCompactRows(slots, static_cast<std::size_t>(n_expert));
    std::uint32_t rs = 0xC0FFEEu;
    for (std::size_t j = 0; j < slots; ++j) {
      const std::uint32_t r = NextRandom(&rs);
      ids[j] = (r % 100 < 70) ? static_cast<int>((r >> 8) % 16)
                              : static_cast<int>((r >> 8) % n_expert);
      wts[j] = static_cast<float>(NextRandom(&rs) & 0xFFFFFFu) / 16777216.0f;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(n) * k; ++i) {
      x[i] = static_cast<float>(static_cast<int>(NextRandom(&rs) & 0xFFFFu) -
                                32768) /
             32768.0f * 2.0f;
    }
    T_REQUIRE_HIP(hipMemcpy(d_ids, ids.data(), slots * sizeof(int),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_wts, wts.data(), slots * sizeof(float),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_x, x.data(),
                            static_cast<std::size_t>(n) * k * sizeof(float),
                            hipMemcpyHostToDevice));

    // Reference: the real old path end to end.
    float* d_y_ex = nullptr;
    T_REQUIRE_HIP(
        hipMalloc(&d_y_ex, static_cast<std::size_t>(n) * k * sizeof(float)));
    superroc::hip::InkMoeF16Ctx hook_ctx;
    hook_ctx.w = d_gu;
    hook_ctx.type = f16::WeightType::kQ4_0_ROCMFP4;
    hook_ctx.tile_rows = 64;
    hook_ctx.w_down = d_dn;
    if (superroc_fp4_moe_prefill_situ_ex(
            SUPERROC_FP4_Q4_0_ROCMFP4, d_gu, d_dn, d_x, d_ids, d_wts, n, n_used,
            n_expert, k, n_ff, beta, lb, d_y_ex, nullptr,
            superroc::hip::InkMoeGateUpF16, &hook_ctx,
            superroc::hip::InkMoeDownF16, &hook_ctx) != SUPERROC_FP4_OK) {
      std::printf("FAIL y-validation situ_ex\n");
      return 1;
    }
    T_REQUIRE_HIP(hipDeviceSynchronize());
    std::vector<float> y_ex(static_cast<std::size_t>(n) * k);
    T_REQUIRE_HIP(hipMemcpy(y_ex.data(), d_y_ex,
                            static_cast<std::size_t>(n) * k * sizeof(float),
                            hipMemcpyDeviceToHost));

    // Reconstruction with the identity position map.
    f16::ExpertCounts(d_ids, d_counts, static_cast<std::uint32_t>(n),
                      static_cast<std::uint32_t>(n_expert),
                      static_cast<std::uint32_t>(n_used), nullptr);
    T_REQUIRE_HIP(hipMemcpy(counts_h.data(), d_counts,
                            n_expert * sizeof(std::uint32_t),
                            hipMemcpyDeviceToHost));
    tiles_h.clear();
    for (int e = 0; e < n_expert; ++e) {
      const std::uint32_t cnt = counts_h[e];
      for (std::uint32_t j = 0; j < (cnt + tr - 1) / tr; ++j) {
        tiles_h.push_back(e | (static_cast<int>(j) << 16));
      }
    }
    const std::uint32_t n_tiles = static_cast<std::uint32_t>(tiles_h.size());
    T_REQUIRE_HIP(hipMemcpy(d_tiles, tiles_h.data(),
                            static_cast<std::size_t>(n_tiles) * sizeof(int),
                            hipMemcpyHostToDevice));
    f16::RoutedCompact(d_ids, d_counts, d_pad, d_cursors, d_rows_token,
                       d_rows_slot, static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(n_used),
                       static_cast<std::uint32_t>(n_expert), nullptr);
    T_REQUIRE_HIP(hipMemcpy(d_rows_pos, d_rows_slot, compact_rows * sizeof(int),
                            hipMemcpyDeviceToDevice));
    f16::NarrowActivations(d_x, d_x16, false, static_cast<std::size_t>(n) * k,
                           nullptr);
    const std::size_t gu_n = slots * 2 * static_cast<std::size_t>(n_ff);
    const std::size_t h_n = slots * static_cast<std::size_t>(n_ff);
    T_REQUIRE_HIP(hipMemset(d_gu_out, 0, gu_n * sizeof(float)));
    T_REQUIRE_HIP(hipMemset(d_h, 0, h_n * sizeof(float)));
    T_REQUIRE_HIP(hipMemset(d_h16_old, 0, h_n * sizeof(__half)));
    if (!f16::RoutedF16Gemm(d_gu, f16::WeightType::kQ4_0_ROCMFP4, d_x16,
                            d_tiles, n_tiles, 64, d_pad, d_rows_token,
                            d_rows_pos, nullptr, d_gu_out, nullptr,
                            static_cast<std::size_t>(2 * n_ff),
                            static_cast<std::size_t>(k), nullptr, 1)) {
      std::printf("FAIL y-validation old gemm refused\n");
      return 1;
    }
    const int situ_blocks = (static_cast<int>(h_n) + 255) / 256;
    SituRefKernel<<<static_cast<unsigned>(situ_blocks), 256, 0, nullptr>>>(
        d_gu_out, d_h, n_ff, beta, lb, static_cast<int>(h_n));
    T_REQUIRE_HIP(hipGetLastError());
    f16::NarrowActivations(d_h, d_h16_old, false, h_n, nullptr);
    float* d_down = nullptr;
    T_REQUIRE_HIP(hipMalloc(&d_down, slots * k * sizeof(float)));
    T_REQUIRE_HIP(hipMemset(d_down, 0, slots * k * sizeof(float)));
    if (!f16::RoutedF16Gemm(d_dn, f16::WeightType::kQ4_0_ROCMFP4, d_h16_old,
                            d_tiles, n_tiles, 64, d_pad, d_rows_pos, d_rows_pos,
                            nullptr, d_down, nullptr,
                            static_cast<std::size_t>(k),
                            static_cast<std::size_t>(n_ff), nullptr, 1)) {
      std::printf("FAIL y-validation down gemm refused\n");
      return 1;
    }
    T_REQUIRE_HIP(hipDeviceSynchronize());
    std::vector<float> down(slots * static_cast<std::size_t>(k));
    T_REQUIRE_HIP(hipMemcpy(down.data(), d_down,
                            slots * static_cast<std::size_t>(k) * sizeof(float),
                            hipMemcpyDeviceToHost));
    std::vector<float> y_mine(static_cast<std::size_t>(n) * k, 0.0f);
    for (int t = 0; t < n; ++t) {
      for (int c = 0; c < k; ++c) {
        float a = 0.0f;
        for (int s = 0; s < n_used; ++s) {
          const std::size_t p = static_cast<std::size_t>(t) * n_used + s;
          a += wts[p] * down[p * k + c];
        }
        y_mine[static_cast<std::size_t>(t) * k + c] = a;
      }
    }
    std::size_t ydiff = 0;
    std::size_t yarg = 0;
    const std::size_t ybytes = y_mine.size() * sizeof(float);
    const auto* ye = reinterpret_cast<const unsigned char*>(y_ex.data());
    const auto* ym = reinterpret_cast<const unsigned char*>(y_mine.data());
    for (std::size_t i = 0; i < ybytes; ++i) {
      if (ye[i] != ym[i]) {
        if (ydiff == 0)
          yarg = i;
        ++ydiff;
      }
    }
    const bool ypass = ydiff == 0;
    std::printf("situ-ref-y n=2048 tr=64 diffbytes=%zu arg=%zu %s\n", ydiff,
                yarg, ypass ? "PASS" : "FAIL");
    if (!ypass) {
      ++g_failures;
      const std::size_t e = yarg / sizeof(float);
      std::printf("  first y[%zu]: ex=%.9g mine=%.9g\n", e, y_ex[e], y_mine[e]);
    }
    T_REQUIRE_HIP(hipFree(d_y_ex));
    T_REQUIRE_HIP(hipFree(d_down));
  }

  std::printf("%s inkling2-situ-fused-exact-test\n",
              g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
