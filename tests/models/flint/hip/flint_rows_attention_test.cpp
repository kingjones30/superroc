// Flint verify rows attention: LaunchFlintDecodeAttentionF16Rows over R
// consecutive rows must write the same output bytes as R one-token launches
// (LaunchFlintDecodeAttentionF16, one per row, each with its own position).
// Switches as in the tuned tier (SUPERROC_FLINT_ATTN_SWAWIN=1,
// SUPERROC_FLINT_ATTN_WIDE=1, SUPERROC_FLINT_SWA_WIDEV=1), set before the
// first launch. Geometry: 4 KV heads, head_dim 128, groups 8 and 4, a
// 65,536-position two-layer cache (V one plane past K), layer 1.
// Cases: first rows at depths 1 .. 65,528; R = 2, 3, 5, 8; full layers at
// the tuned split count of the last row (16 .. 128; up to eight rows' partials)
// and 513-position window layers with 16 splits; both with and without sinks.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_rows_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kLayer = 1;
constexpr std::uint32_t kKvHeads = 4;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kMaxCtx = 65536;
constexpr std::uint32_t kMaxSplits = 128;
constexpr std::uint32_t kWindow = 513;
constexpr std::uint32_t kMaxRows = 8;
constexpr std::uint32_t kFirst[] = {1,     2,     30,    505,  511,
                                    975,   1853,  2041,  7515, 8188,
                                    16411, 29167, 32760, 65528};
constexpr std::uint32_t kRows[] = {2, 3, 5, 8};
constexpr std::uint32_t kGroups[] = {8, 4};

std::uint32_t AutoSplits(std::uint32_t depth) {
  std::uint32_t need = (depth + 511U) / 512U;
  std::uint32_t p2 = 1U;
  while (p2 < need) {
    p2 <<= 1U;
  }
  return p2 < 16U ? 16U : (p2 > 128U ? 128U : p2);
}

std::uint16_t HalfBits(float x) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

}  // namespace

int main() {
  if (const int gate = superroc::test::GateHipDevice(
          superroc::test::HipDeviceRequirement::kOptional,
          "flint_rows_attention_test");
      gate != superroc::test::kHipTestSuccess) {
    return gate;
  }
  setenv("SUPERROC_FLINT_ATTN_SWAWIN", "1", 1);
  setenv("SUPERROC_FLINT_ATTN_WIDE", "1", 1);
  setenv("SUPERROC_FLINT_SWA_WIDEV", "1", 1);
  std::mt19937 rng(20261206);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  const std::size_t plane =
      static_cast<std::size_t>(kLayers) * kMaxCtx * kKvHeads * kHeadDim;
  std::vector<std::uint16_t> h_kv(2U * plane);
  for (std::size_t i = 0; i < plane; ++i) {
    h_kv[i] = HalfBits(dist(rng) * 1.5F);
    h_kv[plane + i] = HalfBits(dist(rng));
  }
  const std::uint32_t max_heads = kKvHeads * 8U;
  const std::size_t row_floats = static_cast<std::size_t>(max_heads) * kHeadDim;
  std::vector<float> h_q(kMaxRows * row_floats);
  for (float& x : h_q) {
    x = dist(rng) * 2.0F;
  }
  std::vector<float> h_sinks(max_heads);
  for (float& x : h_sinks) {
    x = dist(rng) * 3.0F;
  }
  std::uint16_t* d_kv = nullptr;
  float* d_q = nullptr;
  float* d_sinks = nullptr;
  float* d_partial = nullptr;
  float* d_out = nullptr;
  std::uint32_t* d_pos = nullptr;
  const std::size_t partial_floats = static_cast<std::size_t>(max_heads) *
                                     kMaxSplits * kMaxRows * (kHeadDim + 2U);
  if (!HipOk(hipMalloc(&d_kv, 2U * plane * 2U), "malloc kv") ||
      !HipOk(hipMalloc(&d_q, h_q.size() * 4), "malloc q") ||
      !HipOk(hipMalloc(&d_sinks, h_sinks.size() * 4), "malloc sinks") ||
      !HipOk(hipMalloc(&d_partial, partial_floats * 4), "malloc partial") ||
      !HipOk(hipMalloc(&d_out, kMaxRows * row_floats * 4), "malloc out") ||
      !HipOk(hipMalloc(&d_pos, kMaxRows * 4), "malloc pos") ||
      !HipOk(
          hipMemcpy(d_kv, h_kv.data(), 2U * plane * 2U, hipMemcpyHostToDevice),
          "copy kv") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice),
             "copy q") ||
      !HipOk(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4,
                       hipMemcpyHostToDevice),
             "copy sinks")) {
    return 1;
  }
  int cases = 0;
  int failures = 0;
  for (const std::uint32_t group : kGroups) {
    const std::uint32_t heads = kKvHeads * group;
    const std::size_t stride = static_cast<std::size_t>(heads) * kHeadDim;
    for (const std::uint32_t first : kFirst) {
      for (const std::uint32_t rows : kRows) {
        for (int form = 0; form < 4; ++form) {
          const std::uint32_t window = form >= 2 ? kWindow : 0U;
          const bool sinks = form == 0 || form == 2;
          const std::uint32_t splits =
              window != 0U ? 16U : AutoSplits(first + rows - 1U);
          std::vector<std::uint32_t> pos(rows);
          for (std::uint32_t r = 0; r < rows; ++r) {
            pos[r] = first - 1U + r;
          }
          if (!HipOk(
                  hipMemcpy(d_pos, pos.data(), rows * 4, hipMemcpyHostToDevice),
                  "pos")) {
            return 1;
          }
          std::vector<float> ref(rows * stride);
          std::vector<float> got(rows * stride);
          const float* s = sinks ? d_sinks : nullptr;
          bool ok = true;
          for (std::uint32_t r = 0; r < rows && ok; ++r) {
            ok = HipOk(hipMemset(d_out, 0xFF, stride * 4), "clear") &&
                 superroc::hip::LaunchFlintDecodeAttentionF16(
                     d_q + r * stride, d_kv, d_kv + plane, d_out, kLayer,
                     d_pos + r, window, kMaxCtx, heads, kKvHeads, kHeadDim,
                     splits, d_partial, s, nullptr)
                     .ok &&
                 HipOk(hipMemcpy(ref.data() + r * stride, d_out, stride * 4,
                                 hipMemcpyDeviceToHost),
                       "read ref");
          }
          ok = ok &&
               HipOk(hipMemset(d_out, 0xFF, rows * stride * 4), "clear") &&
               superroc::hip::LaunchFlintDecodeAttentionF16Rows(
                   d_q, d_kv, d_kv + plane, d_out, kLayer, d_pos, rows, window,
                   kMaxCtx, heads, kKvHeads, kHeadDim, splits, d_partial, s,
                   nullptr)
                   .ok &&
               HipOk(hipMemcpy(got.data(), d_out, rows * stride * 4,
                               hipMemcpyDeviceToHost),
                     "read rows");
          ++cases;
          if (!ok || std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
            ++failures;
            std::size_t i = 0;
            while (ok && i < ref.size() &&
                   std::memcmp(&ref[i], &got[i], 4) == 0) {
              ++i;
            }
            std::cout << "DIFF group=" << group << " first=" << first
                      << " rows=" << rows << " window=" << window
                      << " sinks=" << sinks << " splits=" << splits
                      << " launch_ok=" << ok << " index=" << i << "\n";
          }
        }
      }
    }
  }
  // Refusals launch nothing: a split count past 128, no rows.
  if (superroc::hip::LaunchFlintDecodeAttentionF16Rows(
          d_q, d_kv, d_kv + plane, d_out, kLayer, d_pos, 2, 0U, kMaxCtx, 32,
          kKvHeads, kHeadDim, 129, d_partial, d_sinks, nullptr)
          .ok ||
      superroc::hip::LaunchFlintDecodeAttentionF16Rows(
          d_q, d_kv, d_kv + plane, d_out, kLayer, d_pos, 0, 0U, kMaxCtx, 32,
          kKvHeads, kHeadDim, 16, d_partial, d_sinks, nullptr)
          .ok) {
    std::cout << "DIFF refusal accepted\n";
    ++failures;
  }
  (void)hipFree(d_kv);
  (void)hipFree(d_q);
  (void)hipFree(d_sinks);
  (void)hipFree(d_partial);
  (void)hipFree(d_out);
  (void)hipFree(d_pos);
  std::cout << "flint_rows_attention_test cases=" << cases
            << " failures=" << failures << "\n";
  if (failures != 0) {
    std::cout << "FAIL\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
#endif  // defined(ENGINE_ENABLE_HIP)
