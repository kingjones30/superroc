// Per-slot experts decode bandwidth driver (Inkling MoE, MEASUREMENT ONLY).
// For every walk slot the served decode step runs (LoopSlotCount entries,
// physical layer = LoopPhysicalLayer(slot), weights shared across passes),
// runs one superroc_fp4_expert_ffn_dev_situ call with the served shapes and
// prints the INK_EXPERT_SPLIT line (arm one call, flush prints n=1: quant_x,
// gate, quant_h, down us). gate/down spans are kernel-only, identical to the
// served _xq path (served quantize_x=false only empties the quant_x span).
// Also prints EXPERTBW-BYTES: tensor type, nbytes, n_expert,
// bytes per expert and per launch, for one layer of the file.
// Env: SUPERROC_INK_FP4_GGUF (type 100) and/or SUPERROC_INK_FP4FAST_GGUF
// (type 101); SUPERROC_INK_EXPERT_SPLIT=1 required. SKIP 77 when
// SUPERROC_INK_EXPERT_SPLIT != 1 or both files are unset. No gates, no tuning.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/step_set.hpp"

namespace {

int g_fail = 0;

#define BW_REQUIRE_HIP(e)                                             \
  do {                                                                \
    const hipError_t _e = (e);                                        \
    if (_e != hipSuccess) {                                           \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(_e));                            \
      ++g_fail;                                                       \
      return 1;                                                       \
    }                                                                 \
  } while (0)

#define BW_EXPECT(cond, msg)                                            \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
      ++g_fail;                                                         \
      return 1;                                                         \
    }                                                                   \
  } while (0)

std::uint64_t g_splitmix_state = 0x9E3779B97F4A7C15ULL;
std::uint64_t SplitMix() {
  std::uint64_t z = (g_splitmix_state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// One slot call's weights, host-side (mmap'd) + device copy.
struct LayerBlobs {
  const superroc::core::GgufTensorInfo* gu = nullptr;
  const superroc::core::GgufTensorInfo* dn = nullptr;
  void* d_gu = nullptr;
  void* d_dn = nullptr;
};

int RunFile(const std::string& path) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::printf("SKIP expert_percall_bw: cannot open %s (%s)\n", path.c_str(),
                error.c_str());
    return 77;
  }
  auto cfg_opt = reader->ExtractModelConfig(&error);
  BW_EXPECT(cfg_opt.has_value(), "ExtractModelConfig failed");
  const superroc::core::ModelConfig& cfg = *cfg_opt;
  BW_EXPECT(cfg.inkling2, "model is not inkling2");
  const std::uint32_t k = cfg.hidden_size;
  const std::uint32_t n_ff = cfg.expert_feed_forward_length;
  const std::uint32_t n_expert = cfg.expert_count;
  const std::uint32_t n_exec = cfg.expert_used_count;
  const std::uint32_t n_slots = cfg.LoopSlotCount();
  BW_EXPECT(k > 0 && n_ff > 0 && n_expert > 0 && n_exec > 0 && n_slots > 0,
            "bad config counts");
  BW_EXPECT(n_exec <= n_expert, "n_exec exceeds n_expert");

  // Byte counts from layer 0's tensors.
  const auto* tgu0 = reader->FindTensor("blk.0.ffn_gate_up_exps.weight");
  const auto* tdn0 = reader->FindTensor("blk.0.ffn_down_exps.weight");
  BW_EXPECT(tgu0 != nullptr && tdn0 != nullptr, "blk.0 expert tensors missing");
  const std::uint64_t gu_expert = tgu0->size_bytes / n_expert;
  const std::uint64_t dn_expert = tdn0->size_bytes / n_expert;
  BW_EXPECT(tgu0->size_bytes % n_expert == 0, "gu bytes not divisible");
  BW_EXPECT(tdn0->size_bytes % n_expert == 0, "dn bytes not divisible");
  const int qtype = static_cast<int>(tgu0->type);
  std::printf(
      "EXPERTBW-BYTES file=%s layer=0 type=%s(%d) gu_nbytes=%llu "
      "gu_per_expert=%llu dn_nbytes=%llu dn_per_expert=%llu n_expert=%u "
      "n_exec=%u launch_gu=%llu launch_dn=%llu k=%u n_ff=%u "
      "x_f32=%u x_q8=%u h_elems=%u h_q8=%u y_f32=%u\n",
      path.c_str(), std::string(superroc::core::ToString(tgu0->type)).c_str(),
      qtype, (unsigned long long)tgu0->size_bytes,
      (unsigned long long)gu_expert, (unsigned long long)tdn0->size_bytes,
      (unsigned long long)dn_expert, n_expert, n_exec,
      (unsigned long long)gu_expert * n_exec,
      (unsigned long long)dn_expert * n_exec, k, n_ff, 4u * k, (k / 32u) * 36u,
      n_exec * n_ff, (n_exec * n_ff / 32u) * 36u, 4u * k);
  std::fflush(stdout);
  BW_EXPECT(qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
                qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST ||
                qtype == SUPERROC_FP4_Q8_0,
            "unexpected expert qtype");

  std::printf(
      "EXPERTBW-CFG file=%s qtype=%d k=%u n_ff=%u n_expert=%u n_exec=%u "
      "n_slots=%u num_layers=%u loop=%u..%u x%u beta=%.1f lb=%.1f\n",
      path.c_str(), qtype, k, n_ff, n_expert, n_exec, n_slots, cfg.num_layers,
      cfg.loop_start, cfg.loop_end, cfg.loop_count, (double)cfg.situ_beta,
      (double)cfg.situ_linear_beta);
  std::fflush(stdout);

  // Fixed inputs (bandwidth does not depend on values).
  std::vector<float> x(k, 0.5f);
  for (std::uint32_t i = 0; i < k; ++i) {
    x[i] = 0.5f * (float)(int)(SplitMix() % 2000 - 1000) / 1000.0f;
  }
  std::vector<int> ids(n_exec);
  std::vector<float> w(n_exec);
  for (std::uint32_t i = 0; i < n_exec; ++i) {
    ids[i] = (int)((i * 37 + 3) % n_expert);
    w[i] = 1.9f - 0.15f * (float)i;
  }
  void *d_x = nullptr, *d_ids = nullptr, *d_w = nullptr, *d_y = nullptr;
  BW_REQUIRE_HIP(hipMalloc(&d_x, (std::size_t)k * sizeof(float)));
  BW_REQUIRE_HIP(hipMalloc(&d_ids, (std::size_t)n_exec * sizeof(int)));
  BW_REQUIRE_HIP(hipMalloc(&d_w, (std::size_t)n_exec * sizeof(float)));
  BW_REQUIRE_HIP(hipMalloc(&d_y, (std::size_t)k * sizeof(float)));
  BW_REQUIRE_HIP(hipMemcpy(d_x, x.data(), (std::size_t)k * sizeof(float),
                           hipMemcpyHostToDevice));
  BW_REQUIRE_HIP(hipMemcpy(d_ids, ids.data(), (std::size_t)n_exec * sizeof(int),
                           hipMemcpyHostToDevice));
  BW_REQUIRE_HIP(hipMemcpy(d_w, w.data(), (std::size_t)n_exec * sizeof(float),
                           hipMemcpyHostToDevice));

  auto run_slot = [&](std::uint32_t slot, bool arm) -> int {
    const std::uint32_t phys = cfg.LoopPhysicalLayer(slot);
    const std::string gu_name =
        "blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight";
    const std::string dn_name =
        "blk." + std::to_string(phys) + ".ffn_down_exps.weight";
    const auto* tgu = reader->FindTensor(gu_name);
    const auto* tdn = reader->FindTensor(dn_name);
    if (tgu == nullptr || tdn == nullptr) {
      std::fprintf(stderr, "FAIL %s:%d missing %s\n", __FILE__, __LINE__,
                   tgu == nullptr ? gu_name.c_str() : dn_name.c_str());
      ++g_fail;
      return 1;
    }
    void* d_gu = nullptr;
    void* d_dn = nullptr;
    if (hipMalloc(&d_gu, tgu->size_bytes) != hipSuccess ||
        hipMalloc(&d_dn, tdn->size_bytes) != hipSuccess) {
      std::fprintf(stderr, "FAIL %s:%d alloc slot tensors\n", __FILE__,
                   __LINE__);
      ++g_fail;
      return 1;
    }
    if (hipMemcpy(d_gu, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemcpy(d_dn, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice) !=
            hipSuccess) {
      std::fprintf(stderr, "FAIL %s:%d copy slot tensors\n", __FILE__,
                   __LINE__);
      ++g_fail;
      return 1;
    }
    if (arm) {
      std::printf("EXPERTBW-SLOT s=%u phys=%u\n", slot, phys);
      std::fflush(stdout);
      superroc_fp4_expert_split_arm(1);
    }
    const int rc = superroc_fp4_expert_ffn_dev_situ(
        qtype, d_gu, d_dn, static_cast<const float*>(d_x),
        static_cast<const int*>(d_ids), static_cast<const float*>(d_w),
        (int)n_exec, (int)n_expert, (int)k, (int)n_ff,
        (float)(double)cfg.situ_beta, (float)(double)cfg.situ_linear_beta,
        static_cast<float*>(d_y), nullptr);
    if (hipDeviceSynchronize() != hipSuccess) {
      std::fprintf(stderr, "FAIL %s:%d sync\n", __FILE__, __LINE__);
      ++g_fail;
      return 1;
    }
    if (arm)
      superroc_fp4_expert_split_flush();
    (void)hipFree(d_gu);
    (void)hipFree(d_dn);
    if (rc != 0) {
      std::fprintf(stderr, "FAIL %s:%d expert_rc=%d slot=%u\n", __FILE__,
                   __LINE__, rc, slot);
      ++g_fail;
      return 1;
    }
    return 0;
  };

  // Warmup: one full walk, unmeasured (clocks + page cache).
  for (std::uint32_t s = 0; s < n_slots; ++s) {
    if (run_slot(s, false) != 0)
      return 1;
  }
  // Measured: one arm/single-call/flush per slot.
  for (std::uint32_t s = 0; s < n_slots; ++s) {
    if (run_slot(s, true) != 0)
      return 1;
  }
  std::printf("EXPERTBW-DONE file=%s slots=%u\n", path.c_str(), n_slots);
  std::fflush(stdout);
  (void)hipFree(d_x);
  (void)hipFree(d_ids);
  (void)hipFree(d_w);
  (void)hipFree(d_y);
  return 0;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const char* split = std::getenv("SUPERROC_INK_EXPERT_SPLIT");
  if (split == nullptr || split[0] != '1') {
    std::printf("SKIP: expert_percall_bw needs SUPERROC_INK_EXPERT_SPLIT=1\n");
    return 77;
  }
  const char* g100 = std::getenv("SUPERROC_INK_FP4_GGUF");
  const char* g101 = std::getenv("SUPERROC_INK_FP4FAST_GGUF");
  const bool has100 = g100 != nullptr && g100[0] != '\0';
  const bool has101 = g101 != nullptr && g101[0] != '\0';
  if (!has100 && !has101) {
    std::printf("SKIP: expert_percall_bw: no model env set\n");
    return 77;
  }
  int rc = 0;
  if (has100) {
    const int r = RunFile(g100);
    if (r != 0 && r != 77)
      return r;
    if (r == 0)
      rc = 0;
  }
  if (has101) {
    const int r = RunFile(g101);
    if (r != 0 && r != 77)
      return r;
    if (r == 0)
      rc = 0;
  }
  if (g_fail != 0)
    return 1;
  return rc;
}
