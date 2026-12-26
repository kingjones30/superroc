// Graph identity must separate production execution from operator references.
#include "src/models/qwen/hip/execution_policy.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

int main() {
  using namespace superroc::hip;
  const auto production = QwenExecutionPolicy::Production();
  assert(production.UsesFp16AttentionKv());
  assert(!production.UsesBf16RecurrentState());
  assert(QwenRecurrentStateElementBytes(QwenRecurrentStateStorage::kFp32) ==
         sizeof(float));
  assert(QwenRecurrentStateElementBytes(QwenRecurrentStateStorage::kBf16) ==
         sizeof(std::uint16_t));

  auto fp32_kv = production;
  fp32_kv.kv_cache_storage = QwenKvCacheStorage::kFp32;
  auto bf16_recurrent = production;
  bf16_recurrent.recurrent_state_storage = QwenRecurrentStateStorage::kBf16;
  auto separate_qk_norm = production;
  separate_qk_norm.fuse_qk_norm_rope_kv = false;
  assert(fp32_kv.Fingerprint() != production.Fingerprint());
  assert(bf16_recurrent.Fingerprint() != production.Fingerprint());
  assert(separate_qk_norm.Fingerprint() != production.Fingerprint());

  const auto decode = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kDecode, true);
  const auto prefill = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kPrefill, true);
  const auto ssm = ResolveQwenLayerRouteWithReasons(
      production, QwenExecutionMode::kDecode, false);
  assert(decode.plan.fuse_qk_norm_rope_kv);
  assert(prefill.plan.fuse_qk_norm_rope_kv);
  assert(!ssm.plan.fuse_qk_norm_rope_kv);
  assert(decode.rejected == QwenRouteRejection::kNone);
  assert(HasQwenRouteRejection(
      ssm.rejected, QwenRouteRejection::kQkNormRopeKvRequiresAttention));
  assert(decode.plan.Fingerprint() != prefill.plan.Fingerprint());
  assert(decode.plan.Fingerprint() != ssm.plan.Fingerprint());

  const auto rejections = ResolveQwenGraphRejections(false, true, false);
  assert(HasQwenGraphRejection(rejections,
                               QwenGraphRejection::kLogitsNotRequested));
  assert(HasQwenGraphRejection(rejections,
                               QwenGraphRejection::kSplitKAttentionRequired));
  assert(HasQwenGraphRejection(rejections, QwenGraphRejection::kGraphDisabled));
  assert(ResolveQwenGraphRejections(true, false, true) ==
         QwenGraphRejection::kNone);

  const auto seed = BeginQwenGraphWorkloadIdentity();
  const auto first =
      ExtendQwenGraphWorkloadIdentity(seed, decode.plan.Fingerprint());
  assert(first ==
         ExtendQwenGraphWorkloadIdentity(seed, decode.plan.Fingerprint()));
  assert(first !=
         ExtendQwenGraphWorkloadIdentity(seed, prefill.plan.Fingerprint()));

  // The family policy serve and bench share (ApplyFamilyExecutionPolicy).
  // Explicit checks: this test may build with NDEBUG, which removes assert.
  int failures = 0;
  const auto check = [&failures](bool ok, const std::string& what) {
    if (!ok) {
      std::cerr << "FAIL " << what << "\n";
      ++failures;
    }
  };
  const auto family = [](void (*set)(superroc::core::ModelConfig&)) {
    superroc::core::ModelConfig config;
    set(config);
    auto policy = QwenExecutionPolicy::Production();
    ApplyFamilyExecutionPolicy(config, policy);
    return policy;
  };
  const auto fp32_plane = [](const QwenExecutionPolicy& p) {
    return p.kv_cache_storage == QwenKvCacheStorage::kFp32 &&
           !p.fuse_qk_norm_rope_kv && p.glimmer_fp16_kv;
  };
  const auto flint = family([](superroc::core::ModelConfig& c) {
    c.architecture = "flint";
    c.flint = true;
  });
  check(fp32_plane(flint), "flint: fp32 KV, fp16 plane, no fused QK-norm-RoPE");
  check(fp32_plane(family([](superroc::core::ModelConfig& c) {
          c.architecture = "llama";
          c.llama = true;
        })),
        "llama: fp32 KV, fp16 plane");
  check(fp32_plane(family([](superroc::core::ModelConfig& c) {
          c.architecture = "muse-glimmer";
          c.attention_only = true;
        })),
        "attention-only (Glimmer): fp32 KV, fp16 plane");
  const char* lfm2_kv = std::getenv("SUPERROC_LFM2_KV");
  if (lfm2_kv == nullptr) {
    const auto lfm2 = family([](superroc::core::ModelConfig& c) {
      c.architecture = "lfm2moe";
      c.lfm2 = true;
    });
    check(lfm2.kv_cache_storage == QwenKvCacheStorage::kFp16 &&
              !lfm2.fuse_qk_norm_rope_kv && !lfm2.glimmer_fp16_kv,
          "lfm2moe: fp16 KV, no fused QK-norm-RoPE, no fp16 plane");
  }
  for (const char* arch : {"qwen35", "qwen35moe", "bailingmoe3"}) {
    superroc::core::ModelConfig config;
    config.architecture = arch;
    auto policy = QwenExecutionPolicy::Production();
    ApplyFamilyExecutionPolicy(config, policy);
    check(policy.Fingerprint() == production.Fingerprint() &&
              policy.glimmer_fp16_kv == production.glimmer_fp16_kv,
          std::string(arch) + ": the family policy leaves Production as is");
  }
  check(std::string(QwenKvCacheStorageName(QwenKvCacheStorage::kFp32)) ==
                "fp32" &&
            std::string(QwenKvCacheStorageName(QwenKvCacheStorage::kFp16)) ==
                "fp16" &&
            std::string(QwenKvCacheStorageName(QwenKvCacheStorage::kInt8)) ==
                "int8",
        "KV storage names");
  const auto rows = [](void (*set)(superroc::core::ModelConfig&)) {
    superroc::core::ModelConfig config;
    set(config);
    return VerificationRows(config);
  };
  const auto plain = [](superroc::core::ModelConfig&) {};
  const auto moe = [](superroc::core::ModelConfig& c) { c.expert_count = 64; };
  const auto glimmer = [](superroc::core::ModelConfig& c) {
    c.attention_only = true;
  };
  const auto inkling = [](superroc::core::ModelConfig& c) {
    c.inkling2 = true;
  };
  const auto flint_cfg = [](superroc::core::ModelConfig& c) { c.flint = true; };
  const auto llama = [](superroc::core::ModelConfig& c) { c.llama = true; };
  check(rows(plain) == 48, "dense Qwen checks 48 rows");
  check(rows(moe) == 16, "a mixture checks 16 rows");
  check(rows(glimmer) == 48, "Muse Glimmer checks 48 rows");
  check(rows(inkling) == 48, "Inkling 2 checks 48 rows");
  check(rows(flint_cfg) == 48, "Flint checks 48 rows");
  check(rows(llama) == 8, "Llama checks 8 rows");
  if (failures != 0) {
    return 1;
  }
  std::cout << "Qwen graph identity and reference policy checks passed.\n";
}
