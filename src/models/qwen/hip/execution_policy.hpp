#ifndef SUPERROC_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_
#define SUPERROC_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/core/env.hpp"
#include "src/core/model_config.hpp"
#include "src/core/model_family.hpp"

namespace superroc::hip {

enum class QwenKvCacheStorage : std::uint8_t {
  kFp32,
  kFp16,
  // Q8_0-block KV: int8 plane + fp16 scale per 32 .
  kInt8,
};

enum class QwenRecurrentStateStorage : std::uint8_t {
  kFp32,
  kBf16,
};

[[nodiscard]] constexpr std::size_t QwenRecurrentStateElementBytes(
    QwenRecurrentStateStorage storage) noexcept {
  return storage == QwenRecurrentStateStorage::kBf16 ? sizeof(std::uint16_t)
                                                     : sizeof(float);
}

// LFM2: token-major fp16 KV (the production plane) unless
// SUPERROC_LFM2_KV=fp32 selects the fp32 head-major reference cache.
[[nodiscard]] inline QwenKvCacheStorage Lfm2KvCacheStorage() noexcept {
  const char* env = ::superroc::core::GetEnv("SUPERROC_LFM2_KV");
  return env != nullptr && std::strcmp(env, "fp32") == 0
             ? QwenKvCacheStorage::kFp32
             : QwenKvCacheStorage::kFp16;
}

/// Immutable route policy for one Qwen GPU executor. Resolve this before HIP
/// graph capture. Alternate storage is used by independent operator controls.
enum class QwenExecutionMode : std::uint8_t {
  kDecode,
  kPrefill,
};

struct QwenExecutionPolicy {
  bool fuse_qk_norm_rope_kv{true};
  QwenKvCacheStorage kv_cache_storage{QwenKvCacheStorage::kFp16};
  QwenRecurrentStateStorage recurrent_state_storage{
      QwenRecurrentStateStorage::kFp32};
  // Extra token-major fp16 KV plane beside the fp32 cache (Glimmer).
  // Deliberately absent from Fingerprint(); Ling's default stays false.
  bool glimmer_fp16_kv{false};

  [[nodiscard]] static constexpr QwenExecutionPolicy Production() noexcept {
    return {};
  }

  [[nodiscard]] constexpr bool UsesFp16AttentionKv() const noexcept {
    return kv_cache_storage == QwenKvCacheStorage::kFp16;
  }

  [[nodiscard]] constexpr bool UsesInt8AttentionKv() const noexcept {
    return kv_cache_storage == QwenKvCacheStorage::kInt8;
  }

  [[nodiscard]] constexpr bool UsesBf16RecurrentState() const noexcept {
    return recurrent_state_storage == QwenRecurrentStateStorage::kBf16;
  }

  /// Stable bit fingerprint suitable for telemetry and graph-cache identity.
  [[nodiscard]] constexpr std::uint64_t Fingerprint() const noexcept {
    return (static_cast<std::uint64_t>(fuse_qk_norm_rope_kv) << 0U) |
           (static_cast<std::uint64_t>(UsesFp16AttentionKv()) << 8U) |
           (static_cast<std::uint64_t>(UsesBf16RecurrentState()) << 9U) |
           (static_cast<std::uint64_t>(UsesInt8AttentionKv()) << 10U);
  }
};

/// The family part of the execution policy, shared by every creator that
/// picks a policy before load (serve, bench): Glimmer (attention-only), Flint
/// and llama run on the fp32 KV cache with the fp16 plane beside it and no
/// fused QK-norm-RoPE-KV; LFM2 keeps its token-major KV
/// (Lfm2KvCacheStorage) without the fused kernel. Any other family keeps
/// `policy` as it is. Applied in this order, as serve always has.
inline void ApplyFamilyExecutionPolicy(const core::ModelConfig& config,
                                       QwenExecutionPolicy& policy) {
  if (config.attention_only) {
    policy.kv_cache_storage = QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;  // Glimmer fp16-KV plane
  }
  if (core::IsLfm2Family(config.architecture)) {
    policy.kv_cache_storage = Lfm2KvCacheStorage();
    policy.fuse_qk_norm_rope_kv = false;
  }
  if (config.flint || config.llama) {
    policy.kv_cache_storage = QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;
  }
}

[[nodiscard]] constexpr const char* QwenKvCacheStorageName(
    QwenKvCacheStorage storage) noexcept {
  switch (storage) {
    case QwenKvCacheStorage::kFp32:
      return "fp32";
    case QwenKvCacheStorage::kFp16:
      return "fp16";
    case QwenKvCacheStorage::kInt8:
      return "int8";
  }
  return "?";
}

// SUPERROC_KV8=1 selects the int8 KV in Production ONLY when
// the model's attention shape is the 27B seat's (24 q heads, 4 kv heads,
// head_dim 256) and the caller runs one session; otherwise the policy stays
// kFp16 and one line "kv8: off (<reason>)" goes to stderr. An unset (or
// non-"1") SUPERROC_KV8 keeps the silent f16 default.
[[nodiscard]] inline QwenKvCacheStorage ResolveKv8CacheStorage(
    const core::ModelConfig& config, std::size_t session_count) {
  const char* env = ::superroc::core::GetEnv("SUPERROC_KV8");
  if (env == nullptr || std::strcmp(env, "1") != 0) {
    return QwenKvCacheStorage::kFp16;
  }
  if (config.num_attention_heads != 24 || config.num_key_value_heads != 4 ||
      config.head_dim != 256) {
    std::fprintf(stderr, "kv8: off (shape)\n");
    return QwenKvCacheStorage::kFp16;
  }
  if (session_count != 1) {
    std::fprintf(stderr, "kv8: off (sessions)\n");
    return QwenKvCacheStorage::kFp16;
  }
  return QwenKvCacheStorage::kInt8;
}

/// Resolved route decisions for one layer invocation. This record is pure data
/// so policy selection can be tested independently from HIP launches.
struct QwenLayerRoutePlan {
  QwenExecutionMode mode{QwenExecutionMode::kDecode};
  bool full_attention{false};
  bool fuse_qk_norm_rope_kv{false};

  [[nodiscard]] constexpr std::uint64_t Fingerprint() const noexcept {
    return (static_cast<std::uint64_t>(mode == QwenExecutionMode::kPrefill)
            << 0U) |
           (static_cast<std::uint64_t>(full_attention) << 1U) |
           (static_cast<std::uint64_t>(fuse_qk_norm_rope_kv) << 2U);
  }
};

enum class QwenRouteRejection : std::uint32_t {
  kNone = 0,
  kQkNormRopeKvRequiresAttention = 1U << 0U,
};

[[nodiscard]] constexpr QwenRouteRejection operator|(
    QwenRouteRejection lhs, QwenRouteRejection rhs) noexcept {
  return static_cast<QwenRouteRejection>(static_cast<std::uint32_t>(lhs) |
                                         static_cast<std::uint32_t>(rhs));
}

constexpr QwenRouteRejection& operator|=(QwenRouteRejection& lhs,
                                         QwenRouteRejection rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasQwenRouteRejection(
    QwenRouteRejection reasons, QwenRouteRejection reason) noexcept {
  return (static_cast<std::uint32_t>(reasons) &
          static_cast<std::uint32_t>(reason)) != 0U;
}

struct QwenLayerRouteResolution {
  QwenLayerRoutePlan plan;
  QwenRouteRejection rejected{QwenRouteRejection::kNone};
};

[[nodiscard]] constexpr QwenLayerRouteResolution
ResolveQwenLayerRouteWithReasons(const QwenExecutionPolicy& policy,
                                 QwenExecutionMode mode,
                                 bool full_attention) noexcept {
  const auto rejected = policy.fuse_qk_norm_rope_kv && !full_attention
                            ? QwenRouteRejection::kQkNormRopeKvRequiresAttention
                            : QwenRouteRejection::kNone;
  return {
      .plan =
          {
              .mode = mode,
              .full_attention = full_attention,
              .fuse_qk_norm_rope_kv =
                  full_attention && policy.fuse_qk_norm_rope_kv,
          },
      .rejected = rejected,
  };
}

[[nodiscard]] constexpr QwenLayerRoutePlan ResolveQwenLayerRoute(
    const QwenExecutionPolicy& policy, QwenExecutionMode mode,
    bool full_attention) noexcept {
  return ResolveQwenLayerRouteWithReasons(policy, mode, full_attention).plan;
}

/// FNV-1a-style composition helpers for a deterministic executor-local graph
/// workload identity. Callers add configuration fields and resolved route
/// fingerprints; raw addresses must never participate.
[[nodiscard]] constexpr std::uint64_t
BeginQwenGraphWorkloadIdentity() noexcept {
  return 14695981039346656037ULL;
}

[[nodiscard]] constexpr std::uint64_t ExtendQwenGraphWorkloadIdentity(
    std::uint64_t identity, std::uint64_t value) noexcept {
  return (identity ^ value) * 1099511628211ULL;
}

enum class QwenGraphRejection : std::uint32_t {
  kNone = 0,
  kLogitsNotRequested = 1U << 0U,
  kSplitKAttentionRequired = 1U << 1U,
  kGraphDisabled = 1U << 3U,
};

[[nodiscard]] constexpr QwenGraphRejection operator|(
    QwenGraphRejection lhs, QwenGraphRejection rhs) noexcept {
  return static_cast<QwenGraphRejection>(static_cast<std::uint32_t>(lhs) |
                                         static_cast<std::uint32_t>(rhs));
}

constexpr QwenGraphRejection& operator|=(QwenGraphRejection& lhs,
                                         QwenGraphRejection rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasQwenGraphRejection(
    QwenGraphRejection reasons, QwenGraphRejection reason) noexcept {
  return (static_cast<std::uint32_t>(reasons) &
          static_cast<std::uint32_t>(reason)) != 0U;
}

[[nodiscard]] constexpr QwenGraphRejection ResolveQwenGraphRejections(
    bool compute_logits, bool split_k_attention, bool graph_enabled) noexcept {
  QwenGraphRejection rejected = QwenGraphRejection::kNone;
  if (!compute_logits) {
    rejected |= QwenGraphRejection::kLogitsNotRequested;
  }
  if (split_k_attention) {
    rejected |= QwenGraphRejection::kSplitKAttentionRequired;
  }
  if (!graph_enabled) {
    rejected |= QwenGraphRejection::kGraphDisabled;
  }
  return rejected;
}

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_EXECUTION_POLICY_HPP_
