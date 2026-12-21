// The Muse Glimmer family profile: the engine chooses the family's serving
// switches itself when it loads a model of this architecture, so a recipe
// needs only the drafter and the context. The values below are the release
// recipe's measured winners (prompt +48.3..+49.9 % from the F16 route,
// decode +20..+74 % from split-K, KV16 mirror +4.7..+15 % on long prose with
// byte-equal perplexity), plus the register-weight prompt
// GEMM path (bit-identical results, so it needs no gate beyond its own env).
//
// Each switch's SUPERROC_* env var still overrides: set to exactly 0 or 1 it
// wins; unset (or any other value) leaves the profile value in force. The
// readers resolve the override once (static), so a change still needs a
// restart, exactly as before. The (8,1) dense tile is not env-driven:
// src/core/rocm_fp4/fp4_f16_prefill.hip selects it for the family's
// projection shapes (hidden 6656, FFN 19968) in the kernel itself; the
// struct records it so every family choice sits in one place.
#ifndef SUPERROC_MODELS_GLIMMER_GLIMMER_PROFILE_HPP_
#define SUPERROC_MODELS_GLIMMER_GLIMMER_PROFILE_HPP_

#include <cstddef>
#include <cstdlib>

#include "src/core/model_family.hpp"

namespace superroc::models::glimmer {

/// One profile per family of switches: the fields are the SUPERROC_GLIMMER_*
/// recipe switches, with their family profile values as the defaults.
struct GlimmerProfile {
  /// Half-precision prompt route (SUPERROC_GLIMMER_F16_PREFILL).
  bool f16_prefill{true};
  /// Split-K flash-decoding decode/verify attention (SUPERROC_GLIMMER_SPLITK).
  bool split_k{true};
  /// Rows from which the F16 route takes over
  /// (SUPERROC_GLIMMER_F16_MIN_ROWS).
  std::size_t f16_min_rows{16};
  /// fp16 K/V mirror for decode and verify attention (SUPERROC_GLIMMER_KV16).
  bool kv16{true};
  /// Register-weight prompt path on the F16 route
  /// (SUPERROC_GLIMMER_FAST_PROMPT): the release's bit-identical FP4 GEMM
  /// path, the SwiGLU epilogue, fused norms and the warp QK norm.
  bool fast_prompt{true};
  /// The (8,1) dense tile for Glimmer's projection shapes; enforced in the
  /// fp4 F16 prefill kernel, no env switch.
  bool dense_tile_8_1{true};
  /// Cross-session batched decode (SUPERROC_GLIMMER_BATCH_SESSIONS): lets
  /// the serve layer advertise batched widths and run several sessions'
  /// rows as one pass, each row against its own KV plane at its own
  /// position. Off until the batched gates pass; the serial default stays.
  bool batch_sessions{false};
  /// Draft tokens per batched round by active session count (buckets
  /// 2, 3-4 and 5-8 sessions; SUPERROC_GLIMMER_DRAFT_DEPTH_2/4/8). The
  /// serve layer caps each round's emitted budget at depth + 1, so the
  /// verifier proposes at most this many drafts; the command line's
  /// draft limit still bounds every value. One session keeps the
  /// command line's depth and never reads the table.
  std::size_t draft_depth_sessions_2{4};
  std::size_t draft_depth_sessions_4{4};
  std::size_t draft_depth_sessions_8{4};
};

/// The family's own profile values, before env overrides.
inline constexpr GlimmerProfile kGlimmerFamilyProfile{};

/// Env override rule used by every switch: exactly "0" or "1" wins over the
/// profile value; unset and every other value keep the profile value.
[[nodiscard]] inline bool ResolveProfileBool(const char* env_name,
                                             bool profile_value) {
  const char* env = std::getenv(env_name);
  if (env != nullptr && env[0] == '0' && env[1] == '\0') {
    return false;
  }
  if (env != nullptr && env[0] == '1' && env[1] == '\0') {
    return true;
  }
  return profile_value;
}

/// Numeric override for the row gate: a non-empty SUPERROC_GLIMMER_F16_MIN_ROWS
/// value wins (strtoul, so junk parses as 0 and stays 0 as before); unset
/// keeps the profile value.
[[nodiscard]] inline std::size_t ResolveProfileRows(const char* env_name,
                                                    std::size_t profile_value) {
  const char* env = std::getenv(env_name);
  if (env != nullptr && env[0] != '\0') {
    return static_cast<std::size_t>(std::strtoul(env, nullptr, 10));
  }
  return profile_value;
}

/// The profile the engine fills once at load for `architecture`: the family
/// values above with each env override applied for the muse-glimmer family;
/// every switch off for any other architecture — a non-Glimmer model keeps
/// today's route (its code paths never read these switches, and the
/// all-off profile is the fail-closed answer if one ever does).
[[nodiscard]] inline GlimmerProfile ProfileFor(std::string_view architecture) {
  if (!core::IsModelFamily(architecture, core::ModelFamilyId::kMuseGlimmer)) {
    return GlimmerProfile{false,
                          false,
                          kGlimmerFamilyProfile.f16_min_rows,
                          false,
                          false,
                          false,
                          false,
                          kGlimmerFamilyProfile.draft_depth_sessions_2,
                          kGlimmerFamilyProfile.draft_depth_sessions_4,
                          kGlimmerFamilyProfile.draft_depth_sessions_8};
  }
  GlimmerProfile profile = kGlimmerFamilyProfile;
  profile.f16_prefill =
      ResolveProfileBool("SUPERROC_GLIMMER_F16_PREFILL", profile.f16_prefill);
  profile.split_k =
      ResolveProfileBool("SUPERROC_GLIMMER_SPLITK", profile.split_k);
  profile.f16_min_rows =
      ResolveProfileRows("SUPERROC_GLIMMER_F16_MIN_ROWS", profile.f16_min_rows);
  profile.kv16 = ResolveProfileBool("SUPERROC_GLIMMER_KV16", profile.kv16);
  profile.fast_prompt =
      ResolveProfileBool("SUPERROC_GLIMMER_FAST_PROMPT", profile.fast_prompt);
  profile.batch_sessions = ResolveProfileBool("SUPERROC_GLIMMER_BATCH_SESSIONS",
                                              profile.batch_sessions);
  profile.draft_depth_sessions_2 = ResolveProfileRows(
      "SUPERROC_GLIMMER_DRAFT_DEPTH_2", profile.draft_depth_sessions_2);
  profile.draft_depth_sessions_4 = ResolveProfileRows(
      "SUPERROC_GLIMMER_DRAFT_DEPTH_4", profile.draft_depth_sessions_4);
  profile.draft_depth_sessions_8 = ResolveProfileRows(
      "SUPERROC_GLIMMER_DRAFT_DEPTH_8", profile.draft_depth_sessions_8);
  return profile;
}

/// Cross-session batched decode switch, read once like the other family
/// readers (a change needs a restart): the env var wins at exactly 0 or 1,
/// otherwise the profile value (off) holds.
[[nodiscard]] inline bool GlimmerBatchSessionsEnabled() {
  static const bool enabled = ResolveProfileBool(
      "SUPERROC_GLIMMER_BATCH_SESSIONS", kGlimmerFamilyProfile.batch_sessions);
  return enabled;
}

/// Draft tokens for a batched round of `sessions` active sessions from
/// the family table (buckets 2, 3-4, 5-8), read once like the other
/// family readers. Callers only ask for multi-session rounds; one
/// session keeps the command line's depth.
[[nodiscard]] inline std::size_t GlimmerDraftDepthForSessions(
    std::size_t sessions) {
  static const std::size_t depth_2 =
      ResolveProfileRows("SUPERROC_GLIMMER_DRAFT_DEPTH_2",
                         kGlimmerFamilyProfile.draft_depth_sessions_2);
  static const std::size_t depth_4 =
      ResolveProfileRows("SUPERROC_GLIMMER_DRAFT_DEPTH_4",
                         kGlimmerFamilyProfile.draft_depth_sessions_4);
  static const std::size_t depth_8 =
      ResolveProfileRows("SUPERROC_GLIMMER_DRAFT_DEPTH_8",
                         kGlimmerFamilyProfile.draft_depth_sessions_8);
  if (sessions <= 2) {
    return depth_2;
  }
  if (sessions <= 4) {
    return depth_4;
  }
  return depth_8;
}

}  // namespace superroc::models::glimmer

#endif  // SUPERROC_MODELS_GLIMMER_GLIMMER_PROFILE_HPP_
