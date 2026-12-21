// Glimmer family profile (P-track): the struct's defaults for the Glimmer
// architecture, env override wins, and a non-Glimmer architecture is
// unaffected (every switch off). CPU only, no model file.
// Exit 0 pass, 1 fail.
#include "src/models/glimmer/glimmer_profile.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>

#include "src/core/model_family.hpp"

namespace {

namespace gl = superroc::models::glimmer;

int fails = 0;

void Expect(bool ok, const char* msg) {
  if (!ok) {
    ++fails;
    std::cerr << "FAIL glimmer_profile_test: " << msg << "\n";
  }
}

// Clears the profile's env names so each case starts from the profile values.
void ClearEnv() {
  ::unsetenv("SUPERROC_GLIMMER_F16_PREFILL");
  ::unsetenv("SUPERROC_GLIMMER_SPLITK");
  ::unsetenv("SUPERROC_GLIMMER_F16_MIN_ROWS");
  ::unsetenv("SUPERROC_GLIMMER_KV16");
  ::unsetenv("SUPERROC_GLIMMER_FAST_PROMPT");
  ::unsetenv("SUPERROC_GLIMMER_BATCH_SESSIONS");
  ::unsetenv("SUPERROC_GLIMMER_DRAFT_DEPTH_2");
  ::unsetenv("SUPERROC_GLIMMER_DRAFT_DEPTH_4");
  ::unsetenv("SUPERROC_GLIMMER_DRAFT_DEPTH_8");
}

void ExpectProfileAllOn(const gl::GlimmerProfile& profile, const char* tag) {
  Expect(profile.f16_prefill, tag);
  Expect(profile.split_k, tag);
  Expect(profile.kv16, tag);
  Expect(profile.fast_prompt, tag);
  Expect(profile.dense_tile_8_1, tag);
}

}  // namespace

int main() {
  const auto glimmer_arch = superroc::core::ModelFamilyArch(
      superroc::core::ModelFamilyId::kMuseGlimmer);
  Expect(glimmer_arch == "muse-glimmer", "ModelFamilyArch(kMuseGlimmer)");

  // 1. Defaults: with no env set the profile is filled from the
  //    architecture: the family profile values.
  ClearEnv();
  const auto defaults = gl::ProfileFor(glimmer_arch);
  Expect(defaults.f16_prefill, "no env: f16_prefill on");
  Expect(defaults.split_k, "no env: split_k on");
  Expect(defaults.kv16, "no env: kv16 on");
  Expect(defaults.fast_prompt, "no env: fast_prompt on");
  Expect(defaults.dense_tile_8_1, "no env: dense_tile_8_1 on");
  Expect(defaults.f16_min_rows == std::size_t{16},
         "no env: f16 route from 16 rows");
  Expect(!defaults.batch_sessions, "no env: batch_sessions off");
  Expect(defaults.draft_depth_sessions_2 == std::size_t{4} &&
             defaults.draft_depth_sessions_4 == std::size_t{4} &&
             defaults.draft_depth_sessions_8 == std::size_t{4},
         "no env: draft depth table 4/4/4");
  ExpectProfileAllOn(defaults, "no env: family profile all on");
  const auto family_values = gl::kGlimmerFamilyProfile;
  ExpectProfileAllOn(family_values, "kGlimmerFamilyProfile all on");

  // 2. Each env var still overrides: set to 0 or 1 it wins; the other
  //    switches keep the profile values.
  ::setenv("SUPERROC_GLIMMER_F16_PREFILL", "0", 1);
  Expect(!gl::ProfileFor(glimmer_arch).f16_prefill, "F16_PREFILL=0 wins");
  Expect(gl::ProfileFor(glimmer_arch).split_k,
         "F16_PREFILL=0: split_k still on");
  Expect(gl::ProfileFor(glimmer_arch).kv16, "F16_PREFILL=0: kv16 still on");
  ::setenv("SUPERROC_GLIMMER_F16_PREFILL", "1", 1);
  Expect(gl::ProfileFor(glimmer_arch).f16_prefill, "F16_PREFILL=1 wins");
  ::setenv("SUPERROC_GLIMMER_F16_PREFILL", "off", 1);  // not 0 or 1: profile
  Expect(gl::ProfileFor(glimmer_arch).f16_prefill,
         "F16_PREFILL=off: profile on");

  ::setenv("SUPERROC_GLIMMER_SPLITK", "0", 1);
  Expect(!gl::ProfileFor(glimmer_arch).split_k, "SPLITK=0 wins");
  Expect(gl::ProfileFor(glimmer_arch).f16_prefill, "SPLITK=0: f16 still on");
  ::setenv("SUPERROC_GLIMMER_SPLITK", "1", 1);
  Expect(gl::ProfileFor(glimmer_arch).split_k, "SPLITK=1 wins");

  ::setenv("SUPERROC_GLIMMER_KV16", "0", 1);
  Expect(!gl::ProfileFor(glimmer_arch).kv16, "KV16=0 wins");
  Expect(gl::ProfileFor(glimmer_arch).split_k, "KV16=0: split_k still on");
  ::setenv("SUPERROC_GLIMMER_KV16", "1", 1);
  Expect(gl::ProfileFor(glimmer_arch).kv16, "KV16=1 wins");

  ::setenv("SUPERROC_GLIMMER_FAST_PROMPT", "0", 1);
  Expect(!gl::ProfileFor(glimmer_arch).fast_prompt, "FAST_PROMPT=0 wins");
  Expect(gl::ProfileFor(glimmer_arch).f16_prefill,
         "FAST_PROMPT=0: f16 still on");
  Expect(gl::ProfileFor(glimmer_arch).kv16, "FAST_PROMPT=0: kv16 still on");
  ::setenv("SUPERROC_GLIMMER_FAST_PROMPT", "1", 1);
  Expect(gl::ProfileFor(glimmer_arch).fast_prompt, "FAST_PROMPT=1 wins");

  ::setenv("SUPERROC_GLIMMER_BATCH_SESSIONS", "1", 1);
  Expect(gl::ProfileFor(glimmer_arch).batch_sessions,
         "BATCH_SESSIONS=1 wins");
  Expect(gl::ProfileFor(glimmer_arch).f16_prefill,
         "BATCH_SESSIONS=1: f16 still on");
  ::setenv("SUPERROC_GLIMMER_BATCH_SESSIONS", "0", 1);
  Expect(!gl::ProfileFor(glimmer_arch).batch_sessions,
         "BATCH_SESSIONS=0 wins");

  ::setenv("SUPERROC_GLIMMER_F16_MIN_ROWS", "8", 1);
  Expect(gl::ProfileFor(glimmer_arch).f16_min_rows == std::size_t{8},
         "F16_MIN_ROWS=8 wins");
  ::setenv("SUPERROC_GLIMMER_F16_MIN_ROWS", "", 1);  // empty: profile value
  Expect(gl::ProfileFor(glimmer_arch).f16_min_rows == std::size_t{16},
         "F16_MIN_ROWS empty: 16 rows");

  ::setenv("SUPERROC_GLIMMER_DRAFT_DEPTH_2", "2", 1);
  ::setenv("SUPERROC_GLIMMER_DRAFT_DEPTH_4", "1", 1);
  ::setenv("SUPERROC_GLIMMER_DRAFT_DEPTH_8", "0", 1);
  const auto depths = gl::ProfileFor(glimmer_arch);
  Expect(depths.draft_depth_sessions_2 == std::size_t{2} &&
             depths.draft_depth_sessions_4 == std::size_t{1} &&
             depths.draft_depth_sessions_8 == std::size_t{0},
         "DRAFT_DEPTH_2/4/8 win");
  ClearEnv();

  // 3. A non-Glimmer architecture is unaffected: every switch off, with and
  //    without env set (a foreign model keeps today's routes and never
  //    resolves the Glimmer switches).
  for (const char* arch : {"qwen", "inkling2_loop", "flint", "not-a-family"}) {
    const auto other = gl::ProfileFor(arch);
    Expect(!other.f16_prefill && !other.split_k && !other.kv16 &&
               !other.fast_prompt && !other.dense_tile_8_1 &&
               !other.batch_sessions,
           arch);
    Expect(other.f16_min_rows == std::size_t{16},
           "non-glimmer: f16_min_rows inert");
    Expect(other.draft_depth_sessions_2 == std::size_t{4} &&
               other.draft_depth_sessions_4 == std::size_t{4} &&
               other.draft_depth_sessions_8 == std::size_t{4},
           "non-glimmer: draft depth table inert");
  }
  ::setenv("SUPERROC_GLIMMER_F16_PREFILL", "0", 1);
  ::setenv("SUPERROC_GLIMMER_KV16", "1", 1);
  ::setenv("SUPERROC_GLIMMER_FAST_PROMPT", "1", 1);
  ::setenv("SUPERROC_GLIMMER_BATCH_SESSIONS", "1", 1);
  const auto other = gl::ProfileFor("qwen");
  Expect(
      !other.f16_prefill && !other.split_k && !other.kv16 && !other.fast_prompt &&
          !other.batch_sessions,
      "non-glimmer: env does not turn the switches on");
  ClearEnv();

  if (fails != 0) {
    std::cerr << "FAIL glimmer_profile_test: " << fails << " failed\n";
    return 1;
  }
  std::cout << "PASS glimmer_profile_test\n";
  return 0;
}
