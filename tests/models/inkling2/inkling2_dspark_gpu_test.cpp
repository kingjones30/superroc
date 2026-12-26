// The GPU block's 7 ids and softcapped logits against the host
// forward, on the greedy-slice positions of the recorded taps. Exit 77 when
// a path is missing.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/models/inkling2/dspark/dspark_backend.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kGoldMagic = 0x444C4F47U;
constexpr std::uint32_t kNew = 7;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_gpu_test: " << msg << "\n";
  std::exit(1);
}

std::string ArgOrEnv(int argc, char** argv, int index, const char* env_key) {
  if (argc > index && argv[index] != nullptr && argv[index][0] != '\0') {
    return argv[index];
  }
  if (const char* env = std::getenv(env_key);
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

std::uint32_t EnvU32(const char* key, std::uint32_t fallback) {
  const char* env = std::getenv(key);
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const unsigned long value = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0') {
    Fail(std::string(key) + " is not a count");
  }
  return static_cast<std::uint32_t>(value);
}

struct Gold {
  std::string id;
  std::uint32_t prompt_len = 0;
  std::uint32_t gen_len = 0;
  std::vector<std::uint32_t> ids;
};

Gold ReadGold(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail("cannot open " + path.string());
  }
  std::uint32_t magic = 0;
  std::uint32_t prompt_len = 0;
  std::uint32_t gen_len = 0;
  std::uint32_t id_len = 0;
  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&prompt_len), sizeof(prompt_len));
  in.read(reinterpret_cast<char*>(&gen_len), sizeof(gen_len));
  in.read(reinterpret_cast<char*>(&id_len), sizeof(id_len));
  if (!in || magic != kGoldMagic || id_len > 256) {
    Fail("bad gold header " + path.string());
  }
  Gold gold;
  gold.prompt_len = prompt_len;
  gold.gen_len = gen_len;
  gold.id.assign(id_len, '\0');
  in.read(gold.id.data(), static_cast<std::streamsize>(id_len));
  gold.ids.resize(static_cast<std::size_t>(prompt_len) + gen_len);
  in.read(
      reinterpret_cast<char*>(gold.ids.data()),
      static_cast<std::streamsize>(gold.ids.size() * sizeof(std::uint32_t)));
  if (!in) {
    Fail("gold truncated " + path.string());
  }
  return gold;
}

double RelL2(const std::vector<float>& cpu, const std::vector<float>& gpu) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    const double diff =
        static_cast<double>(gpu[i]) - static_cast<double>(cpu[i]);
    num += diff * diff;
    den += static_cast<double>(cpu[i]) * static_cast<double>(cpu[i]);
  }
  if (!(den > 0.0) || !std::isfinite(num)) {
    return 1.0e9;
  }
  return std::sqrt(num / den);
}

// Saves one environment variable so the draft-backend constructor's forced
// GPU switches can be undone before the sessions below are built; those must
// see exactly the caller's environment.
struct EnvSave {
  explicit EnvSave(const char* key_in) : key(key_in) {
    const char* value = std::getenv(key);
    had = value != nullptr;
    if (had) {
      saved = value;
    }
  }
  void Restore() const {
    if (had) {
      ::setenv(key, saved.c_str(), 1);
    } else {
      ::unsetenv(key);
    }
  }
  const char* key;
  bool had = false;
  std::string saved;
};

// Drafter-state repro tests. Each drives the public draft-backend API (or the
// session's batched inject) into a drafter state with zeroed or stale rows and
// prints one INKDSP dstates=<name> pass=<0|1> line. They return false when any
// case reproduces its defect, so the caller fails the test before the fix and
// passes after it.
bool RunDrafterStateTests(const superroc::models::InkDsparkWeights& draft,
                          const superroc::models::InkDsparkTargetHead& head) {
  const std::size_t width = 4U * static_cast<std::size_t>(draft.config.hidden);
  bool all_ok = true;
  auto report = [&](const char* name, bool ok, const std::string& detail) {
    std::cout << "INKDSP dstates=" << name << " pass=" << (ok ? 1 : 0);
    if (!ok && !detail.empty()) {
      std::cout << " (" << detail << ")";
    }
    std::cout << "\n";
    std::cout.flush();
    all_ok = all_ok && ok;
  };
  auto make_backend = [&](std::string* error_msg) {
    auto model = superroc::hip::InkDsparkGpuModel::CreateForTest(draft, head);
    if (model == nullptr) {
      return std::unique_ptr<superroc::hip::InkDsparkGpuDraftBackend>();
    }
    superroc::hip::InkDsparkGpuDraftConfig config;
    return superroc::hip::InkDsparkGpuDraftBackend::Create(model, config,
                                                           error_msg);
  };
  auto make_context = [&](std::vector<std::uint32_t>& tokens,
                          std::vector<float>& hidden, std::uint32_t skip) {
    superroc::speculative::DraftTargetContext ctx;
    ctx.prompt_tokens =
        std::span<const std::uint32_t>(tokens.data(), tokens.size());
    ctx.prompt_hidden_states =
        std::span<const float>(hidden.data(), hidden.size());
    ctx.hidden_size = width;
    ctx.first_token = tokens.empty() ? 0U : tokens.front();
    ctx.skip_tokens = skip;
    return ctx;
  };

  // Defect 2: a cold session (right after Reset) appends one row through the
  // cache-hit / ExtendPrompt path. Pre-fix FlushPending SkipTo-zeros rows
  // [0, 5) and the following Propose drafts over the hole; the rule makes the
  // cold session incoherent until a full prime.
  {
    std::string error;
    auto backend = make_backend(&error);
    bool ok = backend != nullptr;
    std::string detail = ok ? "" : ("create: " + error);
    if (ok) {
      backend->Reset();
      std::vector<std::uint32_t> tokens = {100U};
      std::vector<float> hidden(width, 0.5F);
      auto ctx = make_context(tokens, hidden, 0U);
      if (!backend->AppendTargetContext(ctx, 5U)) {
        ok = false;
        detail = "cold append rejected";
      } else {
        auto proposal = backend->Propose(tokens, 6U, 4U);
        if (!proposal.tokens.empty()) {
          ok = false;
          detail = "a cold session drafted over a zeroed hole";
        }
      }
    }
    report("cold_append", ok, detail);
  }

  // Defect 1: a primed request skips its upkeep for two target-only steps
  // (positions 20, 21 leave no append), then a verify step appends one row at
  // 23. Pre-fix the next Propose passes the anchor tag check and drafts over
  // the zeroed rows; the rule keeps the session incoherent, so it drafts
  // nothing until a full prime.
  {
    std::string error;
    auto backend = make_backend(&error);
    bool ok = backend != nullptr;
    std::string detail = ok ? "" : ("create: " + error);
    if (ok) {
      backend->Reset();
      std::vector<std::uint32_t> prime_tokens(20U);
      for (std::size_t i = 0; i < prime_tokens.size(); ++i) {
        prime_tokens[i] = 200U + static_cast<std::uint32_t>(i);
      }
      std::vector<float> prime_hidden(20U * width);
      for (std::size_t i = 0; i < prime_hidden.size(); ++i) {
        prime_hidden[i] = 0.25F + static_cast<float>(i % 17U) * 0.01F;
      }
      auto prime_ctx = make_context(prime_tokens, prime_hidden, 0U);
      if (!backend->PrimeTargetContext(prime_ctx)) {
        ok = false;
        detail = "prime rejected";
      } else {
        // Positions 20 and 21 took a target-only step: no append happened.
        auto gapped = backend->Propose(prime_tokens, 22U, 4U);
        if (!gapped.tokens.empty()) {
          ok = false;
          detail = "drafted on a gapped frontier";
        } else {
          std::vector<std::uint32_t> row_tokens = {300U};
          std::vector<float> row_hidden(width, 0.125F);
          auto row_ctx = make_context(row_tokens, row_hidden, 0U);
          if (!backend->AppendTargetContext(row_ctx, 23U)) {
            ok = false;
            detail = "append after gap rejected";
          } else {
            auto proposal = backend->Propose(prime_tokens, 24U, 4U);
            if (!proposal.tokens.empty()) {
              ok = false;
              detail = "an incoherent session drafted over zeroed rows";
            }
          }
        }
      }
    }
    report("gap_later", ok, detail);
  }

  // Defect 3a: a batched inject rejected after three rows are committed must
  // leave the session reset (n_pos 0), never a half-written cache the next
  // prime could draft over.
  {
    superroc::models::InkDsparkGpuSession session(draft, head);
    std::string error;
    bool ok = true;
    std::string detail;
    std::vector<float> rows(3U * width, 0.5F);
    for (std::uint32_t r = 0; r < 3U; ++r) {
      if (!session.Inject(r, rows.data() + static_cast<std::size_t>(r) * width,
                          nullptr, &error)) {
        ok = false;
        detail = "setup inject: " + error;
        break;
      }
    }
    if (ok && session.injected() != 3U) {
      ok = false;
      detail = "setup injected count";
    }
    if (ok) {
      std::vector<float> one(width, 0.75F);
      if (session.InjectRows(0U, 1U, one.data(), &error)) {
        ok = false;
        detail = "a bad-first batch was accepted";
      } else if (session.injected() != 0U) {
        ok = false;
        detail = "a failed batch left the session unreset";
      }
    }
    report("injectrows_fail", ok, detail);
  }

  // Defect 3b: AppendTargetContext rejects a malformed context after a valid
  // prime and must reset, so the next Propose has nothing to draft from.
  {
    std::string error;
    auto backend = make_backend(&error);
    bool ok = backend != nullptr;
    std::string detail = ok ? "" : ("create: " + error);
    if (ok) {
      backend->Reset();
      std::vector<std::uint32_t> prime_tokens(10U);
      for (std::size_t i = 0; i < prime_tokens.size(); ++i) {
        prime_tokens[i] = 400U + static_cast<std::uint32_t>(i);
      }
      std::vector<float> prime_hidden(10U * width, 0.375F);
      auto prime_ctx = make_context(prime_tokens, prime_hidden, 0U);
      if (!backend->PrimeTargetContext(prime_ctx)) {
        ok = false;
        detail = "prime rejected";
      } else {
        std::vector<std::uint32_t> bad_tokens = {500U};
        std::vector<float> bad_hidden(width, 0.25F);
        auto bad_ctx = make_context(bad_tokens, bad_hidden, 0U);
        bad_ctx.hidden_size = width - 1U;  // rejected width
        if (backend->AppendTargetContext(bad_ctx, 10U)) {
          ok = false;
          detail = "malformed append was accepted";
        } else {
          auto proposal = backend->Propose(prime_tokens, 10U, 4U);
          if (!proposal.tokens.empty()) {
            ok = false;
            detail = "an append failure left the session primed";
          }
        }
      }
    }
    report("append_fail", ok, detail);
  }

  // Sessions of one drafter share everything none of them writes. A second one
  // costs its own caches and buffers only, drafts the same tokens, and goes on
  // when the first is gone.
  {
    using Session = superroc::models::InkDsparkGpuSession;
    const auto free_mib = [] {
      std::size_t free_bytes = 0;
      std::size_t total_bytes = 0;
      (void)hipMemGetInfo(&free_bytes, &total_bytes);
      return static_cast<long long>(free_bytes >> 20);
    };
    std::vector<float> rows(3U * width);
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = 0.25F + static_cast<float>(i % 23U) * 0.02F;
    constexpr std::uint32_t kTokens = 7;
    const auto draft_ids = [&](Session& session) {
      std::vector<std::uint32_t> ids(kTokens);
      superroc::models::InkDsparkBlockStats stats;
      std::string error;
      double seconds = 0.0;
      session.Reset();
      if (!session.InjectRows(0U, 3U, rows.data(), &error) ||
          !session.DraftBlock(3U, 100U, kTokens, ids.data(), &stats, nullptr,
                              &seconds, &error))
        ids.clear();
      return ids;
    };
    const long long before = free_mib();
    auto first = std::make_unique<Session>(draft, head);
    const long long after_first = free_mib();
    auto second = std::make_unique<Session>(draft, head);
    const long long after_second = free_mib();
    const auto expected = draft_ids(*first);
    bool same = !expected.empty() && draft_ids(*second) == expected;
    first.reset();
    same = same && draft_ids(*second) == expected;
    second.reset();
    Session third(draft, head);
    same = same && draft_ids(third) == expected;
    const auto cost = after_first - after_second;
    report("shared_tables", same && cost < 256,
           "first session " + std::to_string(before - after_first) +
               " MiB, second " + std::to_string(cost) + " MiB, same drafts " +
               (same ? "yes" : "no"));
    std::cout << "INKDSP session_mib first=" << before - after_first
              << " second=" << cost << "\n";
  }

  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  const std::string tap_dir = ArgOrEnv(argc, argv, 3, "SUPERROC_INK_TAP_DUMP");
  if (draft_path.empty() || target_path.empty() || tap_dir.empty()) {
    std::cerr << "SKIP inkling2_dspark_gpu_test: need drafter, target, taps\n";
    return 77;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path) ||
      !fs::is_directory(tap_dir)) {
    std::cerr << "SKIP inkling2_dspark_gpu_test: a path is missing\n";
    return 77;
  }

  std::string error;
  const auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_reader == nullptr) {
    Fail("open drafter: " + error);
  }
  error.clear();
  const auto target_reader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (target_reader == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft =
      superroc::models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!draft.has_value()) {
    Fail("load drafter: " + error);
  }
  error.clear();
  auto head = superroc::models::InkDsparkTargetHead::Bind(
      *target_reader, draft->config, &error);
  if (!head.has_value()) {
    Fail("bind target head: " + error);
  }

  // Drafter-state repro tests, before the sessions below exist. The backend
  // constructor forces its own GPU switches; restore the caller's so the
  // sessions below see the same environment they did before this test.
  {
    const EnvSave basis("SUPERROC_INK_GPU_BASIS");
    const EnvSave fuse("SUPERROC_INK_GPU_FUSE");
    const EnvSave gemm("SUPERROC_INK_GPU_GEMM");
    const bool dstates_ok = RunDrafterStateTests(*draft, *head);
    basis.Restore();
    fuse.Restore();
    gemm.Restore();
    if (!dstates_ok) {
      Fail("drafter-state repro tests still fail");
    }
  }

  // Per-row Inject vs the batched InjectRows must leave identical device
  // state. Two sessions get the same deterministic taps; DraftBlock at
  // pos0 = N must return byte-identical ids and logits. N = 700 crosses the
  // 512-row chunk and the 9-slot anchor ring; N = 1500 needs the ring cache
  // (it passes kMaxPos 1024) and is skipped otherwise.
  // With SUPERROC_DSPARK_PRIME_BATCH=2 the batched inject projects K/V
  // with the chassis GEMM, whose reduction order need not match DotQ8. The
  // gate is then the drafter's input, not the cache bytes: each layer's K and
  // V caches must match per-row Inject to rel L2 <= 1e-4 and the block's ids
  // must still be identical.
  {
    const char* ring_env = std::getenv("SUPERROC_DSPARK_RING");
    const bool ring = ring_env != nullptr && std::strcmp(ring_env, "1") == 0;
    const char* pb_env = std::getenv("SUPERROC_DSPARK_PRIME_BATCH");
    const bool tol_mode = pb_env != nullptr && std::strcmp(pb_env, "2") == 0;
    std::vector<std::uint32_t> ns = {1, 100, 700};
    if (ring) {
      ns.push_back(1500);
    } else {
      std::cout << "INKDSP injectrows N=1500 skip (SUPERROC_DSPARK_RING!=1)\n";
      std::cout.flush();
    }
    const std::size_t width =
        4U * static_cast<std::size_t>(draft->config.hidden);
    const std::uint32_t id_last = 100;
    superroc::models::InkDsparkGpuSession row_session(*draft, *head);
    superroc::models::InkDsparkGpuSession batch_session(*draft, *head);
    bool inject_ok = true;
    for (const std::uint32_t n : ns) {
      std::vector<float> taps(static_cast<std::size_t>(n) * width);
      std::uint32_t seed = 0x12345678U ^ (n * 2654435761U);
      for (float& v : taps) {
        seed = seed * 1664525U + 1013904223U;
        v = static_cast<float>(seed >> 8) / 8388608.0F - 1.0F;  // [-1, 1)
      }
      row_session.Reset();
      batch_session.Reset();
      for (std::uint32_t r = 0; r < n; ++r) {
        if (!row_session.Inject(
                r, taps.data() + static_cast<std::size_t>(r) * width, nullptr,
                &error)) {
          Fail("injectrows per-row inject: " + error);
        }
      }
      if (!batch_session.InjectRows(0, n, taps.data(), &error)) {
        Fail("injectrows batched inject: " + error);
      }
      // Tolerance: the caches right after the inject, before any decode.
      double rel_k = 0.0;
      double rel_v = 0.0;
      bool cache_ok = true;
      if (tol_mode) {
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
          std::vector<float> row_k;
          std::vector<float> row_v;
          std::vector<float> bat_k;
          std::vector<float> bat_v;
          if (!row_session.CopyKvCacheForTest(layer, &row_k, &row_v, &error)) {
            Fail("injectrows per-row cache copy: " + error);
          }
          if (!batch_session.CopyKvCacheForTest(layer, &bat_k, &bat_v,
                                                &error)) {
            Fail("injectrows batched cache copy: " + error);
          }
          const double rk = RelL2(row_k, bat_k);
          const double rv = RelL2(row_v, bat_v);
          if (OrInf(rk) > rel_k) {
            rel_k = OrInf(rk);
          }
          if (OrInf(rv) > rel_v) {
            rel_v = OrInf(rv);
          }
          if (!(rk <= 1.0e-4) || !(rv <= 1.0e-4)) {
            cache_ok = false;
          }
        }
      }
      const std::size_t n_logit_rows =
          static_cast<std::size_t>(kNew) * draft->config.vocab_unpadded;
      std::vector<float> a_logits(n_logit_rows);
      std::vector<float> b_logits(n_logit_rows);
      std::vector<std::uint32_t> a_ids(kNew);
      std::vector<std::uint32_t> b_ids(kNew);
      superroc::models::InkDsparkBlockStats a_stats;
      superroc::models::InkDsparkBlockStats b_stats;
      double a_s = 0.0;
      double b_s = 0.0;
      if (!row_session.DraftBlock(n, id_last, kNew, a_ids.data(), &a_stats,
                                  a_logits.data(), &a_s, &error)) {
        Fail("injectrows per-row draft: " + error);
      }
      if (!batch_session.DraftBlock(n, id_last, kNew, b_ids.data(), &b_stats,
                                    b_logits.data(), &b_s, &error)) {
        Fail("injectrows batched draft: " + error);
      }
      const bool ids_same = std::memcmp(a_ids.data(), b_ids.data(),
                                        kNew * sizeof(std::uint32_t)) == 0;
      bool ok = false;
      if (tol_mode) {
        ok = ids_same && cache_ok;
      } else {
        const bool logits_same = std::memcmp(a_logits.data(), b_logits.data(),
                                             n_logit_rows * sizeof(float)) == 0;
        ok = ids_same && logits_same;
      }
      inject_ok = inject_ok && ok;
      if (tol_mode) {
        std::cout << "INKDSP injectrows tol N=" << n
                  << " ids_same=" << (ids_same ? 1 : 0) << " rel_l2_k=" << rel_k
                  << " rel_l2_v=" << rel_v << " pass=" << (ok ? 1 : 0)
                  << " ids=";
      } else {
        const bool logits_same = std::memcmp(a_logits.data(), b_logits.data(),
                                             n_logit_rows * sizeof(float)) == 0;
        std::cout << "INKDSP injectrows N=" << n
                  << " ids_same=" << (ids_same ? 1 : 0)
                  << " logits_same=" << (logits_same ? 1 : 0)
                  << " pass=" << (ok ? 1 : 0) << " ids=";
      }
      for (std::uint32_t j = 0; j < kNew; ++j) {
        if (j != 0) {
          std::cout << ",";
        }
        std::cout << a_ids[j];
      }
      std::cout << "\n";
      std::cout.flush();
    }
    if (!inject_ok) {
      Fail("injectrows state differs between per-row and batched inject");
    }
    std::cout << "INKDSP injectrows PASS ns=";
    for (std::size_t i = 0; i < ns.size(); ++i) {
      if (i != 0) {
        std::cout << ",";
      }
      std::cout << ns[i];
    }
    std::cout << "\n";
    std::cout.flush();
  }

  const std::uint32_t limit = EnvU32("SUPERROC_INK_GPU_BLOCKS", 0);
  const std::size_t n_logit =
      static_cast<std::size_t>(kNew) * draft->config.vocab_unpadded;
  std::vector<float> cpu_logits(n_logit);
  std::vector<float> gpu_logits(n_logit);
  std::vector<std::uint32_t> cpu_ids(kNew);
  std::vector<std::uint32_t> gpu_ids(kNew);

  superroc::models::InkDsparkGpuSession gpu(*draft, *head);
  std::cout << "INKDSP exact=" << (gpu.exact_dot() ? 1 : 0)
            << " vocab=" << draft->config.vocab_unpadded << " limit=" << limit
            << "\n";
  std::cout << "INKDSP fold=" << (gpu.folded_head() ? 1 : 0)
            << " basis_bf16=" << (gpu.basis_bf16() ? 1 : 0)
            << " basis_s=" << gpu.basis_seconds() << "\n";
  std::cout.flush();

  std::uint32_t blocks = 0;
  std::uint32_t id_miss = 0;
  double rel_sum = 0.0;
  double rel_max = 0.0;
  double gpu_seconds = 0.0;
  double cpu_seconds = 0.0;
  double first_gpu = -1.0;
  double warm_gpu = -1.0;
  std::uint32_t full_window = 0;
  bool failed = false;

  for (std::uint32_t s = 0; s < 3; ++s) {
    char name[32];
    std::snprintf(name, sizeof(name), "seq%03u.gold", s);
    const Gold gold = ReadGold(fs::path(tap_dir) / name);
    std::snprintf(name, sizeof(name), "seq%03u.inkt", s);
    std::vector<superroc::models::InkDsparkTapRecord> records;
    if (!superroc::models::LoadInkDsparkTapFile(fs::path(tap_dir) / name,
                                                draft->config.hidden, 4,
                                                &records, &error)) {
      Fail(error);
    }
    if (records.size() + 1 != gold.ids.size()) {
      Fail("tap length disagrees with gold");
    }
    superroc::models::InkDsparkSession cpu(*draft, *head);
    gpu.Reset();
    std::cout << "INKDSP seq=" << s << " id=" << gold.id
              << " prompt=" << gold.prompt_len << " taps=" << records.size()
              << "\n";
    std::cout.flush();

    for (std::uint32_t i = 0; i < records.size(); ++i) {
      float cpu_anchor = 0.0F;
      float gpu_anchor = 0.0F;
      if (!cpu.Inject(i, records[i].taps.data(), &cpu_anchor, &error)) {
        Fail(error);
      }
      if (!gpu.Inject(i, records[i].taps.data(), &gpu_anchor, &error)) {
        Fail(error);
      }
      const std::uint32_t pos0 = i + 1U;
      const std::uint32_t future =
          static_cast<std::uint32_t>(gold.ids.size()) - pos0;
      if (pos0 < gold.prompt_len || future < 2U) {
        continue;
      }
      if (limit != 0 && blocks >= limit) {
        break;
      }
      superroc::models::InkDsparkBlockStats cpu_stats;
      superroc::models::InkDsparkBlockStats gpu_stats;
      const auto tc = std::chrono::steady_clock::now();
      if (!cpu.DraftBlock(pos0, gold.ids[i], kNew, cpu_ids.data(), &cpu_stats,
                          &error, cpu_logits.data())) {
        Fail(error);
      }
      cpu_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tc)
              .count();
      double one_gpu = 0.0;
      if (!gpu.DraftBlock(pos0, gold.ids[i], kNew, gpu_ids.data(), &gpu_stats,
                          gpu_logits.data(), &one_gpu, &error)) {
        Fail(error);
      }
      gpu_seconds += one_gpu;
      if (first_gpu < 0.0) {
        first_gpu = one_gpu;
      }
      if (blocks == 8) {
        warm_gpu = one_gpu;
      }
      bool ids_ok = true;
      for (std::uint32_t j = 0; j < kNew; ++j) {
        if (cpu_ids[j] != gpu_ids[j]) {
          ids_ok = false;
          break;
        }
      }
      const double rel = RelL2(cpu_logits, gpu_logits);
      if (!ids_ok) {
        ++id_miss;
      }
      rel_sum += rel;
      if (OrInf(rel) > rel_max) {
        rel_max = OrInf(rel);
      }
      if (future >= kNew) {
        ++full_window;
      }
      ++blocks;
      // Gate is ids equal and rel L2 <= 1e-3. Keep going after a miss so
      // the block mean and the miss count cover the requested slice.
      if (!ids_ok || rel > 1.0e-3 || blocks % 16U == 0U) {
        if (blocks % 16U == 0U || id_miss <= 8) {
          std::cout << "INKDSP block=" << blocks << " seq=" << s
                    << " pos0=" << pos0 << " ids_ok=" << (ids_ok ? 1 : 0)
                    << " rel_l2=" << rel << " gpu_s=" << one_gpu << " cpu_ids=";
          for (std::uint32_t j = 0; j < kNew; ++j) {
            if (j != 0) {
              std::cout << ",";
            }
            std::cout << cpu_ids[j];
          }
          std::cout << " gpu_ids=";
          for (std::uint32_t j = 0; j < kNew; ++j) {
            if (j != 0) {
              std::cout << ",";
            }
            std::cout << gpu_ids[j];
          }
          std::cout << "\n";
          std::cout.flush();
        }
      }
    }
    if (failed || (limit != 0 && blocks >= limit)) {
      break;
    }
  }

  const double mean_ms =
      blocks == 0 ? 0.0 : (gpu_seconds / static_cast<double>(blocks)) * 1000.0;
  const double mean_rel =
      blocks == 0 ? 0.0 : rel_sum / static_cast<double>(blocks);
  std::cout << "INKDSP blocks=" << blocks << " full_window=" << full_window
            << " id_miss=" << id_miss << " rel_l2_max=" << rel_max
            << " rel_l2_mean=" << mean_rel << " gpu_ms_mean=" << mean_ms
            << " gpu_ms_first=" << (first_gpu * 1000.0)
            << " gpu_ms_warm=" << (warm_gpu * 1000.0) << " cpu_s_mean="
            << (blocks == 0 ? 0.0 : cpu_seconds / static_cast<double>(blocks))
            << " exact=" << (gpu.exact_dot() ? 1 : 0) << "\n";
  superroc::models::InkDsparkGpuTimes times;
  gpu.CopyTimes(&times);
  auto row = [](const char* name, double ms) {
    std::printf("INKDSP group=%s ms=%.6f\n", name, ms);
  };
  row("tap_fusion", times.tap_fusion_ms);
  row("embed_mask", times.embed_mask_ms);
  for (int layer = 0; layer < 3; ++layer) {
    char name[32];
    std::snprintf(name, sizeof(name), "layer%d_proj", layer);
    row(name, times.proj_ms[layer]);
    std::snprintf(name, sizeof(name), "layer%d_attn", layer);
    row(name, times.attn_ms[layer]);
    std::snprintf(name, sizeof(name), "layer%d_oproj", layer);
    row(name, times.oproj_ms[layer]);
    std::snprintf(name, sizeof(name), "layer%d_ffn", layer);
    row(name, times.ffn_ms[layer]);
  }
  row("out_norm", times.out_norm_ms);
  row("head", times.head_ms);
  row("markov", times.markov_ms);
  row("corr", times.corr_ms);
  row("top1", times.top_ms);
  double group_sum = times.embed_mask_ms + times.out_norm_ms + times.head_ms +
                     times.markov_ms + times.corr_ms + times.top_ms;
  for (int layer = 0; layer < 3; ++layer) {
    group_sum += times.proj_ms[layer] + times.attn_ms[layer] +
                 times.oproj_ms[layer] + times.ffn_ms[layer];
  }
  std::printf("INKDSP group=sum ms=%.6f block_ms=%.6f blocks=%u injects=%u\n",
              group_sum, times.block_ms, times.blocks, times.injects);
  superroc::models::InkDsparkGemmStat gemm_rows[24];
  int n_gemm = 0;
  gpu.CopyGemmStats(gemm_rows, &n_gemm);
  double layer_bytes = 0.0;
  double layer_ms = 0.0;
  for (int i = 0; i < n_gemm; ++i) {
    const superroc::models::InkDsparkGemmStat& row = gemm_rows[i];
    std::printf("INKDSP gemm=%s M=%d N=%d K=%d bytes=%.0f ms=%.6f GBps=%.2f\n",
                row.name, row.m, row.n, row.k, row.bytes, row.ms, row.gbps);
    if (std::strcmp(row.name, "head") != 0) {
      layer_bytes += row.bytes;
      layer_ms += row.ms;
    }
  }
  const double layer_gbps =
      layer_ms > 0.0 ? (layer_bytes / (layer_ms * 1.0e6)) : 0.0;
  std::printf(
      "INKDSP layers bytes=%.0f ms=%.6f GBps=%.2f basis=%s basis_bytes=%llu "
      "gemm=%s attn_grid=192 attn_block=32\n",
      layer_bytes, layer_ms, layer_gbps, gpu.basis_name(),
      static_cast<unsigned long long>(gpu.basis_bytes()), gpu.gemm_name());
  const bool gate = !failed && blocks > 0 && id_miss == 0 && rel_max <= 1.0e-3;
  if (!gate) {
    std::cout << "INKDSP-FAIL id_miss=" << id_miss << " rel_l2_max=" << rel_max
              << " blocks=" << blocks << "\n";
    return 1;
  }
  std::cout << "INKDSP-OK\n";
  std::cout << "INKDSP-OK\n";
  std::cout << "INKDSP-OK\n";
  std::cout << "INKDSP-OK\n";
  std::cout << "INKDSP-OK\n";
  return 0;
}
