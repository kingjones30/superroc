// Shortlist head: SUPERROC_INK_DSPARK_SHORTLIST=1 keeps the 64K text
// tokens with the largest markov_w1 row norms and drafts only from them.
// Needs the draft sidecar and the target model:
//   inkling2_dspark_shortlist_test <drafter.gguf> <target.gguf>
// (or SUPERROC_INK_DSPARK_GGUF / SUPERROC_INK_GGUF). Exit 77 when a path is
// missing. Gates: the list is sorted, unique, in-vocab and deterministic
// across sessions; DraftBlock ids are real vocab ids; sampled device rows
// pass the verifier's row checks (unique, in vocab, finite, sum 1, q > 0).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"

namespace {

namespace fs = std::filesystem;

constexpr int kSkipped = 77;
constexpr std::uint32_t kPrimeRows = 16;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_shortlist_test: " << msg << "\n";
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

}  // namespace

int main(int argc, char** argv) {
  ::setenv("SUPERROC_INK_GPU_BASIS", "f16", 1);
  ::setenv("SUPERROC_INK_GPU_FUSE", "0", 1);
  ::setenv("SUPERROC_INK_GPU_GEMM", "fp32", 1);
  ::setenv("SUPERROC_INK_GPU_GRAPH", "0", 1);
  ::setenv("SUPERROC_INK_DSPARK_SHORTLIST", "1", 1);
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  if (draft_path.empty() || target_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_shortlist_test: need drafter, target\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dspark_shortlist_test: a path is missing\n";
    return kSkipped;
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

  const std::uint32_t hidden = draft->config.hidden;
  const std::uint32_t vocab = draft->config.vocab_unpadded;
  const std::size_t width = 4U * static_cast<std::size_t>(hidden);

  std::unique_ptr<superroc::models::InkDsparkGpuSession> session;
  std::unique_ptr<superroc::models::InkDsparkGpuSession> session2;
  try {
    session =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
    session2 =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
  } catch (const std::exception& ex) {
    Fail(std::string("create session: ") + ex.what());
  }
  if (!session->shortlist()) {
    Fail("shortlist switch did not engage");
  }
  const std::uint32_t want_n = std::min<std::uint32_t>(65536U, vocab);
  if (session->logit_row_width() != want_n) {
    Fail("row width is not the shortlist width");
  }
  const std::uint32_t* map = session->shortlist_host();
  const std::uint32_t* map2 = session2->shortlist_host();
  if (map == nullptr || map2 == nullptr) {
    Fail("shortlist host map is null");
  }
  for (std::uint32_t i = 0; i < want_n; ++i) {
    if (map[i] >= vocab) {
      Fail("shortlist id out of vocab");
    }
    if (i > 0 && map[i] <= map[i - 1U]) {
      Fail("shortlist is not sorted unique");
    }
    if (map[i] != map2[i]) {
      Fail("shortlist differs across sessions");
    }
  }
  std::cout << "SHORTLIST n=" << want_n << " first=" << map[0]
            << " last=" << map[want_n - 1U] << " sorted_unique=1\n";

  const std::uint32_t total_rows = kPrimeRows + 1;
  std::vector<float> taps(static_cast<std::size_t>(total_rows) * width);
  {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (float& value : taps) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      value = static_cast<float>((state >> 33) % 2000) / 1000.0F - 1.0F;
    }
  }
  std::vector<std::uint32_t> tokens(total_rows);
  for (std::uint32_t i = 0; i < total_rows; ++i) {
    tokens[i] = 100 + (i * 7919U) % (vocab - 1000U);
  }
  for (std::uint32_t pos = 0; pos < kPrimeRows; ++pos) {
    if (!session->Inject(pos,
                         taps.data() + static_cast<std::size_t>(pos) * width,
                         nullptr, &error)) {
      Fail("prime inject: " + error);
    }
  }

  const std::uint32_t pos = kPrimeRows;
  const std::uint32_t anchor = tokens[pos - 1U];
  for (std::uint32_t n_new : {1U, 3U, 7U}) {
    std::vector<std::uint32_t> ids(n_new);
    std::vector<float> rows(static_cast<std::size_t>(n_new) * want_n);
    if (!session->DraftBlock(pos, anchor, n_new, ids.data(), nullptr,
                             rows.data(), nullptr, &error, nullptr)) {
      Fail("DraftBlock n_new=" + std::to_string(n_new) + ": " + error);
    }
    for (std::uint32_t link = 0; link < n_new; ++link) {
      if (ids[link] >= vocab) {
        Fail("draft id out of vocab");
      }
      // The reported id must be the argmax of the short row, mapped back.
      const float* row = rows.data() + static_cast<std::size_t>(link) * want_n;
      std::uint32_t best = 0;
      for (std::uint32_t v = 1; v < want_n; ++v) {
        if (!std::isfinite(row[v])) {
          Fail("non-finite short logit");
        }
        if (row[v] > row[best]) {
          best = v;
        }
      }
      if (map[best] != ids[link]) {
        Fail("draft id is not the mapped short argmax");
      }
    }
    std::cout << "SHORTLIST greedy n_new=" << n_new << " ids_ok=1\n";
  }

  // Sampled device rows pass the verifier's row checks on real ids.
  {
    const std::uint32_t count = 3;
    const std::uint32_t top_k = 16;
    const float uniforms[3] = {0.13F, 0.71F, 0.37F};
    std::vector<std::uint32_t> toks(count);
    std::vector<std::uint32_t> sids(static_cast<std::size_t>(count) * top_k);
    std::vector<float> probs(static_cast<std::size_t>(count) * top_k);
    if (!session->DraftSampledDevice(pos, anchor, count, 1.0F, uniforms, top_k,
                                     toks.data(), sids.data(), probs.data(),
                                     &error)) {
      Fail(std::string("DraftSampledDevice: ") + error);
    }
    for (std::uint32_t link = 0; link < count; ++link) {
      double sum = 0.0;
      bool seen_drawn = false;
      // The device maps short indexes back to real token ids, so the row is
      // in draw order, not sorted: the verifier's checks need unique ids in
      // vocab, finite nonneg probs summing to 1, and the drawn token present.
      for (std::uint32_t i = 0; i < top_k; ++i) {
        const std::uint32_t id =
            sids[static_cast<std::size_t>(link) * top_k + i];
        const float p = probs[static_cast<std::size_t>(link) * top_k + i];
        if (id >= vocab) {
          Fail("sampled id out of vocab");
        }
        for (std::uint32_t j = 0; j < i; ++j) {
          if (sids[static_cast<std::size_t>(link) * top_k + j] == id) {
            Fail("sampled ids not unique");
          }
        }
        if (!std::isfinite(p) || p < 0.0F) {
          Fail("sampled prob not finite nonneg");
        }
        sum += p;
        if (id == toks[link]) {
          seen_drawn = true;
        }
      }
      if (std::abs(sum - 1.0) > 1e-5) {
        Fail("sampled row sum is not 1");
      }
      if (!seen_drawn) {
        Fail("drawn token missing from its row");
      }
    }
    std::cout << "SHORTLIST sampled rows_ok=1\n";
  }
  std::cout << "PASS inkling2_dspark_shortlist_test\n";
  return 0;
}
