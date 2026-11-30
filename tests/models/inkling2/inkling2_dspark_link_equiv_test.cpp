// Per-link rows against the chained block rows over consecutive positions.
// Needs the draft sidecar and the target model:
//   inkling2_dspark_link_equiv_test <drafter.gguf> <target.gguf>
// (or SUPERROC_INK_DSPARK_GGUF / SUPERROC_INK_GGUF). Exit 77 when a path is
// missing. For 20 consecutive draft positions the test chains DraftLink
// greedily (next input is the argmax of the row just drawn) and compares
// with DraftBlock ids plus host logits at the same position. Ids must match;
// the per-link max abs logit difference is reported.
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
constexpr std::uint32_t kSteps = 20;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_link_equiv_test: " << msg << "\n";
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

std::uint32_t ArgMax(const float* row, std::uint32_t vocab) {
  std::uint32_t best = 0;
  float best_value = row[0];
  for (std::uint32_t v = 1; v < vocab; ++v) {
    if (row[v] > best_value) {
      best_value = row[v];
      best = v;
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  // Same basis/fuse/gemm switches the draft backend forces. Graph capture
  // stays off so every block is a direct launch: replays record no events
  // and consecutive positions would otherwise overflow the event pool.
  ::setenv("SUPERROC_INK_GPU_BASIS", "f16", 1);
  ::setenv("SUPERROC_INK_GPU_FUSE", "0", 1);
  ::setenv("SUPERROC_INK_GPU_GEMM", "fp32", 1);
  ::setenv("SUPERROC_INK_GPU_GRAPH", "0", 1);
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  if (draft_path.empty() || target_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_link_equiv_test: need drafter, target\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dspark_link_equiv_test: a path is missing\n";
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
  const std::uint32_t block_size = draft->config.block_size;
  if (block_size < 2) {
    Fail("block size is too small");
  }
  const std::uint32_t n_links = block_size - 1U;
  const std::size_t width = 4U * static_cast<std::size_t>(hidden);

  // Deterministic synthetic taps and token ids for the whole run.
  const std::uint32_t total_rows = kPrimeRows + kSteps;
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

  std::unique_ptr<superroc::models::InkDsparkGpuSession> greedy;
  std::unique_ptr<superroc::models::InkDsparkGpuSession> linked;
  try {
    greedy =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
    linked =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
  } catch (const std::exception& ex) {
    Fail(std::string("create session: ") + ex.what());
  }
  for (std::uint32_t pos = 0; pos < kPrimeRows; ++pos) {
    for (const auto session : {greedy.get(), linked.get()}) {
      if (!session->Inject(pos,
                           taps.data() + static_cast<std::size_t>(pos) * width,
                           nullptr, &error)) {
        Fail("prime inject: " + error);
      }
    }
  }

  std::vector<std::uint32_t> block_ids(n_links);
  std::vector<float> block_rows(static_cast<std::size_t>(n_links) * vocab);
  std::vector<float> link_row(vocab);
  std::vector<double> per_link_max(n_links, 0.0);
  double overall_max = 0.0;
  bool ids_equal = true;

  std::vector<std::uint32_t> discard(n_links);
  for (std::uint32_t step = 0; step < kSteps; ++step) {
    const std::uint32_t pos = kPrimeRows + step;
    const std::uint32_t anchor = tokens[pos - 1U];
    if (!greedy->DraftBlock(pos, anchor, n_links, block_ids.data(), nullptr,
                            block_rows.data(), nullptr, &error, nullptr)) {
      Fail("DraftBlock at pos " + std::to_string(pos) + ": " + error);
    }
    // The per-link path keeps the device event pool across calls while the
    // chained path resets it per block, so a throwaway block keeps the
    // second session under the pool limit across the consecutive positions.
    if (!linked->DraftBlock(pos, anchor, n_links, discard.data(), nullptr,
                            nullptr, nullptr, &error, nullptr)) {
      Fail("reset block at pos " + std::to_string(pos) + ": " + error);
    }
    for (std::uint32_t link = 0; link < n_links; ++link) {
      if (discard[link] != block_ids[link]) {
        std::cerr << "pos " << pos << " session mismatch link=" << link << "\n";
        ids_equal = false;
      }
    }
    std::uint32_t id_prev = anchor;
    for (std::uint32_t link = 0; link < n_links; ++link) {
      if (!linked->DraftLink(pos, id_prev, link, link_row.data(), &error)) {
        Fail("DraftLink at pos " + std::to_string(pos) + " link " +
             std::to_string(link) + ": " + error);
      }
      const std::uint32_t link_id = ArgMax(link_row.data(), vocab);
      if (link_id != block_ids[link]) {
        std::cerr << "pos " << pos << " link " << link
                  << " id mismatch block=" << block_ids[link]
                  << " link=" << link_id << "\n";
        ids_equal = false;
      }
      const float* want =
          block_rows.data() + static_cast<std::size_t>(link) * vocab;
      double step_link_max = 0.0;
      for (std::uint32_t v = 0; v < vocab; ++v) {
        const float a = link_row[v];
        const float b = want[v];
        if (!std::isfinite(a) || !std::isfinite(b)) {
          Fail("non-finite logit at pos " + std::to_string(pos));
        }
        const double diff = static_cast<double>(std::abs(a - b));
        if (diff > step_link_max) {
          step_link_max = diff;
        }
      }
      if (step_link_max > per_link_max[link]) {
        per_link_max[link] = step_link_max;
      }
      if (step_link_max > overall_max) {
        overall_max = step_link_max;
      }
      id_prev = link_id;
    }
    if (step + 1U < kSteps) {
      for (const auto session : {greedy.get(), linked.get()}) {
        if (!session->Inject(
                pos, taps.data() + static_cast<std::size_t>(pos) * width,
                nullptr, &error)) {
          Fail("advance inject: " + error);
        }
      }
    }
  }

  std::cout << "LINK-EQUIV steps=" << kSteps << " links=" << n_links
            << " ids=" << (ids_equal ? "eq" : "MISMATCH") << "\n";
  for (std::uint32_t link = 0; link < n_links; ++link) {
    std::cout << "LINK-EQUIV link=" << link
              << " max_abs_diff=" << per_link_max[link] << "\n";
  }
  std::cout << "LINK-EQUIV overall_max_abs_diff=" << overall_max << "\n";
  if (!ids_equal) {
    Fail("link ids differ from block ids");
  }
  std::cout << "PASS inkling2_dspark_link_equiv_test\n";
  return 0;
}
