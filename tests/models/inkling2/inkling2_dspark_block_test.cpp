// Load the Inkling DSpark sidecar, borrow the target token
// embedding and output head, inject one recorded tap position, and draft one
// block of 8 rows (7 new tokens). Exit 77 when a path is missing.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"

namespace {

namespace fs = std::filesystem;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_block_test: " << msg << "\n";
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
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  const std::string tap_path = ArgOrEnv(argc, argv, 3, "SUPERROC_INK_TAP_FILE");
  if (draft_path.empty() || target_path.empty() || tap_path.empty()) {
    std::cerr
        << "SKIP inkling2_dspark_block_test: need drafter, target, taps\n";
    return 77;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path) ||
      !fs::is_regular_file(tap_path)) {
    std::cerr << "SKIP inkling2_dspark_block_test: a path is not a file\n";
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

  const auto& cfg = draft->config;
  std::cout << "INKDSP load tensors=" << draft_reader->GetTensorCount()
            << " layers=" << cfg.n_layer << " hidden=" << cfg.hidden
            << " block=" << cfg.block_size << " taps=" << cfg.taps[0] << ","
            << cfg.taps[1] << "," << cfg.taps[2] << "," << cfg.taps[3]
            << " window=" << cfg.runtime_window
            << " vocab=" << cfg.vocab_unpadded << "\n";
  const float* fuse = static_cast<const float*>(draft->fuse.data);
  float w0 = fuse[0];
  float w1 = fuse[1];
  float w2 = fuse[2];
  float w3 = fuse[3];
  const float m = std::max(std::max(w0, w1), std::max(w2, w3));
  w0 = std::exp(w0 - m);
  w1 = std::exp(w1 - m);
  w2 = std::exp(w2 - m);
  w3 = std::exp(w3 - m);
  const float inv = 1.0F / (w0 + w1 + w2 + w3);
  std::cout << "INKDSP fuse0=" << (w0 * inv) << "," << (w1 * inv) << ","
            << (w2 * inv) << "," << (w3 * inv) << "\n";
  std::cout.flush();

  std::vector<superroc::models::InkDsparkTapRecord> records;
  if (!superroc::models::LoadInkDsparkTapFile(tap_path, cfg.hidden, 4, &records,
                                              &error)) {
    Fail(error);
  }
  double tap_sum = 0;
  for (const float value : records[0].taps) {
    tap_sum += value;
  }
  std::cout << "INKDSP taps n_pos=" << records.size()
            << " token0=" << records[0].token_id << " tap_sum=" << tap_sum
            << "\n";
  std::cout.flush();

  superroc::models::InkDsparkSession session(*draft, *head);
  float anchor_sum = 0;
  for (std::uint32_t i = 0; i < records.size(); ++i) {
    if (records[i].token_id >= cfg.vocab_padded) {
      Fail("recorded token id is outside the padded vocab");
    }
    if (!session.Inject(i, records[i].taps.data(), &anchor_sum, &error)) {
      Fail(error);
    }
  }
  std::cout << "INKDSP inject n=" << session.injected()
            << " anchor_sum=" << anchor_sum << "\n";
  std::cout.flush();

  constexpr std::uint32_t kNew = 7;
  std::vector<std::uint32_t> ids(kNew, 0);
  superroc::models::InkDsparkBlockStats stats;
  const auto t0 = std::chrono::steady_clock::now();
  if (!session.DraftBlock(static_cast<std::uint32_t>(records.size()),
                          records.back().token_id, kNew, ids.data(), &stats,
                          &error)) {
    Fail(error);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!std::isfinite(stats.q0_sum) || stats.q0_sum == 0.0F) {
    Fail("layer-0 query sum is not a real matmul");
  }
  if (!std::isfinite(stats.hidden_row1_sum) ||
      !std::isfinite(stats.first_logit) || !std::isfinite(anchor_sum)) {
    Fail("block produced a non-finite value");
  }
  std::cout << "INKDSP block pos0=" << records.size()
            << " id_last=" << records.back().token_id << " n_new=" << kNew
            << " ids=";
  for (std::uint32_t i = 0; i < kNew; ++i) {
    if (i != 0) {
      std::cout << ",";
    }
    std::cout << ids[i];
    if (ids[i] >= cfg.vocab_unpadded) {
      Fail("proposed id is outside the unpadded vocab");
    }
  }
  std::cout << " q0_sum=" << stats.q0_sum
            << " hidden1_sum=" << stats.hidden_row1_sum
            << " logit0=" << stats.first_logit << " seconds=" << seconds
            << "\n";
  std::cout << "INKDSP-OK\n";
  return 0;
}
