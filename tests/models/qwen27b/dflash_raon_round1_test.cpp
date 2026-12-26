// Run the Raon-1-mini DFlash drafter through Super ROC's DFlash executor on
// the reference fork's round-1 target features and compare the drafted ids,
// the per-position logit top-8 and the selector candidate sets against the
// fork dump. The drafter's target is only a GGUF here, so the tied token
// embedding and LM head come from it through CreateWithSharedTarget.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

constexpr int kSkipped = 77;

// Fork round 1: 37 injected rows, then an anchor at position 37 with a
// four-slot block (anchor + three masks); the selector walks slots 1..3.
constexpr std::uint32_t kAnchorToken = 171038;
constexpr std::uint32_t kAnchorPosition = 37;
constexpr std::uint32_t kDraftCount = 3;
constexpr std::uint32_t kFeatureRows = 37;
const std::array<std::uint32_t, 3> kForkDrafted{1826, 3623, 7341};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

struct Dump2D {
  std::int64_t ne0{0};
  std::int64_t ne1{0};
  std::vector<float> data;
};

/// Reads the fork's dump format: four little-endian int64 dimensions followed
/// by ne0 * ne1 little-endian f32 values (ne2 == ne3 == 1).
[[nodiscard]] Dump2D ReadDump2D(const std::filesystem::path& path) {
  std::error_code code;
  const auto size = std::filesystem::file_size(path, code);
  Expect(!code, "cannot stat dump " + path.string());
  std::ifstream file(path, std::ios::binary);
  Expect(file.good(), "cannot open dump " + path.string());
  std::array<std::int64_t, 4> shape{};
  file.read(reinterpret_cast<char*>(shape.data()), sizeof(shape));
  Expect(file.good(), "cannot read dump header " + path.string());
  Expect(shape[0] > 0 && shape[1] > 0 && shape[2] == 1 && shape[3] == 1,
         "dump is not a 2-D f32 tensor " + path.string());
  const auto count = static_cast<std::uint64_t>(shape[0]) *
                     static_cast<std::uint64_t>(shape[1]);
  Expect(size == sizeof(shape) + count * sizeof(float),
         "dump size does not match its header " + path.string());
  Dump2D out{.ne0 = shape[0],
             .ne1 = shape[1],
             .data = std::vector<float>(static_cast<std::size_t>(count))};
  file.read(reinterpret_cast<char*>(out.data.data()),
            static_cast<std::streamsize>(out.data.size() * sizeof(float)));
  Expect(file.good(), "cannot read dump payload " + path.string());
  return out;
}

struct TopEntry {
  float score{0.0F};
  std::uint32_t id{0};
};

/// Descending top-k with the fork dump's tie behaviour (first id wins).
[[nodiscard]] std::vector<TopEntry> TopEntries(const float* row,
                                               std::size_t count,
                                               std::size_t k) {
  std::vector<TopEntry> top;
  top.reserve(k + 1);
  for (std::size_t index = 0; index < count; ++index) {
    const float value = row[index];
    if (!std::isfinite(value)) {
      continue;
    }
    if (top.size() == k && !(value > top.back().score)) {
      continue;
    }
    const TopEntry entry{value, static_cast<std::uint32_t>(index)};
    const auto position =
        std::upper_bound(top.begin(), top.end(), entry,
                         [](const TopEntry& lhs, const TopEntry& rhs) {
                           return lhs.score > rhs.score;
                         });
    top.insert(position, entry);
    if (top.size() > k) {
      top.pop_back();
    }
  }
  return top;
}

[[nodiscard]] std::size_t SetOverlap(std::vector<std::uint32_t> lhs,
                                     std::vector<std::uint32_t> rhs) {
  std::sort(lhs.begin(), lhs.end());
  std::sort(rhs.begin(), rhs.end());
  std::size_t matches = 0;
  std::size_t a = 0;
  std::size_t b = 0;
  while (a < lhs.size() && b < rhs.size()) {
    if (lhs[a] == rhs[b]) {
      ++matches;
      ++a;
      ++b;
    } else if (lhs[a] < rhs[b]) {
      ++a;
    } else {
      ++b;
    }
  }
  return matches;
}

[[nodiscard]] std::vector<std::uint32_t> Ids(const std::vector<TopEntry>& top) {
  std::vector<std::uint32_t> ids;
  ids.reserve(top.size());
  for (const auto& entry : top) {
    ids.push_back(entry.id);
  }
  return ids;
}

void PrintTop(std::string_view label, const std::vector<TopEntry>& top) {
  std::cout << label;
  for (const auto& entry : top) {
    std::cout << ' ' << entry.id << ':' << entry.score;
  }
  std::cout << '\n';
}

const char* EnvOrNull(const char* name) {
  return superroc::core::GetEnv(name);
}

}  // namespace

int main(int argc, const char* const* argv) {
  try {
    const char* target_path =
        argc > 1 ? argv[1] : EnvOrNull("RAON1_TARGET_MODEL");
    const char* dflash_path =
        argc > 2 ? argv[2] : EnvOrNull("RAON1_DFLASH_MODEL");
    const char* round1_path =
        argc > 3 ? argv[3] : EnvOrNull("RAON1_DFLASH_ROUND1");
    if (target_path == nullptr || dflash_path == nullptr ||
        round1_path == nullptr) {
      std::cout << "raon1_dflash_round1_test: skipped "
                   "(pass target GGUF, drafter GGUF and the round-1 dump "
                   "directory)\n";
      return kSkipped;
    }
    const std::filesystem::path round1(round1_path);

    std::string error;
    auto target_owner =
        superroc::core::GgufReader::OpenFile(target_path, &error);
    Expect(target_owner != nullptr, error);
    auto dflash_owner =
        superroc::core::GgufReader::OpenFile(dflash_path, &error);
    Expect(dflash_owner != nullptr, error);
    std::shared_ptr<const superroc::core::GgufReader> target_reader(
        std::move(target_owner));
    std::shared_ptr<const superroc::core::GgufReader> dflash_reader(
        std::move(dflash_owner));

    auto model = superroc::hip::QwenDFlashGpuModel::CreateWithSharedTarget(
        dflash_reader, target_reader, &error);
    Expect(model != nullptr, error);
    Expect(!model->HasTargetModel(),
           "a shared-target drafter has no resident target model");
    const auto& df_cfg = model->GetDFlashConfig();
    const std::size_t feature_width =
        df_cfg.EncoderInputWidth(model->GetConfig().hidden_size);
    std::cout << "R8 drafter hidden " << model->GetConfig().hidden_size
              << " vocab " << model->GetConfig().vocab_size << " taps "
              << df_cfg.target_layer_ids.size() << " target_hidden "
              << df_cfg.target_hidden_size << " feature_width " << feature_width
              << " block_size " << df_cfg.block_size << " mask "
              << df_cfg.mask_token_id << '\n';
    Expect(feature_width == 5U * 10240U,
           "the Raon-1 target feature width is 5 x 10240");
    Expect(model->GetWeights().token_embedding.data != nullptr &&
               model->GetWeights().output.data != nullptr,
           "shared target embedding and head are packed");

    auto executor =
        superroc::hip::QwenDFlashGpuExecutor::Create(model, 512, &error);
    Expect(executor != nullptr, error);
    Expect(executor->GetTargetFeaturesSize() == feature_width,
           "executor feature width follows the drafter keys");

    // Round-1 features: two chunks (33 rows + 4 rows), each row already the
    // 5-tap concatenation in tap order.
    const auto features_head = ReadDump2D(round1 / "features-00-features.bin");
    const auto features_tail = ReadDump2D(round1 / "features-01-features.bin");
    Expect(static_cast<std::size_t>(features_head.ne0) == feature_width &&
               features_head.ne1 == 33,
           "features-00 is 33 rows of the drafter feature width");
    Expect(static_cast<std::size_t>(features_tail.ne0) == feature_width &&
               features_tail.ne1 == 4,
           "features-01 is 4 rows of the drafter feature width");
    std::vector<float> features;
    features.reserve(static_cast<std::size_t>(kFeatureRows) * feature_width);
    features.insert(features.end(), features_head.data.begin(),
                    features_head.data.end());
    features.insert(features.end(), features_tail.data.begin(),
                    features_tail.data.end());
    Expect(features.size() ==
               static_cast<std::size_t>(kFeatureRows) * feature_width,
           "round-1 context is 37 feature rows");

    const auto fork_logits = ReadDump2D(round1 / "round-00-logits.bin");
    Expect(static_cast<std::size_t>(fork_logits.ne0) ==
                   model->GetConfig().vocab_size &&
               fork_logits.ne1 == static_cast<std::int64_t>(kDraftCount),
           "round-00 logits are one row per drafted position");
    // The fork packs each block row into a full hidden-width slot: top-16
    // candidate ids first, then the transition score table.
    const auto fork_lattice = ReadDump2D(round1 / "round-00-lattice.bin");
    Expect(static_cast<std::size_t>(fork_lattice.ne0) ==
                   model->GetConfig().hidden_size &&
               fork_lattice.ne1 == 4,
           "round-00 lattice holds the four block rows");

    Expect(executor->InjectTargetContext(features, 0, kFeatureRows),
           "round-1 target features are injected");
    Expect(executor->GetInjectedContextLength() == kFeatureRows,
           "the injected context ends at the anchor position");

    std::vector<float> trace_logits;
    const superroc::hip::DFlashTrace trace =
        [&trace_logits](std::string_view name, std::span<const float> values) {
          if (name == "logits") {
            trace_logits.assign(values.begin(), values.end());
          }
        };
    std::vector<superroc::tokenization::TokenId> candidate_ids;
    const auto drafted =
        executor->ForwardBlock(kAnchorToken, kAnchorPosition, kDraftCount, 0.0F,
                               {}, nullptr, &candidate_ids, nullptr, trace);
    Expect(drafted.size() == kDraftCount, "three tokens are drafted");
    Expect(trace_logits.size() == static_cast<std::size_t>(kDraftCount) *
                                      model->GetConfig().vocab_size,
           "the trace holds one full-vocabulary logit row per draft");

    std::cout << "R8 drafted";
    for (const auto id : drafted) {
      std::cout << ' ' << id;
    }
    std::cout << " fork";
    for (const auto id : kForkDrafted) {
      std::cout << ' ' << id;
    }
    std::cout << '\n';

    const std::size_t vocab = model->GetConfig().vocab_size;
    std::size_t top8_overlap = 0;
    std::size_t candidate_overlap = 0;
    double max_abs_diff = 0.0;
    double sum_abs_diff = 0.0;
    double top8_max_abs_diff = 0.0;
    for (std::size_t row = 0; row < kDraftCount; ++row) {
      const float* ours = trace_logits.data() + row * vocab;
      const float* fork = fork_logits.data.data() + row * vocab;
      const auto ours_top = TopEntries(ours, vocab, 8);
      const auto fork_top = TopEntries(fork, vocab, 8);
      PrintTop("R8 pos " + std::to_string(row + 1) + " top8 ours", ours_top);
      PrintTop("R8 pos " + std::to_string(row + 1) + " top8 fork", fork_top);
      top8_overlap += SetOverlap(Ids(ours_top), Ids(fork_top));
      for (const auto& entry : fork_top) {
        top8_max_abs_diff = std::max<double>(
            top8_max_abs_diff,
            OrInf(std::abs(static_cast<double>(ours[entry.id]) -
                           static_cast<double>(fork[entry.id]))));
      }
      for (std::size_t index = 0; index < vocab; ++index) {
        const double diff = std::abs(static_cast<double>(ours[index]) -
                                     static_cast<double>(fork[index]));
        max_abs_diff = std::max(max_abs_diff, OrInf(diff));
        sum_abs_diff += diff;
      }

      // Lattice row `row + 1` packs the fork's top-16 candidate ids first.
      const std::size_t top_k = df_cfg.selector_top_k;
      std::vector<std::uint32_t> fork_candidates;
      fork_candidates.reserve(top_k);
      const float* lattice_row =
          fork_lattice.data.data() +
          static_cast<std::size_t>(row + 1) * model->GetConfig().hidden_size;
      for (std::size_t index = 0; index < top_k; ++index) {
        fork_candidates.push_back(
            static_cast<std::uint32_t>(lattice_row[index]));
      }
      std::vector<std::uint32_t> ours_candidates(
          candidate_ids.begin() + static_cast<std::ptrdiff_t>(row * top_k),
          candidate_ids.begin() +
              static_cast<std::ptrdiff_t>((row + 1) * top_k));
      const std::size_t matches = SetOverlap(ours_candidates, fork_candidates);
      candidate_overlap += matches;
      std::cout << "R8 pos " << (row + 1) << " candidate_overlap " << matches
                << "/" << top_k << '\n';
    }

    std::cout << "R8 top8_overlap " << top8_overlap << "/" << (kDraftCount * 8)
              << " candidate_overlap " << candidate_overlap << "/"
              << (kDraftCount * df_cfg.selector_top_k) << " max_abs_diff "
              << max_abs_diff << " mean_abs_diff "
              << (sum_abs_diff / (static_cast<double>(kDraftCount) * vocab))
              << " top8_max_abs_diff " << top8_max_abs_diff << '\n';

    Expect(std::equal(drafted.begin(), drafted.end(), kForkDrafted.begin()),
           "drafted ids match the reference fork");
    std::cout << "R8 PASS\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "raon1_dflash_round1_test: " << exception.what() << '\n';
    return 1;
  }
}
