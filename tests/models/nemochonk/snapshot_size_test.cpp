// Sizes of saved NemoChonk conversations: the formula against sizes a server
// logged, and against the memory that the automatic cache may take.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/cli/serve/nemochonk_snapshot_size.hpp"
#include "src/cli/serve/snapshot_budget.hpp"
#include "src/cli/serve/text_model_runner.hpp"

namespace {

using superroc::models::nemochonk::NemoChonkConfig;
using superroc::models::nemochonk::NemoChonkMixerKind;
using superroc::server::NemochonkSnapshotEstimate;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

/// The 95B file: 41 blocks, of which these are sparse attention. The last one
/// belongs to the prediction head.
NemoChonkConfig Config(bool prediction_rows) {
  NemoChonkConfig c;
  c.block_count = 41;
  c.trunk_block_count = 40;
  c.hidden_size = 3072;
  c.vocab_size = 262144;
  c.key_length = 256;
  c.value_length = 256;
  c.indexer_key_length = 128;
  c.ssm_conv_kernel = 4;
  c.ssm_group_count = 24;
  c.ssm_state_size = 128;
  c.ssm_inner_size = 1536;
  c.hyper_connection_count = 3;
  c.layers.resize(41);
  for (const int block : {3, 7, 12, 17, 22, 27, 32, 36, 40})
    c.layers[block].mixer = NemoChonkMixerKind::kDsa;
  if (!prediction_rows)
    c.block_count = 40;
  return c;
}

}  // namespace

int main() {
  // Three sizes from the log of a server without drafting.
  const auto plain = Config(false);
  for (const auto& [tokens, bytes] :
       {std::pair{14336UL, 179540096UL}, std::pair{47104UL, 515084416UL},
        std::pair{63835UL, 686409856UL}}) {
    const auto size = NemochonkSnapshotEstimate(plain, tokens, 262144);
    Expect(size == bytes, std::to_string(tokens) + " tokens take " +
                              std::to_string(bytes) + " bytes, not " +
                              std::to_string(size));
  }
  // With the prediction rows: 11,520 bytes a token over 33 MB. The automatic
  // cache holds conversations that fill each of these contexts.
  const auto drafting = Config(true);
  constexpr std::size_t automatic =
      superroc::server::TextRunnerRamCacheOptions::kAutomaticMaxBytes;
  for (const auto& [context, conversations] :
       {std::pair{8192UL, 200UL}, std::pair{65536UL, 40UL},
        std::pair{262144UL, 11UL}}) {
    const auto size = NemochonkSnapshotEstimate(drafting, context, 262144);
    Expect(size - NemochonkSnapshotEstimate(drafting, 0, 262144) ==
               context * 11520,
           "every token adds the rows of nine blocks");
    Expect(automatic / size >= conversations,
           std::to_string(context) + " tokens: " +
               std::to_string(automatic / size) + " conversations fit");
  }
  // A machine with 6 GiB free under a floor of 20 GiB keeps one that fills 8K
  // tokens.
  constexpr std::uint64_t gib = 1ULL << 30;
  const superroc::server::SnapshotFloor floor{
      .bytes = 20 * gib,
      .minimum =
          superroc::server::SnapshotMinimumBytes(NemochonkSnapshotEstimate(
              drafting, superroc::server::kShortConversationTokens, 262144))};
  Expect(floor.minimum == superroc::server::kSnapshotMinimumBytes,
         "a short conversation is smaller than the default minimum");
  const auto busy = superroc::server::MeasureSnapshotCache(
      NemochonkSnapshotEstimate(drafting, 8192, 262144), automatic, floor,
      6 * gib);
  Expect(busy.below_floor && busy.conversations >= 1,
         "a busy machine keeps a conversation of 8K tokens");
  std::cout << "PASS\n";
  return 0;
}
