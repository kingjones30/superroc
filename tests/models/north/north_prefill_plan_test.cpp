// North Mini Code (cohere2moe) batched prompt pass: host-side planning
// checks (route switch, rows sub-chunking, window edges, layer pattern).
#include "src/models/flint/north_prefill_plan.hpp"

#include <cstdint>
#include <iostream>
#include <string>

#include "src/core/model_config.hpp"
#include "src/models/flint/flint_capture.hpp"

namespace {

int g_failures = 0;

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL north_prefill_plan_test: " << msg << "\n";
    ++g_failures;
  }
}

}  // namespace

int main() {
  using superroc::models::flint::FlintTapSkipRows;
  using superroc::models::flint::NorthPrefillRowsSelected;
  using superroc::models::flint::NorthRowsSubChunk;
  using superroc::models::flint::NorthVisibleBegin;

  // Route switch: only the exact value "1" selects the rows route.
  Expect(!NorthPrefillRowsSelected(nullptr), "unset selects batched");
  Expect(!NorthPrefillRowsSelected(""), "empty selects batched");
  Expect(!NorthPrefillRowsSelected("0"), "0 selects batched");
  Expect(!NorthPrefillRowsSelected("11"), "11 selects batched");
  Expect(NorthPrefillRowsSelected("1"), "1 selects rows");

  // Rows sub-chunking: at most eight rows, covering the batch exactly.
  Expect(NorthRowsSubChunk(0) == 0, "sub-chunk of 0");
  Expect(NorthRowsSubChunk(1) == 1, "sub-chunk of 1");
  Expect(NorthRowsSubChunk(8) == 8, "sub-chunk of 8");
  Expect(NorthRowsSubChunk(9) == 8, "sub-chunk of 9");
  for (std::size_t batch : {1, 7, 8, 9, 63, 2048, 32768}) {
    std::size_t covered = 0;
    while (covered < batch) {
      const std::size_t rows = NorthRowsSubChunk(batch - covered);
      Expect(rows >= 1 && rows <= 8, "sub-chunk width in 1..8");
      covered += rows;
    }
    Expect(covered == batch, "sub-chunks cover the batch");
  }

  // Window edges: full attention starts at 0; a window of 4096 keeps the
  // trailing 4096 positions including the row itself.
  Expect(NorthVisibleBegin(0, 0) == 0, "full attention begin");
  Expect(NorthVisibleBegin(100000, 0) == 0, "full attention begin late");
  Expect(NorthVisibleBegin(0, 4096) == 0, "window begin at 0");
  Expect(NorthVisibleBegin(4095, 4096) == 0, "window begin at edge - 1");
  Expect(NorthVisibleBegin(4096, 4096) == 1, "window begin at edge");
  Expect(NorthVisibleBegin(9000, 4096) == 4905, "window begin past edge");
  for (std::size_t pos = 0; pos < 10000; pos += 37) {
    const std::size_t begin = NorthVisibleBegin(pos, 4096);
    Expect(begin <= pos && pos - begin < 4096, "window covers at most 4096");
  }
  // Chunk-edge rows: the first row of a chunk past the window sees the
  // same begin as a row-by-row pass at that absolute position.
  Expect(NorthVisibleBegin(8192, 4096) == 4097, "chunk edge begin at 8192");
  Expect(NorthVisibleBegin(8193, 4096) == 4098, "chunk edge begin at 8193");

  // Layer pattern of the family (synthetic config, as the reader builds
  // it): full attention every fourth layer, window 4096 elsewhere; RoPE
  // on the windowed layers and layer 0 only.
  superroc::core::ModelConfig config;
  config.cohere2moe = true;
  config.flint = true;
  config.num_layers = 49;
  config.swa_window = 4096;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const bool windowed = (l % 4U) != 0U;
    config.swa_pattern[l] = windowed ? 1U : 0U;
    config.use_rope[l] = (windowed || l == 0U) ? 1U : 0U;
  }
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const bool full = (l % 4U) == 0U;
    Expect(config.LayerSwaWindow(l) == (full ? 0U : 4096U),
           "window pattern at layer " + std::to_string(l));
    Expect(config.LayerUsesRope(l) == (!full || l == 0U),
           "rope pattern at layer " + std::to_string(l));
  }

  // Tap skip rows at chunk edges (the drafter consumes from first_row).
  Expect(FlintTapSkipRows(0, 0, 512) == 0, "tap skip none");
  Expect(FlintTapSkipRows(100, 0, 512) == 100, "tap skip inside chunk");
  Expect(FlintTapSkipRows(600, 0, 512) == 512, "tap skip whole chunk");
  Expect(FlintTapSkipRows(100, 200, 512) == 0, "tap skip past first row");

  if (g_failures != 0) {
    std::cerr << "north_prefill_plan_test: " << g_failures << " failures\n";
    return 1;
  }
  std::cout << "north_prefill_plan_test: all checks passed\n";
  return 0;
}
