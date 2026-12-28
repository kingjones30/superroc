#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

#include "src/core/env.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/core/hip/prompt_router.hpp"

namespace superroc::hip {
namespace {

using namespace matrix_rows;

// A work group owns 256 rows and 16 * kTiles experts. It reads both in steps
// of 64 columns: every thread loads runs of eight floats, a stage ahead, and
// puts them as halves into 16 x 16 tiles. A wave multiplies four tiles of rows
// with its tiles of experts. Reading 256 rows against 256 experts takes each
// value of the gate once per 256 rows.
constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kRows = 256;
constexpr std::uint32_t kRowTiles = kRows / 16;
constexpr std::uint32_t kWaveRowTiles = 4;
constexpr std::uint32_t kColumns = 64;  // of one stage
constexpr std::uint32_t kSteps = kColumns / 16;
constexpr std::uint32_t kRun = 8;
constexpr std::uint32_t kNoTurn = ~0U;  // every group starts at column 0

struct Run {
  float4 low, high;
};

__device__ __forceinline__ std::uint32_t TwoHalves(float a, float b) {
  // A value past the range of a half becomes the largest one, not infinity.
  return __builtin_bit_cast(
      std::uint32_t, __floats2half2_rn(fminf(fmaxf(a, -65504.F), 65504.F),
                                       fminf(fmaxf(b, -65504.F), 65504.F)));
}

template<std::uint32_t kTiles, std::uint32_t kWaves>
__launch_bounds__(kWaves* kLanes) __global__
    void PromptRouterKernel(const float* __restrict__ x,
                            const float* __restrict__ gate,
                            std::uint32_t columns, std::uint32_t experts,
                            std::uint32_t rows, std::uint32_t skip,
                            std::uint32_t turn, float* __restrict__ logits) {
  constexpr std::uint32_t kThreads = kWaves * kLanes;
  constexpr std::uint32_t kWaveTiles =
      kTiles * kRowTiles / (kWaves * kWaveRowTiles);
  static_assert(kWaveTiles * kWaves * kWaveRowTiles == kTiles * kRowTiles);
  constexpr std::uint32_t kRowRuns = kRows * kColumns / kRun / kThreads;
  constexpr std::uint32_t kGateRuns = 16 * kTiles * kColumns / kRun / kThreads;
  static_assert(kRowRuns >= 1 && kGateRuns >= 1);

  __shared__ __align__(16) std::uint16_t s_rows[kSteps][kRowTiles][kTile];
  __shared__ __align__(16) std::uint16_t s_gate[kSteps][kTiles][kTile];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  // The first group starts `skip` rows before the pass. Those rows wrap around
  // and lie past the end, so nothing reads or writes them.
  const std::uint32_t first_row = blockIdx.x * kRows - skip;
  const std::uint32_t first_expert = blockIdx.y * 16 * kTiles;
  const std::uint32_t row_tile = (wave % 4) * kWaveRowTiles;
  const std::uint32_t gate_tile = (wave / 4) * kWaveTiles;
  static_assert(kRowTiles / kWaveRowTiles == 4);

  // Thread t of a stage takes run t % 8 of row t / 8.
  const auto fetch = [&](const float* from, std::uint32_t p, std::uint32_t base,
                         std::uint32_t end, std::uint32_t stage) {
    const std::uint32_t at = p * kThreads + tid;
    const std::uint32_t row = base + at / (kColumns / kRun);
    Run run = {};
    if (row < end) {
      const float* src = from + static_cast<std::size_t>(row) * columns +
                         stage * kColumns + at % (kColumns / kRun) * kRun;
      run.low = *reinterpret_cast<const float4*>(src);
      run.high = *reinterpret_cast<const float4*>(src + 4);
    }
    return run;
  };
  const auto put = [&](std::uint16_t* tiles, std::uint32_t count,
                       std::uint32_t p, const Run& run) {
    const std::uint32_t at = p * kThreads + tid;
    const std::uint32_t row = at / (kColumns / kRun);
    const std::uint32_t part = at % (kColumns / kRun);
    const uint4 halves = {
        TwoHalves(run.low.x, run.low.y), TwoHalves(run.low.z, run.low.w),
        TwoHalves(run.high.x, run.high.y), TwoHalves(run.high.z, run.high.w)};
    *reinterpret_cast<uint4*>(tiles + (part / 2 * count + row / 16) * kTile +
                              part % 2 * kTileHalf + row % 16 * kRun) = halves;
  };

  v8f sum[kWaveTiles][kWaveRowTiles];
#pragma unroll
  for (std::uint32_t e = 0; e < kWaveTiles; ++e) {
#pragma unroll
    for (std::uint32_t r = 0; r < kWaveRowTiles; ++r)
      sum[e][r] = v8f{};
  }

  struct Loads {
    Run rows[kRowRuns];
    Run gate[kGateRuns];
  };
  const auto fetch_all = [&](Loads* to, std::uint32_t stage) {
#pragma unroll
    for (std::uint32_t p = 0; p < kRowRuns; ++p)
      to->rows[p] = fetch(x, p, first_row, rows, stage);
#pragma unroll
    for (std::uint32_t p = 0; p < kGateRuns; ++p)
      to->gate[p] = fetch(gate, p, first_expert, experts, stage);
  };
  const int wave_row = static_cast<int>(first_row + row_tile * 16);
  const bool busy = wave_row < static_cast<int>(rows) &&
                    wave_row + static_cast<int>(kWaveRowTiles * 16) > 0;
  const std::uint32_t stages = columns / kColumns;
  // The same columns of all rows lie a power of two apart, in one channel of
  // the memory. Every group starts at columns of its own, so that together
  // they read from all channels. Groups are cut where the text says, not the
  // pass: a prompt read on from a kept state gives a row the same sums.
  const std::uint32_t first_stage =
      turn == kNoTurn ? 0 : 2 * (turn + blockIdx.x) % stages;
  const auto column_of = [&](std::uint32_t stage) {
    const std::uint32_t at = first_stage + stage;
    return at < stages ? at : at - stages;
  };
  // Uses what `loads` holds for this stage and starts the loads of the stage
  // after the next: with two stages on their way the memory never waits.
  const auto run_stage = [&](Loads* loads, std::uint32_t stage) {
#pragma unroll
    for (std::uint32_t p = 0; p < kRowRuns; ++p)
      put(&s_rows[0][0][0], kRowTiles, p, loads->rows[p]);
#pragma unroll
    for (std::uint32_t p = 0; p < kGateRuns; ++p)
      put(&s_gate[0][0][0], kTiles, p, loads->gate[p]);
    MeetInGroup();
    if (stage + 2 < stages)
      fetch_all(loads, column_of(stage + 2));
    KeepOrder();
#pragma unroll
    for (std::uint32_t k = 0; k < kSteps && busy; ++k) {
      v16h b[kWaveTiles];
#pragma unroll
      for (std::uint32_t e = 0; e < kWaveTiles; ++e)
        b[e] = LoadTileRow(&s_gate[k][gate_tile + e][lane % 16 * kRun]);
#pragma unroll
      for (std::uint32_t r = 0; r < kWaveRowTiles; ++r) {
        const v16h a = LoadTileRow(&s_rows[k][row_tile + r][lane % 16 * kRun]);
#pragma unroll
        for (std::uint32_t e = 0; e < kWaveTiles; ++e)
          sum[e][r] = Wmma(a, b[e], sum[e][r]);
      }
      KeepOrder();
    }
    MeetInGroup();
  };
  Loads even, odd;
  fetch_all(&even, column_of(0));
  fetch_all(&odd, column_of(1));
  for (std::uint32_t stage = 0; stage < stages; stage += 2) {
    run_stage(&even, stage);
    run_stage(&odd, stage + 1);
  }

#pragma unroll
  for (std::uint32_t e = 0; e < kWaveTiles; ++e) {
    const std::uint32_t expert =
        first_expert + (gate_tile + e) * 16 + lane % 16;
#pragma unroll
    for (std::uint32_t r = 0; r < kWaveRowTiles; ++r) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row =
            first_row + (row_tile + r) * 16 + 2 * i + lane / 16;
        if (row < rows)
          logits[static_cast<std::size_t>(row) * experts + expert] =
              sum[e][r][i];
      }
    }
  }
}

}  // namespace

bool TryLaunchPromptRouter(const float* x, const float* gate, int columns,
                           int experts, int rows, float* logits,
                           hipStream_t stream, std::int64_t position) {
  static const bool on = [] {
    const char* e = core::GetEnv("SUPERROC_ROUTE_MATRIX");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
  }();
  // With 256 experts and more, one work group for all rows takes a fifth longer
  // than the plain kernel; with fewer it is the shorter one for a single row.
  const int fewest = experts >= 256 ? 384 : 1;
  if (!on || x == nullptr || gate == nullptr || logits == nullptr ||
      columns <= 0 || columns % static_cast<int>(2 * kColumns) != 0 ||
      rows < fewest)
    return false;
  const auto c = static_cast<std::uint32_t>(columns);
  const auto e = static_cast<std::uint32_t>(experts);
  const auto n = static_cast<std::uint32_t>(rows);
  const auto skip =
      static_cast<std::uint32_t>(position < 0 ? 0 : position % kRows);
  const auto turn = position < 0 ? kNoTurn
                                 : static_cast<std::uint32_t>(
                                       position / kRows % (c / kColumns));
  const std::uint32_t groups = (skip + n + kRows - 1) / kRows;
  if (experts > 0 && e % 256 == 0) {
    PromptRouterKernel<16, 32>
        <<<dim3(groups, e / 256), 1024, 0, stream>>>(x, gate, c, e, n, skip, turn,
                                                     logits);
  } else if (e == 128) {
    PromptRouterKernel<8, 32>
        <<<groups, 1024, 0, stream>>>(x, gate, c, e, n, skip, turn, logits);
  } else if (e == 64) {
    PromptRouterKernel<4, 16>
        <<<groups, 512, 0, stream>>>(x, gate, c, e, n, skip, turn, logits);
  } else {
    return false;
  }
  return true;
}

}  // namespace superroc::hip
