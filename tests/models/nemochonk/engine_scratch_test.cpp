// engine_scratch_test.cpp — canary for the half-precision staging row.
//
// Every batched projection stages one float row per position into the
// session's f16 scratch before the batch GEMM. The row must be as wide as the
// widest cast any call site makes. On this artifact the dense feed-forward
// row is 12288 elements and the sparse-attention row 4096, both wider than two
// hidden rows (6144): a buffer sized on the hidden rows alone is overrun by
// the feed-forward cast into the next arena buffer. This test pins the width
// to every call site and fails if it drops below one of them; the session's
// Cast helper additionally refuses a cast wider than the buffer at run time.
//
// Widths: hidden 3072 (work/nc0/metadata.txt), feed_forward_length 12288 on
// blocks 0 and 1 (work/nc0/metadata.txt), ffn_up_shexp rows 4096
// (work/nc0/tensors.txt), sparse attention 16 heads x 256 (dsa.hpp),
// delta-rule gate 24 x 64 (gdp.hpp).

#include <cstdint>
#include <cstdio>

#include "src/models/nemochonk/engine.hpp"

namespace {

int failures = 0;

void Check(const char* what, std::uint32_t got, std::uint32_t want) {
  const bool ok = got >= want;
  std::printf("%-44s %6u %s %6u\n", what, got, ok ? ">=" : "FAILS", want);
  if (!ok) {
    ++failures;
  }
}

}  // namespace

int main() {
  const std::uint32_t hidden = 3072;
  const std::uint32_t dense_ff = 12288;
  const std::uint32_t shared_ff = 4096;
  const std::uint32_t width = superroc::models::nemochonk::ScratchStagingWidth(
      hidden, dense_ff, shared_ff);
  std::printf("staging width %u\n", width);

  // Every width engine.cpp casts into scratch.fp16x.
  Check("two hidden rows (stream reads)", width, hidden * 2);
  Check("dense feed-forward row (RunDense)", width, dense_ff);
  Check("shared-expert row (RunShared)", width, shared_ff);
  Check("sparse-attention row (RunDsa attnout)", width, 4096);
  Check("delta-rule gate row (RunGdp epilogue)", width, 1536);

  // The canary proper: the width the engine allocated before this fix.
  if (width <= hidden * 2) {
    std::printf("FAILS: the old two-hidden-row width still passes\n");
    ++failures;
  }

  // Prompts that grow a little each turn must not grow the memory each turn.
  using superroc::models::nemochonk::WorkRoomRows;
  const auto same = [](const char* what, std::uint32_t got,
                       std::uint32_t want) {
    std::printf("%-44s %6u %s %6u\n", what, got, got == want ? "==" : "FAILS",
                want);
    failures += got != want;
  };
  same("one row", WorkRoomRows(1, 65536), 1);
  same("a draft check", WorkRoomRows(8, 65536), 8);
  same("a short turn", WorkRoomRows(9, 65536), 256);
  same("a turn", WorkRoomRows(257, 65536), 4096);
  same("a longer turn", WorkRoomRows(3378, 65536), 4096);
  same("a page", WorkRoomRows(4097, 65536), 16384);
  same("a long page", WorkRoomRows(9000, 65536), 16384);
  same("a chunk above the default", WorkRoomRows(16385, 65536), 32768);
  same("the widest pass", WorkRoomRows(16384, 16384), 16384);
  same("never above the widest pass", WorkRoomRows(9000, 10000), 10000);
  same("a small context", WorkRoomRows(300, 1024), 1024);
  same("a tiny context", WorkRoomRows(20, 100), 100);

  // A long prompt goes on in short passes when the memory for wide ones is
  // not there.
  using superroc::models::nemochonk::PassRowsInMemory;
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  constexpr std::uint64_t kNeed = 6 * kGiB, kHeld = 2 * kGiB;
  same("room for a wide pass",
       PassRowsInMemory(16384, kNeed, kHeld, 8 * kGiB, 0), 16384);
  same("less than 4 GiB would stay free",
       PassRowsInMemory(16384, kNeed, kHeld, 8 * kGiB - 1, 0), 4096);
  same("held already", PassRowsInMemory(16384, kNeed, kNeed, 0, 1), 16384);
  same("above the limit",
       PassRowsInMemory(5000, kNeed, kHeld, 90 * kGiB, 5 * kGiB), 4096);
  same("at the limit",
       PassRowsInMemory(5000, kNeed, kHeld, 90 * kGiB, 6 * kGiB), 5000);
  same("a short pass is never cut", PassRowsInMemory(4096, kNeed, 0, 0, 1),
       4096);

  using superroc::models::nemochonk::WideWorkAtStart;
  same("wide from the start", WideWorkAtStart(kNeed, 38 * kGiB, 0), 1);
  same("less than 32 GiB would stay free",
       WideWorkAtStart(kNeed, 38 * kGiB - 1, 0), 0);
  same("wide is above the limit",
       WideWorkAtStart(kNeed, 90 * kGiB, 6 * kGiB - 1), 0);

  if (failures != 0) {
    std::printf("engine_scratch_test: FAIL (%d checks)\n", failures);
    return 1;
  }
  std::printf("engine_scratch_test: PASS\n");
  return 0;
}
