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
  const std::uint32_t width =
      superroc::models::nemochonk::ScratchStagingWidth(hidden, dense_ff,
                                                       shared_ff);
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

  if (failures != 0) {
    std::printf("engine_scratch_test: FAIL (%d checks)\n", failures);
    return 1;
  }
  std::printf("engine_scratch_test: PASS\n");
  return 0;
}
