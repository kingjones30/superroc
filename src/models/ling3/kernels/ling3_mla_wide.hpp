#pragma once
// Prompt attention over expanded keys and values.
//
// The cache keeps one 576-wide row per position. Scoring those rows directly
// costs 1,088 multiplications per head and pair of positions. For a long pass
// it is cheaper to expand the rows once into each head's own keys (192) and
// values (128) and to attend over these: 320 per pair, plus an expansion that
// a pass of thousands of tokens shares.
//
// The expanded rows cover one window of positions; longer prefixes run window
// after window and carry the running sums between them.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

#include "ling3_mla.hpp"

namespace ling3 {

/// Scratch for passes of up to `cap` tokens. Device pointers.
struct MlaWide {
  int cap{0};
  int window{0};
  int n_head{0};
  __half* rows{nullptr};    ///< [window][576] the cache rows of a window
  __half* keys{nullptr};    ///< [head][window][192]
  __half* values{nullptr};  ///< [head][window / 32][128][32]
  float* sums{nullptr};     ///< [cap][head][128] between two windows
  float* scale{nullptr};    ///< [cap][head][2] largest score, weight sum
};

/// Window positions must be a multiple of 128.
std::size_t mla_wide_bytes(int cap, int window, const MlaShape& sh);
MlaWide* mla_wide_new(int cap, int window, const MlaShape& sh);
void mla_wide_free(MlaWide* s) noexcept;

/// The attention of one pass: tokens [n_pos - n, n_pos) over the cache rows
/// [0, n_pos), which must hold them already. in.q carries the rotated
/// queries, in.gate the raw gates. out [n][o_dim] is the gated result. A
/// token's bits depend neither on the pass it is in nor on its place there.
/// Returns false without a launch for shapes it does not cover.
bool mla_wide_attn(const MlaShape& sh, const MlaScalars& sc,
                   const MlaWeights& w, const MlaCache& cache, int n_pos,
                   const MlaInputs& in, MlaWide* s, __half* out,
                   hipStream_t stream);

}  // namespace ling3
