#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/hip/split_head.hpp"

// The two-stage output head (src/core/hip/split_head.hpp: the copy, the bound
// and its proof) over Q6_K or Q8_0 rows of K = 2048 or 2560 values that this
// family's dense vector kernels read with a quantized input. Both stages read
// the very same input bytes, and the second stage has the arithmetic of the
// full head's kernels.

inline constexpr float kSplitHeadSigmas = superroc::hip::split_head::kSigmas;
/// Rows of logits per pass, and tokens kept per input.
inline constexpr int kSplitHeadInputs = superroc::hip::split_head::kInputs;
inline constexpr int kSplitHeadTop = superroc::hip::split_head::kTop;
using SplitHeadTop = superroc::hip::split_head::Top;
using SplitHeadMemory = superroc::hip::split_head::Memory;

/// Derives the copy from the head's own rows. Use the same type for every
/// stage.
[[nodiscard]] bool SplitHeadBuild(const void* head, void* copy, int rows, int k,
                                  hipStream_t stream, bool q8_head = false);

/// Whether the second stage's row code gives the full head's values bit for
/// bit, on the supplied rows for every number of inputs. Drains the stream.
[[nodiscard]] bool SplitHeadMatchesFull(const void* head, int rows, int k,
                                        hipStream_t stream,
                                        bool q8_head = false);

/// `n` = 1..8 Q8 inputs (qfn_mmq_quantize_q8_1): keeps in `top` every token
/// whose logit is at least the input's floor, with the value the full head
/// computes; `top->token` is not written.
/// `slack` is one float on the device. `draw_top`, if any, is an int there:
/// RowsPass::device_top.
[[nodiscard]] bool SplitHeadLogits(const void* head, const void* copy,
                                   const void* input, int rows, int n, int k,
                                   const float* slack,
                                   const std::int32_t* draw_top, void* scratch,
                                   SplitHeadTop* top, hipStream_t stream,
                                   bool q8_head = false);

/// One input's estimates over the first `rows` rows.
[[nodiscard]] bool SplitHeadEstimate(const void* copy, const void* input,
                                     float* logits, int rows, int k,
                                     void* scratch, hipStream_t stream);

/// A drafter's top `n` <= 64 candidates, sorted by the estimates above with
/// scores beside them: the head rows among them (ids below `rows`) get the
/// full head's value in `logits`, the candidates are sorted again (equal
/// values by lower id) and the first id goes to `token`. Scratch: 66 ints.
[[nodiscard]] bool SplitHeadRescore(const void* head, const void* input,
                                    float* logits, std::uint32_t* ids,
                                    float* scores, int n, int rows, int k,
                                    std::int32_t* token, std::int32_t* scratch,
                                    hipStream_t stream);
