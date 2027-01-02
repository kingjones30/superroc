#ifndef SUPERROC_MODELS_QWEN_VISION_FUSED_ATTENTION_HPP_
#define SUPERROC_MODELS_QWEN_VISION_FUSED_ATTENTION_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::qwen::vision {

// Fused online-softmax attention for the vision tower. q, k and v hold
// [head][row][72] BF16 values for 16 heads; output holds [row][head][72].
// No mask; no score ever leaves the chip. query_begin and query_count mark
// the rows this launch owns inside [0, count).
void FusedVisionAttention(const std::uint16_t* q, const std::uint16_t* k,
                          const std::uint16_t* v, hip_bfloat16* output,
                          unsigned count, unsigned query_begin,
                          unsigned query_count, hipStream_t stream);

}  // namespace superroc::models::qwen::vision

#endif
