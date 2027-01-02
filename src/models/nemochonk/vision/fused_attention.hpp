#ifndef SUPERROC_MODELS_NEMOCHONK_VISION_FUSED_ATTENTION_HPP_
#define SUPERROC_MODELS_NEMOCHONK_VISION_FUSED_ATTENTION_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::nemochonk::vision {

// Fused online-softmax attention for the vision tower. q, k and v hold
// [head][row][128] FP16 values for 16 heads. Output holds FP32
// [row][head][128]. Scores stay on the chip. query_begin and query_count mark
// the rows this launch owns inside [0, count).
void FusedImageAttention(const std::uint16_t* q, const std::uint16_t* k,
                         const std::uint16_t* v, float* output, unsigned count,
                         unsigned query_begin, unsigned query_count,
                         hipStream_t stream);

}  // namespace superroc::models::nemochonk::vision

#endif
