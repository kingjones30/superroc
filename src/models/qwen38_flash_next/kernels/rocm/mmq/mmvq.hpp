#pragma once
#include "common.hpp"

constexpr int MMVQ_MAX_BATCH_SIZE = 8;
constexpr int MMVQ_MAX_ROUTED_BATCH = 64;

// Resolve the first dense decode function before serving; launches no work.
int prepare_q8_decode();

// One expert's independent inputs, in groups of eight. The anchor also
// identifies an inactive slot that must be zeroed.
struct MoeBatchGroup {
  int expert;
  int anchor;
  int token[MMVQ_MAX_BATCH_SIZE];
  uint32_t slots[MMVQ_MAX_BATCH_SIZE];
};

// Tuned routed-vector batch limits for gfx1151.
constexpr __host__ __device__ int mmvq_moe_max_batch(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 8;
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output,
                            int k, int rows, int tokens, int input_stride,
                            hipStream_t stream);
// The one-wave-per-row Q8_0 kernel for 1 to 4 inputs, whatever the shape
// (the form the dispatch above replaces on some shapes; for tests).
void mul_mat_vec_q8_one_wave(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream);
// Dense Q6_K GEMV (the ROC LM head). K is a multiple of 256,
// 1 <= tokens <= 32, token-major output.
void mul_mat_vec_q6_K_dispatch(const void* weights, const block_q8_1* input,
                               float* output, int k, int rows, int tokens,
                               int input_stride, hipStream_t stream);
// Nine to 64 rows in one launch; false when the shape or width is not taken.
bool mul_mat_vec_q8_tiles_dispatch(const void* weights, const void* gate,
                                   const block_q8_1* input, float* output,
                                   int k, int rows, int tokens,
                                   int input_stride, hipStream_t stream);
bool mul_mat_vec_q6_K_tiles_dispatch(const void* weights,
                                     const block_q8_1* input, float* output,
                                     int k, int rows, int tokens,
                                     int input_stride, hipStream_t stream);
/// Test hook: rows per wave of the K-quant down projections (0 = default).
void mmvq_kq_down_rows(int rows);
/// Test hook: quantize K-quant slot rows in expert order (default on).
void mmvq_kq_down_sort(bool on);
bool mmvq_kq_down_sorted();

void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots = nullptr);
// Scratch ints mul_mat_vec_moe_gated needs for 2..MMVQ_MAX_BATCH_SIZE tokens:
// a group per slot and two anchor lists.
constexpr int mmvq_moe_group_ints(int tokens, int experts_used) {
  return tokens * experts_used * (tokens + 1) + 2 * (tokens * experts_used + 1);
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream);

void mul_mat_vec_moe_batch_wave64(const void* gate, const void* up,
                                 const block_q8_1* input, const int32_t* groups,
                                 float* output, int k, int rows,
                                 int experts_used, int input_stride,
                                 hipStream_t stream);
