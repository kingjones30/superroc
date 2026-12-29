// SPDX-License-Identifier: MIT
// Two-stage Q6_K and Q8_0 output head for gfx1151; see ../split_head.hpp.
#include "../split_head.hpp"

#include <vector>

#include "qfn_mmq.h"
#include "qfn_mmq_prelude.h"
#include "src/core/hip/split_head_rows.hpp"
namespace qfn_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace {

namespace split = superroc::hip::split_head;

constexpr int kRescoreMax = 64;

// Keeps the compiler from contracting or reordering across a rounding.
__device__ __forceinline__ float Rounded(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// One row of the full head on one wave: the blocks, products, roundings,
// order and reduction of its kernels, so the same values bit for bit. The
// kernels leave the roundings to the compiler; here they are spelled out, and
// CompareRows checks at load that the two agree.
template<int n>
__device__ __forceinline__ void HeadRow(const block_q6_K* head,
                                        const block_q8_1* input, int stride,
                                        int nb, int row, float (&sum)[n]) {
  const int lane = threadIdx.x & 31;
  const int half = lane / 16;
  const int part = (lane / 8) & 1;
  const block_q6_K* w = head + static_cast<std::size_t>(row) * nb;
#pragma unroll
  for (int t = 0; t < n; ++t)
    sum[t] = 0.0F;
  for (int b = 0; b < nb; ++b, ++w) {
    const auto low = static_cast<std::uint32_t>(get_int_b2(w->ql, lane));
    const auto high =
        static_cast<std::uint32_t>(get_int_b2(w->qh, 8 * half + (lane & 7))) >>
        (2 * part);
    int code[2];
    int scale[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      // 0..63 to -32..31 in every byte, without a carry between bytes.
      const std::uint32_t c = ((low >> (4 * i)) & 0x0F0F0F0Fu) |
                              (((high >> (4 * i)) << 4) & 0x30303030u);
      code[i] = static_cast<int>((c + 0x60606060u) ^ 0x80808080u);
      scale[i] = w->scales[8 * half + (lane & 15) / 4 + 4 * i];
    }
    const float d = __half2float(w->d);
#pragma unroll
    for (int t = 0; t < n; ++t) {
      const block_q8_1* x = input + t * stride + b * 8 + 4 * half + part;
      float product[2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        product[i] = static_cast<float>(
            ggml_hip_dp4a(code[i], get_int_b4(x[2 * i].qs, lane & 7), 0) *
            scale[i]);
      const float first = Rounded(__low2float(x[0].ds) * product[0]);
      const float both =
          Rounded(__builtin_fmaf(product[1], __low2float(x[2].ds), first));
      sum[t] = Rounded(__builtin_fmaf(both, d, sum[t]));
    }
  }
#pragma unroll
  for (int t = 0; t < n; ++t)
    sum[t] = warp_reduce_sum<32>(sum[t]);
}

// The same for the component's second stage.
struct Q6Row : split::PlainRow {
  const block_q6_K* head;
  const block_q8_1* input;
  int stride;
  int nb;
  template<int n>
  __device__ __forceinline__ void Values(int row, float (&sum)[n]) const {
    HeadRow<n>(head, input, stride, nb, row, sum);
  }
};

// The Q8 vector path assigns four lanes to each block. Its scatter
// reduction uses the same butterfly as warp_reduce_sum, in the same order.
struct Q8Row : split::PlainRow {
  const block_q8_0* head;
  const block_q8_1* input;
  int stride;
  int nb;
  template<int n>
  __device__ __forceinline__ void Values(int row, float (&sum)[n]) const {
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes = QI8_0 / vdr;
    static_assert(lanes == 4);
    const int lane = threadIdx.x & 31;
    const int offset = vdr * (lane % lanes);
#pragma unroll
    for (int t = 0; t < n; ++t)
      sum[t] = 0.0F;
    for (int b = lane / lanes; b < nb; b += 32 / lanes) {
#pragma unroll
      for (int t = 0; t < n; ++t)
        sum[t] += vec_dot_q8_0_q8_1(head, input + t * stride + b,
                                     row * nb + b, offset);
    }
#pragma unroll
    for (int t = 0; t < n; ++t)
      sum[t] = warp_reduce_sum<32>(sum[t]);
  }
};

int Full(const Q6Row& row, float* full, int rows, int n, int k,
         hipStream_t stream) {
  return qfn_mmq_q6_K_dense_vec_preq(row.head, row.input, full, rows, n, k, stream);
}
int Full(const Q8Row& row, float* full, int rows, int n, int k,
         hipStream_t stream) {
  return qfn_mmq_q8_0_dense_vec_preq(row.head, nullptr, row.input, full,
                                     rows, n, k, stream);
}

template<int n = 1, class Row>
bool CompareAll(const Row& row, float* full, int* different, int rows, int k,
                hipStream_t stream) {
  if (Full(row, full, rows, n, k, stream) != 0 ||
      !split::LaunchCompare(row, full, n, rows, different, stream))
    return false;
  if constexpr (n < kSplitHeadInputs)
    return CompareAll<n + 1>(row, full, different, rows, k, stream);
  return true;
}

// The drafter's rescore: the head rows among the candidates, one thread.
__global__ void RescoreList(const std::uint32_t* __restrict__ ids, int n,
                            std::uint32_t rows, int* __restrict__ list) {
  int count = 0;
  for (int i = 0; i < n; ++i) {
    if (ids[i] < rows)
      list[count++] = static_cast<int>(ids[i]);
  }
  list[kRescoreMax] = count;
}

__launch_bounds__(32, 1) __global__
    void RescoreRows(const block_q6_K* __restrict__ head,
                     const block_q8_1* __restrict__ input,
                     const int* __restrict__ list, float* __restrict__ logits,
                     int nb) {
  if (blockIdx.x >= list[kRescoreMax])
    return;
  const int row = list[blockIdx.x];
  float logit[1];
  HeadRow<1>(head, input, 0, nb, row, logit);
  if (threadIdx.x == 0)
    logits[row] = logit[0];
}

// The selection kernel's order: value down, equal values by lower id.
__launch_bounds__(kRescoreMax) __global__
    void RescoreRank(const float* __restrict__ logits,
                     std::uint32_t* __restrict__ ids,
                     float* __restrict__ scores, int n,
                     std::int32_t* __restrict__ token) {
  __shared__ std::uint32_t id[kRescoreMax];
  __shared__ float value[kRescoreMax];
  const int i = threadIdx.x;
  float raw = -INFINITY;
  if (i < n) {
    raw = logits[ids[i]];
    raw = isfinite(raw) ? raw : -INFINITY;
    id[i] = ids[i];
    value[i] = raw == 0.0F ? 0.0F : raw;  // the selection's key: -0 as 0
  }
  __syncthreads();
  if (i >= n)
    return;
  int rank = 0;
  for (int j = 0; j < n; ++j)
    rank += value[j] > value[i] || (value[j] == value[i] && id[j] < id[i]);
  ids[rank] = id[i];
  scores[rank] = raw;
  if (rank == 0)
    *token = static_cast<std::int32_t>(id[i]);
}

bool ValidShape(int rows, int k) {
  return rows > 0 && (k == 2048 || k == 2560);
}

int InputStride(int k) {
  return GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1;
}

Q6Row RowOf(const void* head, const void* input, int k) {
  return {{},
          static_cast<const block_q6_K*>(head),
          static_cast<const block_q8_1*>(input),
          InputStride(k),
          k / 256};
}

Q8Row Q8RowOf(const void* head, const void* input, int k) {
  return {{},
          static_cast<const block_q8_0*>(head),
          static_cast<const block_q8_1*>(input),
          InputStride(k),
          k / QK8_0};
}

split::Input InputOf(const void* input, int k) {
  return {input, split::InputType::kQ8,
          static_cast<std::size_t>(InputStride(k))};
}

}  // namespace
}  // namespace qfn_mmq

bool SplitHeadBuild(const void* head, void* copy, int rows, int k,
                    hipStream_t stream, bool q8_head) {
  const auto type = static_cast<superroc::core::GgmlType>(
      q8_head ? qfn_mmq::GGML_TYPE_Q8_0 : qfn_mmq::GGML_TYPE_Q6_K);
  return qfn_mmq::ValidShape(rows, k) &&
         superroc::hip::split_head::Build(head, type, copy, rows, k, stream);
}

bool SplitHeadMatchesFull(const void* head, int rows, int k,
                          hipStream_t stream, bool q8_head) {
  using namespace qfn_mmq;
  if (!head || !ValidShape(rows, k))
    return false;
  std::vector<float> x(static_cast<std::size_t>(kSplitHeadInputs) * k);
  std::uint32_t random = 1;
  for (auto& value : x) {
    random = random * 1664525U + 1013904223U;
    value = static_cast<float>(random >> 8) * 0x1p-23F - 1.0F;
  }
  const std::size_t inputs = x.size() * sizeof(float);
  const std::size_t quantized =
      (qfn_mmq_q8_1_bytes(kSplitHeadInputs, k) + 255) & ~std::size_t{255};
  const std::size_t logits =
      sizeof(float) * kSplitHeadInputs * static_cast<std::size_t>(rows);
  std::uint8_t* memory = nullptr;
  if (hipMalloc(&memory, inputs + quantized + logits + sizeof(int)) !=
      hipSuccess) {
    (void)hipGetLastError();  // sticky
    return false;
  }
  auto* device_x = reinterpret_cast<float*>(memory);
  std::uint8_t* q8 = memory + inputs;
  auto* full = reinterpret_cast<float*>(q8 + quantized);
  int* different = reinterpret_cast<int*>(memory + inputs + quantized + logits);
  int count = 0;
  const bool ok =
      hipMemcpyAsync(device_x, x.data(), inputs, hipMemcpyHostToDevice,
                     stream) == hipSuccess &&
      hipMemcpyAsync(different, &count, sizeof(count), hipMemcpyHostToDevice,
                     stream) == hipSuccess &&
      qfn_mmq_quantize_q8_1(device_x, q8, kSplitHeadInputs, k, stream) == 0 &&
      (q8_head ? CompareAll(Q8RowOf(head, q8, k), full, different, rows, k, stream)
               : CompareAll(RowOf(head, q8, k), full, different, rows, k, stream)) &&
      hipMemcpyAsync(&count, different, sizeof(count), hipMemcpyDeviceToHost,
                     stream) == hipSuccess;
  const bool drained = hipStreamSynchronize(stream) == hipSuccess;
  (void)hipFree(memory);
  return ok && drained && count == 0;
}

bool SplitHeadLogits(const void* head, const void* copy, const void* input,
                     int rows, int n, int k, const float* slack,
                     const std::int32_t* draw_top, void* scratch,
                     SplitHeadTop* top, hipStream_t stream, bool q8_head) {
  using namespace qfn_mmq;
  if (!head || !copy || !input || !slack || !scratch || !top ||
      !ValidShape(rows, k))
    return false;
  split::RowsPass pass;
  pass.input = input;
  pass.n = n;
  pass.rows = rows;
  pass.device_slack = slack;
  pass.device_top = draw_top;
  pass.scratch = scratch;
  pass.top = top;
  pass.best = false;
  pass.stream = stream;
  return split::LaunchBounds(copy, InputOf(input, k), rows, n, k, scratch,
                             stream) &&
         (q8_head ? split::LaunchRows(Q8RowOf(head, input, k), pass)
                  : split::LaunchRows(RowOf(head, input, k), pass));
}

bool SplitHeadEstimate(const void* copy, const void* input, float* logits,
                       int rows, int k, void* scratch, hipStream_t stream) {
  using namespace qfn_mmq;
  return ValidShape(rows, k) && input &&
         split::LaunchEstimate(copy, InputOf(input, k), logits, rows, k,
                               scratch, stream);
}

bool SplitHeadRescore(const void* head, const void* input, float* logits,
                      std::uint32_t* ids, float* scores, int n, int rows, int k,
                      std::int32_t* token, std::int32_t* scratch,
                      hipStream_t stream) {
  using namespace qfn_mmq;
  if (!head || !input || !logits || !ids || !scores || !token || !scratch ||
      n < 1 || n > kRescoreMax || !ValidShape(rows, k))
    return false;
  RescoreList<<<1, 1, 0, stream>>>(ids, n, static_cast<std::uint32_t>(rows),
                                   scratch);
  RescoreRows<<<kRescoreMax, 32, 0, stream>>>(
      static_cast<const block_q6_K*>(head),
      static_cast<const block_q8_1*>(input), scratch, logits, k / 256);
  RescoreRank<<<1, kRescoreMax, 0, stream>>>(logits, ids, scores, n, token);
  return hipGetLastError() == hipSuccess;
}
