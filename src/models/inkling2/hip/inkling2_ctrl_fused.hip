// Fused control and norm chains. The down GEMV copies the 256-thread F32
// row reduction (one block per row, float4 dots, warp xor, eight-warp reduce,
// store + 0). The gain and forget dots are the same reduction for K/4 <= 32,
// which is one float4 per lane of a single warp plus the zero warp adds.
// A wider rank is rejected so that path cannot read past the warp.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/hip/inkling2_ctrl_fused.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_kfast.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kMaxCount = 4;
constexpr std::uint32_t kMaxHidden = 8192;
constexpr std::uint32_t kMaxRank = 128;

void CheckLaunch(const char* name) {
  HIP_CHECK(hipGetLastError());
  (void)name;
}

bool Align16(const void* p) {
  return p != nullptr &&
         (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

struct InkCtrlBatch {
  const float* down[kMaxCount];
  const float* gain_w[kMaxCount];
  const float* forget_w[kMaxCount];
  // BF16 shadows of the weights above (same element counts). All non-null
  // for the batch when the kBf16 kernels run; otherwise the F32 kernels run.
  const std::uint16_t* down16[kMaxCount];
  const std::uint16_t* gain16[kMaxCount];
  const std::uint16_t* forget16[kMaxCount];
  float* cur[kMaxCount];
  const float* message[kMaxCount];
  float* pair;
  float* gate;
  float* user_pair;
  float* user_gate;
  float* user_gain;
  float* user_forget;
  std::uint32_t count;
  std::uint32_t hidden;
  std::uint32_t rank;
  float eps;
};

struct ScratchBuf {
  float* pair = nullptr;
  float* gate = nullptr;
  // Rows the tables are sized for (1 = the single-row tables). Grow-only.
  std::uint32_t rows = 0;
};

// Rows control batch: the weights are shared across rows; cur/message are
// row-block bases with row_stride floats between consecutive rows of one
// control; the user outputs are row-block bases with their own strides.
// The internal pair/gate scratch is rows-wide: [(row * count + c)][hidden]
// pairs and [(row * count + c)][rank] gates.
struct InkCtrlBatchRows {
  const float* down[kMaxCount];
  const float* gain_w[kMaxCount];
  const float* forget_w[kMaxCount];
  const std::uint16_t* down16[kMaxCount];
  const std::uint16_t* gain16[kMaxCount];
  const std::uint16_t* forget16[kMaxCount];
  float* cur[kMaxCount];
  const float* message[kMaxCount];
  float* pair;
  float* gate;
  float* user_pair;
  float* user_gate;
  float* user_gain;
  float* user_forget;
  std::uint32_t count;
  std::uint32_t hidden;
  std::uint32_t rank;
  float eps;
  std::uint32_t rows;
  std::uint32_t row_stride;
  std::uint32_t msg_stride;
  std::uint32_t pair_stride;
  std::uint32_t gate_stride;
  std::uint32_t out_stride;
};

ScratchBuf& Scratch() {
  static ScratchBuf buf;
  return buf;
}

// Grow-only rows scratch: pair holds (rows * kMaxCount * 2) [hidden] rows,
// gate holds (rows * kMaxCount) [rank] rows. The single-row call keeps its
// exact 4*2*hidden / 4*rank tables via rows = 1.
void EnsureScratchRows(std::uint32_t rows) {
  ScratchBuf& buf = Scratch();
  if (buf.pair != nullptr && buf.rows >= rows) {
    return;
  }
  if (buf.pair != nullptr) {
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(buf.pair));
    HIP_CHECK(hipFree(buf.gate));
    buf.pair = nullptr;
    buf.gate = nullptr;
    buf.rows = 0;
  }
  const std::size_t need_pair = static_cast<std::size_t>(rows) * kMaxCount *
                                2 * kMaxHidden;
  const std::size_t need_gate =
      static_cast<std::size_t>(rows) * kMaxCount * kMaxRank;
  HIP_CHECK(hipMalloc(&buf.pair, need_pair * sizeof(float)));
  HIP_CHECK(hipMalloc(&buf.gate, need_gate * sizeof(float)));
  buf.rows = rows;
}

void EnsureScratch() {
  EnsureScratchRows(1);
}

__device__ float InkBlockSum(float* shared, std::uint32_t tid) {
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
      shared[tid] += shared[tid + stride];
    }
  }
  __syncthreads();
  return shared[0];
}

__global__ void InkCtrlRmsPairKernel(InkCtrlBatch batch) {
  __shared__ float s_red[kThreads];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t c = blockIdx.x >> 1;
  const std::uint32_t which = blockIdx.x & 1u;
  if (c >= batch.count) {
    return;
  }
  const float* src = which == 0 ? batch.cur[c] : batch.message[c];
  float* dst = batch.pair + (static_cast<std::size_t>(c) * 2 + which) *
                                batch.hidden;
  float* user = nullptr;
  if (c + 1 == batch.count) {
    user = batch.user_pair + static_cast<std::size_t>(which) * batch.hidden;
  }
  const std::uint32_t n = batch.hidden;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    acc += src[i] * src[i];
  }
  s_red[tid] = acc;
  const float total = InkBlockSum(s_red, tid);
  const float inv = rsqrtf(total / static_cast<float>(n) + batch.eps);
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    const float v = src[i] * inv;
    dst[i] = v;
    if (user != nullptr) {
      user[i] = v;
    }
  }
}

// Widening one BF16 (element 0 = low half) or four packed BF16 back to the
// same F32 values bit for bit. kBf16 only runs on exact-BF16 weights, so the
// widened values equal the F32 weights exactly.
__device__ float InkWidenBf16(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

__device__ float4 InkWidenBf16x4(uint2 u) {
  float4 v;
  v.x = __uint_as_float(u.x << 16);
  v.y = __uint_as_float(u.x & 0xFFFF0000u);
  v.z = __uint_as_float(u.y << 16);
  v.w = __uint_as_float(u.y & 0xFFFF0000u);
  return v;
}

template <bool kBf16>
__global__ void InkCtrlDownKernel(InkCtrlBatch batch) {
  __shared__ float s_warp[16];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t index = blockIdx.x;
  const std::uint32_t c = index / batch.rank;
  const std::uint32_t row = index - c * batch.rank;
  const std::uint32_t K = batch.hidden * 2;
  const float* table = batch.down[c];
  const float* rowp = table + static_cast<std::size_t>(row) * K;
  const std::uint16_t* row16 =
      batch.down16[c] + static_cast<std::size_t>(row) * K;
  const float* x = batch.pair + static_cast<std::size_t>(c) * K;
  const std::uint32_t k_vec = K >> 2;
  const auto* row4 = reinterpret_cast<const float4*>(rowp);
  const auto* row4_16 = reinterpret_cast<const uint2*>(row16);
  float dot = 0.0F;
  for (std::uint32_t vi = tid; vi < k_vec; vi += kThreads) {
    const float4 v =
        kBf16 ? InkWidenBf16x4(row4_16[vi]) : row4[vi];
    const std::uint32_t k = vi * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + k);
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  for (std::uint32_t k = k_vec * 4 + tid; k < K; k += kThreads) {
    const float w = kBf16 ? InkWidenBf16(row16[k]) : rowp[k];
    dot += w * x[k];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  if (lane == 0) {
    s_warp[warp] = dot;
  }
  __syncthreads();
  if (warp == 0) {
    const std::uint32_t nwarps = kThreads >> 5;
    float block_sum = (lane < nwarps) ? s_warp[lane] : 0.0F;
    for (int offset = static_cast<int>(nwarps / 2); offset > 0; offset >>= 1) {
      block_sum += __shfl_xor(block_sum, offset);
    }
    if (lane == 0) {
      const float r = 0.0F;
      const float out = block_sum + r;
      batch.gate[static_cast<std::size_t>(c) * batch.rank + row] = out;
      if (c + 1 == batch.count) {
        batch.user_gate[row] = out;
      }
    }
  }
}

// Forward declaration: defined below with the single-row epilogue kernel;
// the rows kernels need the name visible at their template definitions.
template <bool kBf16>
__device__ float InkCtrlSmallRow(const float* row,
                                 const std::uint16_t* row16, const float* x,
                                 std::uint32_t k_vec, std::uint32_t lane);

// Rows RMS pair: the single-row kernel with blockIdx.y = row. Grid
// (count * 2, rows); block (2c + which, r) normalizes row r of control c's
// cur/message with the same per-thread squares, the same InkBlockSum tree
// and the same store order. The internal pair is rows-wide; the user pair
// rows advance by pair_stride.
__global__ void InkCtrlRmsPairKernelRows(InkCtrlBatchRows batch) {
  __shared__ float s_red[kThreads];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t c = blockIdx.x >> 1;
  const std::uint32_t which = blockIdx.x & 1u;
  const std::uint32_t r = blockIdx.y;
  if (c >= batch.count || r >= batch.rows) {
    return;
  }
  const float* src = which == 0
      ? batch.cur[c] + static_cast<std::size_t>(r) * batch.row_stride
      : batch.message[c] + static_cast<std::size_t>(r) * batch.msg_stride;
  float* dst = batch.pair + (static_cast<std::size_t>(r) * batch.count + c) *
                                 2 * batch.hidden +
      static_cast<std::size_t>(which) * batch.hidden;
  float* user = nullptr;
  if (c + 1 == batch.count) {
    user = batch.user_pair + static_cast<std::size_t>(r) * batch.pair_stride +
        static_cast<std::size_t>(which) * batch.hidden;
  }
  const std::uint32_t n = batch.hidden;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    acc += src[i] * src[i];
  }
  s_red[tid] = acc;
  const float total = InkBlockSum(s_red, tid);
  const float inv = rsqrtf(total / static_cast<float>(n) + batch.eps);
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    const float v = src[i] * inv;
    dst[i] = v;
    if (user != nullptr) {
      user[i] = v;
    }
  }
}

template <bool kBf16>
__global__ void InkCtrlDownKernelRows(InkCtrlBatchRows batch) {
  __shared__ float s_warp[16];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t index = blockIdx.x;
  const std::uint32_t c = index / batch.rank;
  const std::uint32_t row = index - c * batch.rank;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t K = batch.hidden * 2;
  const float* table = batch.down[c];
  const float* rowp = table + static_cast<std::size_t>(row) * K;
  const std::uint16_t* row16 =
      batch.down16[c] + static_cast<std::size_t>(row) * K;
  const float* x = batch.pair +
      (static_cast<std::size_t>(r) * batch.count + c) * K;
  const std::uint32_t k_vec = K >> 2;
  const auto* row4 = reinterpret_cast<const float4*>(rowp);
  const auto* row4_16 = reinterpret_cast<const uint2*>(row16);
  float dot = 0.0F;
  for (std::uint32_t vi = tid; vi < k_vec; vi += kThreads) {
    const float4 v =
        kBf16 ? InkWidenBf16x4(row4_16[vi]) : row4[vi];
    const std::uint32_t k = vi * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + k);
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  for (std::uint32_t k = k_vec * 4 + tid; k < K; k += kThreads) {
    const float w = kBf16 ? InkWidenBf16(row16[k]) : rowp[k];
    dot += w * x[k];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  if (lane == 0) {
    s_warp[warp] = dot;
  }
  __syncthreads();
  if (warp == 0) {
    const std::uint32_t nwarps = kThreads >> 5;
    float block_sum = (lane < nwarps) ? s_warp[lane] : 0.0F;
    for (int offset = static_cast<int>(nwarps / 2); offset > 0; offset >>= 1) {
      block_sum += __shfl_xor(block_sum, offset);
    }
    if (lane == 0) {
      const float rr = 0.0F;
      const float out = block_sum + rr;
      batch.gate[(static_cast<std::size_t>(r) * batch.count + c) * batch.rank +
                 row] = out;
      if (c + 1 == batch.count) {
        batch.user_gate[static_cast<std::size_t>(r) * batch.gate_stride +
                        row] = out;
      }
    }
  }
}

// One block per (control, rank row) for every token row: each thread reads
// its weight float4s once and dots them against all rows' pair vectors, so
// the weights cross the bus once per block instead of once per row. Every
// row keeps the per-thread accumulation order, the five xor shuffles and
// the warp tree of the per-row kernel; one barrier serves all rows.
template <bool kBf16>
__global__ void InkCtrlDownKernelRowsAll(InkCtrlBatchRows batch) {
  __shared__ float s_warp[8 * 16];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t index = blockIdx.x;
  const std::uint32_t c = index / batch.rank;
  const std::uint32_t row = index - c * batch.rank;
  if (c >= batch.count) {
    return;
  }
  const std::uint32_t R = batch.rows;
  const std::uint32_t K = batch.hidden * 2;
  const float* rowp = batch.down[c] + static_cast<std::size_t>(row) * K;
  const std::uint16_t* row16 =
      batch.down16[c] + static_cast<std::size_t>(row) * K;
  const auto* row4 = reinterpret_cast<const float4*>(rowp);
  const auto* row4_16 = reinterpret_cast<const uint2*>(row16);
  const std::uint32_t k_vec = K >> 2;
  float dot[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t vi = tid; vi < k_vec; vi += kThreads) {
    const float4 v =
        kBf16 ? InkWidenBf16x4(row4_16[vi]) : row4[vi];
    const std::uint32_t k = vi * 4;
    for (std::uint32_t r = 0; r < R; ++r) {
      const float* x = batch.pair +
          (static_cast<std::size_t>(r) * batch.count + c) * K;
      const float4 xv = *reinterpret_cast<const float4*>(x + k);
      dot[r] += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
    }
  }
  for (std::uint32_t k = k_vec * 4 + tid; k < K; k += kThreads) {
    const float w = kBf16 ? InkWidenBf16(row16[k]) : rowp[k];
    for (std::uint32_t r = 0; r < R; ++r) {
      const float* x = batch.pair +
          (static_cast<std::size_t>(r) * batch.count + c) * K;
      dot[r] += w * x[k];
    }
  }
  for (std::uint32_t r = 0; r < R; ++r) {
    float d = dot[r];
    for (int offset = 16; offset > 0; offset >>= 1) {
      d += __shfl_xor(d, offset);
    }
    if (lane == 0) {
      s_warp[r * 16 + warp] = d;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const std::uint32_t nwarps = kThreads >> 5;
    for (std::uint32_t r = 0; r < R; ++r) {
      float block_sum = (lane < nwarps) ? s_warp[r * 16 + lane] : 0.0F;
      for (int offset = static_cast<int>(nwarps / 2); offset > 0;
           offset >>= 1) {
        block_sum += __shfl_xor(block_sum, offset);
      }
      if (lane == 0) {
        const float rz = 0.0F;
        const float out = block_sum + rz;
        batch.gate[(static_cast<std::size_t>(r) * batch.count + c) *
                       batch.rank +
                   row] = out;
        if (c + 1 == batch.count) {
          batch.user_gate[static_cast<std::size_t>(r) * batch.gate_stride +
                          row] = out;
        }
      }
    }
  }
}

template <bool kBf16>
__global__ void InkCtrlEpilogueKernelRows(InkCtrlBatchRows batch) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t warp_id = blockIdx.x * 8u + warp;
  const std::uint32_t work = batch.count * batch.hidden;
  const std::uint32_t r = blockIdx.y;
  if (warp_id >= work || r >= batch.rows) {
    return;
  }
  const std::uint32_t c = warp_id / batch.hidden;
  const std::uint32_t i = warp_id - c * batch.hidden;
  const std::uint32_t k_vec = batch.rank >> 2;
  const float* gate = batch.gate +
      (static_cast<std::size_t>(r) * batch.count + c) * batch.rank;
  const float g = InkCtrlSmallRow<kBf16>(
      batch.gain_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.gain16[c] + static_cast<std::size_t>(i) * batch.rank, gate, k_vec,
      lane);
  const float f = InkCtrlSmallRow<kBf16>(
      batch.forget_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.forget16[c] + static_cast<std::size_t>(i) * batch.rank, gate,
      k_vec, lane);
  float* cur = batch.cur[c] + static_cast<std::size_t>(r) * batch.row_stride;
  const float* message =
      batch.message[c] + static_cast<std::size_t>(r) * batch.msg_stride;
  if (lane == 0) {
    if (c + 1 == batch.count) {
      batch.user_gain[static_cast<std::size_t>(r) * batch.out_stride + i] = g;
      batch.user_forget[static_cast<std::size_t>(r) * batch.out_stride + i] =
          f;
    }
    const float cur_v = cur[i];
    cur[i] = cur_v - tanhf(f) * cur_v + tanhf(g) * message[i];
  }
}

// One wave per (control, output) for every token row: the gain row and the
// forget row are loaded once and the small-row arithmetic runs for each row
// in turn, with the same per-row dot order, xor tree and tail adds.
template <bool kBf16>
__global__ void InkCtrlEpilogueKernelRowsAll(InkCtrlBatchRows batch) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t warp_id = blockIdx.x * 8u + warp;
  const std::uint32_t work = batch.count * batch.hidden;
  if (warp_id >= work) {
    return;
  }
  const std::uint32_t c = warp_id / batch.hidden;
  const std::uint32_t i = warp_id - c * batch.hidden;
  const std::uint32_t k_vec = batch.rank >> 2;
  const std::uint32_t R = batch.rows;
  float4 gq = {0.0F, 0.0F, 0.0F, 0.0F};
  float4 fq = {0.0F, 0.0F, 0.0F, 0.0F};
  if (lane < k_vec) {
    gq = kBf16 ? InkWidenBf16x4(
                      reinterpret_cast<const uint2*>(
                          batch.gain16[c] +
                          static_cast<std::size_t>(i) * batch.rank)[lane])
                : reinterpret_cast<const float4*>(
                      batch.gain_w[c] +
                      static_cast<std::size_t>(i) * batch.rank)[lane];
    fq = kBf16 ? InkWidenBf16x4(
                      reinterpret_cast<const uint2*>(
                          batch.forget16[c] +
                          static_cast<std::size_t>(i) * batch.rank)[lane])
                : reinterpret_cast<const float4*>(
                      batch.forget_w[c] +
                      static_cast<std::size_t>(i) * batch.rank)[lane];
  }
  for (std::uint32_t r = 0; r < R; ++r) {
    const float* gate = batch.gate +
        (static_cast<std::size_t>(r) * batch.count + c) * batch.rank;
    float gd = 0.0F;
    float fd = 0.0F;
    if (lane < k_vec) {
      const float4 xv = reinterpret_cast<const float4*>(gate)[lane];
      gd += (gq.x * xv.x) + (gq.y * xv.y) + (gq.z * xv.z) + (gq.w * xv.w);
      fd += (fq.x * xv.x) + (fq.y * xv.y) + (fq.z * xv.z) + (fq.w * xv.w);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      gd += __shfl_xor(gd, offset);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      fd += __shfl_xor(fd, offset);
    }
    gd += 0.0F;
    gd += 0.0F;
    gd += 0.0F;
    gd += 0.0F;
    fd += 0.0F;
    fd += 0.0F;
    fd += 0.0F;
    fd += 0.0F;
    float* cur = batch.cur[c] + static_cast<std::size_t>(r) * batch.row_stride;
    const float* message =
        batch.message[c] + static_cast<std::size_t>(r) * batch.msg_stride;
    if (lane == 0) {
      if (c + 1 == batch.count) {
        batch.user_gain[static_cast<std::size_t>(r) * batch.out_stride + i] =
            gd;
        batch.user_forget[static_cast<std::size_t>(r) * batch.out_stride +
                          i] = fd;
      }
      const float cur_v = cur[i];
      cur[i] = cur_v - tanhf(fd) * cur_v + tanhf(gd) * message[i];
    }
  }
}

template <bool kBf16>
__device__ float InkCtrlSmallRow(const float* row, const std::uint16_t* row16,
                                 const float* x, std::uint32_t k_vec,
                                 std::uint32_t lane) {
  float dot = 0.0F;
  if (lane < k_vec) {
    const float4 v = kBf16 ? InkWidenBf16x4(
                                 reinterpret_cast<const uint2*>(row16)[lane])
                           : reinterpret_cast<const float4*>(row)[lane];
    const float4 xv = reinterpret_cast<const float4*>(x)[lane];
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  // The 256-thread row adds the seven empty warps (three +0) and then +0
  // at the store. Finite values keep the same bits; this is that sequence.
  dot += 0.0F;
  dot += 0.0F;
  dot += 0.0F;
  dot += 0.0F;
  return dot;
}

template <bool kBf16>
__global__ void InkCtrlEpilogueKernel(InkCtrlBatch batch) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t warp_id = blockIdx.x * 8u + warp;
  const std::uint32_t work = batch.count * batch.hidden;
  if (warp_id >= work) {
    return;
  }
  const std::uint32_t c = warp_id / batch.hidden;
  const std::uint32_t i = warp_id - c * batch.hidden;
  const std::uint32_t k_vec = batch.rank >> 2;
  const float* gate = batch.gate + static_cast<std::size_t>(c) * batch.rank;
  const float g = InkCtrlSmallRow<kBf16>(
      batch.gain_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.gain16[c] + static_cast<std::size_t>(i) * batch.rank, gate, k_vec,
      lane);
  const float f = InkCtrlSmallRow<kBf16>(
      batch.forget_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.forget16[c] + static_cast<std::size_t>(i) * batch.rank, gate,
      k_vec, lane);
  if (lane == 0) {
    if (c + 1 == batch.count) {
      batch.user_gain[i] = g;
      batch.user_forget[i] = f;
    }
    const float cur = batch.cur[c][i];
    batch.cur[c][i] =
        cur - tanhf(f) * cur + tanhf(g) * batch.message[c][i];
  }
}

// SUPERROC_INK_DECODE_KFAST bit 2: the rank-64 dots with both halves of every
// warp loading — lanes 0-15 own output A's 16 float4 partials, lanes 16-31
// own output B's, so no half-warp sits idle. The dropped lane-16 xor only
// ever added +0.0F (it is re-added explicitly), then the 8/4/2/1 xors stay
// inside each 16-lane group; the four +0.0F tail adds and the lane-0 /
// lane-16 epilogue writes are kept. Same partials, same tree -> identical.
template <bool kBf16>
__device__ __forceinline__ float InkCtrlSmallRowKF(
    const float* row, const std::uint16_t* row16, const float* x,
    std::uint32_t k_vec, std::uint32_t sub) {
  float dot = 0.0F;
  if (sub < k_vec) {
    const float4 v = kBf16 ? InkWidenBf16x4(
                                 reinterpret_cast<const uint2*>(row16)[sub])
                           : reinterpret_cast<const float4*>(row)[sub];
    const float4 xv = reinterpret_cast<const float4*>(x)[sub];
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  dot += 0.0F;
  for (int offset = 8; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }
  dot += 0.0F;
  dot += 0.0F;
  dot += 0.0F;
  dot += 0.0F;
  return dot;
}

template <bool kBf16>
__global__ void InkCtrlEpilogueKernelKF(InkCtrlBatch batch) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t warp_id = blockIdx.x * 8u + warp;
  const std::uint32_t work = batch.count * batch.hidden;
  const std::uint32_t g = lane >> 4;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t out_idx = warp_id * 2u + g;
  // Keep every lane live for the warp shuffles; an out-of-range lane group
  // reads output 0's row and skips the epilogue (both halves of a warp are
  // either in range or the whole warp is past the end, so no real output is
  // affected).
  const bool active = out_idx < work;
  const std::uint32_t idx = active ? out_idx : 0U;
  const std::uint32_t c = idx / batch.hidden;
  const std::uint32_t i = idx - c * batch.hidden;
  const std::uint32_t k_vec = batch.rank >> 2;
  const float* gate = batch.gate + static_cast<std::size_t>(c) * batch.rank;
  const float gv = InkCtrlSmallRowKF<kBf16>(
      batch.gain_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.gain16[c] + static_cast<std::size_t>(i) * batch.rank, gate, k_vec,
      sub);
  const float fv = InkCtrlSmallRowKF<kBf16>(
      batch.forget_w[c] + static_cast<std::size_t>(i) * batch.rank,
      batch.forget16[c] + static_cast<std::size_t>(i) * batch.rank, gate,
      k_vec, sub);
  if (active && sub == 0) {
    if (c + 1 == batch.count) {
      batch.user_gain[i] = gv;
      batch.user_forget[i] = fv;
    }
    const float cur = batch.cur[c][i];
    batch.cur[c][i] = cur - tanhf(fv) * cur + tanhf(gv) * batch.message[c][i];
  }
}

// COUNT is a template parameter (1..6); the k loops are unrolled WITHOUT
// reordering the additions (k ascending everywhere, same as the sequential
// version). The 2*count reductions run in ONE shared-memory pass: s_red holds
// all 2*count values and each is reduced with EXACTLY InkBlockSum's tree
// (same stride pairings, same order, same barriers), so every value's sum is
// bit-identical.
template <unsigned COUNT>
__device__ void InkDepthMixWriteT(Inkling2MixArgs args, const float* query,
                                  float* out, std::uint32_t dim,
                                  std::uint32_t copies, float eps) {
  __shared__ float s_red[2 * COUNT][kThreads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    const float qi = query[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    for (std::uint32_t c = 0; c < copies; ++c) {
      out[static_cast<std::size_t>(c) * dim + i] = acc;
    }
  }
}

__device__ void InkQwenRms(const float* x, const float* weight, float* out,
                           std::uint32_t n, float eps) {
  __shared__ float s_sum[kThreads];
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    const float val = x[i];
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(n) + eps);
  for (std::uint32_t i = tid; i < n; i += kThreads) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    out[i] = (x[i] * inv_rms) * w;
  }
}

template <unsigned COUNT>
__global__ void InkDepthMixCopiesKernelT(Inkling2MixArgs args,
                                         const float* query, float* out,
                                         std::uint32_t dim,
                                         std::uint32_t copies, float eps) {
  InkDepthMixWriteT<COUNT>(args, query, out, dim, copies, eps);
}

// Rows depth-mix copies: the single-block kernel with blockIdx.y = row.
// Grid (1, rows); block (0, r) writes row r's `copies` adjacent [dim]
// buffers from row r's states and query with the same sums. Row blocks are
// contiguous: query row r at query_rows + r * dim, out row r (copies * dim
// floats) at out_rows + r * copies * dim.
template <unsigned COUNT>
__global__ void InkDepthMixCopiesKernelTRows(
    const Inkling2MixArgs* args_rows, const float* query_rows, float* out_rows,
    std::uint32_t dim, std::uint32_t copies, float eps) {
  const std::uint32_t r = blockIdx.y;
  const Inkling2MixArgs args = args_rows[r];
  InkDepthMixWriteT<COUNT>(args, query_rows + static_cast<std::size_t>(r) * dim,
                           out_rows + static_cast<std::size_t>(r) * copies * dim,
                           dim, copies, eps);
}

// Broadcast-query copies: query_single is one [dim] block shared by all rows,
// and the rows' mix arguments ride in the kernel arguments, so the pass needs
// neither a staging launch nor an upload. Same arithmetic.
template <unsigned COUNT>
__global__ void InkDepthMixCopiesKernelTRowsBC(
    Inkling2MixArgs8 args8, const float* query_single,
    float* out_rows, std::uint32_t dim, std::uint32_t copies, float eps) {
  const std::uint32_t r = blockIdx.y;
  const Inkling2MixArgs args = args8.a[r];
  InkDepthMixWriteT<COUNT>(args, query_single,
                           out_rows + static_cast<std::size_t>(r) * copies * dim,
                           dim, copies, eps);
}

__device__ void InkQuantRow(const float* row, int8_t* qs, float* ds,
                            std::uint32_t n) {
  if (qs == nullptr || ds == nullptr || (n % 32u) != 0u) {
    return;
  }
  const int nb = static_cast<int>(n / 32u);
  for (int b = static_cast<int>(threadIdx.x); b < nb;
       b += static_cast<int>(blockDim.x)) {
    superroc_fp4_q8_1_quant_block(row, qs, ds, b);
  }
}

// SUPERROC_INK_DECODE_KFAST bit 0 fast tails (depthmix-rms). The shared tree the
// mix and RMS reductions use runs strides 128, 64, 32 across warps and then
// 16..1 inside warp 0. The last five levels are reproduced with warp-0
// __shfl_down_sync at the same offsets (lane t adds lane t+off), which is
// the same pairing and the same addition order, so every sum is bit-exact.
template <unsigned COUNT>
__device__ __forceinline__ void InkBlockSumTail2C(
    float (&s_red)[2 * COUNT][kThreads], std::uint32_t tid) {
  if (tid < 32) {
    float r[2 * COUNT];
#pragma unroll
    for (unsigned v = 0; v < 2 * COUNT; ++v) {
      r[v] = s_red[v][tid];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        r[v] += __shfl_down_sync(0xffffffffffffffffULL, r[v], off);
      }
    }
    if (tid == 0) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][0] = r[v];
      }
    }
  }
}

__device__ __forceinline__ void InkBlockSumTail1(float* s, std::uint32_t tid) {
  if (tid < 32) {
    float v = s[tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffffffffffULL, v, off);
    }
    if (tid == 0) {
      s[0] = v;
    }
  }
}

// One block, COUNT states: the depth-mix write kept in registers, the gamma
// RMS on the same registers, then the optional Q8_1 rows quantised in one
// pass. Every arithmetic step keeps the original order (ascending i for the
// mix sums and the sum of squares, ink block-sum tree for both reductions,
// the same softmax, the same Q8 block quant). dim <= 32*256 keeps one mix
// value per 9-iteration slot in registers; a wider row falls back to the
// original two-kernel write/re-read path, so no row is ever dropped.
constexpr std::uint32_t kInkRmsMaxPerThread = 32;

template <unsigned COUNT>
__global__ void InkDepthMixRmsKernelTKF(Inkling2MixArgs args,
                                        const float* query, float* out,
                                        const float* gamma, std::uint32_t dim,
                                        float eps, int8_t* qs, float* ds,
                                        int8_t* qs1, float* ds1, int8_t* qs2,
                                        float* ds2) {
  if (dim > kInkRmsMaxPerThread * kThreads) {
    // Wide row: keep today's exact path.
    InkDepthMixWriteT<COUNT>(args, query, out, dim, 1, eps);
    __syncthreads();
    InkQwenRms(out, gamma, out, dim, eps);
    if (qs != nullptr || qs1 != nullptr || qs2 != nullptr) {
      __syncthreads();
      InkQuantRow(out, qs, ds, dim);
      InkQuantRow(out, qs1, ds1, dim);
      InkQuantRow(out, qs2, ds2, dim);
    }
    return;
  }

  __shared__ float s_red[2 * COUNT][kThreads];
  __shared__ float s_sum[kThreads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));

  // Mix sums: unrolled so each thread keeps its loads in flight; the
  // per-thread accumulation stays ascending in i (same order as the
  // sequential loop).
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
#pragma unroll 8
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    const float qi = query[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kThreads / 2; stride >= 32U; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  InkBlockSumTail2C<COUNT>(s_red, tid);
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();

  // Mix rows kept in registers (one store per element after the norm) and
  // the sum of squares accumulated from them in ascending i order.
  float mix[kInkRmsMaxPerThread];
  float sum_sq = 0.0F;
  std::uint32_t n_slot = 0;
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    mix[n_slot] = acc;
    sum_sq += acc * acc;
    ++n_slot;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride >= 32U; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  InkBlockSumTail1(s_sum, tid);
  __syncthreads();
  const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(dim) + eps);
  for (std::uint32_t i = tid, j = 0; i < dim; i += kThreads, ++j) {
    const float w = (gamma != nullptr) ? gamma[i] : 1.0F;
    out[i] = (mix[j] * inv_rms) * w;
  }
  if (qs != nullptr || qs1 != nullptr || qs2 != nullptr) {
    __syncthreads();
    // The three Q8_1 rows quantise disjoint 32-element blocks; give each
    // (row, block) one thread so all three run at once (same block quant,
    // each block independent -> identical codes and scales).
    const int nb = static_cast<int>(dim / 32U);
    const int total = 3 * nb;
    for (int w = static_cast<int>(tid); w < total;
         w += static_cast<int>(kThreads)) {
      const int which = w / nb;
      const int b = w - which * nb;
      if (which == 0) {
        if (qs != nullptr) {
          superroc_fp4_q8_1_quant_block(out, qs, ds, b);
        }
      } else if (which == 1) {
        if (qs1 != nullptr) {
          superroc_fp4_q8_1_quant_block(out, qs1, ds1, b);
        }
      } else {
        if (qs2 != nullptr) {
          superroc_fp4_q8_1_quant_block(out, qs2, ds2, b);
        }
      }
    }
  }
}

template <unsigned COUNT>
__global__ void InkDepthMixRmsKernelT(Inkling2MixArgs args, const float* query,
                                      float* out, const float* gamma,
                                      std::uint32_t dim, float eps, int8_t* qs,
                                      float* ds, int8_t* qs1, float* ds1,
                                      int8_t* qs2, float* ds2) {
  InkDepthMixWriteT<COUNT>(args, query, out, dim, 1, eps);
  __syncthreads();
  InkQwenRms(out, gamma, out, dim, eps);
  if (qs != nullptr || qs1 != nullptr || qs2 != nullptr) {
    __syncthreads();
    InkQuantRow(out, qs, ds, dim);
    InkQuantRow(out, qs1, ds1, dim);
    InkQuantRow(out, qs2, ds2, dim);
  }
}

// Rows depth-mix RMS: the single-block kernel with blockIdx.y = row. Grid
// (1, rows); block (0, r) mixes row r's states, applies the shared gamma
// RMS and the optional per-row Q8_1 rows with the same operations. Row
// blocks are contiguous ([dim] floats; Q8 rows hold dim int8 codes +
// dim / 32 float scales). Broadcast query, arguments by value.
template <unsigned COUNT>
__global__ void InkDepthMixRmsKernelTRowsBC(
    Inkling2MixArgs8 args8, const float* query_single,
    float* out_rows, const float* gamma, std::uint32_t dim, float eps,
    int8_t* qs_rows, float* ds_rows, int8_t* qs1_rows, float* ds1_rows,
    int8_t* qs2_rows, float* ds2_rows) {
  const std::uint32_t r = blockIdx.y;
  const std::size_t qn = static_cast<std::size_t>(dim) / 32u;
  const std::size_t qcodes = static_cast<std::size_t>(dim);
  const Inkling2MixArgs args = args8.a[r];
  float* out = out_rows + static_cast<std::size_t>(r) * dim;
  int8_t* qs = qs_rows != nullptr
      ? qs_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds = ds_rows != nullptr ? ds_rows + static_cast<std::size_t>(r) * qn
                                 : nullptr;
  int8_t* qs1 = qs1_rows != nullptr
      ? qs1_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds1 = ds1_rows != nullptr
      ? ds1_rows + static_cast<std::size_t>(r) * qn
      : nullptr;
  int8_t* qs2 = qs2_rows != nullptr
      ? qs2_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds2 = ds2_rows != nullptr
      ? ds2_rows + static_cast<std::size_t>(r) * qn
      : nullptr;
  InkDepthMixWriteT<COUNT>(args, query_single, out, dim, 1, eps);
  __syncthreads();
  InkQwenRms(out, gamma, out, dim, eps);
  if (qs != nullptr || qs1 != nullptr || qs2 != nullptr) {
    __syncthreads();
    InkQuantRow(out, qs, ds, dim);
    InkQuantRow(out, qs1, ds1, dim);
    InkQuantRow(out, qs2, ds2, dim);
  }
}

template <unsigned COUNT>
__global__ void InkDepthMixRmsKernelTRows(
    const Inkling2MixArgs* args_rows, const float* query_rows, float* out_rows,
    const float* gamma, std::uint32_t dim, float eps, int8_t* qs_rows,
    float* ds_rows, int8_t* qs1_rows, float* ds1_rows, int8_t* qs2_rows,
    float* ds2_rows) {
  const std::uint32_t r = blockIdx.y;
  const std::size_t qn = static_cast<std::size_t>(dim) / 32u;
  const std::size_t qcodes = static_cast<std::size_t>(dim);
  const Inkling2MixArgs args = args_rows[r];
  float* out = out_rows + static_cast<std::size_t>(r) * dim;
  int8_t* qs = qs_rows != nullptr
      ? qs_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds = ds_rows != nullptr ? ds_rows + static_cast<std::size_t>(r) * qn
                                 : nullptr;
  int8_t* qs1 = qs1_rows != nullptr
      ? qs1_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds1 = ds1_rows != nullptr
      ? ds1_rows + static_cast<std::size_t>(r) * qn
      : nullptr;
  int8_t* qs2 = qs2_rows != nullptr
      ? qs2_rows + static_cast<std::size_t>(r) * qcodes
      : nullptr;
  float* ds2 = ds2_rows != nullptr
      ? ds2_rows + static_cast<std::size_t>(r) * qn
      : nullptr;
  InkDepthMixWriteT<COUNT>(args, query_rows + static_cast<std::size_t>(r) * dim,
                           out, dim, 1, eps);
  __syncthreads();
  InkQwenRms(out, gamma, out, dim, eps);
  if (qs != nullptr || qs1 != nullptr || qs2 != nullptr) {
    __syncthreads();
    InkQuantRow(out, qs, ds, dim);
    InkQuantRow(out, qs1, ds1, dim);
    InkQuantRow(out, qs2, ds2, dim);
  }
}

// Rows depth-mix RMS rows: the multi-block kernel with blockIdx.y = row.
// Grid (n_cols, rows); block (col, r) mixes row r's states against the shared
// [n_cols][dim] query's column, then that column's shared-gamma RMS and
// optional per-row Q8_1, with the same operations in the same order.
// Arguments by value.
template <unsigned COUNT>
__global__ void InkDepthMixRmsRowsKernelTRowsBC(
    Inkling2MixArgs8 args8, const float* query_single,
    float* out_rows, const float* w0, const float* w1, const float* w2,
    std::uint32_t n_cols, std::uint32_t dim, float eps, int8_t* qs0_rows,
    float* ds0_rows, int8_t* qs1_rows, float* ds1_rows, int8_t* qs2_rows,
    float* ds2_rows) {
  __shared__ float s_red[2 * COUNT][kThreads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::size_t qn = static_cast<std::size_t>(dim) / 32u;
  const std::size_t qcodes = static_cast<std::size_t>(dim);
  const Inkling2MixArgs args = args8.a[r];
  const float* q = query_single + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  float* dst = out_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
  __syncthreads();
  const float* gamma = col == 0 ? w0 : col == 1 ? w1 : w2;
  InkQwenRms(dst, gamma, dst, dim, eps);
  int8_t* qs = col == 0 ? qs0_rows : col == 1 ? qs1_rows : qs2_rows;
  float* ds = col == 0 ? ds0_rows : col == 1 ? ds1_rows : ds2_rows;
  if (qs != nullptr) {
    qs += static_cast<std::size_t>(r) * qcodes;
    ds += static_cast<std::size_t>(r) * qn;
    __syncthreads();
    InkQuantRow(dst, qs, ds, dim);
  }
}

template <unsigned COUNT>
__global__ void InkDepthMixRmsRowsKernelTRows(
    const Inkling2MixArgs* args_rows, const float* query_rows, float* out_rows,
    const float* w0, const float* w1, const float* w2, std::uint32_t n_cols,
    std::uint32_t dim, float eps, int8_t* qs0_rows, float* ds0_rows,
    int8_t* qs1_rows, float* ds1_rows, int8_t* qs2_rows, float* ds2_rows) {
  __shared__ float s_red[2 * COUNT][kThreads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::size_t qn = static_cast<std::size_t>(dim) / 32u;
  const std::size_t qcodes = static_cast<std::size_t>(dim);
  const Inkling2MixArgs args = args_rows[r];
  const float* q = query_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  float* dst = out_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
  __syncthreads();
  const float* gamma = col == 0 ? w0 : col == 1 ? w1 : w2;
  InkQwenRms(dst, gamma, dst, dim, eps);
  int8_t* qs = col == 0 ? qs0_rows : col == 1 ? qs1_rows : qs2_rows;
  float* ds = col == 0 ? ds0_rows : col == 1 ? ds1_rows : ds2_rows;
  if (qs != nullptr) {
    qs += static_cast<std::size_t>(r) * qcodes;
    ds += static_cast<std::size_t>(r) * qn;
    __syncthreads();
    InkQuantRow(dst, qs, ds, dim);
  }
}

__global__ void InkRmsRowsKernel(float* x0, const float* w0, float* x1,
                                 const float* w1, float* x2, const float* w2,
                                 std::uint32_t n, float eps, int8_t* qs0,
                                 float* ds0, int8_t* qs1, float* ds1,
                                 int8_t* qs2, float* ds2) {
  float* x = blockIdx.x == 0 ? x0 : blockIdx.x == 1 ? x1 : x2;
  const float* w = blockIdx.x == 0 ? w0 : blockIdx.x == 1 ? w1 : w2;
  int8_t* qs = blockIdx.x == 0 ? qs0 : blockIdx.x == 1 ? qs1 : qs2;
  float* ds = blockIdx.x == 0 ? ds0 : blockIdx.x == 1 ? ds1 : ds2;
  InkQwenRms(x, w, x, n, eps);
  if (qs != nullptr) {
    __syncthreads();
    InkQuantRow(x, qs, ds, n);
  }
}

// Rows RMS norm rows: the multi-block kernel with blockIdx.y = row. Grid
// (n_rows, rows); block (sel, r) norms row r of input sel in place with the
// shared gamma, then that row's optional Q8_1, with the same operations.
// Input/Q8 row blocks are contiguous ([n] floats; Q8 rows hold n int8 codes
// + n / 32 float scales).
__global__ void InkRmsRowsKernelRows(float* x0_rows, const float* w0,
                                    float* x1_rows, const float* w1,
                                    float* x2_rows, const float* w2,
                                    std::uint32_t n, float eps,
                                    int8_t* qs0_rows, float* ds0_rows,
                                    int8_t* qs1_rows, float* ds1_rows,
                                    int8_t* qs2_rows, float* ds2_rows) {
  const std::uint32_t sel = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::size_t qn = static_cast<std::size_t>(n) / 32u;
  float* x = sel == 0 ? x0_rows + static_cast<std::size_t>(r) * n
      : sel == 1      ? x1_rows + static_cast<std::size_t>(r) * n
                      : x2_rows + static_cast<std::size_t>(r) * n;
  const float* w = sel == 0 ? w0 : sel == 1 ? w1 : w2;
  int8_t* qs = sel == 0 ? qs0_rows : sel == 1 ? qs1_rows : qs2_rows;
  float* ds = sel == 0 ? ds0_rows : sel == 1 ? ds1_rows : ds2_rows;
  if (qs != nullptr) {
    qs += static_cast<std::size_t>(r) * n;
    ds += static_cast<std::size_t>(r) * (static_cast<std::size_t>(n) / 32u);
  }
  InkQwenRms(x, w, x, n, eps);
  if (qs != nullptr) {
    __syncthreads();
    InkQuantRow(x, qs, ds, n);
  }
}

// The multi-block strided rows RMS norm. Grid (n_rows, rows); block
// (sel, r) is the single-row InkRmsRowsKernel body on row r of input sel
// (own row stride) with the shared gamma, then that row's optional Q8_1
// (own code/scale strides), so every output is bit-identical by
// construction. Unlike InkRmsRowsKernelRows (contiguous row blocks), every
// per-token pointer carries its own stride.
__global__ void InkRmsRowsKernelStrided(
    float* x0, std::uint32_t x0_stride, const float* w0, float* x1,
    std::uint32_t x1_stride, const float* w1, float* x2,
    std::uint32_t x2_stride, const float* w2, std::uint32_t n, float eps,
    int8_t* qs0, std::uint32_t qs0_stride, float* ds0,
    std::uint32_t ds0_stride, int8_t* qs1, std::uint32_t qs1_stride,
    float* ds1, std::uint32_t ds1_stride, int8_t* qs2,
    std::uint32_t qs2_stride, float* ds2, std::uint32_t ds2_stride) {
  const std::uint32_t sel = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  float* x = sel == 0 ? x0 + static_cast<std::size_t>(r) * x0_stride
      : sel == 1      ? x1 + static_cast<std::size_t>(r) * x1_stride
                      : x2 + static_cast<std::size_t>(r) * x2_stride;
  const float* w = sel == 0 ? w0 : sel == 1 ? w1 : w2;
  int8_t* qs = sel == 0 ? qs0 : sel == 1 ? qs1 : qs2;
  float* ds = sel == 0 ? ds0 : sel == 1 ? ds1 : ds2;
  if (qs != nullptr) {
    qs += static_cast<std::size_t>(r) *
        (sel == 0 ? qs0_stride : sel == 1 ? qs1_stride : qs2_stride);
    ds += static_cast<std::size_t>(r) *
        (sel == 0 ? ds0_stride : sel == 1 ? ds1_stride : ds2_stride);
  }
  InkQwenRms(x, w, x, n, eps);
  if (qs != nullptr) {
    __syncthreads();
    InkQuantRow(x, qs, ds, n);
  }
}

// Per-column depth mix (the body of Inkling2DepthMixKernel) then that row's
// gamma RMS. One block per column, so the launch stays multi-block.
// COUNT templated and the k loops unrolled exactly like InkDepthMixWriteT
// (same order, same tree), so the mix is bit-identical; the RMS/quant tail is
// unchanged.
template <unsigned COUNT>
__global__ void InkDepthMixRmsRowsKernelT(Inkling2MixArgs args,
                                          const float* query, float* out,
                                          const float* w0, const float* w1,
                                          const float* w2, std::uint32_t dim,
                                          float eps, int8_t* qs0, float* ds0,
                                          int8_t* qs1, float* ds1,
                                          int8_t* qs2, float* ds2) {
  __shared__ float s_red[2 * COUNT][kThreads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const float* q = query + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  float* dst = out + static_cast<std::size_t>(col) * dim;
  for (std::uint32_t i = tid; i < dim; i += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
  __syncthreads();
  const float* gamma = col == 0 ? w0 : col == 1 ? w1 : w2;
  InkQwenRms(dst, gamma, dst, dim, eps);
  int8_t* qs = col == 0 ? qs0 : col == 1 ? qs1 : qs2;
  float* ds = col == 0 ? ds0 : col == 1 ? ds1 : ds2;
  if (qs != nullptr) {
    __syncthreads();
    InkQuantRow(dst, qs, ds, dim);
  }
}

}  // namespace

void LaunchInkling2ControlFused(const float* const* down,
                                const float* const* gain_w,
                                const float* const* forget_w,
                                float* const* cur, const float* const* message,
                                std::uint32_t count, float* gate_pair,
                                float* gate, float* gain, float* forget,
                                std::uint32_t rank, std::uint32_t hidden,
                                float eps, hipStream_t stream) {
  if (count < 1 || count > kMaxCount ||
      !Inkling2ControlFusedShapeOk(hidden, rank)) {
    throw std::runtime_error(
        "inkling2 fused control: count " + std::to_string(count) +
        " hidden " + std::to_string(hidden) + " rank " + std::to_string(rank) +
        " outside count 1..4, hidden 4..8192 multiple of 4, rank 4..128 "
        "multiple of 4");
  }
  if (!Align16(gate_pair) || !Align16(gate) || !Align16(gain) ||
      !Align16(forget)) {
    throw std::runtime_error(
        "inkling2 fused control: scratch pointer is not 16-byte aligned");
  }
  InkCtrlBatch batch{};
  batch.count = count;
  batch.hidden = hidden;
  batch.rank = rank;
  batch.eps = eps;
  batch.user_pair = gate_pair;
  batch.user_gate = gate;
  batch.user_gain = gain;
  batch.user_forget = forget;
  const std::size_t down_n =
      static_cast<std::size_t>(rank) * hidden * 2;
  const std::size_t gain_n = static_cast<std::size_t>(hidden) * rank;
  bool use_bf16 = true;
  for (std::uint32_t c = 0; c < count; ++c) {
    if (!Align16(down[c]) || !Align16(gain_w[c]) || !Align16(forget_w[c]) ||
        !Align16(cur[c]) || !Align16(message[c])) {
      throw std::runtime_error(
          "inkling2 fused control: a weight or vector is not 16-byte aligned");
    }
    batch.down[c] = down[c];
    batch.gain_w[c] = gain_w[c];
    batch.forget_w[c] = forget_w[c];
    batch.cur[c] = cur[c];
    batch.message[c] = message[c];
    batch.down16[c] = Inkling2Bf16ShadowLossy(down[c], down_n, stream);
    batch.gain16[c] = Inkling2Bf16ShadowLossy(gain_w[c], gain_n, stream);
    batch.forget16[c] = Inkling2Bf16ShadowLossy(forget_w[c], gain_n, stream);
    if (batch.down16[c] == nullptr || batch.gain16[c] == nullptr ||
        batch.forget16[c] == nullptr) {
      use_bf16 = false;
    }
  }
  EnsureScratch();
  batch.pair = Scratch().pair;
  batch.gate = Scratch().gate;
  InkCtrlRmsPairKernel<<<count * 2, kThreads, 0, stream>>>(batch);
  CheckLaunch("InkCtrlRmsPairKernel");
  if (use_bf16) {
    InkCtrlDownKernel<true><<<count * rank, kThreads, 0, stream>>>(batch);
  } else {
    InkCtrlDownKernel<false><<<count * rank, kThreads, 0, stream>>>(batch);
  }
  CheckLaunch("InkCtrlDownKernel");
  const std::uint32_t warps = count * hidden;
  if (Inkling2DecodeKfast(2)) {
    const std::uint32_t grid = (warps + 15u) / 16u;
    if (use_bf16) {
      InkCtrlEpilogueKernelKF<true><<<grid, kThreads, 0, stream>>>(batch);
    } else {
      InkCtrlEpilogueKernelKF<false><<<grid, kThreads, 0, stream>>>(batch);
    }
    CheckLaunch("InkCtrlEpilogueKernelKF");
    return;
  }
  const std::uint32_t grid = (warps + 7u) / 8u;
  if (use_bf16) {
    InkCtrlEpilogueKernel<true><<<grid, kThreads, 0, stream>>>(batch);
  } else {
    InkCtrlEpilogueKernel<false><<<grid, kThreads, 0, stream>>>(batch);
  }
  CheckLaunch("InkCtrlEpilogueKernel");
}

void LaunchInkling2ControlFusedRows(
    const float* const* down, const float* const* gain_w,
    const float* const* forget_w, float* const* cur_rows,
    const float* const* message_rows, std::uint32_t count, float* gate_pair_rows,
    float* gate_rows, float* gain_rows, float* forget_rows, std::uint32_t rank,
    std::uint32_t hidden, float eps, std::uint32_t rows,
    std::uint32_t row_stride, std::uint32_t pair_stride,
    std::uint32_t gate_stride, std::uint32_t out_stride, hipStream_t stream,
    std::uint32_t msg_stride) {
  if (count < 1 || count > kMaxCount ||
      !Inkling2ControlFusedShapeOk(hidden, rank)) {
    throw std::runtime_error(
        "inkling2 fused control rows: count " + std::to_string(count) +
        " hidden " + std::to_string(hidden) + " rank " + std::to_string(rank) +
        " outside count 1..4, hidden 4..8192 multiple of 4, rank 4..128 "
        "multiple of 4");
  }
  if (rows < 1 || rows > 8) {
    throw std::runtime_error("inkling2 fused control rows: rows " +
                             std::to_string(rows) + " outside 1..8");
  }
  if (!Align16(gate_pair_rows) || !Align16(gate_rows) || !Align16(gain_rows) ||
      !Align16(forget_rows)) {
    throw std::runtime_error(
        "inkling2 fused control rows: scratch pointer is not 16-byte aligned");
  }
  InkCtrlBatchRows batch{};
  batch.count = count;
  batch.hidden = hidden;
  batch.rank = rank;
  batch.eps = eps;
  batch.rows = rows;
  batch.row_stride = row_stride;
  batch.msg_stride = msg_stride == 0 ? row_stride : msg_stride;
  batch.pair_stride = pair_stride;
  batch.gate_stride = gate_stride;
  batch.out_stride = out_stride;
  batch.user_pair = gate_pair_rows;
  batch.user_gate = gate_rows;
  batch.user_gain = gain_rows;
  batch.user_forget = forget_rows;
  const std::size_t down_n = static_cast<std::size_t>(rank) * hidden * 2;
  const std::size_t gain_n = static_cast<std::size_t>(hidden) * rank;
  bool use_bf16 = true;
  for (std::uint32_t c = 0; c < count; ++c) {
    if (!Align16(down[c]) || !Align16(gain_w[c]) || !Align16(forget_w[c]) ||
        !Align16(cur_rows[c]) || !Align16(message_rows[c])) {
      throw std::runtime_error(
          "inkling2 fused control rows: a weight or vector is not 16-byte "
          "aligned");
    }
    batch.down[c] = down[c];
    batch.gain_w[c] = gain_w[c];
    batch.forget_w[c] = forget_w[c];
    batch.cur[c] = cur_rows[c];
    batch.message[c] = message_rows[c];
    batch.down16[c] = Inkling2Bf16ShadowLossy(down[c], down_n, stream);
    batch.gain16[c] = Inkling2Bf16ShadowLossy(gain_w[c], gain_n, stream);
    batch.forget16[c] = Inkling2Bf16ShadowLossy(forget_w[c], gain_n, stream);
    if (batch.down16[c] == nullptr || batch.gain16[c] == nullptr ||
        batch.forget16[c] == nullptr) {
      use_bf16 = false;
    }
  }
  EnsureScratchRows(rows);
  batch.pair = Scratch().pair;
  batch.gate = Scratch().gate;
  const dim3 pair_grid(count * 2, rows, 1);
  InkCtrlRmsPairKernelRows<<<pair_grid, kThreads, 0, stream>>>(batch);
  CheckLaunch("InkCtrlRmsPairKernelRows");
  // Bit 4 of the rows-verify switch folds every token row (8 at most, the
  // size of the kernels' per-row arrays) of the down and epilogue stages into
  // one launch per weight row. Unset keeps the one-block-per-row launches.
  const bool all_rows =
      rows <= 8u && (models::inkling2::Inkling2Rows2Mask() &
                     models::inkling2::kInkling2Rows2Control) != 0u;
  if (all_rows) {
    const dim3 down_grid_all(count * rank, 1, 1);
    if (use_bf16) {
      InkCtrlDownKernelRowsAll<true>
          <<<down_grid_all, kThreads, 0, stream>>>(batch);
    } else {
      InkCtrlDownKernelRowsAll<false>
          <<<down_grid_all, kThreads, 0, stream>>>(batch);
    }
    CheckLaunch("InkCtrlDownKernelRowsAll");
  } else {
    const dim3 down_grid(count * rank, rows, 1);
    if (use_bf16) {
      InkCtrlDownKernelRows<true><<<down_grid, kThreads, 0, stream>>>(batch);
    } else {
      InkCtrlDownKernelRows<false><<<down_grid, kThreads, 0, stream>>>(batch);
    }
    CheckLaunch("InkCtrlDownKernelRows");
  }
  const std::uint32_t warps = count * hidden;
  const std::uint32_t grid = (warps + 7u) / 8u;
  if (all_rows) {
    const dim3 epi_grid_all(grid, 1, 1);
    if (use_bf16) {
      InkCtrlEpilogueKernelRowsAll<true>
          <<<epi_grid_all, kThreads, 0, stream>>>(batch);
    } else {
      InkCtrlEpilogueKernelRowsAll<false>
          <<<epi_grid_all, kThreads, 0, stream>>>(batch);
    }
    CheckLaunch("InkCtrlEpilogueKernelRowsAll");
  } else {
    const dim3 epi_grid(grid, rows, 1);
    if (use_bf16) {
      InkCtrlEpilogueKernelRows<true><<<epi_grid, kThreads, 0, stream>>>(
          batch);
    } else {
      InkCtrlEpilogueKernelRows<false><<<epi_grid, kThreads, 0, stream>>>(
          batch);
    }
    CheckLaunch("InkCtrlEpilogueKernelRows");
  }
}

void LaunchInkling2DepthMixCopies(const Inkling2MixArgs& args,
                                  const float* query, float* out,
                                  std::uint32_t dim, std::uint32_t copies,
                                  float eps, hipStream_t stream) {
  if (args.count < 1 || args.count > 6 || copies < 1 || copies > 4 ||
      dim == 0 || query == nullptr || out == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix: count, copies or dim is out of range");
  }
  switch (args.count) {
    case 1:
      InkDepthMixCopiesKernelT<1><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
    case 2:
      InkDepthMixCopiesKernelT<2><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
    case 3:
      InkDepthMixCopiesKernelT<3><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
    case 4:
      InkDepthMixCopiesKernelT<4><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
    case 5:
      InkDepthMixCopiesKernelT<5><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
    default:
      InkDepthMixCopiesKernelT<6><<<1, kThreads, 0, stream>>>(
          args, query, out, dim, copies, eps);
      break;
  }
  CheckLaunch("InkDepthMixCopiesKernel");
}

bool InkQ8PairOk(const std::int8_t* qs, const float* ds, std::uint32_t dim) {
  if ((qs == nullptr) != (ds == nullptr)) {
    return false;
  }
  if (qs != nullptr && (dim % 32u) != 0u) {
    return false;
  }
  return true;
}

void LaunchInkling2DepthMixRms(const Inkling2MixArgs& args, const float* query,
                               float* out, const float* gamma,
                               std::uint32_t dim, float eps, hipStream_t stream,
                               std::int8_t* qs, float* ds, std::int8_t* qs1,
                               float* ds1, std::int8_t* qs2, float* ds2) {
  if (args.count < 1 || args.count > 6 || dim == 0 || query == nullptr ||
      out == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms: count or dim is out of range");
  }
  if (!InkQ8PairOk(qs, ds, dim) || !InkQ8PairOk(qs1, ds1, dim) ||
      !InkQ8PairOk(qs2, ds2, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms: Q8 pointers need dim multiple of 32");
  }
  const bool kfast = Inkling2DecodeKfast(0);
  switch (args.count) {
    case 1:
      if (kfast) {
        InkDepthMixRmsKernelTKF<1><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<1><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
    case 2:
      if (kfast) {
        InkDepthMixRmsKernelTKF<2><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<2><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
    case 3:
      if (kfast) {
        InkDepthMixRmsKernelTKF<3><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<3><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
    case 4:
      if (kfast) {
        InkDepthMixRmsKernelTKF<4><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<4><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
    case 5:
      if (kfast) {
        InkDepthMixRmsKernelTKF<5><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<5><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
    default:
      if (kfast) {
        InkDepthMixRmsKernelTKF<6><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      } else {
        InkDepthMixRmsKernelT<6><<<1, kThreads, 0, stream>>>(
            args, query, out, gamma, dim, eps, qs, ds, qs1, ds1, qs2, ds2);
      }
      break;
  }
  CheckLaunch("InkDepthMixRmsKernel");
}

void LaunchInkling2RmsNormRows(float* x0, const float* w0, float* x1,
                               const float* w1, float* x2, const float* w2,
                               std::uint32_t n_rows, std::uint32_t n, float eps,
                               hipStream_t stream, std::int8_t* qs0, float* ds0,
                               std::int8_t* qs1, float* ds1, std::int8_t* qs2,
                               float* ds2) {
  if (n_rows < 1 || n_rows > 3 || n == 0) {
    throw std::runtime_error(
        "inkling2 fused rms rows: n_rows must be 1..3 and n > 0");
  }
  if (!InkQ8PairOk(qs0, ds0, n) || !InkQ8PairOk(qs1, ds1, n) ||
      !InkQ8PairOk(qs2, ds2, n)) {
    throw std::runtime_error(
        "inkling2 fused rms rows: Q8 pointers need n multiple of 32");
  }
  InkRmsRowsKernel<<<n_rows, kThreads, 0, stream>>>(
      x0, w0, x1, w1, x2, w2, n, eps, qs0, ds0, qs1, ds1, qs2, ds2);
  CheckLaunch("InkRmsRowsKernel");
}

void LaunchInkling2RmsRows(float* x0, std::uint32_t x0_stride,
                           const float* w0, float* x1,
                           std::uint32_t x1_stride, const float* w1, float* x2,
                           std::uint32_t x2_stride, const float* w2,
                           std::uint32_t n_rows, std::uint32_t n,
                           std::uint32_t rows, float eps, hipStream_t stream,
                           std::int8_t* qs0, std::uint32_t qs0_stride,
                           float* ds0, std::uint32_t ds0_stride,
                           std::int8_t* qs1, std::uint32_t qs1_stride,
                           float* ds1, std::uint32_t ds1_stride,
                           std::int8_t* qs2, std::uint32_t qs2_stride,
                           float* ds2, std::uint32_t ds2_stride) {
  if (n_rows < 1 || n_rows > 3 || n == 0 || rows < 1 || rows > 8) {
    throw std::runtime_error(
        "inkling2 fused rms rows: n_rows must be 1..3, n > 0, rows 1..8");
  }
  if (!InkQ8PairOk(qs0, ds0, n) || !InkQ8PairOk(qs1, ds1, n) ||
      !InkQ8PairOk(qs2, ds2, n)) {
    throw std::runtime_error(
        "inkling2 fused rms rows: Q8 pointers need n multiple of 32");
  }
  const dim3 grid(n_rows, rows, 1);
  InkRmsRowsKernelStrided<<<grid, kThreads, 0, stream>>>(
      x0, x0_stride, w0, x1, x1_stride, w1, x2, x2_stride, w2, n, eps, qs0,
      qs0_stride, ds0, ds0_stride, qs1, qs1_stride, ds1, ds1_stride, qs2,
      qs2_stride, ds2, ds2_stride);
  CheckLaunch("InkRmsRowsKernelStrided");
}

void LaunchInkling2DepthMixRmsRows(
    const Inkling2MixArgs& args, const float* query, float* out,
    const float* w0, const float* w1, const float* w2, std::uint32_t n_cols,
    std::uint32_t dim, float eps, hipStream_t stream, std::int8_t* qs0,
    float* ds0, std::int8_t* qs1, float* ds1, std::int8_t* qs2, float* ds2) {
  if (args.count < 1 || args.count > 6 || n_cols < 1 || n_cols > 3 || dim == 0 ||
      query == nullptr || out == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows: count, cols or dim is out of range");
  }
  if (!InkQ8PairOk(qs0, ds0, dim) || !InkQ8PairOk(qs1, ds1, dim) ||
      !InkQ8PairOk(qs2, ds2, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows: Q8 pointers need dim multiple of 32");
  }
  switch (args.count) {
    case 1:
      InkDepthMixRmsRowsKernelT<1><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
    case 2:
      InkDepthMixRmsRowsKernelT<2><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
    case 3:
      InkDepthMixRmsRowsKernelT<3><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
    case 4:
      InkDepthMixRmsRowsKernelT<4><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
    case 5:
      InkDepthMixRmsRowsKernelT<5><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
    default:
      InkDepthMixRmsRowsKernelT<6><<<n_cols, kThreads, 0, stream>>>(
          args, query, out, w0, w1, w2, dim, eps, qs0, ds0, qs1, ds1, qs2,
          ds2);
      break;
  }
  CheckLaunch("InkDepthMixRmsRowsKernel");
}

void LaunchInkling2DepthMixCopiesVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, std::uint32_t dim,
    std::uint32_t copies, std::uint32_t rows, float eps, hipStream_t stream) {
  if (count < 1 || count > 6 || copies < 1 || copies > 4 || dim == 0 ||
      rows < 1 || rows > 8 || args_rows == nullptr || query_rows == nullptr ||
      out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix copies verify rows: count, copies, dim or "
        "rows is out of range");
  }
  const dim3 grid(1, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixCopiesKernelTRows<1><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
    case 2:
      InkDepthMixCopiesKernelTRows<2><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
    case 3:
      InkDepthMixCopiesKernelTRows<3><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
    case 4:
      InkDepthMixCopiesKernelTRows<4><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
    case 5:
      InkDepthMixCopiesKernelTRows<5><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
    default:
      InkDepthMixCopiesKernelTRows<6><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, copies, eps);
      break;
  }
  CheckLaunch("InkDepthMixCopiesKernelRows");
}

void LaunchInkling2DepthMixCopiesVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, std::uint32_t dim, std::uint32_t copies,
    std::uint32_t rows, float eps, hipStream_t stream) {
  if (count < 1 || count > 6 || copies < 1 || copies > 4 || dim == 0 ||
      rows < 1 || rows > 8 || query_single == nullptr || out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix copies verify rows BC: count, copies, dim "
        "or rows is out of range");
  }
  const dim3 grid(1, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixCopiesKernelTRowsBC<1><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
    case 2:
      InkDepthMixCopiesKernelTRowsBC<2><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
    case 3:
      InkDepthMixCopiesKernelTRowsBC<3><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
    case 4:
      InkDepthMixCopiesKernelTRowsBC<4><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
    case 5:
      InkDepthMixCopiesKernelTRowsBC<5><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
    default:
      InkDepthMixCopiesKernelTRowsBC<6><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, dim, copies, eps);
      break;
  }
  CheckLaunch("InkDepthMixCopiesKernelRowsBC");
}

void LaunchInkling2DepthMixRmsVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, const float* gamma,
    std::uint32_t dim, std::uint32_t rows, float eps, hipStream_t stream,
    std::int8_t* qs_rows, float* ds_rows, std::int8_t* qs1_rows, float* ds1_rows,
    std::int8_t* qs2_rows, float* ds2_rows) {
  if (count < 1 || count > 6 || dim == 0 || rows < 1 || rows > 8 ||
      args_rows == nullptr || query_rows == nullptr || out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms verify rows: count, dim or rows is out "
        "of range");
  }
  if (!InkQ8PairOk(qs_rows, ds_rows, dim) ||
      !InkQ8PairOk(qs1_rows, ds1_rows, dim) ||
      !InkQ8PairOk(qs2_rows, ds2_rows, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms verify rows: Q8 pointers need dim "
        "multiple of 32");
  }
  const dim3 grid(1, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixRmsKernelTRows<1><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 2:
      InkDepthMixRmsKernelTRows<2><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 3:
      InkDepthMixRmsKernelTRows<3><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 4:
      InkDepthMixRmsKernelTRows<4><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 5:
      InkDepthMixRmsKernelTRows<5><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    default:
      InkDepthMixRmsKernelTRows<6><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
  }
  CheckLaunch("InkDepthMixRmsKernelRows");
}

void LaunchInkling2DepthMixRmsVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, const float* gamma, std::uint32_t dim, std::uint32_t rows,
    float eps, hipStream_t stream, std::int8_t* qs_rows, float* ds_rows,
    std::int8_t* qs1_rows, float* ds1_rows, std::int8_t* qs2_rows,
    float* ds2_rows) {
  if (count < 1 || count > 6 || dim == 0 || rows < 1 || rows > 8 ||
      query_single == nullptr || out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms verify rows BC: count, dim or rows is "
        "out of range");
  }
  if (!InkQ8PairOk(qs_rows, ds_rows, dim) ||
      !InkQ8PairOk(qs1_rows, ds1_rows, dim) ||
      !InkQ8PairOk(qs2_rows, ds2_rows, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms verify rows BC: Q8 pointers need dim "
        "multiple of 32");
  }
  const dim3 grid(1, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixRmsKernelTRowsBC<1><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 2:
      InkDepthMixRmsKernelTRowsBC<2><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 3:
      InkDepthMixRmsKernelTRowsBC<3><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 4:
      InkDepthMixRmsKernelTRowsBC<4><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 5:
      InkDepthMixRmsKernelTRowsBC<5><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    default:
      InkDepthMixRmsKernelTRowsBC<6><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, gamma, dim, eps, qs_rows, ds_rows,
          qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
  }
  CheckLaunch("InkDepthMixRmsKernelRowsBC");
}

void LaunchInkling2DepthMixRmsRowsVerifyRows(
    std::uint32_t count, const Inkling2MixArgs* args_rows,
    const float* query_rows, float* out_rows, const float* w0, const float* w1,
    const float* w2, std::uint32_t n_cols, std::uint32_t dim,
    std::uint32_t rows, float eps, hipStream_t stream, std::int8_t* qs0_rows,
    float* ds0_rows, std::int8_t* qs1_rows, float* ds1_rows,
    std::int8_t* qs2_rows, float* ds2_rows) {
  if (count < 1 || count > 6 || n_cols < 1 || n_cols > 3 || dim == 0 ||
      rows < 1 || rows > 8 || args_rows == nullptr || query_rows == nullptr ||
      out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows verify rows: count, cols, dim or "
        "rows is out of range");
  }
  if (!InkQ8PairOk(qs0_rows, ds0_rows, dim) ||
      !InkQ8PairOk(qs1_rows, ds1_rows, dim) ||
      !InkQ8PairOk(qs2_rows, ds2_rows, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows verify rows: Q8 pointers need dim "
        "multiple of 32");
  }
  const dim3 grid(n_cols, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixRmsRowsKernelTRows<1><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 2:
      InkDepthMixRmsRowsKernelTRows<2><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 3:
      InkDepthMixRmsRowsKernelTRows<3><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 4:
      InkDepthMixRmsRowsKernelTRows<4><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 5:
      InkDepthMixRmsRowsKernelTRows<5><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    default:
      InkDepthMixRmsRowsKernelTRows<6><<<grid, kThreads, 0, stream>>>(
          args_rows, query_rows, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
  }
  CheckLaunch("InkDepthMixRmsRowsKernelRows");
}

void LaunchInkling2DepthMixRmsRowsVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, const float* w0, const float* w1, const float* w2,
    std::uint32_t n_cols, std::uint32_t dim, std::uint32_t rows, float eps,
    hipStream_t stream, std::int8_t* qs0_rows, float* ds0_rows,
    std::int8_t* qs1_rows, float* ds1_rows, std::int8_t* qs2_rows,
    float* ds2_rows) {
  if (count < 1 || count > 6 || n_cols < 1 || n_cols > 3 || dim == 0 ||
      rows < 1 || rows > 8 || query_single == nullptr || out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows verify rows BC: count, cols, dim "
        "or rows is out of range");
  }
  if (!InkQ8PairOk(qs0_rows, ds0_rows, dim) ||
      !InkQ8PairOk(qs1_rows, ds1_rows, dim) ||
      !InkQ8PairOk(qs2_rows, ds2_rows, dim)) {
    throw std::runtime_error(
        "inkling2 fused depth mix rms rows verify rows BC: Q8 pointers need "
        "dim multiple of 32");
  }
  const dim3 grid(n_cols, rows, 1);
  switch (count) {
    case 1:
      InkDepthMixRmsRowsKernelTRowsBC<1><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 2:
      InkDepthMixRmsRowsKernelTRowsBC<2><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 3:
      InkDepthMixRmsRowsKernelTRowsBC<3><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 4:
      InkDepthMixRmsRowsKernelTRowsBC<4><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    case 5:
      InkDepthMixRmsRowsKernelTRowsBC<5><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
    default:
      InkDepthMixRmsRowsKernelTRowsBC<6><<<grid, kThreads, 0, stream>>>(
          args, query_single, out_rows, w0, w1, w2, n_cols, dim, eps,
          qs0_rows, ds0_rows, qs1_rows, ds1_rows, qs2_rows, ds2_rows);
      break;
  }
  CheckLaunch("InkDepthMixRmsRowsKernelRowsBC");
}

void LaunchInkling2RmsNormRowsVerifyRows(
    float* x0_rows, const float* w0, float* x1_rows, const float* w1,
    float* x2_rows, const float* w2, std::uint32_t n_rows, std::uint32_t n,
    std::uint32_t rows, float eps, hipStream_t stream, std::int8_t* qs0_rows,
    float* ds0_rows, std::int8_t* qs1_rows, float* ds1_rows,
    std::int8_t* qs2_rows, float* ds2_rows) {
  if (n_rows < 1 || n_rows > 3 || n == 0 || rows < 1 || rows > 8) {
    throw std::runtime_error(
        "inkling2 fused rms rows verify rows: n_rows must be 1..3, n > 0, "
        "rows 1..8");
  }
  if (!InkQ8PairOk(qs0_rows, ds0_rows, n) ||
      !InkQ8PairOk(qs1_rows, ds1_rows, n) ||
      !InkQ8PairOk(qs2_rows, ds2_rows, n)) {
    throw std::runtime_error(
        "inkling2 fused rms rows verify rows: Q8 pointers need n multiple "
        "of 32");
  }
  const dim3 grid(n_rows, rows, 1);
  InkRmsRowsKernelRows<<<grid, kThreads, 0, stream>>>(
      x0_rows, w0, x1_rows, w1, x2_rows, w2, n, eps, qs0_rows, ds0_rows,
      qs1_rows, ds1_rows, qs2_rows, ds2_rows);
  CheckLaunch("InkRmsRowsKernelRows");
}

}  // namespace superroc::hip
#endif
