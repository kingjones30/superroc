#include "src/core/amd/wmma.hpp"
#include "src/models/inkling2/vision/encoder.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/inkling2/vision/preprocess.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"

namespace superroc::models::inkling2::vision {
namespace {

constexpr int kPatch = 20;
constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDim = kHidden / kHeads;
constexpr int kFfn = 4096;
constexpr int kLayers = 23;
constexpr int kProj = 2304;
constexpr int kColumn = kPatch * kPatch * 3;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string("vision hip: ") +
                             hipGetErrorString(error));
}

void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("vision hipblas status " +
                             std::to_string(static_cast<int>(status)));
}

struct Buf {
  float* p = nullptr;
  std::size_t n = 0;

  Buf() = default;
  explicit Buf(std::size_t count) : n(count) {
    if (count == 0)
      return;
    Check(hipMalloc(&p, count * sizeof(float)));
  }
  ~Buf() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& other) noexcept : p(other.p), n(other.n) { other.p = nullptr; }
  Buf& operator=(Buf&& other) noexcept {
    if (this != &other) {
      if (p != nullptr)
        (void)hipFree(p);
      p = other.p;
      n = other.n;
      other.p = nullptr;
      other.n = 0;
    }
    return *this;
  }
  void Upload(const float* src) const {
    Check(hipMemcpy(p, src, n * sizeof(float), hipMemcpyHostToDevice));
  }
  void Download(float* dst) const {
    Check(hipMemcpy(dst, p, n * sizeof(float), hipMemcpyDeviceToHost));
  }
};

struct Q8Buf {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  Q8Buf() = default;
  explicit Q8Buf(std::size_t bytes) : n(bytes) {
    if (bytes == 0)
      return;
    Check(hipMalloc(&p, bytes));
  }
  ~Q8Buf() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  Q8Buf(const Q8Buf&) = delete;
  Q8Buf& operator=(const Q8Buf&) = delete;
  Q8Buf(Q8Buf&& other) noexcept : p(other.p), n(other.n) {
    other.p = nullptr;
    other.n = 0;
  }
  Q8Buf& operator=(Q8Buf&& other) noexcept {
    if (this != &other) {
      if (p != nullptr)
        (void)hipFree(p);
      p = other.p;
      n = other.n;
      other.p = nullptr;
      other.n = 0;
    }
    return *this;
  }
  void Upload(const void* src) const {
    Check(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
  }
};

// A projector matrix is either dense f32 (F16 and F32 files, and the patch
// table) or raw Q8_0 blocks. The Q8 path keeps the blocks: ggml's matmul
// quantizes the activation per 32 and integer-dots, which the f32 dequant
// GEMM does not reproduce.
struct Mat {
  Buf f32;
  Q8Buf q8;
  // Dense files keep an fp16 copy for hipblas and a bf16 copy for hipBLASLt.
  Q8Buf f16;
  Q8Buf bf16;
  int n_out = 0;
  int n_in = 0;
  bool is_q8 = false;
};

// Grows to the largest activation tile this encode has asked for.
struct Grow {
  void* p = nullptr;
  std::size_t cap = 0;

  Grow() = default;
  ~Grow() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  Grow(const Grow&) = delete;
  Grow& operator=(const Grow&) = delete;
  Grow(Grow&& other) noexcept : p(other.p), cap(other.cap) {
    other.p = nullptr;
    other.cap = 0;
  }
  Grow& operator=(Grow&& other) noexcept {
    if (this != &other) {
      if (p != nullptr)
        (void)hipFree(p);
      p = other.p;
      cap = other.cap;
      other.p = nullptr;
      other.cap = 0;
    }
    return *this;
  }
  void* Ensure(std::size_t bytes) {
    if (bytes > cap) {
      cap = 0;
      (void)hipFree(std::exchange(p, nullptr));
      Check(hipMalloc(&p, bytes));
      cap = bytes;
    }
    return p;
  }
};

void LaunchCheck() { Check(hipGetLastError()); }

__global__ void Assemble(float* seq, const float* cls, const float* patches,
                         const float* pos, int n_patches, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = (n_patches + 1) * width;
  if (i >= n)
    return;
  const int token = i / width;
  const int e = i % width;
  if (token == 0)
    seq[i] = cls[e];
  else
    seq[i] = patches[(token - 1) * width + e] + pos[(token - 1) * width + e];
}

// 256-thread tree reduction. A one-thread sequential variance was tried and
// moved the final embedding further from the reference, so this stays.
__global__ void LayerNorm(const float* x, const float* weight, const float* bias,
                          float* y, int width, float eps) {
  const int row = blockIdx.x;
  __shared__ float reduce[256];
  float sum = 0.F;
  for (int j = threadIdx.x; j < width; j += 256)
    sum += x[row * width + j];
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = reduce[0] / width;
  __syncthreads();
  sum = 0.F;
  for (int j = threadIdx.x; j < width; j += 256) {
    const float d = x[row * width + j] - mean;
    sum += d * d;
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(reduce[0] / width + eps);
  for (int j = threadIdx.x; j < width; j += 256) {
    const float norm = (x[row * width + j] - mean) * inv;
    y[row * width + j] = norm * weight[j] + bias[j];
  }
}

__global__ void AddBias(float* y, const float* bias, int n, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] += bias[i % width];
}

__global__ void MulScale(float* y, const float* scale, int n, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] *= scale[i % width];
}

__global__ void Add(float* y, const float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] += x[i];
}

__global__ void GeluErf(float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float x = y[i];
  y[i] = 0.5F * x * (1.F + erff(x * 0.7071067811865476F));
}

// First half of each head rotates with width positions, second half with
// height. Pairs are adjacent (standard rope, not the half-split layout).
__global__ void Rope(float* q, const int* pos_w, const int* pos_h, int n_pos,
                     int n_head, float base) {
  const int pair_count = n_pos * n_head * (kHeadDim / 2);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pair_count)
    return;
  const int pair = idx % (kHeadDim / 2);
  const int head = (idx / (kHeadDim / 2)) % n_head;
  const int token = idx / ((kHeadDim / 2) * n_head);
  const int half = pair / (kHeadDim / 4);
  const int i = pair % (kHeadDim / 4);
  const float pos = half == 0 ? static_cast<float>(pos_w[token])
                              : static_cast<float>(pos_h[token]);
  const float inv =
      expf((-2.F * static_cast<float>(i) / (kHeadDim / 2.F)) * logf(base));
  const float angle = pos * inv;
  const float c = cosf(angle);
  const float s = sinf(angle);
  const int d0 = half * (kHeadDim / 2) + i * 2;
  const int base_i = (token * n_head + head) * kHeadDim + d0;
  const float x0 = q[base_i];
  const float x1 = q[base_i + 1];
  q[base_i] = x0 * c - x1 * s;
  q[base_i + 1] = x0 * s + x1 * c;
}

// The reference flash path stores keys and values as fp16 and leaves the
// query in fp32. Rounding the query too was checked and was a worse match.
__device__ float RoundF16(float x) {
  return __half2float(__float2half_rn(x));
}

// Dot of one head. Every thread in the block must call this together.
// The key is rounded to fp16 before the multiply.
__device__ float DotHead(float qv, const float* key, int lane, float* red) {
  red[lane] = qv * RoundF16(key[lane]);
  __syncthreads();
  for (int stride = kHeadDim / 2; stride > 0; stride >>= 1) {
    if (lane < stride)
      red[lane] += red[lane + stride];
    __syncthreads();
  }
  return red[0];
}

// One block per query token and head, one thread per head dimension.
// Three-pass softmax: max, then sum of exp, then the value mix.
__global__ void Attend(const float* q, const float* k, const float* v,
                       float* out, int n_pos, float scale) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  if (token >= n_pos || head >= kHeads)
    return;

  const float* query =
      q + (static_cast<long long>(token) * kHeads + head) * kHeadDim;
  const float qv = query[lane];
  __shared__ float red[kHeadDim];
  __shared__ float scalar;

  float max_score = -1e30F;
  for (int s = 0; s < n_pos; ++s) {
    const float* key =
        k + (static_cast<long long>(s) * kHeads + head) * kHeadDim;
    const float score = DotHead(qv, key, lane, red) * scale;
    if (lane == 0)
      max_score = fmaxf(max_score, score);
    __syncthreads();
  }
  if (lane == 0)
    scalar = max_score;
  __syncthreads();
  max_score = scalar;

  float sum = 0.F;
  for (int s = 0; s < n_pos; ++s) {
    const float* key =
        k + (static_cast<long long>(s) * kHeads + head) * kHeadDim;
    const float term = expf(DotHead(qv, key, lane, red) * scale - max_score);
    if (lane == 0)
      sum += term;
    __syncthreads();
  }
  if (lane == 0)
    scalar = sum;
  __syncthreads();
  const float inv = 1.F / scalar;

  float acc = 0.F;
  for (int s = 0; s < n_pos; ++s) {
    const float* key =
        k + (static_cast<long long>(s) * kHeads + head) * kHeadDim;
    const float* value =
        v + (static_cast<long long>(s) * kHeads + head) * kHeadDim;
    const float prob = expf(DotHead(qv, key, lane, red) * scale - max_score) * inv;
    if (lane == 0)
      scalar = prob;
    __syncthreads();
    acc += scalar * RoundF16(value[lane]);
    __syncthreads();
  }
  out[(static_cast<long long>(token) * kHeads + head) * kHeadDim + lane] = acc;
}

// One wave covers 16 query tokens of one head. Keys and values are staged
// in tiles and rounded to fp16 on the way in; the query stays fp32. The
// four lanes of a query own 16 dimensions each and combine the dot with a
// width-4 shuffle, so the block does not walk the sequence one row at a time.
constexpr int kQueryTile = 16;
constexpr int kKeyTile = 64;

__global__ void AttendTiled(const float* q, const float* k, const float* v,
                            float* out, int n_pos, float scale) {
  const int head = static_cast<int>(blockIdx.y);
  const int q0 = static_cast<int>(blockIdx.x) * kQueryTile;
  const int q_local = static_cast<int>(threadIdx.x) >> 2;
  const int part = static_cast<int>(threadIdx.x) & 3;
  const int d0 = part * (kHeadDim / 4);
  const int qi = q0 + q_local;
  const bool live = q_local < kQueryTile && qi < n_pos;

  __shared__ __half sk[kKeyTile * kHeadDim];
  __shared__ __half sv[kKeyTile * kHeadDim];

  float qreg[kHeadDim / 4];
  if (live) {
    const float* query =
        q + (static_cast<long long>(qi) * kHeads + head) * kHeadDim + d0;
#pragma unroll
    for (int i = 0; i < kHeadDim / 4; ++i)
      qreg[i] = query[i];
  } else {
#pragma unroll
    for (int i = 0; i < kHeadDim / 4; ++i)
      qreg[i] = 0.F;
  }

  float acc[kHeadDim / 4];
#pragma unroll
  for (int i = 0; i < kHeadDim / 4; ++i)
    acc[i] = 0.F;
  float max_score = -1e30F;
  float sum = 0.F;

  for (int k0 = 0; k0 < n_pos; k0 += kKeyTile) {
    const int tile = n_pos - k0 < kKeyTile ? n_pos - k0 : kKeyTile;
    for (int i = static_cast<int>(threadIdx.x); i < kKeyTile * kHeadDim;
         i += static_cast<int>(blockDim.x)) {
      const int kk = i / kHeadDim;
      const int d = i - kk * kHeadDim;
      float key = 0.F;
      float value = 0.F;
      if (kk < tile) {
        const long long base =
            (static_cast<long long>(k0 + kk) * kHeads + head) * kHeadDim + d;
        key = k[base];
        value = v[base];
      }
      sk[i] = __float2half_rn(key);
      sv[i] = __float2half_rn(value);
    }
    __syncthreads();

    for (int kk = 0; kk < tile; ++kk) {
      float partial = 0.F;
      if (live) {
        const __half* key = sk + kk * kHeadDim + d0;
        const float* query = qreg;
#pragma unroll
        for (int i = 0; i < kHeadDim / 4; ++i)
          partial += query[i] * __half2float(key[i]);
      }
      partial += __shfl_xor(partial, 1, 4);
      partial += __shfl_xor(partial, 2, 4);
      if (!live)
        continue;
      const float score = partial * scale;
      const float next = fmaxf(max_score, score);
      const float alpha = __expf(max_score - next);
      const float prob = __expf(score - next);
      const __half* value = sv + kk * kHeadDim + d0;
#pragma unroll
      for (int i = 0; i < kHeadDim / 4; ++i)
        acc[i] = acc[i] * alpha + prob * __half2float(value[i]);
      sum = sum * alpha + prob;
      max_score = next;
    }
    __syncthreads();
  }

  if (!live)
    return;
  const float inv = 1.F / sum;
  float* dst =
      out + (static_cast<long long>(qi) * kHeads + head) * kHeadDim + d0;
#pragma unroll
  for (int i = 0; i < kHeadDim / 4; ++i)
    dst[i] = acc[i] * inv;
}

__global__ void StoreFp16(const float* x, __half* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}

// hi + lo reconstructs x to within one fp16 ulp of the residual. Two fp16
// GEMMs then match an fp32 value times an fp16 value.
__global__ void SplitFp16(const float* x, __half* hi, __half* lo, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const __half high = __float2half_rn(x[i]);
  hi[i] = high;
  lo[i] = __float2half_rn(x[i] - __half2float(high));
}

// src is [token, head, dim]. dst is [head, token, dim], one contiguous
// (dim, token) matrix per head so the batched GEMM has lda = kHeadDim.
__global__ void PackHeads(const float* src, float* dst, int n_pos) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pos * kHidden)
    return;
  const int d = i % kHeadDim;
  const int th = i / kHeadDim;
  const int head = th % kHeads;
  const int token = th / kHeads;
  dst[(static_cast<long long>(head) * n_pos + token) * kHeadDim + d] = src[i];
}

__global__ void UnpackHeads(const float* src, float* dst, int n_pos) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pos * kHidden)
    return;
  const int d = i % kHeadDim;
  const int th = i / kHeadDim;
  const int head = th % kHeads;
  const int token = th / kHeads;
  dst[i] = src[(static_cast<long long>(head) * n_pos + token) * kHeadDim + d];
}

// One wave per query. Scores are [query][key], column-major (key, query).
// Probabilities are stored as an fp16 pair so the PV product can use the
// tensor-core GEMM and still match an fp32 probability.
__global__ void SoftmaxSplit(const float* scores, __half* hi, __half* lo,
                             int n_queries, int n_keys) {
  const int query = static_cast<int>(blockIdx.x);
  if (query >= n_queries)
    return;
  const int lane = static_cast<int>(threadIdx.x);
  const float* row = scores + static_cast<long long>(query) * n_keys;
  __half* hi_row = hi + static_cast<long long>(query) * n_keys;
  __half* lo_row = lo + static_cast<long long>(query) * n_keys;
  float max_score = -INFINITY;
  for (int key = lane; key < n_keys; key += 32)
    max_score = fmaxf(max_score, row[key]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    max_score = fmaxf(max_score, __shfl_xor(max_score, off));
  float sum = 0.F;
  for (int key = lane; key < n_keys; key += 32)
    sum += __expf(row[key] - max_score);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor(sum, off);
  const float inv = 1.F / sum;
  for (int key = lane; key < n_keys; key += 32) {
    const float prob = __expf(row[key] - max_score) * inv;
    const __half high = __float2half_rn(prob);
    hi_row[key] = high;
    lo_row[key] = __float2half_rn(prob - __half2float(high));
  }
}

// Pack [token, head, dim] fp32 into [head, token, dim] fp16. The WMMA
// kernel reads one head as a contiguous (token, dim) matrix.
__global__ void PackF16(const float* src, __half* dst, int n_pos) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pos * kHidden)
    return;
  const int d = i % kHeadDim;
  const int th = i / kHeadDim;
  const int head = th % kHeads;
  const int token = th / kHeads;
  dst[(static_cast<long long>(head) * n_pos + token) * kHeadDim + d] =
      __float2half_rn(src[i]);
}

// Bidirectional attention for the vision tower. One block owns 128 query
// tokens of one head (eight waves, 16 queries each) and walks keys in tiles
// of 32. Q, K and V are fp16. Scores and the output stay fp32: the wave32
// WMMA `wmma_f32_16x16x16_f16_w32` accumulates in fp32, and the online
// softmax is fp32. Fragment contract, copied from the qwen matrix-core
// kernel: A holds row L%16 and 16 contiguous k, B holds column L%16 and 16
// contiguous k, and C element i is row 2i+L/16, column L%16.
using VisWmmaF16 =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using VisWmmaF32 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ VisWmmaF32 VisWmma(VisWmmaF16 a, VisWmmaF16 b,
                                             VisWmmaF32 c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ VisWmmaF16 VisLoadFrag(const __half* p) {
  union {
    VisWmmaF16 f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__device__ __forceinline__ float VisReduceMax16(float value) {
  value = fmaxf(value, __shfl_xor(value, 1, 16));
  value = fmaxf(value, __shfl_xor(value, 2, 16));
  value = fmaxf(value, __shfl_xor(value, 4, 16));
  value = fmaxf(value, __shfl_xor(value, 8, 16));
  return value;
}

__device__ __forceinline__ float VisReduceSum16(float value) {
  value += __shfl_xor(value, 1, 16);
  value += __shfl_xor(value, 2, 16);
  value += __shfl_xor(value, 4, 16);
  value += __shfl_xor(value, 8, 16);
  return value;
}

// 128 queries, key tile 32. Shared: K[32, 64] stride 72, V transposed
// [64, 32] stride 40, probabilities [128, 32] stride 40. Strides are a
// multiple of 8 halves so every fragment is 16-byte aligned.
__global__ void AttendWmma(const __half* __restrict__ q,
                           const __half* __restrict__ k,
                           const __half* __restrict__ v,
                           float* __restrict__ out, int n_pos, float scale) {
  constexpr int kQueries = 128;
  constexpr int kKeys = 32;
  constexpr int kKStride = 72;
  constexpr int kVStride = 40;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int head = static_cast<int>(blockIdx.y);
  const int q0 = static_cast<int>(blockIdx.x) * kQueries;
  const int row_block = wave;
  const int row_origin = q0 + row_block * 16;

  VisWmmaF16 qf[4];
  {
    const int q_row = row_origin + sub;
    const bool live = q_row < n_pos;
    const __half* qp =
        q + (static_cast<long long>(head) * n_pos + q_row) * kHeadDim;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int t = 0; t < 16; ++t)
        qf[ks][t] = static_cast<_Float16>(0.F);
      if (live)
        qf[ks] = VisLoadFrag(qp + ks * 16);
    }
  }

  VisWmmaF32 acc[4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[dt][i] = 0.F;
  }
  float run_max[8];
  float run_sum[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    run_max[i] = -INFINITY;
    run_sum[i] = 0.F;
  }

  __shared__ __align__(16) __half k_lds[kKeys][kKStride];
  __shared__ __align__(16) __half v_lds[kHeadDim][kVStride];
  __shared__ __align__(16) __half probs[kQueries][kVStride];

  const __half* kbase =
      k + static_cast<long long>(head) * n_pos * kHeadDim;
  const __half* vbase =
      v + static_cast<long long>(head) * n_pos * kHeadDim;

  for (int k0 = 0; k0 < n_pos; k0 += kKeys) {
    __syncthreads();
    {
      const int key = tid >> 3;
      const int d8 = (tid & 7) << 3;
      const int gkey = k0 + key;
      const bool live = gkey < n_pos;
      uint4 bits;
      bits.x = 0;
      bits.y = 0;
      bits.z = 0;
      bits.w = 0;
      if (live) {
        bits = *reinterpret_cast<const uint4*>(
            kbase + static_cast<long long>(gkey) * kHeadDim + d8);
      }
      *reinterpret_cast<uint4*>(&k_lds[key][d8]) = bits;
      if (live) {
        bits = *reinterpret_cast<const uint4*>(
            vbase + static_cast<long long>(gkey) * kHeadDim + d8);
      }
      const __half* tmp = reinterpret_cast<const __half*>(&bits);
#pragma unroll
      for (int t = 0; t < 8; ++t)
        v_lds[d8 + t][key] = tmp[t];
    }
    __syncthreads();

    VisWmmaF32 dots[2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      VisWmmaF32 s;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s[i] = 0.F;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const VisWmmaF16 kf =
            VisLoadFrag(&k_lds[kb * 16 + sub][ks * 16]);
        s = VisWmma(qf[ks], kf, s);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = row_origin + (2 * i) + half;
        const int key = k0 + kb * 16 + sub;
        float score = s[i] * scale;
        if (row >= n_pos || key >= n_pos)
          score = -INFINITY;
        dots[kb][i] = score;
      }
    }

    float row_alpha[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = row_origin + (2 * i) + half;
      if (row >= n_pos) {
        row_alpha[i] = 0.F;
        continue;
      }
      const float mx =
          fmaxf(VisReduceMax16(dots[0][i]), VisReduceMax16(dots[1][i]));
      const float m_new = fmaxf(run_max[i], mx);
      float alpha = 0.F;
      if (run_sum[i] != 0.F)
        alpha = __expf(run_max[i] - m_new);
      float z = 0.F;
      if (mx != -INFINITY) {
        z = VisReduceSum16(__expf(dots[0][i] - mx)) +
            VisReduceSum16(__expf(dots[1][i] - mx));
        z *= __expf(mx - m_new);
      }
      run_sum[i] = run_sum[i] * alpha + z;
      run_max[i] = m_new;
      row_alpha[i] = alpha;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = row_block * 16 + (2 * i) + half;
      const int grow = row_origin + (2 * i) + half;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int key = k0 + kb * 16 + sub;
        float p = 0.F;
        if (grow < n_pos && key < n_pos)
          p = __expf(dots[kb][i] - run_max[i]);
        probs[row][kb * 16 + sub] = __float2half_rn(p);
      }
    }
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[dt][i] *= row_alpha[i];
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const VisWmmaF16 vf =
            VisLoadFrag(&v_lds[dt * 16 + sub][kb * 16]);
        const VisWmmaF16 pf =
            VisLoadFrag(&probs[row_block * 16 + sub][kb * 16]);
        acc[dt] = VisWmma(pf, vf, acc[dt]);
      }
    }
  }

  float* dst_base = out + static_cast<long long>(head) * n_pos * kHeadDim;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = row_origin + (2 * i) + half;
      if (row >= n_pos || run_sum[i] == 0.F)
        continue;
      const int dim = dt * 16 + sub;
      dst_base[static_cast<long long>(row) * kHeadDim + dim] =
          acc[dt][i] / run_sum[i];
    }
  }
}

std::size_t WmmaBytes(int n_pos) {
  const std::size_t n = static_cast<std::size_t>(n_pos) * kHidden;
  return 3 * n * sizeof(__half) + n * sizeof(float) + 256;
}

void RunAttendWmma(float* q, float* k, float* v, float* out, void* scratch,
                   int n_pos, float scale) {
  static int wave = 0;
  if (wave == 0) {
    hipDeviceProp_t prop{};
    Check(hipGetDeviceProperties(&prop, 0));
    wave = prop.warpSize;
  }
  if (wave != 32)
    throw std::runtime_error("AttendWmma needs a wave32 GPU");
  const int n = n_pos * kHidden;
  const std::size_t n_sz = static_cast<std::size_t>(n);
  auto* cursor = static_cast<unsigned char*>(scratch);
  auto take = [&](std::size_t bytes) {
    const auto aligned =
        (reinterpret_cast<std::uintptr_t>(cursor) + 15u) & ~std::uintptr_t{15};
    cursor = reinterpret_cast<unsigned char*>(aligned);
    auto* p = cursor;
    cursor += bytes;
    return p;
  };
  auto* q16 = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* k16 = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* v16 = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* packed = reinterpret_cast<float*>(take(n_sz * sizeof(float)));
  const dim3 blocks((n + 255) / 256);
  hipLaunchKernelGGL(PackF16, blocks, dim3(256), 0, 0, q, q16, n_pos);
  hipLaunchKernelGGL(PackF16, blocks, dim3(256), 0, 0, k, k16, n_pos);
  hipLaunchKernelGGL(PackF16, blocks, dim3(256), 0, 0, v, v16, n_pos);
  LaunchCheck();
  Check(hipMemset(packed, 0, n_sz * sizeof(float)));
  const int q_blocks = (n_pos + 127) / 128;
  hipLaunchKernelGGL(AttendWmma, dim3(q_blocks, kHeads), dim3(256), 0, 0, q16,
                     k16, v16, packed, n_pos, scale);
  LaunchCheck();
  hipLaunchKernelGGL(UnpackHeads, blocks, dim3(256), 0, 0, packed, out, n_pos);
  LaunchCheck();
}

// Bytes for AttendBlas's scratch. The 1024 image is about 1 GB; Encode
// keeps the allocation on the encoder and reuses it for the timed call.
std::size_t AttnBytes(int n_pos) {
  const std::size_t n = static_cast<std::size_t>(n_pos) * kHidden;
  const std::size_t sq = static_cast<std::size_t>(kHeads) *
                         static_cast<std::size_t>(n_pos) *
                         static_cast<std::size_t>(n_pos);
  return (3 * n + sq) * sizeof(float) + (4 * n + 2 * sq) * sizeof(__half) + 256;
}

// K and V are rounded to fp16. Q and the probabilities stay at fp32 accuracy
// by splitting each into two fp16 terms and accumulating two tensor-core
// GEMMs into an fp32 result. One fp16 rounding of Q is what pushed the bf16
// tower over the 1e-2 gate (0.010189). Heads are contiguous (lda = kHeadDim).
void AttendBlas(hipblasHandle_t blas, float* q, float* k, float* v, float* out,
                void* scratch, int n_pos, float scale) {
  const int n = n_pos * kHidden;
  const std::size_t n_sz = static_cast<std::size_t>(n);
  const std::size_t sq = static_cast<std::size_t>(kHeads) *
                         static_cast<std::size_t>(n_pos) *
                         static_cast<std::size_t>(n_pos);
  auto* cursor = static_cast<unsigned char*>(scratch);
  auto take = [&](std::size_t bytes) {
    const auto aligned =
        (reinterpret_cast<std::uintptr_t>(cursor) + 15u) & ~std::uintptr_t{15};
    cursor = reinterpret_cast<unsigned char*>(aligned);
    auto* p = cursor;
    cursor += bytes;
    return p;
  };
  auto* pack = reinterpret_cast<float*>(take(3 * n_sz * sizeof(float)));
  auto* score = reinterpret_cast<float*>(take(sq * sizeof(float)));
  auto* k16 = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* v16 = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* q_hi = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* q_lo = reinterpret_cast<__half*>(take(n_sz * sizeof(__half)));
  auto* p_hi = reinterpret_cast<__half*>(take(sq * sizeof(__half)));
  auto* p_lo = reinterpret_cast<__half*>(take(sq * sizeof(__half)));
  float* pq = pack;
  float* pk = pack + n;
  float* pv = pack + static_cast<long long>(n) * 2;
  const dim3 blocks((n + 255) / 256);
  hipLaunchKernelGGL(PackHeads, blocks, dim3(256), 0, 0, q, pq, n_pos);
  hipLaunchKernelGGL(PackHeads, blocks, dim3(256), 0, 0, k, pk, n_pos);
  hipLaunchKernelGGL(PackHeads, blocks, dim3(256), 0, 0, v, pv, n_pos);
  hipLaunchKernelGGL(StoreFp16, blocks, dim3(256), 0, 0, pk, k16, n);
  hipLaunchKernelGGL(StoreFp16, blocks, dim3(256), 0, 0, pv, v16, n);
  hipLaunchKernelGGL(SplitFp16, blocks, dim3(256), 0, 0, pq, q_hi, q_lo, n);
  LaunchCheck();
  const float one = 1.F;
  const float zero = 0.F;
  const long long head_stride = static_cast<long long>(n_pos) * kHeadDim;
  const long long score_stride = static_cast<long long>(n_pos) * n_pos;
  auto qk = [&](const __half* query, const float* beta) {
    CheckBlas(hipblasGemmStridedBatchedEx(
        blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n_pos, n_pos, kHeadDim, &scale, k16,
        HIP_R_16F, kHeadDim, head_stride, query, HIP_R_16F, kHeadDim,
        head_stride, beta, score, HIP_R_32F, n_pos, score_stride, kHeads,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  };
  qk(q_hi, &zero);
  qk(q_lo, &one);
  Check(hipDeviceSynchronize());
  hipLaunchKernelGGL(SoftmaxSplit, dim3(n_pos * kHeads), dim3(32), 0, 0, score,
                     p_hi, p_lo, n_pos * kHeads, n_pos);
  LaunchCheck();
  Check(hipDeviceSynchronize());
  auto pv_gemm = [&](const __half* prob, const float* beta) {
    CheckBlas(hipblasGemmStridedBatchedEx(
        blas, HIPBLAS_OP_N, HIPBLAS_OP_N, kHeadDim, n_pos, n_pos, &one, v16,
        HIP_R_16F, kHeadDim, head_stride, prob, HIP_R_16F, n_pos, score_stride,
        beta, pq, HIP_R_32F, kHeadDim, head_stride, kHeads, HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT));
  };
  pv_gemm(p_hi, &zero);
  pv_gemm(p_lo, &one);
  Check(hipDeviceSynchronize());
  hipLaunchKernelGGL(UnpackHeads, blocks, dim3(256), 0, 0, pq, out, n_pos);
  LaunchCheck();
}

// 2x2 merge, row-major cells. Inside a cell the order is (0,0), (0,1),
// (1,0), (1,1), each patch's hidden vector contiguous.
__global__ void Merge(const float* src, float* dst, int grid_w, int grid_h,
                      int hidden) {
  const int merged_w = grid_w / 2;
  const int merged = merged_w * (grid_h / 2);
  const int feat = hidden * 4;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= merged * feat)
    return;
  const int group = i / feat;
  const int f = i % feat;
  const int which = f / hidden;
  const int e = f % hidden;
  const int mx = group % merged_w;
  const int my = group / merged_w;
  const int x = mx * 2 + (which % 2);
  const int y = my * 2 + (which / 2);
  // src token 0 is the class token.
  const int src_token = 1 + y * grid_w + x;
  dst[i] = src[src_token * hidden + e];
}

void Gemm(hipblasHandle_t blas, const float* weight, int n_out, int n_in,
          const float* input, int n_tok, float* output) {
  const float alpha = 1.F;
  const float beta = 0.F;
  // The BLAS handle and the kernel launches must not overlap. A device
  // sync around the GEMM keeps the multiply on the same timeline as the
  // elementwise kernels that read and write its buffers.
  Check(hipDeviceSynchronize());
  CheckBlas(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n_out, n_tok, n_in,
                         &alpha, weight, n_in, input, n_in, &beta, output,
                         n_out));
  Check(hipDeviceSynchronize());
}

__device__ float LoadHalf(const unsigned char* p) {
  const unsigned short bits = static_cast<unsigned short>(p[0]) |
                              (static_cast<unsigned short>(p[1]) << 8);
  return __half2float(*reinterpret_cast<const __half*>(&bits));
}

// Half away from zero. A device roundf here was sending values just under
// n+0.5 (14.499997) to n+1, one code off the reference quantizer.
__device__ int RoundHalfAway(float x) {
  const double ax = fabs(static_cast<double>(x));
  const double rounded = floor(ax + 0.5);
  return static_cast<int>(copysign(rounded, static_cast<double>(x)));
}

// One output element. Activation blocks are quantized the way
// quantize_row_q8_0_ref does (scale amax/127, round half away from zero,
// scale stored as fp16) and dotted against the weight block as an int32 sum
// times both fp16 scales.
__global__ void GemmQ8Kernel(const std::uint8_t* weight, int n_out, int n_in,
                             const float* input, int n_tok, float* output) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int tok = blockIdx.y;
  if (row >= n_out || tok >= n_tok)
    return;
  const int n_blocks = n_in / 32;
  const unsigned char* row_w =
      weight + (static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks) * 34);
  const float* x = input + static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_in);
  float acc = 0.F;
  for (int block = 0; block < n_blocks; ++block) {
    const unsigned char* blk = row_w + block * 34;
    const float* xb = x + block * 32;
    float amax = 0.F;
    for (int j = 0; j < 32; ++j)
      amax = fmaxf(amax, fabsf(xb[j]));
    // Double division, then back to float, so the scale matches an IEEE f32
    // divide. The device f32 reciprocal was flipping codes next to n+0.5.
    const float d = static_cast<float>(static_cast<double>(amax) / 127.0);
    const float id =
        d != 0.F ? static_cast<float>(1.0 / static_cast<double>(d)) : 0.F;
    const float d_stored = __half2float(__float2half_rn(d));
    const float d_w = LoadHalf(blk);
    int sumi = 0;
    for (int j = 0; j < 32; ++j) {
      const float prod = static_cast<float>(static_cast<double>(xb[j]) *
                                            static_cast<double>(id));
      const int q = RoundHalfAway(prod);
      const int wq = static_cast<int>(static_cast<signed char>(blk[2 + j]));
      sumi += wq * q;
    }
    acc += static_cast<float>(sumi) * d_w * d_stored;
  }
  output[static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_out) + row] = acc;
}

__global__ void CastF16(const float* x, __half* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}

__global__ void CastBf16(const float* x, hip_bfloat16* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = hip_bfloat16(x[i]);
}

// Round-to-nearest-even bf16, the same bit step the other vision tower uses
// when it stores a dense projector for hipBLASLt.
std::uint16_t HostBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

bool LegacyPath() {
  const char* value = std::getenv("SUPERROC_INK_VIS_LEGACY");
  return value != nullptr && value[0] == '1';
}

// Unset (or empty) is hipBLASLt with F16 inputs and F32 accumulate. bf16 keeps
// HipblasLtGemm::RunBf16. f16 names that same F16 launcher. f16ex is the old
// hipblasGemmEx path, kept so one run can name that kernel.
// SUPERROC_INK_VIS_ATTN=blas keeps the strided GEMM attention; anything else,
// including unset, uses AttendWmma.
enum class GemmKind { kBf16, kF16, kF16Ex };

GemmKind GemmKindNow() {
  const char* value = std::getenv("SUPERROC_INK_VIS_GEMM");
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "f16") == 0)
    return GemmKind::kF16;
  if (std::strcmp(value, "bf16") == 0)
    return GemmKind::kBf16;
  if (std::strcmp(value, "f16ex") == 0)
    return GemmKind::kF16Ex;
  throw std::invalid_argument(std::string("SUPERROC_INK_VIS_GEMM=") + value);
}

bool UseWmma() {
  const char* value = std::getenv("SUPERROC_INK_VIS_ATTN");
  return value == nullptr || std::strcmp(value, "blas") != 0;
}

// One encode's GEMM lines. SUPERROC_INK_VIS_GEMM_TRACE=1 prints every call
// (launcher, kernel, hipblas M/N/K, ms) and a shape sum. Off for timed runs.
struct GemmNote {
  int enc = 0;
  std::string op;
  std::string launcher;
  std::string kernel;
  int m = 0;
  int n = 0;
  int k = 0;
  float ms = 0.F;
};

struct GemmTrace {
  bool on = false;
  int enc = 0;
  std::vector<GemmNote> calls;
};

GemmTrace& Trace() {
  static GemmTrace trace;
  return trace;
}

bool GemmTraceOn() { return Trace().on; }

std::string OpOf(const char* tag) {
  std::string op = tag == nullptr ? "?" : tag;
  const auto dot = op.find('.');
  if (dot != std::string::npos)
    op.resize(dot);
  return op;
}

void GemmTraceBegin() {
  auto& trace = Trace();
  const char* value = std::getenv("SUPERROC_INK_VIS_GEMM_TRACE");
  trace.on = value != nullptr && value[0] != '\0' && value[0] != '0';
  trace.enc += 1;
  trace.calls.clear();
}

void NoteGemm(const char* tag, const char* launcher, const std::string& kernel,
              int m, int n, int k, float ms) {
  auto& trace = Trace();
  if (!trace.on)
    return;
  GemmNote note;
  note.enc = trace.enc;
  note.op = OpOf(tag);
  note.launcher = launcher;
  note.kernel = kernel.empty() ? "?" : kernel;
  note.m = m;
  note.n = n;
  note.k = k;
  note.ms = ms;
  std::fprintf(stderr,
               "INKVIS-GEMM enc=%d tag=%s launcher=%s kernel=%s M=%d N=%d "
               "K=%d gemm_ms=%.3f\n",
               note.enc, tag == nullptr ? "?" : tag, note.launcher.c_str(),
               note.kernel.c_str(), m, n, k, ms);
  std::fflush(stderr);
  trace.calls.push_back(std::move(note));
}

void GemmTraceDump() {
  auto& trace = Trace();
  if (!trace.on)
    return;
  struct Sum {
    std::string op;
    std::string launcher;
    std::string kernel;
    int m = 0;
    int n = 0;
    int k = 0;
    int calls = 0;
    double ms = 0;
  };
  std::vector<Sum> sums;
  for (const auto& note : trace.calls) {
    Sum* found = nullptr;
    for (auto& sum : sums) {
      if (sum.op == note.op && sum.launcher == note.launcher &&
          sum.kernel == note.kernel && sum.m == note.m && sum.n == note.n &&
          sum.k == note.k) {
        found = &sum;
        break;
      }
    }
    if (found == nullptr) {
      sums.push_back(Sum{note.op, note.launcher, note.kernel, note.m, note.n,
                         note.k, 0, 0});
      found = &sums.back();
    }
    found->calls += 1;
    found->ms += note.ms;
  }
  for (const auto& sum : sums) {
    std::fprintf(stderr,
                 "INKVIS-GEMM-SUM enc=%d op=%s launcher=%s kernel=%s M=%d "
                 "N=%d K=%d calls=%d gemm_ms=%.3f\n",
                 trace.enc, sum.op.c_str(), sum.launcher.c_str(),
                 sum.kernel.c_str(), sum.m, sum.n, sum.k, sum.calls, sum.ms);
  }
  std::fflush(stderr);
}

struct GemmTraceScope {
  GemmTraceScope() { GemmTraceBegin(); }
  ~GemmTraceScope() { GemmTraceDump(); }
};

// Times the multiply, including the device sync the other stream needs.
// Constructed immediately before the launch. No events when tracing is off.
struct GemmClock {
  bool on = false;
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;

  explicit GemmClock(bool enabled) : on(enabled) {
    if (!on)
      return;
    Check(hipEventCreate(&start));
    Check(hipEventCreate(&stop));
    Check(hipEventRecord(start, nullptr));
  }
  ~GemmClock() {
    if (start != nullptr)
      (void)hipEventDestroy(start);
    if (stop != nullptr)
      (void)hipEventDestroy(stop);
  }
  GemmClock(const GemmClock&) = delete;
  GemmClock& operator=(const GemmClock&) = delete;

  float Stop() {
    Check(hipDeviceSynchronize());
    if (!on)
      return 0.F;
    Check(hipEventRecord(stop, nullptr));
    Check(hipEventSynchronize(stop));
    float ms = 0.F;
    Check(hipEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

// hipBLASLt F16-in, F32-accumulate plans. Same descriptor shape and the same
// heuristic rank as HipblasLtGemm::RunBf16, with HIP_R_16F in place of
// HIP_R_16BF. A second object, not the bf16 cache: that cache is keyed only
// by shape.
constexpr std::size_t kLtMaxAlgorithms = 16;
constexpr std::size_t kLtWideFfn = 3;
constexpr std::size_t kLtLargeBatch = 256;
constexpr std::size_t kLtLargeWideRank = 4;
constexpr std::size_t kLtTallRank = 5;

std::size_t LtRank(std::size_t batch, std::size_t m, std::size_t k,
                   std::size_t result_count) {
  if (batch >= kLtLargeBatch) {
    if (m <= 1024)
      return kLtLargeWideRank;
    return k >= kLtWideFfn * m ? kLtTallRank : kLtLargeWideRank;
  }
  const std::size_t tall = batch >= 128 ? k : 2 * k;
  if (m > tall || k >= kLtWideFfn * m)
    return kLtTallRank;
  return result_count - 1;
}

struct LtPlan {
  int n_tok = 0;
  int n_out = 0;
  int n_in = 0;
  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t a = nullptr;
  hipblasLtMatrixLayout_t b = nullptr;
  hipblasLtMatrixLayout_t c = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  std::size_t workspace_bytes = 0;
  int rank = -1;
  std::string kernel;
  std::string solution;

  LtPlan() = default;
  LtPlan(const LtPlan&) = delete;
  LtPlan& operator=(const LtPlan&) = delete;
  ~LtPlan() {
    if (a != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(a);
    if (b != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(b);
    if (c != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(c);
    if (op != nullptr)
      (void)hipblasLtMatmulDescDestroy(op);
  }
};

struct LtF16 {
  hipblasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  std::size_t workspace_capacity = 0;
  std::vector<std::unique_ptr<LtPlan>> plans;

  LtF16() = default;
  LtF16(const LtF16&) = delete;
  LtF16& operator=(const LtF16&) = delete;
  ~LtF16() {
    plans.clear();
    if (workspace != nullptr)
      (void)hipFree(workspace);
    if (handle != nullptr)
      (void)hipblasLtDestroy(handle);
  }

  void Ensure() {
    if (handle == nullptr && hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt create failed");
    if (workspace != nullptr)
      return;
    constexpr std::size_t kWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;
    Check(hipMalloc(&workspace, kWorkspaceBytes));
    workspace_capacity = kWorkspaceBytes;
  }

  LtPlan* Plan(int n_out, int n_tok, int n_in) {
    Ensure();
    for (const auto& plan : plans) {
      if (plan->n_out == n_out && plan->n_tok == n_tok && plan->n_in == n_in)
        return plan.get();
    }
    auto plan = std::make_unique<LtPlan>();
    plan->n_out = n_out;
    plan->n_tok = n_tok;
    plan->n_in = n_in;
    const std::size_t m = static_cast<std::size_t>(n_out);
    const std::size_t batch = static_cast<std::size_t>(n_tok);
    const std::size_t k = static_cast<std::size_t>(n_in);
    if (hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
        HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt desc failed");
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &transpose, sizeof(transpose)) !=
        HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt transa failed");
    if (hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_16F, k, m, k) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_16F, k, batch, k) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->c, HIP_R_32F, m, batch, m) !=
            HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt layout failed");

    hipblasLtMatmulPreference_t pref = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt pref failed");
    const auto pref_status = hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_capacity,
        sizeof(workspace_capacity));
    std::vector<hipblasLtMatmulHeuristicResult_t> results(kLtMaxAlgorithms);
    int count = 0;
    const auto heur =
        pref_status == HIPBLAS_STATUS_SUCCESS
            ? hipblasLtMatmulAlgoGetHeuristic(
                  handle, plan->op, plan->a, plan->b, plan->c, plan->c, pref,
                  static_cast<int>(results.size()), results.data(), &count)
            : pref_status;
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    if (heur != HIPBLAS_STATUS_SUCCESS || count <= 0)
      throw std::runtime_error("vision hipblasLt heuristic failed M=" +
                               std::to_string(n_out) + " N=" +
                               std::to_string(n_tok) + " K=" +
                               std::to_string(n_in));

    const auto usable = [&](const hipblasLtMatmulHeuristicResult_t& result) {
      return result.state == HIPBLAS_STATUS_SUCCESS &&
             result.workspaceSize <= workspace_capacity;
    };
    const std::size_t rank =
        LtRank(batch, m, k, static_cast<std::size_t>(count));
    int chosen = -1;
    if (rank < static_cast<std::size_t>(count) && usable(results[rank]))
      chosen = static_cast<int>(rank);
    if (chosen < 0) {
      for (int i = 0; i < count; ++i) {
        if (usable(results[i])) {
          chosen = i;
          break;
        }
      }
    }
    if (chosen < 0)
      throw std::runtime_error("vision hipblasLt no usable algo");
    plan->algo = results[static_cast<std::size_t>(chosen)].algo;
    plan->workspace_bytes = results[static_cast<std::size_t>(chosen)].workspaceSize;
    plan->rank = chosen;
    plan->kernel = hipblaslt_ext::getKernelNameFromAlgo(handle, plan->algo);
    plan->solution = hipblaslt_ext::getSolutionNameFromAlgo(handle, plan->algo);
    if (GemmTraceOn()) {
      for (int i = 0; i < count; ++i) {
        if (!usable(results[static_cast<std::size_t>(i)]))
          continue;
        const std::string name = hipblaslt_ext::getKernelNameFromAlgo(
            handle, results[static_cast<std::size_t>(i)].algo);
        const std::string solution = hipblaslt_ext::getSolutionNameFromAlgo(
            handle, results[static_cast<std::size_t>(i)].algo);
        std::fprintf(stderr,
                     "INKVIS-HEUR dtype=f16 rank=%d chosen=%d ws=%zu "
                     "kernel=%s solution=%s M=%d N=%d K=%d\n",
                     i, i == chosen ? 1 : 0,
                     results[static_cast<std::size_t>(i)].workspaceSize,
                     name.c_str(), solution.c_str(), n_out, n_tok, n_in);
      }
      std::fflush(stderr);
    }
    auto* raw = plan.get();
    plans.push_back(std::move(plan));
    return raw;
  }

  void Run(const void* weight, const void* x, float* y, int n_out, int n_tok,
           int n_in) {
    LtPlan* plan = Plan(n_out, n_tok, n_in);
    const float alpha = 1.F;
    const float beta = 0.F;
    const auto status = hipblasLtMatmul(
        handle, plan->op, &alpha, weight, plan->a, x, plan->b, &beta, y,
        plan->c, y, plan->c, &plan->algo, workspace, plan->workspace_bytes,
        nullptr);
    if (status != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("vision hipblasLt matmul status " +
                               std::to_string(static_cast<int>(status)));
  }
};

void UploadHalves(const std::vector<float>& host, Q8Buf& f16, Q8Buf& bf16) {
  std::vector<std::uint16_t> half(host.size());
  std::vector<std::uint16_t> wide(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) {
    half[i] = quant::FloatToFp16(host[i]);
    wide[i] = HostBf16(host[i]);
  }
  f16 = Q8Buf(host.size() * sizeof(std::uint16_t));
  bf16 = Q8Buf(host.size() * sizeof(std::uint16_t));
  f16.Upload(half.data());
  bf16.Upload(wide.data());
}

void DenseGemm(hipblasHandle_t blas, superroc::hip::HipblasLtGemm& lt,
               LtF16& lt_f16, Grow& act, const void* weight_f16,
               const void* weight_bf16, int n_out, int n_in, const float* input,
               int n_tok, float* output, const char* tag) {
  const int n = n_tok * n_in;
  void* x = act.Ensure(static_cast<std::size_t>(n) * sizeof(std::uint16_t));
  const float alpha = 1.F;
  const float beta = 0.F;
  const GemmKind kind = GemmKindNow();
  // The cast is a kernel on the default stream. hipBLASLt and hipblas may
  // use their own stream, so the cast has to finish before the multiply and
  // the multiply has to finish before the next kernel reads the output.
  // M, N, K are the hipblas arguments: C is M by N, K is the contracted side.
  const char* launcher = nullptr;
  std::string kernel;
  if (kind == GemmKind::kBf16) {
    hipLaunchKernelGGL(CastBf16, dim3((n + 255) / 256), dim3(256), 0, 0, input,
                       static_cast<hip_bfloat16*>(x), n);
    LaunchCheck();
    Check(hipDeviceSynchronize());
    superroc::hip::HipblasLtDispatchInfo info;
    GemmClock clock(GemmTraceOn());
    if (lt.RunBf16(weight_bf16, x, output, static_cast<std::size_t>(n_tok),
                   static_cast<std::size_t>(n_out),
                   static_cast<std::size_t>(n_in), nullptr, &info)) {
      launcher = "HipblasLtGemm::RunBf16";
      kernel = info.kernel_name.empty() ? info.solution_name : info.kernel_name;
      if (!info.solution_name.empty() && info.solution_name != kernel)
        kernel += "/" + info.solution_name;
    } else {
      CheckBlas(hipblasGemmEx(
          blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n_out, n_tok, n_in, &alpha,
          weight_bf16, HIP_R_16BF, n_in, x, HIP_R_16BF, n_in, &beta, output,
          HIP_R_32F, n_out, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
      launcher = "hipblasGemmEx";
      kernel = "HIP_R_16BF/HIPBLAS_COMPUTE_32F/GEMM_DEFAULT";
    }
    NoteGemm(tag, launcher, kernel, n_out, n_tok, n_in, clock.Stop());
    return;
  }
  hipLaunchKernelGGL(CastF16, dim3((n + 255) / 256), dim3(256), 0, 0, input,
                     static_cast<__half*>(x), n);
  LaunchCheck();
  Check(hipDeviceSynchronize());
  GemmClock clock(GemmTraceOn());
  if (kind == GemmKind::kF16) {
    lt_f16.Run(weight_f16, x, output, n_out, n_tok, n_in);
    launcher = "hipblasLtMatmul";
    const LtPlan* plan = lt_f16.plans.empty() ? nullptr : lt_f16.plans.back().get();
    for (const auto& item : lt_f16.plans) {
      if (item->n_out == n_out && item->n_tok == n_tok && item->n_in == n_in)
        plan = item.get();
    }
    if (plan != nullptr) {
      kernel = plan->kernel.empty() ? plan->solution : plan->kernel;
      if (!plan->solution.empty() && plan->solution != kernel)
        kernel += "/" + plan->solution;
      kernel += "#r" + std::to_string(plan->rank);
    } else {
      kernel = "?";
    }
  } else {
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n_out, n_tok,
                            n_in, &alpha, weight_f16, HIP_R_16F, n_in, x,
                            HIP_R_16F, n_in, &beta, output, HIP_R_32F, n_out,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    launcher = "hipblasGemmEx";
    kernel = "HIP_R_16F/HIPBLAS_COMPUTE_32F/GEMM_DEFAULT";
  }
  NoteGemm(tag, launcher, kernel, n_out, n_tok, n_in, clock.Stop());
}

void GemmMat(hipblasHandle_t blas, superroc::hip::HipblasLtGemm& lt,
             LtF16& lt_f16, Grow& act, const Mat& weight, const float* input,
             int n_tok, float* output, const char* tag) {
  if (LegacyPath()) {
    if (weight.is_q8) {
      hipLaunchKernelGGL(GemmQ8Kernel, dim3((weight.n_out + 255) / 256, n_tok),
                         dim3(256), 0, 0, weight.q8.p, weight.n_out,
                         weight.n_in, input, n_tok, output);
      LaunchCheck();
      return;
    }
    Gemm(blas, weight.f32.p, weight.n_out, weight.n_in, input, n_tok, output);
    return;
  }
  if (weight.is_q8) {
    // The chassis kernel steps K by 16 and its Q8_0 rows are 32-wide. Shapes
    // that are not a multiple of 256 stay on the reference Q8 kernel: that
    // kernel is what the chassis comment requires, and a short K must not
    // reach it.
    if (weight.n_in % 256 != 0)
      throw std::invalid_argument("vision Q8 width is not a multiple of 256");
    const int n = n_tok * weight.n_in;
    void* x = act.Ensure(static_cast<std::size_t>(n) * sizeof(std::uint16_t));
    hipLaunchKernelGGL(CastF16, dim3((n + 255) / 256), dim3(256), 0, 0, input,
                       static_cast<__half*>(x), n);
    LaunchCheck();
    Check(hipDeviceSynchronize());
    GemmClock clock(GemmTraceOn());
    superroc::hip::LaunchBatchedQuantGEMMFp16(
        core::GgmlType::kQ8_0, weight.q8.p, x, output,
        static_cast<std::size_t>(n_tok), static_cast<std::size_t>(weight.n_out),
        static_cast<std::size_t>(weight.n_in), nullptr);
    NoteGemm(tag, "LaunchBatchedQuantGEMMFp16", "Q8_0", weight.n_out, n_tok,
             weight.n_in, clock.Stop());
    return;
  }
  DenseGemm(blas, lt, lt_f16, act, weight.f16.p, weight.bf16.p, weight.n_out,
            weight.n_in, input, n_tok, output, tag);
}

// GPU spans for SUPERROC_INK_VIS_PROFILE. Off unless that variable is set,
// so a timing run does not pick up the extra device syncs.
struct Span {
  bool on = false;
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;

  explicit Span(bool enabled) : on(enabled) {
    if (!on)
      return;
    Check(hipEventCreate(&start));
    Check(hipEventCreate(&stop));
  }
  ~Span() {
    if (start != nullptr)
      (void)hipEventDestroy(start);
    if (stop != nullptr)
      (void)hipEventDestroy(stop);
  }
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

  void Begin() {
    if (on)
      Check(hipEventRecord(start, nullptr));
  }
  float End() {
    if (!on)
      return 0.F;
    Check(hipEventRecord(stop, nullptr));
    Check(hipEventSynchronize(stop));
    float ms = 0.F;
    Check(hipEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

double HostSum(const Buf& buf) {
  std::vector<float> host(buf.n);
  Check(hipDeviceSynchronize());
  buf.Download(host.data());
  double sum = 0.0;
  for (float value : host)
    sum += value;
  return sum;
}

void DumpStage(const char* name, const Buf& buf) {
  const char* dir = std::getenv("SUPERROC_INK_VIS_STAGE");
  if (dir == nullptr || dir[0] == '\0')
    return;
  std::vector<float> host(buf.n);
  Check(hipDeviceSynchronize());
  buf.Download(host.data());
  const std::string path = std::string(dir) + "/our-" + name + ".bin";
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(host.data()),
            static_cast<std::streamsize>(host.size() * sizeof(float)));
}

std::vector<float> DecodeTensor(const core::GgufTensorInfo& tensor) {
  const std::size_t count = static_cast<std::size_t>(tensor.ElementCount());
  const std::size_t bytes = quant::EncodedSizeBytes(tensor.type, count);
  if (count == 0 || bytes == 0 || tensor.data == nullptr ||
      tensor.size_bytes < bytes) {
    throw std::invalid_argument(std::string("truncated vision tensor ") +
                                std::string(tensor.name));
  }
  std::vector<float> out(count);
  if (tensor.type == core::GgmlType::kF32) {
    std::memcpy(out.data(), tensor.data, count * sizeof(float));
  } else if (tensor.type == core::GgmlType::kF16) {
    const auto* src = static_cast<const std::uint16_t*>(tensor.data);
    for (std::size_t i = 0; i < count; ++i)
      out[i] = quant::Fp16ToFloat(src[i]);
  } else if (tensor.type == core::GgmlType::kQ8_0) {
    quant::DequantizeQ8_0(tensor.data, out.data(), count);
  } else {
    throw std::invalid_argument(std::string("unsupported vision tensor type ") +
                                std::string(tensor.name));
  }
  return out;
}

Buf LoadTensor(const core::GgufReader& reader, const std::string& name,
               std::initializer_list<std::uint64_t> shape) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr ||
      tensor->dimensions != std::vector<std::uint64_t>(shape)) {
    throw std::invalid_argument("missing or misshapen vision tensor " + name);
  }
  const auto host = DecodeTensor(*tensor);
  Buf buf(host.size());
  buf.Upload(host.data());
  return buf;
}

Mat LoadMat(const core::GgufReader& reader, const std::string& name, int n_in,
            int n_out) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr ||
      tensor->dimensions !=
          std::vector<std::uint64_t>{static_cast<std::uint64_t>(n_in),
                                     static_cast<std::uint64_t>(n_out)}) {
    throw std::invalid_argument("missing or misshapen vision tensor " + name);
  }
  Mat mat;
  mat.n_in = n_in;
  mat.n_out = n_out;
  const std::size_t count =
      static_cast<std::size_t>(n_in) * static_cast<std::size_t>(n_out);
  if (tensor->type == core::GgmlType::kQ8_0) {
    if (n_in % 32 != 0)
      throw std::invalid_argument("vision Q8 width is not a multiple of 32: " +
                                  name);
    const std::size_t bytes = quant::EncodedSizeBytes(tensor->type, count);
    if (bytes == 0 || tensor->data == nullptr || tensor->size_bytes < bytes)
      throw std::invalid_argument("truncated vision tensor " + name);
    mat.q8 = Q8Buf(bytes);
    mat.q8.Upload(tensor->data);
    mat.is_q8 = true;
    return mat;
  }
  const auto host = DecodeTensor(*tensor);
  if (host.size() != count)
    throw std::invalid_argument("vision tensor length " + name);
  mat.f32 = Buf(host.size());
  mat.f32.Upload(host.data());
  UploadHalves(host, mat.f16, mat.bf16);
  return mat;
}

std::uint32_t MetaU32(const core::GgufReader& reader, const char* key,
                      std::uint32_t expected) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value || *value != expected)
    throw std::invalid_argument(std::string("vision metadata ") + key);
  return *value;
}

struct Layer {
  Buf ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2;
  Mat q_w, k_w, v_w, o_w, up_w, down_w;
  Buf q_b, k_b, v_b, o_b, up_b, down_b;
};

}  // namespace

struct Encoder::Impl {
  Config cfg;
  std::vector<float> pos_table;
  std::vector<float> cls;
  Buf patch;
  Q8Buf patch_f16;
  Q8Buf patch_bf16;
  Mat mm1;
  Mat mm2;
  std::vector<Layer> layers;
  hipblasHandle_t blas = nullptr;
  std::unique_ptr<superroc::hip::HipblasLtGemm> lt;
  LtF16 lt_f16;
  Grow act;
  // Reused across Encode calls. First call allocates the attention scratch
  // (about 1 GB for the 1024 image); the timed call does not.
  Grow attn;

  explicit Impl(const std::filesystem::path& path) {
    std::string error;
    const auto reader = core::GgufReader::OpenFile(
        path, &error, core::GgufReader::FileRole::kSidecar);
    if (!reader)
      throw std::invalid_argument(error.empty() ? "cannot open projector" : error);
    if (reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("clip.vision.projector_type") != "inkling2v" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true) {
      throw std::invalid_argument("not an inkling2v vision projector");
    }
    MetaU32(*reader, "clip.vision.projection_dim", kProj);
    MetaU32(*reader, "clip.vision.patch_size", kPatch);
    MetaU32(*reader, "clip.vision.embedding_length", kHidden);
    MetaU32(*reader, "clip.vision.feed_forward_length", kFfn);
    MetaU32(*reader, "clip.vision.block_count", kLayers);
    MetaU32(*reader, "clip.vision.attention.head_count", kHeads);
    MetaU32(*reader, "clip.vision.spatial_merge_size", 2);
    const auto eps =
        reader->GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon");
    if (!eps)
      throw std::invalid_argument("vision layer-norm epsilon missing");
    cfg.eps = *eps;
    for (const auto* key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (array == nullptr || *array != std::vector<double>{0.5, 0.5, 0.5})
        throw std::invalid_argument(std::string("vision ") + key);
    }

    auto cls_e = DecodeTensor(*Require(*reader, "v.class_embd", {kHidden}));
    auto cls_p = DecodeTensor(
        *Require(*reader, "v.class_position_embd.weight", {kHidden}));
    cls.resize(kHidden);
    for (int i = 0; i < kHidden; ++i)
      cls[i] = cls_e[i] + cls_p[i];
    pos_table = DecodeTensor(
        *Require(*reader, "v.position_embd.weight", {kHidden, kHidden}));
    patch = LoadTensor(*reader, "v.patch_embd.weight",
                       {kPatch, kPatch, 3, kHidden});
    UploadHalves(DecodeTensor(*Require(*reader, "v.patch_embd.weight",
                                       {kPatch, kPatch, 3, kHidden})),
                 patch_f16, patch_bf16);
    mm1 = LoadMat(*reader, "mm.1.weight", kFfn, kFfn);
    mm2 = LoadMat(*reader, "mm.2.weight", kFfn, kProj);

    Buf pre_w = LoadTensor(*reader, "v.pre_ln.weight", {kHidden});
    Buf pre_b = LoadTensor(*reader, "v.pre_ln.bias", {kHidden});
    layers.reserve(kLayers);
    for (int layer = 0; layer < kLayers; ++layer) {
      const std::string p = "v.blk." + std::to_string(layer) + ".";
      Layer item;
      item.ln1_w = LoadTensor(*reader, p + "ln1.weight", {kHidden});
      item.ln1_b = LoadTensor(*reader, p + "ln1.bias", {kHidden});
      item.ln2_w = LoadTensor(*reader, p + "ln2.weight", {kHidden});
      item.ln2_b = LoadTensor(*reader, p + "ln2.bias", {kHidden});
      item.ls1 = LoadTensor(*reader, p + "ls1.weight", {kHidden});
      item.ls2 = LoadTensor(*reader, p + "ls2.weight", {kHidden});
      item.q_w = LoadMat(*reader, p + "attn_q.weight", kHidden, kHidden);
      item.q_b = LoadTensor(*reader, p + "attn_q.bias", {kHidden});
      item.k_w = LoadMat(*reader, p + "attn_k.weight", kHidden, kHidden);
      item.k_b = LoadTensor(*reader, p + "attn_k.bias", {kHidden});
      item.v_w = LoadMat(*reader, p + "attn_v.weight", kHidden, kHidden);
      item.v_b = LoadTensor(*reader, p + "attn_v.bias", {kHidden});
      item.o_w = LoadMat(*reader, p + "attn_out.weight", kHidden, kHidden);
      item.o_b = LoadTensor(*reader, p + "attn_out.bias", {kHidden});
      item.up_w = LoadMat(*reader, p + "ffn_up.weight", kHidden, kFfn);
      item.up_b = LoadTensor(*reader, p + "ffn_up.bias", {kFfn});
      item.down_w = LoadMat(*reader, p + "ffn_down.weight", kFfn, kHidden);
      item.down_b = LoadTensor(*reader, p + "ffn_down.bias", {kHidden});
      layers.push_back(std::move(item));
    }
    // pre-ln lives in the first scratch of Encode; keep the buffers here.
    pre_ln_w = std::move(pre_w);
    pre_ln_b = std::move(pre_b);
    CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, nullptr));
    // A zero workspace makes hipBLASLt decline every algo that needs one and
    // the call falls through to hipblas. 128 MiB is under the chassis cap.
    lt = std::make_unique<superroc::hip::HipblasLtGemm>(
        superroc::hip::HipblasLtGemmOptions{
            .tuning_workspace_bytes = 128ULL * 1024ULL * 1024ULL,
            .ignore_environment = true});
  }

  ~Impl() {
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
  }

  Buf pre_ln_w;
  Buf pre_ln_b;

  static const core::GgufTensorInfo* Require(
      const core::GgufReader& reader, const std::string& name,
      std::initializer_list<std::uint64_t> shape) {
    const auto* tensor = reader.FindTensor(name);
    if (tensor == nullptr ||
        tensor->dimensions != std::vector<std::uint64_t>(shape))
      throw std::invalid_argument("missing or misshapen vision tensor " + name);
    return tensor;
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Encoder::~Encoder() = default;

std::unique_ptr<Encoder> Encoder::Open(const std::filesystem::path& path,
                                       std::string* error) {
  try {
    return std::unique_ptr<Encoder>(new Encoder(std::make_unique<Impl>(path)));
  } catch (const std::exception& ex) {
    if (error != nullptr)
      *error = ex.what();
    return nullptr;
  }
}

int Encoder::OutputWidth() const { return impl_->cfg.projection; }

int Encoder::TokensFor(int height, int width) const {
  return vision::TokensFor(height, width, impl_->cfg);
}

Encoder::Output Encoder::Encode(const core::Image& image, std::string* error) {
  try {
    GemmTraceScope gemm_trace;
    const auto pixels =
        static_cast<std::uint64_t>(image.height) * image.width * 3U;
    if (image.pixels.size() < pixels)
      throw std::invalid_argument("vision image buffer is short");
    const Prepared prep =
        Prepare(image.pixels.data(), static_cast<int>(image.height),
                static_cast<int>(image.width), impl_->cfg,
                impl_->pos_table.data());
    const char* stage_env = std::getenv("SUPERROC_INK_VIS_STAGE");
    const bool stage = stage_env != nullptr && stage_env[0] != '\0';
    const char* prof_env = std::getenv("SUPERROC_INK_VIS_PROFILE");
    const bool profile = prof_env != nullptr && prof_env[0] != '\0' &&
                         prof_env[0] != '0' && prep.n_patches >= 2000 &&
                         !impl_->layers.empty() && !impl_->layers[0].q_w.is_q8;
    Span span(profile);
    float prof_patch = 0.F;
    float prof_pre = 0.F;
    float prof_merge = 0.F;
    float prof_projector = 0.F;
    float tot_norm = 0.F;
    float tot_qkv = 0.F;
    float tot_attn = 0.F;
    float tot_proj = 0.F;
    float tot_mlp = 0.F;
    const int n_pos = prep.n_patches + 1;
    const int hidden_n = n_pos * kHidden;
    const int ffn_n = n_pos * kFfn;
    const int merged_n = prep.n_tokens * kFfn;

    Buf columns(prep.columns.size());
    Buf pos(prep.position.size());
    Buf cls(impl_->cls.size());
    Buf patch_out(static_cast<std::size_t>(prep.n_patches) * kHidden);
    Buf hidden(hidden_n);
    Buf normed(hidden_n);
    Buf q(hidden_n);
    Buf k(hidden_n);
    Buf v(hidden_n);
    Buf attn(hidden_n);
    Buf proj(hidden_n);
    Buf ffn(ffn_n);
    Buf merged(merged_n);
    Buf mid(merged_n);
    Buf out(static_cast<std::size_t>(prep.n_tokens) * kProj);
    Buf pos_w(prep.pos_w.size());
    Buf pos_h(prep.pos_h.size());

    columns.Upload(prep.columns.data());
    pos.Upload(prep.position.data());
    cls.Upload(impl_->cls.data());
    Check(hipMemcpy(pos_w.p, prep.pos_w.data(),
                    prep.pos_w.size() * sizeof(std::int32_t),
                    hipMemcpyHostToDevice));
    Check(hipMemcpy(pos_h.p, prep.pos_h.data(),
                    prep.pos_h.size() * sizeof(std::int32_t),
                    hipMemcpyHostToDevice));

    span.Begin();
    if (LegacyPath()) {
      Gemm(impl_->blas, impl_->patch.p, kHidden, kColumn, columns.p,
           prep.n_patches, patch_out.p);
    } else {
      DenseGemm(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act,
                impl_->patch_f16.p, impl_->patch_bf16.p, kHidden, kColumn,
                columns.p, prep.n_patches, patch_out.p, "patch");
    }
    if (stage)
      std::fprintf(stderr, "STAGE patch_embd n=%d sum=%.9f\n",
                   prep.n_patches * kHidden, HostSum(patch_out));
    hipLaunchKernelGGL(Assemble, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                       hidden.p, cls.p, patch_out.p, pos.p, prep.n_patches,
                       kHidden);
    LaunchCheck();
    prof_patch = span.End();
    span.Begin();
    hipLaunchKernelGGL(LayerNorm, dim3(n_pos), dim3(256), 0, 0, hidden.p,
                       impl_->pre_ln_w.p, impl_->pre_ln_b.p, normed.p, kHidden,
                       impl_->cfg.eps);
    LaunchCheck();
    prof_pre = span.End();
    if (stage)
      std::fprintf(stderr, "STAGE embeddings n=%d sum=%.9f\n", hidden_n,
                   HostSum(hidden));
    Check(hipMemcpy(hidden.p, normed.p, hidden_n * sizeof(float),
                    hipMemcpyDeviceToDevice));
    if (stage) {
      std::fprintf(stderr, "STAGE pre_ln n=%d sum=%.9f\n", hidden_n,
                   HostSum(hidden));
      DumpStage("pre_ln", hidden);
    }

    const float scale = 1.F / std::sqrt(static_cast<float>(kHeadDim));
    int layer_index = 0;
    for (const Layer& layer : impl_->layers) {
      span.Begin();
      hipLaunchKernelGGL(LayerNorm, dim3(n_pos), dim3(256), 0, 0, hidden.p,
                         layer.ln1_w.p, layer.ln1_b.p, normed.p, kHidden,
                         impl_->cfg.eps);
      LaunchCheck();
      float ms_norm = span.End();
      if (stage && layer_index == 0) {
        std::fprintf(stderr, "STAGE layer_inp_normed-0 n=%d sum=%.9f\n",
                     hidden_n, HostSum(normed));
        DumpStage("layer_inp_normed-0", normed);
      }
      span.Begin();
      char tag[16];
      std::snprintf(tag, sizeof tag, "q.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.q_w,
              normed.p, n_pos, q.p, tag);
      std::snprintf(tag, sizeof tag, "k.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.k_w,
              normed.p, n_pos, k.p, tag);
      std::snprintf(tag, sizeof tag, "v.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.v_w,
              normed.p, n_pos, v.p, tag);
      hipLaunchKernelGGL(AddBias, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         q.p, layer.q_b.p, hidden_n, kHidden);
      hipLaunchKernelGGL(AddBias, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         k.p, layer.k_b.p, hidden_n, kHidden);
      hipLaunchKernelGGL(AddBias, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         v.p, layer.v_b.p, hidden_n, kHidden);
      LaunchCheck();
      const float ms_qkv = span.End();
      if (stage && layer_index == 0) {
        std::fprintf(stderr, "STAGE Qcur-0 n=%d sum=%.9f\n", hidden_n, HostSum(q));
        std::fprintf(stderr, "STAGE Kcur-0 n=%d sum=%.9f\n", hidden_n, HostSum(k));
        std::fprintf(stderr, "STAGE Vcur-0 n=%d sum=%.9f\n", hidden_n, HostSum(v));
        DumpStage("Qcur-0", q);
        DumpStage("Kcur-0", k);
        DumpStage("Vcur-0", v);
      }
      span.Begin();
      const int pairs = n_pos * kHeads * (kHeadDim / 2);
      hipLaunchKernelGGL(Rope, dim3((pairs + 255) / 256), dim3(256), 0, 0, q.p,
                         reinterpret_cast<int*>(pos_w.p),
                         reinterpret_cast<int*>(pos_h.p), n_pos, kHeads,
                         impl_->cfg.rope_base);
      hipLaunchKernelGGL(Rope, dim3((pairs + 255) / 256), dim3(256), 0, 0, k.p,
                         reinterpret_cast<int*>(pos_w.p),
                         reinterpret_cast<int*>(pos_h.p), n_pos, kHeads,
                         impl_->cfg.rope_base);
      LaunchCheck();
      if (stage && layer_index == 0) {
        std::fprintf(stderr, "STAGE Qcur_pos-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(q));
        std::fprintf(stderr, "STAGE Kcur_pos-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(k));
      }
      if (LegacyPath()) {
        hipLaunchKernelGGL(Attend, dim3(n_pos, kHeads), dim3(kHeadDim), 0, 0,
                           q.p, k.p, v.p, attn.p, n_pos, scale);
      } else if (!UseWmma()) {
        void* scratch = impl_->attn.Ensure(AttnBytes(n_pos));
        AttendBlas(impl_->blas, q.p, k.p, v.p, attn.p, scratch, n_pos, scale);
      } else {
        void* scratch = impl_->attn.Ensure(WmmaBytes(n_pos));
        RunAttendWmma(q.p, k.p, v.p, attn.p, scratch, n_pos, scale);
      }
      LaunchCheck();
      const float ms_attn = span.End();
      if (stage && layer_index == 0) {
        std::fprintf(stderr, "STAGE kqv_out-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(attn));
        DumpStage("kqv_out-0", attn);
      }
      span.Begin();
      std::snprintf(tag, sizeof tag, "o.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.o_w,
              attn.p, n_pos, proj.p, tag);
      hipLaunchKernelGGL(AddBias, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         proj.p, layer.o_b.p, hidden_n, kHidden);
      LaunchCheck();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE attn_out-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(proj));
      hipLaunchKernelGGL(MulScale, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         proj.p, layer.ls1.p, hidden_n, kHidden);
      LaunchCheck();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE attn_out_scaled-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(proj));
      hipLaunchKernelGGL(Add, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         hidden.p, proj.p, hidden_n);
      LaunchCheck();
      const float ms_proj = span.End();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE ffn_inp-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(hidden));

      span.Begin();
      hipLaunchKernelGGL(LayerNorm, dim3(n_pos), dim3(256), 0, 0, hidden.p,
                         layer.ln2_w.p, layer.ln2_b.p, normed.p, kHidden,
                         impl_->cfg.eps);
      LaunchCheck();
      ms_norm += span.End();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE ffn_inp_normed-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(normed));
      span.Begin();
      std::snprintf(tag, sizeof tag, "up.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.up_w,
              normed.p, n_pos, ffn.p, tag);
      hipLaunchKernelGGL(AddBias, dim3((ffn_n + 255) / 256), dim3(256), 0, 0,
                         ffn.p, layer.up_b.p, ffn_n, kFfn);
      hipLaunchKernelGGL(GeluErf, dim3((ffn_n + 255) / 256), dim3(256), 0, 0,
                         ffn.p, ffn_n);
      LaunchCheck();
      std::snprintf(tag, sizeof tag, "down.%d", layer_index);
      GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, layer.down_w,
              ffn.p, n_pos, proj.p, tag);
      hipLaunchKernelGGL(AddBias, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         proj.p, layer.down_b.p, hidden_n, kHidden);
      LaunchCheck();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE ffn_out-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(proj));
      hipLaunchKernelGGL(MulScale, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         proj.p, layer.ls2.p, hidden_n, kHidden);
      LaunchCheck();
      if (stage && layer_index == 0)
        std::fprintf(stderr, "STAGE ffn_out_scaled-0 n=%d sum=%.9f\n", hidden_n,
                     HostSum(proj));
      hipLaunchKernelGGL(Add, dim3((hidden_n + 255) / 256), dim3(256), 0, 0,
                         hidden.p, proj.p, hidden_n);
      LaunchCheck();
      const float ms_mlp = span.End();
      if (profile) {
        std::fprintf(stderr,
                     "INKVIS-PROF layer=%d norm_ms=%.3f qkv_ms=%.3f "
                     "attn_ms=%.3f proj_ms=%.3f mlp_ms=%.3f\n",
                     layer_index, ms_norm, ms_qkv, ms_attn, ms_proj, ms_mlp);
        tot_norm += ms_norm;
        tot_qkv += ms_qkv;
        tot_attn += ms_attn;
        tot_proj += ms_proj;
        tot_mlp += ms_mlp;
      }
      if (stage) {
        std::fprintf(stderr, "STAGE layer_out-%d n=%d sum=%.9f\n", layer_index,
                     hidden_n, HostSum(hidden));
        DumpStage(("layer_out-" + std::to_string(layer_index)).c_str(), hidden);
      }
      ++layer_index;
    }

    span.Begin();
    const int merge_n = prep.n_tokens * kHidden * 4;
    hipLaunchKernelGGL(Merge, dim3((merge_n + 255) / 256), dim3(256), 0, 0,
                       hidden.p, merged.p, prep.grid_w, prep.grid_h, kHidden);
    LaunchCheck();
    prof_merge = span.End();
    if (stage) {
      std::fprintf(stderr, "STAGE pixel_shuffle n=%d sum=%.9f\n", merge_n,
                   HostSum(merged));
      DumpStage("pixel_shuffle", merged);
    }
    span.Begin();
    GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, impl_->mm1,
            merged.p, prep.n_tokens, mid.p, "mm1");
    if (stage)
      DumpStage("ffn_up", mid);
    hipLaunchKernelGGL(GeluErf, dim3((merged_n + 255) / 256), dim3(256), 0, 0,
                       mid.p, merged_n);
    LaunchCheck();
    if (stage)
      DumpStage("ffn_gelu_erf", mid);
    GemmMat(impl_->blas, *impl_->lt, impl_->lt_f16, impl_->act, impl_->mm2, mid.p,
            prep.n_tokens, out.p, "mm2");
    prof_projector = span.End();
    Check(hipDeviceSynchronize());
    if (profile) {
      std::fprintf(stderr,
                   "INKVIS-PROF patch_ms=%.3f pre_ln_ms=%.3f merge_ms=%.3f "
                   "projector_ms=%.3f\n",
                   prof_patch, prof_pre, prof_merge, prof_projector);
      std::fprintf(stderr,
                   "INKVIS-PROF sum norm_ms=%.3f qkv_ms=%.3f attn_ms=%.3f "
                   "proj_ms=%.3f mlp_ms=%.3f n_pos=%d n_tokens=%d attn=%s\n",
                   tot_norm, tot_qkv, tot_attn, tot_proj, tot_mlp, n_pos,
                   prep.n_tokens,
                   LegacyPath() ? "Attend" : (UseWmma() ? "AttendWmma" : "AttendBlas"));
    }

    Output result;
    result.n_tokens = prep.n_tokens;
    result.width = kProj;
    result.data.resize(static_cast<std::size_t>(prep.n_tokens) * kProj);
    out.Download(result.data.data());
    return result;
  } catch (const std::exception& ex) {
    if (error != nullptr)
      *error = ex.what();
    return {};
  }
}

}  // namespace superroc::models::inkling2::vision
