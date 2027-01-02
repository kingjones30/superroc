#include <cmath>
#include <cstdint>

#include "src/core/amd/wmma.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/hy4_flash/kernels/rocm/dfly.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kTile = 16;
constexpr float kAttnScale = 1.0f / 16.0f;
constexpr float kRmsEps = 1e-5f;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  const int waves = static_cast<int>(blockDim.x / warpSize);
  for (int w = 0; w < waves; ++w) {
    total += shared[w];
  }
  return total;
}

__device__ __forceinline__ v16h LoadHalf16(const __half* p) {
  v16h f;
  __builtin_memcpy(&f, p, sizeof(f));
  return f;
}

__device__ __forceinline__ v16h ZeroHalf16() {
  v16h f;
  __half z[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    z[i] = __float2half_rn(0.0f);
  }
  __builtin_memcpy(&f, &z, sizeof(f));
  return f;
}

/// 16 x 16 half tile: lane `sub` holds row `sub`; afterwards it holds column
/// `sub`. Four xor rounds (8, 4, 2, 1) inside each half of the wave.
__device__ __forceinline__ v16h Turn16(v16h in) {
  unsigned short v[16];
  __builtin_memcpy(v, &in, sizeof(v));
  const int lane = static_cast<int>(threadIdx.x) & 15;
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    unsigned short incoming[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      incoming[j] =
          static_cast<unsigned short>(__shfl_xor(static_cast<int>(v[j]), mask));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((lane & mask) == 0) {
        if ((j & mask) != 0) {
          v[j] = incoming[j - mask];
        }
      } else if ((j & mask) == 0) {
        v[j] = incoming[j + mask];
      }
    }
  }
  v16h out;
  __builtin_memcpy(&out, v, sizeof(out));
  return out;
}

__device__ __forceinline__ float HalfMax16(float v) {
  v = fmaxf(v, __shfl_xor(v, 8));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 2));
  v = fmaxf(v, __shfl_xor(v, 1));
  return v;
}

__device__ __forceinline__ float HalfSum16(float v) {
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 1);
  return v;
}

/// Slot s of row t: the listed row below n, else the local row start + s - n.
/// Without a list the slot is the row number.
__device__ std::int32_t DflySlotRow(const std::int32_t* list,
                                    std::uint32_t slot, std::uint32_t n,
                                    std::uint32_t start) {
  if (list != nullptr) {
    if (slot < n) {
      return list[slot];
    }
    return static_cast<std::int32_t>(start + (slot - n));
  }
  return static_cast<std::int32_t>(slot);
}

__device__ bool DflySlotLive(std::int32_t row, std::uint32_t start,
                             std::uint32_t token) {
  if (row < 0) {
    return false;
  }
  return row <= static_cast<std::int32_t>(start + token);
}

/// One workgroup owns the 16 head-halves of one token. Rows walk in chunks of
/// 512; the running softmax starts from the sinks, as in the MLA form.
__global__ __launch_bounds__(256) void DflyAttendTileKernel(
    const float* __restrict__ query, const __half* __restrict__ cache,
    const float* __restrict__ sinks, const std::int32_t* __restrict__ list,
    const std::int32_t* __restrict__ count, std::uint32_t start,
    std::uint32_t tokens, float* __restrict__ lat) {
  __shared__ __half q[kTile][kMlaRow];
  __shared__ float s[kTile][kMlaLatent];
  __shared__ float run_m[kTile];
  __shared__ float run_l[kTile];
  __shared__ float corr[kTile];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  if (blockIdx.y >= tokens) {
    return;
  }
  const std::uint32_t t = blockIdx.y;

  for (std::uint32_t i = threadIdx.x; i < kTile * kMlaRow; i += blockDim.x) {
    const std::uint32_t qi = i / kMlaRow;
    const std::uint32_t d = i % kMlaRow;
    __half hv = __float2half_rn(0.0f);
    const std::uint32_t h = blockIdx.x * kTile + qi;
    if (h < kDflyHeads) {
      hv = __float2half_rn(
          query[(static_cast<std::size_t>(t) * kDflyHeads + h) * kMlaRow + d]);
    }
    q[qi][d] = hv;
  }

  std::uint32_t n = 0;
  if (list != nullptr && count != nullptr) {
    const int c = count[0];
    n = c < 0 ? 0
              : (c > static_cast<int>(kDflyMaxList)
                     ? kDflyMaxList
                     : static_cast<std::uint32_t>(c));
  }
  const std::uint32_t n_slots = list != nullptr ? n + t + 1 : start + t + 1;

  if (tid < static_cast<int>(kTile)) {
    const std::uint32_t h =
        blockIdx.x * kTile + static_cast<std::uint32_t>(tid);
    run_m[tid] = h < kDflyHeads ? sinks[h] : 0.0f;
    run_l[tid] = 1.0f;
    corr[tid] = 1.0f;
  }

  v8f acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    acc[c] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }
  __syncthreads();

  const std::uint32_t n_chunks = (n_slots + kMlaLatent - 1) / kMlaLatent;
  for (std::uint32_t chunk = 0; chunk < n_chunks; ++chunk) {
    const std::uint32_t chunk_base = chunk * kMlaLatent;

    for (int rt = 0; rt < 4; ++rt) {
      const int tile = wave + rt * 8;
      const bool tile_live =
          chunk_base + static_cast<std::uint32_t>(tile * 16) < n_slots;
      if (!tile_live) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          s[2 * l + half][tile * 16 + sub] = -INFINITY;
        }
        continue;
      }
      v8f c = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      const std::uint32_t slot =
          chunk_base + static_cast<std::uint32_t>(tile * 16 + sub);
      // Slots past the row's own count read no cache row: their scores stay
      // at minus infinity and contribute nothing.
      const std::int32_t row =
          slot < n_slots ? DflySlotRow(list, slot, n, start) : -1;
      for (int k = 0; k < 36; ++k) {
        const v16h a = LoadHalf16(&q[sub][k * 16]);
        v16h b = ZeroHalf16();
        if (row >= 0) {
          b = LoadHalf16(cache + static_cast<std::size_t>(row) * kMlaRow +
                         static_cast<std::uint32_t>(k * 16));
        }
        c = WmmaF16(a, b, c);
      }
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int qi = 2 * l + half;
        const bool live = DflySlotLive(row, start, t) && slot < n_slots;
        s[qi][tile * 16 + sub] = live ? c[l] * kAttnScale : -INFINITY;
      }
    }
    __syncthreads();

    const int qid = tid >> 4;
    const int part = tid & 15;
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      local_max = fmaxf(local_max, s[qid][part * 32 + j]);
    }
    const float chunk_max = HalfMax16(local_max);
    const float old_m = run_m[qid];
    const float old_l = run_l[qid];
    const float nm = fmaxf(old_m, chunk_max);
    const float step_corr = expf(old_m - nm);
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float raw = s[qid][part * 32 + j];
      const float w = raw == -INFINITY ? 0.0f : expf(raw - nm);
      s[qid][part * 32 + j] = w;
      local_sum += w;
    }
    const float chunk_sum = HalfSum16(local_sum);
    __syncthreads();
    if (part == 0) {
      corr[qid] = step_corr;
      run_l[qid] = old_l * step_corr + chunk_sum;
      run_m[qid] = nm;
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[c][l] *= corr[2 * l + half];
      }
    }
    for (int tile = 0; tile < 32; ++tile) {
      const bool tile_live =
          chunk_base + static_cast<std::uint32_t>(tile * 16) < n_slots;
      if (!tile_live) {
        continue;
      }
      __half pa[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa[i] = __float2half_rn(s[sub][tile * 16 + i]);
      }
      v16h a;
      __builtin_memcpy(&a, pa, sizeof(a));
      const std::uint32_t slot =
          chunk_base + static_cast<std::uint32_t>(tile * 16 + sub);
      const std::int32_t row =
          slot < n_slots ? DflySlotRow(list, slot, n, start) : -1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        v16h packed = ZeroHalf16();
        if (row >= 0) {
          packed = LoadHalf16(cache + static_cast<std::size_t>(row) * kMlaRow +
                              static_cast<std::uint32_t>(wave * 64 + c * 16));
        }
        const v16h b = Turn16(packed);
        acc[c] = WmmaF16(a, b, acc[c]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int qi = 2 * l + half;
      const std::uint32_t h =
          blockIdx.x * kTile + static_cast<std::uint32_t>(qi);
      if (h >= kDflyHeads) {
        continue;
      }
      const std::uint32_t col =
          static_cast<std::uint32_t>(wave * 64 + c * 16 + sub);
      const float denom = run_l[qi];
      lat[(static_cast<std::size_t>(t) * kDflyHeads + h) * kMlaLatent + col] =
          denom > 0.0f ? acc[c][l] / denom : 0.0f;
    }
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

/// out[6144] = concat(rms(a, wa), rms(b, wb)), one row.
__global__ void DflyPairKernel(const float* __restrict__ a,
                               const float* __restrict__ wa,
                               const float* __restrict__ b,
                               const float* __restrict__ wb,
                               float* __restrict__ out) {
  __shared__ float shared[32];
  float sa = 0.0f;
  float sb = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kDflyHidden; i += blockDim.x) {
    sa += a[i] * a[i];
    sb += b[i] * b[i];
  }
  sa = BlockSum(sa, shared);
  sb = BlockSum(sb, shared);
  const float ia = rsqrtf(sa / static_cast<float>(kDflyHidden) + kRmsEps);
  const float ib = rsqrtf(sb / static_cast<float>(kDflyHidden) + kRmsEps);
  for (std::uint32_t i = threadIdx.x; i < kDflyHidden; i += blockDim.x) {
    out[i] = a[i] * ia * wa[i];
    out[kDflyHidden + i] = b[i] * ib * wb[i];
  }
}

/// Slot rows of the fusion: slot 0 adds f * gate, slot 1 f * gate1, slot 2
/// f * gate2, later slots copy x. Reading and writing x in place is allowed.
__global__ void DflyFuseKernel(const float* __restrict__ x,
                               const float* __restrict__ f,
                               const float* __restrict__ gate,
                               const float* __restrict__ gate1,
                               const float* __restrict__ gate2,
                               std::uint32_t slots, float* __restrict__ out) {
  const std::uint32_t s = blockIdx.x;
  if (s >= slots) {
    return;
  }
  const float* xs = x + static_cast<std::size_t>(s) * kDflyHidden;
  float* os = out + static_cast<std::size_t>(s) * kDflyHidden;
  const float* g =
      s == 0 ? gate : (s == 1 ? gate1 : (s == 2 ? gate2 : nullptr));
  for (std::uint32_t i = threadIdx.x; i < kDflyHidden; i += blockDim.x) {
    float v = xs[i];
    if (g != nullptr) {
      v += f[i] * g[i];
    }
    os[i] = v;
  }
}

/// Lowest largest index wins ties: a strictly larger value replaces, an equal
/// one only from a lower index.
__device__ __forceinline__ void PickBetter(float v, int i, float* best_v,
                                           int* best_i) {
  if (v > *best_v || (v == *best_v && i >= 0 && (*best_i < 0 || i < *best_i))) {
    *best_v = v;
    *best_i = i;
  }
}

__device__ __forceinline__ void WarpBest(float* v, int* i) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(*v, off);
    const int oi = __shfl_xor(*i, off);
    PickBetter(ov, oi, v, i);
  }
}

/// 128 blocks find the best of their 944 values into scratch: 128 int32 ids
/// followed by 128 float values.
__global__ void DflyPickBestKernel(const float* __restrict__ base,
                                   const float* __restrict__ corr, float scale,
                                   std::int32_t* __restrict__ best_idx,
                                   float* __restrict__ best_val) {
  __shared__ float sv[8];
  __shared__ std::int32_t si[8];
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / warpSize;
  const int lane = tid % warpSize;
  float bv = -INFINITY;
  int bi = -1;
  for (int k = tid; k < static_cast<int>(kDflyPickPart);
       k += static_cast<int>(blockDim.x)) {
    const int i = b * static_cast<int>(kDflyPickPart) + k;
    PickBetter(base[i] + corr[i] * scale, i, &bv, &bi);
  }
  WarpBest(&bv, &bi);
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : -1;
    WarpBest(&bv, &bi);
    if (lane == 0) {
      best_idx[b] = bi;
      best_val[b] = bv;
    }
  }
}

/// One block picks the best of the 128 parts, then works out the confidence
/// sigmoid(conf_weight . concat(h, d) + conf_bias).
__global__ void DflyPickFinalKernel(const std::int32_t* __restrict__ best_idx,
                                    const float* __restrict__ best_val,
                                    const float* __restrict__ h,
                                    const float* __restrict__ d,
                                    const float* __restrict__ conf_weight,
                                    const float* __restrict__ conf_bias,
                                    std::int32_t* __restrict__ out_id,
                                    float* __restrict__ out_conf) {
  __shared__ float sv[8];
  __shared__ std::int32_t si[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / warpSize;
  const int lane = tid % warpSize;
  float bv = -INFINITY;
  int bi = -1;
  if (tid < static_cast<int>(kDflyPickBlocks)) {
    bv = best_val[tid];
    bi = best_idx[tid];
  }
  WarpBest(&bv, &bi);
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = lane < 8 ? sv[lane] : -INFINITY;
    int wi = lane < 8 ? si[lane] : -1;
    WarpBest(&wv, &wi);
    if (lane == 0) {
      out_id[0] = wi;
    }
  }
  __syncthreads();
  float sum = 0.0f;
  for (int k = tid; k < 3200; k += static_cast<int>(blockDim.x)) {
    const float x = k < 3072 ? h[k] : d[k - 3072];
    sum += conf_weight[k] * x;
  }
  sum = BlockSum(sum, sv);
  if (tid == 0) {
    const float z = sum + conf_bias[0];
    out_conf[0] = 1.0f / (1.0f + expf(-z));
  }
}

}  // namespace

bool DflyAttend(const float* query, const __half* cache, const float* sinks,
                const std::int32_t* list, const std::int32_t* count,
                std::uint32_t start, std::uint32_t tokens, float* lat,
                hipStream_t stream) {
  if (query == nullptr || cache == nullptr || sinks == nullptr ||
      lat == nullptr) {
    return false;
  }
  if (tokens == 0 || tokens > kDflyMaxTokens) {
    return false;
  }
  if (list == nullptr && start + tokens > kDflyMaxList) {
    return false;
  }
  if (list != nullptr && count == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(DflyAttendTileKernel, dim3(kDflyHeads / kTile, tokens),
                     dim3(kThreads), 0, stream, query, cache, sinks, list,
                     count, start, tokens, lat);
  return Launched(hipPeekAtLastError());
}

bool DflyPair(const float* a, const float* wa, const float* b, const float* wb,
              float* out, hipStream_t stream) {
  if (a == nullptr || wa == nullptr || b == nullptr || wb == nullptr ||
      out == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(DflyPairKernel, dim3(1), dim3(kThreads), 0, stream, a, wa,
                     b, wb, out);
  return Launched(hipPeekAtLastError());
}

bool DflyFuse(const float* x, const float* f, const float* gate,
              const float* gate1, const float* gate2, std::uint32_t slots,
              float* out, hipStream_t stream) {
  if (x == nullptr || f == nullptr || gate == nullptr || gate1 == nullptr ||
      gate2 == nullptr || out == nullptr) {
    return false;
  }
  if (slots == 0 || slots > kDflySlots) {
    return false;
  }
  hipLaunchKernelGGL(DflyFuseKernel, dim3(slots), dim3(kThreads), 0, stream, x,
                     f, gate, gate1, gate2, slots, out);
  return Launched(hipPeekAtLastError());
}

bool DflyPick(const float* base_row, const float* correction_row, float scale,
              const float* h_row, const float* d, const float* conf_weight,
              const float* conf_bias, std::int32_t* out_id, float* out_conf,
              void* scratch, hipStream_t stream) {
  if (base_row == nullptr || correction_row == nullptr || h_row == nullptr ||
      d == nullptr || conf_weight == nullptr || conf_bias == nullptr ||
      out_id == nullptr || out_conf == nullptr || scratch == nullptr) {
    return false;
  }
  if (!std::isfinite(scale)) {
    return false;
  }
  auto* best_idx = static_cast<std::int32_t*>(scratch);
  auto* best_val =
      reinterpret_cast<float*>(static_cast<std::uint8_t*>(scratch) +
                               kDflyPickBlocks * sizeof(std::int32_t));
  hipLaunchKernelGGL(DflyPickBestKernel, dim3(kDflyPickBlocks), dim3(kThreads),
                     0, stream, base_row, correction_row, scale, best_idx,
                     best_val);
  if (hipPeekAtLastError() != hipSuccess) {
    return false;
  }
  hipLaunchKernelGGL(DflyPickFinalKernel, dim3(1), dim3(kThreads), 0, stream,
                     best_idx, best_val, h_row, d, conf_weight, conf_bias,
                     out_id, out_conf);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
