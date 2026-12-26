// LFM2 64-dim WMMA causal prefill attention (32 query heads, 8 KV heads).
// Four-wave (128-thread) blocks: each wave owns one S tile (16 query cells)
// and one 16-dim output tile, accumulating all four row blocks for its tile.
// Q scale is the exact 1/sqrt(64) = 0.125 in fp16; accumulation is fp32.
// Reads the production fp16 token-major KV planes, no pack step.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/lfm2/hip/lfm2_kernels.hpp"

namespace superroc::hip {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Lfm2Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ v16h Lfm2LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

constexpr std::uint32_t kLwHq = 32U;
constexpr std::uint32_t kLwHkv = 8U;
constexpr std::uint32_t kLwHd = 64U;
constexpr std::uint32_t kLwGqa = kLwHq / kLwHkv;
constexpr std::uint32_t kLwQueryRows = 32U;
constexpr std::uint32_t kLwHeadsB = 2U;
constexpr std::uint32_t kLwKeys = 16U;
constexpr std::uint32_t kLwRowBlocks = (kLwQueryRows / 16U) * kLwHeadsB;
constexpr std::uint32_t kLwKeyBlocks = kLwKeys / 16U;
constexpr std::uint32_t kLwSTiles = kLwRowBlocks * kLwKeyBlocks;
constexpr std::uint32_t kLwKSteps = kLwHd / 16U;
constexpr std::uint32_t kLwRows = kLwRowBlocks * 16U;
constexpr std::uint32_t kLwAttnWidth = kLwHq * kLwHd;
constexpr std::uint32_t kLwKvWidth = kLwHkv * kLwHd;
constexpr std::uint32_t kLwKStride = kLwHd + 8U;
constexpr std::uint32_t kLwVtStride = kLwKeys + 8U;
constexpr float kLwQScale = 0.125F;

static_assert(kLwHq % kLwHkv == 0U, "GQA must be integral");
static_assert(kLwGqa % kLwHeadsB == 0U, "head pair must divide GQA");
static_assert(kLwSTiles == 4U, "four waves cover four S tiles");

__launch_bounds__(128, 4) __global__ void Lfm2WmmaPrefillKernel64(
    const float* __restrict__ q, const __half* __restrict__ k_layer,
    const __half* __restrict__ v_layer, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch, std::uint32_t max_ctx) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t query_start = blockIdx.x * kLwQueryRows;
  const std::uint32_t head_pair = blockIdx.y;
  const std::uint32_t kv_head = head_pair / (kLwGqa / kLwHeadsB);
  const std::uint32_t first_q_head =
      kv_head * kLwGqa + (head_pair % (kLwGqa / kLwHeadsB)) * kLwHeadsB;
  const __half* k_plane = k_layer + kv_head * kLwHd;
  const __half* v_plane = v_layer + kv_head * kLwHd;
  const std::uint32_t s_tile = wave;
  const std::uint32_t s_rb = s_tile;
  const std::uint32_t rb_off = (s_rb / kLwHeadsB) * 16U;
  const std::uint32_t rb_head = first_q_head + (s_rb % kLwHeadsB);

  __shared__ __half kv_lds[kLwHd * kLwVtStride];
  __shared__ float s_lds[kLwSTiles][16][17];
  __shared__ __half p_lds[kLwRows][kLwKeys + 8];
  __shared__ float row_max[kLwRows];
  __shared__ float row_sum[kLwRows];
  __shared__ float row_scale[kLwRows];

  v16h q_frag[kLwKSteps];
  {
    const std::uint32_t row_local = rb_off + sub;
    const std::uint32_t local_query = query_start + row_local;
    const bool live = local_query < batch;
    const float* q_row = q + static_cast<std::size_t>(local_query) *
                                   kLwAttnWidth +
                         static_cast<std::size_t>(rb_head) * kLwHd;
    for (std::uint32_t ks = 0; ks < kLwKSteps; ++ks) {
      const float* qp = q_row + ks * 16U;
      v16h frag;
      for (std::uint32_t v = 0; v < 4; ++v) {
        float x0 = 0.0F, x1 = 0.0F, x2 = 0.0F, x3 = 0.0F;
        if (live) {
          x0 = qp[v * 4 + 0];
          x1 = qp[v * 4 + 1];
          x2 = qp[v * 4 + 2];
          x3 = qp[v * 4 + 3];
        }
        frag[(v * 4) + 0] = static_cast<_Float16>(x0 * kLwQScale);
        frag[(v * 4) + 1] = static_cast<_Float16>(x1 * kLwQScale);
        frag[(v * 4) + 2] = static_cast<_Float16>(x2 * kLwQScale);
        frag[(v * 4) + 3] = static_cast<_Float16>(x3 * kLwQScale);
      }
      q_frag[ks] = frag;
    }
  }

  v8f o_acc[kLwRowBlocks] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + batch;
  const std::uint32_t max_visible =
      context_end < start_pos + query_start + kLwQueryRows
          ? context_end
          : start_pos + query_start + kLwQueryRows;

  const std::uint32_t v_key = lane % kLwKeys;
  const std::uint32_t v_slice = (tid / kLwKeys) * 8U;
  const auto load_v = [&](std::uint32_t key_start, uint4* dst) {
    const std::uint32_t key_position = key_start + v_key;
    const bool live = key_position < context_end;
    const __half* src = v_plane +
                        static_cast<std::size_t>(key_position) * kLwKvWidth +
                        v_slice;
    *dst = live ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0U, 0U, 0U, 0U);
  };
  const auto load_k = [&](std::uint32_t key_start, uint4* dst) {
    const std::uint32_t idx = tid;
    const std::uint32_t key_position = key_start + (idx / (kLwHd / 8U));
    const std::uint32_t d8 = (idx % (kLwHd / 8U)) * 8U;
    const bool live = key_position < context_end;
    const __half* src = k_plane +
                        static_cast<std::size_t>(key_position) * kLwKvWidth +
                        d8;
    *dst = live ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0U, 0U, 0U, 0U);
  };

  uint4 k_cur;
  uint4 v_cur;
  uint4 k_pre = make_uint4(0U, 0U, 0U, 0U);
  uint4 v_pre = make_uint4(0U, 0U, 0U, 0U);
  load_k(0U, &k_cur);
  load_v(0U, &v_cur);

  for (std::uint32_t key_start = 0U; key_start < max_visible;
       key_start += kLwKeys) {
    __syncthreads();
    {
      const std::uint32_t idx = tid;
      const std::uint32_t key_row = idx / (kLwHd / 8U);
      const std::uint32_t d8 = (idx % (kLwHd / 8U)) * 8U;
      *reinterpret_cast<uint4*>(&kv_lds[key_row * kLwKStride + d8]) = k_cur;
    }
    __syncthreads();

    const std::uint32_t next_start = key_start + kLwKeys;
    if (next_start < max_visible) {
      load_k(next_start, &k_pre);
      load_v(next_start, &v_pre);
    }

    v8f s_acc = {};
    for (std::uint32_t ks = 0; ks < kLwKSteps; ++ks) {
      const v16h k_frag = Lfm2LoadFrag(&kv_lds[sub * kLwKStride + ks * 16U]);
      s_acc = Lfm2Wmma(q_frag[ks], k_frag, s_acc);
    }
    for (std::uint32_t i = 0; i < 8; ++i) {
      s_lds[s_tile][(2U * i) + half_id][sub] = s_acc[i];
    }
    __syncthreads();

    {
      const std::uint32_t rg = tid / 2U;
      const std::uint32_t seg = tid % 2U;
      const std::uint32_t rb = rg / 16U;
      const std::uint32_t row = rg % 16U;
      const std::uint32_t local_query =
          query_start + (rb / kLwHeadsB) * 16U + row;
      const std::uint32_t absolute_query = start_pos + local_query;
      float part_max = -INFINITY;
      float vals[8];
      for (std::uint32_t m = 0; m < 8; ++m) {
        const std::uint32_t col = seg * 8U + m;
        const std::uint32_t key_position = key_start + col;
        const bool valid = local_query < batch &&
                           key_position <= absolute_query &&
                           key_position < context_end;
        const float s_sum = s_lds[rb][row][col];
        vals[m] = valid ? s_sum : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
      part_max = fmaxf(part_max, __shfl_xor(part_max, 1));
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      for (std::uint32_t m = 0; m < 8; ++m) {
        const float w =
            isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][seg * 8U + m] = static_cast<__half>(w);
      }
      part_sum += __shfl_xor(part_sum, 1);
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0U) {
        row_scale[rg] = prior_scale;
      }
    }
    __syncthreads();

    for (std::uint32_t rb = 0; rb < kLwRowBlocks; ++rb) {
      for (std::uint32_t i = 0; i < 8; ++i) {
        o_acc[rb][i] *= row_scale[(rb * 16U) + (2U * i) + half_id];
      }
    }

    {
      const __half* packed = reinterpret_cast<const __half*>(&v_cur);
      for (std::uint32_t i = 0; i < 8; ++i) {
        kv_lds[(v_slice + i) * kLwVtStride + v_key] = packed[i];
      }
      __syncthreads();
    }

    for (std::uint32_t rb = 0; rb < kLwRowBlocks; ++rb) {
      const std::uint32_t dim_tile = wave;
      const v16h v_frag =
          Lfm2LoadFrag(&kv_lds[(dim_tile * 16U + sub) * kLwVtStride]);
      const v16h p_frag = Lfm2LoadFrag(&p_lds[(rb * 16U) + sub][0]);
      o_acc[rb] = Lfm2Wmma(p_frag, v_frag, o_acc[rb]);
    }

    k_cur = k_pre;
    v_cur = v_pre;
  }
  if ((tid & 1U) == 0U) {
    row_max[tid / 2U] = running_max;
    row_sum[tid / 2U] = running_sum;
  }
  __syncthreads();

  for (std::uint32_t rb = 0; rb < kLwRowBlocks; ++rb) {
    const std::uint32_t query_head = first_q_head + (rb % kLwHeadsB);
    const std::uint32_t row_offset = (rb / kLwHeadsB) * 16U;
    const std::uint32_t dim_tile = wave;
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t row = (2U * i) + half_id;
      const std::uint32_t local_query = query_start + row_offset + row;
      if (local_query >= batch) {
        continue;
      }
      const float denominator = row_sum[(rb * 16U) + row];
      const std::size_t offset =
          static_cast<std::size_t>(local_query) * kLwAttnWidth +
          static_cast<std::size_t>(query_head) * kLwHd +
          (dim_tile * 16U) + sub;
      const float value =
          (denominator > 0.0F) ? (o_acc[rb][i] / denominator) : 0.0F;
      out[offset] = value;
    }
  }
}

}  // namespace

Lfm2LaunchStatus LaunchLfm2WmmaAttention64(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t max_ctx, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr) {
    return {false, "lfm2 wmma attention refused: null pointer"};
  }
  if (batch == 0 || start_pos >= max_ctx || batch > max_ctx - start_pos) {
    return {false, "lfm2 wmma attention refused: range"};
  }
  const std::size_t plane_elems =
      static_cast<std::size_t>(max_ctx) * kLwHkv * kLwHd;
  const auto* k_base = reinterpret_cast<const __half*>(k_cache) +
                       static_cast<std::size_t>(layer) * plane_elems;
  const auto* v_base = reinterpret_cast<const __half*>(v_cache) +
                       static_cast<std::size_t>(layer) * plane_elems;
  const std::uint32_t grid_x = (batch + kLwQueryRows - 1U) / kLwQueryRows;
  const dim3 grid(grid_x, kLwHkv * (kLwGqa / kLwHeadsB));
  Lfm2WmmaPrefillKernel64<<<grid, 128, 0, stream>>>(q, k_base, v_base, out,
                                                   start_pos, batch, max_ctx);
  if (hipGetLastError() != hipSuccess) {
    return {false, "lfm2 wmma attention launch failed"};
  }
  return {true, nullptr};
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
