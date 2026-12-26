// Inkling 2 Loop prefill attention: one workgroup per (query tile, kv head).
// Flash-style online softmax over descending position tiles; the GQA group's
// query heads share each K/V tile from shared memory. Numerics copy
// Inkling2DecodeAttentionKernel exactly: q.k scaled by host rsqrt(head_dim),
// relative term <bias[b], r> - sink with RelTable's bias indexing, zero-logit
// sink in the denominator only. tuning knobs: kPrefillBr / kPrefillBc.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/core/hip/hip_utils.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kPrefillBr = 16;
constexpr std::uint32_t kPrefillBc = 32;
constexpr std::uint32_t kPrefillThreads = 256;
// Per-lane head-dim chunking supports head_dim <= 32 * kPrefillMaxChunks.
constexpr std::uint32_t kPrefillMaxChunks = 8;
// Warp-cooperative relative dot supports rel_dims <= 32.
constexpr std::uint32_t kPrefillMaxRelDims = 32;
constexpr float kPrefillNegInf = -3.402823466e+38F;

void PrefillCheckLaunch(const char* name) {
  HIP_CHECK(hipGetLastError());
  (void)name;
}

// One workgroup serves query tile qb (kPrefillBr tokens) against kv head kh.
// Shared layout (floats): K [Bc][head_dim], V [Bc][head_dim],
// R [rows][rel_dims], S [rows] sinks, M [rows] maxima, L [rows] denominators,
// ACC [rows][head_dim] numerators; rows = kPrefillBr * group.
__global__ void Inkling2PrefillAttentionKernel(
    const float* q, const float* k_base, const float* v_base, const float* r,
    const float* bias, const float* sinks, float* out, std::uint32_t heads,
    std::uint32_t group, std::uint32_t head_dim, std::uint32_t rel_dims,
    std::uint32_t extent, std::uint32_t T, std::uint32_t pos0,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t kh = blockIdx.y;
  const std::uint32_t t0 = blockIdx.x * kPrefillBr;
  const std::uint32_t rows = kPrefillBr * group;

  extern __shared__ float s_mem[];
  const std::uint32_t tile_elems = kPrefillBc * head_dim;
  float* s_k = s_mem;
  float* s_v = s_mem + tile_elems;
  float* s_r = s_mem + 2 * tile_elems;
  float* s_s = s_r + rows * rel_dims;
  float* s_m = s_s + rows;
  float* s_l = s_m + rows;
  float* s_acc = s_l + rows;

  // This tile's position span: positions only grow with t, so the union over
  // the tile's rows runs from the first row's window start to the last live
  // row's position.
  const std::uint32_t t_last = t0 + kPrefillBr < T ? t0 + kPrefillBr - 1 : T - 1;
  const std::uint32_t p_first = pos0 + t0;
  const std::uint32_t p_last = pos0 + t_last;
  const std::uint32_t p_hi = p_last;
  const std::uint32_t p_lo =
      window != 0
          ? (p_first + 1 > window ? p_first + 1 - window : 0)
          : 0;

  // Stage the R tile, the sinks, and zero the running state once per
  // workgroup.
  for (std::uint32_t i = tid; i < rows * rel_dims; i += kPrefillThreads) {
    const std::uint32_t rr = i / rel_dims;
    const std::uint32_t lt = rr / group;
    const std::uint32_t g = rr % group;
    const std::uint32_t t = t0 + lt;
    float v = 0.0F;
    if (t < T) {
      v = r[(static_cast<std::size_t>(t) * heads + kh * group + g) *
                rel_dims +
            i % rel_dims];
    }
    s_r[i] = v;
  }
  if (tid < rows) {
    const std::uint32_t lt = tid / group;
    const std::uint32_t g = tid % group;
    const std::uint32_t t = t0 + lt;
    s_s[tid] =
        t < T ? sinks[static_cast<std::size_t>(t) * heads + kh * group + g]
              : 0.0F;
    s_m[tid] = kPrefillNegInf;
    s_l[tid] = 0.0F;
  }
  for (std::uint32_t i = tid; i < rows * head_dim; i += kPrefillThreads) {
    s_acc[i] = 0.0F;
  }
  __syncthreads();

  // Position tiles, highest first (cells ascending within a tile, matching
  // the decode kernel's serial order).
  const std::uint32_t s_hi = p_hi / kPrefillBc;
  const std::uint32_t s_lo = p_lo / kPrefillBc;
  for (std::uint32_t s = s_hi + 1; s > s_lo;) {
    --s;
    const std::uint32_t tile_top = s * kPrefillBc + kPrefillBc - 1;
    const std::uint32_t p_top = tile_top < p_hi ? tile_top : p_hi;
    const std::uint32_t tile_lo = s * kPrefillBc;
    // Cooperative K/V tile load: tile row j holds position p_top - j. Rows
    // past the tile's live range (j > p_top - tile_lo, i.e. the early tiles
    // near position 0) hold no position: stage zeros, which the row loop
    // already ignores via its identical in_tile/active guards. Without this
    // guard p_top - j underflows and reads out of bounds.
    for (std::uint32_t i = tid; i < tile_elems; i += kPrefillThreads) {
      const std::uint32_t j = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float kv = 0.0F;
      float vv = 0.0F;
      if (j <= p_top - tile_lo) {
        const std::uint32_t pos = p_top - j;
        const std::uint32_t row = ring != 0 ? pos % plane_rows : pos;
        const std::size_t idx =
            (static_cast<std::size_t>(kh) * plane_rows + row) * head_dim + d;
        kv = k_base[idx];
        vv = v_base[idx];
      }
      s_k[i] = kv;
      s_v[i] = vv;
    }
    __syncthreads();

    // Rows striped over warps; each warp serves its rows serially.
    for (std::uint32_t ri = warp; ri < rows; ri += kPrefillThreads / 32U) {
      const std::uint32_t lt = ri / group;
      const std::uint32_t g = ri % group;
      const std::uint32_t t = t0 + lt;
      const bool live = t < T;
      const std::uint32_t h = kh * group + g;
      const std::uint32_t p = pos0 + t;
      const std::uint32_t n =
          window != 0 ? (p + 1 < window ? p + 1 : window) : p + 1;
      float qq[kPrefillMaxChunks];
      float acc[kPrefillMaxChunks];
      std::uint32_t nk = 0;
      for (std::uint32_t k = 0; k < kPrefillMaxChunks; ++k) {
        if (lane + 32U * k < head_dim) {
          nk = k + 1;
        }
        qq[k] = 0.0F;
        acc[k] = 0.0F;
      }
      float m = s_m[ri];
      float lsum = s_l[ri];
      if (live) {
        const std::size_t qb =
            (static_cast<std::size_t>(t) * heads + h) * head_dim;
        for (std::uint32_t k = 0; k < nk; ++k) {
          qq[k] = q[qb + lane + 32U * k];
        }
        for (std::uint32_t k = 0; k < nk; ++k) {
          acc[k] = s_acc[static_cast<std::size_t>(ri) * head_dim + lane +
                         32U * k];
        }
      }
      float tile_max = kPrefillNegInf;
      float my_score = kPrefillNegInf;
      if (live) {
        for (std::uint32_t j = 0; j < kPrefillBc; ++j) {
          const bool in_tile = j <= p_top - tile_lo;
          const std::uint32_t pos = in_tile ? p_top - j : 0;
          const bool active =
              in_tile && pos <= p && (p - pos) < n;
          float dot = 0.0F;
          if (active) {
            for (std::uint32_t k = 0; k < nk; ++k) {
              dot += qq[k] * s_k[j * head_dim + lane + 32U * k];
            }
          }
          for (std::uint32_t off = 16U; off > 0U; off >>= 1U) {
            dot += __shfl_down(dot, off, 32U);
          }
          dot = __shfl(dot, 0, 32U);
          // Warp-cooperative relative term, same indexing as RelTable:
          // column bucket at bias[bucket * rel_dims + d].
          float rel = 0.0F;
          if (active) {
            const std::uint32_t cell = p - pos;
            const std::uint32_t bucket = cell < extent ? cell : extent;
            if (bucket < extent) {
              float bv = 0.0F;
              if (lane < rel_dims) {
                bv = bias[static_cast<std::size_t>(bucket) * rel_dims +
                          lane] *
                     s_r[static_cast<std::size_t>(ri) * rel_dims + lane];
              }
              for (std::uint32_t off = 16U; off > 0U; off >>= 1U) {
                bv += __shfl_down(bv, off, 32U);
              }
              rel = __shfl(bv, 0, 32U);
            }
          }
          float score = kPrefillNegInf;
          if (active) {
            score = dot * inv_scale + rel - s_s[ri];
          }
          if (j == lane) {
            my_score = score;
          }
          tile_max = tile_max > score ? tile_max : score;
        }
      }
      // Empty (row, tile) pairs leave the state untouched: without this,
      // alpha = exp(-inf - -inf) poisons the row with NaN.
      if (live && !(tile_max == kPrefillNegInf && m == kPrefillNegInf)) {
        const float new_m = m > tile_max ? m : tile_max;
        const float alpha = expf(m - new_m);
        lsum *= alpha;
        for (std::uint32_t k = 0; k < nk; ++k) {
          acc[k] *= alpha;
        }
        // Each lane owns tile cell j == lane: one exp per lane, then share.
        const std::uint32_t pos_l = p_top - lane;
        const bool active_l = lane <= p_top - tile_lo && pos_l <= p &&
                              (p - pos_l) < n;
        float w_l = 0.0F;
        if (active_l) {
          w_l = expf(my_score - new_m);
        }
        float w_sum = w_l;
        for (std::uint32_t off = 16U; off > 0U; off >>= 1U) {
          w_sum += __shfl_down(w_sum, off, 32U);
        }
        lsum += __shfl(w_sum, 0, 32U);
        for (std::uint32_t j = 0; j < kPrefillBc; ++j) {
          const float w = __shfl(w_l, j, 32U);
          for (std::uint32_t k = 0; k < nk; ++k) {
            acc[k] += w * s_v[j * head_dim + lane + 32U * k];
          }
        }
        m = new_m;
      }
      if (live) {
        s_m[ri] = m;
        s_l[ri] = lsum;
        for (std::uint32_t k = 0; k < nk; ++k) {
          s_acc[static_cast<std::size_t>(ri) * head_dim + lane + 32U * k] =
              acc[k];
        }
      }
    }
    __syncthreads();
  }

  // Normalize: the sink is the zero logit, exactly as the decode kernel.
  for (std::uint32_t ri = warp; ri < rows; ri += kPrefillThreads / 32U) {
    const std::uint32_t lt = ri / group;
    const std::uint32_t g = ri % group;
    const std::uint32_t t = t0 + lt;
    if (t >= T) {
      continue;
    }
    const std::uint32_t h = kh * group + g;
    const float denom = s_l[ri] + expf(-s_m[ri]);
    float* dst =
        out + (static_cast<std::size_t>(t) * heads + h) * head_dim;
    for (std::uint32_t k = 0; k < kPrefillMaxChunks; ++k) {
      const std::uint32_t d = lane + 32U * k;
      if (d < head_dim) {
        dst[d] =
            s_acc[static_cast<std::size_t>(ri) * head_dim + d] / denom;
      }
    }
  }
}

}  // namespace

void LaunchInkling2PrefillAttention(
    const float* q, const float* k_base, const float* v_base, const float* r,
    const float* bias, const float* sinks, float* out, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rel_dims,
    std::uint32_t extent, std::uint32_t T, std::uint32_t pos0,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    hipStream_t stream) {
  if (T == 0) {
    return;
  }
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0) {
    throw std::runtime_error("inkling2 prefill: heads must be a nonzero "
                             "multiple of kv_heads");
  }
  if (head_dim == 0 || head_dim > 32 * kPrefillMaxChunks) {
    throw std::runtime_error("inkling2 prefill: head_dim out of range");
  }
  if (rel_dims == 0 || rel_dims > kPrefillMaxRelDims) {
    throw std::runtime_error("inkling2 prefill: rel_dims out of range");
  }
  if (plane_rows == 0) {
    throw std::runtime_error("inkling2 prefill: plane_rows is zero");
  }
  // REVIEW #2 (MEDIUM): reject a chunk the plane cannot hold. ring==0 needs
  // every key position (pos0+T-1) on the plane; ring!=0 needs the whole
  // chunk plus the window its early queries still attend.
  if (ring == 0) {
    if (static_cast<std::uint64_t>(plane_rows) <
        static_cast<std::uint64_t>(pos0) + T) {
      throw std::runtime_error("inkling2 prefill: full plane holds "
                               "plane_rows rows, cannot serve pos0+T");
    }
  } else if (static_cast<std::uint64_t>(plane_rows) <
             static_cast<std::uint64_t>(window) + T) {
    throw std::runtime_error("inkling2 prefill: ring plane holds plane_rows "
                             "rows, smaller than window+T");
  }
  const std::uint32_t group = heads / kv_heads;
  const std::uint32_t rows = kPrefillBr * group;
  // The scale matches the decode kernel bit-for-bit: 1/sqrt(head_dim).
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  const std::size_t shared =
      (static_cast<std::size_t>(2) * kPrefillBc * head_dim +
       static_cast<std::size_t>(rows) * rel_dims + rows + rows + rows +
       static_cast<std::size_t>(rows) * head_dim) *
      sizeof(float);
  const dim3 grid((T + kPrefillBr - 1) / kPrefillBr, kv_heads);
  const dim3 block(kPrefillThreads);
  Inkling2PrefillAttentionKernel<<<grid, block, shared, stream>>>(
      q, k_base, v_base, r, bias, sinks, out, heads, group, head_dim,
      rel_dims, extent, T, pos0, plane_rows, ring, window, inv_scale);
  PrefillCheckLaunch("Inkling2PrefillAttentionKernel");
}

namespace {

// F16 KvWrite: same head-major planes as the F32 kernel, rounded on write.
__global__ void Inkling2KvWriteF16Kernel(const float* k, const float* v,
                                         __half* k_base, __half* v_base,
                                         std::uint32_t head_dim,
                                         std::uint32_t rows,
                                         std::uint32_t row) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) {
    return;
  }
  const std::size_t offset =
      (static_cast<std::size_t>(head) * rows + row) * head_dim + d;
  k_base[offset] = __float2half(k[head * head_dim + d]);
  v_base[offset] = __float2half(v[head * head_dim + d]);
}

// F16 decode: the decode contract over __half planes. Score and softmax
// copy the F32 decode kernel exactly (host 1/sqrt(head_dim), table holds
// <bias, r> - sink, zero-logit sink in the denominator); K/V rows are
// converted to F32 on load.
__global__ void Inkling2DecodeAttentionF16Kernel(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, float inv_scale) {
  __shared__ float s_max[kPrefillThreads];
  __shared__ float s_sum[kPrefillThreads];
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t group = heads / kv_heads;
  const std::uint32_t kv_head = head / group;
  const float* qh = q + static_cast<std::size_t>(head) * head_dim;
  float* score_row = scores + static_cast<std::size_t>(head) * scores_stride;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };
  auto bucket = [&](std::uint32_t cell) -> std::uint32_t {
    return cell < extent ? cell : extent;
  };

  float thread_max = -3.402823466e+38F;
  for (std::uint32_t cell = tid; cell < n_cells; cell += kPrefillThreads) {
    const __half* kr = k_base + (kv_head_base + cache_row(cell)) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t d = 0; d < head_dim; ++d) {
      acc += qh[d] * __half2float(kr[d]);
    }
    const float score = acc * inv_scale + table[bucket(cell) * heads + head];
    score_row[cell] = score;
    thread_max = fmaxf(thread_max, score);
  }
  s_max[tid] = thread_max;
  s_sum[tid] = 0.0F;
  __syncthreads();
  for (std::uint32_t stride = kPrefillThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
    }
    __syncthreads();
  }
  const float max_score = s_max[0];
  float thread_sum = 0.0F;
  for (std::uint32_t cell = tid; cell < n_cells; cell += kPrefillThreads) {
    thread_sum += expf(score_row[cell] - max_score);
  }
  if (tid == 0) {
    thread_sum += expf(-max_score);
  }
  s_sum[tid] = thread_sum;
  __syncthreads();
  for (std::uint32_t stride = kPrefillThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float denom = s_sum[0];

  float* dst = out + static_cast<std::size_t>(head) * head_dim;
  if (tid >= head_dim) {
    return;
  }
  const std::uint32_t d = tid;
  const __half* vr = v_base + kv_head_base * head_dim + d;
  float acc = 0.0F;
  for (std::uint32_t cell = 0; cell < n_cells; ++cell) {
    const float weight = expf(score_row[cell] - max_score) / denom;
    acc += weight * __half2float(vr[cache_row(cell) * head_dim]);
  }
  dst[d] = acc;
}

}  // namespace

void LaunchInkling2KvWriteF16(
    const float* k, const float* v, __half* k_base, __half* v_base,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rows,
    std::uint32_t row, hipStream_t stream) {
  Inkling2KvWriteF16Kernel<<<kv_heads, head_dim, 0, stream>>>(
      k, v, k_base, v_base, head_dim, rows, row);
  PrefillCheckLaunch("Inkling2KvWriteF16Kernel");
}

// R-row (1..8) F16 KV write for the separate LaunchInkling2KvWriteF16 path
// (the RelNormKv rows kernel already writes KV in its fused form). Grid (kv_heads, rows); block (head, r) is
// the single-row kernel's body on row r's k/v rows, writing the shared
// planes at plane row pos0 + r (ring: (pos0 + r) % plane_rows), so every
// written half is bit-identical by construction.
__global__ void Inkling2KvWriteF16KernelRows(
    const float* k, std::uint32_t k_stride, const float* v,
    std::uint32_t v_stride, __half* k_base, __half* v_base,
    std::uint32_t head_dim, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos0) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) {
    return;
  }
  const std::uint32_t plane_row =
      ring != 0 ? (pos0 + r) % plane_rows : pos0 + r;
  const std::size_t offset =
      (static_cast<std::size_t>(head) * plane_rows + plane_row) * head_dim +
      d;
  const float* kr = k + static_cast<std::size_t>(r) * k_stride;
  const float* vr = v + static_cast<std::size_t>(r) * v_stride;
  k_base[offset] = __float2half(kr[head * head_dim + d]);
  v_base[offset] = __float2half(vr[head * head_dim + d]);
}

void LaunchInkling2KvWriteF16Rows(
    const float* k, std::uint32_t k_stride, const float* v,
    std::uint32_t v_stride, __half* k_base, __half* v_base,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos0, std::uint32_t rows,
    hipStream_t stream) {
  if (rows < 1 || rows > 8 || k == nullptr || v == nullptr ||
      k_base == nullptr || v_base == nullptr || kv_heads == 0 ||
      head_dim == 0 || plane_rows == 0) {
    throw std::runtime_error(
        "inkling2 kv write f16 rows: rows outside 1..8 or bad argument");
  }
  const dim3 grid(kv_heads, rows, 1);
  Inkling2KvWriteF16KernelRows<<<grid, head_dim, 0, stream>>>(
      k, k_stride, v, v_stride, k_base, v_base, head_dim, plane_rows, ring,
      pos0);
  PrefillCheckLaunch("Inkling2KvWriteF16KernelRows");
}

void LaunchInkling2DecodeAttentionF16(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, hipStream_t stream) {
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0) {
    throw std::runtime_error("inkling2 decode f16: heads must be a nonzero "
                             "multiple of kv_heads");
  }
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  Inkling2DecodeAttentionF16Kernel<<<heads, kPrefillThreads, 0, stream>>>(
      q, k_base, v_base, table, scores, scores_stride, out, heads, kv_heads,
      head_dim, n_cells, plane_rows, ring, pos, extent, inv_scale);
  PrefillCheckLaunch("Inkling2DecodeAttentionF16Kernel");
}

namespace {

// Matrix-core prefill fork. One block per KV head; the block's 64 rows are
// the flattened (group-head, batch-row) pairs, so every K/V row is read once
// per KV head instead of once per query head. The WMMA fragment contract
// copies the qwen matrix-core kernel: A holds row L%16 and 16 contiguous k,
// B is fed a transposed tile, C element i is row 2i + L/16, column L%16.
// Three Inkling changes: the sink is folded into the denominator as
// exp(sink - m) over raw logits; the relative term applies only to band
// cells (distance < extent); K/V addressing is head-major with ring wrap.
using inkling2_wmma_v16h =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using inkling2_wmma_v8f =
    __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ inkling2_wmma_v8f Inkling2Wmma(
    inkling2_wmma_v16h a, inkling2_wmma_v16h b, inkling2_wmma_v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ inkling2_wmma_v16h Inkling2LoadFrag(
    const __half* p) {
  union {
    inkling2_wmma_v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

constexpr std::uint32_t kWmmaHq = 24;
constexpr std::uint32_t kWmmaHkv = 8;
constexpr std::uint32_t kWmmaGqa = kWmmaHq / kWmmaHkv;
constexpr std::uint32_t kWmmaHeadDim = 128;
constexpr std::uint32_t kWmmaAttnWidth = kWmmaHq * kWmmaHeadDim;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRowBlocks = 4;
constexpr std::uint32_t kWmmaRows = kWmmaRowBlocks * 16;
constexpr std::uint32_t kWmmaKeyBlocks = 1;
constexpr std::uint32_t kWmmaSTiles = kWmmaRowBlocks * kWmmaKeyBlocks;
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;
constexpr std::uint32_t kWmmaKStepsPerWave = kWmmaKSteps / (8 / kWmmaSTiles);
constexpr std::uint32_t kWmmaSoftmaxLanes = 256 / kWmmaRows;
constexpr std::uint32_t kWmmaPerLane = kWmmaKeys / kWmmaSoftmaxLanes;
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;
constexpr std::uint32_t kWmmaVtStride = kWmmaKeys + 8;
constexpr std::uint32_t kWmmaKvLdsHalves = kWmmaHeadDim * kWmmaVtStride;
static_assert(kWmmaSTiles == 4, "eight waves cover four S tiles in halves");
static_assert(kWmmaKStepsPerWave == 4, "Q fits in registers");

// PV edge grouping: the visible-key code of one row in a 16-key tile
// starting at first_key. 0 = clean (all 16 keys visible, or dead: keeps the
// normal WMMA result, which dead rows never read); 1 = keep the accumulator
// (no visible keys in this tile); 2..16 = causal edge with visible count
// c = code - 1 (this group's WMMA zeroes V tail [c, 16)); 17..31 =
// window-start edge with head mask m = code - 16 (zeroes V head [0, m)).
// A row cannot need both masks: m > 0 implies lo > first_key, and then
// p - lo + 1 >= 16 (window 1024, or lo == 0), so the tail is fully visible.
__device__ __forceinline__ std::uint32_t Inkling2EdgeGroupCode(
    std::uint32_t hig, std::uint32_t p, std::uint32_t wb,
    std::uint32_t first_key, std::uint32_t context_end) {
  if (hig >= kWmmaGqa) {
    return 0;
  }
  const std::uint32_t lo = first_key > wb ? first_key : wb;
  std::uint32_t hi = first_key + kWmmaKeys - 1;
  if (hi > p) {
    hi = p;
  }
  if (hi >= context_end) {
    hi = context_end - 1;
  }
  if (hi < lo) {
    return 1;
  }
  const std::uint32_t c = hi - lo + 1;
  if (c >= kWmmaKeys) {
    return 0;
  }
  if (lo > first_key) {
    return 16 + (lo - first_key);
  }
  return c + 1;
}

// One resident block (not two): 128 rows need ~190 VGPRs/thread, which two
// blocks cannot fit; one block still covers the machine (48 row-tiles x 8).
template <bool kBoundLoop, int kProbe, int kBand, int kEdge = 0>
__launch_bounds__(256, 1) __global__ void Inkling2WmmaPrefillKernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const __half* __restrict__ bias_f16,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  // Flattened row: (group-head * batch_size + batch row). Row tiles cover
  // large T; blocks past the group are fully dead.
  const std::uint32_t row_base = blockIdx.x * kWmmaRows;
  if (row_base >= kWmmaGqa * batch_size) {
    return;
  }

  __shared__ __half kv_lds[kWmmaKvLdsHalves];
  // Two S halves: the eight waves cover four S tiles in dim halves.
  __shared__ float s_lds[2][kWmmaSTiles][16][17];
  __shared__ __half p_lds[kWmmaRows][kWmmaKeys + 8];
  __shared__ float row_max[kWmmaRows];
  __shared__ float row_sum[kWmmaRows];
  __shared__ float row_scale[kWmmaRows];
  __shared__ float r_lds[kWmmaRows][16];
  // band on the matrix units: wave-private G staging (16 rows x 32 cells,
  // stride 33). Only the s_kh == 0 waves (0..3) write it; kBand == 0
  // instantiations never touch it.
  __shared__ float g_lds[8][16][33];
  // Per-row decomposition, computed once per block: hot tile loops must not
  // divide (a div/mod per (row, key) cost ~10x the budget at 32K context).
  __shared__ std::uint32_t w_row_hig[kWmmaRows];
  __shared__ std::uint32_t w_row_t[kWmmaRows];
  __shared__ std::uint32_t w_row_p[kWmmaRows];
  __shared__ std::uint32_t w_row_wb[kWmmaRows];
  // Ring phys rows for the current and next key tile (16 mods per tile,
  // not one per thread per load).
  __shared__ std::uint32_t w_phys[2][16];

  const std::uint32_t s_tile = wave % kWmmaSTiles;
  const std::uint32_t s_kh = wave / kWmmaSTiles;
  const std::uint32_t s_rb = s_tile % kWmmaRowBlocks;

  inkling2_wmma_v16h q_frag[kWmmaKStepsPerWave];
  {
    const std::uint32_t row_inblock = s_rb * 16 + sub;
    const std::uint32_t gr = row_base + row_inblock;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const bool live = hig < kWmmaGqa;
    const float* q_row = q;
    if (live) {
      q_row += static_cast<std::size_t>(t) * kWmmaAttnWidth +
               static_cast<std::size_t>(kv_head * kWmmaGqa + hig) *
                   kWmmaHeadDim;
    }
    // 1/sqrt(128) as an f16-exact Q factor (0.0625) times an fp32 score
    // factor (sqrt(2)): the same product the decode kernel scales by.
    constexpr float kQScale16 = 0.0625F;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kWmmaKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kWmmaKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * kQScale16);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * kQScale16);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * kQScale16);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * kQScale16);
      }
    }
  }

  // Stage this block's r rows once; every key tile reuses them.
  for (std::uint32_t i = tid; i < kWmmaRows * 16; i += 256) {
    const std::uint32_t rr = i / 16;
    const std::uint32_t d = i % 16;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float v = 0.0F;
    if (hig < kWmmaGqa) {
      const std::uint32_t h = kv_head * kWmmaGqa + hig;
      v = r[(static_cast<std::size_t>(t) * kWmmaHq + h) * 16 + d];
    }
    r_lds[rr][d] = v;
  }

  // One div/mod per row per block; the sweep below only does LDS lookups.
  for (std::uint32_t rr = tid; rr < kWmmaRows; rr += 256) {
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t p = start_pos + t;
    w_row_hig[rr] = hig;
    w_row_t[rr] = t;
    w_row_p[rr] = p;
    w_row_wb[rr] = (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
  }

  inkling2_wmma_v8f o_acc[kWmmaRowBlocks] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + batch_size;
  // This block's earliest/latest live rows bound the key sweep.
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head =
      (row_base + kWmmaRows - 1) / batch_size;
  const std::uint32_t t_min =
      (last_head != first_head) ? 0 : (row_base % batch_size);
  const std::uint32_t t_max = (last_head != first_head)
                                  ? batch_size - 1
                                  : ((row_base + kWmmaRows - 1) % batch_size);
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  // stop the key sweep at the block's latest visible key. A step whose
  // keys are all > p for every row is an exact no-op (part_max = -inf ->
  // prior_scale = 1, part_sum = 0, P = 0), so stopping early keeps every
  // output bit. Unbounded (false) keeps the old sweep for exactness checks.
  const std::uint32_t loop_end =
      kBoundLoop && p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin =
        (p_lo + 1 <= window) ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~15u;
  }
  const std::uint32_t win_lo_min =
      (window == 0 || p_lo + 1 <= window) ? 0 : p_lo + 1 - window;

  // Head-major K/V: the phys row of each key in the tile comes from the
  // shared table (filled once per tile); the loads below do no division.
  const auto load_k = [&](std::uint32_t key_start, int phys_bank,
                          uint4* dst) {
    const std::uint32_t key_row = tid / (kWmmaHeadDim / 8);
    const std::uint32_t d8 = (tid % (kWmmaHeadDim / 8)) * 8;
    const std::uint32_t key_position = key_start + key_row;
    const std::uint32_t phys = w_phys[phys_bank][key_row];
    dst[0] = (key_position < context_end)
                 ? *reinterpret_cast<const uint4*>(
                       k_planes + (static_cast<std::size_t>(kv_head) *
                                       plane_rows +
                                   phys) *
                                      kWmmaHeadDim +
                                   d8)
                 : make_uint4(0u, 0u, 0u, 0u);
  };
  // One key per lane, one 8-half slice per thread; the transpose below makes
  // the LDS writes conflict-free.
  const std::uint32_t v_key = lane % kWmmaKeys;
  const std::uint32_t v_slice = (tid / kWmmaKeys) * 8;
  const auto load_v = [&](std::uint32_t key_start, int phys_bank,
                          uint4* dst) {
    const std::uint32_t key_position = key_start + v_key;
    const std::uint32_t phys = w_phys[phys_bank][v_key];
    const auto* src = v_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     kWmmaHeadDim +
                      v_slice;
    dst[0] = (key_position < context_end)
                 ? *reinterpret_cast<const uint4*>(src)
                 : make_uint4(0u, 0u, 0u, 0u);
  };

  int phys_cur = 0;
  if (tid < kWmmaKeys) {
    w_phys[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();
  uint4 k_cur[1];
  uint4 v_cur[1];
  uint4 k_pre[1] = {make_uint4(0u, 0u, 0u, 0u)};
  uint4 v_pre[1] = {make_uint4(0u, 0u, 0u, 0u)};
  load_k(loop_begin, phys_cur, k_cur);
  load_v(loop_begin, phys_cur, v_cur);

  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += kWmmaKeys) {
    // The next tile's phys rows are filled up front (16 mods) so both the
    // staging and the prefetch loads stay division-free.
    const std::uint32_t next_start = key_start + kWmmaKeys;
    const bool has_next = next_start < loop_end;
    const int phys_nxt = phys_cur ^ 1;
    if (has_next && tid < kWmmaKeys) {
      w_phys[phys_nxt][tid] = ring != 0 ? (next_start + tid) % plane_rows
                                        : next_start + tid;
    }
    // --- stage K from the registers the previous iteration prefetched ---
    __syncthreads();
    {
      const std::uint32_t key_row = tid / (kWmmaHeadDim / 8);
      const std::uint32_t d8 = (tid % (kWmmaHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kWmmaKStride) + d8]) =
          k_cur[0];
    }
    __syncthreads();

    // --- prefetch the next key tile; everything below covers its latency ---
    if (has_next) {
      load_k(next_start, phys_nxt, k_pre);
      load_v(next_start, phys_nxt, v_pre);
      phys_cur = phys_nxt;
    }

    // --- S = Q K^T ---
    {
      inkling2_wmma_v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kWmmaKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kWmmaKStepsPerWave) + ks) * 16;
        const inkling2_wmma_v16h k_frag =
            Inkling2LoadFrag(&kv_lds[(sub * kWmmaKStride) + d0]);
        s_acc = Inkling2Wmma(q_frag[ks], k_frag, s_acc);
      }
      constexpr float kScoreScale = 1.4142135623730951F;
      // band on the matrix units: the s_kh == 0 wave of a tile whose 16
      // rows are consecutive t of one group head forms
      // G[i][c] = sum_d r[row i][d] * bias[c0 - 15 + c][d] with two
      // 16x16x16 WMMAs (A = the tile's 16 r rows as f16, B = 32 bias rows
      // as f16, out-of-extent rows read 0) into g_lds, then adds
      // G[i][i - j + 15] to the S values it stores into s_lds[0].
      // Non-consecutive tiles use today's scalar dot in the same place.
      bool tile_consec = false;
      if constexpr (kBand == 1 && kProbe != 1) {
        tile_consec = (row_base + s_rb * 16) / batch_size ==
                      (row_base + s_rb * 16 + 15) / batch_size;
        if (s_kh == 0 && tile_consec) {
          const std::uint32_t rb = s_rb;
          inkling2_wmma_v16h a_frag;
          {
            const auto* rp = reinterpret_cast<const float4*>(
                &r_lds[rb * 16 + sub][0]);
            for (std::uint32_t v = 0; v < 4; ++v) {
              const float4 f = rp[v];
              a_frag[v * 4 + 0] = static_cast<_Float16>(f.x);
              a_frag[v * 4 + 1] = static_cast<_Float16>(f.y);
              a_frag[v * 4 + 2] = static_cast<_Float16>(f.z);
              a_frag[v * 4 + 3] = static_cast<_Float16>(f.w);
            }
          }
          const std::int64_t c0 =
              static_cast<std::int64_t>(w_row_p[rb * 16]) -
              static_cast<std::int64_t>(key_start);
          inkling2_wmma_v16h b0_frag = {};
          inkling2_wmma_v16h b1_frag = {};
          {
            const std::int64_t cell0 = c0 - 15 + sub;
            if (cell0 >= 0 && cell0 < extent) {
              b0_frag = Inkling2LoadFrag(
                  bias_f16 + static_cast<std::size_t>(cell0) * 16);
            }
            const std::int64_t cell1 = c0 + 1 + sub;
            if (cell1 >= 0 && cell1 < extent) {
              b1_frag = Inkling2LoadFrag(
                  bias_f16 + static_cast<std::size_t>(cell1) * 16);
            }
          }
          inkling2_wmma_v8f g0 = {};
          inkling2_wmma_v8f g1 = {};
          g0 = Inkling2Wmma(a_frag, b0_frag, g0);
          g1 = Inkling2Wmma(a_frag, b1_frag, g1);
          for (std::uint32_t i = 0; i < 8; ++i) {
            g_lds[wave][(2 * i) + half_id][sub] = g0[i];
            g_lds[wave][(2 * i) + half_id][sub + 16] = g1[i];
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        float s = s_acc[i] * kScoreScale;
        if constexpr (kBand == 1 && kProbe != 1) {
          if (s_kh == 0) {
            const std::uint32_t rr = (2 * i) + half_id;
            const std::uint32_t row = s_rb * 16 + rr;
            const std::uint32_t p = w_row_p[row];
            const std::uint32_t key_position = key_start + sub;
            const bool valid = w_row_hig[row] < kWmmaGqa &&
                               key_position <= p &&
                               key_position < context_end &&
                               key_position >= w_row_wb[row];
            if (valid) {
              const std::uint32_t cell = p - key_position;
              if (cell < extent) {
                float b;
                if (tile_consec) {
                  const int col = static_cast<int>(rr) -
                                  static_cast<int>(sub) + 15;
                  b = g_lds[wave][rr][col];
                } else {
                  float dot = 0.0F;
                  const float* bcol =
                      bias + static_cast<std::size_t>(cell) * 16;
                  for (std::uint32_t d = 0; d < 16; ++d) {
                    dot += bcol[d] * r_lds[row][d];
                  }
                  b = dot;
                }
                s += b;
              }
            }
          }
        }
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s;
      }
    }
    __syncthreads();

    // --- online softmax over raw logits plus the band relative term ---
    {
      const std::uint32_t rg = tid / kWmmaSoftmaxLanes;
      const std::uint32_t seg = tid % kWmmaSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const bool live = w_row_hig[rg] < kWmmaGqa;
      const std::uint32_t p = w_row_p[rg];
      const std::uint32_t wbegin = w_row_wb[rg];
      float part_max = -INFINITY;
      float vals[kWmmaPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kWmmaPerLane; ++m) {
        const std::uint32_t col = (seg * kWmmaPerLane) + m;
        const std::uint32_t key_position = key_start + col;
        const bool valid = live && key_position <= p &&
                           key_position < context_end &&
                           key_position >= wbegin;
        float s = valid ? (s_lds[0][rb][row][col] + s_lds[1][rb][row][col])
                        : -INFINITY;
        // Band only: cells at distance >= extent keep plain q.k (their
        // table value is -sink only, which the folded sink covers).
        // kProbe 1 skips the band term (measurement only: outputs change).
        // kBand 1 (SUPERROC_INK_ATTN_BAND=mma) adds the band in the S phase
        // instead, so the softmax loop skips it here.
        if constexpr (kProbe != 1 && kBand != 1) {
          if (valid) {
            const std::uint32_t cell = p - key_position;
            if (cell < extent) {
              float dot = 0.0F;
              const float* bcol =
                  bias + static_cast<std::size_t>(cell) * 16;
#pragma unroll
              for (std::uint32_t d = 0; d < 16; ++d) {
                dot += bcol[d] * r_lds[rg][d];
              }
              s += dot;
            }
          }
        }
        vals[m] = s;
        part_max = fmaxf(part_max, s);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kWmmaSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kWmmaPerLane; ++m) {
        const float w =
            isfinite(vals[m]) ? expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kWmmaPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kWmmaSoftmaxLanes; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0) {
        row_scale[rg] = prior_scale;
      }
    }
    __syncthreads();

    // Rescale the accumulators before the PV phase.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
      float scale[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        o_acc[rb][i] *= scale[i];
      }
    }

    // --- stage V transposed: consecutive lanes write consecutive columns ---
    // kProbe 2 skips the whole PV phase (measurement only: outputs change).
    if constexpr (kProbe != 2) {
      {
        const auto* packed = reinterpret_cast<const __half*>(&v_cur[0]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          kv_lds[((v_slice + i) * kWmmaVtStride) + v_key] = packed[i];
        }
      }
      __syncthreads();

    // --- O += P V. Each wave owns one 16-dim tile for every row block. ---
    // kEdge 0 (default): a tile straddling a row's visible edge is
    // recomputed scalably over the visible keys only; complete tiles keep
    // the matrix-core path.
    if constexpr (kEdge == 0) {
    {
      const std::uint32_t dim_tile = wave;
      const std::uint32_t first_key = key_start;
      const bool need_fix = (first_key <= p_hi) &&
                            (first_key + kWmmaKeys - 1 >= win_lo_min);
#pragma unroll
      for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
        const inkling2_wmma_v16h v_frag =
            Inkling2LoadFrag(&kv_lds[(dim_tile * 16 + sub) * kWmmaVtStride]);
        const inkling2_wmma_v16h p_frag =
            Inkling2LoadFrag(&p_lds[(rb * 16) + sub][0]);
        inkling2_wmma_v8f next = Inkling2Wmma(p_frag, v_frag, o_acc[rb]);
        // Tiles fully inside or outside every row's visible range keep the
        // matrix-core result; only a straddling tile pays the scalar loop.
        // kProbe 3 skips the edge fix (measurement only: outputs change).
        if constexpr (kProbe != 3) {
        if (need_fix) {
          bool use_tail[8];
          bool any_tail = false;
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            const std::uint32_t gr_inblock = rb * 16 + 2 * i + half_id;
            const std::uint32_t p = w_row_p[gr_inblock];
            const std::uint32_t lo = w_row_wb[gr_inblock];
            bool straddle = false;
            if (w_row_hig[gr_inblock] < kWmmaGqa) {
              const bool fully_after =
                  first_key + kWmmaKeys - 1 < lo || first_key > p;
              const bool fully_inside =
                  first_key >= lo && first_key + kWmmaKeys - 1 <= p;
              straddle = !fully_after && !fully_inside;
            }
            use_tail[i] = straddle;
            any_tail = any_tail || straddle;
          }
          if (any_tail) {
            inkling2_wmma_v8f tail = o_acc[rb];
#pragma unroll
            for (std::uint32_t key = 0; key < kWmmaKeys; ++key) {
              const float value = static_cast<float>(v_frag[key]);
              const std::uint32_t kp = first_key + key;
              const bool in_context = kp < context_end;
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t gr_inblock = rb * 16 + 2 * i + half_id;
                bool take = false;
                if (use_tail[i] && in_context) {
                  take = kp >= w_row_wb[gr_inblock] &&
                         kp <= w_row_p[gr_inblock];
                }
                if (take) {
                  tail[i] = fmaf(__half2float(
                                     p_lds[rb * 16 + 2 * i + half_id][key]),
                                 value, tail[i]);
                }
              }
            }
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              if (use_tail[i]) {
                next[i] = tail[i];
              }
            }
          }
        }
        }  // if constexpr (kProbe != 3)
        o_acc[rb] = next;
      }
    }
    } else {
    {
      // kEdge 1 (SUPERROC_INK_ATTN_EDGE=mma): group each row block's rows
      // by visible key count in this tile (Inkling2EdgeGroupCode) and run
      // one WMMA per group with masked keys zeroed in the V fragment (P's
      // masked columns are already zero, as today). Clean rows (code 0)
      // keep the normal WMMA; code 1 keeps the accumulator; that is exactly
      // what a call ending at those rows loads. The edge pass runs in a
      // separate loop after the main loop's normal WMMA, out of the main
      // loop body, so the kernel does not spill.
      const std::uint32_t dim_tile = wave;
      const std::uint32_t first_key = key_start;
      // Per-rb flags, uniform over the block (the row data they read is
      // wave-independent): bit0 = a live row with no visible keys (code 1),
      // bit1 = a clean row (code 0), bits 2..31 = group codes present.
      // Note code 0 must vote bit 1 (not bit 0) and code 1 bit 0.
      std::uint32_t rb_flags[kWmmaRowBlocks];
      for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
        std::uint32_t f = 0;
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t gr_inblock = rb * 16 + 2 * i + half_id;
          const std::uint32_t code = Inkling2EdgeGroupCode(
              w_row_hig[gr_inblock], w_row_p[gr_inblock],
              w_row_wb[gr_inblock], first_key, context_end);
          const std::uint32_t bit = code <= 1 ? 1u - code : code;
          f |= 1u << bit;
        }
        for (std::uint32_t off = 1; off < 32; off <<= 1) {
          f |= __shfl_xor(f, off);
        }
        rb_flags[rb] = f;
      }
      // Main loop: the normal WMMA, skipped for row blocks with edge rows.
      for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
        if ((rb_flags[rb] & ~2u) == 0) {
          const inkling2_wmma_v16h v_frag = Inkling2LoadFrag(
              &kv_lds[(dim_tile * 16 + sub) * kWmmaVtStride]);
          const inkling2_wmma_v16h p_frag =
              Inkling2LoadFrag(&p_lds[(rb * 16) + sub][0]);
          o_acc[rb] = Inkling2Wmma(p_frag, v_frag, o_acc[rb]);
        }
      }
      // Edge loop: one WMMA per group with masked V keys zeroed, keeping
      // only that group's rows; clean rows get the normal WMMA here.
      for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
        const std::uint32_t flags = rb_flags[rb];
        if ((flags & ~2u) != 0) {
          const inkling2_wmma_v16h v_frag = Inkling2LoadFrag(
              &kv_lds[(dim_tile * 16 + sub) * kWmmaVtStride]);
          const inkling2_wmma_v16h p_frag =
              Inkling2LoadFrag(&p_lds[(rb * 16) + sub][0]);
          inkling2_wmma_v8f eg = o_acc[rb];
          std::uint32_t groups = flags & ~3u;
          while (groups != 0) {
            const std::uint32_t g = __builtin_ctz(groups);
            groups &= groups - 1;
            inkling2_wmma_v16h v0 = v_frag;
            if (g <= 16) {
              const std::uint32_t c = g - 1;
              for (std::uint32_t j = c; j < kWmmaKeys; ++j) {
                v0[j] = static_cast<_Float16>(0.0F);
              }
            } else {
              const std::uint32_t m = g - 16;
              for (std::uint32_t j = 0; j < m; ++j) {
                v0[j] = static_cast<_Float16>(0.0F);
              }
            }
            const inkling2_wmma_v8f d = Inkling2Wmma(p_frag, v0, eg);
            for (std::uint32_t i = 0; i < 8; ++i) {
              const std::uint32_t gr_inblock = rb * 16 + 2 * i + half_id;
              if (Inkling2EdgeGroupCode(w_row_hig[gr_inblock],
                                        w_row_p[gr_inblock],
                                        w_row_wb[gr_inblock], first_key,
                                        context_end) == g) {
                eg[i] = d[i];
              }
            }
          }
          if ((flags & 2u) != 0) {
            const inkling2_wmma_v8f d = Inkling2Wmma(p_frag, v_frag, eg);
            for (std::uint32_t i = 0; i < 8; ++i) {
              const std::uint32_t gr_inblock = rb * 16 + 2 * i + half_id;
              if (Inkling2EdgeGroupCode(w_row_hig[gr_inblock],
                                        w_row_p[gr_inblock],
                                        w_row_wb[gr_inblock], first_key,
                                        context_end) == 0) {
                eg[i] = d[i];
              }
            }
          }
          o_acc[rb] = eg;
        }
      }
    }
    }
    }  // if constexpr (kProbe != 2)

    k_cur[0] = k_pre[0];
    v_cur[0] = v_pre[0];
  }
  if (tid % kWmmaSoftmaxLanes == 0) {
    row_max[tid / kWmmaSoftmaxLanes] = running_max;
    row_sum[tid / kWmmaSoftmaxLanes] = running_sum;
  }
  __syncthreads();

  // --- epilogue: the folded sink joins the denominator as exp(sink - m) ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kWmmaRowBlocks; ++rb) {
    const std::uint32_t dim_tile = wave;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t row = (2 * i) + half_id;
      const std::uint32_t gr_inblock = (rb * 16) + row;
      const std::uint32_t hig = w_row_hig[gr_inblock];
      if (hig >= kWmmaGqa) {
        continue;
      }
      const std::uint32_t t = w_row_t[gr_inblock];
      const std::uint32_t h = kv_head * kWmmaGqa + hig;
      const float sink = sinks[static_cast<std::size_t>(t) * kWmmaHq + h];
      const float denominator =
          row_sum[gr_inblock] +
          (isfinite(row_max[gr_inblock])
               ? expf(sink - row_max[gr_inblock])
               : 0.0F);
      const float value =
          (denominator > 0.0F) ? (o_acc[rb][i] / denominator) : 0.0F;
      out[(static_cast<std::size_t>(t) * kWmmaHq + h) * kWmmaHeadDim +
          dim_tile * 16 + sub] = value;
    }
  }
}

// ---- flash-style prompt attention (opt-in SUPERROC_INK_ATTN_FA=1) ----
// One block per KV head; the block's 64 rows are the same flattened
// (group-head * batch + batch row) pairs as the default kernel, but the
// block is 4 waves (128 threads) and wave w owns rows 16w..16w+15 for ALL
// 128 dims. The key loop runs over 32-key tiles: K (32x128) is
// triple-buffered in LDS and loaded straight from global after the tile
// barrier (transient registers only); V is staged transposed (128x32)
// into the current buffer each tile; ONE __syncthreads per tile. S is two
// 16x16 tiles per wave per 32-key tile with 8 WMMAs each over the full
// head_dim (no cross-wave sum), times kFaScoreScale. The band term comes
// from a per-tile LDS staging of the bias rows the block's rows and the
// tile's keys can reach (cells p - key; a head-spanning block can need more
// than 64 + 32 rows, so spans wider than kFaBiasCap fall back to today's
// scalar dot for that tile). The softmax runs in registers on the
// accumulator layout (lane holds column lane % 16, rows 2i + lane / 16):
// row max / sum through __shfl_xor over the 16 lanes of each half
// (offsets 1, 2, 4, 8). P goes to a wave-private LDS area (16x32 halves);
// the handoff uses a block barrier (the tile's second sync). PV is 2
// WMMAs per dim tile per 32 keys. Masked keys use the plain P = 0 path
// (an edge method was tried and not kept); the sink is folded into the
// denominator exactly as today.
constexpr std::uint32_t kFaKeys = 32;
constexpr std::uint32_t kFaThreads = 128;
constexpr std::uint32_t kFaWaves = 4;
constexpr std::uint32_t kFaWaveRows = 16;
constexpr std::uint32_t kFaDimTiles = kWmmaHeadDim / 16;
constexpr std::uint32_t kFaKSteps = kWmmaHeadDim / 16;
constexpr std::uint32_t kFaBiasCap = 128;
// K rows are padded exactly as kWmmaKStride: without the pad every key row
// maps each dim to the same LDS banks.
constexpr std::uint32_t kFaKStride = kWmmaHeadDim + 8;
constexpr float kFaQScale16 = 0.0625F;
constexpr float kFaScoreScale = 1.4142135623730951F;

template <bool kBoundLoop>
__launch_bounds__(128, 1) __global__ void Inkling2WmmaPrefillFaKernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t start_pos,
    std::uint32_t batch_size, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t row_base = blockIdx.x * kWmmaRows;
  if (row_base >= kWmmaGqa * batch_size) {
    return;
  }
  const std::uint32_t w_row0 = wave * kFaWaveRows;

  // K is triple-buffered in LDS and loaded straight from global (same
  // [key][dim] layout, so no transpose): two buffers would race the
  // previous tile's math, which no barrier separates from this tile's
  // staging writes. V is staged per tile into the current buffer only.
  __shared__ __half fa_k[3][kFaKeys][kFaKStride];
  __shared__ __half fa_v[2][kWmmaHeadDim][kFaKeys];
  __shared__ float fa_b[kFaBiasCap][16];
  __shared__ __half fa_plds[kFaWaves][kFaWaveRows][kFaKeys];
  __shared__ float fa_r[kWmmaRows][16];
  __shared__ std::uint32_t fa_hig[kWmmaRows];
  __shared__ std::uint32_t fa_pos[kWmmaRows];
  __shared__ std::uint32_t fa_wb[kWmmaRows];
  __shared__ std::uint32_t fa_phys[2][kFaKeys];
  __shared__ std::uint32_t fa_minp;
  __shared__ std::uint32_t fa_maxp;
  // Running online-softmax state per wave row: [max, sum]. Registers cannot
  // hold it alongside Q, the accumulators and the prefetch buffers, so it
  // lives in LDS (one wave touches only its own rows).
  __shared__ float fa_rs[kFaWaves][kFaWaveRows][2];

  // The A row this lane supplies is its wave-row (lane % 16). Its address
  // is loop-invariant; the fragment itself is loaded per k-step in the S
  // loop (scaled to f16 exactly as today), so only one is live at a time.
  const float* fa_qrow = q;
  bool fa_qlive = false;
  {
    const std::uint32_t rr = w_row0 + sub;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    fa_qlive = hig < kWmmaGqa;
    if (fa_qlive) {
      fa_qrow += (static_cast<std::size_t>(t) * kWmmaHq +
                  kv_head * kWmmaGqa + hig) *
                 kWmmaHeadDim;
    }
  }

  // Stage this block's r rows and row decomposition once.
  for (std::uint32_t i = tid; i < kWmmaRows * 16; i += kFaThreads) {
    const std::uint32_t rr = i / 16;
    const std::uint32_t d = i % 16;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float v = 0.0F;
    if (hig < kWmmaGqa) {
      const std::uint32_t h = kv_head * kWmmaGqa + hig;
      v = r[(static_cast<std::size_t>(t) * kWmmaHq + h) * 16 + d];
    }
    fa_r[rr][d] = v;
  }
  for (std::uint32_t rr = tid; rr < kWmmaRows; rr += kFaThreads) {
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t p = start_pos + t;
    fa_hig[rr] = hig;
    fa_pos[rr] = p;
    fa_wb[rr] = (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
    fa_rs[rr / kFaWaveRows][rr % kFaWaveRows][0] = -INFINITY;
    fa_rs[rr / kFaWaveRows][rr % kFaWaveRows][1] = 0.0F;
  }

  // Ring / window / context bounds exactly as today's bounded loop.
  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head =
      (row_base + kWmmaRows - 1) / batch_size;
  const std::uint32_t t_min =
      (last_head != first_head) ? 0 : (row_base % batch_size);
  const std::uint32_t t_max = (last_head != first_head)
                                  ? batch_size - 1
                                  : ((row_base + kWmmaRows - 1) % batch_size);
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  const std::uint32_t loop_end =
      kBoundLoop && p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin =
        (p_lo + 1 <= window) ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~15u;
  }
  __syncthreads();
  if (tid == 0) {
    std::uint32_t mn = fa_pos[0];
    std::uint32_t mx = fa_pos[0];
    for (std::uint32_t rr = 1; rr < kWmmaRows; ++rr) {
      if (fa_pos[rr] < mn) {
        mn = fa_pos[rr];
      }
      if (fa_pos[rr] > mx) {
        mx = fa_pos[rr];
      }
    }
    fa_minp = mn;
    fa_maxp = mx;
  }
  if (tid < kFaKeys) {
    fa_phys[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();

  // Tile 0 K goes straight to LDS buffer 0 (transient registers only).
  {
    const std::uint32_t key = tid / 4;
    const std::uint32_t d0 = (tid % 4) * 32;
    const std::uint32_t kp = loop_begin + key;
    const std::uint32_t phys = fa_phys[0][key];
    const bool ok = kp < context_end;
    const std::size_t base =
        (static_cast<std::size_t>(kv_head) * plane_rows + phys) *
            kWmmaHeadDim +
        d0;
    for (std::uint32_t j = 0; j < 4; ++j) {
      *reinterpret_cast<uint4*>(&fa_k[0][key][d0 + j * 8]) =
          ok ? *reinterpret_cast<const uint4*>(k_planes + base + j * 8)
             : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  inkling2_wmma_v8f o_acc[kFaDimTiles] = {};
  int cur = 0;
  int tk = 0;
  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += kFaKeys) {
    const std::uint32_t next_start = key_start + kFaKeys;
    const bool has_next = next_start < loop_end;
    const int nxt = cur ^ 1;
    if (has_next && tid < kFaKeys) {
      fa_phys[nxt][tid] =
          ring != 0 ? (next_start + tid) % plane_rows : next_start + tid;
    }
    // Load V straight into this tile's transposed buffer (transient
    // registers only; V is L2-hot, no cross-iteration hold).
    {
      const std::uint32_t key = tid / 4;
      const std::uint32_t d0 = (tid % 4) * 32;
      const std::uint32_t kp = key_start + key;
      const std::uint32_t phys = fa_phys[cur][key];
      const bool ok = kp < context_end;
      const std::size_t base =
          (static_cast<std::size_t>(kv_head) * plane_rows + phys) *
              kWmmaHeadDim +
          d0;
      for (std::uint32_t j = 0; j < 4; ++j) {
        const uint4 vt =
            ok ? *reinterpret_cast<const uint4*>(v_planes + base + j * 8)
               : make_uint4(0u, 0u, 0u, 0u);
        const __half* hp = reinterpret_cast<const __half*>(&vt);
        #pragma unroll
        for (std::uint32_t e = 0; e < 8; ++e) {
          fa_v[cur][d0 + j * 8 + e][key] = hp[e];
        }
      }
    }
    // (The next tile's K is issued after the barrier below: it reads the
    // phys rows staged above, which needs the barrier in between.)
    // Band bias staging: cells p - key over the block's rows and this
    // tile's keys, clamped to [0, extent). Wider than kFaBiasCap (a
    // head-spanning block at unlucky T) falls back to the scalar dot.
    std::uint32_t c_lo = 0;
    std::uint32_t n_bias = 0;
    {
      std::uint32_t key_b = key_start + kFaKeys - 1;
      if (key_b >= context_end) {
        key_b = context_end - 1;
      }
      if (key_b >= key_start) {
        std::int64_t lo = static_cast<std::int64_t>(fa_minp) - key_b;
        std::int64_t hi = static_cast<std::int64_t>(fa_maxp) - key_start;
        if (lo < 0) {
          lo = 0;
        }
        if (hi >= static_cast<std::int64_t>(extent)) {
          hi = static_cast<std::int64_t>(extent) - 1;
        }
        if (hi >= lo &&
            static_cast<std::uint64_t>(hi - lo + 1) <= kFaBiasCap) {
          c_lo = static_cast<std::uint32_t>(lo);
          n_bias = static_cast<std::uint32_t>(hi - lo + 1);
        }
      }
    }
    const bool use_lds_bias = n_bias > 0;
    if (use_lds_bias) {
      const std::uint32_t total = n_bias * 16;
      for (std::uint32_t i = tid; i < total; i += kFaThreads) {
        fa_b[i / 16][i % 16] =
            bias[static_cast<std::size_t>(c_lo + i / 16) * 16 + i % 16];
      }
    }
    __syncthreads();
    // Issue the next tile's K straight to its triple buffer (transient
    // registers only). After the barrier: the phys rows above are visible,
    // and this buffer is safe (no tile reads it until two barriers later,
    // and it was last read two tiles ago).
    if (has_next) {
      const int nk = (tk + 1) % 3;
      const std::uint32_t key = tid / 4;
      const std::uint32_t d0 = (tid % 4) * 32;
      const std::uint32_t kp = next_start + key;
      const std::uint32_t phys = fa_phys[nxt][key];
      const bool ok = kp < context_end;
      const std::size_t base =
          (static_cast<std::size_t>(kv_head) * plane_rows + phys) *
              kWmmaHeadDim +
          d0;
      for (std::uint32_t j = 0; j < 4; ++j) {
        *reinterpret_cast<uint4*>(&fa_k[nk][key][d0 + j * 8]) =
            ok ? *reinterpret_cast<const uint4*>(k_planes + base + j * 8)
               : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    // --- S = Q K^T: two 16x16 tiles, 8 WMMAs each over the full head_dim,
    // with the Q fragment loaded per k-step (one live at a time) ---
    inkling2_wmma_v8f acc0 = {};
    inkling2_wmma_v8f acc1 = {};
#pragma nounroll
    for (std::uint32_t ks = 0; ks < kFaKSteps; ++ks) {
      inkling2_wmma_v16h qf;
      {
        const auto* qp =
            reinterpret_cast<const float4*>(fa_qrow + ks * 16);
#pragma unroll
        for (std::uint32_t v = 0; v < 4; ++v) {
          const float4 f =
              fa_qlive ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          qf[(v * 4) + 0] = static_cast<_Float16>(f.x * kFaQScale16);
          qf[(v * 4) + 1] = static_cast<_Float16>(f.y * kFaQScale16);
          qf[(v * 4) + 2] = static_cast<_Float16>(f.z * kFaQScale16);
          qf[(v * 4) + 3] = static_cast<_Float16>(f.w * kFaQScale16);
        }
      }
      acc0 = Inkling2Wmma(qf, Inkling2LoadFrag(&fa_k[tk][sub][ks * 16]),
                          acc0);
      acc1 = Inkling2Wmma(qf,
                          Inkling2LoadFrag(&fa_k[tk][16 + sub][ks * 16]),
                          acc1);
    }
    // The two raw scores per row stay in acc0/acc1 (no separate S arrays);
    // the row loop below reads them in place.
    // --- online softmax in registers; P to the wave-private LDS area ---
    #pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t R = 2 * i + half;
      const std::uint32_t rr = w_row0 + R;
      const bool live = fa_hig[rr] < kWmmaGqa;
      const std::uint32_t p = fa_pos[rr];
      const std::uint32_t wb = fa_wb[rr];
      const std::uint32_t key0 = key_start + sub;
      const std::uint32_t key1 = key_start + 16 + sub;
      float s0 = -INFINITY;
      float s1 = -INFINITY;
      if (live && key0 <= p && key0 < context_end && key0 >= wb) {
        float s = acc0[i] * kFaScoreScale;
        const std::uint32_t cell = p - key0;
        if (cell < extent) {
          float dot = 0.0F;
          if (use_lds_bias) {
            #pragma unroll
            for (std::uint32_t d = 0; d < 16; ++d) {
              dot += fa_b[cell - c_lo][d] * fa_r[rr][d];
            }
          } else {
            const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
            #pragma unroll
            for (std::uint32_t d = 0; d < 16; ++d) {
              dot += bcol[d] * fa_r[rr][d];
            }
          }
          s += dot;
        }
        s0 = s;
      }
      if (live && key1 <= p && key1 < context_end && key1 >= wb) {
        float s = acc1[i] * kFaScoreScale;
        const std::uint32_t cell = p - key1;
        if (cell < extent) {
          float dot = 0.0F;
          if (use_lds_bias) {
            #pragma unroll
            for (std::uint32_t d = 0; d < 16; ++d) {
              dot += fa_b[cell - c_lo][d] * fa_r[rr][d];
            }
          } else {
            const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
            #pragma unroll
            for (std::uint32_t d = 0; d < 16; ++d) {
              dot += bcol[d] * fa_r[rr][d];
            }
          }
          s += dot;
        }
        s1 = s;
      }
      float m = s0 > s1 ? s0 : s1;
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        m = fmaxf(m, __shfl_xor(m, static_cast<int>(off), 16));
      }
      const float prev = fa_rs[wave][R][0];
      const float nm = prev > m ? prev : m;
      const float ps = isfinite(prev) ? expf(prev - nm) : 0.0F;
      #pragma unroll
      for (std::uint32_t dt = 0; dt < kFaDimTiles; ++dt) {
        o_acc[dt][i] *= ps;
      }
      const float w0 = isfinite(s0) ? expf(s0 - nm) : 0.0F;
      const float w1 = isfinite(s1) ? expf(s1 - nm) : 0.0F;
      float psum = w0 + w1;
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        psum += __shfl_xor(psum, static_cast<int>(off), 16);
      }
      fa_rs[wave][R][0] = nm;
      fa_rs[wave][R][1] = fa_rs[wave][R][1] * ps + psum;
      fa_plds[wave][R][sub] = static_cast<__half>(w0);
      fa_plds[wave][R][16 + sub] = static_cast<__half>(w1);
    }
    __syncthreads();

    // --- O += P V: 2 WMMAs per dim tile ---
    {
      const inkling2_wmma_v16h a0 = Inkling2LoadFrag(&fa_plds[wave][sub][0]);
      const inkling2_wmma_v16h a1 = Inkling2LoadFrag(&fa_plds[wave][sub][16]);
      #pragma unroll
      for (std::uint32_t dt = 0; dt < kFaDimTiles; ++dt) {
        o_acc[dt] =
            Inkling2Wmma(a0, Inkling2LoadFrag(&fa_v[cur][dt * 16 + sub][0]),
                         o_acc[dt]);
        o_acc[dt] =
            Inkling2Wmma(a1, Inkling2LoadFrag(&fa_v[cur][dt * 16 + sub][16]),
                         o_acc[dt]);
      }
    }
    cur = nxt;
    tk = (tk + 1) % 3;
  }

  // --- epilogue: the folded sink joins the denominator, exactly as today ---
  #pragma unroll
  for (std::uint32_t dt = 0; dt < kFaDimTiles; ++dt) {
    #pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t R = 2 * i + half;
      const std::uint32_t gr = row_base + w_row0 + R;
      const std::uint32_t hig = gr / batch_size;
      if (hig >= kWmmaGqa) {
        continue;
      }
      const std::uint32_t t = gr % batch_size;
      const std::uint32_t h = kv_head * kWmmaGqa + hig;
      const float sink = sinks[static_cast<std::size_t>(t) * kWmmaHq + h];
      const float row_max = fa_rs[wave][R][0];
      const float denominator =
          fa_rs[wave][R][1] +
          (isfinite(row_max) ? expf(sink - row_max) : 0.0F);
      const float value =
          (denominator > 0.0F) ? (o_acc[dt][i] / denominator) : 0.0F;
      out[(static_cast<std::size_t>(t) * kWmmaHq + h) * kWmmaHeadDim +
          dt * 16 + sub] = value;
    }
  }
}

// Names the microbench uses for the two WMMA fragment types (the
// bench aliases these the same way).
using v16h = inkling2_wmma_v16h;
using v8f = inkling2_wmma_v8f;

// ---- V6 prototype: today's mapping at 128 threads / 32 rows ----
// The register-lean decomposition of Inkling2WmmaPrefillKernel (S split
// by dim half over wave pairs with q_frag[4]; PV split by dim tile with
// four accumulator fragments; 16-key tiles; K and transposed V sharing
// one LDS buffer; five barriers per tile) at half the block size: 128
// threads, 32 rows (2 row blocks), so the PV phase covers 2 dim tiles
// per wave instead of 4 row blocks. The R tile and the band G tile are
// held as f16 in LDS (~16 KB total) so the block stays inside the
// four-blocks-per-CU LDS budget at <= ~170 VGPRs. Softmax uses exp2f
// with log2(e) folded into the score and band scales. kMmaBand forms
// G = R * Bias^T (32 cells) on the kh==0 waves during the S phase;
// softmax then gathers one LDS value per band pair, with a scalar
// fallback for head-spanning row blocks. Masked keys take the plain
// P = 0 path. kMinBlocks is the launch-bounds residency target used
// to probe the VGPR budget.
template <bool kMmaBand, int kMinBlocks>
__launch_bounds__(128, kMinBlocks) __global__ void InkAttnV6Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const __half* __restrict__ bias16,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t row_base = blockIdx.x * 32u;
  if (row_base >= 3u * batch_size) {
    return;
  }

  __shared__ __half kv_lds[128 * 24];
  __shared__ float s_lds[2][2][16][17];
  __shared__ __half p_lds[32][24];
  __shared__ float row_max[32];
  __shared__ float row_sum[32];
  __shared__ float row_scale[32];
  __shared__ __half r_lds[32][16];
  __shared__ __half g_lds[2][16][32];
  __shared__ int g_cmin[2];
  __shared__ int g_on[2];
  __shared__ int w_consec[2];
  __shared__ std::uint32_t w_row_hig[32];
  __shared__ std::uint32_t w_row_t[32];
  __shared__ std::uint32_t w_row_p[32];
  __shared__ std::uint32_t w_row_wb[32];
  __shared__ std::uint32_t w_phys[2][16];

  const std::uint32_t s_rb = wave & 1u;
  const std::uint32_t s_kh = wave >> 1u;

  v16h q_frag[4];
  {
    const std::uint32_t gr = row_base + s_rb * 16 + sub;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const bool live = hig < 3u;
    const float* q_row = q;
    if (live) {
      q_row += (static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 128;
    }
    constexpr float kQScale = 0.0625F;
#pragma unroll
    for (std::uint32_t ks = 0; ks < 4; ++ks) {
      const auto* qp =
          reinterpret_cast<const float4*>(q_row + (s_kh * 4 + ks) * 16);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0, 0, 0, 0);
        q_frag[ks][v * 4 + 0] = static_cast<_Float16>(f.x * kQScale);
        q_frag[ks][v * 4 + 1] = static_cast<_Float16>(f.y * kQScale);
        q_frag[ks][v * 4 + 2] = static_cast<_Float16>(f.z * kQScale);
        q_frag[ks][v * 4 + 3] = static_cast<_Float16>(f.w * kQScale);
      }
    }
  }
  for (std::uint32_t i = tid; i < 32 * 16; i += 128) {
    const std::uint32_t rr = i >> 4;
    const std::uint32_t d = i & 15;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float v = 0.0F;
    if (hig < 3u) {
      v = r[(static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 16 + d];
    }
    r_lds[rr][d] = __float2half(v);
  }
  for (std::uint32_t rr = tid; rr < 32; rr += 128) {
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t p = start_pos + t;
    w_row_hig[rr] = hig;
    w_row_t[rr] = t;
    w_row_p[rr] = p;
    w_row_wb[rr] = (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
  }
  if (tid < 2) {
    w_consec[tid] = (row_base + tid * 16) / batch_size ==
                            (row_base + tid * 16 + 15) / batch_size
                        ? 1
                        : 0;
  }

  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head = (row_base + 31) / batch_size;
  const std::uint32_t t_min =
      last_head != first_head ? 0 : row_base % batch_size;
  const std::uint32_t t_max =
      last_head != first_head ? batch_size - 1 : (row_base + 31) % batch_size;
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  const std::uint32_t loop_end =
      p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin = p_lo + 1 <= window ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~15u;
  }

  const std::uint32_t k_row = tid >> 3;
  const std::uint32_t k_d0 = (tid & 7) * 16;
  const std::uint32_t v_key = tid & 15;
  const std::uint32_t v_d0 = (tid >> 4) * 16;
  const auto load_k = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = w_phys[bank][k_row];
    const bool ok = key_start + k_row < context_end;
    const auto* src = k_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      k_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };
  const auto load_v = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = w_phys[bank][v_key];
    const bool ok = key_start + v_key < context_end;
    const auto* src = v_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      v_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };

  if (tid < 16) {
    w_phys[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();
  uint4 k_cur[2];
  uint4 k_pre[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  load_k(loop_begin, 0, k_cur);

  v8f o_acc[2][2] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  int bank = 0;
  constexpr float kLog2e = 1.4426950408889634F;
  constexpr float kScoreScale = 1.4142135623730951F * kLog2e;

  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += 16) {
    const std::uint32_t next_start = key_start + 16;
    const bool has_next = next_start < loop_end;
    const int nbank = bank ^ 1;
    if (has_next && tid < 16) {
      w_phys[nbank][tid] =
          ring != 0 ? (next_start + tid) % plane_rows : next_start + tid;
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(&kv_lds[k_row * 136 + k_d0]) = k_cur[0];
    *reinterpret_cast<uint4*>(&kv_lds[k_row * 136 + k_d0 + 8]) = k_cur[1];
    __syncthreads();
    if (has_next) {
      load_k(next_start, nbank, k_pre);
    }
    uint4 v_cur[2];
    load_v(key_start, bank, v_cur);

    if constexpr (kMmaBand) {
      if (s_kh == 0) {
        const int cmin = static_cast<int>(w_row_p[s_rb * 16]) -
                         static_cast<int>(key_start) - 15;
        const bool on = w_consec[s_rb] != 0 &&
                        cmin < static_cast<int>(extent) && cmin + 31 >= 0;
        if (lane == 0) {
          g_on[s_rb] = on ? 1 : 0;
          g_cmin[s_rb] = cmin;
        }
        if (on) {
          const v16h rf = Inkling2LoadFrag(&r_lds[s_rb * 16 + sub][0]);
#pragma unroll
          for (std::uint32_t qq = 0; qq < 2; ++qq) {
            v16h bf = {};
            const int cell = cmin + static_cast<int>(qq * 16 + sub);
            if (cell >= 0 && cell < static_cast<int>(extent)) {
              bf = Inkling2LoadFrag(bias16 +
                                    static_cast<std::size_t>(cell) * 16);
            }
            v8f z = {};
            const v8f g = Inkling2Wmma(rf, bf, z);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              g_lds[s_rb][2 * i + half][qq * 16 + sub] =
                  static_cast<__half>(g[i]);
            }
          }
        }
      }
    }

    {
      v8f acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < 4; ++ks) {
        acc = Inkling2Wmma(
            q_frag[ks],
            Inkling2LoadFrag(&kv_lds[sub * 136 + (s_kh * 4 + ks) * 16]),
            acc);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_rb][2 * i + half][sub] = acc[i] * kScoreScale;
      }
    }
    __syncthreads();

    {
      const std::uint32_t rg = tid >> 2;
      const std::uint32_t seg = tid & 3;
      const std::uint32_t rb = rg >> 4;
      const std::uint32_t row = rg & 15;
      const bool live = w_row_hig[rg] < 3u;
      const std::uint32_t p = w_row_p[rg];
      const std::uint32_t wb = w_row_wb[rg];
      const bool use_g = kMmaBand && g_on[rb] != 0;
      const int cmin = kMmaBand ? g_cmin[rb] : 0;
      float vals[4];
      float part_max = -INFINITY;
#pragma unroll
      for (std::uint32_t m = 0; m < 4; ++m) {
        const std::uint32_t col = seg * 4 + m;
        const std::uint32_t kp = key_start + col;
        const bool valid = live && kp <= p && kp < context_end && kp >= wb;
        float s = -INFINITY;
        if (valid) {
          s = s_lds[0][rb][row][col] + s_lds[1][rb][row][col];
          const std::uint32_t cell = p - kp;
          if (cell < extent) {
            if (use_g) {
              s += __half2float(
                       g_lds[rb][row][static_cast<int>(cell) - cmin]) *
                   kLog2e;
            } else {
              float dot = 0.0F;
              const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
#pragma unroll
              for (std::uint32_t d = 0; d < 16; ++d) {
                dot = fmaf(bcol[d], __half2float(r_lds[rg][d]), dot);
              }
              s += dot * kLog2e;
            }
          }
        }
        vals[m] = s;
        part_max = fmaxf(part_max, s);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < 4; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev = running_max;
      const float nm = fmaxf(prev, part_max);
      const float prior = isfinite(prev) ? exp2f(prev - nm) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < 4; ++m) {
        const float w = isfinite(vals[m]) ? exp2f(vals[m] - nm) : 0.0F;
        part_sum += w;
        p_lds[rg][seg * 4 + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < 4; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = nm;
      running_sum = running_sum * prior + part_sum;
      if (seg == 0) {
        row_scale[rg] = prior;
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t rb = 0; rb < 2; ++rb) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const float sc = row_scale[rb * 16 + 2 * i + half];
        o_acc[rb][0][i] *= sc;
        o_acc[rb][1][i] *= sc;
      }
    }
    {
      const __half* hp0 = reinterpret_cast<const __half*>(&v_cur[0]);
      const __half* hp1 = reinterpret_cast<const __half*>(&v_cur[1]);
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        kv_lds[(v_d0 + e) * 24 + v_key] = hp0[e];
        kv_lds[(v_d0 + 8 + e) * 24 + v_key] = hp1[e];
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t rb = 0; rb < 2; ++rb) {
      const v16h pf = Inkling2LoadFrag(&p_lds[rb * 16 + sub][0]);
#pragma unroll
      for (std::uint32_t dt = 0; dt < 2; ++dt) {
        o_acc[rb][dt] = Inkling2Wmma(
            pf,
            Inkling2LoadFrag(&kv_lds[(wave * 32 + dt * 16 + sub) * 24]),
            o_acc[rb][dt]);
      }
    }
    k_cur[0] = k_pre[0];
    k_cur[1] = k_pre[1];
    bank = nbank;
  }

  if ((tid & 3) == 0) {
    row_max[tid >> 2] = running_max;
    row_sum[tid >> 2] = running_sum;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t rb = 0; rb < 2; ++rb) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t grb = rb * 16 + 2 * i + half;
      const std::uint32_t hig = w_row_hig[grb];
      if (hig >= 3u) {
        continue;
      }
      const std::uint32_t t = w_row_t[grb];
      const std::uint32_t h = kv_head * 3 + hig;
      const float sink = sinks[static_cast<std::size_t>(t) * 24 + h];
      const float denom =
          row_sum[grb] +
          (isfinite(row_max[grb])
               ? exp2f(sink * kLog2e - row_max[grb])
               : 0.0F);
      float* dst = out + (static_cast<std::size_t>(t) * 24 + h) * 128;
      dst[wave * 32 + sub] =
          denom > 0.0F ? o_acc[rb][0][i] / denom : 0.0F;
      dst[wave * 32 + 16 + sub] =
          denom > 0.0F ? o_acc[rb][1][i] / denom : 0.0F;
    }
  }
}


// ---- transposed prompt attention (SUPERROC_INK_ATTN_T=1, tuned tier) ----
// One block per (KV head, 64 positions): twelve waves, four per query head
// of the KV group, each owning 16 positions, so every K / V tile staged in
// LDS serves all three query heads (the default kernel's blocks each read
// the tiles for one head: three times the K / V traffic, which is what
// bounds it at long context). Scores are computed transposed, S^T = K Q^T,
// so the accumulator
// layout gives every lane one query (column lane % 16) and the keys of its
// rows (2i + lane / 16): the online softmax needs one xor-16 shuffle per
// reduction and the output rescale is a per-lane scalar. Q^T stays in
// registers as the B operand (f16, scaled by 1/16 exactly as the default
// kernel); K (32 x 128) and V^T (128 x 32) of a 32-key tile are staged in
// LDS from registers prefetched one tile ahead (two barriers per tile).
// O^T = V^T P^T accumulates in registers. The band term is formed on the
// matrix units per wave, G = Bias R^T over the 47 distances a 16-row x
// 32-key tile can reach (f16 operands, f32 accumulation), and gathered from
// wave-private LDS. Softmax runs in base 2 with log2(e) folded into the
// scores; the sink joins the denominator at the end as today. Differences
// from the default kernel are rounding only: exp2 instead of exp, the order
// of the 128-dim score sum, the online-softmax grouping (32 keys instead of
// 16) and the band operands.
constexpr std::uint32_t kTQ = 16;
constexpr std::uint32_t kTKeys = 32;
constexpr std::uint32_t kTKStride = kWmmaHeadDim + 8;
constexpr std::uint32_t kTVtStride = kTKeys + 8;
constexpr std::uint32_t kTGTiles = 3;
constexpr float kTLog2e = 1.4426950408889634F;
constexpr float kTScoreScale = 1.4142135623730951F;

constexpr std::uint32_t kTWaves = 12;
constexpr std::uint32_t kTWavesPerHead = kTWaves / kWmmaGqa;
constexpr std::uint32_t kTRows = kTWavesPerHead * kTQ;
constexpr std::uint32_t kTThreads = kTWaves * 32;

template <int kInterior = 0>
__launch_bounds__(kTThreads, 1) __global__ void InkAttnTKernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const __half* __restrict__ bias16, const float* __restrict__ sinks,
    float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent, const float* __restrict__ gate,
    __half* __restrict__ out16) {
  if constexpr (kInterior == 4) {
    // First pass fits on the plane. No address wraps, including local layers.
    start_pos = 0;
    ring = 0;
    extent = 1024;  // Already enforced by the transposed attention launcher.
  }
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  // Keep this kernel at or below 240 vector registers: with more, only one
  // of its groups of twelve waves fits on a WGP instead of two. The wave
  // index is the same for all 32 lanes, which the compiler cannot see: read
  // once, it and the row bounds, visibility tests and table offsets that
  // follow from it live in scalar registers. As vector values they stay
  // alive across the tile loop.
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5U);
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  constexpr std::uint32_t kTileVecs = kTKeys * kWmmaHeadDim / 8;
  constexpr std::uint32_t kLoads = (kTileVecs + kTThreads - 1) / kTThreads;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t h = kv_head * kWmmaGqa + wave / kTWavesPerHead;
  const std::uint32_t t0 = blockIdx.x * kTRows;
  if (t0 >= batch_size) {
    return;
  }

  __shared__ __align__(16) __half ks[kTKeys * kTKStride];
  // At mode 3, swap 16-half groups every two V rows.
  // Remove row padding and distribute accesses over four banks. Keep each LDS vector aligned.
  constexpr unsigned vtPitch = kInterior == 3 ? kTKeys : kTVtStride;
  __shared__ __align__(16) __half vt[kWmmaHeadDim * vtPitch];
  __shared__ float gl[kTWaves][kTGTiles * 16][16];

  const std::uint32_t wq0 = t0 + (wave % kTWavesPerHead) * kTQ;
  const std::uint32_t qt = wq0 + sub;
  const bool live = qt < batch_size;
  const std::uint32_t p = start_pos + qt;
  const std::uint32_t wb =
      (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
  const std::uint32_t context_end = start_pos + batch_size;

  inkling2_wmma_v16h qf[kWmmaKSteps];
  inkling2_wmma_v16h rf;
  {
    const float* q_row =
        q + (static_cast<std::size_t>(live ? qt : 0) * kWmmaHq + h) *
                kWmmaHeadDim;
    constexpr float kQScale16 = 0.0625F;
#pragma unroll
    for (std::uint32_t c = 0; c < kWmmaKSteps; ++c) {
      const auto* qp = reinterpret_cast<const float4*>(q_row + c * 16);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        qf[c][(v * 4) + 0] = static_cast<_Float16>(f.x * kQScale16);
        qf[c][(v * 4) + 1] = static_cast<_Float16>(f.y * kQScale16);
        qf[c][(v * 4) + 2] = static_cast<_Float16>(f.z * kQScale16);
        qf[c][(v * 4) + 3] = static_cast<_Float16>(f.w * kQScale16);
      }
    }
    const float* r_row =
        r + (static_cast<std::size_t>(live ? qt : 0) * kWmmaHq + h) * 16;
#pragma unroll
    for (std::uint32_t d = 0; d < 16; ++d) {
      rf[d] = static_cast<_Float16>(live ? r_row[d] : 0.0F);
    }
  }

  // Key range of the block and of this wave (rows past the batch are dead).
  const std::uint32_t t_hi = (t0 + kTRows - 1 < batch_size)
                                 ? t0 + kTRows - 1
                                 : batch_size - 1;
  const std::uint32_t p_lo = start_pos + t0;
  const std::uint32_t p_hi = start_pos + t_hi;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    loop_begin = ((p_lo + 1 <= window) ? 0 : p_lo + 1 - window) & ~(kTKeys - 1);
  }
  const std::uint32_t loop_end = p_hi + 1;
  const bool wave_live = wq0 < batch_size;
  const std::uint32_t wp_lo = start_pos + wq0;
  const std::uint32_t wt_hi =
      (wq0 + kTQ - 1 < batch_size) ? wq0 + kTQ - 1 : batch_size - 1;
  const std::uint32_t wp_hi = start_pos + wt_hi;
  const std::uint32_t wk_lo =
      (window == 0 || wp_lo + 1 <= window) ? 0 : wp_lo + 1 - window;

  uint4 kpre[kLoads];
  uint4 vpre[kLoads];
  const auto load_tile = [&](std::uint32_t kt) {
    const std::uint32_t base = ring != 0 ? kt % plane_rows : kt;
#pragma unroll
    for (std::uint32_t j = 0; j < kLoads; ++j) {
      const std::uint32_t idx = tid + kTThreads * j;
      if (kTileVecs % kTThreads != 0 && idx >= kTileVecs) {
        break;
      }
      {
        const std::uint32_t key_l = idx >> 4U;
        const std::uint32_t d8 = (idx & 15U) * 8U;
        std::uint32_t phys = base + key_l;
        if (ring != 0 && phys >= plane_rows) {
          phys -= plane_rows;
        }
        kpre[j] = (kt + key_l < context_end)
                      ? *reinterpret_cast<const uint4*>(
                            k_planes +
                            (static_cast<std::size_t>(kv_head) * plane_rows +
                             phys) *
                                kWmmaHeadDim +
                            d8)
                      : make_uint4(0U, 0U, 0U, 0U);
      }
      {
        const std::uint32_t key_l = idx & (kTKeys - 1U);
        const std::uint32_t d8 = (idx >> 5U) * 8U;
        std::uint32_t phys = base + key_l;
        if (ring != 0 && phys >= plane_rows) {
          phys -= plane_rows;
        }
        vpre[j] = (kt + key_l < context_end)
                      ? *reinterpret_cast<const uint4*>(
                            v_planes +
                            (static_cast<std::size_t>(kv_head) * plane_rows +
                             phys) *
                                kWmmaHeadDim +
                            d8)
                      : make_uint4(0U, 0U, 0U, 0U);
      }
    }
  };

  inkling2_wmma_v8f o_acc[kWmmaKSteps] = {};
  float m_run = -INFINITY;
  float l_run = 0.0F;

  if (loop_begin < loop_end) {
    load_tile(loop_begin);
  }
  for (std::uint32_t kt = loop_begin; kt < loop_end; kt += kTKeys) {
    __syncthreads();
    // The thread index passes through an empty asm statement, so the stage
    // offsets below are formed per tile and do not hold registers through
    // the score step.
    std::uint32_t own = tid;
    asm volatile("" : "+v"(own));
#pragma unroll
    for (std::uint32_t j = 0; j < kLoads; ++j) {
      const std::uint32_t idx = own + kTThreads * j;
      if (kTileVecs % kTThreads != 0 && idx >= kTileVecs) {
        break;
      }
      *reinterpret_cast<uint4*>(&ks[(idx >> 4U) * kTKStride +
                                    (idx & 15U) * 8U]) = kpre[j];
      const std::uint32_t key_l = idx & (kTKeys - 1U);
      const std::uint32_t d8 = (idx >> 5U) * 8U;
      const auto* packed = reinterpret_cast<const __half*>(&vpre[j]);
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        vt[(d8 + e) * vtPitch + (key_l ^ (kInterior == 3 ? (((d8 + e) & 2) << 3) : 0))] = packed[e];
      }
    }
    __syncthreads();
    if (kt + kTKeys < loop_end) {
      load_tile(kt + kTKeys);
    }
    // Wave-uniform skip: no key of this tile is visible to this wave.
    if (!wave_live || kt > wp_hi || kt + kTKeys - 1 < wk_lo) {
      continue;
    }

    // Band: distance of (query sub, key l) is wp_lo + sub - kt - l; its row
    // in the wave's G table is sub + 31 - l (distance dmin + row). It is
    // formed before the score WMMAs (it does not depend on them): with the
    // band after them, some compilers sink the score WMMAs past the band's
    // branches while their K fragments stay loaded, and the kernel spills.
    const bool band_on = static_cast<std::uint64_t>(kt) + kTKeys + extent >
                         static_cast<std::uint64_t>(wp_lo) + 1;
    if (band_on) {
      const std::int64_t dmin = static_cast<std::int64_t>(wp_lo) -
                                static_cast<std::int64_t>(kt) -
                                static_cast<std::int64_t>(kTKeys - 1);
#pragma unroll
      for (std::uint32_t a = 0; a < kTGTiles; ++a) {
        const std::int64_t d = dmin + static_cast<std::int64_t>(a * 16 + sub);
        inkling2_wmma_v16h bf = {};
        if (d >= 0 && d < static_cast<std::int64_t>(extent)) {
          bf = Inkling2LoadFrag(bias16 + static_cast<std::size_t>(d) * 16);
        }
        inkling2_wmma_v8f g = {};
        g = Inkling2Wmma(bf, rf, g);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          gl[wave][a * 16 + 2 * i + half_id][sub] = g[i];
        }
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    inkling2_wmma_v8f s_acc[2] = {};
#pragma unroll
    for (std::uint32_t c = 0; c < kWmmaKSteps; ++c) {
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
        const inkling2_wmma_v16h kf = Inkling2LoadFrag(
            &ks[(j * 16 + sub) * kTKStride + c * 16]);
        s_acc[j] = Inkling2Wmma(kf, qf[c], s_acc[j]);
      }
    }

    float x[2][8];
    float tile_max = -INFINITY;
    // When all 16 queries can see the complete 32-key tile, the nearest
    // and furthest distances decide whether the whole wave needs the band.
    // Keep the original per-element checks on partial tiles, at both window
    // edges and where a tile straddles the 1024-distance boundary.
    const bool interior = kInterior != 0 && batch_size - wq0 >= kTQ &&
                          kt <= wp_lo && wp_lo - kt >= kTKeys - 1 &&
                          (!window || wp_hi - kt < window);
    if (interior && !band_on) {
#pragma clang fp contract(off)
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const float s = s_acc[j][i] * kTScoreScale;
          x[j][i] = isfinite(s) ? s * kTLog2e : -INFINITY;
          tile_max = fmaxf(tile_max, x[j][i]);
        }
      }
    } else if (interior && wp_hi - kt < extent) {
#pragma clang fp contract(off)
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t l = j * 16 + 2 * i + half_id;
          const float gv = gl[wave][sub + (kTKeys - 1) - l][sub];
          float s = s_acc[j][i] * kTScoreScale;
          s += gv;
          x[j][i] = isfinite(s) ? s * kTLog2e : -INFINITY;
          tile_max = fmaxf(tile_max, x[j][i]);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
        // The band value is read for every key (its row is 0..46, inside the
        // wave's table; on a tile without the band it is stale or never
        // written and the select drops it) and added by a select instead of a
        // branch. Contraction is off so the scale and the band add stay two
        // roundings: the branch kept them in separate blocks, where the
        // default contraction cannot fuse them.
#pragma clang fp contract(off)
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t l = j * 16 + 2 * i + half_id;
          const std::uint32_t key = kt + l;
          const bool valid =
              live && key <= p && key < context_end && key >= wb;
          float s = s_acc[j][i] * kTScoreScale;
          const float gv = gl[wave][sub + (kTKeys - 1) - l][sub];
          s = (band_on && valid && p - key < extent) ? s + gv : s;
          // A non-finite score takes weight 0, as in the default kernel.
          x[j][i] = (valid && isfinite(s)) ? s * kTLog2e : -INFINITY;
          tile_max = fmaxf(tile_max, x[j][i]);
        }
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
    // No per-lane early exit: the WMMAs below need every lane. A query
    // with no visible key yet keeps m = -inf, P = 0 and O = 0.
    const float m_new = fmaxf(m_run, tile_max);
    const float m_use = m_new == -INFINITY ? 0.0F : m_new;
    const float alpha = (m_run == -INFINITY) ? 0.0F : exp2f(m_run - m_use);
    float psum = 0.0F;
    inkling2_wmma_v16h pf[2];
    if constexpr (kInterior >= 2) {
      // Two FP16 weights per lane exchange. Retain the original FP32 sum
      // sequence. Each half-wave assembles the same even/odd key pairs.
      using Pair = __attribute__((__vector_size__(4))) _Float16;
      using Words = __attribute__((__vector_size__(32))) unsigned;
      const unsigned order = half_id ? 0x01000504U : 0x05040100U;
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
        Words words;
#pragma unroll
        for (std::uint32_t i = 0; i < 8; i += 2) {
          Pair pair;
#pragma unroll
          for (std::uint32_t e = 0; e < 2; ++e) {
            const float score = x[j][i + e];
            const float pv = score == -INFINITY ? 0.0F : exp2f(score - m_use);
            psum += pv;
            pair[e] = static_cast<_Float16>(pv);
          }
          const unsigned mine = __builtin_bit_cast(unsigned, pair);
          const unsigned other = __shfl_xor(mine, 16);
          words[i] = __builtin_amdgcn_perm(other, mine, order);
          words[i + 1] = __builtin_amdgcn_perm(other, mine, order + 0x02020202U);
        }
        pf[j] = __builtin_bit_cast(inkling2_wmma_v16h, words);
      }
    } else {
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const float pv = x[j][i] == -INFINITY ? 0.0F : exp2f(x[j][i] - m_use);
          psum += pv;
          const float other = __shfl_xor(pv, 16);
          // keys 2i + half_id (mine) and 2i + 1 - half_id (partner)
          const float lo = half_id != 0 ? other : pv;
          const float hi = half_id != 0 ? pv : other;
          pf[j][2 * i] = static_cast<_Float16>(lo);
          pf[j][2 * i + 1] = static_cast<_Float16>(hi);
        }
      }
    }
    psum += __shfl_xor(psum, 16);
    l_run = l_run * alpha + psum;
    m_run = m_new;
#pragma unroll
    for (std::uint32_t dt = 0; dt < kWmmaKSteps; ++dt) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        o_acc[dt][i] *= alpha;
      }
#pragma unroll
      for (std::uint32_t j = 0; j < 2; ++j) {
        const inkling2_wmma_v16h vf = Inkling2LoadFrag(
            &vt[(dt * 16 + sub) * vtPitch + (j * 16 ^ (kInterior == 3 ? ((sub & 2) << 3) : 0))]);
        o_acc[dt] = Inkling2Wmma(vf, pf[j], o_acc[dt]);
      }
    }
  }

  if (!live) {
    return;
  }
  const float sink = sinks[static_cast<std::size_t>(qt) * kWmmaHq + h];
  const float denominator =
      l_run + (isfinite(m_run) ? exp2f(sink * kTLog2e - m_run) : 0.0F);
  const float inv = denominator > 0.0F ? 1.0F / denominator : 0.0F;
  float* out_row =
      out + (static_cast<std::size_t>(qt) * kWmmaHq + h) * kWmmaHeadDim;
#pragma unroll
  for (std::uint32_t dt = 0; dt < kWmmaKSteps; ++dt) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t col = dt * 16 + 2 * i + half_id;
      if (out16 != nullptr) {
#pragma clang fp contract(off)
        {
          const std::size_t idx =
              (static_cast<std::size_t>(qt) * kWmmaHq + h) * kWmmaHeadDim +
              col;
          // The separate store writes this value, reloads it, multiplies by
          // the sigmoid, and converts. Each empty asm keeps that F32 result
          // in a register: the product stays v_mul_f32 and the store stays
          // v_cvt_f16_f32. Folding the product into one mixed multiply rounds
          // once and does not match. The gate rows are F32 here (the 16-bit
          // gate formats belong to a switch that is not ported).
          float v = o_acc[dt][i] * inv;
#if defined(__clang__)
          asm volatile("" : "+v"(v));
#endif
          const float graw = gate[idx];
          float s = 1.0F / (1.0F + expf(-graw));
#if defined(__clang__)
          asm volatile("" : "+v"(s));
#endif
          float p = v * s;
#if defined(__clang__)
          asm volatile("" : "+v"(p));
#endif
          out16[idx] = __float2half_rn(p);
        }
      } else {
        out_row[col] = o_acc[dt][i] * inv;
      }
    }
  }
}



}  // namespace

// SUPERROC_INK_ATTN_FULLSWEEP=1 restores the old full-chunk key sweep;
// anything else (including unset) uses the exact bounded sweep. Read once.
bool Inkling2AttnFullSweepOnce() {
  static const bool full = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_FULLSWEEP");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return full;
}

// /probe knob (measurement only: probes change outputs).
// SUPERROC_INK_ATTN_PROBE unset -> 0 (today's code); "noband" -> 1 (skip the
// band term); "nopv" -> 2 (skip the whole PV phase); "noedge" -> 3 (skip only
// the PV edge fix). Read once.
int Inkling2AttnProbeOnce() {
  static const int probe = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_PROBE");
    if (e == nullptr) return 0;
    if (std::strcmp(e, "noband") == 0) return 1;
    if (std::strcmp(e, "nopv") == 0) return 2;
    if (std::strcmp(e, "noedge") == 0) return 3;
    return 0;
  }();
  return probe;
}

// band switch (quality-gated, opt-in): SUPERROC_INK_ATTN_BAND=mma moves
// the band term onto the matrix units (kBand == 1); anything else (including
// unset) keeps today's scalar band in the softmax loop. Read per call (not
// once) so tests can switch modes in-process; the launch cost is negligible
// against 48 attention launches per pass.
bool Inkling2AttnBandMma() {
  const char* e = std::getenv("SUPERROC_INK_ATTN_BAND");
  return e != nullptr && std::strcmp(e, "mma") == 0;
}

// Edge switch (quality-gated, opt-in): SUPERROC_INK_ATTN_EDGE=mma runs
// the PV edge fix on the matrix units (kEdge == 1); anything else (including
// unset) keeps today's scalar fix. Read once.
bool Inkling2AttnEdgeMmaOnce() {
  static const bool edge = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_EDGE");
    return e != nullptr && std::strcmp(e, "mma") == 0;
  }();
  return edge;
}

// fast-edge switch (quality-gated, opt-in): SUPERROC_INK_ATTN_FASTEDGE=1
// launches today's kernel without the PV edge fix (the kProbe 3 path);
// anything else (including unset) keeps today's scalar fix. Read once.
bool Inkling2AttnFastEdgeOnce() {
  static const bool fast = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_FASTEDGE");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return fast;
}

// window-slot switch (quality-gated, opt-in): SUPERROC_INK_ATTN_WINV6=1 runs
// the 128-thread MMA-band/exp2 V6 kernel (the microbench's window-shape
// form) for window slots; full slots keep today's kernel. Read once.
bool Inkling2AttnWinV6Once() {
  static const bool win = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_WINV6");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return win;
}

// flash switch (quality-gated, opt-in): SUPERROC_INK_ATTN_FA=1 runs the
// flash-style kernel above; anything else (including unset) keeps today's
// kernel. Read per call (not once) so tests switch modes in-process.
bool Inkling2AttnFaMma() {
  const char* e = std::getenv("SUPERROC_INK_ATTN_FA");
  return e != nullptr && std::strcmp(e, "1") == 0;
}

// SUPERROC_INK_ATTN_FA=2 (the register-budgeted flash kernel) is gone: it was
// slower than today's kernel and wrong for pos0 > 0, so the value now takes
// today's kernel like any other setting. One stderr notice per process.
void Inkling2AttnFa2NoticeOnce() {
  static const bool said = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_FA");
    if (e != nullptr && std::strcmp(e, "2") == 0) {
      std::fprintf(stderr,
                   "SUPERROC_INK_ATTN_FA=2 is no longer available; using the "
                   "default kernel\n");
    }
    return true;
  }();
  (void)said;
}

__global__ void Inkling2BiasF16ConvertKernel(const float* src, __half* dst) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 1024U * 16U) {
    dst[i] = __float2half(src[i]);
  }
}

// First-use F16 copy of a layer's attn_rel_bias [1024][16] (32 KB). Built on
// first mma use and reused across layers/passes; the per-launch convert is
// stream-ordered with the attention kernel that consumes it.
__half* Inkling2AttnBiasF16Buffer() {
  static __half* buf = [] {
    __half* p = nullptr;
    if (hipMalloc(&p, 1024U * 16U * sizeof(__half)) != hipSuccess) {
      return static_cast<__half*>(nullptr);
    }
    return p;
  }();
  return buf;
}

// transposed kernel switch (quality-gated, tuned tier): SUPERROC_INK_ATTN_T=1
// runs InkAttnTKernel for every prompt attention launch; anything else
// (including unset) keeps today's kernels. Read per call so tests switch
// modes in-process.
bool Inkling2AttnTOn() {
  const char* e = std::getenv("SUPERROC_INK_ATTN_T");
  return e != nullptr && std::strcmp(e, "1") == 0;
}

bool Inkling2PrefillAttnBf16(std::uint32_t heads, std::uint32_t kv_heads,
                             std::uint32_t head_dim, std::uint32_t rel_dims,
                             std::uint32_t extent, std::uint32_t window) {
  return Inkling2AttnProbeOnce() == 0 && Inkling2AttnTOn() &&
         heads == kWmmaHq && kv_heads == kWmmaHkv &&
         head_dim == kWmmaHeadDim && rel_dims == 16 && extent == 1024 &&
         (window == 0 || window >= 1024);
}

// Launches of the transposed kernel since the process started (tests and
// the quality gate read it to prove the new path ran).
std::uint64_t& Inkling2AttnTLaunches() {
  static std::uint64_t n = 0;
  return n;
}

void Inkling2PrefillAttentionT(const float* q, const __half* k_planes,
                               const __half* v_planes, const float* r,
                               const float* bias, const float* sinks,
                               float* out, std::uint32_t extent,
                               std::uint32_t T, std::uint32_t pos0,
                               std::uint32_t plane_rows, std::uint32_t ring,
                               std::uint32_t window, hipStream_t stream,
                               const float* gate, __half* out16) {
  if (T == 0) {
    return;
  }
  if (extent != 1024 || (window != 0 && window < 1024)) {
    throw std::runtime_error("inkling2 transposed attention: needs a band "
                             "table of 1024 rows (extent 1024)");
  }
  // The same plane checks as the default kernel, plus a ring of at least one
  // key tile (the tile loader wraps a ring row at most once).
  if (plane_rows == 0 ||
      (ring == 0 && static_cast<std::uint64_t>(plane_rows) <
                        static_cast<std::uint64_t>(pos0) + T) ||
      (ring != 0 && (plane_rows < kTKeys ||
                     static_cast<std::uint64_t>(plane_rows) <
                         static_cast<std::uint64_t>(window) + T))) {
    throw std::runtime_error("inkling2 transposed attention: the KV plane "
                             "cannot serve this pass");
  }
  // The f16 band table (the same first-use buffer the matrix-unit band of
  // the default kernel uses), converted stream-ordered before the launch.
  __half* bias16 = Inkling2AttnBiasF16Buffer();
  if (bias16 == nullptr) {
    throw std::runtime_error("inkling2 transposed attention: F16 bias buffer "
                             "alloc failed");
  }
  Inkling2BiasF16ConvertKernel<<<64, 256, 0, stream>>>(bias, bias16);
  const auto tiles = (T + kTRows - 1) / kTRows;
  const char* opt = std::getenv("SUPERROC_INK_ATTN_INTERIOR");
  const int mode = opt && (opt[0] == '1' || opt[0] == '2' || opt[0] == '3' || opt[0] == '4') && !opt[1]
                       ? opt[0] - '0'
                       : 0;
  if (mode != 0) {
    static const bool reported = [mode] {
      std::fprintf(stderr, "[ink] transposed attention interior mode=%d\n", mode);
      return true;
    }();
    (void)reported;
    const dim3 grid(tiles, kWmmaHkv);
    if (mode == 1) {
      InkAttnTKernel<1><<<grid, kTThreads, 0, stream>>>(
          q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows,
          ring, window, extent, gate, out16);
    } else if (mode == 4 && pos0 == 0 && T <= plane_rows) {
      static const bool first = [] {
        std::fprintf(stderr, "[ink] attention unwrapped initial pass\n");
        return true;
      }();
      (void)first;
      InkAttnTKernel<4><<<grid, kTThreads, 0, stream>>>(
          q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows,
          ring, window, extent, gate, out16);
    } else if (mode == 3) {
      InkAttnTKernel<3><<<grid, kTThreads, 0, stream>>>(
          q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows,
          ring, window, extent, gate, out16);
    } else {
      InkAttnTKernel<2><<<grid, kTThreads, 0, stream>>>(
          q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows,
          ring, window, extent, gate, out16);
    }
  } else {
    const dim3 grid(tiles, kWmmaHkv);
    InkAttnTKernel<<<grid, kTThreads, 0, stream>>>(
        q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows, ring,
        window, extent, gate, out16);
  }
  PrefillCheckLaunch("InkAttnTKernel");
  if (Inkling2AttnTLaunches()++ == 0) {
    std::fprintf(stderr, "[ink] transposed prompt attention in use\n");
  }
}

void Inkling2WmmaPrefillAttentionVariant(
    const float* q, const __half* k_planes, const __half* v_planes,
    const float* r, const float* bias, const float* sinks, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_dims, std::uint32_t extent, std::uint32_t T,
    std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, hipStream_t stream, bool bound_loop,
    const float* gate, __half* out16) {
  if (T == 0) {
    return;
  }
  if (heads != kWmmaHq || kv_heads != kWmmaHkv || head_dim != kWmmaHeadDim ||
      rel_dims != 16) {
    throw std::runtime_error("inkling2 wmma prefill: supports heads 24, "
                             "kv_heads 8, head_dim 128, rel_dims 16 only; "
                             "use the F32 kernel for other shapes");
  }
  if (extent == 0 || plane_rows == 0) {
    throw std::runtime_error("inkling2 wmma prefill: extent and plane_rows "
                             "must be nonzero");
  }
  // REVIEW #2 (MEDIUM): reject a chunk the plane cannot hold. ring==0 needs
  // every key position (pos0+T-1) on the plane; ring!=0 needs the whole
  // chunk plus the window its early queries still attend.
  if (ring == 0) {
    if (static_cast<std::uint64_t>(plane_rows) <
        static_cast<std::uint64_t>(pos0) + T) {
      throw std::runtime_error("inkling2 wmma prefill: full plane holds "
                               "plane_rows rows, cannot serve pos0+T");
    }
  } else if (static_cast<std::uint64_t>(plane_rows) <
             static_cast<std::uint64_t>(window) + T) {
    throw std::runtime_error("inkling2 wmma prefill: ring plane holds "
                             "plane_rows rows, smaller than window+T");
  }
  const std::uint32_t row_tiles =
      (kWmmaGqa * T + kWmmaRows - 1) / kWmmaRows;
  const dim3 grid(row_tiles, kv_heads);
  const dim3 block(256);
  const int raw_probe = Inkling2AttnProbeOnce();
  // (quality-gated, opt-in): SUPERROC_INK_ATTN_FASTEDGE=1 rides the
  // kProbe 3 path (today's kernel without the PV edge fix) as a production
  // mode. Probes measure today's kernel so probes win; the FA=1 kernel
  // already uses the plain P = 0 edge path, so FA wins when set. Masking is
  // untouched: invalid keys still get P = 0 in the softmax loop and K/V rows
  // past context_end are still zero-loaded; only the O tail recompute is
  // skipped.
  const int probe =
      (raw_probe == 0 && Inkling2AttnFastEdgeOnce()) ? 3 : raw_probe;
  // The transposed kernel converts 1024 band rows: it takes the layers whose
  // band table has at least that many (extent 1024; a window slot's table
  // has `window` rows). Other shapes keep today's kernels.
  if (Inkling2PrefillAttnBf16(heads, kv_heads, head_dim, rel_dims, extent,
                              window)) {
    Inkling2PrefillAttentionT(q, k_planes, v_planes, r, bias, sinks, out,
                              extent, T, pos0, plane_rows, ring, window,
                              stream, gate, out16);
    return;
  }
  const int band = Inkling2AttnBandMma() ? 1 : 0;
  // window-slot switch (quality-gated, opt-in, read once): WINV6 sends
  // every window slot (window != 0) to the 128-thread V6 kernel below with
  // the microbench's grid/block. Probes measure today's kernel, so probes
  // win; full slots keep today's kernel.
  const bool winv6 = raw_probe == 0 && window != 0 && Inkling2AttnWinV6Once();
  const __half* bias_f16 = nullptr;
  if (band == 1 || winv6) {
    __half* buf = Inkling2AttnBiasF16Buffer();
    if (buf == nullptr) {
      throw std::runtime_error("inkling2 wmma prefill: F16 bias buffer alloc "
                               "failed");
    }
    Inkling2BiasF16ConvertKernel<<<64, 256, 0, stream>>>(bias, buf);
    bias_f16 = buf;
  }
  // SUPERROC_INK_ATTN_FA=2 falls through to today's kernel (the kernel it
  // selected is gone); one notice per process.
  Inkling2AttnFa2NoticeOnce();
  // window-slot V6 kernel (quality-gated, opt-in): the microbench's
  // window-shape form, launched with its own 128-thread / 32-row grid.
  if (winv6) {
    const dim3 v6_grid((kWmmaGqa * T + 31U) / 32U, kv_heads);
    const dim3 v6_block(128);
    InkAttnV6Kernel<true, 4><<<v6_grid, v6_block, 0, stream>>>(
        q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
        plane_rows, ring, window, extent);
    PrefillCheckLaunch("InkAttnV6Kernel");
    return;
  }
  // flash path (quality-gated, opt-in): plain P = 0 edge handling with its
  // own band staging; probes measure today's kernel, so probes win.
  if (raw_probe == 0 && Inkling2AttnFaMma()) {
    const dim3 fa_grid(row_tiles, kv_heads);
    const dim3 fa_block(kFaThreads);
    if (bound_loop) {
      Inkling2WmmaPrefillFaKernel<true><<<fa_grid, fa_block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, sinks, out, pos0, T, plane_rows,
          ring, window, extent);
    } else {
      Inkling2WmmaPrefillFaKernel<false><<<fa_grid, fa_block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, sinks, out, pos0, T, plane_rows,
          ring, window, extent);
    }
    PrefillCheckLaunch("Inkling2WmmaPrefillFaKernel");
    return;
  }
  // Probes are measurement-only: the edge method never combines with them.
  // FASTEDGE=1 also forces the plain path (it rides kProbe 3, so edge is 0).
  const int edge = (probe == 0 && Inkling2AttnEdgeMmaOnce()) ? 1 : 0;
  if (edge == 1) {
    if (band == 1) {
      if (bound_loop) {
        Inkling2WmmaPrefillKernel<true, 0, 1, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else {
        Inkling2WmmaPrefillKernel<false, 0, 1, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      }
    } else {
      if (bound_loop) {
        Inkling2WmmaPrefillKernel<true, 0, 0, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else {
        Inkling2WmmaPrefillKernel<false, 0, 0, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      }
    }
  } else if (bound_loop) {
    if (band == 1) {
      if (probe == 1) {
        Inkling2WmmaPrefillKernel<true, 1, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else if (probe == 2) {
        Inkling2WmmaPrefillKernel<true, 2, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else if (probe == 3) {
        Inkling2WmmaPrefillKernel<true, 3, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else {
        Inkling2WmmaPrefillKernel<true, 0, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      }
    } else if (probe == 1) {
      Inkling2WmmaPrefillKernel<true, 1, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else if (probe == 2) {
      Inkling2WmmaPrefillKernel<true, 2, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else if (probe == 3) {
      Inkling2WmmaPrefillKernel<true, 3, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else {
      Inkling2WmmaPrefillKernel<true, 0, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    }
  } else {
    if (band == 1) {
      if (probe == 1) {
        Inkling2WmmaPrefillKernel<false, 1, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else if (probe == 2) {
        Inkling2WmmaPrefillKernel<false, 2, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else if (probe == 3) {
        Inkling2WmmaPrefillKernel<false, 3, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      } else {
        Inkling2WmmaPrefillKernel<false, 0, 1><<<grid, block, 0, stream>>>(
            q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
            plane_rows, ring, window, extent);
      }
    } else if (probe == 1) {
      Inkling2WmmaPrefillKernel<false, 1, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else if (probe == 2) {
      Inkling2WmmaPrefillKernel<false, 2, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else if (probe == 3) {
      Inkling2WmmaPrefillKernel<false, 3, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    } else {
      Inkling2WmmaPrefillKernel<false, 0, 0><<<grid, block, 0, stream>>>(
          q, k_planes, v_planes, r, bias, bias_f16, sinks, out, pos0, T,
          plane_rows, ring, window, extent);
    }
  }
  PrefillCheckLaunch("Inkling2WmmaPrefillKernel");
}

void Inkling2WmmaPrefillAttention(
    const float* q, const __half* k_planes, const __half* v_planes,
    const float* r, const float* bias, const float* sinks, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_dims, std::uint32_t extent, std::uint32_t T,
    std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, hipStream_t stream, const float* gate,
    __half* out16) {
  Inkling2WmmaPrefillAttentionVariant(q, k_planes, v_planes, r, bias, sinks,
                                     out, heads, kv_heads, head_dim, rel_dims,
                                     extent, T, pos0, plane_rows, ring, window,
                                     stream, !Inkling2AttnFullSweepOnce(),
                                     gate, out16);
}

}  // namespace superroc::hip


#endif  // defined(ENGINE_ENABLE_HIP)
