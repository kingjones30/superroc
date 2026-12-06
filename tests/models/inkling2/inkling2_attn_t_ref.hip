// Frozen reference copy of the transposed prompt attention kernel as it was
// before its register fit: InkAttnTKernel and its constants copied verbatim
// from src/models/inkling2/hip/inkling2_prefill_attention.hip at commit
// 3d0a3da, with two changes that do not touch arithmetic: the kernel is
// renamed and its two LDS tiles carry __align__(16) as the engine's do.
// Do not edit the kernel body: it is the reference. Compiled into the
// unit test only. inkling2_attn_t_test runs it beside the engine's kernel
// on the same inputs and requires the two outputs to be equal bit for bit,
// so the check does not depend on a golden file or on the compiler: both
// forms are built by the same compiler in the same binary. This copy may
// use scratch on some compilers; the engine binary does not contain it.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace inkling2_attn_t_ref {
namespace {

using inkling2_wmma_v16h =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using inkling2_wmma_v8f =
    __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ inkling2_wmma_v8f Inkling2Wmma(
    inkling2_wmma_v16h a, inkling2_wmma_v16h b, inkling2_wmma_v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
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
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;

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

__launch_bounds__(kTThreads, 1) __global__ void InkAttnTRefKernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const __half* __restrict__ bias16, const float* __restrict__ sinks,
    float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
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
  __shared__ __align__(16) __half vt[kWmmaHeadDim * kTVtStride];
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
#pragma unroll
    for (std::uint32_t j = 0; j < kLoads; ++j) {
      const std::uint32_t idx = tid + kTThreads * j;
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
        vt[(d8 + e) * kTVtStride + key_l] = packed[e];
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

    // Band: distance of (query sub, key l) is wp_lo + sub - kt - l; its row
    // in the wave's G table is sub + 31 - l (distance dmin + row).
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

    float x[2][8];
    float tile_max = -INFINITY;
#pragma unroll
    for (std::uint32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t l = j * 16 + 2 * i + half_id;
        const std::uint32_t key = kt + l;
        const bool valid =
            live && key <= p && key < context_end && key >= wb;
        float s = s_acc[j][i] * kTScoreScale;
        if (band_on && valid && p - key < extent) {
          s += gl[wave][sub + (kTKeys - 1) - l][sub];
        }
        // A non-finite score takes weight 0, as in the default kernel.
        x[j][i] = (valid && isfinite(s)) ? s * kTLog2e : -INFINITY;
        tile_max = fmaxf(tile_max, x[j][i]);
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
#pragma unroll
    for (std::uint32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const float pv =
            x[j][i] == -INFINITY ? 0.0F : exp2f(x[j][i] - m_use);
        psum += pv;
        const float other = __shfl_xor(pv, 16);
        // keys 2i + half_id (mine) and 2i + 1 - half_id (partner)
        const float lo = half_id != 0 ? other : pv;
        const float hi = half_id != 0 ? pv : other;
        pf[j][2 * i] = static_cast<_Float16>(lo);
        pf[j][2 * i + 1] = static_cast<_Float16>(hi);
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
            &vt[(dt * 16 + sub) * kTVtStride + j * 16]);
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
      out_row[dt * 16 + 2 * i + half_id] = o_acc[dt][i] * inv;
    }
  }
}

__global__ void RefBiasF16Kernel(const float* src, __half* dst) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 1024U * 16U) {
    dst[i] = __float2half(src[i]);
  }
}

}  // namespace

// Same arguments as the engine's Inkling2PrefillAttentionT plus a
// caller-owned scratch buffer of 1024 x 16 halves for the f16 band table.
void Run(const float* q, const __half* k_planes, const __half* v_planes,
         const float* r, const float* bias, const float* sinks, float* out,
         __half* bias16, std::uint32_t extent, std::uint32_t T,
         std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
         std::uint32_t window, hipStream_t stream) {
  if (T == 0) {
    return;
  }
  RefBiasF16Kernel<<<64, 256, 0, stream>>>(bias, bias16);
  const dim3 grid((T + kTRows - 1) / kTRows, kWmmaHkv);
  InkAttnTRefKernel<<<grid, kTThreads, 0, stream>>>(
      q, k_planes, v_planes, r, bias16, sinks, out, pos0, T, plane_rows, ring,
      window, extent);
  if (hipGetLastError() != hipSuccess) {
    throw std::runtime_error("reference transposed attention launch failed");
  }
}

}  // namespace inkling2_attn_t_ref
