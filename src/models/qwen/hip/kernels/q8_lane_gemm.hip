#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/rocm_fp4/grid_tile.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "src/models/qwen/hip/kernels/q8_lane_gemm.hpp"

namespace superroc::hip {
namespace {
__device__ __forceinline__ __half
RoundActivation(float value) {  // Keep the FP32 rounding boundary before the
                                // FP16 conversion, as the plain half store
  // does: the pin stops a fused producer-plus-cast from rounding once.
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}
__device__ __forceinline__ std::uint32_t PkAddF16(std::uint32_t a,
                                                  std::uint32_t b) {
  std::uint32_t out;
  asm("v_pk_add_f16 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
}
__device__ __forceinline__ std::uint32_t PkMulF16(std::uint32_t a,
                                                  std::uint32_t b) {
  std::uint32_t out;
  asm("v_pk_mul_f16 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
}

// Decode one owned 32-element block (raw_q: the 32 quant bytes, d: the half
// scale bits) into 16 packed words, elements in K order, bit-equal to
// (half)(float(d) * float(q)) per element with its single rounding:
//   bytes ^ 0x80 turn signed q into unsigned b = q + 128;
//   the perm plants the constant byte 0x64 above each byte, making the
//   halves 0x6400 | b = 1024 + b exactly;
//   the packed add of -1152 leaves q exactly (an integer, so no rounding);
//   the packed multiply by d rounds once. The present path's float product
//   is exact (an 11-bit scale significand times an 8-bit integer fits a
//   float), so its cast rounds the same real value the same way. Denormals:
//   the packed multiply and the present float-to-half cast are both
//   round-to-nearest-even governed by the one FP16 denorm mode of the
//   device, so a denormal product rounds alike in the two paths. No
//   float32 work is done here.
__device__ __forceinline__ void DecodeQ8Block(const std::uint32_t raw_q[8],
                                              std::uint32_t d,
                                              std::uint32_t dec[16]) {
  const std::uint32_t dd = d | (d << 16);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const std::uint32_t ub = raw_q[w] ^ 0x80808080U;
    const std::uint32_t t0 =
        __builtin_amdgcn_perm(ub, 0x64646464U, 0x01050004U);
    const std::uint32_t t1 =
        __builtin_amdgcn_perm(ub, 0x64646464U, 0x01070006U);
    dec[2 * w] = PkMulF16(PkAddF16(t0, 0xE480E480U), dd);
    dec[2 * w + 1] = PkMulF16(PkAddF16(t1, 0xE480E480U), dd);
  }
}

/// Wide Q8_0 prompt GEMM with the weights held in registers: one 256-row
/// by 128-token tile per group, eight waves of 32 rows, two 32-column
/// blocks per stage (64 columns). A lane reads the block of its row that
/// its half of the wave owns (both row tiles), decodes it, and gets the
/// other block's fragment from its peer (permlanex16). Activations pass
/// through a 16 KiB stage in group memory. The sums run over the columns
/// from 0 upwards in steps of 16, as the staged Q8_0 kernel runs them, so
/// every output bit is equal. Needs m % 256 == 0 and k % 64 == 0 (the
/// launcher checks); rows past m and tokens past the batch read the last
/// valid one and are never stored.
///
/// Register estimate (the danger of this kernel): the sums take 128, the
/// next stage's raw weights 18 (16 scale bytes' words plus 2 scale words),
/// the next activations 16, one decoded block for both row tiles 32 and
/// its exchanged copy 32 only while a side is in use: 226 named, about
/// 236 with addresses and loop scalars, under the 240 line, so both
/// halves of a block are decoded before either is used. The scheduling
/// fences keep the next stage's loads above the products and one stage of
/// operands alive at a time, as in the 4-bit lane kernel.
template<bool kHalfOut, bool kPartial, bool kResidual>
__device__ __forceinline__ void Q8LaneGemmBody(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::uint32_t batch, std::uint32_t m,
    std::uint32_t k, std::uint32_t order) {
  using Word4 = __attribute__((__ext_vector_type__(4))) std::uint32_t;
  using Word8 = __attribute__((__ext_vector_type__(8))) std::uint32_t;
  constexpr int kRows = 256;
  constexpr int kToks = 128;
  constexpr int kRowTiles = 2;  // per wave
  constexpr int kTokTiles = 8;
  constexpr int kOutToks = 16;
  constexpr int kStride = 36;  // 32 rows and padding against bank conflicts
  constexpr int kStageChunks = 2 * kToks * 4;
  constexpr int kOutChunks = 8 * kOutToks * kStride / 4;
  constexpr std::uint32_t kBlockBytes = 34;  // half scale, then 32 bytes
  __shared__ __attribute__((aligned(16)))
  Word4 s_lds[kOutChunks < kStageChunks ? kStageChunks : kOutChunks];

  const int tid = static_cast<int>(threadIdx.x) & 255;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  ::superroc::models::qwen38_flash_next::rocm::GridTile(order, &row_tile,
                                                        &tok_tile);
  const std::uint32_t r_block = row_tile * kRows;
  const std::uint32_t t_block = tok_tile * kToks;
  const int num_kb = static_cast<int>(k / 32);

  v8f acc[kRowTiles][kTokTiles];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8f{};
    }
  }

  // Two lanes stage one token's 64 elements, half each (see the 4-bit
  // lane kernel for the swizzle rationale).
  const int stage_tok = tid >> 1;
  const std::size_t x_off =
      static_cast<std::size_t>(
          min(t_block + static_cast<std::uint32_t>(stage_tok), batch - 1)) *
          k * 2 +
      (tid & 1) * 64;
  const int stage_swizzle = (stage_tok >> 1) & 3;
  const int read_swizzle = (sub >> 1) & 3;

  const std::uint32_t owned_k = (sub & 1) ^ half;
  std::uint32_t w_off[kRowTiles];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
    const std::uint32_t row =
        min(r_block + static_cast<std::uint32_t>(wave * 32 + i * 16 + sub),
            m - 1);
    w_off[i] = (row * static_cast<std::uint32_t>(num_kb) + owned_k) *
               kBlockBytes;
  }
  std::uint32_t raw_q[kRowTiles][8];
  std::uint32_t raw_d[kRowTiles];
  Word4 act[4];
  const auto fetch = [&](int kb0) {
    const std::uint8_t* w_stage = static_cast<const std::uint8_t*>(w) +
                                  static_cast<std::size_t>(kb0) * kBlockBytes;
    const std::uint8_t* x_stage = reinterpret_cast<const std::uint8_t*>(x) +
                                  static_cast<std::size_t>(kb0) * 64;
    // Opaque scalars: the stage step stays out of the vector registers.
    __asm__("" : "+s"(w_stage));
    __asm__("" : "+s"(x_stage));
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      const std::uint8_t* blk = w_stage + static_cast<std::size_t>(w_off[i]);
      std::uint16_t d16;
      __builtin_memcpy(&d16, blk, 2);
      raw_d[i] = d16;
      __builtin_memcpy(raw_q[i], blk + 2, 32);
    }
    const auto* src = reinterpret_cast<const Word4*>(
        x_stage + static_cast<std::size_t>(x_off));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      act[c] = src[c];
    }
  };

  fetch(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_lds[((tid & 1) * kToks + stage_tok) * 4 + (c ^ stage_swizzle)] = act[c];
    }
    __syncthreads();
    // The next loads go out first and the decode runs in their shadow.
    std::uint32_t now_q[kRowTiles][8];
    std::uint32_t now_d[kRowTiles];
    __builtin_memcpy(now_q, raw_q, sizeof(now_q));
    __builtin_memcpy(now_d, raw_d, sizeof(now_d));
    if (kb0 + 2 < num_kb) {
      fetch(kb0 + 2);
    }
    __builtin_amdgcn_sched_barrier(0);
    std::uint32_t dec[kRowTiles][16];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      DecodeQ8Block(now_q[i], now_d[i], dec[i]);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const auto side = [&](const std::uint32_t own[8]) {
        std::uint32_t v[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          v[q] = kb == 0 ? own[q]
                         : __builtin_amdgcn_permlanex16(
                               own[q], own[q], 0x76543210U, 0xFEDCBA98U,
                               false, false);
        }
        v16h out;
        __builtin_memcpy(&out, v, 32);
        return out;
      };
      v16h a_lo[kRowTiles];
      v16h a_hi[kRowTiles];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        a_lo[i] = side(dec[i]);
        a_hi[i] = side(dec[i] + 8);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if (kPartial && t_block + j * 16 >= batch) {
          continue;
        }
        const Word4* tok = s_lds + (kb * kToks + j * 16 + sub) * 4;
        const auto fragment = [&](int h) {
          const Word4 c0 = tok[(2 * h) ^ read_swizzle];
          const Word4 c1 = tok[(2 * h + 1) ^ read_swizzle];
          return __builtin_bit_cast(
              v16h, Word8{c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2],
                          c1[3]});
        };
        const v16h b_lo = fragment(0);
        const v16h b_hi = fragment(1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }

  // Transpose through group memory so that every store covers 32
  // consecutive rows of one token, a full 128-byte line.
  float* scratch = reinterpret_cast<float*>(s_lds) + wave * kOutToks * kStride;
  const std::uint32_t r0 = r_block + wave * 32;
  const int row_l = (lane & 1) * 16;
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[(sub)*kStride + 16 * i + 2 * l + half] = acc[i][j][l];
      }
    }
    __builtin_amdgcn_wave_barrier();
    const int tok_l = (lane >> 1);
    const std::size_t tok = t_block + j * 16 + tok_l;
    if (tok < batch && r0 < m) {
      const auto at = [&](int t, int v) {
        return *reinterpret_cast<const float4*>(scratch + t * kStride + row_l +
                                                v * 4);
      };
      if constexpr (kResidual) {
        auto* dst = reinterpret_cast<float4*>(y + tok * m + r0 + row_l);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float4 value = at(tok_l, v);
          const float4 cur = dst[v];
          dst[v] = float4{__fadd_rn(cur.x, value.x), __fadd_rn(cur.y, value.y),
                          __fadd_rn(cur.z, value.z), __fadd_rn(cur.w, value.w)};
        }
      } else if constexpr (kHalfOut) {
        auto* dst = reinterpret_cast<__half2*>(
            reinterpret_cast<__half*>(y) + tok * m + r0 + row_l);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float4 value = at(tok_l, v);
          dst[2 * v] = __halves2half2(RoundActivation(value.x),
                                      RoundActivation(value.y));
          dst[2 * v + 1] = __halves2half2(RoundActivation(value.z),
                                          RoundActivation(value.w));
        }
      } else {
        auto* dst = reinterpret_cast<float4*>(y + tok * m + r0 + row_l);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          dst[v] = at(tok_l, v);
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

template<bool kHalfOut, bool kPartial>
__launch_bounds__(256) __global__ void Q8LaneGemmKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::uint32_t batch, std::uint32_t m,
    std::uint32_t k, std::uint32_t order) {
  Q8LaneGemmBody<kHalfOut, kPartial, false>(w, x, y, batch, m, k, order);
}

template<bool kPartial>
__launch_bounds__(256) __global__ void Q8LaneGemmResidualKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::uint32_t batch, std::uint32_t m,
    std::uint32_t k, std::uint32_t order) {
  Q8LaneGemmBody<false, kPartial, true>(w, x, y, batch, m, k, order);
}

/// SUPERROC_Q8_LANE=0 keeps the staged-weight kernels everywhere. The
/// kernel is measured on gfx1151 only, so other devices keep them too.
/// The switch is read on every call (the staged launchers read theirs
/// once): a caller can flip it between two launches of one process, which
/// the bit-identity test relies on. The device answer is cached.
bool Q8LaneEnabled() {
  const char* v = std::getenv("SUPERROC_Q8_LANE");
  if (v != nullptr && std::strcmp(v, "0") == 0) {
    return false;
  }
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return false;
  }
  static thread_local int cached = -1;
  static thread_local bool supported = false;
  if (device != cached) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
      return false;
    }
    supported = std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
                (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
    cached = device;
  }
  return supported;
}

/// Fewest tokens a launch takes this tile with, as the 4-bit lane kernel
/// takes them: a shape of fewer than 1,536 rows makes too few 256-row
/// tiles on a short pass to fill the device.
bool Q8LaneTakes(std::size_t batch, std::size_t m, std::size_t k) {
  return batch >= (m < 1536 ? 1024 : 128) && m % 256 == 0 && k % 64 == 0 &&
         Q8LaneEnabled();
}

/// Whether empty token places of the last block are worth a question: the
/// pass is short and at least one column of 16 tokens of that block is
/// empty. Same rule as the 4-bit lane kernel.
bool Q8LanePartialTile(std::size_t batch) {
  return batch < 512 && (batch - 1) % 128 < 112;
}

template<bool kHalfOut, bool kPartial>
void LaunchQ8Lane(const void* w, const void* x, float* y, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  // One token tile per group, as the 4-bit half launcher launches; every
  // order gives the same bits.
  Q8LaneGemmKernel<kHalfOut, kPartial>
      <<<grid, dim3(256), 0, stream>>>(w, static_cast<const __half*>(x), y,
                                       static_cast<std::uint32_t>(batch),
                                       static_cast<std::uint32_t>(m),
                                       static_cast<std::uint32_t>(k), 1U);
  SUPERROC_CHECK_LAUNCH("Q8LaneGemmKernel");
}

}  // namespace

bool TryQ8LaneGemm(core::GgmlType type, const void* w, const void* x,
                   float* y, bool half_out, std::size_t batch, std::size_t m,
                   std::size_t k, hipStream_t stream) {
  if (type != core::GgmlType::kQ8_0 || !Q8LaneTakes(batch, m, k)) {
    return false;
  }
  if (half_out) {
    LaunchQ8Lane<true, false>(w, x, y, batch, m, k, stream);
  } else if (Q8LanePartialTile(batch)) {
    LaunchQ8Lane<false, true>(w, x, y, batch, m, k, stream);
  } else {
    LaunchQ8Lane<false, false>(w, x, y, batch, m, k, stream);
  }
  return true;
}

bool TryQ8LaneGemmResidual(core::GgmlType type, const void* w, const void* x,
                           float* y, std::size_t batch, std::size_t m,
                           std::size_t k, hipStream_t stream) {
  if (type != core::GgmlType::kQ8_0 || !Q8LaneTakes(batch, m, k)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  Q8LaneGemmResidualKernel<false>
      <<<grid, dim3(256), 0, stream>>>(w, static_cast<const __half*>(x), y,
                                       static_cast<std::uint32_t>(batch),
                                       static_cast<std::uint32_t>(m),
                                       static_cast<std::uint32_t>(k), 1U);
  SUPERROC_CHECK_LAUNCH("Q8LaneGemmResidualKernel");
  return true;
}

}  // namespace superroc::hip
#endif


