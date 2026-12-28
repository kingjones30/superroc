#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/dflash/path_confidence.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::hip::kernels {

// The DFlash-2 draft head is the target LM head, which the Q8 target keeps in
// BF16 at 2.54 GB -- half of everything the draft graph reads. Drafting is
// purely weight-bandwidth bound, and the draft only steers which tokens the
// target verifies, so a draft-private Q8_0 copy cannot change an emitted token:
// the verifier still runs the target's BF16 head.
__global__ void dflash_quantize_bf16_to_q8_0_kernel(
    const hip_bfloat16* __restrict__ source,
    Q8_0Block* __restrict__ destination, uint64_t total_blocks) {
  const uint64_t block =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= total_blocks) {
    return;
  }
  const hip_bfloat16* values = source + (block * kQ8_0BlockSize);
  float absolute_max = 0.0F;
  for (uint32_t index = 0; index < kQ8_0BlockSize; ++index) {
    absolute_max =
        fmaxf(absolute_max, fabsf(static_cast<float>(values[index])));
  }
  const float scale = absolute_max / 127.0F;
  const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
  Q8_0Block& out = destination[block];
  out.d = __float2half(scale);
  for (uint32_t index = 0; index < kQ8_0BlockSize; ++index) {
    const float quantized = roundf(static_cast<float>(values[index]) * inverse);
    out.qs[index] =
        static_cast<int8_t>(fminf(fmaxf(quantized, -127.0F), 127.0F));
  }
}

void LaunchDFlashQuantizeBf16ToQ8_0(const void* bf16_source,
                                    void* q8_destination,
                                    std::size_t total_elements,
                                    hipStream_t stream) {
  if (bf16_source == nullptr || q8_destination == nullptr ||
      total_elements % kQ8_0BlockSize != 0) {
    return;
  }
  const std::uint64_t total_blocks = total_elements / kQ8_0BlockSize;
  constexpr std::uint32_t kThreads = 256;
  const std::uint64_t grid = (total_blocks + kThreads - 1) / kThreads;
  dflash_quantize_bf16_to_q8_0_kernel<<<static_cast<unsigned int>(grid),
                                        kThreads, 0, stream>>>(
      static_cast<const hip_bfloat16*>(bf16_source),
      static_cast<Q8_0Block*>(q8_destination), total_blocks);
  SUPERROC_CHECK_LAUNCH("dflash_quantize_bf16_to_q8_0_kernel");
}

// Q8_0 -> Q4_K for the draft-only shortlist head, one workgroup per 256-value
// superblock, one thread per value, with ggml's make_qkx3 per-32 scale
// search. This copy only ranks head rows, so its error can change which
// rows are shortlisted but never a score the selector uses (those are
// rescored from Q8_0).
__global__ void __launch_bounds__(256)
    dflash_quantize_q8_0_to_q4k_kernel(const std::uint8_t* __restrict__ source,
                                       std::uint8_t* __restrict__ destination,
                                       uint32_t row_elements) {
  __shared__ float values[256];
  __shared__ std::uint8_t codes[256];
  __shared__ float sub_scale[8];
  __shared__ float sub_min[8];
  __shared__ std::uint8_t scale_q[8];
  __shared__ std::uint8_t min_q[8];
  __shared__ float super_d[2];
  const uint32_t superblocks_per_row = row_elements / 256U;
  const uint64_t superblock = blockIdx.x;
  const uint64_t row = superblock / superblocks_per_row;
  const uint32_t sb = static_cast<uint32_t>(superblock % superblocks_per_row);
  const uint32_t t = threadIdx.x;
  const std::uint8_t* block8 =
      source + ((row * (row_elements / 32U) + sb * 8U + t / 32U) * 34U);
  __half d8;
  __builtin_memcpy(&d8, block8, sizeof(d8));
  values[t] = __half2float(d8) *
              static_cast<float>(static_cast<std::int8_t>(block8[2U + t % 32U]));
  __syncthreads();
  if (t < 8U) {
    // ggml's make_qkx3 scale search over this 32-value sub-block (weights
    // x*x, rmin -0.9 step 0.05 over 36 trials, least-squares refit of
    // scale and min per trial): plain (max-min)/15 rounding measured
    // rel L2 0.061 on synthetic rows and lost draft acceptance at long
    // context when served, so the copy earns its ranking here. Load-time
    // only; one thread per sub-block.
    const float* x = values + t * 32U;
    float mn = x[0];
    float mx = x[0];
    float sum_w = x[0] * x[0];
    float sum_x = sum_w * x[0];
    for (uint32_t j = 1; j < 32U; ++j) {
      mn = fminf(mn, x[j]);
      mx = fmaxf(mx, x[j]);
      const float w = x[j] * x[j];
      sum_w += w;
      sum_x += w * x[j];
    }
    mn = fminf(mn, 0.0F);
    float scale = 0.0F;
    float best_min = mn;
    if (mx > mn) {
      float iscale = 15.0F / (mx - mn);
      scale = 1.0F / iscale;
      float best_err = 0.0F;
      for (uint32_t j = 0; j < 32U; ++j) {
        const float l = fminf(
            15.0F, fmaxf(0.0F, rintf(iscale * (x[j] - mn))));
        const float diff = scale * l + mn - x[j];
        best_err += x[j] * x[j] * diff * diff;
      }
      for (int step = 0; step <= 36; ++step) {
        iscale = (-0.9F + 0.05F * static_cast<float>(step) + 15.0F) /
                 (mx - mn);
        float sum_l = 0.0F;
        float sum_l2 = 0.0F;
        float sum_xl = 0.0F;
        float trial_codes[32];
        for (uint32_t j = 0; j < 32U; ++j) {
          const float l = fminf(
              15.0F, fmaxf(0.0F, rintf(iscale * (x[j] - mn))));
          trial_codes[j] = l;
          const float w = x[j] * x[j];
          sum_l += w * l;
          sum_l2 += w * l * l;
          sum_xl += w * l * x[j];
        }
        const float denom = sum_w * sum_l2 - sum_l * sum_l;
        if (denom > 0.0F) {
          float this_scale = (sum_w * sum_xl - sum_x * sum_l) / denom;
          float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
          if (this_min > 0.0F) {
            this_min = 0.0F;
            this_scale = sum_xl / sum_l2;
          }
          float err = 0.0F;
          for (uint32_t j = 0; j < 32U; ++j) {
            const float diff = this_scale * trial_codes[j] + this_min - x[j];
            err += x[j] * x[j] * diff * diff;
          }
          if (err < best_err) {
            best_err = err;
            scale = this_scale;
            best_min = this_min;
          }
        }
      }
    }
    sub_scale[t] = scale;
    sub_min[t] = -best_min;
  }
  __syncthreads();
  if (t == 0U) {
    float max_scale = 0.0F;
    float max_min = 0.0F;
    for (uint32_t j = 0; j < 8U; ++j) {
      max_scale = fmaxf(max_scale, sub_scale[j]);
      max_min = fmaxf(max_min, sub_min[j]);
    }
    const float d = __half2float(__float2half(max_scale / 63.0F));
    const float dmin = __half2float(__float2half(max_min / 63.0F));
    super_d[0] = d;
    super_d[1] = dmin;
    for (uint32_t j = 0; j < 8U; ++j) {
      scale_q[j] = static_cast<std::uint8_t>(
          d > 0.0F ? fminf(63.0F, rintf(sub_scale[j] / d)) : 0.0F);
      min_q[j] = static_cast<std::uint8_t>(
          dmin > 0.0F ? fminf(63.0F, rintf(sub_min[j] / dmin)) : 0.0F);
    }
  }
  __syncthreads();
  const uint32_t group = t / 32U;
  const float effective_scale = super_d[0] * static_cast<float>(scale_q[group]);
  const float effective_min = super_d[1] * static_cast<float>(min_q[group]);
  const float q = effective_scale > 0.0F
                      ? rintf((values[t] + effective_min) / effective_scale)
                      : 0.0F;
  codes[t] = static_cast<std::uint8_t>(fminf(15.0F, fmaxf(0.0F, q)));
  __syncthreads();
  std::uint8_t* out = destination + superblock * sizeof(Q4KBlock);
  if (t == 0U) {
    const __half d = __float2half(super_d[0]);
    const __half dmin = __float2half(super_d[1]);
    __builtin_memcpy(out, &d, sizeof(d));
    __builtin_memcpy(out + 2U, &dmin, sizeof(dmin));
    std::uint8_t packed[12] = {};
    for (uint32_t j = 0; j < 8U; ++j) {
      const std::uint8_t ls = scale_q[j];
      const std::uint8_t lm = min_q[j];
      if (j < 4U) {
        packed[j] = ls;
        packed[j + 4U] = lm;
      } else {
        packed[j + 4U] = static_cast<std::uint8_t>(
            (ls & 0xFU) | static_cast<std::uint8_t>((lm & 0xFU) << 4U));
        packed[j - 4U] |= static_cast<std::uint8_t>((ls >> 4U) << 6U);
        packed[j] |= static_cast<std::uint8_t>((lm >> 4U) << 6U);
      }
    }
    for (uint32_t j = 0; j < 12U; ++j) {
      out[4U + j] = packed[j];
    }
  }
  if (t < 128U) {
    const uint32_t base = (t / 32U) * 64U + (t % 32U);
    out[16U + t] = static_cast<std::uint8_t>(
        codes[base] | static_cast<std::uint8_t>(codes[base + 32U] << 4U));
  }
}

void LaunchDFlashQuantizeQ8_0ToQ4K(const void* q8_source, void* q4k_destination,
                                   std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream) {
  if (q8_source == nullptr || q4k_destination == nullptr || rows == 0 ||
      row_elements == 0 || row_elements % 256U != 0) {
    throw std::invalid_argument(
        "DFlash Q8_0 to Q4_K head copy needs rows of whole Q4_K superblocks");
  }
  const std::uint64_t superblocks =
      static_cast<std::uint64_t>(rows) * (row_elements / 256U);
  if (superblocks > std::numeric_limits<unsigned int>::max()) {
    throw std::length_error("DFlash Q8_0 to Q4_K head copy is too large");
  }
  dflash_quantize_q8_0_to_q4k_kernel<<<static_cast<unsigned int>(superblocks),
                                       256, 0, stream>>>(
      static_cast<const std::uint8_t*>(q8_source),
      static_cast<std::uint8_t*>(q4k_destination), row_elements);
  SUPERROC_CHECK_LAUNCH("dflash_quantize_q8_0_to_q4k_kernel");
}

// Q8_0 -> Q4_0_ROCMFP4_FAST for the draft block's feed-forward weights,
// one thread per 32-value block: exhaustive UE4M3 half-scale search by
// squared error (the encoder's own rule), then the nearest code. Steps and
// scales are those of the set in use (fp4_steps.hpp), which is what the
// kernels that read the copy decode with. Load-time only.
__device__ __forceinline__ float DFlashRocmFp4Scale(std::uint32_t e) {
  const std::uint32_t exp = (e >> 3U) & 0xFU;
  const std::uint32_t man = e & 7U;
  return ldexpf(static_cast<float>(exp == 0U ? man : 8U + man),
                exp == 0U ? 0 : static_cast<int>(exp) - 1) *
         SUPERROC_FP4_STEPS.low;
}

/// The code of the nearest magnitude, 0 to 7; the lower one at a tie.
__device__ __forceinline__ std::uint32_t DFlashRocmFp4Nearest(
    float value, float inverse_scale) {
  const float a = fabsf(value) * inverse_scale;
  std::uint32_t nearest = 0;
#pragma unroll
  for (std::uint32_t k = 0; k < 7U; ++k) {
    const float middle =
        0.5F *
        static_cast<float>(core::Fp4StepOf(SUPERROC_FP4_STEPS, k) +
                           core::Fp4StepOf(SUPERROC_FP4_STEPS, k + 1U));
    nearest += a > middle ? 1U : 0U;
  }
  return nearest;
}

__device__ __forceinline__ float DFlashRocmFp4Decoded(float value,
                                                      float inverse_scale) {
  const float mag = static_cast<float>(core::Fp4StepOf(
      SUPERROC_FP4_STEPS, DFlashRocmFp4Nearest(value, inverse_scale)));
  return value < 0.0F ? -mag : mag;
}

__device__ __forceinline__ std::uint8_t DFlashRocmFp4Code(
    float value, float inverse_scale) {
  const std::uint32_t mag = DFlashRocmFp4Nearest(value, inverse_scale);
  // A set whose lowest magnitude is zero has one zero code.
  if (mag == 0U && core::Fp4StepOf(SUPERROC_FP4_STEPS, 0U) == 0) {
    return 0;
  }
  return static_cast<std::uint8_t>(mag + (value < 0.0F ? 8U : 0U));
}

__global__ void dflash_quantize_q8_0_to_rocmfp4_fast_kernel(
    const std::uint8_t* __restrict__ source,
    std::uint8_t* __restrict__ destination, uint64_t total_blocks) {
  const uint64_t block =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= total_blocks) {
    return;
  }
  const std::uint8_t* in = source + block * 34U;
  __half d;
  __builtin_memcpy(&d, in, sizeof(d));
  const float scale8 = __half2float(d);
  const auto value = [&](std::uint32_t index) {
    return scale8 *
           static_cast<float>(static_cast<std::int8_t>(in[2U + index]));
  };
  float max_abs = 0.0F;
  for (std::uint32_t index = 0; index < 32U; ++index) {
    max_abs = fmaxf(max_abs, fabsf(value(index)));
  }
  std::uint8_t* out = destination + block * 17U;
  if (!(max_abs > 0.0F)) {
    for (std::uint32_t index = 0; index < 17U; ++index) {
      out[index] = 0;
    }
    return;
  }
  std::uint32_t best_e = 1;
  float best_err = 3.0e38F;
  for (std::uint32_t e = 1; e <= 126U; ++e) {
    const float scale = DFlashRocmFp4Scale(e);
    const float inverse = 1.0F / scale;
    float err = 0.0F;
    for (std::uint32_t index = 0; index < 32U; ++index) {
      const float diff =
          DFlashRocmFp4Decoded(value(index), inverse) * scale - value(index);
      err += diff * diff;
      if (err > best_err) {
        break;
      }
    }
    if (err < best_err) {
      best_err = err;
      best_e = e;
    }
  }
  const float inverse = 1.0F / DFlashRocmFp4Scale(best_e);
  for (std::uint32_t index = 0; index < 16U; ++index) {
    out[index] = static_cast<std::uint8_t>(
        DFlashRocmFp4Code(value(index), inverse) |
        static_cast<std::uint8_t>(DFlashRocmFp4Code(value(index + 16U),
                                                    inverse)
                                  << 4U));
  }
  out[16] = static_cast<std::uint8_t>(best_e);
}

void LaunchDFlashQuantizeQ8_0ToRocmFp4Fast(const void* q8_source,
                                           void* fp4_destination,
                                           std::size_t total_elements,
                                           hipStream_t stream) {
  if (q8_source == nullptr || fp4_destination == nullptr ||
      total_elements % 32U != 0) {
    throw std::invalid_argument(
        "DFlash Q8_0 to ROCmFP4-fast copy needs whole 32-value blocks");
  }
  const std::uint64_t total_blocks = total_elements / 32U;
  const std::uint64_t grid = (total_blocks + 255U) / 256U;
  if (grid > std::numeric_limits<unsigned int>::max()) {
    throw std::length_error("DFlash Q8_0 to ROCmFP4-fast copy is too large");
  }
  dflash_quantize_q8_0_to_rocmfp4_fast_kernel<<<static_cast<unsigned int>(grid),
                                               256, 0, stream>>>(
      static_cast<const std::uint8_t*>(q8_source),
      static_cast<std::uint8_t*>(fp4_destination), total_blocks);
  SUPERROC_CHECK_LAUNCH("dflash_quantize_q8_0_to_rocmfp4_fast_kernel");
}

// Q8_0 -> Q2_K for the 2-bit shortlist head, one workgroup per 256-value
// superblock, written in the standard ggml block_q2_K layout
// (scales[16], qs[64], d, dmin), scales and minimums 4-bit against the
// superblock d/dmin. Plain (max-min)/3 rounding per 16-value group
// measured a tokens/step drop when served (measured:
// the approximate distribution itself, its confidences included), so
// each group now runs the same trial + least-squares scale/min search
// as the Q4_K copy above, at load-time-only cost. The error weight is
// 1, not x*x: logit mean-squared error tracks plain weight error, and
// host simulation puts the searched copy at rel L2 0.223 vs plain
// 0.277 unweighted (0.236 with x*x weights) on uniform rows.
// kFp32Source reads row-major FP32 rows ffn_down pilot source,
// dequantized on the host from the served setup file's Q6_K) instead of Q8_0 bytes;
// the search and packing below are shared so both copies quantize alike.
template <bool kFp32Source>
__global__ void __launch_bounds__(256) dflash_quantize_to_q2k_kernel(
    const void* __restrict__ source,
    std::uint8_t* __restrict__ destination, uint32_t row_elements) {
  __shared__ float values[256];
  __shared__ std::uint8_t codes[256];
  __shared__ float group_scale[16];
  __shared__ float group_min[16];
  __shared__ std::uint8_t scale_q[16];
  __shared__ std::uint8_t min_q[16];
  __shared__ float super_d[2];
  const uint32_t superblocks_per_row = row_elements / 256U;
  const uint64_t superblock = blockIdx.x;
  const uint64_t row = superblock / superblocks_per_row;
  const uint32_t sb = static_cast<uint32_t>(superblock % superblocks_per_row);
  const uint32_t t = threadIdx.x;
  if constexpr (kFp32Source) {
    values[t] =
        static_cast<const float*>(source)[row * row_elements + sb * 256U + t];
  } else {
    const std::uint8_t* block8 =
        static_cast<const std::uint8_t*>(source) +
        ((row * (row_elements / 32U) + sb * 8U + t / 32U) * 34U);
    __half d8;
    __builtin_memcpy(&d8, block8, sizeof(d8));
    values[t] =
        __half2float(d8) *
        static_cast<float>(static_cast<std::int8_t>(block8[2U + t % 32U]));
  }
  __syncthreads();
  if (t < 16U) {
    // ggml's make_qkx scale search over this 16-value group, as in the
    // Q4_K quantizer above (rmin -0.9 step 0.05 over 36 trials,
    // least-squares refit of scale and min per trial), at nmax 3 with
    // unit error weights. One thread per group, load time only.
    const float* x = values + t * 16U;
    float mn = x[0];
    float mx = x[0];
    float sum_x = x[0];
    for (uint32_t j = 1; j < 16U; ++j) {
      mn = fminf(mn, x[j]);
      mx = fmaxf(mx, x[j]);
      sum_x += x[j];
    }
    mn = fminf(mn, 0.0F);
    float scale = 0.0F;
    float best_min = mn;
    if (mx > mn) {
      float iscale = 3.0F / (mx - mn);
      scale = 1.0F / iscale;
      float best_err = 0.0F;
      for (uint32_t j = 0; j < 16U; ++j) {
        const float l =
            fminf(3.0F, fmaxf(0.0F, rintf(iscale * (x[j] - mn))));
        const float diff = scale * l + mn - x[j];
        best_err += diff * diff;
      }
      constexpr float kSumW = 16.0F;
      for (int step = 0; step <= 36; ++step) {
        iscale = (-0.9F + 0.05F * static_cast<float>(step) + 3.0F) /
                 (mx - mn);
        float sum_l = 0.0F;
        float sum_l2 = 0.0F;
        float sum_xl = 0.0F;
        float trial_codes[16];
        for (uint32_t j = 0; j < 16U; ++j) {
          const float l =
              fminf(3.0F, fmaxf(0.0F, rintf(iscale * (x[j] - mn))));
          trial_codes[j] = l;
          sum_l += l;
          sum_l2 += l * l;
          sum_xl += l * x[j];
        }
        const float denom = kSumW * sum_l2 - sum_l * sum_l;
        if (denom > 0.0F) {
          float this_scale = (kSumW * sum_xl - sum_x * sum_l) / denom;
          float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
          if (this_min > 0.0F) {
            this_min = 0.0F;
            this_scale = sum_xl / sum_l2;
          }
          if (this_scale >= 0.0F) {
            float err = 0.0F;
            for (uint32_t j = 0; j < 16U; ++j) {
              const float diff = this_scale * trial_codes[j] + this_min - x[j];
              err += diff * diff;
            }
            if (err < best_err) {
              best_err = err;
              scale = this_scale;
              best_min = this_min;
            }
          }
        }
      }
    }
    group_scale[t] = scale;
    group_min[t] = -best_min;
  }
  __syncthreads();
  if (t == 0U) {
    float max_scale = 0.0F;
    float max_min = 0.0F;
    for (uint32_t j = 0; j < 16U; ++j) {
      max_scale = fmaxf(max_scale, group_scale[j]);
      max_min = fmaxf(max_min, group_min[j]);
    }
    const float d = __half2float(__float2half(max_scale / 15.0F));
    const float dmin = __half2float(__float2half(max_min / 15.0F));
    super_d[0] = d;
    super_d[1] = dmin;
    for (uint32_t j = 0; j < 16U; ++j) {
      scale_q[j] = static_cast<std::uint8_t>(
          d > 0.0F ? fminf(15.0F, rintf(group_scale[j] / d)) : 0.0F);
      min_q[j] = static_cast<std::uint8_t>(
          dmin > 0.0F ? fminf(15.0F, rintf(group_min[j] / dmin)) : 0.0F);
    }
  }
  __syncthreads();
  const uint32_t group = t / 16U;
  const float effective_scale = super_d[0] * static_cast<float>(scale_q[group]);
  const float effective_min = super_d[1] * static_cast<float>(min_q[group]);
  const float q = effective_scale > 0.0F
                      ? rintf((values[t] + effective_min) / effective_scale)
                      : 0.0F;
  codes[t] = static_cast<std::uint8_t>(fminf(3.0F, fmaxf(0.0F, q)));
  __syncthreads();
  std::uint8_t* out = destination + superblock * 84U;
  if (t < 16U) {
    out[t] = static_cast<std::uint8_t>(
        scale_q[t] | static_cast<std::uint8_t>(min_q[t] << 4U));
  }
  if (t < 64U) {
    const uint32_t n = t / 32U;
    const uint32_t l = t % 32U;
    std::uint8_t byte = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) {
      byte = static_cast<std::uint8_t>(
          byte | static_cast<std::uint8_t>(
                     codes[128U * n + 32U * j + l] << (2U * j)));
    }
    out[16U + t] = byte;
  }
  if (t == 0U) {
    const __half d = __float2half(super_d[0]);
    const __half dmin = __float2half(super_d[1]);
    __builtin_memcpy(out + 80U, &d, sizeof(d));
    __builtin_memcpy(out + 82U, &dmin, sizeof(dmin));
  }
}

void LaunchDFlashQuantizeQ8_0ToQ2K(const void* q8_source, void* q2k_destination,
                                   std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream) {
  if (q8_source == nullptr || q2k_destination == nullptr || rows == 0 ||
      row_elements == 0 || row_elements % 256U != 0) {
    throw std::invalid_argument(
        "DFlash Q8_0 to Q2_K head copy needs rows of whole Q2_K superblocks");
  }
  const std::uint64_t superblocks =
      static_cast<std::uint64_t>(rows) * (row_elements / 256U);
  if (superblocks > std::numeric_limits<unsigned int>::max()) {
    throw std::length_error("DFlash Q8_0 to Q2_K head copy is too large");
  }
  dflash_quantize_to_q2k_kernel<false><<<static_cast<unsigned int>(superblocks),
                                          256, 0, stream>>>(
      q8_source, static_cast<std::uint8_t*>(q2k_destination), row_elements);
  SUPERROC_CHECK_LAUNCH("dflash_quantize_q8_0_to_q2k_kernel");
}

void LaunchDFlashQuantizeFp32ToQ2K(const void* fp32_source,
                                   void* q2k_destination,
                                   std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream) {
  if (fp32_source == nullptr || q2k_destination == nullptr || rows == 0 ||
      row_elements == 0 || row_elements % 256U != 0) {
    throw std::invalid_argument(
        "DFlash FP32 to Q2_K copy needs rows of whole Q2_K superblocks");
  }
  const std::uint64_t superblocks =
      static_cast<std::uint64_t>(rows) * (row_elements / 256U);
  if (superblocks > std::numeric_limits<unsigned int>::max()) {
    throw std::length_error("DFlash FP32 to Q2_K copy is too large");
  }
  dflash_quantize_to_q2k_kernel<true><<<static_cast<unsigned int>(superblocks),
                                       256, 0, stream>>>(
      fp32_source, static_cast<std::uint8_t*>(q2k_destination), row_elements);
  SUPERROC_CHECK_LAUNCH("dflash_quantize_fp32_to_q2k_kernel");
}

// The 2-bit head GEMV, in the small-batch K-quant GEMMs' shape
// (small_batch_gemm.hpp): a workgroup of 8 waves takes 32 vocabulary
// rows (4 per wave), the hidden rows are staged in LDS in 16-element
// sub-blocks - exactly Q2_K's scale groups - as float4s, and each lane
// owns one sub-block per K tile, decoding its rows' 2-bit values once
// for every proposal row. The affine minimum folds in through the
// staged sub-block activation sums, so the inner loop is one FMA per
// element. Per-lane sums reduce once at the end. (Two simpler forms
// measured 8.6 and 5.6 ms when served shape: wave-per-vocab-row reads
// of the hidden rows from L2, then per-superblock wave reductions with
// scalar LDS loads.)
__global__ void __launch_bounds__(256) dflash_q2k_head_gemv_kernel(
    const std::uint8_t* __restrict__ head, const float* __restrict__ hidden,
    float* __restrict__ logits, uint32_t rows, uint32_t vocab_size,
    uint32_t hidden_size) {
  constexpr uint32_t kMaxRows = 8;
  constexpr uint32_t kRowsPerWave = 4;
  constexpr uint32_t kSubsPerTile = 32;
  constexpr uint32_t kStride = 16 + 4;
  __shared__ float staged_x[kMaxRows][kSubsPerTile][kStride];
  __shared__ float staged_sums[kMaxRows][kSubsPerTile];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % 32U;
  const uint32_t wave = tid / 32U;
  const uint32_t row_base = (blockIdx.x * 8U + wave) * kRowsPerWave;
  const uint32_t superblocks = hidden_size / 256U;
  const uint32_t num_sub = hidden_size / 16U;
  float sums[kRowsPerWave][kMaxRows] = {};
  for (uint32_t tile_base = 0; tile_base < num_sub;
       tile_base += kSubsPerTile) {
    for (uint32_t flat = tid; flat < rows * kSubsPerTile; flat += blockDim.x) {
      const uint32_t token = flat / kSubsPerTile;
      const uint32_t sub = flat % kSubsPerTile;
      const uint32_t source_sub = tile_base + sub;
      float total = 0.0F;
#pragma unroll
      for (uint32_t group = 0; group < 4U; ++group) {
        float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
        if (source_sub < num_sub) {
          value = *reinterpret_cast<const float4*>(
              hidden + static_cast<uint64_t>(token) * hidden_size +
              source_sub * 16U + group * 4U);
        }
        *reinterpret_cast<float4*>(&staged_x[token][sub][group * 4U]) = value;
        total += value.x + value.y + value.z + value.w;
      }
      staged_sums[token][sub] = total;
    }
    __syncthreads();
    const uint32_t sub = tile_base + lane;
    if (sub < num_sub) {
      const uint32_t il = sub % 16U;
      const uint32_t shift = ((il / 2U) & 3U) * 2U;
      const uint32_t qs_offset = 16U + 32U * (il / 8U) + 16U * (il & 1U);
      uint32_t qw[kRowsPerWave][4];
      float dl[kRowsPerWave];
      float ml[kRowsPerWave];
#pragma unroll
      for (uint32_t r = 0; r < kRowsPerWave; ++r) {
        const uint32_t vocab_row = row_base + r;
        const uint32_t safe_row =
            vocab_row < vocab_size ? vocab_row : vocab_size - 1U;
        const std::uint8_t* block =
            head +
            (static_cast<uint64_t>(safe_row) * superblocks + sub / 16U) *
                84U;
        __half d_half;
        __half dmin_half;
        __builtin_memcpy(&d_half, block + 80U, sizeof(d_half));
        __builtin_memcpy(&dmin_half, block + 82U, sizeof(dmin_half));
        const uint32_t sc = block[il];
        dl[r] = __half2float(d_half) * static_cast<float>(sc & 0xFU);
        ml[r] = __half2float(dmin_half) * static_cast<float>(sc >> 4U);
        const auto* words =
            reinterpret_cast<const uint32_t*>(block + qs_offset);
#pragma unroll
        for (uint32_t group = 0; group < 4U; ++group) {
          qw[r][group] = words[group];
        }
      }
#pragma unroll
      for (uint32_t group = 0; group < 4U; ++group) {
        float wq[kRowsPerWave][4];
#pragma unroll
        for (uint32_t r = 0; r < kRowsPerWave; ++r) {
#pragma unroll
          for (uint32_t t = 0; t < 4U; ++t) {
            wq[r][t] =
                dl[r] * static_cast<float>(
                            (qw[r][group] >> (t * 8U + shift)) & 3U);
          }
        }
#pragma unroll
        for (uint32_t token = 0; token < kMaxRows; ++token) {
          if (token < rows) {
            const float4 xv = *reinterpret_cast<const float4*>(
                &staged_x[token][lane][group * 4U]);
#pragma unroll
            for (uint32_t r = 0; r < kRowsPerWave; ++r) {
              sums[r][token] = __builtin_fmaf(
                  wq[r][0], xv.x,
                  __builtin_fmaf(
                      wq[r][1], xv.y,
                      __builtin_fmaf(wq[r][2], xv.z,
                                     __builtin_fmaf(wq[r][3], xv.w,
                                                    sums[r][token]))));
            }
          }
        }
      }
#pragma unroll
      for (uint32_t token = 0; token < kMaxRows; ++token) {
        if (token < rows) {
          const float x_sum = staged_sums[token][lane];
#pragma unroll
          for (uint32_t r = 0; r < kRowsPerWave; ++r) {
            sums[r][token] -= ml[r] * x_sum;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWave; ++r) {
#pragma unroll
    for (uint32_t token = 0; token < kMaxRows; ++token) {
      if (token < rows) {
        float total = sums[r][token];
#pragma unroll
        for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
          total += __shfl_xor(total, offset, 32);
        }
        const uint32_t vocab_row = row_base + r;
        if (lane == 0U && vocab_row < vocab_size) {
          logits[static_cast<uint64_t>(token) * vocab_size + vocab_row] =
              total;
        }
      }
    }
  }
}

void LaunchDFlashQ2KHeadGemv(const void* q2k_head, const float* hidden,
                             float* logits, std::uint32_t rows,
                             std::uint32_t vocab_size,
                             std::uint32_t hidden_size, hipStream_t stream) {
  if (q2k_head == nullptr || hidden == nullptr || logits == nullptr ||
      rows == 0 || rows > 8U || vocab_size == 0 || hidden_size == 0 ||
      hidden_size % 256U != 0) {
    throw std::invalid_argument("invalid DFlash Q2_K head GEMV shape");
  }
  constexpr std::uint32_t kThreads = 256;
  constexpr std::uint32_t kTileRows = 32;
  const std::uint32_t blocks = (vocab_size + kTileRows - 1U) / kTileRows;
  dflash_q2k_head_gemv_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(q2k_head), hidden, logits, rows,
      vocab_size, hidden_size);
  SUPERROC_CHECK_LAUNCH("dflash_q2k_head_gemv_kernel");
}

// int8 WMMA form of the 2-bit head GEMV. The FP32 form above streams the
// 151 MB served copy at only ~100 GB/s because decoding 2-bit values into
// FP32 FMAs is instruction-bound; here each 2-bit code times its 4-bit
// group scale (at most 45) becomes one byte of the WMMA B operand, and
// the A operand is the activation row quantized per 32 values, so a
// chained pair of 16x16x16 WMMAs covers one 32-value block. The affine
// minimum term keeps the exact FP32 activation sums per 16 values.
// Wave layout (gfx11 wave32 WMMA): lane & 15 is the weight row inside
// the 16-row tile (and the activation row whose 16 int8 values the lane
// presents); accumulator element i of a lane belongs to activation row
// 2i + (lane >> 4), so i < 4 covers the 8 proposal rows this launcher
// accepts. Per-row scales and sums are stored in that same order
// (slot (r & 1) * 8 + (r >> 1) inside each block of 16), so one float4
// load gives a lane its four rows' values. The weights stay in the
// standard per-row Q2_K layout the FP32 form reads; a lane gathers its
// row's half-superblock with 4-byte-aligned word loads (superblocks are
// 84 bytes, never 16-byte aligned).
using DFlashI32x4 =
    __attribute__((__vector_size__(4 * sizeof(int)))) int;
using DFlashI32x8 =
    __attribute__((__vector_size__(8 * sizeof(int)))) int;
using DFlashU16x8 =
    __attribute__((__vector_size__(8 * sizeof(unsigned short))))
    unsigned short;

__device__ __forceinline__ DFlashI32x8 DFlashWmmaIu8(DFlashI32x4 a,
                                                     DFlashI32x4 b,
                                                     DFlashI32x8 c) {
  return SR_WMMA_I8(true, a, true, b, c,
                                                    false);
}

// Bytes (codes <= 3) of x times sc (<= 15) per byte: each u16 lane holds
// two code bytes and each product stays below 256, so the pairwise u16
// multiply cannot carry between bytes.
__device__ __forceinline__ DFlashI32x4 DFlashQ2Scaled(DFlashI32x4 x,
                                                       std::uint32_t sc) {
  DFlashU16x8 u;
  __builtin_memcpy(&u, &x, sizeof(u));
  u = u * static_cast<unsigned short>(sc);
  DFlashI32x4 y;
  __builtin_memcpy(&y, &u, sizeof(y));
  return y;
}

// Per-32 int8 quantization of the FP32 proposal rows into WMMA tiles:
// qa[(b * 32 + r) * 16 + k] is activation row r (0..15, zero-padded past
// `rows`), 32-block b, value k of its first 16; the second 16 sit at
// qa[(b * 32 + 16 + r) * 16 + k]. qs / xs16 use the slot order above.
__global__ void __launch_bounds__(256) dflash_q2k_quant_act_kernel(
    const float* __restrict__ hidden, std::int8_t* __restrict__ qa,
    float* __restrict__ qs, float* __restrict__ xs16, uint32_t rows,
    uint32_t hidden_size) {
  const uint32_t nb = hidden_size / 32U;
  const uint32_t wid = blockIdx.x * 8U + threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  if (wid >= 16U * nb) {
    return;
  }
  const uint32_t b = wid % nb;
  const uint32_t r = wid / nb;
  const float v = r < rows
                      ? hidden[static_cast<uint64_t>(r) * hidden_size +
                               b * 32U + lane]
                      : 0.0F;
  float s16 = v;
#pragma unroll
  for (uint32_t o = 8U; o > 0U; o >>= 1U) {
    s16 += __shfl_xor(s16, o, 32);
  }
  float mx = fabsf(v);
#pragma unroll
  for (uint32_t o = 16U; o > 0U; o >>= 1U) {
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  }
  const float inv = mx > 0.0F ? 127.0F / mx : 0.0F;
  qa[(static_cast<uint64_t>(b * 32U + r + (lane >> 4U) * 16U)) * 16U +
     (lane & 15U)] = static_cast<std::int8_t>(__float2int_rn(v * inv));
  const uint32_t half_in_block = (r & 1U) * 8U + (r >> 1U);
  if (lane == 0U) {
    qs[b * 16U + half_in_block] = mx > 0.0F ? mx / 127.0F : 0.0F;
  }
  if ((lane & 15U) == 0U) {
    xs16[(2U * b + (lane >> 4U)) * 16U + half_in_block] = s16;
  }
}

__global__ void __launch_bounds__(192) dflash_q2k_head_gemv_wmma_kernel(
    const std::uint8_t* __restrict__ head,
    const DFlashI32x4* __restrict__ qa, const float* __restrict__ qs,
    const float* __restrict__ xs16, float* __restrict__ logits,
    uint32_t rows, uint32_t vocab_size, uint32_t hidden_size) {
  constexpr uint32_t kWaves = 6;
  constexpr uint32_t kTiles = 2;
  constexpr uint32_t kMaxI = 4;
  const uint32_t wave = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  const uint32_t c16 = lane & 15U;
  const uint32_t half = lane >> 4U;
  const uint32_t r0 = blockIdx.x * 16U * kTiles;
  const uint32_t nsb = hidden_size / 256U;
  float acc[kTiles][kMaxI] = {};
  const DFlashI32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x03030303;
  for (uint32_t u = wave; u < nsb * 2U; u += kWaves) {
    const uint32_t sbk = u >> 1U;
    const uint32_t n = u & 1U;
    DFlashI32x4 q0[kTiles];
    DFlashI32x4 q1[kTiles];
    std::uint32_t sw0[kTiles];
    std::uint32_t sw1[kTiles];
    std::uint32_t dw[kTiles];
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      const uint32_t vocab_row = r0 + 16U * t + c16;
      const uint32_t safe_row =
          vocab_row < vocab_size ? vocab_row : vocab_size - 1U;
      const std::uint8_t* block =
          head + (static_cast<uint64_t>(safe_row) * nsb + sbk) * 84U;
      const auto* words =
          reinterpret_cast<const std::uint32_t*>(block + 16U + 32U * n);
      __builtin_memcpy(&q0[t], words, sizeof(q0[t]));
      __builtin_memcpy(&q1[t], words + 4U, sizeof(q1[t]));
      const auto* scales =
          reinterpret_cast<const std::uint32_t*>(block + 8U * n);
      sw0[t] = scales[0];
      sw1[t] = scales[1];
      dw[t] = *reinterpret_cast<const std::uint32_t*>(block + 80U);
    }
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) {
      const uint32_t b = sbk * 8U + 4U * n + j;
      const DFlashI32x4 a0 = qa[b * 32U + c16];
      const DFlashI32x4 a1 = qa[b * 32U + 16U + c16];
      const float4 sa4 = *reinterpret_cast<const float4*>(
          qs + b * 16U + half * 8U);
      const float4 xa4 = *reinterpret_cast<const float4*>(
          xs16 + 2U * b * 16U + half * 8U);
      const float4 xb4 = *reinterpret_cast<const float4*>(
          xs16 + (2U * b + 1U) * 16U + half * 8U);
      const float sa[kMaxI] = {sa4.x, sa4.y, sa4.z, sa4.w};
      const float xa[kMaxI] = {xa4.x, xa4.y, xa4.z, xa4.w};
      const float xb[kMaxI] = {xb4.x, xb4.y, xb4.z, xb4.w};
#pragma unroll
      for (uint32_t t = 0; t < kTiles; ++t) {
        const std::uint32_t swj = j < 2U ? sw0[t] : sw1[t];
        const std::uint32_t sc0 = (swj >> (16U * (j & 1U))) & 0xFFU;
        const std::uint32_t sc1 = (swj >> (16U * (j & 1U) + 8U)) & 0xFFU;
        __half d_half;
        __half dmin_half;
        const std::uint16_t d_bits =
            static_cast<std::uint16_t>(dw[t] & 0xFFFFU);
        const std::uint16_t dmin_bits =
            static_cast<std::uint16_t>(dw[t] >> 16U);
        __builtin_memcpy(&d_half, &d_bits, sizeof(d_half));
        __builtin_memcpy(&dmin_half, &dmin_bits, sizeof(dmin_half));
        const float d = __half2float(d_half);
        const float dmin = __half2float(dmin_half);
        const float m0 = dmin * static_cast<float>(sc0 >> 4U);
        const float m1 = dmin * static_cast<float>(sc1 >> 4U);
        const DFlashI32x4 w0 =
            DFlashQ2Scaled((q0[t] >> (2 * static_cast<int>(j))) & mask,
                           sc0 & 15U);
        const DFlashI32x4 w1 =
            DFlashQ2Scaled((q1[t] >> (2 * static_cast<int>(j))) & mask,
                           sc1 & 15U);
        DFlashI32x8 c = DFlashWmmaIu8(a0, w0, z);
        c = DFlashWmmaIu8(a1, w1, c);
#pragma unroll
        for (uint32_t i = 0; i < kMaxI; ++i) {
          acc[t][i] += d * sa[i] * static_cast<float>(c[i]) -
                       (m0 * xa[i] + m1 * xb[i]);
        }
      }
    }
  }
  __shared__ float red[kWaves][kTiles][kMaxI * 2U][16];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (uint32_t i = 0; i < kMaxI; ++i) {
      red[wave][t][2U * i + half][c16] = acc[t][i];
    }
  }
  __syncthreads();
  for (uint32_t e = threadIdx.x; e < kTiles * kMaxI * 2U * 16U;
       e += kWaves * 32U) {
    const uint32_t t = e / (kMaxI * 2U * 16U);
    const uint32_t tr = (e / 16U) % (kMaxI * 2U);
    const uint32_t c = e % 16U;
    const uint32_t col = r0 + 16U * t + c;
    if (tr < rows && col < vocab_size) {
      float sum = 0.0F;
#pragma unroll
      for (uint32_t w = 0; w < kWaves; ++w) {
        sum += red[w][t][tr][c];
      }
      logits[static_cast<uint64_t>(tr) * vocab_size + col] = sum;
    }
  }
}

std::size_t DFlashQ2KWmmaScratchBytes(std::uint32_t hidden_size) noexcept {
  const std::size_t nb = hidden_size / 32U;
  return nb * (32U * 16U + 16U * sizeof(float) + 32U * sizeof(float));
}

void LaunchDFlashQ2KHeadGemvWmma(const void* q2k_head, const float* hidden,
                                 float* logits, std::uint32_t rows,
                                 std::uint32_t vocab_size,
                                 std::uint32_t hidden_size, void* scratch,
                                 std::size_t scratch_bytes,
                                 hipStream_t stream) {
  if (q2k_head == nullptr || hidden == nullptr || logits == nullptr ||
      scratch == nullptr || rows == 0 || rows > 8U || vocab_size == 0 ||
      hidden_size == 0 || hidden_size % 256U != 0 ||
      scratch_bytes < DFlashQ2KWmmaScratchBytes(hidden_size)) {
    throw std::invalid_argument("invalid DFlash Q2_K WMMA head GEMV shape");
  }
  const std::uint32_t nb = hidden_size / 32U;
  auto* qa = static_cast<std::int8_t*>(scratch);
  auto* qs = reinterpret_cast<float*>(qa + static_cast<std::size_t>(nb) *
                                               32U * 16U);
  float* xs16 = qs + static_cast<std::size_t>(nb) * 16U;
  const std::uint32_t quant_waves = 16U * nb;
  dflash_q2k_quant_act_kernel<<<(quant_waves + 7U) / 8U, 256, 0, stream>>>(
      hidden, qa, qs, xs16, rows, hidden_size);
  SUPERROC_CHECK_LAUNCH("dflash_q2k_quant_act_kernel");
  constexpr std::uint32_t kThreads = 192;
  constexpr std::uint32_t kTileRows = 32;
  const std::uint32_t blocks = (vocab_size + kTileRows - 1U) / kTileRows;
  dflash_q2k_head_gemv_wmma_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(q2k_head),
      reinterpret_cast<const DFlashI32x4*>(qa), qs, xs16, logits, rows,
      vocab_size, hidden_size);
  SUPERROC_CHECK_LAUNCH("dflash_q2k_head_gemv_wmma_kernel");
}

__global__ void dflash_grouped_dynamic_conv_kernel(
    const float* __restrict__ input,
    const float* __restrict__ dynamic_coefficients,
    const float* __restrict__ base_kernel, float* __restrict__ output,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t kernel_size,
    uint32_t group_size, uint32_t side) {
  const uint64_t index =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t total = static_cast<uint64_t>(num_tokens) * hidden_size;
  if (index >= total) {
    return;
  }

  const uint32_t token = index / hidden_size;
  const uint32_t channel = index % hidden_size;
  const uint32_t groups = hidden_size / group_size;
  const uint32_t group = channel / group_size;
  const uint32_t coefficients_per_token = 2U * kernel_size * groups;

  float sum = 0.0F;
  for (uint32_t tap = 0; tap < kernel_size; ++tap) {
    if (token < tap) {
      continue;
    }
    const uint64_t dynamic_index =
        static_cast<uint64_t>(token) * coefficients_per_token +
        (side * kernel_size + tap) * groups + group;
    const uint64_t base_index =
        static_cast<uint64_t>(side * kernel_size + tap) * hidden_size + channel;
    const uint64_t input_index =
        static_cast<uint64_t>(token - tap) * hidden_size + channel;
    sum += (base_kernel[base_index] + dynamic_coefficients[dynamic_index]) *
           input[input_index];
  }
  output[index] = sum;
}

__global__ void dflash_silu_mul_kernel(float* __restrict__ gate,
                                       const float* __restrict__ up,
                                       uint32_t total_elements) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elements)
    return;

  const float g = gate[idx];
  const float silu_g = g / (1.0F + expf(-g));
  gate[idx] = silu_g * up[idx];
}

// Coalesced QK loads and shared K/V reads for adjacent query heads. Each
// head retains its original dot-product and 256-thread softmax reduction.
template<uint32_t QueryHeads, bool Causal = false>
__global__ void dflash_noncausal_attention_wave_kernel(
    const float* __restrict__ q, const float* __restrict__ injected_k,
    const float* __restrict__ injected_v, const float* __restrict__ block_k,
    const float* __restrict__ block_v, float* __restrict__ out,
    uint32_t current_pos, uint32_t history_length, uint32_t block_count,
    uint32_t sliding_window, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, float scale, uint32_t history_capacity,
    const uint32_t* __restrict__ d_current_pos) {
  // Graph-captured form: the position (and with it the history length,
  // which the executor keeps equal) comes from device memory.
  if (d_current_pos != nullptr) {
    current_pos = *d_current_pos;
    history_length = current_pos;
  }
  constexpr uint32_t kPrefetch = 32;
  const uint32_t tok = blockIdx.x, h = blockIdx.y * QueryHeads;
  if (tok >= block_count || h + QueryHeads > num_q_heads)
    return;
  const uint32_t kv_h = h / (num_q_heads / num_kv_heads),
                 q_dim = num_q_heads * head_dim,
                 kv_dim = num_kv_heads * head_dim;
  const uint32_t query_position = current_pos + tok;
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count = history_length > history_start
                                     ? history_length - history_start
                                     : 0U,
                 total_k = history_count + block_count;
  const float4* q_vec = reinterpret_cast<const float4*>(
      q + uint64_t(tok) * q_dim + uint64_t(h) * head_dim);
  const uint32_t num_vec = head_dim / 4U, lane = threadIdx.x & 31U,
                 wave = threadIdx.x >> 5U, waves = blockDim.x >> 5U;
  extern __shared__ float scores[];
  __shared__ float reduce[QueryHeads][256];
  for (uint32_t local = wave; local < history_count; local += waves) {
    const uint32_t position = history_start + local;
    const float4* key = reinterpret_cast<const float4*>(
        injected_k + uint64_t(position % history_capacity) * kv_dim +
        uint64_t(kv_h) * head_dim);
    float dot[QueryHeads] = {};
    for (uint32_t d = lane; d < num_vec; d += 32U) {
      const float4 kv = key[d];
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g) {
        const float4 qv = q_vec[g * num_vec + d];
        dot[g] += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        dot[g] += __shfl_xor(dot[g], offset);
    }
    if (lane == 0) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        scores[g * total_k + local] = query_position - position < sliding_window
                                          ? dot[g] * scale
                                          : -1e20F;
    }
  }
  for (uint32_t p = wave; p < block_count; p += waves) {
    const float4* key = reinterpret_cast<const float4*>(
        block_k + uint64_t(p) * kv_dim + uint64_t(kv_h) * head_dim);
    float dot[QueryHeads] = {};
    for (uint32_t d = lane; d < num_vec; d += 32U) {
      const float4 kv = key[d];
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g) {
        const float4 qv = q_vec[g * num_vec + d];
        dot[g] += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        dot[g] += __shfl_xor(dot[g], offset);
    }
    if (lane == 0) {
      const uint32_t key_position = current_pos + p;
      const uint32_t distance = query_position > key_position
                                    ? query_position - key_position
                                    : key_position - query_position;
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        scores[g * total_k + history_count + p] =
            (!Causal || p <= tok) && distance < sliding_window
                ? dot[g] * scale : -1e20F;
    }
  }
  __syncthreads();
  float maxima[QueryHeads];
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g)
    maxima[g] = -1e20F;
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      maxima[g] = fmaxf(maxima[g], scores[g * total_k + p]);
  }
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g)
    reduce[g][threadIdx.x] = maxima[g];
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        reduce[g][threadIdx.x] =
            fmaxf(reduce[g][threadIdx.x], reduce[g][threadIdx.x + stride]);
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g)
    maxima[g] = reduce[g][0];
  __syncthreads();
  float sums[QueryHeads] = {};
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g) {
      const float e = expf(scores[g * total_k + p] - maxima[g]);
      scores[g * total_k + p] = e;
      sums[g] += e;
    }
  }
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g)
    reduce[g][threadIdx.x] = sums[g];
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        reduce[g][threadIdx.x] += reduce[g][threadIdx.x + stride];
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g)
    sums[g] = 1.f / (reduce[g][0] + 1e-9F);
  __syncthreads();
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      scores[g * total_k + p] *= sums[g];
  }
  __syncthreads();
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc[QueryHeads] = {};
    uint32_t slot = history_count > 0 ? history_start % history_capacity : 0;
    // Issue independent value loads together, then retain the original
    // ascending-key FMA sequence. Advancing the ring slot avoids a division
    // for every value without changing the persistent KV layout.
    uint32_t local = 0;
    for (; history_count - local >= kPrefetch; local += kPrefetch) {
      float values[kPrefetch];
#pragma unroll
      for (unsigned i = 0; i < kPrefetch; ++i) {
        values[i] =
            injected_v[uint64_t(slot) * kv_dim + uint64_t(kv_h) * head_dim + d];
        slot = slot + 1 == history_capacity ? 0 : slot + 1;
      }
#pragma unroll
      for (unsigned i = 0; i < kPrefetch; ++i) {
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          acc[g] += scores[g * total_k + local + i] * values[i];
      }
    }
    for (; local < history_count; ++local) {
      const float value =
          injected_v[uint64_t(slot) * kv_dim + uint64_t(kv_h) * head_dim + d];
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        acc[g] += scores[g * total_k + local] * value;
      slot = slot + 1 == history_capacity ? 0 : slot + 1;
    }
    for (uint32_t p = 0; p < block_count; ++p) {
      const float value =
          block_v[uint64_t(p) * kv_dim + uint64_t(kv_h) * head_dim + d];
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        acc[g] += scores[g * total_k + history_count + p] * value;
    }
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      out[uint64_t(tok) * q_dim + uint64_t(h + g) * head_dim + d] = acc[g];
  }
}

// Largest workgroup LDS allocation on gfx1151: dynamic plus static bytes.
constexpr std::size_t kDFlashMaxSharedBytes = 64U * 1024U;
// The tiled route holds head_dim / 256 value accumulators per thread.
constexpr uint32_t kDFlashTiledMaxDimsPerThread = 4;

// Long-history form of the wave kernel. The wave kernel keeps one LDS score
// per attended key, so a drafter without a sliding window (DSpark: the window
// falls back to the context length) cannot launch once history_count +
// block_count exceeds the workgroup's 64 KiB. Here only one tile of scores is
// resident: each tile keeps the wave kernel's per-key dot products and
// 256-thread reductions, and an online softmax rescales the running sum and
// value accumulators whenever a later tile raises the maximum. Block keys are
// always visible, so the final maximum is finite and any all-masked tile
// before it is multiplied out by its correction of exp(-1e20 - max) = 0.
template<uint32_t QueryHeads>
__global__ void dflash_noncausal_attention_tiled_kernel(
    const float* __restrict__ q, const float* __restrict__ injected_k,
    const float* __restrict__ injected_v, const float* __restrict__ block_k,
    const float* __restrict__ block_v, float* __restrict__ out,
    uint32_t current_pos, uint32_t history_length, uint32_t block_count,
    uint32_t sliding_window, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, float scale, uint32_t history_capacity,
    uint32_t tile_keys) {
  constexpr uint32_t kPrefetch = 32;
  const uint32_t tok = blockIdx.x, h = blockIdx.y * QueryHeads;
  if (tok >= block_count || h + QueryHeads > num_q_heads)
    return;
  const uint32_t kv_h = h / (num_q_heads / num_kv_heads),
                 q_dim = num_q_heads * head_dim,
                 kv_dim = num_kv_heads * head_dim;
  const uint32_t query_position = current_pos + tok;
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count = history_length > history_start
                                     ? history_length - history_start
                                     : 0U,
                 total_k = history_count + block_count;
  const float4* q_vec = reinterpret_cast<const float4*>(
      q + uint64_t(tok) * q_dim + uint64_t(h) * head_dim);
  const uint32_t num_vec = head_dim / 4U, lane = threadIdx.x & 31U,
                 wave = threadIdx.x >> 5U, waves = blockDim.x >> 5U;
  extern __shared__ float scores[];
  __shared__ float reduce[QueryHeads][256];
  float running_max[QueryHeads], running_sum[QueryHeads];
  float acc[kDFlashTiledMaxDimsPerThread][QueryHeads];
#pragma unroll
  for (unsigned g = 0; g < QueryHeads; ++g) {
    running_max[g] = -1e20F;
    running_sum[g] = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < kDFlashTiledMaxDimsPerThread; ++i)
      acc[i][g] = 0.0F;
  }
  for (uint32_t tile_start = 0; tile_start < total_k; tile_start += tile_keys) {
    const uint32_t tile_count = min(tile_keys, total_k - tile_start);
    for (uint32_t local = wave; local < tile_count; local += waves) {
      const uint32_t key_index = tile_start + local;
      const float* key_row;
      bool visible;
      if (key_index < history_count) {
        const uint32_t position = history_start + key_index;
        key_row = injected_k + uint64_t(position % history_capacity) * kv_dim;
        visible = query_position - position < sliding_window;
      } else {
        const uint32_t p = key_index - history_count;
        key_row = block_k + uint64_t(p) * kv_dim;
        const uint32_t key_position = current_pos + p;
        const uint32_t distance = query_position > key_position
                                      ? query_position - key_position
                                      : key_position - query_position;
        visible = distance < sliding_window;
      }
      const float4* key =
          reinterpret_cast<const float4*>(key_row + uint64_t(kv_h) * head_dim);
      float dot[QueryHeads] = {};
      for (uint32_t d = lane; d < num_vec; d += 32U) {
        const float4 kv = key[d];
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g) {
          const float4 qv = q_vec[g * num_vec + d];
          dot[g] +=
              (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
        }
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          dot[g] += __shfl_xor(dot[g], offset);
      }
      if (lane == 0) {
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          scores[g * tile_keys + local] = visible ? dot[g] * scale : -1e20F;
      }
    }
    __syncthreads();
    float maxima[QueryHeads];
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      maxima[g] = -1e20F;
    for (uint32_t p = threadIdx.x; p < tile_count; p += blockDim.x) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        maxima[g] = fmaxf(maxima[g], scores[g * tile_keys + p]);
    }
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      reduce[g][threadIdx.x] = maxima[g];
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) {
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          reduce[g][threadIdx.x] =
              fmaxf(reduce[g][threadIdx.x], reduce[g][threadIdx.x + stride]);
      }
      __syncthreads();
    }
    float correction[QueryHeads];
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g) {
      const float next_max = fmaxf(running_max[g], reduce[g][0]);
      correction[g] = expf(running_max[g] - next_max);
      running_max[g] = next_max;
    }
    __syncthreads();
    float sums[QueryHeads] = {};
    for (uint32_t p = threadIdx.x; p < tile_count; p += blockDim.x) {
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g) {
        const float e = expf(scores[g * tile_keys + p] - running_max[g]);
        scores[g * tile_keys + p] = e;
        sums[g] += e;
      }
    }
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      reduce[g][threadIdx.x] = sums[g];
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) {
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          reduce[g][threadIdx.x] += reduce[g][threadIdx.x + stride];
      }
      __syncthreads();
    }
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      running_sum[g] = running_sum[g] * correction[g] + reduce[g][0];
    // The history keys of this tile, then its block keys, in ascending order.
    const uint32_t tile_history =
        tile_start < history_count
            ? min(history_count, tile_start + tile_count) - tile_start
            : 0U;
#pragma unroll
    for (unsigned i = 0; i < kDFlashTiledMaxDimsPerThread; ++i) {
      const uint32_t d = threadIdx.x + i * blockDim.x;
      if (d >= head_dim)
        continue;
      float tile_acc[QueryHeads] = {};
      uint32_t slot = tile_history > 0
                          ? (history_start + tile_start) % history_capacity
                          : 0U;
      uint32_t local = 0;
      for (; tile_history - local >= kPrefetch; local += kPrefetch) {
        float values[kPrefetch];
#pragma unroll
        for (unsigned j = 0; j < kPrefetch; ++j) {
          values[j] = injected_v[uint64_t(slot) * kv_dim +
                                 uint64_t(kv_h) * head_dim + d];
          slot = slot + 1 == history_capacity ? 0 : slot + 1;
        }
#pragma unroll
        for (unsigned j = 0; j < kPrefetch; ++j) {
#pragma unroll
          for (unsigned g = 0; g < QueryHeads; ++g)
            tile_acc[g] += scores[g * tile_keys + local + j] * values[j];
        }
      }
      for (; local < tile_history; ++local) {
        const float value =
            injected_v[uint64_t(slot) * kv_dim + uint64_t(kv_h) * head_dim + d];
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          tile_acc[g] += scores[g * tile_keys + local] * value;
        slot = slot + 1 == history_capacity ? 0 : slot + 1;
      }
      for (; local < tile_count; ++local) {
        const uint32_t p = tile_start + local - history_count;
        const float value =
            block_v[uint64_t(p) * kv_dim + uint64_t(kv_h) * head_dim + d];
#pragma unroll
        for (unsigned g = 0; g < QueryHeads; ++g)
          tile_acc[g] += scores[g * tile_keys + local] * value;
      }
#pragma unroll
      for (unsigned g = 0; g < QueryHeads; ++g)
        acc[i][g] = acc[i][g] * correction[g] + tile_acc[g];
    }
    // The next tile overwrites the scores this one just read.
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < kDFlashTiledMaxDimsPerThread; ++i) {
    const uint32_t d = threadIdx.x + i * blockDim.x;
    if (d >= head_dim)
      continue;
#pragma unroll
    for (unsigned g = 0; g < QueryHeads; ++g)
      out[uint64_t(tok) * q_dim + uint64_t(h + g) * head_dim + d] =
          acc[i][g] / (running_sum[g] + 1e-9F);
  }
}

// Split-K (flash-decoding) form for long histories. The wave and tiled
// kernels launch block_count x num_q_heads / 2 workgroups (16 for DSpark), and
// each streams its KV head's whole history, so a 26,821-key prompt leaves most
// of the GPU idle while a few workgroups read tens of megabytes each. Here one
// workgroup covers one draft row and the four query heads of one KV head over
// one contiguous key range, and blockIdx.z spreads the ranges across the GPU.
// Each workgroup keeps the tiled kernel's online softmax over its range and
// writes the unnormalised row (running max, running sum, value accumulator) to
// the partial buffers; the combine kernel rescales the ranges to the global
// maximum. Block keys are always visible and sit in the last range, so the
// global maximum is finite and a range whose keys are all masked for a row
// enters with weight exp(-1e20 - max) = 0. Four query rows per workgroup and
// two keys per wave pass measured fastest on gfx1151 (one DSpark layer at
// 26,821 keys: 540 us, against 881 us with sixteen rows per workgroup and
// 4,020 us for the tiled route): wider workgroups hold more Q registers and
// leave fewer loads in flight.
constexpr uint32_t kDFlashSplitThreads = 256;
// Query heads per workgroup: the route needs num_q_heads / num_kv_heads to be
// a multiple of this.
constexpr uint32_t kDFlashSplitQueryHeads = 4;
// float4 Q vectors each lane keeps per query head: head_dim <= 256.
constexpr uint32_t kDFlashSplitMaxVec = 2;
// Keys each wave scores per pass, and V values each thread loads ahead.
constexpr uint32_t kDFlashSplitKeysPerWave = 2;
constexpr uint32_t kDFlashSplitPrefetch = 8;

__global__ void __launch_bounds__(kDFlashSplitThreads)
    dflash_noncausal_attention_split_kernel(
        const float* __restrict__ q, const float* __restrict__ injected_k,
        const float* __restrict__ injected_v, const float* __restrict__ block_k,
        const float* __restrict__ block_v, float* __restrict__ partial_acc,
        float* __restrict__ partial_ml, uint32_t current_pos,
        uint32_t history_length, uint32_t block_count, uint32_t sliding_window,
        uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
        float scale, uint32_t history_capacity, uint32_t keys_per_split,
        uint32_t tile_keys) {
  constexpr uint32_t kHeads = kDFlashSplitQueryHeads;
  constexpr uint32_t kWaves = kDFlashSplitThreads / 32U;
  constexpr uint32_t kKeysPerWave = kDFlashSplitKeysPerWave;
  constexpr uint32_t kPrefetch = kDFlashSplitPrefetch;
  const uint32_t tok = blockIdx.x, h = blockIdx.y * kHeads,
                 split = blockIdx.z;
  const uint32_t kv_h = h / (num_q_heads / num_kv_heads),
                 q_dim = num_q_heads * head_dim,
                 kv_dim = num_kv_heads * head_dim;
  const uint32_t query_position = current_pos + tok;
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count = history_length > history_start
                                     ? history_length - history_start
                                     : 0U,
                 total_k = history_count + block_count;
  const uint32_t key_begin = split * keys_per_split,
                 key_end = min(total_k, key_begin + keys_per_split);
  const uint32_t num_vec = head_dim / 4U, lane = threadIdx.x & 31U,
                 wave = threadIdx.x >> 5U;
  extern __shared__ float scores[];
  __shared__ float wave_stat[kWaves][kHeads];

  float4 q_reg[kHeads][kDFlashSplitMaxVec];
#pragma unroll
  for (unsigned g = 0; g < kHeads; ++g) {
    const float4* q_vec = reinterpret_cast<const float4*>(
        q + uint64_t(tok) * q_dim + uint64_t(h + g) * head_dim);
#pragma unroll
    for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
      const uint32_t d = lane + v * 32U;
      q_reg[g][v] = d < num_vec ? q_vec[d] : make_float4(0.F, 0.F, 0.F, 0.F);
    }
  }
  float running_max[kHeads], running_sum[kHeads], acc[kHeads];
#pragma unroll
  for (unsigned g = 0; g < kHeads; ++g) {
    running_max[g] = -1e20F;
    running_sum[g] = 0.0F;
    acc[g] = 0.0F;
  }
  const uint32_t d_own = threadIdx.x;

  for (uint32_t tile_start = key_begin; tile_start < key_end;
       tile_start += tile_keys) {
    const uint32_t tile_count = min(tile_keys, key_end - tile_start);
    // Each wave scores kKeysPerWave keys per pass, all loads issued before
    // the first dot product.
    for (uint32_t base = wave * kKeysPerWave; base < tile_count;
         base += kWaves * kKeysPerWave) {
      float4 kv[kKeysPerWave][kDFlashSplitMaxVec];
      bool visible[kKeysPerWave];
#pragma unroll
      for (unsigned u = 0; u < kKeysPerWave; ++u) {
        const uint32_t key_index = tile_start + base + u;
        const bool live = base + u < tile_count;
        const float* key_row;
        if (key_index < history_count) {
          const uint32_t position = history_start + key_index;
          key_row =
              injected_k + uint64_t(position % history_capacity) * kv_dim;
          visible[u] = query_position - position < sliding_window;
        } else {
          const uint32_t p = live ? key_index - history_count : 0U;
          key_row = block_k + uint64_t(p) * kv_dim;
          visible[u] = (tok > p ? tok - p : p - tok) < sliding_window;
        }
        const float4* key = reinterpret_cast<const float4*>(
            key_row + uint64_t(kv_h) * head_dim);
#pragma unroll
        for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
          const uint32_t d = lane + v * 32U;
          kv[u][v] = live && d < num_vec ? key[d]
                                         : make_float4(0.F, 0.F, 0.F, 0.F);
        }
      }
      float dot[kKeysPerWave][kHeads];
#pragma unroll
      for (unsigned u = 0; u < kKeysPerWave; ++u) {
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g) {
          float sum = 0.0F;
#pragma unroll
          for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
            const float4 qv = q_reg[g][v];
            sum += (qv.x * kv[u][v].x) + (qv.y * kv[u][v].y) +
                   (qv.z * kv[u][v].z) + (qv.w * kv[u][v].w);
          }
          dot[u][g] = sum;
        }
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (unsigned u = 0; u < kKeysPerWave; ++u) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            dot[u][g] += __shfl_xor(dot[u][g], offset);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (unsigned u = 0; u < kKeysPerWave; ++u) {
          if (base + u >= tile_count)
            continue;
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            scores[g * tile_keys + base + u] =
                visible[u] ? dot[u][g] * scale : -1e20F;
        }
      }
    }
    __syncthreads();

    float tile_max[kHeads];
#pragma unroll
    for (unsigned g = 0; g < kHeads; ++g)
      tile_max[g] = -1e20F;
    for (uint32_t p = threadIdx.x; p < tile_count; p += kDFlashSplitThreads) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        tile_max[g] = fmaxf(tile_max[g], scores[g * tile_keys + p]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        tile_max[g] = fmaxf(tile_max[g], __shfl_xor(tile_max[g], offset));
    }
    if (lane == 0) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        wave_stat[wave][g] = tile_max[g];
    }
    __syncthreads();
    float correction[kHeads];
#pragma unroll
    for (unsigned g = 0; g < kHeads; ++g) {
      float maximum = wave_stat[0][g];
#pragma unroll
      for (unsigned w = 1; w < kWaves; ++w)
        maximum = fmaxf(maximum, wave_stat[w][g]);
      const float next_max = fmaxf(running_max[g], maximum);
      correction[g] = expf(running_max[g] - next_max);
      running_max[g] = next_max;
    }
    __syncthreads();

    float sums[kHeads] = {};
    for (uint32_t p = threadIdx.x; p < tile_count; p += kDFlashSplitThreads) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g) {
        const float e = expf(scores[g * tile_keys + p] - running_max[g]);
        scores[g * tile_keys + p] = e;
        sums[g] += e;
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        sums[g] += __shfl_xor(sums[g], offset);
    }
    if (lane == 0) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        wave_stat[wave][g] = sums[g];
    }
    __syncthreads();
#pragma unroll
    for (unsigned g = 0; g < kHeads; ++g) {
      float total = 0.0F;
#pragma unroll
      for (unsigned w = 0; w < kWaves; ++w)
        total += wave_stat[w][g];
      running_sum[g] = running_sum[g] * correction[g] + total;
    }

    // The history keys of this tile, then its block keys, in ascending order.
    if (d_own < head_dim) {
      const uint32_t tile_history =
          tile_start < history_count
              ? min(history_count, tile_start + tile_count) - tile_start
              : 0U;
      float tile_acc[kHeads] = {};
      uint32_t slot = tile_history > 0
                          ? (history_start + tile_start) % history_capacity
                          : 0U;
      const float* value_column =
          injected_v + uint64_t(kv_h) * head_dim + d_own;
      uint32_t local = 0;
      for (; tile_history - local >= kPrefetch; local += kPrefetch) {
        float values[kPrefetch];
#pragma unroll
        for (unsigned j = 0; j < kPrefetch; ++j) {
          values[j] = value_column[uint64_t(slot) * kv_dim];
          slot = slot + 1 == history_capacity ? 0 : slot + 1;
        }
#pragma unroll
        for (unsigned j = 0; j < kPrefetch; ++j) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            tile_acc[g] += scores[g * tile_keys + local + j] * values[j];
        }
      }
      for (; local < tile_history; ++local) {
        const float value = value_column[uint64_t(slot) * kv_dim];
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g)
          tile_acc[g] += scores[g * tile_keys + local] * value;
        slot = slot + 1 == history_capacity ? 0 : slot + 1;
      }
      for (; local < tile_count; ++local) {
        const uint32_t p = tile_start + local - history_count;
        const float value =
            block_v[uint64_t(p) * kv_dim + uint64_t(kv_h) * head_dim + d_own];
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g)
          tile_acc[g] += scores[g * tile_keys + local] * value;
      }
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g)
        acc[g] = acc[g] * correction[g] + tile_acc[g];
    }
    // The next tile overwrites the scores and statistics this one just read.
    __syncthreads();
  }

#pragma unroll
  for (unsigned g = 0; g < kHeads; ++g) {
    const uint64_t slot_index =
        (uint64_t(split) * block_count + tok) * num_q_heads + h + g;
    if (d_own < head_dim)
      partial_acc[slot_index * head_dim + d_own] = acc[g];
    if (threadIdx.x == 0) {
      partial_ml[slot_index * 2U] = running_max[g];
      partial_ml[slot_index * 2U + 1U] = running_sum[g];
    }
  }
}

// Most key ranges the split route launches per row; the combine kernel holds
// one weight per range in LDS.
constexpr uint32_t kDFlashSplitMaxSplits = 64;

// Rescales every key range of one (draft token, query head) row to the global
// maximum and divides by the combined sum, as the tiled kernel does at the end
// of its single range.
__global__ void dflash_noncausal_attention_split_combine_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_ml,
    float* __restrict__ out, uint32_t block_count, uint32_t num_q_heads,
    uint32_t head_dim, uint32_t splits) {
  const uint32_t tok = blockIdx.x, h = blockIdx.y;
  __shared__ float weight[kDFlashSplitMaxSplits];
  __shared__ float denominator;
  const auto slot_index = [&](uint32_t split) {
    return (uint64_t(split) * block_count + tok) * num_q_heads + h;
  };
  if (threadIdx.x == 0) {
    float maximum = -1e20F;
    for (uint32_t s = 0; s < splits; ++s)
      maximum = fmaxf(maximum, partial_ml[slot_index(s) * 2U]);
    float sum = 0.0F;
    for (uint32_t s = 0; s < splits; ++s) {
      const float w = expf(partial_ml[slot_index(s) * 2U] - maximum);
      weight[s] = w;
      sum += w * partial_ml[slot_index(s) * 2U + 1U];
    }
    denominator = sum + 1e-9F;
  }
  __syncthreads();
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float value = 0.0F;
    for (uint32_t s = 0; s < splits; ++s)
      value += weight[s] * partial_acc[slot_index(s) * head_dim + d];
    out[uint64_t(tok) * num_q_heads * head_dim + uint64_t(h) * head_dim + d] =
        value / denominator;
  }
}

// Rows-shared split-K route: one K/V
// load shared by the block rows. Grid is (num_q_heads / 4, splits) with no
// token dimension: each workgroup owns the four query heads of one KV head
// over one contiguous key range and scores every block row from that single
// K/V stream (Q is re-read per row from L2-hot memory; scores LDS is
// pass-rows x 4 x tile_keys). Rows run in passes of up to four so the
// per-row online-softmax state stays small across workgroup barriers;
// per-row partials match the split kernel bitwise and are written in its
// exact (split * block_count + tok) layout, so the existing combine kernel
// merges them unchanged. Block keys are visible to every row (the same
// symmetric window the split kernel applies); history masking is per row
// only at the window edge.
constexpr uint32_t kDFlashSplitRowsMaxRows = 8;
// Rows each pass of the kernel below scores together; four keeps the
// per-row running state (max, sum, accumulator, rescale) small.
constexpr uint32_t kDFlashSplitRowsPassRows = 4;
// Score keys per workgroup tile of the rows route: 4 rows x 4 heads x 256
// keys is 16 KiB of LDS.
constexpr uint32_t kDFlashSplitRowsMaxTile = 256;

__global__ void __launch_bounds__(kDFlashSplitThreads)
    dflash_noncausal_attention_split_rows_kernel(
        const float* __restrict__ q, const float* __restrict__ injected_k,
        const float* __restrict__ injected_v, const float* __restrict__ block_k,
        const float* __restrict__ block_v, float* __restrict__ partial_acc,
        float* __restrict__ partial_ml, uint32_t current_pos,
        uint32_t history_length, uint32_t block_count, uint32_t sliding_window,
        uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
        float scale, uint32_t history_capacity, uint32_t keys_per_split,
        uint32_t tile_keys) {
  constexpr uint32_t kHeads = kDFlashSplitQueryHeads;
  constexpr uint32_t kWaves = kDFlashSplitThreads / 32U;
  constexpr uint32_t kKeysPerWave = kDFlashSplitKeysPerWave;
  constexpr uint32_t kPrefetch = kDFlashSplitPrefetch;
  constexpr uint32_t kPass = kDFlashSplitRowsPassRows;
  const uint32_t h = blockIdx.x * kHeads, split = blockIdx.y;
  const uint32_t kv_h = h / (num_q_heads / num_kv_heads),
                 q_dim = num_q_heads * head_dim,
                 kv_dim = num_kv_heads * head_dim;
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count = history_length > history_start
                                     ? history_length - history_start
                                     : 0U,
                 total_k = history_count + block_count;
  const uint32_t key_begin = split * keys_per_split,
                 key_end = min(total_k, key_begin + keys_per_split);
  const uint32_t num_vec = head_dim / 4U, lane = threadIdx.x & 31U,
                 wave = threadIdx.x >> 5U;
  extern __shared__ float scores[];
  // Max and sum get separate slots: the split kernel's third barrier between
  // the tile-max readers and the sums overwrite of one shared array is what
  // keeps its stats race-free; this kernel runs per-lt bodies back to back,
  // so instead of adding that barrier per (tile, row pass) the two values
  // live in disjoint arrays - the existing two barriers per body still
  // separate every write from every read of the same array.
  __shared__ float wave_max[kWaves][kPass][kHeads];
  __shared__ float wave_sum[kWaves][kPass][kHeads];

  const uint32_t d_own = threadIdx.x;

  for (uint32_t base_row = 0; base_row < block_count; base_row += kPass) {
    const uint32_t pass_rows =
        min(kPass, block_count - base_row);
    float running_max[kPass][kHeads], running_sum[kPass][kHeads],
        acc[kPass][kHeads], rescale[kPass][kHeads];
#pragma unroll
    for (unsigned lt = 0; lt < kPass; ++lt) {
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g) {
        running_max[lt][g] = -1e20F;
        running_sum[lt][g] = 0.0F;
        acc[lt][g] = 0.0F;
        rescale[lt][g] = 1.0F;
      }
    }

    for (uint32_t tile_start = key_begin; tile_start < key_end;
         tile_start += tile_keys) {
      const uint32_t tile_count = min(tile_keys, key_end - tile_start);
      // Each wave scores kKeysPerWave keys per pass; the K rows are loaded
      // once and every pass row dots them against its own Q.
      for (uint32_t base = wave * kKeysPerWave; base < tile_count;
           base += kWaves * kKeysPerWave) {
        float4 kv[kKeysPerWave][kDFlashSplitMaxVec];
        const float* key_row[kKeysPerWave];
        bool live[kKeysPerWave];
#pragma unroll
        for (unsigned u = 0; u < kKeysPerWave; ++u) {
          const uint32_t key_index = tile_start + base + u;
          live[u] = base + u < tile_count;
          if (key_index < history_count) {
            const uint32_t position = history_start + key_index;
            key_row[u] =
                injected_k + uint64_t(position % history_capacity) * kv_dim;
          } else {
            const uint32_t p = live[u] ? key_index - history_count : 0U;
            key_row[u] = block_k + uint64_t(p) * kv_dim;
          }
          const float4* key = reinterpret_cast<const float4*>(
              key_row[u] + uint64_t(kv_h) * head_dim);
#pragma unroll
          for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
            const uint32_t d = lane + v * 32U;
            kv[u][v] = live[u] && d < num_vec ? key[d]
                                              : make_float4(0.F, 0.F, 0.F, 0.F);
          }
        }
#pragma unroll
        for (unsigned lt = 0; lt < kPass; ++lt) {
          if (lt >= pass_rows) {
            continue;
          }
          const uint32_t tok = base_row + lt;
          float4 q_reg[kHeads][kDFlashSplitMaxVec];
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g) {
            const float4* q_vec = reinterpret_cast<const float4*>(
                q + uint64_t(tok) * q_dim + uint64_t(h + g) * head_dim);
#pragma unroll
            for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
              const uint32_t d = lane + v * 32U;
              q_reg[g][v] =
                  d < num_vec ? q_vec[d] : make_float4(0.F, 0.F, 0.F, 0.F);
            }
          }
          const uint32_t query_position = current_pos + tok;
          float dot[kKeysPerWave][kHeads];
#pragma unroll
          for (unsigned u = 0; u < kKeysPerWave; ++u) {
#pragma unroll
            for (unsigned g = 0; g < kHeads; ++g) {
              float sum = 0.0F;
#pragma unroll
              for (unsigned v = 0; v < kDFlashSplitMaxVec; ++v) {
                const float4 qv = q_reg[g][v];
                sum += (qv.x * kv[u][v].x) + (qv.y * kv[u][v].y) +
                       (qv.z * kv[u][v].z) + (qv.w * kv[u][v].w);
              }
              dot[u][g] = sum;
            }
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (unsigned u = 0; u < kKeysPerWave; ++u) {
#pragma unroll
              for (unsigned g = 0; g < kHeads; ++g)
                dot[u][g] += __shfl_xor(dot[u][g], offset);
            }
          }
          if (lane == 0) {
#pragma unroll
            for (unsigned u = 0; u < kKeysPerWave; ++u) {
              if (base + u >= tile_count) {
                continue;
              }
              const uint32_t key_index = tile_start + base + u;
              bool visible = false;
              if (key_index < history_count) {
                const uint32_t position = history_start + key_index;
                visible = query_position >= position &&
                          query_position - position < sliding_window;
              } else {
                const uint32_t p = key_index - history_count;
                const uint32_t key_position = current_pos + p;
                const uint32_t distance =
                    query_position > key_position
                        ? query_position - key_position
                        : key_position - query_position;
                visible = distance < sliding_window;
              }
#pragma unroll
              for (unsigned g = 0; g < kHeads; ++g)
                scores[(uint64_t(lt) * kHeads + g) * tile_keys + base + u] =
                    visible && live[u] ? dot[u][g] * scale : -1e20F;
            }
          }
        }
      }
      __syncthreads();

      for (unsigned lt = 0; lt < kPass; ++lt) {
        if (lt >= pass_rows) {
          continue;
        }
        float tile_max[kHeads];
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g)
          tile_max[g] = -1e20F;
        for (uint32_t p = threadIdx.x; p < tile_count;
             p += kDFlashSplitThreads) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            tile_max[g] = fmaxf(
                tile_max[g],
                scores[(uint64_t(lt) * kHeads + g) * tile_keys + p]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            tile_max[g] = fmaxf(tile_max[g], __shfl_xor(tile_max[g], offset));
        }
        if (lane == 0) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            wave_max[wave][lt][g] = tile_max[g];
        }
        __syncthreads();
        float correction[kHeads];
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g) {
          float maximum = wave_max[0][lt][g];
#pragma unroll
          for (unsigned w = 1; w < kWaves; ++w)
            maximum = fmaxf(maximum, wave_max[w][lt][g]);
          const float next_max = fmaxf(running_max[lt][g], maximum);
          correction[g] = expf(running_max[lt][g] - next_max);
          running_max[lt][g] = next_max;
          rescale[lt][g] = correction[g];
        }
        float sums[kHeads] = {};
        for (uint32_t p = threadIdx.x; p < tile_count;
             p += kDFlashSplitThreads) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g) {
            const float e =
                expf(scores[(uint64_t(lt) * kHeads + g) * tile_keys + p] -
                     running_max[lt][g]);
            scores[(uint64_t(lt) * kHeads + g) * tile_keys + p] = e;
            sums[g] += e;
          }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            sums[g] += __shfl_xor(sums[g], offset);
        }
        if (lane == 0) {
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            wave_sum[wave][lt][g] = sums[g];
        }
        __syncthreads();
#pragma unroll
        for (unsigned g = 0; g < kHeads; ++g) {
          float total = 0.0F;
#pragma unroll
          for (unsigned w = 0; w < kWaves; ++w)
            total += wave_sum[w][lt][g];
          running_sum[lt][g] = running_sum[lt][g] * correction[g] + total;
        }
      }
      __syncthreads();

      // The history keys of this tile, then its block keys, in ascending
      // order. Value rows are pass-independent; only the per-row scores
      // differ.
      if (d_own < head_dim) {
        const uint32_t tile_history =
            tile_start < history_count
                ? min(history_count, tile_start + tile_count) - tile_start
                : 0U;
        uint32_t slot = tile_history > 0
                            ? (history_start + tile_start) % history_capacity
                            : 0U;
        const float* value_column =
            injected_v + uint64_t(kv_h) * head_dim + d_own;
        float tile_acc[kPass][kHeads] = {};
        uint32_t local = 0;
        for (; tile_history - local >= kPrefetch; local += kPrefetch) {
          float values[kPrefetch];
#pragma unroll
          for (unsigned j = 0; j < kPrefetch; ++j) {
            values[j] = value_column[uint64_t(slot) * kv_dim];
            slot = slot + 1 == history_capacity ? 0 : slot + 1;
          }
#pragma unroll
          for (unsigned j = 0; j < kPrefetch; ++j) {
#pragma unroll
            for (unsigned lt = 0; lt < kPass; ++lt) {
              if (lt >= pass_rows) {
                continue;
              }
#pragma unroll
              for (unsigned g = 0; g < kHeads; ++g)
                tile_acc[lt][g] +=
                    scores[(uint64_t(lt) * kHeads + g) * tile_keys + local +
                           j] *
                    values[j];
            }
          }
        }
        for (; local < tile_history; ++local) {
          const float value = value_column[uint64_t(slot) * kv_dim];
#pragma unroll
          for (unsigned lt = 0; lt < kPass; ++lt) {
            if (lt >= pass_rows) {
              continue;
            }
#pragma unroll
            for (unsigned g = 0; g < kHeads; ++g)
              tile_acc[lt][g] +=
                  scores[(uint64_t(lt) * kHeads + g) * tile_keys + local] *
                  value;
          }
          slot = slot + 1 == history_capacity ? 0 : slot + 1;
        }
        for (; local < tile_count; ++local) {
          const uint32_t p = tile_start + local - history_count;
#pragma unroll
          for (unsigned lt = 0; lt < kPass; ++lt) {
            if (lt >= pass_rows) {
              continue;
            }
            const float value =
                block_v[uint64_t(p) * kv_dim + uint64_t(kv_h) * head_dim +
                        d_own];
#pragma unroll
            for (unsigned g = 0; g < kHeads; ++g)
              tile_acc[lt][g] +=
                  scores[(uint64_t(lt) * kHeads + g) * tile_keys + local] *
                  value;
          }
        }
        // Per-row online accumulators, rescaled by this tile's correction
        // (kept per row above because the stats run on every thread while
        // only head-dimension owners weight values, as in the split
        // kernel).
#pragma unroll
        for (unsigned lt = 0; lt < kPass; ++lt) {
          if (lt >= pass_rows) {
            continue;
          }
#pragma unroll
          for (unsigned g = 0; g < kHeads; ++g)
            acc[lt][g] = acc[lt][g] * rescale[lt][g] + tile_acc[lt][g];
        }
      }
      // The next tile overwrites the scores and statistics this one read.
      __syncthreads();
    }

#pragma unroll
    for (unsigned lt = 0; lt < kPass; ++lt) {
      if (lt >= pass_rows) {
        continue;
      }
      const uint32_t tok = base_row + lt;
#pragma unroll
      for (unsigned g = 0; g < kHeads; ++g) {
        const uint64_t slot_index =
            (uint64_t(split) * block_count + tok) * num_q_heads + h + g;
        if (d_own < head_dim)
          partial_acc[slot_index * head_dim + d_own] = acc[lt][g];
        if (threadIdx.x == 0) {
          partial_ml[slot_index * 2U] = running_max[lt][g];
          partial_ml[slot_index * 2U + 1U] = running_sum[lt][g];
        }
      }
    }
  }
}

__global__ void dflash_noncausal_attention_kernel(
    const float* __restrict__ q, const float* __restrict__ injected_k,
    const float* __restrict__ injected_v, const float* __restrict__ block_k,
    const float* __restrict__ block_v, float* __restrict__ out,
    uint32_t current_pos, uint32_t history_length, uint32_t block_count,
    uint32_t sliding_window, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t head_dim, float scale, uint32_t history_capacity) {
  const uint32_t tok = blockIdx.x;
  const uint32_t h = blockIdx.y;
  if (tok >= block_count || h >= num_q_heads)
    return;

  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t kv_h = h / gqa_group;
  const uint32_t q_dim = num_q_heads * head_dim;
  const uint32_t kv_dim = num_kv_heads * head_dim;
  const uint32_t query_position = current_pos + tok;
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count =
      history_length > history_start ? history_length - history_start : 0U;
  const uint32_t total_k = history_count + block_count;

  const float* q_ptr = q + ((uint64_t)tok * q_dim + (uint64_t)h * head_dim);
  float* out_ptr = out + ((uint64_t)tok * q_dim + (uint64_t)h * head_dim);

  extern __shared__ float s_scores[];

  for (uint32_t local = threadIdx.x; local < history_count;
       local += blockDim.x) {
    const uint32_t position = history_start + local;
    const float* k_ptr =
        injected_k + ((uint64_t)(position % history_capacity) * kv_dim +
                      (uint64_t)kv_h * head_dim);
    float dot = 0.0F;
    for (uint32_t d = 0; d < head_dim; ++d) {
      dot += q_ptr[d] * k_ptr[d];
    }
    s_scores[local] =
        query_position - position < sliding_window ? dot * scale : -1e20F;
  }

  for (uint32_t p = threadIdx.x; p < block_count; p += blockDim.x) {
    const float* k_ptr =
        block_k + ((uint64_t)p * kv_dim + (uint64_t)kv_h * head_dim);
    float dot = 0.0F;
    for (uint32_t d = 0; d < head_dim; ++d) {
      dot += q_ptr[d] * k_ptr[d];
    }
    const uint32_t key_position = current_pos + p;
    const uint32_t distance = query_position > key_position
                                  ? query_position - key_position
                                  : key_position - query_position;
    s_scores[history_count + p] =
        distance < sliding_window ? dot * scale : -1e20F;
  }
  __syncthreads();

  // Find max score
  __shared__ float s_reduce[256];
  float local_max = -1e20F;
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
    local_max = fmaxf(local_max, s_scores[p]);
  }
  s_reduce[threadIdx.x] = local_max;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      s_reduce[threadIdx.x] =
          fmaxf(s_reduce[threadIdx.x], s_reduce[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_val = s_reduce[0];
  __syncthreads();

  // Exponentiate & sum denominator
  float local_sum = 0.0F;
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
    const float exp_score = expf(s_scores[p] - max_val);
    s_scores[p] = exp_score;
    local_sum += exp_score;
  }
  s_reduce[threadIdx.x] = local_sum;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_sum = 1.0F / (s_reduce[0] + 1e-9F);
  __syncthreads();

  // Normalize scores
  for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
    s_scores[p] *= inv_sum;
  }
  __syncthreads();

  // Multiply by V
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0F;
    for (uint32_t local = 0; local < history_count; ++local) {
      const uint32_t position = history_start + local;
      const float* v_ptr =
          injected_v + ((uint64_t)(position % history_capacity) * kv_dim +
                        (uint64_t)kv_h * head_dim);
      acc += s_scores[local] * v_ptr[d];
    }
    for (uint32_t p = 0; p < block_count; ++p) {
      const float* v_ptr =
          block_v + ((uint64_t)p * kv_dim + (uint64_t)kv_h * head_dim);
      acc += s_scores[history_count + p] * v_ptr[d];
    }
    out_ptr[d] = acc;
  }
}

constexpr uint32_t kSelectorThreads = 128;
// the Nanbeige DFlash2 drafter is trained with selector_top_k 32
// where the Qwen drafter uses 16. The selector device code below is templated
// on the list width and instantiated for both, so a top-k <= 16 drafter runs
// the original 16-wide kernels unchanged; only wider drafters pay for the
// 32-wide lists. kMaxSelectorTopK remains the host-side cap and scratch size.
constexpr uint32_t kMaxSelectorTopK = 32;
constexpr uint32_t kSelectorTokensPerBlock = 2048;
// Split selector scan width: more, smaller blocks per row shorten each
// block's serial insert walk; the row merge below restores the same list.
constexpr uint32_t kSelectorMergedTokensPerBlock = 512;

__device__ __forceinline__ void InsertSelectorCandidate(
    float score, uint32_t id, float* scores, uint32_t* ids,
    uint32_t selector_top_k) {
  if (score <= scores[selector_top_k - 1U]) {
    return;
  }
  uint32_t insertion = selector_top_k - 1U;
  while (insertion > 0U && score > scores[insertion - 1U]) {
    scores[insertion] = scores[insertion - 1U];
    ids[insertion] = ids[insertion - 1U];
    --insertion;
  }
  scores[insertion] = score;
  ids[insertion] = id;
}

/// Tree-merges the per-thread descending top-k lists held in shared memory into
/// slot zero. The previous implementation had thread zero fold all
/// kSelectorThreads lists serially, which dominated both selector kernels; a
/// pairwise merge does the same work in log2(threads) rounds. Ties keep the
/// lower slot, which is the same preference the serial fold had.
template <uint32_t MaxTopK>
__device__ void MergeSelectorLists(float* scores, uint32_t* ids,
                                   uint32_t selector_top_k) {
  for (uint32_t stride = kSelectorThreads / 2U; stride > 0U; stride >>= 1U) {
    __syncthreads();
    if (threadIdx.x < stride) {
      float* mine_scores = scores + (threadIdx.x * MaxTopK);
      uint32_t* mine_ids = ids + (threadIdx.x * MaxTopK);
      const float* other_scores =
          scores + ((threadIdx.x + stride) * MaxTopK);
      const uint32_t* other_ids =
          ids + ((threadIdx.x + stride) * MaxTopK);
      float merged_scores[MaxTopK];
      uint32_t merged_ids[MaxTopK];
      uint32_t mine = 0;
      uint32_t other = 0;
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        const bool take_mine =
            other >= selector_top_k ||
            (mine < selector_top_k && mine_scores[mine] >= other_scores[other]);
        if (take_mine) {
          merged_scores[index] = mine_scores[mine];
          merged_ids[index] = mine_ids[mine];
          ++mine;
        } else {
          merged_scores[index] = other_scores[other];
          merged_ids[index] = other_ids[other];
          ++other;
        }
      }
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        mine_scores[index] = merged_scores[index];
        mine_ids[index] = merged_ids[index];
      }
    }
  }
  __syncthreads();
}

/// Merges two (max, sum-of-exp) pairs of the streamed log-sum-exp, in place on
/// the left pair. `sum` is the exponentiated sum relative to `max`; a pair with
/// `-INFINITY` max contributes nothing.
__device__ __forceinline__ void MergeLogSumExp(float other_max,
                                               float other_sum, float* max_in,
                                               float* sum_in) {
  if (other_max == -INFINITY) {
    return;
  }
  if (*max_in == -INFINITY) {
    *max_in = other_max;
    *sum_in = other_sum;
    return;
  }
  const float merged_max = fmaxf(*max_in, other_max);
  *sum_in = *sum_in * __expf(*max_in - merged_max) +
            other_sum * __expf(other_max - merged_max);
  *max_in = merged_max;
}

template <uint32_t MaxTopK,
          uint32_t TokensPerBlock = kSelectorTokensPerBlock>
__global__ void dflash_selector_partial_topk_kernel(
    const float* __restrict__ logits, float* __restrict__ partial_scores,
    uint32_t* __restrict__ partial_ids, uint32_t vocab_size,
    uint32_t selector_top_k, uint32_t partial_count, uint32_t first_block,
    uint32_t first_id, float* __restrict__ partial_max,
    float* __restrict__ partial_sumexp,
    const int32_t* __restrict__ table_ids = nullptr) {
  logits += uint64_t(blockIdx.y) * vocab_size;
  partial_scores += uint64_t(blockIdx.y) * partial_count * selector_top_k;
  partial_ids += uint64_t(blockIdx.y) * partial_count * selector_top_k;
  if (partial_max != nullptr) {
    partial_max += uint64_t(blockIdx.y) * partial_count;
    partial_sumexp += uint64_t(blockIdx.y) * partial_count;
  }
  __shared__ float shared_scores[kSelectorThreads * MaxTopK];
  __shared__ uint32_t shared_ids[kSelectorThreads * MaxTopK];
  __shared__ float shared_lse_max[kSelectorThreads];
  __shared__ float shared_lse_sum[kSelectorThreads];

  float local_scores[MaxTopK];
  uint32_t local_ids[MaxTopK];
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    local_scores[index] = -INFINITY;
    local_ids[index] = 0;
  }

  const uint32_t begin = blockIdx.x * TokensPerBlock;
  const uint32_t requested_end = begin + TokensPerBlock;
  const uint32_t end = requested_end < vocab_size ? requested_end : vocab_size;
  // The top-1 probability gate (partial_max != nullptr) accumulates the
  // log-sum-exp of the very rows this block already reads, so the whole
  // vocabulary costs no second pass and no second kernel.
  float thread_max = -INFINITY;
  float thread_sum = 0.0F;
  for (uint32_t token = begin + threadIdx.x; token < end; token += blockDim.x) {
    const float value = logits[token];
    if (table_ids != nullptr) {
      // Table scan: the row id comes from the table; an id below zero masks
      // a stale slot, which stays out of both the top-k and the LSE.
      const int32_t table_id = table_ids[token];
      if (table_id < 0) {
        continue;
      }
      InsertSelectorCandidate(value, static_cast<uint32_t>(table_id),
                              local_scores, local_ids, selector_top_k);
    } else {
      InsertSelectorCandidate(value, token + first_id, local_scores, local_ids,
                              selector_top_k);
    }
    if (partial_max != nullptr && value != -INFINITY) {
      if (value > thread_max) {
        thread_sum = thread_sum * __expf(thread_max - value) + 1.0F;
        thread_max = value;
      } else {
        thread_sum += __expf(value - thread_max);
      }
    }
  }

  const uint32_t shared_offset = threadIdx.x * MaxTopK;
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    shared_scores[shared_offset + index] = local_scores[index];
    shared_ids[shared_offset + index] = local_ids[index];
  }

  MergeSelectorLists<MaxTopK>(shared_scores, shared_ids, selector_top_k);

  const uint32_t output_offset = (blockIdx.x + first_block) * selector_top_k;
  for (uint32_t index = threadIdx.x; index < selector_top_k;
       index += blockDim.x) {
    partial_scores[output_offset + index] = shared_scores[index];
    partial_ids[output_offset + index] = shared_ids[index];
  }

  if (partial_max == nullptr) {
    return;
  }
  shared_lse_max[threadIdx.x] = thread_max;
  shared_lse_sum[threadIdx.x] = thread_sum;
  __syncthreads();
  for (uint32_t stride = kSelectorThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      MergeLogSumExp(shared_lse_max[threadIdx.x + stride],
                     shared_lse_sum[threadIdx.x + stride],
                     &shared_lse_max[threadIdx.x],
                     &shared_lse_sum[threadIdx.x]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    const uint32_t lse_offset = blockIdx.x + first_block;
    partial_max[lse_offset] = shared_lse_max[0];
    partial_sumexp[lse_offset] = shared_lse_sum[0];
  }
}

// Top-1 softmax probability of a slot over the whole scanned vocabulary:
// 1 / sum(exp(logit - max)). It comes from the block's logits alone, before any
// token is chosen or drawn. A capped shortlist finalizes fewer candidate chunks
// than the scan accumulated, so `chunks` counts every scanned chunk.
__device__ inline float SlotTopProbability(
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sumexp, uint32_t chunks) {
  float global_max = -INFINITY;
  float total = 0.0F;
  for (uint32_t index = 0; index < chunks; ++index) {
    MergeLogSumExp(partial_max[index], partial_sumexp[index], &global_max,
                   &total);
  }
  return global_max == -INFINITY ? 0.0F : 1.0F / fmaxf(total, 1e-30F);
}

template <uint32_t MaxTopK>
__device__ __forceinline__ void FinalizeSelector(
    const float* __restrict__ partial_scores,
    const uint32_t* __restrict__ partial_ids,
    const float* __restrict__ projected_hidden,
    const hip_bfloat16* __restrict__ predecessor_codebook,
    const hip_bfloat16* __restrict__ successor_codebook,
    const uint32_t* __restrict__ predecessor_token,
    uint32_t* __restrict__ output_token, float* __restrict__ output_confidence,
    float temperature, const float* __restrict__ sample_uniform,
    uint32_t* __restrict__ candidate_ids,
    float* __restrict__ candidate_probabilities, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sumexp, uint32_t lse_count,
    float softcap, bool path_share = false, const uint32_t* seen84 = nullptr,
    float bias84 = 0.F, const uint32_t* chain84 = nullptr, unsigned n84 = 0) {
  // Threads that cooperate on one candidate's low-rank transition score.
  constexpr uint32_t kTransitionLanes = kSelectorThreads / MaxTopK;
  __shared__ float shared_scores[kSelectorThreads * MaxTopK];
  __shared__ uint32_t shared_ids[kSelectorThreads * MaxTopK];
  __shared__ float
      shared_transition[MaxTopK * kTransitionLanes];

  float local_scores[MaxTopK];
  uint32_t local_ids[MaxTopK];
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    local_scores[index] = -INFINITY;
    local_ids[index] = 0;
  }
  const uint32_t candidate_count = partial_count * selector_top_k;
  for (uint32_t index = threadIdx.x; index < candidate_count;
       index += blockDim.x) {
    InsertSelectorCandidate(partial_scores[index], partial_ids[index],
                            local_scores, local_ids, selector_top_k);
  }

  const uint32_t shared_offset = threadIdx.x * MaxTopK;
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    shared_scores[shared_offset + index] = local_scores[index];
    shared_ids[shared_offset + index] = local_ids[index];
  }

  MergeSelectorLists<MaxTopK>(shared_scores, shared_ids, selector_top_k);

  const uint32_t predecessor = *predecessor_token;
  const hip_bfloat16* predecessor_row =
      predecessor_codebook + (uint64_t)predecessor * selector_rank;

  // Score the low-rank transitions in parallel: kTransitionLanes
  // threads share each candidate and reduce through shared memory. Thread zero
  // used to walk all selector_top_k x selector_rank products by itself.
  {
    const uint32_t candidate_index = threadIdx.x / kTransitionLanes;
    const uint32_t part = threadIdx.x % kTransitionLanes;
    if (candidate_index < selector_top_k) {
      const uint32_t candidate = shared_ids[candidate_index];
      const hip_bfloat16* successor_row =
          successor_codebook + (uint64_t)candidate * selector_rank;
      float partial = 0.0F;
      for (uint32_t rank = part; rank < selector_rank;
           rank += kTransitionLanes) {
        partial += static_cast<float>(predecessor_row[rank]) *
                   projected_hidden[rank] *
                   static_cast<float>(successor_row[rank]);
      }
      shared_transition[(candidate_index * kTransitionLanes) + part] =
          partial;
    }
  }
  __syncthreads();

  if (threadIdx.x != 0U) {
    return;
  }

  float top_scores[MaxTopK];
  uint32_t top_ids[MaxTopK];
  for (uint32_t index = 0; index < selector_top_k; ++index) {
    top_scores[index] = shared_scores[index];
    top_ids[index] = shared_ids[index];
  }

  float best_score = -INFINITY;
  uint32_t best_index = 0;
  float path_scores[MaxTopK];
  for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
       ++candidate_index) {
    float transition = 0.0F;
    for (uint32_t part = 0; part < kTransitionLanes; ++part) {
      transition +=
          shared_transition[(candidate_index * kTransitionLanes) +
                            part];
    }
    float score = top_scores[candidate_index] + transition;
    if (seen84 && path_share && temperature==0.F) {
      const uint32_t id=top_ids[candidate_index];
      bool used=id<248320 && (seen84[id>>5] & (1U<<(id&31)));
      for(unsigned i=0;i<n84;++i) used |= chain84[i]==id;
      if (used) score-=bias84;
    }
    path_scores[candidate_index] = score;
    if (score > best_score) {
      best_score = score;
      best_index = candidate_index;
    }
  }

  if (candidate_ids != nullptr) {
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      candidate_ids[index] = top_ids[index];
    }
  }

  if (temperature > 0.0F) {
    if (softcap > 0.0F) {
      // After-correction cap: the same monotone map on every path score,
      // so the best index is still the maximum.
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        path_scores[index] = softcap * tanhf(path_scores[index] / softcap);
      }
      best_score = path_scores[best_index];
    }
    const float divisor = fmaxf(temperature, FLT_MIN);
    float denominator = 0.0F;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      // Subtract before division so a finite, very small temperature cannot
      // overflow both logits and their maximum to infinity.
      const float probability_weight =
          expf((path_scores[index] - best_score) / divisor);
      path_scores[index] = probability_weight;
      denominator += probability_weight;
    }
    const float inverse_denominator = 1.0F / fmaxf(denominator, 1e-30F);
    float threshold =
        fminf(fmaxf(*sample_uniform, 0.0F), 0.99999994F) * denominator;
    uint32_t sampled_index = selector_top_k - 1U;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      const float probability = path_scores[index] * inverse_denominator;
      if (candidate_probabilities != nullptr) {
        candidate_probabilities[index] = probability;
      }
      threshold -= path_scores[index];
      if (threshold < 0.0F && sampled_index == selector_top_k - 1U) {
        sampled_index = index;
      }
    }
    *output_token = top_ids[sampled_index];
    if (output_confidence != nullptr) {
      *output_confidence =
          partial_max != nullptr && partial_sumexp != nullptr
              ? SlotTopProbability(partial_max, partial_sumexp,
                                   lse_count != 0U ? lse_count : partial_count)
              : path_scores[sampled_index] * inverse_denominator;
    }
  } else {
    *output_token = top_ids[best_index];
    if (candidate_probabilities != nullptr) {
      for (uint32_t index = 0; index < selector_top_k; ++index)
        candidate_probabilities[index] = index == best_index ? 1.0F : 0.0F;
    }
    if (output_confidence != nullptr) {
      if (path_share) {
        *output_confidence =
            DFlashPathShare(path_scores, selector_top_k, best_index);
      } else if (partial_max != nullptr && partial_sumexp != nullptr) {
        *output_confidence =
            SlotTopProbability(partial_max, partial_sumexp,
                               lse_count != 0U ? lse_count : partial_count);
      } else {
        *output_confidence = 1.0F;
      }
    }
  }
}

struct SelectorBatch {
  DFlashSelectorSequence sequences[8];
  uint32_t row_offsets[8];
  uint32_t token_offsets[8];
};

// One workgroup per proposal row merges that row's partial top-k lists
// into the row's first selector_top_k partial slots. The per-thread
// insert walk and the shared tree merge are the finalize kernel's own,
// run for every row at once instead of once per step in one workgroup,
// so the merged list is the list the old finalize would have built.
template <uint32_t MaxTopK>
__global__ void dflash_selector_merge_rows_kernel(
    float* __restrict__ partial_scores, uint32_t* __restrict__ partial_ids,
    uint32_t partial_count, uint32_t selector_top_k) {
  const uint64_t row_base =
      uint64_t(blockIdx.x) * partial_count * selector_top_k;
  __shared__ float shared_scores[kSelectorThreads * MaxTopK];
  __shared__ uint32_t shared_ids[kSelectorThreads * MaxTopK];
  float local_scores[MaxTopK];
  uint32_t local_ids[MaxTopK];
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    local_scores[index] = -INFINITY;
    local_ids[index] = 0;
  }
  const uint32_t candidate_count = partial_count * selector_top_k;
  for (uint32_t index = threadIdx.x; index < candidate_count;
       index += blockDim.x) {
    InsertSelectorCandidate(partial_scores[row_base + index],
                            partial_ids[row_base + index], local_scores,
                            local_ids, selector_top_k);
  }
  const uint32_t shared_offset = threadIdx.x * MaxTopK;
#pragma unroll
  for (uint32_t index = 0; index < MaxTopK; ++index) {
    shared_scores[shared_offset + index] = local_scores[index];
    shared_ids[shared_offset + index] = local_ids[index];
  }
  MergeSelectorLists<MaxTopK>(shared_scores, shared_ids, selector_top_k);
  for (uint32_t index = threadIdx.x; index < selector_top_k;
       index += blockDim.x) {
    partial_scores[row_base + index] = shared_scores[index];
    partial_ids[row_base + index] = shared_ids[index];
  }
}

// Finalize over an already merged candidate list (the row's first
// selector_top_k partial slots), with 256 threads on the transition
// scoring. The reduction keeps the 128-thread form's grouping: one
// product per (candidate, rank) lane, then the old lane partials are
// summed in their old order by thread zero, so scores are bit-identical.
template <uint32_t MaxTopK>
__device__ __forceinline__ void FinalizeSelectorMerged(
    const float* __restrict__ merged_scores,
    const uint32_t* __restrict__ merged_ids,
    const float* __restrict__ projected_hidden,
    const hip_bfloat16* __restrict__ predecessor_codebook,
    const hip_bfloat16* __restrict__ successor_codebook,
    const uint32_t* __restrict__ predecessor_token,
    uint32_t* __restrict__ output_token, float* __restrict__ output_confidence,
    float temperature, const float* __restrict__ sample_uniform,
    uint32_t* __restrict__ candidate_ids,
    float* __restrict__ candidate_probabilities, uint32_t selector_rank,
    uint32_t selector_top_k, const float* __restrict__ partial_max,
    const float* __restrict__ partial_sumexp, uint32_t lse_count,
    float softcap, bool path_share = false, const uint32_t* seen84 = nullptr,
    float bias84 = 0.F, const uint32_t* chain84 = nullptr, unsigned n84 = 0) {
  constexpr uint32_t kThreads = 256;
  constexpr uint32_t kLanes = kThreads / MaxTopK;
  constexpr uint32_t kOldLanes = kSelectorThreads / MaxTopK;
  __shared__ float shared_top_scores[MaxTopK];
  __shared__ uint32_t shared_top_ids[MaxTopK];
  __shared__ float shared_transition[MaxTopK * kLanes];
  if (threadIdx.x < selector_top_k) {
    shared_top_scores[threadIdx.x] = merged_scores[threadIdx.x];
    shared_top_ids[threadIdx.x] = merged_ids[threadIdx.x];
  }
  // Threads of every wave score the candidates, so they take the ids from the
  // list itself: the copy above belongs to thread zero, behind the barrier.
  const uint32_t predecessor = *predecessor_token;
  const hip_bfloat16* predecessor_row =
      predecessor_codebook + (uint64_t)predecessor * selector_rank;
  float transition_scores[MaxTopK];
  if (selector_rank <= kLanes) {
    const uint32_t candidate_index = threadIdx.x / kLanes;
    const uint32_t part = threadIdx.x % kLanes;
    if (candidate_index < selector_top_k) {
      const uint32_t candidate = merged_ids[candidate_index];
      const hip_bfloat16* successor_row =
          successor_codebook + (uint64_t)candidate * selector_rank;
      float term = 0.0F;
      if (part < selector_rank) {
        term = static_cast<float>(predecessor_row[part]) *
               projected_hidden[part] *
               static_cast<float>(successor_row[part]);
      }
      shared_transition[(candidate_index * kLanes) + part] = term;
    }
    __syncthreads();
    if (threadIdx.x != 0U) {
      return;
    }
    for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
         ++candidate_index) {
      float transition = 0.0F;
      for (uint32_t part = 0; part < kOldLanes; ++part) {
        float partial =
            shared_transition[(candidate_index * kLanes) + part];
        if (part + kOldLanes < selector_rank) {
          partial +=
              shared_transition[(candidate_index * kLanes) + part + kOldLanes];
        }
        transition += partial;
      }
      transition_scores[candidate_index] = transition;
    }
  } else {
    if (threadIdx.x < kSelectorThreads) {
      const uint32_t candidate_index = threadIdx.x / kOldLanes;
      const uint32_t part = threadIdx.x % kOldLanes;
      if (candidate_index < selector_top_k) {
        const uint32_t candidate = merged_ids[candidate_index];
        const hip_bfloat16* successor_row =
            successor_codebook + (uint64_t)candidate * selector_rank;
        float partial = 0.0F;
        for (uint32_t rank = part; rank < selector_rank; rank += kOldLanes) {
          partial += static_cast<float>(predecessor_row[rank]) *
                     projected_hidden[rank] *
                     static_cast<float>(successor_row[rank]);
        }
        shared_transition[(candidate_index * kOldLanes) + part] = partial;
      }
    }
    __syncthreads();
    if (threadIdx.x != 0U) {
      return;
    }
    for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
         ++candidate_index) {
      float transition = 0.0F;
      for (uint32_t part = 0; part < kOldLanes; ++part) {
        transition +=
            shared_transition[(candidate_index * kOldLanes) + part];
      }
      transition_scores[candidate_index] = transition;
    }
  }

  float top_scores[MaxTopK];
  uint32_t top_ids[MaxTopK];
  for (uint32_t index = 0; index < selector_top_k; ++index) {
    top_scores[index] = shared_top_scores[index];
    top_ids[index] = shared_top_ids[index];
  }

  float best_score = -INFINITY;
  uint32_t best_index = 0;
  float path_scores[MaxTopK];
  for (uint32_t candidate_index = 0; candidate_index < selector_top_k;
       ++candidate_index) {
    float score = top_scores[candidate_index] +
                  transition_scores[candidate_index];
    if (seen84 && path_share && temperature == 0.F) {
      const uint32_t id = top_ids[candidate_index];
      bool used = id < 248320 && (seen84[id >> 5] & (1U << (id & 31)));
      for (unsigned i = 0; i < n84; ++i) used |= chain84[i] == id;
      if (used) score -= bias84;
    }
    path_scores[candidate_index] = score;
    if (score > best_score) {
      best_score = score;
      best_index = candidate_index;
    }
  }

  if (candidate_ids != nullptr) {
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      candidate_ids[index] = top_ids[index];
    }
  }

  if (temperature > 0.0F) {
    if (softcap > 0.0F) {
      for (uint32_t index = 0; index < selector_top_k; ++index) {
        path_scores[index] = softcap * tanhf(path_scores[index] / softcap);
      }
      best_score = path_scores[best_index];
    }
    const float divisor = fmaxf(temperature, FLT_MIN);
    float denominator = 0.0F;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      const float probability_weight =
          expf((path_scores[index] - best_score) / divisor);
      path_scores[index] = probability_weight;
      denominator += probability_weight;
    }
    const float inverse_denominator = 1.0F / fmaxf(denominator, 1e-30F);
    float threshold =
        fminf(fmaxf(*sample_uniform, 0.0F), 0.99999994F) * denominator;
    uint32_t sampled_index = selector_top_k - 1U;
    for (uint32_t index = 0; index < selector_top_k; ++index) {
      const float probability = path_scores[index] * inverse_denominator;
      if (candidate_probabilities != nullptr) {
        candidate_probabilities[index] = probability;
      }
      threshold -= path_scores[index];
      if (threshold < 0.0F && sampled_index == selector_top_k - 1U) {
        sampled_index = index;
      }
    }
    *output_token = top_ids[sampled_index];
    if (output_confidence != nullptr) {
      *output_confidence =
          partial_max != nullptr && partial_sumexp != nullptr
              ? SlotTopProbability(partial_max, partial_sumexp, lse_count)
              : path_scores[sampled_index] * inverse_denominator;
    }
  } else {
    *output_token = top_ids[best_index];
    if (candidate_probabilities != nullptr) {
      for (uint32_t index = 0; index < selector_top_k; ++index)
        candidate_probabilities[index] = index == best_index ? 1.0F : 0.0F;
    }
    if (output_confidence != nullptr) {
      if (path_share) {
        *output_confidence =
            DFlashPathShare(path_scores, selector_top_k, best_index);
      } else if (partial_max != nullptr && partial_sumexp != nullptr) {
        *output_confidence =
            SlotTopProbability(partial_max, partial_sumexp, lse_count);
      } else {
        *output_confidence = 1.0F;
      }
    }
  }
}

template <uint32_t MaxTopK>
__global__ void dflash_selector_finalize_merged_batch_kernel(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, uint32_t* tokens,
    float* confidences, const float* uniforms, uint32_t* candidate_ids,
    float* candidate_probabilities, SelectorBatch batch, uint32_t merged_stride,
    uint32_t selector_rank, uint32_t selector_top_k,
    const float* partial_max, const float* partial_sumexp,
    uint32_t lse_count) {
  const auto sequence = batch.sequences[blockIdx.x];
  __shared__ uint32_t predecessor;
  if (threadIdx.x == 0U)
    predecessor = tokens[batch.token_offsets[blockIdx.x]];
  __syncthreads();
  for (uint32_t step = 0; step < sequence.count; ++step) {
    const uint32_t row = batch.row_offsets[blockIdx.x] + step;
    const uint32_t token = batch.token_offsets[blockIdx.x] + step;
    const uint64_t merged = uint64_t(row) * merged_stride;
    const uint64_t candidate = uint64_t(row) * selector_top_k;
    const uint64_t lse_row = uint64_t(row) * lse_count;
    FinalizeSelectorMerged<MaxTopK>(
        partial_scores + merged, partial_ids + merged,
        projected_hidden + uint64_t(row) * selector_rank, predecessor_codebook,
        successor_codebook, &predecessor, tokens + token + 1U,
        confidences == nullptr ? nullptr : confidences + row,
        sequence.temperature,
        sequence.temperature > 0.0F ? uniforms + row : nullptr,
        candidate_ids != nullptr ? candidate_ids + candidate : nullptr,
        candidate_probabilities != nullptr ? candidate_probabilities + candidate
                                           : nullptr,
        selector_rank, selector_top_k,
        partial_max == nullptr ? nullptr : partial_max + lse_row,
        partial_sumexp == nullptr ? nullptr : partial_sumexp + lse_row,
        lse_count, sequence.softcap, sequence.path_share, sequence.seen84,
        sequence.bias84, tokens + batch.token_offsets[blockIdx.x] + 1U, step);
    if (threadIdx.x == 0U)
      predecessor = tokens[token + 1U];
    __syncthreads();
  }
}

template <uint32_t MaxTopK>
__global__ void dflash_selector_finalize_kernel(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, const uint32_t* predecessor_token,
    uint32_t* output_token, float* output_confidence, float temperature,
    const float* sample_uniform, uint32_t* candidate_ids,
    float* candidate_probabilities, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k) {
  FinalizeSelector<MaxTopK>(partial_scores, partial_ids, projected_hidden,
                   predecessor_codebook, successor_codebook, predecessor_token,
                   output_token, output_confidence, temperature, sample_uniform,
                   candidate_ids, candidate_probabilities, partial_count,
                   selector_rank, selector_top_k, nullptr, nullptr, 0U, 0.0F);
}

template <uint32_t MaxTopK>
__global__ void dflash_selector_finalize_batch_kernel(
    const float* partial_scores, const uint32_t* partial_ids,
    const float* projected_hidden, const hip_bfloat16* predecessor_codebook,
    const hip_bfloat16* successor_codebook, uint32_t* tokens,
    float* confidences, const float* uniforms, uint32_t* candidate_ids,
    float* candidate_probabilities, SelectorBatch batch, uint32_t partial_count,
    uint32_t selector_rank, uint32_t selector_top_k,
    const float* partial_max, const float* partial_sumexp,
    uint32_t lse_count) {
  const auto sequence = batch.sequences[blockIdx.x];
  __shared__ uint32_t predecessor;
  if (threadIdx.x == 0U)
    predecessor = tokens[batch.token_offsets[blockIdx.x]];
  __syncthreads();
  for (uint32_t step = 0; step < sequence.count; ++step) {
    const uint32_t row = batch.row_offsets[blockIdx.x] + step;
    const uint32_t token = batch.token_offsets[blockIdx.x] + step;
    const uint64_t partial = uint64_t(row) * partial_count * selector_top_k;
    const uint64_t candidate = uint64_t(row) * selector_top_k;
    const uint64_t lse_row =
        uint64_t(row) * (lse_count != 0U ? lse_count : partial_count);
    FinalizeSelector<MaxTopK>(
        partial_scores + partial, partial_ids + partial,
        projected_hidden + uint64_t(row) * selector_rank, predecessor_codebook,
        successor_codebook, &predecessor, tokens + token + 1U,
        confidences == nullptr ? nullptr : confidences + row,
        sequence.temperature,
        sequence.temperature > 0.0F ? uniforms + row : nullptr,
        candidate_ids != nullptr ? candidate_ids + candidate : nullptr,
        candidate_probabilities != nullptr ? candidate_probabilities + candidate
                                           : nullptr,
        partial_count, selector_rank, selector_top_k,
        partial_max == nullptr ? nullptr : partial_max + lse_row,
        partial_sumexp == nullptr ? nullptr : partial_sumexp + lse_row,
        lse_count, sequence.softcap, sequence.path_share, sequence.seen84,
        sequence.bias84, tokens + batch.token_offsets[blockIdx.x] + 1U, step);
    // Thread zero publishes the predecessor for this sequence's next step.
    // Other sequences own separate token, probability and partial buffers.
    if (threadIdx.x == 0U)
      predecessor = tokens[token + 1U];
    __syncthreads();
  }
}

void LaunchDFlashGroupedDynamicConv(
    const float* input, const float* dynamic_coefficients,
    const float* base_kernel, float* output, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, hipStream_t stream) {
  const uint64_t total = static_cast<uint64_t>(num_tokens) * hidden_size;
  const uint32_t blocks = static_cast<uint32_t>((total + 255U) / 256U);
  dflash_grouped_dynamic_conv_kernel<<<blocks, 256, 0, stream>>>(
      input, dynamic_coefficients, base_kernel, output, num_tokens, hidden_size,
      kernel_size, group_size, side);
  SUPERROC_CHECK_LAUNCH("dflash_grouped_dynamic_conv_kernel");
}

void LaunchDFlashSiLUMul(float* gate, const float* up,
                         std::uint32_t total_elements, hipStream_t stream) {
  const uint32_t blocks = (total_elements + 255u) / 256u;
  dflash_silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, total_elements);
  SUPERROC_CHECK_LAUNCH("dflash_silu_mul_kernel");
}

__global__ void dflash_conv_residual_rmsnorm_kernel(
    const float* __restrict__ conv_input,
    const float* __restrict__ dynamic_coefficients,
    const float* __restrict__ base_kernel,
    const float* __restrict__ residual_in, float* __restrict__ residual_out,
    const float* __restrict__ norm_weight, float* __restrict__ normed_out,
    uint32_t num_tokens, uint32_t hidden_size, uint32_t kernel_size,
    uint32_t group_size, uint32_t side, float eps) {
  const uint32_t token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }
  const uint32_t tid = threadIdx.x;
  const uint32_t block = blockDim.x;
  const uint32_t groups = hidden_size / group_size;
  const uint32_t coefficients_per_token = 2U * kernel_size * groups;
  // Pass 1: conv + add in the separate launches' tap order, residual write,
  // sum of squares in the generic RMSNorm kernel's strided order.
  float sum_sq = 0.0F;
  for (uint32_t channel = tid; channel < hidden_size; channel += block) {
    const uint32_t group = channel / group_size;
    float sum = 0.0F;
    for (uint32_t tap = 0; tap < kernel_size; ++tap) {
      if (token < tap) {
        continue;
      }
      const uint64_t dynamic_index =
          static_cast<uint64_t>(token) * coefficients_per_token +
          (side * kernel_size + tap) * groups + group;
      const uint64_t base_index =
          static_cast<uint64_t>(side * kernel_size + tap) * hidden_size +
          channel;
      const uint64_t input_index =
          static_cast<uint64_t>(token - tap) * hidden_size + channel;
      sum += (base_kernel[base_index] + dynamic_coefficients[dynamic_index]) *
             conv_input[input_index];
    }
    const uint64_t idx = static_cast<uint64_t>(token) * hidden_size + channel;
    const float added = residual_in[idx] + sum;
    residual_out[idx] = added;
    sum_sq += added * added;
  }
  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (uint32_t stride = block / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(hidden_size);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (uint32_t channel = tid; channel < hidden_size; channel += block) {
    const uint64_t idx = static_cast<uint64_t>(token) * hidden_size + channel;
    const float w = norm_weight != nullptr ? norm_weight[channel] : 1.0F;
    normed_out[idx] = (residual_out[idx] * inv_rms) * w;
  }
}

void LaunchDFlashConvResidualRMSNorm(
    const float* conv_input, const float* dynamic_coefficients,
    const float* base_kernel, const float* residual_in, float* residual_out,
    const float* norm_weight, float* normed_out, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, float eps,
    hipStream_t stream) {
  if (conv_input == nullptr || dynamic_coefficients == nullptr ||
      base_kernel == nullptr || residual_in == nullptr ||
      residual_out == nullptr || normed_out == nullptr || num_tokens == 0U ||
      hidden_size == 0U || kernel_size == 0U || group_size == 0U ||
      hidden_size % group_size != 0U) {
    throw std::invalid_argument("invalid DFlash conv+add+norm shape");
  }
  dflash_conv_residual_rmsnorm_kernel<<<num_tokens, 256, 0, stream>>>(
      conv_input, dynamic_coefficients, base_kernel, residual_in, residual_out,
      norm_weight, normed_out, num_tokens, hidden_size, kernel_size,
      group_size, side, eps);
  SUPERROC_CHECK_LAUNCH("dflash_conv_residual_rmsnorm_kernel");
}

namespace {

__global__ void dflash_head_softcap_kernel(float* x, std::size_t total,
                                           float cap) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) {
    return;
  }
  x[i] = tanhf(x[i] * (1.0f / cap)) * cap;
}

}  // namespace

void LaunchDFlashHeadSoftcap(float* x, std::size_t total_elements, float cap,
                             hipStream_t stream) {
  // A draft head is at most draft_count x vocab here (16 x ~262k), far under
  // one grid of 256-thread blocks.
  const auto blocks =
      static_cast<unsigned int>((total_elements + 255u) / 256u);
  dflash_head_softcap_kernel<<<blocks, 256, 0, stream>>>(x, total_elements,
                                                         cap);
  SUPERROC_CHECK_LAUNCH("dflash_head_softcap_kernel");
}

namespace {

/// Shared launch geometry for both non-causal attention routes: one workgroup
/// per (draft token, query head) and one shared score slot per attended key.
struct DFlashAttentionLaunch {
  dim3 grid;
  std::size_t shared_bytes;
};

[[nodiscard]] DFlashAttentionLaunch DFlashAttentionGeometry(
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads) noexcept {
  const std::uint32_t history_start = current_pos + 1U > sliding_window
                                          ? current_pos + 1U - sliding_window
                                          : 0U;
  const std::uint32_t history_count =
      history_length > history_start ? history_length - history_start : 0U;
  return {.grid = dim3(block_count, num_q_heads),
          .shared_bytes = (history_count + block_count) * sizeof(float)};
}

}  // namespace

void LaunchDFlashNonCausalAttentionScalar(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity) {
  const auto geometry = DFlashAttentionGeometry(
      current_pos, history_length, block_count, sliding_window, num_q_heads);
  // One score per attended key plus the 256-float reduction row. Shipped
  // drafters take the wave route; this one has no long-history form.
  if (geometry.shared_bytes + 256U * sizeof(float) > kDFlashMaxSharedBytes) {
    throw std::invalid_argument(
        "DFlash scalar attention: attended keys exceed workgroup LDS");
  }
  dflash_noncausal_attention_kernel<<<geometry.grid, 256, geometry.shared_bytes,
                                      stream>>>(
      q, injected_k, injected_v, block_k, block_v, out, current_pos,
      history_length, block_count, sliding_window, num_q_heads, num_kv_heads,
      head_dim, scale, history_capacity);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_kernel");
}

void LaunchDFlashNonCausalAttentionWave(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity) {
  const auto geometry = DFlashAttentionGeometry(
      current_pos, history_length, block_count, sliding_window, num_q_heads);
  // Wider blocks benefit from two query heads per CTA. Keep narrow blocks
  // independent and leave enough LDS for both 256-thread reduction rows.
  const auto heads_per_kv = num_q_heads / num_kv_heads;
  if (block_count >= 4 && (heads_per_kv % 2U) == 0U &&
      geometry.shared_bytes <=
          (kDFlashMaxSharedBytes - 2U * 256U * sizeof(float)) / 2U) {
    auto grid = geometry.grid;
    grid.y /= 2U;
    dflash_noncausal_attention_wave_kernel<2>
        <<<grid, 256, 2U * geometry.shared_bytes, stream>>>(
            q, injected_k, injected_v, block_k, block_v, out, current_pos,
            history_length, block_count, sliding_window, num_q_heads,
            num_kv_heads, head_dim, scale, history_capacity, nullptr);
    SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_wave_kernel<2>");
    return;
  }
  // A score row longer than LDS (about 16K keys) cannot launch whole: a drafter
  // without a sliding window attends the full prompt, so tile it.
  if (geometry.shared_bytes + 256U * sizeof(float) > kDFlashMaxSharedBytes) {
    LaunchDFlashNonCausalAttentionTiled(
        q, injected_k, injected_v, block_k, block_v, out, current_pos,
        history_length, block_count, sliding_window, num_q_heads, num_kv_heads,
        head_dim, scale, stream, history_capacity, kDFlashAttentionTileKeys);
    return;
  }
  dflash_noncausal_attention_wave_kernel<1>
      <<<geometry.grid, 256, geometry.shared_bytes, stream>>>(
          q, injected_k, injected_v, block_k, block_v, out, current_pos,
          history_length, block_count, sliding_window, num_q_heads,
          num_kv_heads, head_dim, scale, history_capacity, nullptr);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_wave_kernel<1>");
}

void LaunchDFlashNonCausalAttentionTiled(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, std::uint32_t tile_keys) {
  constexpr std::size_t kThreads = 256;
  const bool pair_heads = block_count >= 4 && num_kv_heads != 0 &&
                          ((num_q_heads / num_kv_heads) % 2U) == 0U;
  const std::size_t heads = pair_heads ? 2U : 1U;
  if (tile_keys == 0 || (head_dim % 4U) != 0U ||
      head_dim > kDFlashTiledMaxDimsPerThread * kThreads ||
      heads * (tile_keys + kThreads) * sizeof(float) > kDFlashMaxSharedBytes) {
    throw std::invalid_argument("invalid DFlash tiled attention shape");
  }
  const std::size_t shared_bytes = heads * tile_keys * sizeof(float);
  if (pair_heads) {
    dflash_noncausal_attention_tiled_kernel<2>
        <<<dim3(block_count, num_q_heads / 2U), kThreads, shared_bytes,
           stream>>>(q, injected_k, injected_v, block_k, block_v, out,
                     current_pos, history_length, block_count, sliding_window,
                     num_q_heads, num_kv_heads, head_dim, scale,
                     history_capacity, tile_keys);
    SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_tiled_kernel<2>");
    return;
  }
  dflash_noncausal_attention_tiled_kernel<1>
      <<<dim3(block_count, num_q_heads), kThreads, shared_bytes, stream>>>(
          q, injected_k, injected_v, block_k, block_v, out, current_pos,
          history_length, block_count, sliding_window, num_q_heads,
          num_kv_heads, head_dim, scale, history_capacity, tile_keys);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_tiled_kernel<1>");
}

std::size_t DFlashAttentionSplitScratchElements(
    std::uint32_t block_count, std::uint32_t num_q_heads,
    std::uint32_t head_dim) noexcept {
  return std::size_t{kDFlashSplitMaxSplits} * block_count * num_q_heads *
         (std::size_t{head_dim} + 2U);
}

namespace {

/// Shape of one split-route launch: how many key ranges and how long each is.
struct DFlashSplitPlan {
  std::uint32_t splits;
  std::uint32_t keys_per_split;
};

[[nodiscard]] DFlashSplitPlan DFlashSplitGeometry(
    std::uint32_t total_k, std::uint32_t keys_per_split) noexcept {
  // Production ranges are at least kDFlashSplitKeysPerSplit keys and at most
  // kDFlashSplitTargetSplits per row; a forced length is capped at
  // kDFlashSplitMaxSplits ranges. Past either, the ranges get longer.
  std::uint32_t keys = keys_per_split == 0 ? kDFlashSplitKeysPerSplit
                                           : keys_per_split;
  const std::uint32_t most =
      keys_per_split == 0 ? kDFlashSplitTargetSplits : kDFlashSplitMaxSplits;
  const std::uint32_t fewest = (total_k + most - 1U) / most;
  keys = std::max(keys, std::max(fewest, 1U));
  return {.splits = (total_k + keys - 1U) / keys, .keys_per_split = keys};
}

}  // namespace

void LaunchDFlashNonCausalAttentionSplit(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch,
    std::size_t split_scratch_elements, std::uint32_t keys_per_split) {
  if (split_scratch == nullptr || block_count == 0 || num_kv_heads == 0 ||
      (num_q_heads % num_kv_heads) != 0U ||
      ((num_q_heads / num_kv_heads) % kDFlashSplitQueryHeads) != 0U ||
      (head_dim % 4U) != 0U || head_dim > kDFlashSplitThreads ||
      head_dim > kDFlashSplitMaxVec * 4U * 32U) {
    throw std::invalid_argument("invalid DFlash split attention shape");
  }
  const std::uint32_t history_start = current_pos + 1U > sliding_window
                                          ? current_pos + 1U - sliding_window
                                          : 0U;
  const std::uint32_t history_count =
      history_length > history_start ? history_length - history_start : 0U;
  const auto plan =
      DFlashSplitGeometry(history_count + block_count, keys_per_split);
  const std::size_t rows = std::size_t{block_count} * num_q_heads;
  if (plan.splits * rows * (std::size_t{head_dim} + 2U) >
      split_scratch_elements) {
    throw std::invalid_argument("DFlash split attention scratch too small");
  }
  // One score row per query head of the workgroup, at most 32 KiB in all so
  // the launch stays well under the 64 KiB a workgroup can address.
  const std::uint32_t tile_keys =
      std::min(plan.keys_per_split,
               kDFlashSplitScoreFloats / kDFlashSplitQueryHeads);
  const std::size_t shared_bytes =
      std::size_t{kDFlashSplitQueryHeads} * tile_keys * sizeof(float);
  float* partial_acc = split_scratch;
  float* partial_ml = split_scratch + plan.splits * rows * head_dim;
  dflash_noncausal_attention_split_kernel<<<
      dim3(block_count, num_q_heads / kDFlashSplitQueryHeads, plan.splits),
      kDFlashSplitThreads, shared_bytes, stream>>>(
      q, injected_k, injected_v, block_k, block_v, partial_acc, partial_ml,
      current_pos, history_length, block_count, sliding_window, num_q_heads,
      num_kv_heads, head_dim, scale, history_capacity, plan.keys_per_split,
      tile_keys);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_split_kernel");
  dflash_noncausal_attention_split_combine_kernel<<<
      dim3(block_count, num_q_heads), kDFlashSplitThreads, 0, stream>>>(
      partial_acc, partial_ml, out, block_count, num_q_heads, head_dim,
      plan.splits);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_split_combine_kernel");
}

bool DFlashAttentionSplitRowsFits(std::uint32_t block_count,
                                  std::uint32_t num_q_heads,
                                  std::uint32_t num_kv_heads,
                                  std::uint32_t head_dim) noexcept {
  return block_count > 0 && block_count <= kDFlashSplitRowsMaxRows &&
         num_q_heads > 0 && num_kv_heads > 0 &&
         (num_q_heads % num_kv_heads) == 0U &&
         ((num_q_heads / num_kv_heads) % kDFlashSplitQueryHeads) == 0U &&
         head_dim > 0 && (head_dim % 4U) == 0U &&
         head_dim <= kDFlashSplitThreads;
}

void LaunchDFlashNonCausalAttentionSplitRows(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch,
    std::size_t split_scratch_elements, std::uint32_t keys_per_split) {
  if (split_scratch == nullptr ||
      !DFlashAttentionSplitRowsFits(block_count, num_q_heads, num_kv_heads,
                                    head_dim) ||
      head_dim > kDFlashSplitMaxVec * 4U * 32U) {
    throw std::invalid_argument("invalid DFlash split-rows attention shape");
  }
  if (keys_per_split == 0) {
    keys_per_split = kDFlashSplitRowsKeysPerSplit;
  }
  const uint32_t history_start = current_pos + 1U > sliding_window
                                     ? current_pos + 1U - sliding_window
                                     : 0U;
  const uint32_t history_count = history_length > history_start
                                     ? history_length - history_start
                                     : 0U;
  const auto plan =
      DFlashSplitGeometry(history_count + block_count, keys_per_split);
  if (plan.splits > kDFlashSplitMaxSplits) {
    throw std::invalid_argument(
        "DFlash split-rows attention needs too many ranges");
  }
  const std::size_t rows = std::size_t{block_count} * num_q_heads;
  if (plan.splits * rows * (std::size_t{head_dim} + 2U) >
      split_scratch_elements) {
    throw std::invalid_argument(
        "DFlash split-rows attention scratch too small");
  }
  // Scores LDS is pass-rows x 4 heads x tile_keys (rows run in passes of
  // kDFlashSplitRowsPassRows); cap the tile so the launch stays well under
  // the 64 KiB a workgroup can address.
  const std::uint32_t tile_keys =
      std::min(plan.keys_per_split, kDFlashSplitRowsMaxTile);
  const std::size_t shared_bytes = std::size_t{kDFlashSplitRowsPassRows} *
                                   kDFlashSplitQueryHeads * tile_keys *
                                   sizeof(float);
  float* partial_acc = split_scratch;
  float* partial_ml = split_scratch + plan.splits * rows * head_dim;
  dflash_noncausal_attention_split_rows_kernel<<<
      dim3(num_q_heads / kDFlashSplitQueryHeads, plan.splits),
      kDFlashSplitThreads, shared_bytes, stream>>>(
      q, injected_k, injected_v, block_k, block_v, partial_acc, partial_ml,
      current_pos, history_length, block_count, sliding_window, num_q_heads,
      num_kv_heads, head_dim, scale, history_capacity, plan.keys_per_split,
      tile_keys);
  SUPERROC_CHECK_LAUNCH("dflash_noncausal_attention_split_rows_kernel");
  dflash_noncausal_attention_split_combine_kernel<<<
      dim3(block_count, num_q_heads), kDFlashSplitThreads, 0, stream>>>(
      partial_acc, partial_ml, out, block_count, num_q_heads, head_dim,
      plan.splits);
  SUPERROC_CHECK_LAUNCH(
      "dflash_noncausal_attention_split_combine_kernel (rows)");
}

void LaunchDFlashNonCausalAttention(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch,
    std::size_t split_scratch_elements, bool causal) {
  if (LaunchDFlashNonCausalAttentionMatrix(
          q, injected_k, injected_v, block_k, block_v, out, current_pos,
          history_length, block_count, sliding_window, num_q_heads,
          num_kv_heads, head_dim, scale, stream, history_capacity,
          split_scratch, split_scratch_elements, causal)) {
    return;
  }
  // Qwen4's eight-row block sees only positions through each query row.
  // The model loader restricts this route to GQA 16:2, dim 128, SWA 2048.
  if (causal) {
    const auto geometry = DFlashAttentionGeometry(
        current_pos, history_length, block_count, sliding_window, num_q_heads);
    auto grid = geometry.grid;
    grid.y /= 2U;
    dflash_noncausal_attention_wave_kernel<2, true>
        <<<grid, 256, 2U * geometry.shared_bytes, stream>>>(
            q, injected_k, injected_v, block_k, block_v, out, current_pos,
            history_length, block_count, sliding_window, num_q_heads,
            num_kv_heads, head_dim, scale, history_capacity, nullptr);
    SUPERROC_CHECK_LAUNCH("dflash_attention_wave_kernel<2, true>");
    return;
  }
  // Long histories spread their keys across the GPU; shorter ones keep the
  // routes below unchanged.
  if (split_scratch != nullptr && (head_dim % 4U) == 0U &&
      head_dim <= kDFlashSplitThreads && num_kv_heads != 0 &&
      (num_q_heads % num_kv_heads) == 0U &&
      ((num_q_heads / num_kv_heads) % kDFlashSplitQueryHeads) == 0U) {
    const std::uint32_t history_start =
        current_pos + 1U > sliding_window ? current_pos + 1U - sliding_window
                                          : 0U;
    const std::uint32_t history_count =
        history_length > history_start ? history_length - history_start : 0U;
    if (history_count + block_count >= kDFlashSplitMinKeys &&
        DFlashSplitGeometry(history_count + block_count, 0).splits *
                std::size_t{block_count} * num_q_heads *
                (std::size_t{head_dim} + 2U) <=
            split_scratch_elements) {
      LaunchDFlashNonCausalAttentionSplit(
          q, injected_k, injected_v, block_k, block_v, out, current_pos,
          history_length, block_count, sliding_window, num_q_heads,
          num_kv_heads, head_dim, scale, stream, history_capacity,
          split_scratch, split_scratch_elements, 0);
      return;
    }
  }
  // Coalesced float4 reads cover all shipped DFlash2 head dimensions.
  if ((head_dim % 4U) == 0U) {
    LaunchDFlashNonCausalAttentionWave(
        q, injected_k, injected_v, block_k, block_v, out, current_pos,
        history_length, block_count, sliding_window, num_q_heads, num_kv_heads,
        head_dim, scale, stream, history_capacity);
    return;
  }
  LaunchDFlashNonCausalAttentionScalar(
      q, injected_k, injected_v, block_k, block_v, out, current_pos,
      history_length, block_count, sliding_window, num_q_heads, num_kv_heads,
      head_dim, scale, stream, history_capacity);
}

bool DFlashAttentionDevicePosFits(std::uint32_t block_count,
                                  std::uint32_t sliding_window,
                                  std::uint32_t num_q_heads,
                                  std::uint32_t num_kv_heads,
                                  std::uint32_t head_dim) noexcept {
  if (block_count == 0 || sliding_window < 2 || num_q_heads == 0 ||
      num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
      head_dim == 0 || (head_dim % 4U) != 0U) {
    return false;
  }
  // Attended keys at the longest position: window-1 history keys plus the
  // block. Past the split route's threshold the direct entry point would
  // not take the wave kernel, so the device-position form cannot stand in.
  const std::uint64_t max_total =
      static_cast<std::uint64_t>(sliding_window - 1U) + block_count;
  if (max_total >= kDFlashSplitMinKeys) {
    return false;
  }
  const std::uint64_t max_shared = max_total * sizeof(float);
  if (block_count >= 4 && ((num_q_heads / num_kv_heads) % 2U) == 0U &&
      max_shared <=
          (kDFlashMaxSharedBytes - 2U * 256U * sizeof(float)) / 2U) {
    return true;
  }
  return max_shared + 256U * sizeof(float) <= kDFlashMaxSharedBytes;
}

void LaunchDFlashNonCausalAttentionDevicePos(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    const std::uint32_t* d_current_pos, std::uint32_t block_count,
    std::uint32_t sliding_window, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, float scale,
    hipStream_t stream, std::uint32_t history_capacity, bool causal) {
  if (d_current_pos == nullptr ||
      !DFlashAttentionDevicePosFits(block_count, sliding_window, num_q_heads,
                                    num_kv_heads, head_dim)) {
    throw std::invalid_argument(
        "DFlash device-position attention shape is unsupported");
  }
  const std::size_t max_shared =
      static_cast<std::size_t>(sliding_window - 1U + block_count) *
      sizeof(float);
  if (causal) {
    const auto heads_per_kv = num_q_heads / num_kv_heads;
    if (block_count >= 4 && (heads_per_kv % 2U) == 0U &&
        max_shared <=
            (kDFlashMaxSharedBytes - 2U * 256U * sizeof(float)) / 2U) {
      dflash_noncausal_attention_wave_kernel<2, true>
          <<<dim3(block_count, num_q_heads / 2U), 256, 2U * max_shared,
             stream>>>(q, injected_k, injected_v, block_k, block_v, out, 0,
                       0, block_count, sliding_window, num_q_heads,
                       num_kv_heads, head_dim, scale, history_capacity,
                       d_current_pos);
      SUPERROC_CHECK_LAUNCH(
          "dflash_noncausal_attention_wave_kernel<2, true> (device pos)");
      return;
    }
    dflash_noncausal_attention_wave_kernel<1, true>
        <<<dim3(block_count, num_q_heads), 256, max_shared, stream>>>(
            q, injected_k, injected_v, block_k, block_v, out, 0, 0,
            block_count, sliding_window, num_q_heads, num_kv_heads, head_dim,
            scale, history_capacity, d_current_pos);
    SUPERROC_CHECK_LAUNCH(
        "dflash_noncausal_attention_wave_kernel<1, true> (device pos)");
    return;
  }
  const auto heads_per_kv = num_q_heads / num_kv_heads;
  if (block_count >= 4 && (heads_per_kv % 2U) == 0U &&
      max_shared <=
          (kDFlashMaxSharedBytes - 2U * 256U * sizeof(float)) / 2U) {
    dflash_noncausal_attention_wave_kernel<2>
        <<<dim3(block_count, num_q_heads / 2U), 256, 2U * max_shared,
           stream>>>(q, injected_k, injected_v, block_k, block_v, out, 0, 0,
                     block_count, sliding_window, num_q_heads, num_kv_heads,
                     head_dim, scale, history_capacity, d_current_pos);
    SUPERROC_CHECK_LAUNCH(
        "dflash_noncausal_attention_wave_kernel<2> (device pos)");
    return;
  }
  dflash_noncausal_attention_wave_kernel<1>
      <<<dim3(block_count, num_q_heads), 256, max_shared, stream>>>(
          q, injected_k, injected_v, block_k, block_v, out, 0, 0, block_count,
          sliding_window, num_q_heads, num_kv_heads, head_dim, scale,
          history_capacity, d_current_pos);
  SUPERROC_CHECK_LAUNCH(
      "dflash_noncausal_attention_wave_kernel<1> (device pos)");
}

// In-place per-head Q/K RMSNorm + RoPE with the row position read from the
// device: the arithmetic of BatchedFusedQKNormRoPEKvWriteKernel's
// cache-free use (same 256-thread reduction, same pair rotation), for
// graph capture. One workgroup per (head, row); Q heads first, then KV.
__launch_bounds__(256, 4) __global__
    void dflash_qk_norm_rope_device_pos_kernel(
        float* __restrict__ q, float* __restrict__ k,
        const float* __restrict__ q_weight,
        const float* __restrict__ k_weight,
        const uint32_t* __restrict__ d_start_pos, uint32_t num_heads,
        uint32_t num_kv_heads, uint32_t head_dim, uint32_t rotary_dim,
        float rope_theta, float eps) {
  const uint32_t b = blockIdx.y;
  const uint32_t block = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const bool is_q = block < num_heads;
  const uint32_t h = is_q ? block : block - num_heads;
  if (!is_q && h >= num_kv_heads) {
    return;
  }
  const uint32_t cur_pos = *d_start_pos + b;
  const uint32_t half_rot = rotary_dim / 2U;
  __shared__ float s_norm[256];
  float* x_head = (is_q ? q : k) +
                  (static_cast<uint64_t>(b) *
                       (is_q ? num_heads : num_kv_heads) +
                   h) *
                      head_dim;
  const float* weight = is_q ? q_weight : k_weight;

  float sum_sq = 0.0F;
  for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = x_head[i];
    sum_sq += val * val;
  }
  s_norm[tid] = sum_sq;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_norm[tid] += s_norm[tid + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_norm[0] / static_cast<float>(head_dim) + eps);
  __syncthreads();

  for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    s_norm[i] = (x_head[i] * inv_rms) * w;
  }
  __syncthreads();

  for (uint32_t p = tid; p < half_rot; p += blockDim.x) {
    const float x0 = s_norm[p];
    const float x1 = s_norm[p + half_rot];
    const float exponent =
        static_cast<float>(2U * p) / static_cast<float>(rotary_dim);
    const float inv_freq = 1.0F / powf(rope_theta, exponent);
    const float angle = static_cast<float>(cur_pos) * inv_freq;
    const float cos_val = cosf(angle);
    const float sin_val = sinf(angle);
    x_head[p] = (x0 * cos_val) - (x1 * sin_val);
    x_head[p + half_rot] = (x0 * sin_val) + (x1 * cos_val);
  }
  for (uint32_t i = rotary_dim + tid; i < head_dim; i += blockDim.x) {
    x_head[i] = s_norm[i];
  }
}

__global__ void dflash_publish_drafts_kernel(
    const uint32_t* __restrict__ tokens, const float* __restrict__ confidences,
    const uint32_t* __restrict__ candidate_ids,
    const float* __restrict__ candidate_probabilities,
    uint32_t* __restrict__ publish, uint32_t count, uint32_t selector_top_k,
    uint32_t block_size) {
  const uint32_t candidates = count * selector_top_k;
  const uint32_t total = 2U * count + 2U * candidates;
  for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
       index += gridDim.x * blockDim.x) {
    if (index < count) {
      publish[index] = tokens[index + 1U];
    } else if (index < 2U * count) {
      publish[block_size + (index - count)] =
          __float_as_uint(confidences[index - count]);
    } else if (index < 2U * count + candidates) {
      if (candidate_ids != nullptr) {
        publish[2U * block_size + (index - 2U * count)] =
            candidate_ids[index - 2U * count];
      }
    } else if (candidate_probabilities != nullptr) {
      publish[2U * block_size + block_size * selector_top_k +
              (index - 2U * count - candidates)] =
          __float_as_uint(
              candidate_probabilities[index - 2U * count - candidates]);
    }
  }
}

void LaunchDFlashPublishDrafts(const std::uint32_t* tokens,
                               const float* confidences,
                               const std::uint32_t* candidate_ids,
                               const float* candidate_probabilities,
                               std::uint32_t* publish, std::uint32_t count,
                               std::uint32_t selector_top_k,
                               std::uint32_t block_size, hipStream_t stream) {
  if (tokens == nullptr || confidences == nullptr || publish == nullptr ||
      count == 0U || block_size < count) {
    throw std::invalid_argument("invalid DFlash draft publish shape");
  }
  const std::uint32_t total = 2U * count + 2U * count * selector_top_k;
  const std::uint32_t blocks = (total + 255U) / 256U;
  dflash_publish_drafts_kernel<<<blocks, 256, 0, stream>>>(
      tokens, confidences, candidate_ids, candidate_probabilities, publish,
      count, selector_top_k, block_size);
  SUPERROC_CHECK_LAUNCH("dflash_publish_drafts_kernel");
}

void LaunchDFlashQKNormRoPEDevicePos(
    float* q, float* k, const float* q_weight, const float* k_weight,
    const std::uint32_t* d_start_pos, std::uint32_t rows,
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t rotary_dim, float rope_theta,
    float eps, hipStream_t stream) {
  if (q == nullptr || k == nullptr || d_start_pos == nullptr || rows == 0 ||
      num_heads == 0 || num_kv_heads == 0 || head_dim == 0 ||
      head_dim > 256U || rotary_dim > head_dim || (rotary_dim % 2U) != 0U) {
    throw std::invalid_argument(
        "DFlash device-position QK norm/RoPE shape is unsupported");
  }
  dflash_qk_norm_rope_device_pos_kernel<<<dim3(num_heads + num_kv_heads, rows),
                                          256, 0, stream>>>(
      q, k, q_weight, k_weight, d_start_pos, num_heads, num_kv_heads,
      head_dim, rotary_dim, rope_theta, eps);
  SUPERROC_CHECK_LAUNCH("dflash_qk_norm_rope_device_pos_kernel");
}

std::size_t DFlashSelectorScratchElements(std::uint32_t vocab_size) noexcept {
  const std::size_t partial_count =
      (static_cast<std::size_t>(vocab_size) + kSelectorTokensPerBlock - 1U) /
      kSelectorTokensPerBlock;
  return partial_count * kMaxSelectorTopK;
}

void LaunchDFlashSelectorStep(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    const std::uint32_t* predecessor_token, std::uint32_t* output_token,
    float* output_confidence, float* partial_scores, std::uint32_t* partial_ids,
    float temperature, const float* sample_uniform,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::uint32_t vocab_size, std::uint32_t selector_rank,
    std::uint32_t selector_top_k, hipStream_t stream) {
  if (partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      selector_top_k == 0 || selector_top_k > kMaxSelectorTopK ||
      selector_top_k > vocab_size) {
    throw std::invalid_argument("invalid DFlash selector shape or scratch");
  }
  const std::uint32_t partial_count =
      (vocab_size + kSelectorTokensPerBlock - 1U) / kSelectorTokensPerBlock;
  if (selector_top_k <= 16U) {
    dflash_selector_partial_topk_kernel<16U><<<partial_count, kSelectorThreads,
                                               0, stream>>>(
        logits, partial_scores, partial_ids, vocab_size, selector_top_k,
        partial_count, 0U, 0U, nullptr, nullptr, nullptr);
  } else {
    dflash_selector_partial_topk_kernel<32U><<<partial_count, kSelectorThreads,
                                               0, stream>>>(
        logits, partial_scores, partial_ids, vocab_size, selector_top_k,
        partial_count, 0U, 0U, nullptr, nullptr, nullptr);
  }
  SUPERROC_CHECK_LAUNCH("dflash_selector_partial_topk_kernel");
  if (selector_top_k <= 16U) {
    dflash_selector_finalize_kernel<16U><<<1, kSelectorThreads, 0, stream>>>(
      partial_scores, partial_ids, projected_hidden,
      static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
      static_cast<const hip_bfloat16*>(successor_codebook_bf16),
      predecessor_token, output_token, output_confidence, temperature,
      sample_uniform, candidate_ids, candidate_probabilities, partial_count,
      selector_rank, selector_top_k);
  } else {
    dflash_selector_finalize_kernel<32U><<<1, kSelectorThreads, 0, stream>>>(
        partial_scores, partial_ids, projected_hidden,
        static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
        static_cast<const hip_bfloat16*>(successor_codebook_bf16),
        predecessor_token, output_token, output_confidence, temperature,
        sample_uniform, candidate_ids, candidate_probabilities, partial_count,
        selector_rank, selector_top_k);
  }
  SUPERROC_CHECK_LAUNCH("dflash_selector_finalize_kernel");
}

std::uint32_t DFlashSelectorPartialBlocks(std::uint32_t vocab_size,
                                          std::uint32_t head_rows,
                                          std::uint32_t tail_start) noexcept {
  const auto blocks = [](std::uint32_t tokens) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(tokens) + kSelectorTokensPerBlock - 1U) /
        kSelectorTokensPerBlock);
  };
  if (vocab_size == 0) {
    return 0;
  }
  if (head_rows == 0U) {
    return blocks(vocab_size);
  }
  const std::uint32_t tail =
      tail_start < vocab_size ? vocab_size - tail_start : 0U;
  return blocks(head_rows) + blocks(tail);
}

// Exact rescore of shortlisted head rows: one 32-lane wave per (proposal
// row, partial candidate) dots the candidate's Q8_0 head row with the row's
// hidden state and overwrites the approximate partial score in place, so
// the unchanged finalize kernel above sees exact scores for every id it
// can pick. Slots the partial scan left at -infinity (a chunk shorter
// than the top-k) keep that score instead of gaining id zero's logit.
__global__ void __launch_bounds__(256)
    dflash_selector_rescore_q8_kernel(const std::uint8_t* __restrict__ head,
                                      const float* __restrict__ hidden,
                                      const uint32_t* __restrict__ partial_ids,
                                      float* __restrict__ partial_scores,
                                      uint32_t candidates_per_row,
                                      uint32_t hidden_size, uint64_t total) {
  const uint64_t wave =
      static_cast<uint64_t>(blockIdx.x) * (blockDim.x / 32U) + threadIdx.x / 32U;
  if (wave >= total) {
    return;
  }
  const uint32_t lane = threadIdx.x % 32U;
  const uint64_t row = wave / candidates_per_row;
  const uint32_t id = partial_ids[wave];
  const std::uint8_t* weights =
      head + static_cast<uint64_t>(id) * (hidden_size / 32U) * 34U;
  const float* x = hidden + row * hidden_size;
  float acc = 0.0F;
  for (uint32_t blk = 0; blk < hidden_size / 32U; ++blk) {
    const std::uint8_t* block = weights + blk * 34U;
    __half d;
    __builtin_memcpy(&d, block, sizeof(d));
    acc += __half2float(d) *
           static_cast<float>(static_cast<std::int8_t>(block[2U + lane])) *
           x[blk * 32U + lane];
  }
#pragma unroll
  for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
    acc += __shfl_xor(acc, offset, 32);
  }
  if (lane == 0U && partial_scores[wave] != -INFINITY) {
    partial_scores[wave] = acc;
  }
}

// Top-`cap` merge of one proposal row's approximate partials, in place at
// the row's own partial offset: the partials are staged in shared memory
// and every candidate counts how many partials beat it (ties keep the
// earlier slot), so candidates ranked below the cap write themselves to
// the row front in parallel. A serial thread-zero fold over per-thread
// lists measured +1.1 ms of selection time when served (its capped list
// lives in local memory and every shift is a dependent load), hence the
// rank count. The compact kernel below then packs the rows at the
// capped stride the finalize kernel strides by, one launch per row, in
// order: a row's new place overlaps the old place of the rows before
// it. The launcher only caps when the partials fit the shared staging
// bound below.
__global__ void dflash_selector_shortlist_merge_kernel(
    float* __restrict__ partial_scores, uint32_t* __restrict__ partial_ids,
    uint32_t candidates_per_row, uint32_t cap) {
  constexpr uint32_t kMaxPartials = kSelectorThreads * kMaxSelectorTopK;
  __shared__ float shared_scores[kMaxPartials];
  __shared__ uint32_t shared_ids[kMaxPartials];
  float* row_scores =
      partial_scores + uint64_t(blockIdx.x) * candidates_per_row;
  uint32_t* row_ids = partial_ids + uint64_t(blockIdx.x) * candidates_per_row;
  for (uint32_t index = threadIdx.x; index < candidates_per_row;
       index += blockDim.x) {
    shared_scores[index] = row_scores[index];
    shared_ids[index] = row_ids[index];
  }
  __syncthreads();
  for (uint32_t index = threadIdx.x; index < candidates_per_row;
       index += blockDim.x) {
    const float score = shared_scores[index];
    uint32_t rank = 0;
    // No early exit at the cap: lanes of a wave scan together anyway,
    // and the branch measured slower than the full count.
    for (uint32_t other = 0; other < candidates_per_row; ++other) {
      rank += (shared_scores[other] > score ||
               (shared_scores[other] == score && other < index))
                  ? 1U
                  : 0U;
    }
    if (rank < cap) {
      row_scores[rank] = score;
      row_ids[rank] = shared_ids[index];
    }
  }
}

// One thread per capped slot (cap <= 256, the launcher validates): read
// every slot before any write, because row r's destination can sit on a
// slot another thread still has to read when the cap is close to the
// partial count. It can also sit on the slots of a lower row, so each row is
// a launch of its own, in ascending order.
__global__ void __launch_bounds__(256)
    dflash_selector_shortlist_compact_kernel(
        float* partial_scores, uint32_t* partial_ids,
        uint32_t candidates_per_row, uint32_t cap, uint32_t row) {
  float score = 0.0F;
  uint32_t id = 0;
  if (threadIdx.x < cap) {
    const uint64_t from = uint64_t(row) * candidates_per_row + threadIdx.x;
    score = partial_scores[from];
    id = partial_ids[from];
  }
  __syncthreads();
  if (threadIdx.x < cap) {
    partial_scores[uint64_t(row) * cap + threadIdx.x] = score;
    partial_ids[uint64_t(row) * cap + threadIdx.x] = id;
  }
}

// Radix top-cap select: the exact global top-cap of the
// approximate logits per proposal row, replacing the per-chunk partial
// scan + merge + compact above on the capped route. A timing split
// puts the selector-hidden GEMM at 0.021 ms of the 0.938 ms markov span
// and the select kernels at 0.917, with the partial scan instruction-
// bound (per-element sorted-list inserts in local memory); streamed
// 8-bit-digit histogram passes over the monotonic float-bit key read
// the same logits at memory speed. Four digit passes narrow to the
// threshold key, then one gather pass writes the capped layout the
// rescore and finalize kernels already consume (cap slots per row at
// the row front, any order). Elements tied exactly at the threshold
// key fill the remaining slots in atomic arrival order; tied logits
// are interchangeable candidates and drafting stays lossless. The
// first pass also writes the per-chunk log-sum-exp pairs, grouped by
// the radix chunk instead of the partial scan's narrower one.
// Per-row scratch (uint32): [0,256) digit histogram, then the select
// state (prefix key, remaining fills, count above threshold, gather
// counters); zeroed by the launcher before every call.
constexpr uint32_t kRadixThreads = 256;
constexpr uint32_t kRadixChunkTokens = 8192;
constexpr uint32_t kRadixSubHists = 8;
constexpr uint32_t kRadixRowUints = 288;
constexpr uint32_t kRadixPrefixAt = 256;
constexpr uint32_t kRadixRemainingAt = 257;
constexpr uint32_t kRadixCountGtAt = 258;
constexpr uint32_t kRadixOutGtAt = 259;
constexpr uint32_t kRadixOutEqAt = 260;

__device__ __forceinline__ uint32_t DFlashRadixKey(float value) {
  const uint32_t bits = __float_as_uint(value);
  return bits ^ ((bits & 0x80000000U) != 0U ? 0xFFFFFFFFU : 0x80000000U);
}

__global__ void __launch_bounds__(kRadixThreads)
    dflash_selector_radix_hist_kernel(const float* __restrict__ logits,
                                      uint32_t* __restrict__ scratch,
                                      uint32_t vocab_size, uint32_t shift,
                                      uint32_t chunk_count,
                                      float* __restrict__ partial_max,
                                      float* __restrict__ partial_sumexp) {
  __shared__ uint32_t shared_hist[kRadixSubHists * 256U];
  __shared__ float shared_lse_max[kRadixThreads];
  __shared__ float shared_lse_sum[kRadixThreads];
  for (uint32_t index = threadIdx.x; index < kRadixSubHists * 256U;
       index += kRadixThreads) {
    shared_hist[index] = 0U;
  }
  uint32_t* row_scratch = scratch + uint64_t(blockIdx.y) * kRadixRowUints;
  const uint32_t prefix = row_scratch[kRadixPrefixAt];
  const float* row_logits = logits + uint64_t(blockIdx.y) * vocab_size;
  const bool want_lse = shift == 24U && partial_max != nullptr;
  __syncthreads();
  float thread_max = -INFINITY;
  float thread_sum = 0.0F;
  const uint32_t begin = blockIdx.x * kRadixChunkTokens;
  const uint32_t end =
      begin + kRadixChunkTokens < vocab_size ? begin + kRadixChunkTokens
                                             : vocab_size;
  const uint32_t sub_hist = (threadIdx.x >> 5U) * 256U;
  for (uint32_t token = begin + threadIdx.x; token < end;
       token += kRadixThreads) {
    const float value = row_logits[token];
    const uint32_t key = DFlashRadixKey(value);
    if (shift == 24U || (key >> (shift + 8U)) == prefix) {
      atomicAdd(&shared_hist[sub_hist + ((key >> shift) & 0xFFU)], 1U);
    }
    if (want_lse && value != -INFINITY) {
      if (value > thread_max) {
        thread_sum = thread_sum * __expf(thread_max - value) + 1.0F;
        thread_max = value;
      } else {
        thread_sum += __expf(value - thread_max);
      }
    }
  }
  __syncthreads();
  {
    uint32_t total = 0U;
#pragma unroll
    for (uint32_t sub = 0; sub < kRadixSubHists; ++sub) {
      total += shared_hist[sub * 256U + threadIdx.x];
    }
    if (total != 0U) {
      atomicAdd(&row_scratch[threadIdx.x], total);
    }
  }
  if (!want_lse) {
    return;
  }
  shared_lse_max[threadIdx.x] = thread_max;
  shared_lse_sum[threadIdx.x] = thread_sum;
  __syncthreads();
  for (uint32_t stride = kRadixThreads / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      MergeLogSumExp(shared_lse_max[threadIdx.x + stride],
                     shared_lse_sum[threadIdx.x + stride],
                     &shared_lse_max[threadIdx.x],
                     &shared_lse_sum[threadIdx.x]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    const uint64_t at = uint64_t(blockIdx.y) * chunk_count + blockIdx.x;
    partial_max[at] = shared_lse_max[0];
    partial_sumexp[at] = shared_lse_sum[0];
  }
}

__global__ void __launch_bounds__(kRadixThreads)
    dflash_selector_radix_threshold_kernel(uint32_t* __restrict__ scratch,
                                           uint32_t cap, uint32_t shift) {
  __shared__ uint32_t shared_hist[256];
  uint32_t* row_scratch = scratch + uint64_t(blockIdx.x) * kRadixRowUints;
  shared_hist[threadIdx.x] = row_scratch[threadIdx.x];
  __syncthreads();
  row_scratch[threadIdx.x] = 0U;
  if (threadIdx.x != 0U) {
    return;
  }
  uint32_t prefix = row_scratch[kRadixPrefixAt];
  uint32_t remaining =
      shift == 24U ? cap : row_scratch[kRadixRemainingAt];
  uint32_t count_gt = row_scratch[kRadixCountGtAt];
  uint32_t above = 0U;
  for (int digit = 255; digit >= 0; --digit) {
    const uint32_t count = shared_hist[digit];
    if (above + count >= remaining) {
      prefix = shift == 24U ? static_cast<uint32_t>(digit)
                             : (prefix << 8U) | static_cast<uint32_t>(digit);
      count_gt += above;
      remaining -= above;
      break;
    }
    above += count;
  }
  row_scratch[kRadixPrefixAt] = prefix;
  row_scratch[kRadixRemainingAt] = remaining;
  row_scratch[kRadixCountGtAt] = count_gt;
}

__global__ void __launch_bounds__(kRadixThreads)
    dflash_selector_radix_gather_kernel(const float* __restrict__ logits,
                                        uint32_t* __restrict__ scratch,
                                        float* __restrict__ partial_scores,
                                        uint32_t* __restrict__ partial_ids,
                                        uint32_t vocab_size, uint32_t cap) {
  uint32_t* row_scratch = scratch + uint64_t(blockIdx.y) * kRadixRowUints;
  const uint32_t threshold = row_scratch[kRadixPrefixAt];
  const uint32_t count_gt = row_scratch[kRadixCountGtAt];
  const uint32_t remaining = row_scratch[kRadixRemainingAt];
  const float* row_logits = logits + uint64_t(blockIdx.y) * vocab_size;
  float* out_scores = partial_scores + uint64_t(blockIdx.y) * cap;
  uint32_t* out_ids = partial_ids + uint64_t(blockIdx.y) * cap;
  const uint32_t begin = blockIdx.x * kRadixChunkTokens;
  const uint32_t end =
      begin + kRadixChunkTokens < vocab_size ? begin + kRadixChunkTokens
                                             : vocab_size;
  for (uint32_t token = begin + threadIdx.x; token < end;
       token += kRadixThreads) {
    const float value = row_logits[token];
    const uint32_t key = DFlashRadixKey(value);
    if (key > threshold) {
      const uint32_t at = atomicAdd(&row_scratch[kRadixOutGtAt], 1U);
      out_scores[at] = value;
      out_ids[at] = token;
    } else if (key == threshold) {
      const uint32_t at = atomicAdd(&row_scratch[kRadixOutEqAt], 1U);
      if (at < remaining) {
        out_scores[count_gt + at] = value;
        out_ids[count_gt + at] = token;
      }
    }
  }
}

std::size_t DFlashSelectorRadixScratchBytes(std::uint32_t rows) noexcept {
  return static_cast<std::size_t>(rows) * kRadixRowUints *
         sizeof(std::uint32_t);
}

void LaunchDFlashSelectorShortlistBatch(
    const float* approx_logits, const void* exact_head_q8_0,
    const float* logit_hidden, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t hidden_size, std::uint32_t selector_rank,
    std::uint32_t selector_top_k, hipStream_t stream, float* partial_max,
    float* partial_sumexp, std::uint32_t shortlist_cap, void* radix_scratch,
    std::size_t radix_scratch_bytes) {
  if (sequences.empty() || sequences.size() > 8 || approx_logits == nullptr ||
      exact_head_q8_0 == nullptr || logit_hidden == nullptr ||
      projected_hidden == nullptr || predecessor_codebook_bf16 == nullptr ||
      successor_codebook_bf16 == nullptr || tokens == nullptr ||
      partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      hidden_size == 0 || hidden_size % 32U != 0 || selector_rank == 0 ||
      selector_top_k == 0 || selector_top_k > kMaxSelectorTopK ||
      selector_top_k > vocab_size ||
      (shortlist_cap != 0U &&
       (shortlist_cap < selector_top_k || shortlist_cap > 256U ||
        shortlist_cap % selector_top_k != 0U)))
    throw std::invalid_argument(
        "invalid DFlash selector shortlist batch or scratch");
  SelectorBatch batch{};
  std::uint32_t rows = 0;
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto sequence = sequences[index];
    if (sequence.count == 0 ||
        sequence.count >
            std::numeric_limits<std::uint32_t>::max() - 8U - rows ||
        !std::isfinite(sequence.temperature) || sequence.temperature < 0.0F ||
        !std::isfinite(sequence.softcap) || sequence.softcap < 0.0F ||
        (sequence.temperature > 0.0F && uniforms == nullptr))
      throw std::invalid_argument("invalid DFlash selector sequence");
    batch.sequences[index] = sequence;
    batch.row_offsets[index] = rows;
    batch.token_offsets[index] = rows + static_cast<std::uint32_t>(index);
    rows += sequence.count;
  }
  const std::uint32_t partial_count = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(vocab_size) + kSelectorTokensPerBlock - 1U) /
      kSelectorTokensPerBlock);
  const std::uint32_t partials_per_row = partial_count * selector_top_k;
  // The merge stages every partial in shared memory (so the capped list
  // is the exact top-cap of the partials) only while they fit its bound;
  // larger vocabularies keep the uncapped rescore instead of an
  // approximate cap.
  const bool capped =
      shortlist_cap != 0U && partials_per_row > shortlist_cap &&
      partials_per_row <= kSelectorThreads * kMaxSelectorTopK;
  // Radix form of the same cap (scratch provided by the caller): no
  // partial scan, merge or compact; its chunk count strides the
  // log-sum-exp pairs it writes instead.
  const std::uint32_t radix_chunk_count = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(vocab_size) + kRadixChunkTokens - 1U) /
      kRadixChunkTokens);
  const bool radix_capped =
      shortlist_cap != 0U && partials_per_row > shortlist_cap &&
      shortlist_cap < vocab_size && radix_scratch != nullptr &&
      radix_scratch_bytes >= DFlashSelectorRadixScratchBytes(rows);
  if (radix_capped) {
    auto* scratch = static_cast<std::uint32_t*>(radix_scratch);
    if (hipMemsetAsync(radix_scratch, 0,
                       DFlashSelectorRadixScratchBytes(rows), stream) !=
        hipSuccess) {
      throw std::runtime_error("DFlash radix scratch clear failed");
    }
    for (std::uint32_t shift = 24U;; shift -= 8U) {
      dflash_selector_radix_hist_kernel<<<dim3(radix_chunk_count, rows),
                                          kRadixThreads, 0, stream>>>(
          approx_logits, scratch, vocab_size, shift, radix_chunk_count,
          partial_max, partial_sumexp);
      SUPERROC_CHECK_LAUNCH("dflash_selector_radix_hist_kernel");
      dflash_selector_radix_threshold_kernel<<<rows, kRadixThreads, 0,
                                               stream>>>(
          scratch, shortlist_cap, shift);
      SUPERROC_CHECK_LAUNCH("dflash_selector_radix_threshold_kernel");
      if (shift == 0U) {
        break;
      }
    }
    dflash_selector_radix_gather_kernel<<<dim3(radix_chunk_count, rows),
                                          kRadixThreads, 0, stream>>>(
        approx_logits, scratch, partial_scores, partial_ids, vocab_size,
        shortlist_cap);
    SUPERROC_CHECK_LAUNCH("dflash_selector_radix_gather_kernel");
  } else {
    const auto launch_partials = [&]<std::uint32_t MaxTopK>() {
      dflash_selector_partial_topk_kernel<MaxTopK>
          <<<dim3(partial_count, rows), kSelectorThreads, 0, stream>>>(
              approx_logits, partial_scores, partial_ids, vocab_size,
              selector_top_k, partial_count, 0U, 0U, partial_max,
              partial_sumexp, nullptr);
    };
    if (selector_top_k <= 16U) {
      launch_partials.template operator()<16U>();
    } else {
      launch_partials.template operator()<32U>();
    }
    SUPERROC_CHECK_LAUNCH("dflash_selector_partial_topk_kernel (shortlist)");
    if (capped) {
      dflash_selector_shortlist_merge_kernel<<<rows, kSelectorThreads, 0,
                                               stream>>>(
          partial_scores, partial_ids, partials_per_row, shortlist_cap);
      SUPERROC_CHECK_LAUNCH("dflash_selector_shortlist_merge_kernel");
      for (std::uint32_t row = 1; row < rows; ++row) {
        dflash_selector_shortlist_compact_kernel<<<1, 256, 0, stream>>>(
            partial_scores, partial_ids, partials_per_row, shortlist_cap, row);
        SUPERROC_CHECK_LAUNCH("dflash_selector_shortlist_compact_kernel");
      }
    }
  }
  const bool any_capped = radix_capped || capped;
  const std::uint32_t candidates_per_row =
      any_capped ? shortlist_cap : partials_per_row;
  const std::uint32_t finalize_partial_count =
      any_capped ? shortlist_cap / selector_top_k : partial_count;
  const std::uint32_t lse_count =
      radix_capped ? radix_chunk_count : (capped ? partial_count : 0U);
  const std::uint64_t total_candidates =
      static_cast<std::uint64_t>(rows) * candidates_per_row;
  constexpr std::uint32_t kRescoreThreads = 256;
  const std::uint64_t rescore_blocks =
      (total_candidates + (kRescoreThreads / 32U) - 1U) /
      (kRescoreThreads / 32U);
  dflash_selector_rescore_q8_kernel<<<static_cast<unsigned int>(
                                           rescore_blocks),
                                       kRescoreThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(exact_head_q8_0), logit_hidden,
      partial_ids, partial_scores, candidates_per_row, hidden_size,
      total_candidates);
  SUPERROC_CHECK_LAUNCH("dflash_selector_rescore_q8_kernel");
  const auto launch_finalize = [&]<std::uint32_t MaxTopK>() {
    dflash_selector_finalize_batch_kernel<MaxTopK>
        <<<sequences.size(), kSelectorThreads, 0, stream>>>(
            partial_scores, partial_ids, projected_hidden,
            static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
            static_cast<const hip_bfloat16*>(successor_codebook_bf16), tokens,
            confidences, uniforms, candidate_ids, candidate_probabilities,
            batch, finalize_partial_count, selector_rank, selector_top_k,
            partial_max, partial_sumexp, lse_count);
  };
  if (selector_top_k <= 16U) {
    launch_finalize.template operator()<16U>();
  } else {
    launch_finalize.template operator()<32U>();
  }
  SUPERROC_CHECK_LAUNCH(
      "dflash_selector_finalize_batch_kernel (shortlist)");
}

void LaunchDFlashSelectorBatch(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t selector_rank, std::uint32_t selector_top_k,
    hipStream_t stream, std::uint32_t head_rows, const float* tail_logits,
    std::uint32_t tail_start, float* partial_max, float* partial_sumexp,
    const float* table_logits, const std::int32_t* table_ids,
    std::uint32_t table_rows) {
  if (sequences.empty() || sequences.size() > 8 || logits == nullptr ||
      projected_hidden == nullptr || predecessor_codebook_bf16 == nullptr ||
      successor_codebook_bf16 == nullptr || tokens == nullptr ||
      partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      selector_rank == 0 || selector_top_k == 0 ||
      selector_top_k > kMaxSelectorTopK || selector_top_k > vocab_size)
    throw std::invalid_argument("invalid DFlash selector batch or scratch");
  if (table_rows != 0U &&
      (head_rows == 0U || table_logits == nullptr || table_ids == nullptr))
    throw std::invalid_argument("invalid DFlash selector draft table");
  // A trimmed head covers [0, head_rows) and the tail [tail_start, vocab).
  if ((head_rows == 0U && tail_start != 0U) ||
      (head_rows != 0U && (tail_logits == nullptr || head_rows > tail_start ||
                           tail_start >= vocab_size)))
    throw std::invalid_argument("invalid DFlash selector trim");
  SelectorBatch batch{};
  std::uint32_t rows = 0;
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto sequence = sequences[index];
    if (sequence.count == 0 ||
        sequence.count >
            std::numeric_limits<std::uint32_t>::max() - 8U - rows ||
        !std::isfinite(sequence.temperature) || sequence.temperature < 0.0F ||
        !std::isfinite(sequence.softcap) || sequence.softcap < 0.0F ||
        (sequence.temperature > 0.0F && uniforms == nullptr))
      throw std::invalid_argument("invalid DFlash selector sequence");
    batch.sequences[index] = sequence;
    batch.row_offsets[index] = rows;
    batch.token_offsets[index] = rows + static_cast<std::uint32_t>(index);
    rows += sequence.count;
  }
  const std::uint32_t head = head_rows != 0U ? head_rows : vocab_size;
  const std::uint32_t tail = head_rows != 0U ? vocab_size - tail_start : 0U;
  const auto blocks = [](std::uint32_t tokens) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(tokens) + kSelectorTokensPerBlock - 1U) /
        kSelectorTokensPerBlock);
  };
  const std::uint32_t head_blocks = blocks(head);
  const std::uint32_t tail_blocks = blocks(tail);
  const std::uint32_t table_blocks = blocks(table_rows);
  const std::uint32_t partial_count = head_blocks + tail_blocks + table_blocks;
  if (selector_top_k <= 16U) {
    dflash_selector_partial_topk_kernel<16U><<<dim3(head_blocks, rows),
                                               kSelectorThreads, 0, stream>>>(
        logits, partial_scores, partial_ids, head, selector_top_k,
        partial_count, 0U, 0U, partial_max, partial_sumexp, nullptr);
    if (tail_blocks != 0U) {
      dflash_selector_partial_topk_kernel<16U><<<dim3(tail_blocks, rows),
                                                 kSelectorThreads, 0, stream>>>(
          tail_logits, partial_scores, partial_ids, tail, selector_top_k,
          partial_count, head_blocks, tail_start, partial_max, partial_sumexp,
          nullptr);
    }
    if (table_blocks != 0U) {
      dflash_selector_partial_topk_kernel<16U><<<dim3(table_blocks, rows),
                                                 kSelectorThreads, 0, stream>>>(
          table_logits, partial_scores, partial_ids, table_rows,
          selector_top_k, partial_count, head_blocks + tail_blocks, 0U,
          partial_max, partial_sumexp, table_ids);
    }
  } else {
    dflash_selector_partial_topk_kernel<32U><<<dim3(head_blocks, rows),
                                               kSelectorThreads, 0, stream>>>(
        logits, partial_scores, partial_ids, head, selector_top_k,
        partial_count, 0U, 0U, partial_max, partial_sumexp, nullptr);
    if (tail_blocks != 0U) {
      dflash_selector_partial_topk_kernel<32U><<<dim3(tail_blocks, rows),
                                                 kSelectorThreads, 0, stream>>>(
          tail_logits, partial_scores, partial_ids, tail, selector_top_k,
          partial_count, head_blocks, tail_start, partial_max, partial_sumexp,
          nullptr);
    }
    if (table_blocks != 0U) {
      dflash_selector_partial_topk_kernel<32U><<<dim3(table_blocks, rows),
                                                 kSelectorThreads, 0, stream>>>(
          table_logits, partial_scores, partial_ids, table_rows,
          selector_top_k, partial_count, head_blocks + tail_blocks, 0U,
          partial_max, partial_sumexp, table_ids);
    }
  }
  SUPERROC_CHECK_LAUNCH("dflash_selector_partial_topk_kernel");
  if (selector_top_k <= 16U) {
    dflash_selector_finalize_batch_kernel<16U><<<sequences.size(),
                                                 kSelectorThreads, 0, stream>>>(
        partial_scores, partial_ids, projected_hidden,
        static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
        static_cast<const hip_bfloat16*>(successor_codebook_bf16), tokens,
        confidences, uniforms, candidate_ids, candidate_probabilities, batch,
        partial_count, selector_rank, selector_top_k, partial_max,
        partial_sumexp, 0U);
  } else {
    dflash_selector_finalize_batch_kernel<32U><<<sequences.size(),
                                                 kSelectorThreads, 0, stream>>>(
        partial_scores, partial_ids, projected_hidden,
        static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
        static_cast<const hip_bfloat16*>(successor_codebook_bf16), tokens,
        confidences, uniforms, candidate_ids, candidate_probabilities, batch,
        partial_count, selector_rank, selector_top_k, partial_max,
        partial_sumexp, 0U);
  }
  SUPERROC_CHECK_LAUNCH("dflash_selector_finalize_batch_kernel");
}

std::uint32_t DFlashSelectorMergedPartialBlocks(
    std::uint32_t vocab_size, std::uint32_t head_rows, std::uint32_t tail_start,
    std::uint32_t table_rows) noexcept {
  const auto blocks = [](std::uint32_t tokens) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(tokens) +
         kSelectorMergedTokensPerBlock - 1U) /
        kSelectorMergedTokensPerBlock);
  };
  if (vocab_size == 0) {
    return 0;
  }
  if (head_rows == 0U) {
    return blocks(vocab_size);
  }
  const std::uint32_t tail =
      tail_start < vocab_size ? vocab_size - tail_start : 0U;
  return blocks(head_rows) + blocks(tail) + blocks(table_rows);
}

void LaunchDFlashSelectorBatchMerged(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t selector_rank, std::uint32_t selector_top_k,
    hipStream_t stream, std::uint32_t head_rows, const float* tail_logits,
    std::uint32_t tail_start, float* partial_max, float* partial_sumexp,
    const float* table_logits, const std::int32_t* table_ids,
    std::uint32_t table_rows) {
  if (sequences.empty() || sequences.size() > 8 || logits == nullptr ||
      projected_hidden == nullptr || predecessor_codebook_bf16 == nullptr ||
      successor_codebook_bf16 == nullptr || tokens == nullptr ||
      partial_scores == nullptr || partial_ids == nullptr || vocab_size == 0 ||
      selector_rank == 0 || selector_top_k == 0 ||
      selector_top_k > kMaxSelectorTopK || selector_top_k > vocab_size)
    throw std::invalid_argument("invalid DFlash selector batch or scratch");
  if (table_rows != 0U &&
      (head_rows == 0U || table_logits == nullptr || table_ids == nullptr))
    throw std::invalid_argument("invalid DFlash selector draft table");
  if ((head_rows == 0U && tail_start != 0U) ||
      (head_rows != 0U && (tail_logits == nullptr || head_rows > tail_start ||
                           tail_start >= vocab_size)))
    throw std::invalid_argument("invalid DFlash selector trim");
  SelectorBatch batch{};
  std::uint32_t rows = 0;
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto sequence = sequences[index];
    if (sequence.count == 0 ||
        sequence.count >
            std::numeric_limits<std::uint32_t>::max() - 8U - rows ||
        !std::isfinite(sequence.temperature) || sequence.temperature < 0.0F ||
        !std::isfinite(sequence.softcap) || sequence.softcap < 0.0F ||
        (sequence.temperature > 0.0F && uniforms == nullptr))
      throw std::invalid_argument("invalid DFlash selector sequence");
    batch.sequences[index] = sequence;
    batch.row_offsets[index] = rows;
    batch.token_offsets[index] = rows + static_cast<std::uint32_t>(index);
    rows += sequence.count;
  }
  const std::uint32_t head = head_rows != 0U ? head_rows : vocab_size;
  const std::uint32_t tail = head_rows != 0U ? vocab_size - tail_start : 0U;
  const auto blocks = [](std::uint32_t tokens) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(tokens) +
         kSelectorMergedTokensPerBlock - 1U) /
        kSelectorMergedTokensPerBlock);
  };
  if (selector_top_k > 16U) {
    // The 32-wide merged lists spill to scratch; wider selectors keep
    // the unsplit launch, whose kernels already serve them.
    throw std::invalid_argument(
        "DFlash split selector serves selector_top_k up to 16");
  }
  const std::uint32_t head_blocks = blocks(head);
  const std::uint32_t tail_blocks = blocks(tail);
  const std::uint32_t table_blocks = blocks(table_rows);
  const std::uint32_t partial_count = head_blocks + tail_blocks + table_blocks;
  dflash_selector_partial_topk_kernel<16U, kSelectorMergedTokensPerBlock>
      <<<dim3(head_blocks, rows), kSelectorThreads, 0, stream>>>(
          logits, partial_scores, partial_ids, head, selector_top_k,
          partial_count, 0U, 0U, partial_max, partial_sumexp, nullptr);
  if (tail_blocks != 0U) {
    dflash_selector_partial_topk_kernel<16U, kSelectorMergedTokensPerBlock>
        <<<dim3(tail_blocks, rows), kSelectorThreads, 0, stream>>>(
            tail_logits, partial_scores, partial_ids, tail, selector_top_k,
            partial_count, head_blocks, tail_start, partial_max,
            partial_sumexp, nullptr);
  }
  if (table_blocks != 0U) {
    dflash_selector_partial_topk_kernel<16U, kSelectorMergedTokensPerBlock>
        <<<dim3(table_blocks, rows), kSelectorThreads, 0, stream>>>(
            table_logits, partial_scores, partial_ids, table_rows,
            selector_top_k, partial_count, head_blocks + tail_blocks, 0U,
            partial_max, partial_sumexp, table_ids);
  }
  SUPERROC_CHECK_LAUNCH("dflash_selector_partial_topk_kernel (merged)");
  const std::uint32_t merged_stride = partial_count * selector_top_k;
  dflash_selector_merge_rows_kernel<16U>
      <<<rows, kSelectorThreads, 0, stream>>>(
          partial_scores, partial_ids, partial_count, selector_top_k);
  SUPERROC_CHECK_LAUNCH("dflash_selector_merge_rows_kernel");
  dflash_selector_finalize_merged_batch_kernel<16U>
      <<<sequences.size(), 256, 0, stream>>>(
          partial_scores, partial_ids, projected_hidden,
          static_cast<const hip_bfloat16*>(predecessor_codebook_bf16),
          static_cast<const hip_bfloat16*>(successor_codebook_bf16), tokens,
          confidences, uniforms, candidate_ids, candidate_probabilities,
          batch, merged_stride, selector_rank, selector_top_k, partial_max,
          partial_sumexp, partial_count);
  SUPERROC_CHECK_LAUNCH("dflash_selector_finalize_merged_batch_kernel");
}

}  // namespace superroc::hip::kernels
#endif  // defined(ENGINE_ENABLE_HIP)
