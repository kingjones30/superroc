#if defined(ENGINE_ENABLE_HIP)
#if defined(LQW_Q4_SMOKE)
#include "q4_0_gemv.hpp"
#else
#include "src/models/qwen/hip/kernels/q4_0_gemv.hpp"
#include "src/core/hip_launch_check.hpp"
#endif

namespace superroc::hip {
namespace {

__device__ inline float Q4_0DotBlock(const std::uint8_t* block, const float* x) {
  const float scale = Q4_0Scale(block);
  float dot = 0.0F;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const unsigned byte = block[2 + j];
    const int lo = static_cast<int>(byte & 0x0FU) - 8;
    const int hi = static_cast<int>(byte >> 4) - 8;
    dot += static_cast<float>(lo) * x[j] + static_cast<float>(hi) * x[j + 16];
  }
  return scale * dot;
}

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q4_0GemvKernel(const std::uint8_t* __restrict__ weights,
                        const float* __restrict__ x, float* __restrict__ y,
                        std::size_t rows, std::size_t cols) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t warp = threadIdx.x >> 5U;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * WavesPerBlock) + warp;
  if (row >= rows || (cols % 32) != 0) {
    return;
  }
  const std::size_t blocks = cols / 32;
  const std::uint8_t* base = weights + row * blocks * 18;
  float sum = 0.0F;
  for (std::size_t b = lane; b < blocks; b += 32) {
    sum += Q4_0DotBlock(base + b * 18, x + b * 32);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_xor(sum, offset);
  }
  if (lane == 0) {
    y[row] = sum;
  }
}

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q4_0SwigluKernel(const std::uint8_t* __restrict__ gate,
                          const std::uint8_t* __restrict__ up,
                          const float* __restrict__ x, float* __restrict__ out,
                          std::size_t rows, std::size_t cols) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t warp = threadIdx.x >> 5U;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * WavesPerBlock) + warp;
  if (row >= rows || (cols % 32) != 0) {
    return;
  }
  const std::size_t blocks = cols / 32;
  const std::size_t stride = blocks * 18;
  const std::uint8_t* gate_row = gate + row * stride;
  const std::uint8_t* up_row = up + row * stride;
  float gate_sum = 0.0F;
  float up_sum = 0.0F;
  for (std::size_t b = lane; b < blocks; b += 32) {
    const float* xb = x + b * 32;
    gate_sum += Q4_0DotBlock(gate_row + b * 18, xb);
    up_sum += Q4_0DotBlock(up_row + b * 18, xb);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    gate_sum += __shfl_xor(gate_sum, offset);
    up_sum += __shfl_xor(up_sum, offset);
  }
  if (lane == 0) {
    const float sig = 1.0F / (1.0F + expf(-gate_sum));
    out[row] = (gate_sum * sig) * up_sum;
  }
}

// Dots R weight rows with Tokens input rows, each weight block loaded once and
// each input block reused by all R rows. Every sum keeps the order of
// Q4_0GemvKernel, so a result equals that kernel's for its row and token.
template<std::uint32_t R, std::uint32_t Tokens>
__device__ inline void Q4_0RowsDot(const std::uint8_t* const (&base)[R],
                                   const float* __restrict__ x,
                                   std::size_t cols, float (&sum)[R][Tokens]) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t blocks = cols / 32;
#pragma unroll
  for (std::uint32_t r = 0; r < R; ++r) {
#pragma unroll
    for (std::uint32_t t = 0; t < Tokens; ++t) {
      sum[r][t] = 0.0F;
    }
  }
  for (std::size_t b = lane; b < blocks; b += 32) {
    std::uint32_t code[R][4];
    float scale[R];
#pragma unroll
    for (std::uint32_t r = 0; r < R; ++r) {
      const std::uint8_t* block = base[r] + b * 18;
      scale[r] = Q4_0Scale(block);
      __builtin_memcpy(code[r], block + 2, sizeof(code[r]));
    }
    // Four tokens and four of the 16 nibble pairs at a time: the inputs of all
    // of them would not fit in registers.
#pragma unroll
    for (std::uint32_t group = 0; group < Tokens; group += 4) {
      constexpr std::uint32_t kGroup = Tokens < 4 ? Tokens : 4;
      float dot[R][kGroup];
#pragma unroll
      for (std::uint32_t r = 0; r < R; ++r) {
#pragma unroll
        for (std::uint32_t t = 0; t < kGroup; ++t) {
          dot[r][t] = 0.0F;
        }
      }
#pragma unroll
      for (int quad = 0; quad < 4; ++quad) {
#pragma unroll
        for (std::uint32_t t = 0; t < kGroup; ++t) {
          if (group + t >= Tokens) {
            break;
          }
          const auto* source =
              reinterpret_cast<const float4*>(x + (group + t) * cols + b * 32) +
              quad;
          const float4 low = source[0];
          const float4 high = source[4];
          const float lows[4] = {low.x, low.y, low.z, low.w};
          const float highs[4] = {high.x, high.y, high.z, high.w};
#pragma unroll
          for (std::uint32_t r = 0; r < R; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const unsigned byte = code[r][quad] >> (8 * i);
              const int lo = static_cast<int>(byte & 0x0FU) - 8;
              const int hi = static_cast<int>((byte >> 4) & 0x0FU) - 8;
              dot[r][t] += static_cast<float>(lo) * lows[i] +
                           static_cast<float>(hi) * highs[i];
            }
            // Finish each sum here: left alone the compiler loads the inputs of
            // every step first.
            asm volatile("" : "+v"(dot[r][t]));
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0; r < R; ++r) {
#pragma unroll
        for (std::uint32_t t = 0; t < kGroup; ++t) {
          if (group + t < Tokens) {
            sum[r][group + t] += scale[r] * dot[r][t];
          }
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t r = 0; r < R; ++r) {
#pragma unroll
    for (std::uint32_t t = 0; t < Tokens; ++t) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum[r][t] += __shfl_xor(sum[r][t], offset);
      }
    }
  }
}

// Weight rows one wave dots together: as many as keep the sums in registers.
template<std::uint32_t Tokens>
inline constexpr std::uint32_t kQ4_0WaveRows = Tokens <= 4 ? 4 : 2;

template<std::uint32_t WavesPerBlock, std::uint32_t Tokens>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q4_0RowsGemvKernel(const std::uint8_t* __restrict__ weights,
                            const float* __restrict__ x, float* __restrict__ y,
                            std::size_t rows, std::size_t cols) {
  constexpr std::uint32_t kRows = kQ4_0WaveRows<Tokens>;
  const std::size_t first = (static_cast<std::size_t>(blockIdx.x) *
                                 WavesPerBlock + (threadIdx.x >> 5U)) * kRows;
  if (first >= rows || (cols % 32) != 0) {
    return;
  }
  const std::uint8_t* base[kRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    // A row past the end reads the last one and is not written.
    base[r] = weights + min(first + r, rows - 1) * (cols / 32) * 18;
  }
  float sum[kRows][Tokens];
  Q4_0RowsDot<kRows, Tokens>(base, x, cols, sum);
  if ((threadIdx.x & 31U) == 0) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      if (first + r < rows) {
#pragma unroll
        for (std::uint32_t t = 0; t < Tokens; ++t) {
          y[t * rows + first + r] = sum[r][t];
        }
      }
    }
  }
}

template<std::uint32_t WavesPerBlock, std::uint32_t Tokens>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q4_0RowsSwigluKernel(const std::uint8_t* __restrict__ gate,
                              const std::uint8_t* __restrict__ up,
                              const float* __restrict__ x,
                              float* __restrict__ out, std::size_t rows,
                              std::size_t cols) {
  constexpr std::uint32_t kRows = kQ4_0WaveRows<Tokens> / 2;
  const std::size_t first = (static_cast<std::size_t>(blockIdx.x) *
                                 WavesPerBlock + (threadIdx.x >> 5U)) * kRows;
  if (first >= rows || (cols % 32) != 0) {
    return;
  }
  const std::uint8_t* base[2 * kRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::size_t offset = min(first + r, rows - 1) * (cols / 32) * 18;
    base[r] = gate + offset;
    base[kRows + r] = up + offset;
  }
  float sum[2 * kRows][Tokens];
  Q4_0RowsDot<2 * kRows, Tokens>(base, x, cols, sum);
  if ((threadIdx.x & 31U) == 0) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      if (first + r < rows) {
#pragma unroll
        for (std::uint32_t t = 0; t < Tokens; ++t) {
          const float gate_sum = sum[r][t];
          const float sig = 1.0F / (1.0F + expf(-gate_sum));
          out[t * rows + first + r] = (gate_sum * sig) * sum[kRows + r][t];
        }
      }
    }
  }
}

/// Calls launch.operator()<Tokens>() for 2..8 tokens; false otherwise.
template<typename Launch>
bool LaunchByTokens(std::size_t tokens, const Launch& launch) {
  switch (tokens) {
    case 2:
      launch.template operator()<2>();
      return true;
    case 3:
      launch.template operator()<3>();
      return true;
    case 4:
      launch.template operator()<4>();
      return true;
    case 5:
      launch.template operator()<5>();
      return true;
    case 6:
      launch.template operator()<6>();
      return true;
    case 7:
      launch.template operator()<7>();
      return true;
    case 8:
      launch.template operator()<8>();
      return true;
    default:
      return false;
  }
}

__device__ inline std::uint16_t FloatToBf16Rne(float value) {
  union {
    float f;
    std::uint32_t u;
  } cast{};
  cast.f = value;
  std::uint32_t bits = cast.u;
  const std::uint32_t rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
  bits += rounding_bias;
  return static_cast<std::uint16_t>(bits >> 16U);
}

__global__ void DequantQ4_0ToBf16Kernel(const std::uint8_t* __restrict__ src,
                                        std::uint16_t* __restrict__ dst,
                                        std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  dst[index] = FloatToBf16Rne(Q4_0At(src, index));
}

}  // namespace

void LaunchQ4_0Gemv(const void* weights, const float* x, float* y,
                    std::size_t rows, std::size_t cols, hipStream_t stream) {
  constexpr std::uint32_t kWaves = 4;
  const std::size_t grid = (rows + kWaves - 1) / kWaves;
  Q4_0GemvKernel<kWaves><<<grid, kWaves * 32, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), x, y, rows, cols);
  SUPERROC_CHECK_LAUNCH("Q4_0GemvKernel<kWaves>");
}

void LaunchQ4_0Swiglu(const void* gate, const void* up, const float* x,
                      float* out, std::size_t rows, std::size_t cols,
                      hipStream_t stream) {
  constexpr std::uint32_t kWaves = 4;
  const std::size_t grid = (rows + kWaves - 1) / kWaves;
  Q4_0SwigluKernel<kWaves><<<grid, kWaves * 32, 0, stream>>>(
      static_cast<const std::uint8_t*>(gate),
      static_cast<const std::uint8_t*>(up), x, out, rows, cols);
  SUPERROC_CHECK_LAUNCH("Q4_0SwigluKernel<kWaves>");
}

bool TryLaunchQ4_0RowsGemv(const void* weights, const float* x, float* y,
                           std::size_t tokens, std::size_t rows,
                           std::size_t cols, hipStream_t stream) {
  constexpr std::uint32_t kWaves = 4;
  return rows != 0 && LaunchByTokens(tokens, [&]<std::uint32_t Tokens>() {
           constexpr std::uint32_t kRows = kWaves * kQ4_0WaveRows<Tokens>;
           const std::size_t grid = (rows + kRows - 1) / kRows;
           Q4_0RowsGemvKernel<kWaves, Tokens><<<grid, kWaves * 32, 0, stream>>>(
               static_cast<const std::uint8_t*>(weights), x, y, rows, cols);
           SUPERROC_CHECK_LAUNCH("Q4_0RowsGemvKernel<kWaves, Tokens>");
         });
}

bool TryLaunchQ4_0RowsSwiglu(const void* gate, const void* up, const float* x,
                             float* out, std::size_t tokens, std::size_t rows,
                             std::size_t cols, hipStream_t stream) {
  constexpr std::uint32_t kWaves = 4;
  return rows != 0 && LaunchByTokens(tokens, [&]<std::uint32_t Tokens>() {
           constexpr std::uint32_t kRows = kWaves * kQ4_0WaveRows<Tokens> / 2;
           const std::size_t grid = (rows + kRows - 1) / kRows;
           Q4_0RowsSwigluKernel<kWaves, Tokens>
               <<<grid, kWaves * 32, 0, stream>>>(
                   static_cast<const std::uint8_t*>(gate),
                   static_cast<const std::uint8_t*>(up), x, out, rows, cols);
           SUPERROC_CHECK_LAUNCH("Q4_0RowsSwigluKernel<kWaves, Tokens>");
         });
}

void LaunchDequantQ4_0ToBf16(const void* src, void* dst, std::size_t elements,
                             hipStream_t stream) {
  constexpr std::size_t kThreads = 256;
  const std::size_t grid = (elements + kThreads - 1) / kThreads;
  DequantQ4_0ToBf16Kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(src), static_cast<std::uint16_t*>(dst),
      elements);
  SUPERROC_CHECK_LAUNCH("DequantQ4_0ToBf16Kernel");
}

}  // namespace superroc::hip
#endif
