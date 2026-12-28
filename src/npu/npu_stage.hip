#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>

#include <cstdint>

#include "src/core/hip_launch_check.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/qwen_codecs.hpp"

namespace {

// The same steps as npu::HalfBitsToFloat, so that the encoded bytes are the
// ones the CPU writes, subnormal values included.
__device__ __forceinline__ float HalfBitsToFloat(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1Fu;
  const std::uint32_t mant = bits & 0x3FFu;
  std::uint32_t out = 0;
  if (exp == 0) {
    if (mant != 0) {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    } else {
      out = sign;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | (static_cast<std::uint32_t>(exp + 112) << 23) | (mant << 13);
  }
  float value = 0.0F;
  __builtin_memcpy(&value, &out, sizeof(value));
  return value;
}

// Eight values as one exponent and eight 8-bit numbers.
__device__ __forceinline__ void EncodeGroup(const std::uint16_t* values,
                                            std::uint8_t* out) {
  float value[8];
  std::uint32_t top = 0;
  for (int i = 0; i < 8; ++i) {
    value[i] = HalfBitsToFloat(values[i]);
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, value[i]);
    const std::uint32_t e = (bits >> 23) & 0xFFu;
    if (e > top) {
      top = e;
    }
  }
  float inv = 0.0F;
  if (top >= 7) {
    inv = ldexpf(1.0F, 133 - static_cast<int>(top));
  }
  out[0] = static_cast<std::uint8_t>(top);
  for (int i = 0; i < 8; ++i) {
    float q = nearbyintf(value[i] * inv);
    if (q > 127.0F) {
      q = 127.0F;
    } else if (q < -128.0F) {
      q = -128.0F;
    }
    out[1 + i] = static_cast<std::uint8_t>(static_cast<signed char>(q));
  }
}

// One thread for every group of eight values, which is nine bytes.
__global__ void NpuActivationGroups(const std::uint16_t* __restrict__ input,
                                    std::uint8_t* __restrict__ groups,
                                    std::size_t rows, std::size_t tokens,
                                    std::size_t k, std::size_t pitch) {
  const std::size_t group =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t group_count = tokens * k / 8;
  if (group >= group_count) {
    return;
  }
  std::uint8_t* out = groups + group * 9;
  const superroc::npu::CodecIndex source =
      superroc::npu::ActivationGroupSource(group, k);
  if (source.row >= rows) {
    for (int i = 0; i < 9; ++i) {
      out[i] = 0;
    }
    return;
  }
  EncodeGroup(input + source.row * pitch + source.column, out);
}

// The same for the array that takes 4-bit weights: tiles of 8 rows x 8 columns
// in reading order, a row of a tile after the other.
__global__ void NpuLevelInput(const std::uint16_t* __restrict__ input,
                              std::uint8_t* __restrict__ tiles,
                              std::size_t rows, std::size_t tokens,
                              std::size_t k) {
  const std::size_t group =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= tokens * k / 8) {
    return;
  }
  const std::size_t tile = group / 8;
  const std::size_t row = tile / (k / 8) * 8 + group % 8;
  std::uint8_t* out = tiles + group * 9;
  if (row >= rows) {
    for (int i = 0; i < 9; ++i) {
      out[i] = 0;
    }
    return;
  }
  EncodeGroup(input + row * k + tile % (k / 8) * 8, out);
}

// Adds rows of 16-bit floats with eight bits of mantissa, the NPU's result.
__global__ void NpuAddResult(const std::uint16_t* __restrict__ result,
                             float* __restrict__ y, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    y[i] +=
        __builtin_bit_cast(float, static_cast<std::uint32_t>(result[i]) << 16);
  }
}

// The buffers hold whole tiles of 512 rows; the groups of the rows that are not
// there are passed over. The activation is the one of the GPU's own kernel for
// gate and up together.
__global__ void NpuLandSwiGLUF16(const std::uint8_t* __restrict__ gate_groups,
                                 const std::uint8_t* __restrict__ up_groups,
                                 std::uint32_t rows, __half* __restrict__ y,
                                 std::size_t ldy, std::uint32_t col0,
                                 std::size_t group_count) {
  const std::size_t group =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= group_count) {
    return;
  }
  constexpr std::size_t kColumns = 1024;
  constexpr std::size_t kGroupValues = 8;
  constexpr std::size_t kGroupBytes = 9;
  const superroc::npu::CodecIndex source =
      superroc::npu::OutputGroupSource(group, kColumns);
  if (source.row >= static_cast<std::size_t>(rows)) {
    return;
  }
  const std::uint8_t* g_in = gate_groups + group * kGroupBytes;
  const std::uint8_t* u_in = up_groups + group * kGroupBytes;
  const float g_mult = ldexpf(1.0F, static_cast<int>(g_in[0]) - 127) / 64.0F;
  const float u_mult = ldexpf(1.0F, static_cast<int>(u_in[0]) - 127) / 64.0F;
  __half* dst = y + source.row * ldy + col0 + source.column;
  for (std::size_t i = 0; i < kGroupValues; ++i) {
    const float g =
        static_cast<float>(static_cast<std::int8_t>(g_in[1 + i])) * g_mult;
    const float u =
        static_cast<float>(static_cast<std::int8_t>(u_in[1 + i])) * u_mult;
    const float sig = 1.0F / (1.0F + expf(-g));
    dst[i] = __float2half_rn(__fmul_rn(g * sig, u));
  }
}

inline __device__ void StoreLanded(float* y, float value) { *y = value; }
inline __device__ void StoreLanded(__half* y, float value) {
  *y = __float2half_rn(value);
}

template<typename Out>
__global__ void NpuLand(const std::uint8_t* __restrict__ groups,
                           std::uint32_t rows, Out* __restrict__ y,
                           std::size_t ldy, std::uint32_t col0,
                           std::size_t group_count) {
  const std::size_t group =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= group_count) {
    return;
  }
  constexpr std::size_t kColumns = 1024;
  const superroc::npu::CodecIndex source =
      superroc::npu::OutputGroupSource(group, kColumns);
  if (source.row >= static_cast<std::size_t>(rows)) {
    return;
  }
  const std::uint8_t* in = groups + group * 9;
  const float scale = ldexpf(1.0F, static_cast<int>(in[0]) - 127) / 64.0F;
  Out* dst = y + source.row * ldy + col0 + source.column;
  for (int i = 0; i < 8; ++i) {
    StoreLanded(dst + i,
                static_cast<float>(static_cast<std::int8_t>(in[1 + i])) * scale);
  }
}

__global__ void NpuLandSquaredReluF16(const std::uint8_t* __restrict__ groups,
                                      std::uint32_t rows,
                                      __half* __restrict__ y, std::size_t ldy,
                                      std::uint32_t col0,
                                      std::size_t group_count, float limit) {
  const std::size_t group =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= group_count) {
    return;
  }
  const superroc::npu::CodecIndex source =
      superroc::npu::OutputGroupSource(group, 1024);
  if (source.row >= static_cast<std::size_t>(rows)) {
    return;
  }
  const std::uint8_t* in = groups + group * 9;
  const float scale = ldexpf(1.0F, static_cast<int>(in[0]) - 127) / 64.0F;
  __half* dst = y + source.row * ldy + col0 + source.column;
  for (int i = 0; i < 8; ++i) {
    const float value =
        static_cast<float>(static_cast<std::int8_t>(in[1 + i])) * scale;
    const float clamped = fmaxf(0.0F, limit * tanhf(value / limit));
    dst[i] = __float2half_rn(clamped * clamped);
  }
}

constexpr std::size_t kThreadCount = 256;

constexpr std::size_t BlockCount(std::size_t elements) {
  return (elements + kThreadCount - 1) / kThreadCount;
}

}  // namespace

namespace superroc::npu {

bool LaunchNpuActivationGroups(const void* input, std::uint8_t* groups,
                               std::size_t rows, std::size_t tokens,
                               std::size_t k, hipStream_t stream,
                               std::size_t pitch) {
  if (pitch == 0) {
    pitch = k;
  }
  if (input == nullptr || groups == nullptr || rows == 0 || tokens < rows ||
      pitch < k ||
      !superroc::npu::ActivationLayoutValid(tokens, k)) {
    return false;
  }
  const std::size_t group_count = tokens * k / 8;
  NpuActivationGroups<<<dim3(
                            static_cast<unsigned int>(BlockCount(group_count))),
                        static_cast<unsigned int>(kThreadCount), 0, stream>>>(
      static_cast<const std::uint16_t*>(input), groups, rows, tokens, k,
      pitch);
  return !::superroc::hip_check::LaunchFailed();
}

namespace {

template<typename Out>
bool LaunchLand(const std::uint8_t* groups, std::uint32_t rows, Out* y,
                std::size_t ldy, std::uint32_t col0, hipStream_t stream) {
  if (groups == nullptr || y == nullptr || rows == 0 ||
      !superroc::npu::OutputLayoutValid(rows,
                                        superroc::npu::kCodecSliceColumns) ||
      static_cast<std::size_t>(col0) + superroc::npu::kCodecSliceColumns >
          ldy) {
    return false;
  }
  const std::size_t group_count = superroc::npu::EncodedOutputRows(rows) *
                                  superroc::npu::kCodecSliceColumns /
                                  superroc::npu::kCodecGroupValues;
  NpuLand<Out><<<dim3(static_cast<unsigned int>(BlockCount(group_count))),
               static_cast<unsigned int>(kThreadCount), 0, stream>>>(
      groups, rows, y, ldy, col0, group_count);
  return !::superroc::hip_check::LaunchFailed();
}

}  // namespace

bool LaunchNpuLandF32(const std::uint8_t* groups, std::uint32_t rows, float* y,
                      std::size_t ldy, std::uint32_t col0, hipStream_t stream) {
  return LaunchLand(groups, rows, y, ldy, col0, stream);
}

bool LaunchNpuLandF16(const std::uint8_t* groups, std::uint32_t rows, void* y,
                      std::size_t ldy, std::uint32_t col0, hipStream_t stream) {
  return LaunchLand(groups, rows, static_cast<__half*>(y), ldy, col0, stream);
}

bool LaunchNpuLandSquaredReluF16(const std::uint8_t* groups, std::uint32_t rows,
                                 void* y, std::size_t ldy, std::uint32_t col0,
                                 float limit, hipStream_t stream) {
  if (groups == nullptr || y == nullptr || rows == 0 || !(limit > 0.0F) ||
      !superroc::npu::OutputLayoutValid(rows,
                                        superroc::npu::kCodecSliceColumns) ||
      static_cast<std::size_t>(col0) + superroc::npu::kCodecSliceColumns >
          ldy) {
    return false;
  }
  const std::size_t group_count = superroc::npu::EncodedOutputRows(rows) *
                                  superroc::npu::kCodecSliceColumns /
                                  superroc::npu::kCodecGroupValues;
  NpuLandSquaredReluF16<<<dim3(static_cast<unsigned int>(
                              BlockCount(group_count))),
                          static_cast<unsigned int>(kThreadCount), 0,
                          stream>>>(groups, rows, static_cast<__half*>(y), ldy,
                                    col0, group_count, limit);
  return !::superroc::hip_check::LaunchFailed();
}

bool LaunchNpuLandSwiGLUF16(const std::uint8_t* gate_groups,
                            const std::uint8_t* up_groups, std::uint32_t rows,
                            void* y, std::size_t ldy, std::uint32_t col0,
                            hipStream_t stream) {
  if (gate_groups == nullptr || up_groups == nullptr || y == nullptr ||
      rows == 0 ||
      !superroc::npu::OutputLayoutValid(rows,
                                        superroc::npu::kCodecSliceColumns) ||
      static_cast<std::size_t>(col0) + superroc::npu::kCodecSliceColumns >
          ldy) {
    return false;
  }
  const std::size_t group_count = superroc::npu::EncodedOutputRows(rows) *
                                  superroc::npu::kCodecSliceColumns /
                                  superroc::npu::kCodecGroupValues;
  NpuLandSwiGLUF16<<<dim3(static_cast<unsigned int>(BlockCount(group_count))),
                     static_cast<unsigned int>(kThreadCount), 0, stream>>>(
      gate_groups, up_groups, rows, static_cast<__half*>(y), ldy, col0,
      group_count);
  return !::superroc::hip_check::LaunchFailed();
}

bool LaunchNpuLevelInput(const void* input, std::uint8_t* tiles,
                         std::size_t rows, std::size_t tokens, std::size_t k,
                         hipStream_t stream) {
  if (input == nullptr || tiles == nullptr || rows == 0 || tokens < rows ||
      tokens % 8 != 0 || k == 0 || k % 8 != 0) {
    return false;
  }
  NpuLevelInput<<<dim3(static_cast<unsigned int>(BlockCount(tokens * k / 8))),
                  static_cast<unsigned int>(kThreadCount), 0, stream>>>(
      static_cast<const std::uint16_t*>(input), tiles, rows, tokens, k);
  return !::superroc::hip_check::LaunchFailed();
}

bool LaunchNpuAddResult(const void* result, float* y, std::size_t rows,
                        std::size_t columns, hipStream_t stream) {
  if (result == nullptr || y == nullptr || rows == 0 || columns == 0) {
    return false;
  }
  NpuAddResult<<<dim3(static_cast<unsigned int>(BlockCount(rows * columns))),
                 static_cast<unsigned int>(kThreadCount), 0, stream>>>(
      static_cast<const std::uint16_t*>(result), y, rows * columns);
  return !::superroc::hip_check::LaunchFailed();
}

}  // namespace superroc::npu
#endif
