#ifndef SUPERROC_CORE_HIP_MATRIX_ROWS_HPP_
#define SUPERROC_CORE_HIP_MATRIX_ROWS_HPP_

// Pieces of kernels that compute with 16 x 16 half-precision tiles on the
// matrix unit in waves of 32 lanes. In a product C += A * B, lane l holds row
// l % 16 of A and column l % 16 of B, and element i of its C is row
// 2 i + l / 16, column l % 16.
#if defined(ENGINE_ENABLE_HIP) && defined(__HIP__)
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/core/amd/wmma.hpp"

namespace superroc::hip::matrix_rows {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u =
    __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
using v2h = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;

/// A tile in group memory, in halves: the first eight of each of its 16 rows,
/// then the last eight, so neighbouring lanes read different memory banks.
inline constexpr std::uint32_t kTileHalf = 128;
inline constexpr std::uint32_t kTile = 2 * kTileHalf;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

/// The sixteen halves of the row that starts at `p`.
__device__ __forceinline__ v16h LoadTileRow(const std::uint16_t* p) {
  union {
    v16h f;
    uint4 u[2];
  } x;
  x.u[0] = *reinterpret_cast<const uint4*>(p);
  x.u[1] = *reinterpret_cast<const uint4*>(p + kTileHalf);
  return x.f;
}

/// `base` + `at` bytes. A 32-bit offset stays one register, and the load takes
/// the base from a scalar pair.
template<typename T, typename B>
__device__ __forceinline__ T LoadAt(const B* base, std::uint32_t at) {
  return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(base) + at);
}

/// The scheduler moves nothing across: what a step needs is not made ready for
/// all steps at once.
__device__ __forceinline__ void KeepOrder() {
  __builtin_amdgcn_sched_barrier(0);
}

/// The waves of a work group meet, for its shared memory only: loads from the
/// device stay on their way and the caches keep what they hold, where
/// __syncthreads() waits for the ones and drops the others.
__device__ __forceinline__ void MeetInGroup() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/// Finishes a fragment here, in eight registers. Left alone, the compiler keeps
/// sixteen halves in registers of their own until they are used.
template<typename T>
__device__ __forceinline__ T Finish(T f) {
  v8u w = __builtin_bit_cast(v8u, f);
  asm volatile("" : "+v"(w));
  return __builtin_bit_cast(T, w);
}

/// The value of lane `lane ^ kBit` of a wave of 32, in one instruction.
template<int kBit>
__device__ __forceinline__ std::uint32_t Neighbour(std::uint32_t x) {
  if constexpr (kBit == 16) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xFEDCBA98U, false,
                                        false);
  } else {
    constexpr std::uint32_t kLow = kBit == 8   ? 0xFEDCBA98U
                                   : kBit == 4 ? 0x32107654U
                                   : kBit == 2 ? 0x54761032U
                                               : 0x67452301U;
    constexpr std::uint32_t kHigh = kBit == 8   ? 0x76543210U
                                    : kBit == 4 ? 0xBA98FEDCU
                                    : kBit == 2 ? 0xDCFE98BAU
                                                : 0xEFCDAB89U;
    return __builtin_amdgcn_permlane16(x, x, kLow, kHigh, false, false);
  }
}

template<int kBit>
__device__ __forceinline__ float Neighbour(float x) {
  return __builtin_bit_cast(
      float, Neighbour<kBit>(__builtin_bit_cast(std::uint32_t, x)));
}

/// The largest value, and the sum in a fixed order, over a half wave.
__device__ __forceinline__ float HalfWaveMax(float x) {
  x = fmaxf(x, Neighbour<8>(x));
  x = fmaxf(x, Neighbour<4>(x));
  x = fmaxf(x, Neighbour<2>(x));
  return fmaxf(x, Neighbour<1>(x));
}

__device__ __forceinline__ float HalfWaveSum(float x) {
  x += Neighbour<8>(x);
  x += Neighbour<4>(x);
  x += Neighbour<2>(x);
  return x + Neighbour<1>(x);
}

/// Zeros for a sum, written where they are used.
__device__ __forceinline__ v8f Zeros() {
  v8f z;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    float x;
    asm volatile("v_mov_b32_e32 %0, 0" : "=v"(x));
    z[i] = x;
  }
  return z;
}

}  // namespace superroc::hip::matrix_rows

#endif  // defined(ENGINE_ENABLE_HIP) && defined(__HIP__)

#endif  // SUPERROC_CORE_HIP_MATRIX_ROWS_HPP_
