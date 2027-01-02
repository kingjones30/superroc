// Reply kernels for dense matrices in ROCmFP5 blocks.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/amd/wmma.hpp"

namespace superroc::core {
namespace {

#include "src/core/rocm_fp4/fp5_check_matrix.inc"

// The matrix unit takes over at and above this row count.
inline constexpr int kFp5CheckMinM = 9;

// One wave sum, as ls1_lane0_sum: same permutes, same order.
__device__ __forceinline__ float Fp5Lane0Sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  union Bits {
    float f;
    unsigned u;
  };
  Bits a;
  Bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false,
                                     false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                    false);
  a.f = a.f + b.f;
  return a.f;
}

// Decode one 21-byte block into eight packed int8 words.
__device__ __forceinline__ void Fp5DecodeBlk(const std::uint8_t* blk,
                                             std::uint32_t* c, float* ws) {
  std::uint32_t words[4];
  __builtin_memcpy(words, blk, 16);
  std::uint32_t high = 0;
  __builtin_memcpy(&high, blk + 16, 4);
  *ws = Fp5ScaleOf((std::uint32_t)blk[20]);
  c[0] = Fp5Codes(Fp5Levels(words[0], high >> 0));
  c[1] = Fp5Codes(Fp5Levels(words[1], high >> 4));
  c[2] = Fp5Codes(Fp5Levels(words[2], high >> 8));
  c[3] = Fp5Codes(Fp5Levels(words[3], high >> 12));
  c[4] = Fp5Codes(Fp5Levels(words[0] >> 4, high >> 16));
  c[5] = Fp5Codes(Fp5Levels(words[1] >> 4, high >> 20));
  c[6] = Fp5Codes(Fp5Levels(words[2] >> 4, high >> 24));
  c[7] = Fp5Codes(Fp5Levels(words[3] >> 4, high >> 28));
}

// One wave per group, two rows per group. Lane takes blocks
// lane, lane + 32, ... of both rows. xk, yn are the whole
// strides of xq/xd and y.
template<int M>
__global__ void Fp5RowsKernel(const std::uint8_t* w, const std::int8_t* xq,
                              const float* xd, float* y, int k, int n, int xk,
                              int yn) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int lane = (int)threadIdx.x;
  const std::size_t row_bytes = (std::size_t)(k / 32) * 21;
  const int nblk = k / 32;
  const int xd_stride = xk / 32;
  const int npair = (n + 1) / 2;
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int row0 = pair * 2;
    const int row1 = row0 + 1;
    const bool has1 = row1 < n;
    float s0[M];
    float s1[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s0[t] = 0.0F;
      s1[t] = 0.0F;
    }
    const std::uint8_t* w0 = w + (std::size_t)row0 * row_bytes;
    const std::uint8_t* w1 = w0 + row_bytes;
    for (int qb = lane; qb < nblk; qb += 32) {
      {
        const std::uint8_t* blk = w0 + (std::size_t)qb * 21;
        std::uint32_t c[8];
        float ws = 0.0F;
        Fp5DecodeBlk(blk, c, &ws);
#pragma unroll
        for (int t = 0; t < M; ++t) {
          const int* q8 = (const int*)(xq + (std::size_t)t * (std::size_t)xk +
                                       (std::size_t)qb * 32);
          int sum = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            sum = (int)__builtin_amdgcn_sudot4(true, (int)c[j], true, q8[j],
                                               sum, false);
          }
          const float xb =
              xd[(std::size_t)t * (std::size_t)xd_stride + (std::size_t)qb];
          s0[t] += xb * (ws * (float)sum);
        }
      }
      if (has1) {
        const std::uint8_t* blk = w1 + (std::size_t)qb * 21;
        std::uint32_t c[8];
        float ws = 0.0F;
        Fp5DecodeBlk(blk, c, &ws);
#pragma unroll
        for (int t = 0; t < M; ++t) {
          const int* q8 = (const int*)(xq + (std::size_t)t * (std::size_t)xk +
                                       (std::size_t)qb * 32);
          int sum = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            sum = (int)__builtin_amdgcn_sudot4(true, (int)c[j], true, q8[j],
                                               sum, false);
          }
          const float xb =
              xd[(std::size_t)t * (std::size_t)xd_stride + (std::size_t)qb];
          s1[t] += xb * (ws * (float)sum);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float r0 = Fp5Lane0Sum(s0[t]);
      if (lane == 0) {
        y[(std::size_t)t * (std::size_t)yn + (std::size_t)row0] = r0;
      }
      if (has1) {
        const float r1 = Fp5Lane0Sum(s1[t]);
        if (lane == 0) {
          y[(std::size_t)t * (std::size_t)yn + (std::size_t)row1] = r1;
        }
      }
    }
  }
}

}  // namespace

bool Fp5DenseRowsMatrix(const void* w, const std::int8_t* xq,
                         const float* xd, float* y, int k, int n, int m,
                         hipStream_t stream) {
  if (w == nullptr || xq == nullptr || xd == nullptr || y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 32) != 0 || n <= 0 || m < 1 || m > kFp5DenseRows) {
    return false;
  }
  const std::uint8_t* W = (const std::uint8_t*)w;
  const std::size_t row_bytes = (std::size_t)(k / 32) * 21;
  const unsigned tiles = ((unsigned)n + 15) / 16;
  const unsigned grid = tiles < 8192 ? tiles : 8192;
  if (m <= 16) {
    fp5_check_matrix<1><<<grid, 128, 0, stream>>>(W, row_bytes, xq, xd, y, k,
                                                  n, m);
  } else {
    fp5_check_matrix<2><<<grid, 256, 0, stream>>>(W, row_bytes, xq, xd, y, k,
                                                  n, m);
  }
  return true;
}

bool Fp5DenseRows(const void* w, const std::int8_t* xq, const float* xd,
                  float* y, int k, int n, int m, hipStream_t stream) {
  if (w == nullptr || xq == nullptr || xd == nullptr || y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 32) != 0 || n <= 0 || m < 1 || m > kFp5DenseRows) {
    return false;
  }
  const std::uint8_t* W = (const std::uint8_t*)w;
  if (m >= kFp5CheckMinM) {
    return Fp5DenseRowsMatrix(w, xq, xd, y, k, n, m, stream);
  }
  const int grid = (n + 1) / 2;
  int done = 0;
  while (done < m) {
    int cur = m - done > 8 ? 8 : m - done;
    const std::int8_t* cxq = xq + (std::size_t)done * (std::size_t)k;
    const float* cxd = xd + (std::size_t)done * (std::size_t)(k / 32);
    float* cy = y + (std::size_t)done * (std::size_t)n;
    switch (cur) {
      case 1:
        Fp5RowsKernel<1>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 2:
        Fp5RowsKernel<2>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 3:
        Fp5RowsKernel<3>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 4:
        Fp5RowsKernel<4>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 5:
        Fp5RowsKernel<5>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 6:
        Fp5RowsKernel<6>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      case 7:
        Fp5RowsKernel<7>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
      default:
        Fp5RowsKernel<8>
            <<<(unsigned)grid, 32, 0, stream>>>(W, cxq, cxd, cy, k, n, k, n);
        break;
    }
    done += cur;
  }
  return true;
}

}  // namespace superroc::core
