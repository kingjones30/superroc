#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/kernels/gemv_head_row.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::hip {

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8KBlockGEMVKernel(const void* __restrict__ A, core::GgmlType type,
                            const float* __restrict__ x, float* __restrict__ y,
                            std::size_t M, std::size_t K) {
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t m = (blockIdx.x * WavesPerBlock) + warp_id;
  if (m >= M) {
    return;
  }

  const float sumf = QuantWarpBlockDot(type, A, m, x, K, lane_id, 0, 1);
  if (lane_id == 0) {
    y[m] = sumf;
  }
}

template<std::uint32_t WavesPerBlock,
         core::GgmlType StaticType = core::GgmlType::kF32>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8KBlockGEMVKernel_2Rows(const void* __restrict__ A,
                                  core::GgmlType type,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, std::size_t M,
                                  std::size_t K) {
  // F32 denotes runtime format dispatch here; the common packed formats
  // specialize this same arithmetic body to remove per-block type branches.
  if constexpr (StaticType != core::GgmlType::kF32) {
    type = StaticType;
  }
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t pair_idx = (blockIdx.x * WavesPerBlock) + warp_id;
  const std::size_t m0 = pair_idx * 2;
  const std::size_t m1 = m0 + 1;
  if (m0 >= M) {
    return;
  }

  if (type == core::GgmlType::kQ8_0) {
    const std::size_t num_blocks = K / kQ8_0BlockSize;
    const auto* row0_blocks =
        static_cast<const Q8_0Block*>(A) + (m0 * num_blocks);
    const auto* row1_blocks =
        (m1 < M) ? (static_cast<const Q8_0Block*>(A) + (m1 * num_blocks))
                 : nullptr;
    float sum0 = 0.0F;
    float sum1 = 0.0F;

    for (std::size_t b = lane_id; b < num_blocks; b += 32) {
      const float* xb = x + (b * kQ8_0BlockSize);
      const Q8_0Block& wblk0 = row0_blocks[b];
      const float d0 = __half2float(wblk0.d);
      float blk_dot0 = 0.0F;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        blk_dot0 += static_cast<float>(wblk0.qs[i]) * xb[i];
      }
      sum0 += d0 * blk_dot0;

      if (row1_blocks != nullptr) {
        const Q8_0Block& wblk1 = row1_blocks[b];
        const float d1 = __half2float(wblk1.d);
        float blk_dot1 = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          blk_dot1 += static_cast<float>(wblk1.qs[i]) * xb[i];
        }
        sum1 += d1 * blk_dot1;
      }
    }

    for (int off = 16; off > 0; off >>= 1) {
      sum0 += __shfl_xor(sum0, off);
      sum1 += __shfl_xor(sum1, off);
    }

    if (lane_id == 0) {
      y[m0] = sum0;
      if (m1 < M) {
        y[m1] = sum1;
      }
    }
    return;
  }

  if (type == core::GgmlType::kQ8_K) {
    const std::size_t num_blocks = K / kQ8KBlockSize;
    const auto* row0_blocks =
        static_cast<const Q8KBlock*>(A) + (m0 * num_blocks);
    const auto* row1_blocks =
        (m1 < M) ? (static_cast<const Q8KBlock*>(A) + (m1 * num_blocks))
                 : nullptr;
    float sum0 = 0.0F;
    float sum1 = 0.0F;

    for (std::size_t b = 0; b < num_blocks; ++b) {
      const Q8KBlock& wblk0 = row0_blocks[b];
      const float d_w0 = wblk0.d;
      const Q8KBlock* wblk1 =
          (row1_blocks != nullptr) ? &row1_blocks[b] : nullptr;
      const float d_w1 = (wblk1 != nullptr) ? wblk1->d : 0.0F;
      const float* xb = x + (b * kQ8KBlockSize);
      float dot0 = 0.0F;
      float dot1 = 0.0F;
#pragma unroll
      for (std::size_t k = 0; k < 8; ++k) {
        const std::size_t idx = lane_id + (32 * k);
        const float xv = xb[idx];
        dot0 += static_cast<float>(wblk0.qs[idx]) * xv;
        if (wblk1 != nullptr) {
          dot1 += static_cast<float>(wblk1->qs[idx]) * xv;
        }
      }
      sum0 += d_w0 * dot0;
      sum1 += d_w1 * dot1;
    }

    for (int off = 16; off > 0; off >>= 1) {
      sum0 += __shfl_xor(sum0, off);
      sum1 += __shfl_xor(sum1, off);
    }

    if (lane_id == 0) {
      y[m0] = sum0;
      if (m1 < M) {
        y[m1] = sum1;
      }
    }
    return;
  }

  const float s0 = QuantWarpBlockDot(type, A, m0, x, K, lane_id, 0, 1);
  const float s1 =
      (m1 < M) ? QuantWarpBlockDot(type, A, m1, x, K, lane_id, 0, 1) : 0.0F;
  if (lane_id == 0) {
    y[m0] = s0;
    if (m1 < M) {
      y[m1] = s1;
    }
  }
}

// Three Q8_0 matrices that read the same input vector, in one launch. Each
// wave takes one row pair of one matrix and runs exactly the Q8_0 body of
// Q8KBlockGEMVKernel_2Rows (same blocks per lane, same per-block order, same
// cross-lane reduction), so every output is bit-identical to three separate
// launches. Blocks [0, b0) take matrix 0, [b0, b0 + b1) matrix 1, the rest
// matrix 2. Every M is even.
struct Q8_0Gemv3Args {
  const void* a[3];
  float* y[3];
  std::size_t m[3];
  std::uint32_t blocks[2];
};

template <std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Q8_0GEMV3Kernel(Q8_0Gemv3Args args, const float* __restrict__ x,
                         std::size_t K) {
  std::uint32_t seg = 0;
  std::uint32_t blk = blockIdx.x;
  if (blk >= args.blocks[0]) {
    blk -= args.blocks[0];
    seg = 1;
    if (blk >= args.blocks[1]) {
      blk -= args.blocks[1];
      seg = 2;
    }
  }
  const void* __restrict__ A =
      seg == 0 ? args.a[0] : (seg == 1 ? args.a[1] : args.a[2]);
  float* __restrict__ y =
      seg == 0 ? args.y[0] : (seg == 1 ? args.y[1] : args.y[2]);
  const std::size_t M =
      seg == 0 ? args.m[0] : (seg == 1 ? args.m[1] : args.m[2]);
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t pair_idx = (blk * WavesPerBlock) + warp_id;
  const std::size_t m0 = pair_idx * 2;
  const std::size_t m1 = m0 + 1;
  if (m0 >= M) {
    return;
  }
  const std::size_t num_blocks = K / kQ8_0BlockSize;
  const auto* row0_blocks =
      static_cast<const Q8_0Block*>(A) + (m0 * num_blocks);
  const auto* row1_blocks =
      (m1 < M) ? (static_cast<const Q8_0Block*>(A) + (m1 * num_blocks))
               : nullptr;
  float sum0 = 0.0F;
  float sum1 = 0.0F;

  for (std::size_t b = lane_id; b < num_blocks; b += 32) {
    const float* xb = x + (b * kQ8_0BlockSize);
    const Q8_0Block& wblk0 = row0_blocks[b];
    const float d0 = __half2float(wblk0.d);
    float blk_dot0 = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      blk_dot0 += static_cast<float>(wblk0.qs[i]) * xb[i];
    }
    sum0 += d0 * blk_dot0;

    if (row1_blocks != nullptr) {
      const Q8_0Block& wblk1 = row1_blocks[b];
      const float d1 = __half2float(wblk1.d);
      float blk_dot1 = 0.0F;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        blk_dot1 += static_cast<float>(wblk1.qs[i]) * xb[i];
      }
      sum1 += d1 * blk_dot1;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    sum0 += __shfl_xor(sum0, off);
    sum1 += __shfl_xor(sum1, off);
  }

  if (lane_id == 0) {
    y[m0] = sum0;
    if (m1 < M) {
      y[m1] = sum1;
    }
  }
}

bool TryLaunchQ8_0Gemv3(const void* const a[3], const core::GgmlType type[3],
                        float* const y[3], const std::size_t m[3],
                        const float* x, std::size_t K, hipStream_t stream) {
  constexpr std::uint32_t kWavesPerBlock = 4;
  constexpr std::uint32_t kBlockThreads = kWavesPerBlock * 32;
  if (x == nullptr || K == 0 || (K % kQ8_0BlockSize) != 0) {
    return false;
  }
  Q8_0Gemv3Args args{};
  std::size_t total = 0;
  std::uint32_t blocks[3] = {0, 0, 0};
  for (int i = 0; i < 3; ++i) {
    if (type[i] != core::GgmlType::kQ8_0 || a[i] == nullptr ||
        y[i] == nullptr || m[i] < 2 || (m[i] % 2) != 0) {
      return false;
    }
    const std::size_t pairs = m[i] / 2;
    blocks[i] = static_cast<std::uint32_t>(
        (pairs + kWavesPerBlock - 1U) / kWavesPerBlock);
    total += blocks[i];
    args.a[i] = a[i];
    args.y[i] = y[i];
    args.m[i] = m[i];
  }
  args.blocks[0] = blocks[0];
  args.blocks[1] = blocks[1];
  Q8_0GEMV3Kernel<kWavesPerBlock>
      <<<total, kBlockThreads, 0, stream>>>(args, x, K);
  SUPERROC_CHECK_LAUNCH("Q8_0GEMV3Kernel<kWavesPerBlock>");
  return true;
}

// opt-c1xx-q8k-gemv: launches the Q8_K / Q8_0 block GEMV.
void LaunchQ8KBlockGEMV(const void* A, core::GgmlType type, const float* x,
                        float* y, std::size_t M, std::size_t K,
                        hipStream_t stream) {
  constexpr std::uint32_t kWavesPerBlock = 4;
  constexpr std::uint32_t kBlockThreads = kWavesPerBlock * 32;

  if (M >= 2 && (M % 2 == 0)) {
    const std::size_t num_pairs = M / 2;
    const std::size_t grid = (num_pairs + kWavesPerBlock - 1U) / kWavesPerBlock;
    const auto launch = [&]<core::GgmlType StaticType>() {
      Q8KBlockGEMVKernel_2Rows<kWavesPerBlock, StaticType>
          <<<grid, kBlockThreads, 0, stream>>>(A, type, x, y, M, K);
      SUPERROC_CHECK_LAUNCH("Q8KBlockGEMVKernel_2Rows<kWavesPerBlock, StaticType>");
    };
    switch (type) {
      case core::GgmlType::kQ4_K:
        launch.template operator()<core::GgmlType::kQ4_K>();
        break;
      case core::GgmlType::kQ5_K:
        launch.template operator()<core::GgmlType::kQ5_K>();
        break;
      case core::GgmlType::kIQ4_XS:
        launch.template operator()<core::GgmlType::kIQ4_XS>();
        break;
      default:
        launch.template operator()<core::GgmlType::kF32>();
        break;
    }
    return;
  }

  const std::size_t grid = (M + kWavesPerBlock - 1U) / kWavesPerBlock;
  Q8KBlockGEMVKernel<kWavesPerBlock>
      <<<grid, kBlockThreads, 0, stream>>>(A, type, x, y, M, K);
  SUPERROC_CHECK_LAUNCH("Q8KBlockGEMVKernel<kWavesPerBlock>");
}

std::unique_ptr<split_head::Rows> GemvSplitHeadRows(const void* weights,
                                                    core::GgmlType type,
                                                    std::size_t rows,
                                                    std::size_t width) {
  return GemvHeadRows(
      weights, type, width, split_head::PlainRow{},
      [=](const float* x, float* logits, int n, hipStream_t stream) {
        if (n == 1) {
          LaunchGEMV(weights, type, x, logits, rows, width, stream);
        } else {
          LaunchBatchedQuantGEMMFp32(type, weights, x, logits,
                                     static_cast<std::size_t>(n), rows, width,
                                     stream);
        }
        return hipGetLastError() == hipSuccess;
      });
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
