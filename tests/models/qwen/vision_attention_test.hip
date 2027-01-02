// Vision fused attention against an FP64 reference and the old steps.
// Fixed seed; q, k and v are normal with sigma 1, q and k scaled so the
// largest score is between 5 and 40.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/vision/fused_attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kHidden = kHeads * kHeadDim;
constexpr double kScoreScale = 0.1178511301977579;
constexpr unsigned kThreads = 256;

void Fail(const char* message) {
  std::fprintf(stderr, "FAIL %s\n", message);
  std::exit(1);
}

void CheckHip(hipError_t error, int line) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "FAIL hip %s at line %d\n", hipGetErrorString(error),
                 line);
    std::exit(1);
  }
}

#define CHECK_HIP(call) CheckHip((call), __LINE__)

void CheckBlas(hipblasStatus_t status, int line) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "FAIL hipblas %d at line %d\n",
                 static_cast<int>(status), line);
    std::exit(1);
  }
}

#define CHECK_BLAS(call) CheckBlas((call), __LINE__)

// Same conversion as the encoder: round to nearest even.
std::uint16_t ToBf16(double value) {
  float narrowed = static_cast<float>(value);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >>
                                    16);
}

float FromBf16(std::uint16_t value) {
  std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float out = 0;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(hip_bfloat16(x));
}

// Same arithmetic as Encoder::Encode: scores are rounded to BF16 before
// and after the scale factor.
template <unsigned kValues>
__global__ void OldSoftmax(const float* scores, hip_bfloat16* probabilities,
                           unsigned length) {
  const unsigned row = blockIdx.x;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      values[j] =
          i < length
              ? Round(Round(scores[row * length + i]) * 0.1178511301977579F)
              : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      maximum = fmaxf(maximum, Round(Round(scores[row * length + i]) *
                                    0.1178511301977579F));
    }
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      if (threadIdx.x + j * kThreads < length) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
      }
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads)
      sum += expf(Round(Round(scores[row * length + i]) * 0.1178511301977579F) -
                  maximum);
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      if (i < length)
        probabilities[row * length + i] = hip_bfloat16(values[j] * inverse);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      probabilities[row * length + i] = hip_bfloat16(
          expf(Round(Round(scores[row * length + i]) * 0.1178511301977579F) -
               maximum) *
          inverse);
    }
  }
}

__global__ void OldAttentionRows(const float* input, hip_bfloat16* output,
                                 unsigned begin, unsigned rows) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  output[(begin + token) * kHidden + head * kHeadDim + d] =
      hip_bfloat16(input[(head * rows + token) * kHeadDim + d]);
}

void OldSoftmaxLaunch(const float* scores, hip_bfloat16* probabilities,
                      unsigned rows, unsigned count, hipStream_t stream) {
  if (count <= 1024) {
    OldSoftmax<4><<<kHeads * rows, kThreads, 0, stream>>>(scores, probabilities,
                                                          count);
  } else if (count <= 2048) {
    OldSoftmax<8><<<kHeads * rows, kThreads, 0, stream>>>(scores, probabilities,
                                                          count);
  } else if (count <= 4096) {
    OldSoftmax<16><<<kHeads * rows, kThreads, 0, stream>>>(scores, probabilities,
                                                            count);
  } else if (count <= 8192) {
    OldSoftmax<32><<<kHeads * rows, kThreads, 0, stream>>>(scores, probabilities,
                                                            count);
  } else {
    OldSoftmax<0><<<kHeads * rows, kThreads, 0, stream>>>(scores, probabilities,
                                                          count);
  }
  SUPERROC_CHECK_LAUNCH("OldSoftmax");
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP no GPU\n");
    return 77;
  }
  hipStream_t stream = nullptr;
  CHECK_HIP(hipStreamCreate(&stream));
  hipblasHandle_t blas = nullptr;
  CHECK_BLAS(hipblasCreate(&blas));
  CHECK_BLAS(hipblasSetStream(blas, stream));

  const unsigned counts[] = {256, 1024, 1500, 4096, 7168, 30000, 33};
  bool failed = false;
  std::mt19937_64 rng(0x51ab1e);
  std::normal_distribution<double> normal(0.0, 1.0);
  const double stretch = std::sqrt(2.0);
  for (unsigned count : counts) {
    const std::size_t plane = static_cast<std::size_t>(count) * kHeadDim;
    std::vector<std::uint16_t> q(kHeads * plane), k(kHeads * plane),
        v(kHeads * plane);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = ToBf16(normal(rng) * stretch);
      k[i] = ToBf16(normal(rng) * stretch);
      v[i] = ToBf16(normal(rng));
    }
    // Largest-score evidence: every row up to 8192 wide, every 47th above.
    const unsigned row_step = count <= 8192 ? 1 : 47;
    double max_score = -1e300;
    for (unsigned r = 0; r < count; r += row_step) {
      for (unsigned c = 0; c < count; ++c) {
        for (unsigned h = 0; h < kHeads; ++h) {
          double dot = 0;
          const std::uint16_t* qr = &q[(h * count + r) * kHeadDim];
          const std::uint16_t* kr = &k[(h * count + c) * kHeadDim];
          for (unsigned d = 0; d < kHeadDim; ++d)
            dot += static_cast<double>(FromBf16(qr[d])) *
                   static_cast<double>(FromBf16(kr[d]));
          max_score = std::max(max_score, dot * kScoreScale);
        }
      }
    }
    // Check every row of small cases and sample larger pictures.
    const unsigned refs = std::min(count, 64U);
    std::vector<unsigned> ref_rows(refs);
    for (unsigned j = 0; j < refs; ++j)
      ref_rows[j] = static_cast<unsigned>((std::uint64_t{j} * count) / refs);
    std::vector<double> ref(refs * kHidden, 0.0);
    std::vector<double> scores(count);
    for (unsigned j = 0; j < refs; ++j) {
      for (unsigned h = 0; h < kHeads; ++h) {
        const std::uint16_t* qr = &q[(h * count + ref_rows[j]) * kHeadDim];
        double maximum = -1e300;
        for (unsigned c = 0; c < count; ++c) {
          const std::uint16_t* kr = &k[(h * count + c) * kHeadDim];
          double dot = 0;
          for (unsigned d = 0; d < kHeadDim; ++d)
            dot += static_cast<double>(FromBf16(qr[d])) *
                   static_cast<double>(FromBf16(kr[d]));
          scores[c] = dot * kScoreScale;
          maximum = std::max(maximum, scores[c]);
        }
        double sum = 0;
        for (unsigned c = 0; c < count; ++c) {
          scores[c] = std::exp(scores[c] - maximum);
          sum += scores[c];
        }
        double* out = &ref[(j * kHeads + h) * kHeadDim];
        for (unsigned c = 0; c < count; ++c) {
          const double weight = scores[c] / sum;
          const std::uint16_t* vr = &v[(h * count + c) * kHeadDim];
          for (unsigned d = 0; d < kHeadDim; ++d)
            out[d] += weight * static_cast<double>(FromBf16(vr[d]));
        }
      }
    }

    std::uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
    std::uint16_t *dout_new = nullptr, *dout_old = nullptr;
    CHECK_HIP(hipMalloc(&dq, q.size() * sizeof(std::uint16_t)));
    CHECK_HIP(hipMalloc(&dk, k.size() * sizeof(std::uint16_t)));
    CHECK_HIP(hipMalloc(&dv, v.size() * sizeof(std::uint16_t)));
    CHECK_HIP(hipMalloc(&dout_new, std::size_t{count} * kHidden *
                                       sizeof(std::uint16_t)));
    CHECK_HIP(hipMalloc(&dout_old, std::size_t{count} * kHidden *
                                       sizeof(std::uint16_t)));
    CHECK_HIP(hipMemcpyAsync(dq, q.data(), q.size() * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipMemcpyAsync(dk, k.data(), k.size() * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipMemcpyAsync(dv, v.data(), v.size() * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    const unsigned tile = std::min(count, count == 4096 ? 64U : 128U);
    float* dscores = nullptr;
    hip_bfloat16* dprobs = nullptr;
    float* dout_tile = nullptr;
    CHECK_HIP(hipMalloc(&dscores,
                        std::size_t{kHeads} * tile * count * sizeof(float)));
    CHECK_HIP(hipMalloc(&dprobs, std::size_t{kHeads} * tile * count *
                                     sizeof(hip_bfloat16)));
    CHECK_HIP(hipMalloc(&dout_tile,
                        std::size_t{tile} * kHidden * sizeof(float)));

    auto run_new = [&] {
      // Leave one query for the last launch with 33 keys.
      const unsigned batch = count == 33 ? 32U : 1024U;
      for (unsigned begin = 0; begin < count; begin += batch) {
        const unsigned rows = std::min(batch, count - begin);
        superroc::models::qwen::vision::FusedVisionAttention(
            dq, dk, dv, reinterpret_cast<hip_bfloat16*>(dout_new), count,
            begin, rows, stream);
      }
    };
    // Replay each query block on the CPU from the untimed reference QK.
    const unsigned steps = (count + 31) / 32;
    std::size_t rare = 0, total = 0;
    std::vector<float> host_scores;
    std::vector<float> maxima(std::size_t{kHeads} * 128 * steps);
    auto run_old = [&](bool replay = false) {
      constexpr float zero = 0, one = 1;
      for (unsigned begin = 0; begin < count; begin += tile) {
        const unsigned rows = std::min(tile, count - begin);
        CHECK_BLAS(hipblasGemmStridedBatchedEx(
            blas, HIPBLAS_OP_T, HIPBLAS_OP_N, count, rows, kHeadDim, &one,
            reinterpret_cast<const hip_bfloat16*>(dk), HIP_R_16BF, kHeadDim,
            count * kHeadDim,
            reinterpret_cast<const hip_bfloat16*>(dq) + begin * kHeadDim,
            HIP_R_16BF, kHeadDim, count * kHeadDim, &zero, dscores, HIP_R_32F,
            count, rows * count, kHeads, HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT));
        if (replay) {
          host_scores.resize(std::size_t{kHeads} * rows * count);
          CHECK_HIP(hipMemcpyAsync(host_scores.data(), dscores,
                                   host_scores.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream));
          CHECK_HIP(hipStreamSynchronize(stream));
          const unsigned block = count == 33 ? 32 : 128;
          for (unsigned h = 0; h < kHeads; ++h) {
            float* top = maxima.data() + h * steps * 128;
            for (unsigned r = 0; r < rows; ++r) {
              const float* row = host_scores.data() + (h * rows + r) * count;
              const unsigned index = (begin + r) % block;
              for (unsigned t = 0; t < steps; ++t) {
                const float* first = row + t * 32;
                const float* last = row + std::min(count, t * 32 + 32);
                top[t * 128 + index] = *std::max_element(first, last) *
                                       static_cast<float>(kScoreScale);
              }
              if (index + 1 != block && begin + r + 1 != count) continue;
              float reference[128];
              std::fill_n(reference, index + 1, -INFINITY);
              for (unsigned t = 0; t < steps; ++t) {
                bool need = false;
                for (unsigned qrow = 0; qrow <= index; ++qrow)
                  need |= top[t * 128 + qrow] > reference[qrow] + 8.3F;
                ++total;
                if (!need) continue;
                ++rare;
                for (unsigned qrow = 0; qrow <= index; ++qrow)
                  reference[qrow] =
                      std::max(reference[qrow], top[t * 128 + qrow]);
              }
            }
          }
        }
        OldSoftmaxLaunch(dscores, dprobs, rows, count, stream);
        CHECK_BLAS(hipblasGemmStridedBatchedEx(
            blas, HIPBLAS_OP_N, HIPBLAS_OP_N, kHeadDim, rows, count, &one,
            reinterpret_cast<const hip_bfloat16*>(dv), HIP_R_16BF, kHeadDim,
            count * kHeadDim, dprobs, HIP_R_16BF, count, rows * count, &zero,
            dout_tile, HIP_R_32F, kHeadDim, rows * kHeadDim, kHeads,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        OldAttentionRows<<<(rows * kHidden + kThreads - 1) / kThreads,
                          kThreads, 0, stream>>>(
            dout_tile, reinterpret_cast<hip_bfloat16*>(dout_old), begin,
            rows);
        SUPERROC_CHECK_LAUNCH("OldAttentionRows");
      }
    };

    run_new();
    run_old(true);
    std::printf("count=%u CPU rare=%zu/%zu\n", count, rare, total);
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<double> new_times, old_times;
    for (int rep = 0; rep < 5; ++rep) {
      auto start = std::chrono::steady_clock::now();
      run_new();
      CHECK_HIP(hipStreamSynchronize(stream));
      new_times.push_back(
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count());
      start = std::chrono::steady_clock::now();
      run_old();
      CHECK_HIP(hipStreamSynchronize(stream));
      old_times.push_back(
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count());
    }
    const double new_ms = Median(new_times);
    const double old_ms = Median(old_times);

    std::vector<std::uint16_t> got_new(std::size_t{count} * kHidden),
        got_old(std::size_t{count} * kHidden);
    CHECK_HIP(hipMemcpy(got_new.data(), dout_new,
                        got_new.size() * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_old.data(), dout_old,
                        got_old.size() * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost));
    struct Errors {
      double l2, peak;
    };
    auto rel_error = [&](const std::vector<std::uint16_t>& got) {
      double num = 0, den = 0, peak_error = 0, peak_ref = 0;
      for (unsigned j = 0; j < refs; ++j) {
        for (unsigned h = 0; h < kHeads; ++h) {
          for (unsigned d = 0; d < kHeadDim; ++d) {
            const double g = static_cast<double>(
                FromBf16(got[(std::size_t{ref_rows[j]} * kHeads + h) *
                             kHeadDim +
                             d]));
            const double r = ref[(j * kHeads + h) * kHeadDim + d];
            num += (g - r) * (g - r);
            den += r * r;
            peak_error = std::max(
                peak_error, superroc::test::OrInf(std::abs(g - r)));
            peak_ref = std::max(peak_ref, std::abs(r));
          }
        }
      }
      return Errors{std::sqrt(num / den), peak_error / peak_ref};
    };
    const auto [new_err, max_err] = rel_error(got_new);
    const double old_err = rel_error(got_old).l2;
    const double tflops =
        4.0 * count * count * kHidden / (new_ms / 1000.0) / 1e12;
    std::printf(
        "count=%u max_score=%.2f new_err=%.9g max_err=%.9g old_err=%.6f "
        "new_ms=%.3f old_ms=%.3f new_tflops=%.3f\n",
        count, max_score, new_err, max_err, old_err, new_ms, old_ms, tflops);
    std::fflush(stdout);
    if (!(max_score >= 5.0 && max_score <= 40.0)) {
      std::fprintf(stderr, "FAIL count=%u max_score=%.2f out of range\n",
                   count, max_score);
      failed = true;
    }
    // The output is BF16: its rounding alone is an error of 1.7e-3.
    if (!(new_err <= 2e-3 && max_err <= 4e-3)) {
      std::fprintf(stderr, "FAIL count=%u new_err=%.9g max_err=%.9g\n", count,
                   new_err, max_err);
      failed = true;
    }

    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dk));
    CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(dout_new));
    CHECK_HIP(hipFree(dout_old));
    CHECK_HIP(hipFree(dscores));
    CHECK_HIP(hipFree(dprobs));
    CHECK_HIP(hipFree(dout_tile));
  }

  CHECK_BLAS(hipblasDestroy(blas));
  CHECK_HIP(hipStreamDestroy(stream));
  if (failed) {
    std::printf("RESULT FAIL\n");
    return 1;
  }
  std::printf("RESULT PASS\n");
  return 0;
}
#else
int main() {
  std::printf("SKIP no HIP\n");
  return 77;
}
#endif
