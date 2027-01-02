// Glimmer fused window attention against an FP64 reference.
// Fixed seed; q, k and v are normal with sigma 1, q and k scaled so the
// largest score lies between 5 and 40. Check accuracy and window isolation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip_launch_check.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/glimmer/vision/window_attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 96;
constexpr unsigned kHidden = kHeads * kHeadDim;
constexpr double kScoreScale = 0.10206207261596577;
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

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

std::uint16_t ToF16(double value) {
  return superroc::quant::FloatToFp16(static_cast<float>(value));
}

double FromF16(std::uint16_t value) {
  return static_cast<double>(superroc::quant::Fp16ToFloat(value));
}

// Windows of at most 1024 with an odd last length.
std::vector<std::uint32_t> Windows1024Odd(std::uint32_t count) {
  std::vector<std::uint32_t> windows;
  std::uint32_t left = count;
  while (left > 1024) {
    windows.push_back(1024);
    left -= 1024;
  }
  if (left == 0) {
    windows.back() = 1023;
    windows.push_back(1);
  } else if (left == 1) {
    windows.push_back(1);
  } else if (left % 2 == 0) {
    windows.push_back(left - 1);
    windows.push_back(1);
  } else {
    windows.push_back(left);
  }
  return windows;
}

// Windows of 832 (32 by 26), last one holds the remainder.
std::vector<std::uint32_t> Windows832(std::uint32_t count) {
  std::vector<std::uint32_t> windows;
  std::uint32_t left = count;
  while (left > 832) {
    windows.push_back(832);
    left -= 832;
  }
  if (left > 0)
    windows.push_back(left);
  return windows;
}

std::string WindowsText(const std::vector<std::uint32_t>& windows) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%zu x %u", windows.size(),
                windows.empty() ? 0 : windows.front());
  return std::string(buffer);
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

  const unsigned counts[] = {256, 1000, 4096, 9804, 16060, 1, 33};
  bool failed = false;
  std::mt19937_64 rng(0x6c696d76);
  std::normal_distribution<double> normal(0.0, 1.0);
  for (unsigned count : counts) {
    const std::size_t plane = static_cast<std::size_t>(count) * kHeadDim;
    std::vector<double> qd(kHeads * plane), kd(kHeads * plane),
        vd(kHeads * plane);
    for (std::size_t i = 0; i < qd.size(); ++i) {
      qd[i] = normal(rng);
      kd[i] = normal(rng);
      vd[i] = normal(rng);
    }
    // Largest-score evidence: every row up to 8192 wide, every 47th above.
    const unsigned row_step = count <= 8192 ? 1 : 47;
    double max_score = -1e300;
    for (unsigned r = 0; r < count; r += row_step) {
      for (unsigned c = 0; c < count; ++c) {
        for (unsigned h = 0; h < kHeads; ++h) {
          double dot = 0;
          const double* qr = &qd[(h * count + r) * kHeadDim];
          const double* kr = &kd[(h * count + c) * kHeadDim];
          for (unsigned d = 0; d < kHeadDim; ++d)
            dot += qr[d] * kr[d];
          max_score = std::max(max_score, dot * kScoreScale);
        }
      }
    }
    // Scale q and k so the largest score is 20.
    const double target = 20.0;
    const double factor =
        max_score > 0 ? std::sqrt(target / max_score) : 1.0;
    for (std::size_t i = 0; i < qd.size(); ++i) {
      qd[i] *= factor;
      kd[i] *= factor;
    }
    std::vector<std::uint16_t> q(kHeads * plane), k(kHeads * plane),
        v(kHeads * plane);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = ToF16(qd[i]);
      k[i] = ToF16(kd[i]);
      v[i] = ToF16(vd[i]);
    }
    max_score = -1e300;
    for (unsigned r = 0; r < count; r += row_step) {
      for (unsigned c = 0; c < count; ++c) {
        for (unsigned h = 0; h < kHeads; ++h) {
          double dot = 0;
          const std::uint16_t* qr = &q[(h * count + r) * kHeadDim];
          const std::uint16_t* kr = &k[(h * count + c) * kHeadDim];
          for (unsigned d = 0; d < kHeadDim; ++d)
            dot += FromF16(qr[d]) * FromF16(kr[d]);
          max_score = std::max(max_score, dot * kScoreScale);
        }
      }
    }
    // Check every row of small cases and sample larger pictures.
    const unsigned refs = std::min(count, 64U);
    std::vector<unsigned> ref_rows(refs);
    for (unsigned j = 0; j < refs; ++j)
      ref_rows[j] = static_cast<unsigned>((std::uint64_t{j} * count) / refs);

    struct Case {
      const char* name;
      std::vector<std::uint32_t> windows;
      bool global;
    };
    std::vector<Case> cases;
    cases.push_back(Case{"global", {}, true});
    cases.push_back(Case{"w1024odd", Windows1024Odd(count), false});
    cases.push_back(Case{"w832", Windows832(count), false});

    for (const auto& test_case : cases) {
      namespace vision = superroc::models::glimmer::vision;
      std::vector<vision::AttentionTile> tiles;
      if (test_case.global) {
        tiles = vision::GlobalTiles(count);
      } else {
        tiles = vision::WindowTiles(std::span<const std::uint32_t>(
            test_case.windows.data(), test_case.windows.size()));
      }
      // Reference on the CPU in FP64.
      std::vector<double> ref(refs * kHidden, 0.0);
      std::vector<double> scores(count);
      // Window start and length of each row for the windowed cases.
      std::vector<unsigned> row_key(count), row_keys(count);
      if (test_case.global) {
        for (unsigned r = 0; r < count; ++r) {
          row_key[r] = 0;
          row_keys[r] = count;
        }
      } else {
        unsigned offset = 0;
        for (std::uint32_t length : test_case.windows) {
          for (unsigned r = offset; r < offset + length; ++r) {
            row_key[r] = offset;
            row_keys[r] = length;
          }
          offset += length;
        }
      }
      for (unsigned j = 0; j < refs; ++j) {
        const unsigned row = ref_rows[j];
        const unsigned key_base = row_key[row];
        const unsigned key_len = row_keys[row];
        for (unsigned h = 0; h < kHeads; ++h) {
          const std::uint16_t* qr = &q[(h * count + row) * kHeadDim];
          double maximum = -1e300;
          for (unsigned t = 0; t < key_len; ++t) {
            const unsigned c = key_base + t;
            const std::uint16_t* kr = &k[(h * count + c) * kHeadDim];
            double dot = 0;
            for (unsigned d = 0; d < kHeadDim; ++d)
              dot += FromF16(qr[d]) * FromF16(kr[d]);
            scores[c] = dot * kScoreScale;
            maximum = std::max(maximum, scores[c]);
          }
          double sum = 0;
          for (unsigned t = 0; t < key_len; ++t) {
            const unsigned c = key_base + t;
            scores[c] = std::exp(scores[c] - maximum);
            sum += scores[c];
          }
          double* out = &ref[(j * kHeads + h) * kHeadDim];
          for (unsigned t = 0; t < key_len; ++t) {
            const unsigned c = key_base + t;
            const double weight = scores[c] / sum;
            const std::uint16_t* vr = &v[(h * count + c) * kHeadDim];
            for (unsigned d = 0; d < kHeadDim; ++d)
              out[d] += weight * FromF16(vr[d]);
          }
        }
      }

      std::uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
      float* dout = nullptr;
      vision::AttentionTile* dtiles = nullptr;
      CHECK_HIP(hipMalloc(&dq, q.size() * sizeof(std::uint16_t)));
      CHECK_HIP(hipMalloc(&dk, k.size() * sizeof(std::uint16_t)));
      CHECK_HIP(hipMalloc(&dv, v.size() * sizeof(std::uint16_t)));
      CHECK_HIP(hipMalloc(&dout,
                          std::size_t{count} * kHidden * sizeof(float)));
      CHECK_HIP(hipMalloc(&dtiles, tiles.size() * sizeof(vision::AttentionTile)));
      CHECK_HIP(hipMemcpyAsync(dq, q.data(), q.size() * sizeof(std::uint16_t),
                               hipMemcpyHostToDevice, stream));
      CHECK_HIP(hipMemcpyAsync(dk, k.data(), k.size() * sizeof(std::uint16_t),
                               hipMemcpyHostToDevice, stream));
      CHECK_HIP(hipMemcpyAsync(dv, v.data(), v.size() * sizeof(std::uint16_t),
                               hipMemcpyHostToDevice, stream));
      CHECK_HIP(hipMemcpyAsync(dtiles, tiles.data(),
                               tiles.size() * sizeof(vision::AttentionTile),
                               hipMemcpyHostToDevice, stream));
      CHECK_HIP(hipStreamSynchronize(stream));

      auto run_new = [&] {
        vision::WindowAttention(dq, dk, dv, dout, dtiles,
                                static_cast<unsigned>(tiles.size()), count,
                                stream);
      };
      run_new();
      CHECK_HIP(hipStreamSynchronize(stream));
      std::vector<double> new_times;
      for (int rep = 0; rep < 5; ++rep) {
        auto start = std::chrono::steady_clock::now();
        run_new();
        CHECK_HIP(hipStreamSynchronize(stream));
        new_times.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start)
                .count());
      }
      const double new_ms = Median(new_times);

      std::vector<float> got(std::size_t{count} * kHidden);
      CHECK_HIP(hipMemcpy(got.data(), dout,
                          got.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      double num = 0, den = 0, peak_error = 0, peak_ref = 0;
      for (unsigned j = 0; j < refs; ++j) {
        for (unsigned h = 0; h < kHeads; ++h) {
          for (unsigned d = 0; d < kHeadDim; ++d) {
            const double g = static_cast<double>(
                got[(std::size_t{ref_rows[j]} * kHeads + h) * kHeadDim + d]);
            const double r = ref[(j * kHeads + h) * kHeadDim + d];
            num += (g - r) * (g - r);
            den += r * r;
            peak_error = std::max(
                peak_error, superroc::test::OrInf(std::abs(g - r)));
            peak_ref = std::max(peak_ref, std::abs(r));
          }
        }
      }
      const double new_err = std::sqrt(num / den);
      const double max_err = peak_error / peak_ref;
      std::printf("count=%u case=%s max_score=%.2f new_err=%.9g max_err=%.9g "
                  "new_ms=%.1f\n",
                  count, test_case.name, max_score, new_err, max_err, new_ms);
      std::fflush(stdout);
      if (!(max_score >= 5.0 && max_score <= 40.0)) {
        std::fprintf(stderr, "FAIL count=%u case=%s max_score=%.2f out of range\n",
                     count, test_case.name, max_score);
        failed = true;
      }
      if (!(new_err <= 1e-3 && max_err <= 4e-3)) {
        std::fprintf(stderr, "FAIL count=%u case=%s new_err=%.9g max_err=%.9g\n",
                     count, test_case.name, new_err, max_err);
        failed = true;
      }
      // Isolation: values outside the window must not change one bit.
      if (!test_case.global) {
        unsigned checked = ref_rows[refs / 2];
        unsigned key_base = row_key[checked];
        unsigned key_len = row_keys[checked];
        // Move the checked row to the start of its window when the
        // spread row sits on a boundary, so both sides have outside rows.
        if (key_len > 1 && checked == key_base + key_len - 1)
          checked = key_base;
        std::vector<float> before(kHeads * kHeadDim);
        for (unsigned h = 0; h < kHeads; ++h) {
          for (unsigned d = 0; d < kHeadDim; ++d)
            before[h * kHeadDim + d] =
                got[(std::size_t{checked} * kHeads + h) * kHeadDim + d];
        }
        const std::uint16_t big = ToF16(1e4);
        std::vector<std::uint16_t> v_big = v;
        for (unsigned r = 0; r < count; ++r) {
          if (r >= key_base && r < key_base + key_len)
            continue;
          for (unsigned h = 0; h < kHeads; ++h) {
            std::uint16_t* vr =
                &v_big[(h * count + r) * kHeadDim];
            for (unsigned d = 0; d < kHeadDim; ++d)
              vr[d] = big;
          }
        }
        CHECK_HIP(hipMemcpyAsync(dv, v_big.data(),
                                 v_big.size() * sizeof(std::uint16_t),
                                 hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        run_new();
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        for (unsigned h = 0; h < kHeads; ++h) {
          for (unsigned d = 0; d < kHeadDim; ++d) {
            const float after =
                got[(std::size_t{checked} * kHeads + h) * kHeadDim + d];
            const float want = before[h * kHeadDim + d];
            std::uint32_t a_bits = 0, w_bits = 0;
            std::memcpy(&a_bits, &after, sizeof(a_bits));
            std::memcpy(&w_bits, &want, sizeof(w_bits));
            if (a_bits != w_bits) {
              std::fprintf(stderr,
                           "FAIL count=%u case=%s isolation row=%u head=%u "
                           "dim=%u\n",
                           count, test_case.name, checked, h, d);
              failed = true;
              h = kHeads;
              break;
            }
          }
        }
        if (!failed)
          std::printf("count=%u case=%s isolation PASS row=%u\n", count,
                      test_case.name, checked);
        std::fflush(stdout);
      }

      CHECK_HIP(hipFree(dq));
      CHECK_HIP(hipFree(dk));
      CHECK_HIP(hipFree(dv));
      CHECK_HIP(hipFree(dout));
      CHECK_HIP(hipFree(dtiles));
    }
  }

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
