// The routed K-quant F16 projection (kq_routed) against a host reference:
// weights decoded as the reference dequantization spells it and rounded to
// F16, F16 activations, dot products in double. Real shapes: Qwen4's expert
// down projection (m 2048, k 512) and gate/up shape (m 512, k 2048), Q4_K
// and Q6_K, every tile height the route launches, buckets that end inside a
// tile, skipped (-1) rows, and an expert that appears in no tile.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"

namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::uint16_t HalfBits(float f) {
  const __half h = __float2half(f);
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

float HalfToFloat(std::uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

/// Random superblocks with scales in the range real files use.
std::vector<std::uint8_t> MakeWeights(int qtype, std::size_t rows,
                                      std::size_t k, std::uint32_t seed) {
  const std::size_t bb = qtype == 12 ? 144 : 210;
  const std::size_t blocks = rows * (k / 256);
  std::vector<std::uint8_t> w(blocks * bb);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* p = w.data() + b * bb;
    for (std::size_t i = 0; i < bb; ++i) {
      p[i] = static_cast<std::uint8_t>(NextRandom(&seed));
    }
    const float d = 0.0005F + 0.002F *
                                  static_cast<float>(NextRandom(&seed) % 1000) /
                                  1000.0F;
    const std::uint16_t dh = HalfBits(d);
    if (qtype == 12) {
      const std::uint16_t mh = HalfBits(d * 0.5F);
      std::memcpy(p, &dh, 2);
      std::memcpy(p + 2, &mh, 2);
    } else {
      std::memcpy(p + 208, &dh, 2);
    }
  }
  return w;
}

int RunCase(int qtype, std::size_t m, std::size_t k, std::uint32_t tile_rows,
            std::uint32_t seed) {
  const int experts = 6;
  const int counts[experts] = {0,
                               1,
                               static_cast<int>(tile_rows) + 5,
                               37,
                               static_cast<int>(2 * tile_rows),
                               130};
  std::vector<std::int32_t> bounds(experts + 1, 0);
  for (int e = 0; e < experts; ++e)
    bounds[e + 1] = bounds[e] + counts[e];
  const int total = bounds[experts];
  const int x_rows = total + 7;
  // Compacted row c reads x row rows_in[c] and writes out row rows_out[c].
  std::vector<std::int32_t> rows_in(total), rows_out(total);
  for (int c = 0; c < total; ++c) {
    rows_in[c] = (c * 7 + 3) % x_rows;
    rows_out[c] = (c % 11 == 5) ? -1 : (total - 1 - c);
  }
  std::vector<std::int32_t> tiles;
  for (int e = 0; e < experts; ++e) {
    for (int j = 0; j * static_cast<int>(tile_rows) < counts[e]; ++j) {
      tiles.push_back(e | (j << 16));
    }
  }
  const auto w =
      MakeWeights(qtype, static_cast<std::size_t>(experts) * m, k, seed);
  std::vector<std::uint16_t> x(static_cast<std::size_t>(x_rows) * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  const std::uint16_t sentinel = HalfBits(12345.0F);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(total) * m, sentinel);

  void *dw, *dx, *dout, *dtiles, *dbounds, *din, *dro;
  CheckHip(hipMalloc(&dw, w.size()), "malloc w");
  CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
  CheckHip(hipMalloc(&dout, out.size() * 2), "malloc out");
  CheckHip(hipMalloc(&dtiles, tiles.size() * 4 + 4), "malloc tiles");
  CheckHip(hipMalloc(&dbounds, bounds.size() * 4), "malloc bounds");
  CheckHip(hipMalloc(&din, rows_in.size() * 4), "malloc in");
  CheckHip(hipMalloc(&dro, rows_out.size() * 4), "malloc ro");
  CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "x");
  const auto up = [](void* d, const void* h, std::size_t n, const char* w) {
    CheckHip(hipMemcpy(d, h, n, hipMemcpyHostToDevice), w);
  };
  up(dout, out.data(), out.size() * 2, "out");
  up(dtiles, tiles.data(), tiles.size() * 4, "tiles");
  up(dbounds, bounds.data(), bounds.size() * 4, "bounds");
  up(din, rows_in.data(), rows_in.size() * 4, "in");
  up(dro, rows_out.data(), rows_out.size() * 4, "ro");
  if (superroc_kq_routed_f16(qtype, dw, static_cast<const __half*>(dx),
                             static_cast<const std::int32_t*>(dtiles),
                             static_cast<std::uint32_t>(tiles.size()),
                             tile_rows,
                             static_cast<const std::int32_t*>(dbounds),
                             static_cast<const std::int32_t*>(din),
                             static_cast<const std::int32_t*>(dro),
                             static_cast<__half*>(dout), m, k, nullptr) != 0) {
    std::fprintf(stderr, "launch refused\n");
    return 1;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost),
           "back");

  const std::size_t row_bytes = (k / 256) * (qtype == 12 ? 144 : 210);
  std::vector<float> wdec(m * k);
  int bad = 0;
  double worst = 0.0;
  std::vector<char> written(out.size() / m, 0);
  for (int e = 0; e < experts; ++e) {
    for (std::size_t r = 0; r < m; ++r) {
      superroc_kq_decode_row_host(
          qtype, w.data() + (static_cast<std::size_t>(e) * m + r) * row_bytes,
          k, wdec.data() + r * k);
    }
    for (int c = bounds[e]; c < bounds[e + 1]; ++c) {
      if (rows_out[c] < 0)
        continue;
      written[rows_out[c]] = 1;
      const std::uint16_t* xr =
          x.data() + static_cast<std::size_t>(rows_in[c]) * k;
      for (std::size_t r = 0; r < m; ++r) {
        const float* wrow = wdec.data() + r * k;
        double ref = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          const double p = static_cast<double>(wrow[i]) * HalfToFloat(xr[i]);
          ref += p;
          mag += std::fabs(p);
        }
        const double got =
            HalfToFloat(out[static_cast<std::size_t>(rows_out[c]) * m + r]);
        const double err = std::fabs(got - ref);
        const double tol = 1e-4 * mag + 2e-3 * std::fabs(ref) + 1e-6;
        worst = std::max(worst, err / (mag + 1e-12));
        if (err > tol && bad++ < 5) {
          std::fprintf(stderr,
                       "q%d m%zu k%zu bn%u expert %d row %d col %zu: "
                       "got %g ref %g\n",
                       qtype, m, k, tile_rows, e, c, r, got, ref);
        }
      }
    }
  }
  // Rows nobody writes keep the sentinel.
  for (std::size_t rr = 0; rr < written.size(); ++rr) {
    if (written[rr])
      continue;
    for (std::size_t r = 0; r < m; ++r) {
      if (out[rr * m + r] != sentinel && bad++ < 5) {
        std::fprintf(stderr, "unwritten row %zu changed\n", rr);
      }
    }
  }
  std::printf(
      "q%d m=%zu k=%zu tile=%u tiles=%zu rows=%d: %s (worst err/|sum| %.2e)\n",
      qtype, m, k, tile_rows, tiles.size(), total, bad ? "FAIL" : "ok", worst);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dout);
  (void)hipFree(dtiles);
  (void)hipFree(dbounds);
  (void)hipFree(din);
  (void)hipFree(dro);
  return bad ? 1 : 0;
}

/// Dense mode: out[t][r] F32 for every token row.
int RunDense(int qtype, std::size_t m, std::size_t k, std::size_t n,
             std::uint32_t seed) {
  const auto w = MakeWeights(qtype, m, k, seed);
  std::vector<std::uint16_t> x(n * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  std::vector<float> out(n * m, 12345.0F);
  void *dw, *dx, *dout;
  CheckHip(hipMalloc(&dw, w.size()), "malloc w");
  CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
  CheckHip(hipMalloc(&dout, out.size() * 4), "malloc out");
  CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "x");
  if (superroc_kq_dense_f16(qtype, dw, static_cast<const __half*>(dx),
                            static_cast<float*>(dout), n, m, k, nullptr) != 0) {
    std::fprintf(stderr, "dense launch refused\n");
    return 1;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost),
           "back");
  const std::size_t row_bytes = (k / 256) * (qtype == 12 ? 144 : 210);
  std::vector<float> wrow(k);
  int bad = 0;
  double worst = 0.0;
  for (std::size_t r = 0; r < m; ++r) {
    superroc_kq_decode_row_host(qtype, w.data() + r * row_bytes, k,
                                wrow.data());
    for (std::size_t t = 0; t < n; ++t) {
      double ref = 0.0, mag = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        const double p =
            static_cast<double>(wrow[i]) * HalfToFloat(x[t * k + i]);
        ref += p;
        mag += std::fabs(p);
      }
      const double err = std::fabs(out[t * m + r] - ref);
      worst = std::max(worst, err / (mag + 1e-12));
      if (err > 1e-4 * mag + 1e-6 && bad++ < 5) {
        std::fprintf(stderr, "dense q%d row %zu tok %zu: got %g ref %g\n",
                     qtype, r, t, out[t * m + r], ref);
      }
    }
  }
  std::printf("dense q%d m=%zu k=%zu n=%zu: %s (worst err/|sum| %.2e)\n", qtype,
              m, k, n, bad ? "FAIL" : "ok", worst);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dout);
  return bad ? 1 : 0;
}

}  // namespace

int main() {
  int fails = 0;
  std::uint32_t seed = 12345;
  for (int qtype : {12, 14}) {
    for (std::uint32_t tile : {16U, 48U, 64U, 128U}) {
      fails += RunCase(qtype, 2048, 512, tile, seed += 977);
    }
    fails += RunCase(qtype, 512, 2048, 64, seed += 977);
    fails += RunDense(qtype, 512, 2048, 77, seed += 977);
    fails += RunDense(qtype, 2048, 4096, 130, seed += 977);
  }
  if (superroc_kq_routed_supported(13, 64, 2048, 512) != 0 ||
      superroc_kq_routed_supported(12, 32, 2048, 512) != 0 ||
      superroc_kq_routed_supported(12, 64, 2000, 512) != 0) {
    std::fprintf(stderr, "supported() accepts a shape it does not serve\n");
    ++fails;
  }
  std::printf("%s\n", fails ? "KQ_ROUTED_FAIL" : "KQ_ROUTED_OK");
  return fails ? 1 : 0;
}
