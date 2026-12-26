// IQ4_XS routed experts against the host row reference: gate/up (m 512,
// k 2048, U 8) and down (m 2048, k 512, U 1) for T 1,3,8,40, tile_rows 64,
// relative error 2e-3, under 20 seconds.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

void CheckHip(hipError_t error, const char* op) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* s) noexcept {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

std::uint16_t HalfBits(float f) {
  __half h = __float2half(f);
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

float HalfToFloat(std::uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

std::vector<std::uint8_t> MakeIq4xs(std::size_t rows, std::size_t k,
                                    std::uint32_t seed) {
  const std::size_t blocks = rows * (k / 256);
  std::vector<std::uint8_t> w(blocks * 136);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* p = w.data() + b * 136;
    for (std::size_t i = 0; i < 136; ++i) {
      p[i] = static_cast<std::uint8_t>(NextRandom(&seed));
    }
    const float d = 0.0005F + 0.002F *
                                  static_cast<float>(NextRandom(&seed) % 1000) /
                                  1000.0F;
    const std::uint16_t dh = HalfBits(d);
    std::memcpy(p, &dh, 2);
  }
  return w;
}

int RunOne(std::size_t m, std::size_t k, std::uint32_t t, std::uint32_t u,
           std::uint32_t seed) {
  const std::uint32_t slots = t * u;
  const std::uint32_t experts = 256;
  std::vector<std::int32_t> ids(slots);
  for (auto& v : ids) {
    v = static_cast<std::int32_t>(NextRandom(&seed) % experts);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (auto e : ids) {
    counts[static_cast<std::uint32_t>(e)]++;
  }
  std::vector<std::uint32_t> starts(experts + 1, 0);
  for (std::uint32_t e = 0; e < experts; ++e) {
    starts[e + 1] = starts[e] + counts[e];
  }
  std::vector<std::uint32_t> flat(slots);
  std::vector<std::uint32_t> cursor(starts.begin(), starts.end() - 1);
  for (std::uint32_t r = 0; r < t; ++r) {
    for (std::uint32_t s = 0; s < u; ++s) {
      const std::uint32_t e = static_cast<std::uint32_t>(ids[r * u + s]);
      flat[cursor[e]++] = r * u + s;
    }
  }
  constexpr std::uint32_t kTileRows = 64;
  std::vector<std::int32_t> tiles;
  std::vector<std::int32_t> bounds(experts + 1, 0);
  std::vector<std::int32_t> rows_in;
  std::vector<std::int32_t> rows_out;
  rows_in.reserve(slots * 2);
  rows_out.reserve(slots * 2);
  std::uint32_t n_tiles = 0;
  for (std::uint32_t e = 0; e < experts; ++e) {
    bounds[e] = static_cast<std::int32_t>(rows_in.size());
    const std::uint32_t tiles_e = (counts[e] + kTileRows - 1) / kTileRows;
    std::uint32_t done = 0;
    for (std::uint32_t j = 0; j < tiles_e; ++j) {
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
      ++n_tiles;
      for (std::uint32_t r = 0; r < kTileRows; ++r) {
        if (done < counts[e]) {
          const std::uint32_t slot = flat[starts[e] + done++];
          rows_in.push_back(static_cast<std::int32_t>(slot / u));
          rows_out.push_back(static_cast<std::int32_t>(slot));
        } else {
          rows_in.push_back(-1);
          rows_out.push_back(-1);
        }
      }
    }
  }
  bounds[experts] = static_cast<std::int32_t>(rows_in.size());
  const auto w = MakeIq4xs(experts * m, k, seed);
  std::vector<std::uint16_t> x(t * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  std::vector<std::uint16_t> out(slots * m, HalfBits(12345.0F));
  void *dw, *dx, *dout, *dt, *db, *di, *dro;
  CheckHip(hipMalloc(&dw, w.size()), "malloc w");
  CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
  CheckHip(hipMalloc(&dout, out.size() * 2), "malloc out");
  CheckHip(hipMalloc(&dt, tiles.size() * 4 + 64), "malloc tiles");
  CheckHip(hipMalloc(&db, bounds.size() * 4), "malloc bounds");
  CheckHip(hipMalloc(&di, rows_in.size() * 4 + 64), "malloc in");
  CheckHip(hipMalloc(&dro, rows_out.size() * 4 + 64), "malloc ro");
  CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "x");
  CheckHip(hipMemcpy(dout, out.data(), out.size() * 2, hipMemcpyHostToDevice),
           "out");
  CheckHip(hipMemcpy(dt, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice),
           "tiles");
  CheckHip(
      hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice),
      "bounds");
  CheckHip(
      hipMemcpy(di, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice),
      "in");
  CheckHip(hipMemcpy(dro, rows_out.data(), rows_out.size() * 4,
                     hipMemcpyHostToDevice),
           "ro");
  if (superroc_kq_routed_f16(23, dw, static_cast<const __half*>(dx),
                             static_cast<const std::int32_t*>(dt), n_tiles,
                             kTileRows, static_cast<const std::int32_t*>(db),
                             static_cast<const std::int32_t*>(di),
                             static_cast<const std::int32_t*>(dro),
                             static_cast<__half*>(dout), m, k, nullptr) != 0) {
    std::fprintf(stderr, "iq4xs m=%zu k=%zu t=%u u=%u refused\n", m, k, t, u);
    return 1;
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost),
           "back");
  const std::size_t row_bytes = (k / 256) * 136;
  std::vector<float> wdec(m * k);
  int bad = 0;
  double worst = 0.0;
  for (std::uint32_t e = 0; e < experts && !bad; ++e) {
    if (counts[e] == 0) {
      continue;
    }
    for (std::size_t r = 0; r < m; ++r) {
      superroc_kq_decode_row_host(
          23, w.data() + (static_cast<std::size_t>(e) * m + r) * row_bytes, k,
          wdec.data() + r * k);
    }
    for (std::uint32_t c = starts[e]; c < starts[e + 1]; ++c) {
      const std::uint32_t slot = flat[c];
      const std::uint16_t* xr = x.data() + (slot / u) * k;
      for (std::size_t r = 0; r < m; ++r) {
        const float* wrow = wdec.data() + r * k;
        double ref = 0.0, mag = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          const double p = static_cast<double>(wrow[i]) * HalfToFloat(xr[i]);
          ref += p;
          mag += std::fabs(p);
        }
        const double got = HalfToFloat(out[slot * m + r]);
        const double err = std::fabs(got - ref);
        const double tol = 2e-3 * (std::fabs(ref) + 1e-6) + 1e-4 * mag;
        worst = std::max(worst, OrInf(err / (std::fabs(ref) + mag + 1e-12)));
        if (err > tol) {
          std::fprintf(stderr,
                       "iq4xs m=%zu k=%zu t=%u u=%u slot=%u row=%zu: got %g "
                       "ref %g\n",
                       m, k, t, u, slot, r, got, ref);
          bad = 1;
          break;
        }
      }
    }
  }
  std::printf("iq4xs m=%zu k=%zu t=%u u=%u: %s (worst %.2e)\n", m, k, t, u,
              bad ? "FAIL" : "ok", worst);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dout);
  (void)hipFree(dt);
  (void)hipFree(db);
  (void)hipFree(di);
  (void)hipFree(dro);
  return bad;
}

}  // namespace

int main() {
  int bad = 0;
  for (std::uint32_t t : {1u, 3u, 8u, 40u}) {
    bad += RunOne(512, 2048, t, 8, 0x1234 + t);
    bad += RunOne(2048, 512, t, 1, 0x5678 + t);
  }
  if (bad == 0) {
    std::printf("iq4xs routed checks passed.\n");
  }
  return bad ? 1 : 0;
}
