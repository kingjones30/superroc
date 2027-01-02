// The routed K-quant F16 projection (kq_routed) against a host reference:
// weights decoded as the reference dequantization spells it and rounded to
// F16, F16 activations, dot products in double. Real shapes: Qwen4's expert
// down projection (m 2048, k 512) and gate/up shape (m 512, k 2048), Q4_K
// and Q6_K, every tile height the route launches, buckets that end inside a
// tile, skipped (-1) rows, and an expert that appears in no tile. The
// first layout multiplies every token fragment, so its bits also pin the
// dead-row skip; TileIdentity checks that every routed tile size gives the
// same bits.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/packed16.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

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

struct QInfo {
  int qtype;
  const char* name;
  int values;
  std::size_t bytes;
};

// Every type superroc_kq_routed_f16 serves: GGUF id, values per physical
// block, bytes per physical block.
constexpr QInfo kQInfos[] = {
    {2, "Q4_0", 32, 18},      {3, "Q4_1", 32, 20},    {6, "Q5_0", 32, 22},
    {7, "Q5_1", 32, 24},      {8, "Q8_0", 32, 34},    {12, "Q4_K", 256, 144},
    {13, "Q5_K", 256, 176},   {14, "Q6_K", 256, 210}, {20, "IQ4_NL", 32, 18},
    {23, "IQ4_XS", 256, 136}, {39, "MXFP4", 32, 17},  {40, "NVFP4", 64, 36},
};

const QInfo* FindQ(int qtype) {
  for (const QInfo& q : kQInfos) {
    if (q.qtype == qtype)
      return &q;
  }
  return nullptr;
}

std::size_t QRowBytes(int qtype, std::size_t k) {
  const QInfo* q = FindQ(qtype);
  return q ? (k / static_cast<std::size_t>(q->values)) * q->bytes : 0;
}

bool QKLegal(int qtype, std::size_t k) {
  const QInfo* q = FindQ(qtype);
  if (!q || k == 0)
    return false;
  return q->values == 256 ? k % 256 == 0 : k % 64 == 0;
}

/// The types whose 64-row register kernel has a second form that loads the
/// weights ahead (superroc_kq_reg_ahead).
bool HasRegAhead(int qtype) {
  return qtype == 13 || qtype == 23;
}

/// Random superblocks with scales in the range real files use.
std::vector<std::uint8_t> MakeWeights(int qtype, std::size_t rows,
                                      std::size_t k, std::uint32_t seed) {
  const QInfo* info = FindQ(qtype);
  const std::size_t bb = info ? info->bytes : 210;
  const std::size_t blocks =
      rows * (k / static_cast<std::size_t>(info ? info->values : 256));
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
    const auto put16 = [&](std::size_t off, std::uint16_t v) {
      std::memcpy(p + off, &v, 2);
    };
    switch (qtype) {
      case 12:
        put16(0, dh);
        put16(2, HalfBits(d * 0.5F));
        break;
      case 14:
        put16(208, dh);
        break;
      case 2:
      case 6:
      case 8:
      case 20:
      case 23:
        put16(0, dh);
        break;
      case 3:
      case 7:
      case 13:
        put16(0, dh);
        put16(2, HalfBits(d * 0.5F));
        break;
      case 39:
        p[0] = static_cast<std::uint8_t>(116 + (b % 9));
        break;
      case 40: {
        constexpr std::uint8_t kScales[3] = {0x04, 0x0C, 0x15};
        for (int s = 0; s < 4; ++s)
          p[s] = kScales[(b + s) % 3];
        break;
      }
      default:
        break;
    }
  }
  return w;
}

int RunCase(int qtype, std::size_t m, std::size_t k, std::uint32_t tile_rows,
            std::uint32_t seed, bool lean = false) {
  const int experts = 6;
  const int counts_full[experts] = {0,
                                    1,
                                    static_cast<int>(tile_rows) + 5,
                                    37,
                                    static_cast<int>(2 * tile_rows),
                                    130};
  const int counts_lean[experts] = {0,  1, static_cast<int>(tile_rows) + 5,
                                    37, 3, 17};
  const int* counts = lean ? counts_lean : counts_full;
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
  CheckHip(hipMalloc(&dtiles, tiles.size() * 4 + 8192), "malloc tiles");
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
  // The first layout (reference_layout 1), then the default; every output
  // bit must match.
  std::vector<std::uint16_t> first(out.size());
  for (int layout = 1; layout >= 0; --layout) {
    superroc_kq_reference_layout(layout);
    up(dout, out.data(), out.size() * 2, "out");
    if (superroc_kq_routed_f16(
            qtype, dw, static_cast<const __half*>(dx),
            static_cast<const std::int32_t*>(dtiles),
            static_cast<std::uint32_t>(tiles.size()), tile_rows,
            static_cast<const std::int32_t*>(dbounds),
            static_cast<const std::int32_t*>(din),
            static_cast<const std::int32_t*>(dro), static_cast<__half*>(dout),
            m, k, nullptr) != 0) {
      std::fprintf(stderr, "launch refused\n");
      return 1;
    }
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(layout ? first.data() : out.data(), dout, out.size() * 2,
                       hipMemcpyDeviceToHost),
             "back");
  }
  bool same_bits = std::memcmp(first.data(), out.data(), out.size() * 2) == 0;
  // 64-token tiles: the register-weight kernel on the same tiles (skipped
  // rows included) gives the same bits in every form it has.
  for (int ahead : {0, 1}) {
    if (tile_rows != 64 || (ahead != 0 && !HasRegAhead(qtype))) {
      continue;
    }
    superroc_kq_reg_ahead(ahead);
    const std::vector<std::uint16_t> clean(out.size(), sentinel);
    up(dout, clean.data(), clean.size() * 2, "out");
    std::vector<std::uint16_t> reg(out.size());
    if (superroc_kq_routed_reg_f16(
            qtype, dw, static_cast<const __half*>(dx),
            static_cast<const std::int32_t*>(dtiles),
            static_cast<std::uint32_t>(tiles.size()), tile_rows,
            static_cast<const std::int32_t*>(dbounds),
            static_cast<const std::int32_t*>(din),
            static_cast<const std::int32_t*>(dro), static_cast<__half*>(dout),
            m, k, nullptr) != 0) {
      std::fprintf(stderr, "register launch refused\n");
      return 1;
    }
    superroc_kq_reg_ahead(-1);
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(reg.data(), dout, reg.size() * 2, hipMemcpyDeviceToHost),
             "back");
    const bool reg_same = reg == first;
    std::printf("q%d m=%zu k=%zu register weights%s vs first layout: %s\n",
                qtype, m, k, ahead != 0 ? ", loaded ahead," : "",
                reg_same ? "same" : "DIFFER");
    same_bits = same_bits && reg_same;
  }

  const std::size_t row_bytes = QRowBytes(qtype, k);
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
        worst = std::max(worst, OrInf(err / (mag + 1e-12)));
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
  if (!same_bits) {
    ++bad;
  }
  std::printf(
      "q%d m=%zu k=%zu tile=%u tiles=%zu rows=%d: %s (worst err/|sum| %.2e, "
      "bits vs first layout %s)\n",
      qtype, m, k, tile_rows, tiles.size(), total, bad ? "FAIL" : "ok", worst,
      same_bits ? "same" : "DIFFER");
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
             std::uint32_t seed, bool host_check = true) {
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
  std::vector<float> first(out.size());
  for (int layout = 1; layout >= 0; --layout) {
    superroc_kq_reference_layout(layout);
    CheckHip(hipMemcpy(dout, out.data(), out.size() * 4, hipMemcpyHostToDevice),
             "out");
    if (superroc_kq_dense_f16(qtype, dw, static_cast<const __half*>(dx),
                              static_cast<float*>(dout), n, m, k,
                              nullptr) != 0) {
      std::fprintf(stderr, "dense launch refused\n");
      return 1;
    }
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(layout ? first.data() : out.data(), dout, out.size() * 4,
                       hipMemcpyDeviceToHost),
             "back");
  }
  const bool same_bits =
      std::memcmp(first.data(), out.data(), out.size() * 4) == 0;
  if (!same_bits) {
    // The first differing outputs, to tell a rounding difference from a
    // wrong weight.
    int shown = 0;
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (std::memcmp(&first[i], &out[i], 4) != 0) {
        ++diffs;
        if (shown++ < 4) {
          std::fprintf(stderr,
                       "dense q%d tok %zu row %zu: first layout %.9g, "
                       "default %.9g\n",
                       qtype, i / m, i % m, first[i], out[i]);
        }
      }
    }
    std::fprintf(stderr, "dense q%d: %zu of %zu outputs differ\n", qtype, diffs,
                 out.size());
  }
  const std::size_t row_bytes = QRowBytes(qtype, k);
  std::vector<float> wrow(k);
  int bad = same_bits ? 0 : 1;
  double worst = 0.0;
  for (std::size_t r = 0; host_check && r < m; ++r) {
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
      worst = std::max(worst, OrInf(err / (mag + 1e-12)));
      if (err > 1e-4 * mag + 1e-6 && bad++ < 5) {
        std::fprintf(stderr, "dense q%d row %zu tok %zu: got %g ref %g\n",
                     qtype, r, t, out[t * m + r], ref);
      }
    }
  }
  std::printf(
      "dense q%d m=%zu k=%zu n=%zu: %s (worst err/|sum| %.2e%s, "
      "bits vs first layout %s)\n",
      qtype, m, k, n, bad ? "FAIL" : "ok", worst,
      host_check ? "" : ", no host check", same_bits ? "same" : "DIFFER");
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dout);
  return bad ? 1 : 0;
}

void GgmlDecode(int qtype, const std::uint8_t* row, std::size_t k, float* out) {
  using namespace superroc::quant;
  const void* src = row;
  switch (qtype) {
    case 2:
      DequantizeQ4_0(src, out, k);
      break;
    case 3:
      DequantizeQ4_1(src, out, k);
      break;
    case 6:
      DequantizeQ5_0(src, out, k);
      break;
    case 7:
      DequantizeQ5_1(src, out, k);
      break;
    case 8:
      DequantizeQ8_0(src, out, k);
      break;
    case 12:
      DequantizeQ4_K(src, out, k);
      break;
    case 13:
      DequantizeQ5_K(src, out, k);
      break;
    case 14:
      DequantizeQ6_K(src, out, k);
      break;
    case 20:
      DequantizeIQ4_NL(src, out, k);
      break;
    case 23:
      DequantizeIQ4_XS(src, out, k);
      break;
    case 39:
      DequantizeMXFP4(src, out, k);
      break;
    case 40:
      DequantizeNVFP4(src, out, k);
      break;
    default:
      break;
  }
}

int CheckHostRow(int qtype, const std::vector<std::uint8_t>& bytes,
                 std::size_t k, const char* tag) {
  std::vector<float> got(k), ref(k);
  superroc_kq_decode_row_host(qtype, bytes.data(), k, got.data());
  GgmlDecode(qtype, bytes.data(), k, ref.data());
  int bad = 0;
  for (std::size_t i = 0; i < k; ++i) {
    const float want = HalfToFloat(HalfBits(ref[i]));
    std::uint32_t gb = 0, wb = 0;
    std::memcpy(&gb, &got[i], 4);
    std::memcpy(&wb, &want, 4);
    if (gb != wb && !(std::isnan(got[i]) && std::isnan(want)) && bad++ < 4) {
      std::fprintf(stderr,
                   "host q%d %s i=%zu: got %.9g want %.9g (ggml %.9g)\n", qtype,
                   tag, i, got[i], want, ref[i]);
    }
  }
  std::printf("host q%d %s k=%zu: %s\n", qtype, tag, k, bad ? "FAIL" : "ok");
  return bad;
}

/// superroc_kq_decode_row_host against ggml_dequant: random blocks and
/// edge blocks (zero, ones, max / negative / subnormal half scales).
int RunHostDecode(int qtype, std::uint32_t seed) {
  int bad = 0;
  {
    const auto w = MakeWeights(qtype, 1, 512, seed);
    bad += CheckHostRow(qtype, w, 512, "random");
  }
  const QInfo* info = FindQ(qtype);
  const std::size_t bb = info->bytes;
  const std::size_t nb = 8;
  const std::size_t k = static_cast<std::size_t>(info->values) * nb;
  std::vector<std::uint8_t> w(nb * bb);
  for (std::size_t b = 0; b < nb; ++b) {
    std::uint8_t* p = w.data() + b * bb;
    for (std::size_t i = 0; i < bb; ++i) {
      p[i] = static_cast<std::uint8_t>(0x3CU + b * 17U + i * 29U);
    }
    const int variant = static_cast<int>(b % 6);
    if (variant == 0) {
      std::memset(p, 0, bb);
      continue;
    }
    if (variant == 1) {
      std::memset(p, 0xFF, bb);
      continue;
    }
    const auto put16 = [&](std::size_t off, std::uint16_t v) {
      std::memcpy(p + off, &v, 2);
    };
    // variant: 2 max scale, 3 negative max (or a zero special), 4
    // subnormal, 5 negative subnormal (or the NVFP4 0x38 check scale).
    if (qtype == 39) {
      p[0] = variant == 2 ? 255 : variant == 3 ? 0 : variant == 4 ? 1 : 128;
    } else if (qtype == 40) {
      const std::uint8_t s = variant == 2   ? 0x77
                             : variant == 3 ? 0x7F
                             : variant == 4 ? 0x01
                                            : 0x38;
      for (int t = 0; t < 4; ++t)
        p[t] = s;
    } else if (qtype == 14) {
      put16(208, variant == 2   ? 0x7BFF
                 : variant == 3 ? 0xFBFF
                 : variant == 4 ? 0x0001
                                : 0x8001);
    } else {
      put16(0, variant == 2   ? 0x7BFF
               : variant == 3 ? 0xFBFF
               : variant == 4 ? 0x0001
                              : 0x8001);
    }
  }
  bad += CheckHostRow(qtype, w, k, "edge");
  if (qtype == 40) {
    // Spec check: d = 0x38, code 2 -> 1.0.
    std::vector<std::uint8_t> one(36, 0x22);
    for (int t = 0; t < 4; ++t)
      one[t] = 0x38;
    std::vector<float> got(64);
    superroc_kq_decode_row_host(40, one.data(), 64, got.data());
    int bad1 = 0;
    for (float v : got) {
      if (v != 1.0F)
        ++bad1;
    }
    std::printf("host q40 nvfp4-check d=0x38 code2: %s\n",
                bad1 ? "FAIL" : "ok (all 1.0)");
    bad += bad1;
  }
  return bad;
}

/// Per-expert output scale: null gives the unscaled bits; a scale gives
/// the host dot product times that expert's scale, on both kernels.
int RunScaled(int qtype, std::uint32_t seed) {
  const std::size_t m = 512, k = 512;
  const int experts = 3;
  const int counts[experts] = {5, 37, 9};
  std::vector<std::int32_t> bounds(experts + 1, 0);
  for (int e = 0; e < experts; ++e)
    bounds[e + 1] = bounds[e] + counts[e];
  const int total = bounds[experts];
  std::vector<std::int32_t> rows_in(total), rows_out(total);
  for (int c = 0; c < total; ++c) {
    rows_in[c] = (c * 7 + 3) % (total + 7);
    rows_out[c] = c;
  }
  std::vector<std::int32_t> tiles128, tiles64;
  for (int e = 0; e < experts; ++e) {
    tiles128.push_back(e);
    tiles64.push_back(e);
  }
  const auto w =
      MakeWeights(qtype, static_cast<std::size_t>(experts) * m, k, seed);
  std::vector<std::uint16_t> x(static_cast<std::size_t>(total + 7) * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  const std::vector<float> scales = {0.5F, -1.5F, 2.0F};
  void *dw, *dx, *dout, *dt, *db, *din, *dro, *dsc;
  CheckHip(hipMalloc(&dw, w.size()), "malloc w");
  CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
  CheckHip(hipMalloc(&dout, static_cast<std::size_t>(total) * m * 2),
           "malloc o");
  CheckHip(hipMalloc(&dt, 4096), "malloc t");
  CheckHip(hipMalloc(&db, bounds.size() * 4), "malloc b");
  CheckHip(hipMalloc(&din, rows_in.size() * 4), "malloc in");
  CheckHip(hipMalloc(&dro, rows_out.size() * 4), "malloc ro");
  CheckHip(hipMalloc(&dsc, scales.size() * 4), "malloc sc");
  CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "x");
  CheckHip(
      hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice),
      "b");
  CheckHip(
      hipMemcpy(din, rows_in.data(), rows_in.size() * 4, hipMemcpyHostToDevice),
      "in");
  CheckHip(hipMemcpy(dro, rows_out.data(), rows_out.size() * 4,
                     hipMemcpyHostToDevice),
           "ro");
  CheckHip(
      hipMemcpy(dsc, scales.data(), scales.size() * 4, hipMemcpyHostToDevice),
      "sc");
  const auto run = [&](bool scaled, bool reg, const float* sc) {
    const auto& tiles = reg ? tiles64 : tiles128;
    CheckHip(
        hipMemcpy(dt, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice),
        "t");
    CheckHip(hipMemset(dout, 0x7B, static_cast<std::size_t>(total) * m * 2),
             "clear");
    int rc;
    if (reg) {
      rc = scaled ? superroc_kq_routed_reg_scaled_f16(
                        qtype, dw, static_cast<const __half*>(dx),
                        static_cast<const std::int32_t*>(dt),
                        static_cast<std::uint32_t>(tiles.size()), 64,
                        static_cast<const std::int32_t*>(db),
                        static_cast<const std::int32_t*>(din),
                        static_cast<const std::int32_t*>(dro),
                        static_cast<__half*>(dout), m, k, sc, nullptr)
                  : superroc_kq_routed_reg_f16(
                        qtype, dw, static_cast<const __half*>(dx),
                        static_cast<const std::int32_t*>(dt),
                        static_cast<std::uint32_t>(tiles.size()), 64,
                        static_cast<const std::int32_t*>(db),
                        static_cast<const std::int32_t*>(din),
                        static_cast<const std::int32_t*>(dro),
                        static_cast<__half*>(dout), m, k, nullptr);
    } else {
      rc = scaled ? superroc_kq_routed_scaled_f16(
                        qtype, dw, static_cast<const __half*>(dx),
                        static_cast<const std::int32_t*>(dt),
                        static_cast<std::uint32_t>(tiles.size()), 128,
                        static_cast<const std::int32_t*>(db),
                        static_cast<const std::int32_t*>(din),
                        static_cast<const std::int32_t*>(dro),
                        static_cast<__half*>(dout), m, k, sc, nullptr)
                  : superroc_kq_routed_f16(
                        qtype, dw, static_cast<const __half*>(dx),
                        static_cast<const std::int32_t*>(dt),
                        static_cast<std::uint32_t>(tiles.size()), 128,
                        static_cast<const std::int32_t*>(db),
                        static_cast<const std::int32_t*>(din),
                        static_cast<const std::int32_t*>(dro),
                        static_cast<__half*>(dout), m, k, nullptr);
    }
    if (rc != 0)
      return std::vector<std::uint16_t>();
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<std::uint16_t> o(static_cast<std::size_t>(total) * m);
    CheckHip(hipMemcpy(o.data(), dout, o.size() * 2, hipMemcpyDeviceToHost),
             "back");
    return o;
  };
  superroc_kq_reference_layout(0);
  superroc_kq_fetch_mode(3);
  superroc_kq_superblock(1);
  superroc_kq_skip_dead(1);
  const auto unscaled = run(false, false, nullptr);
  const auto null_scaled = run(true, false, nullptr);
  const auto scaled_out = run(true, false, static_cast<const float*>(dsc));
  const auto reg_scaled = run(true, true, static_cast<const float*>(dsc));
  int bad = (unscaled.empty() || null_scaled.empty() || scaled_out.empty() ||
             reg_scaled.empty())
                ? 1
                : 0;
  const bool null_same = !bad && null_scaled == unscaled;
  const bool reg_same = !bad && reg_scaled == scaled_out;
  if (!null_same || !reg_same)
    ++bad;
  // Host check of the scaled outputs.
  const std::size_t row_bytes = QRowBytes(qtype, k);
  std::vector<float> wdec(m * k);
  double worst = 0.0;
  int shown = 0;
  for (int e = 0; e < experts && !bad; ++e) {
    for (std::size_t r = 0; r < m; ++r) {
      superroc_kq_decode_row_host(
          qtype, w.data() + (static_cast<std::size_t>(e) * m + r) * row_bytes,
          k, wdec.data() + r * k);
    }
    for (int c = bounds[e]; c < bounds[e + 1]; ++c) {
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
        ref *= scales[e];
        mag *= std::fabs(scales[e]);
        const double got =
            HalfToFloat(scaled_out[static_cast<std::size_t>(c) * m + r]);
        const double err = std::fabs(got - ref);
        const double tol = 1e-4 * mag + 2e-3 * std::fabs(ref) + 1e-6;
        worst = std::max(worst, OrInf(err / (mag + 1e-12)));
        if (err > tol && shown++ < 4) {
          std::fprintf(stderr, "scaled q%d e%d row %d col %zu: got %g ref %g\n",
                       qtype, e, c, r, got, ref);
          ++bad;
        }
      }
    }
  }
  std::printf(
      "scaled q%d m=%zu k=%zu: %s (worst err/|sum| %.2e, null bits %s, reg "
      "bits %s)\n",
      qtype, m, k, bad ? "FAIL" : "ok", worst, null_same ? "same" : "DIFFER",
      reg_same ? "same" : "DIFFER");
  for (void* p : {dw, dx, dout, dt, db, din, dro, dsc})
    (void)hipFree(p);
  return bad;
}

/// Routed down (m 2048, k 512): the same buckets on 16-, 48-, 64- and
/// 128-token tiles with the dead-row skip, and on 128-token tiles without
/// it, give the same output bits.
int TileIdentity(int qtype, std::uint32_t seed) {
  const std::size_t m = 2048, k = 512;
  const int experts = 5;
  const int counts[experts] = {3, 64, 129, 300, 17};
  std::vector<std::int32_t> bounds(experts + 1, 0);
  for (int e = 0; e < experts; ++e)
    bounds[e + 1] = bounds[e] + counts[e];
  const int total = bounds[experts];
  std::vector<std::int32_t> rin(total), rout(total);
  for (int c = 0; c < total; ++c) {
    rin[c] = (c * 13 + 5) % total;
    rout[c] = c;
  }
  const auto w =
      MakeWeights(qtype, static_cast<std::size_t>(experts) * m, k, seed);
  std::vector<std::uint16_t> x(static_cast<std::size_t>(total) * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  const std::size_t out_n = static_cast<std::size_t>(total) * m;
  void *dw, *dx, *dout, *dt, *db, *di, *dro;
  CheckHip(hipMalloc(&dw, w.size()), "malloc w");
  CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
  CheckHip(hipMalloc(&dout, out_n * 2), "malloc out");
  CheckHip(hipMalloc(&dt, 4096), "malloc tiles");
  CheckHip(hipMalloc(&db, bounds.size() * 4), "malloc bounds");
  CheckHip(hipMalloc(&di, rin.size() * 4), "malloc in");
  CheckHip(hipMalloc(&dro, rout.size() * 4), "malloc ro");
  CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "x");
  CheckHip(
      hipMemcpy(db, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice),
      "b");
  CheckHip(hipMemcpy(di, rin.data(), rin.size() * 4, hipMemcpyHostToDevice),
           "i");
  CheckHip(hipMemcpy(dro, rout.data(), rout.size() * 4, hipMemcpyHostToDevice),
           "r");
  const auto run = [&](std::uint32_t tile, int skip, bool reg = false) {
    std::vector<std::int32_t> tiles;
    for (int e = 0; e < experts; ++e) {
      for (int j = 0; j * static_cast<int>(tile) < counts[e]; ++j) {
        tiles.push_back(e | (j << 16));
      }
    }
    CheckHip(
        hipMemcpy(dt, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice),
        "t");
    CheckHip(hipMemset(dout, 0x7B, out_n * 2), "clear");
    superroc_kq_skip_dead(skip);
    const auto launch =
        reg ? superroc_kq_routed_reg_f16 : superroc_kq_routed_f16;
    const int rc = launch(qtype, dw, static_cast<const __half*>(dx),
                          static_cast<const std::int32_t*>(dt),
                          static_cast<std::uint32_t>(tiles.size()), tile,
                          static_cast<const std::int32_t*>(db),
                          static_cast<const std::int32_t*>(di),
                          static_cast<const std::int32_t*>(dro),
                          static_cast<__half*>(dout), m, k, nullptr);
    superroc_kq_skip_dead(1);
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<std::uint16_t> o(out_n);
    CheckHip(hipMemcpy(o.data(), dout, out_n * 2, hipMemcpyDeviceToHost),
             "back");
    return rc == 0 ? o : std::vector<std::uint16_t>();
  };
  superroc_kq_reference_layout(0);
  const auto ref = run(128, 0);
  int bad = ref.empty() ? 1 : 0;
  for (int mode = 1; mode <= 3; ++mode) {
    superroc_kq_fetch_mode(mode);
    for (std::uint32_t tile : {16U, 48U, 64U, 128U}) {
      const auto got = run(tile, 1);
      const bool same = !got.empty() && got == ref;
      bad += same ? 0 : 1;
      std::printf(
          "tile identity q%d tile=%u fetch %d skip vs 128 no-skip: %s\n", qtype,
          tile, mode, same ? "same" : "DIFFER");
    }
  }
  superroc_kq_fetch_mode(3);
  for (std::uint32_t tile : {32U, 64U}) {
    const auto got = run(tile, 1, true);
    const bool same = !got.empty() && got == ref;
    bad += same ? 0 : 1;
    std::printf(
        "tile identity q%d tile=%u register weights vs 128 no-skip: "
        "%s\n",
        qtype, tile, same ? "same" : "DIFFER");
  }
  for (void* p : {dw, dx, dout, dt, db, di, dro})
    (void)hipFree(p);
  return bad;
}

/// The register kernel on the buckets of narrow steps and prompts:
/// one to eight rows, fragment borders, a bucket of two tiles, an empty
/// expert, activation rows and output rows that are skipped. Every form
/// gives the bits of the 64-row tile kernel, with and without a per-expert
/// scale, writes nothing it should not, and the outputs are finite and not
/// zero (a comparison of zeros or infinities would show nothing).
int RegIdentity(int qtype, std::size_t m, std::size_t k, std::uint32_t seed) {
  const std::vector<int> counts = {1, 2, 3, 4,  5,  6,  7,  8,
                                   0, 1, 8, 16, 17, 47, 64, 71};
  const int experts = static_cast<int>(counts.size());
  std::vector<std::int32_t> bounds(experts + 1, 0);
  std::vector<std::int32_t> tiles;
  for (int e = 0; e < experts; ++e) {
    bounds[e + 1] = bounds[e] + counts[e];
    for (int j = 0; j * 64 < counts[e]; ++j) {
      tiles.push_back(e | (j << 16));
    }
  }
  const int total = bounds[experts];
  std::vector<std::int32_t> rin(total), rout(total);
  for (int c = 0; c < total; ++c) {
    rin[c] = c % 29 == 11 ? -1 : (c * 13 + 5) % total;
    rout[c] = c % 23 == 7 ? -1 : total - 1 - c;
  }
  const auto w =
      MakeWeights(qtype, static_cast<std::size_t>(experts) * m, k, seed);
  std::vector<std::uint16_t> x(static_cast<std::size_t>(total) * k);
  for (auto& v : x) {
    v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                 500.0F);
  }
  std::vector<float> scale(experts);
  for (int e = 0; e < experts; ++e) {
    scale[e] = 0.25F + 0.3F * static_cast<float>(e);
  }
  const std::size_t out_n = static_cast<std::size_t>(total) * m;
  std::vector<void*> held;
  const auto put = [&](const void* h, std::size_t n) {
    void* d = nullptr;
    CheckHip(hipMalloc(&d, n), "malloc");
    held.push_back(d);
    if (h != nullptr) {
      CheckHip(hipMemcpy(d, h, n, hipMemcpyHostToDevice), "copy");
    }
    return d;
  };
  const void* dw = put(w.data(), w.size());
  const auto* dx = static_cast<const __half*>(put(x.data(), x.size() * 2));
  const auto* dt =
      static_cast<const std::int32_t*>(put(tiles.data(), tiles.size() * 4));
  const auto* db =
      static_cast<const std::int32_t*>(put(bounds.data(), bounds.size() * 4));
  const auto* di =
      static_cast<const std::int32_t*>(put(rin.data(), rin.size() * 4));
  const auto* dro =
      static_cast<const std::int32_t*>(put(rout.data(), rout.size() * 4));
  const auto* ds =
      static_cast<const float*>(put(scale.data(), scale.size() * 4));
  auto* dout = static_cast<__half*>(put(nullptr, out_n * 2));
  const auto n_tiles = static_cast<std::uint32_t>(tiles.size());
  // form -1: the tile kernel; 0 and 1: the register kernel, 1 loading ahead.
  const auto run = [&](int form, const float* sc) {
    CheckHip(hipMemset(dout, 0x7B, out_n * 2), "clear");
    superroc_kq_reg_ahead(form);
    const int rc =
        form < 0
            ? superroc_kq_routed_scaled_f16(qtype, dw, dx, dt, n_tiles, 64, db,
                                            di, dro, dout, m, k, sc, nullptr)
        : sc != nullptr
            ? superroc_kq_routed_reg_scaled_f16(qtype, dw, dx, dt, n_tiles, 64,
                                                db, di, dro, dout, m, k, sc,
                                                nullptr)
            : superroc_kq_routed_reg_f16(qtype, dw, dx, dt, n_tiles, 64, db, di,
                                         dro, dout, m, k, nullptr);
    superroc_kq_reg_ahead(-1);
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<std::uint16_t> o(out_n);
    CheckHip(hipMemcpy(o.data(), dout, out_n * 2, hipMemcpyDeviceToHost),
             "back");
    return rc == 0 ? o : std::vector<std::uint16_t>();
  };
  superroc_kq_reference_layout(0);
  int bad = 0;
  for (const float* sc : {static_cast<const float*>(nullptr), ds}) {
    const auto ref = run(-1, sc);
    std::size_t useful = 0, expected = 0;
    for (int c = 0; c < total && !ref.empty(); ++c) {
      if (rin[c] < 0 || rout[c] < 0) {
        continue;
      }
      for (std::size_t r = 0; r < m; ++r) {
        const float v =
            HalfToFloat(ref[static_cast<std::size_t>(rout[c]) * m + r]);
        ++expected;
        useful += std::isfinite(v) && v != 0.0F ? 1 : 0;
      }
    }
    // A few exact zeros can happen by rounding.
    if (ref.empty() || useful * 1000 < expected * 999) {
      std::printf(
          "register buckets q%d: reference outputs not usable (%zu of %zu)\n",
          qtype, useful, expected);
      ++bad;
    }
    for (int form = 0; form <= (HasRegAhead(qtype) ? 1 : 0); ++form) {
      const auto got = run(form, sc);
      std::size_t diff = got.empty() ? out_n : 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        diff += got[i] != ref[i] ? 1 : 0;
      }
      bad += diff != 0 ? 1 : 0;
      std::printf(
          "register buckets q%d m=%zu k=%zu%s%s: %s (%zu of %zu outputs "
          "differ, %zu finite and not zero)\n",
          qtype, m, k, form == 1 ? " loaded ahead" : "",
          sc != nullptr ? " scaled" : "", diff == 0 ? "same" : "DIFFER", diff,
          out_n, useful);
    }
  }
  for (void* p : held)
    (void)hipFree(p);
  return bad;
}

int RunRegBuckets() {
  int fails = 0;
  std::uint32_t seed = 90210;
  // k 256 has no superblock to load ahead, 512 none after the second, 768
  // an odd number.
  for (int qtype : {12, 13, 14, 23}) {
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{2048, 512},
                              std::pair<std::size_t, std::size_t>{256, 256},
                              std::pair<std::size_t, std::size_t>{2560, 768},
                              std::pair<std::size_t, std::size_t>{512, 2048}}) {
      fails += RegIdentity(qtype, shape.first, shape.second, seed += 977);
    }
  }
  return fails;
}

/// Microseconds per launch (median of 9 timed rounds of 5 after a warm-up)
/// of a callable that queues one launch on the null stream.
template<typename F>
double TimeUs(F launch) {
  hipEvent_t a, b;
  CheckHip(hipEventCreate(&a), "event");
  CheckHip(hipEventCreate(&b), "event");
  launch();
  CheckHip(hipDeviceSynchronize(), "warm");
  std::vector<double> v;
  for (int r = 0; r < 9; ++r) {
    CheckHip(hipEventRecord(a, nullptr), "record");
    for (int i = 0; i < 5; ++i)
      launch();
    CheckHip(hipEventRecord(b, nullptr), "record");
    CheckHip(hipEventSynchronize(b), "sync");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, a, b), "elapsed");
    v.push_back(ms * 1000.0 / 5.0);
  }
  std::sort(v.begin(), v.end());
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return v[v.size() / 2];
}

constexpr int kPairTypes[] = {
    kKqPacked16 | 18, kKqPacked16 | 21, kKqPacked16 | 23, 12, 13, 14};

struct PairCase {
  static constexpr std::size_t m = 512, k = 2048;
  static constexpr int tile = 128;
  int type;
  std::uint32_t ntiles;
  std::size_t elements;
  std::uint8_t *gate, *up;
  std::int32_t *tiles, *bounds, *in, *out;
  __half *x, *y, *scratch;
  std::vector<void*> buffers;

  template<class T>
  T* Upload(const std::vector<T>& data) {
    void* ptr = nullptr;
    const auto bytes = data.size() * sizeof(T);
    CheckHip(hipMalloc(&ptr, bytes), "pair malloc");
    buffers.push_back(ptr);
    CheckHip(hipMemcpy(ptr, data.data(), bytes, hipMemcpyHostToDevice),
             "pair upload");
    return static_cast<T*>(ptr);
  }

  PairCase(int id, const std::vector<int>& counts) : type(id) {
    namespace q = superroc::quant;
    std::uint32_t seed = 4242;
    std::vector<std::int32_t> map, offsets{0}, src, dst;
    for (std::size_t e = 0; e < counts.size(); ++e) {
      for (int r = 0; r < counts[e]; r += tile)
        map.push_back(static_cast<int>(e) | ((r / tile) << 16));
      offsets.push_back(offsets.back() + counts[e]);
    }
    for (int r = 0; r < offsets.back(); ++r) {
      src.push_back(r % 2048);
      dst.push_back(r);
    }
    tiles = Upload(map);
    ntiles = static_cast<std::uint32_t>(map.size());
    bounds = Upload(offsets);
    in = Upload(src);
    out = Upload(dst);
    elements = dst.size() * m;
    y = reinterpret_cast<__half*>(Upload(std::vector<std::uint16_t>(elements)));
    scratch =
        reinterpret_cast<__half*>(Upload(std::vector<std::uint16_t>(elements)));
    std::vector<std::uint16_t> input(std::min<std::size_t>(2048, src.size()) *
                                     k);
    for (auto& h : input)
      h = HalfBits((static_cast<int>(NextRandom(&seed) % 1024) - 512) /
                   2048.0F);
    x = reinterpret_cast<__half*>(Upload(input));

    const std::size_t rows = counts.size() * m;
    const auto weights = [&] {
      if (!(type & kKqPacked16))
        return Upload(MakeWeights(type, rows, k, NextRandom(&seed)));
      const auto source =
          static_cast<superroc::core::GgmlType>(type & ~kKqPacked16);
      const auto stride = q::Packed16RowBytes(k);
      const auto block = q::EncodedSizeBytes(source, 256);
      std::vector<std::uint8_t> raw(q::EncodedSizeBytes(source, k));
      std::vector<std::uint8_t> packed(rows * stride);
      for (std::size_t r = 0; r < rows; ++r) {
        for (auto& b : raw)
          b = static_cast<std::uint8_t>(NextRandom(&seed));
        for (std::size_t off = 0; off < raw.size(); off += block) {
          const auto scale =
              HalfBits((1 + NextRandom(&seed) % 2048) / 524288.0F);
          std::memcpy(raw.data() + off, &scale, sizeof(scale));
        }
        q::Packed16FromRow(source, raw.data(), packed.data() + r * stride, k);
      }
      return Upload(packed);
    };
    gate = weights();
    up = weights();
  }

  ~PairCase() {
    for (void* ptr : buffers)
      (void)hipFree(ptr);
  }
  PairCase(const PairCase&) = delete;
  PairCase& operator=(const PairCase&) = delete;

  void Launch() const {
    if (superroc_kq_routed_pair_f16(type, gate, up, x, tiles, ntiles, bounds,
                                    in, out, y, m, k, nullptr, scratch,
                                    elements / m))
      throw std::runtime_error("pair launch failed");
    CheckHip(hipGetLastError(), "pair launch");
  }
};

int RunPairAccuracy() {
  int fails = 0;
  for (int type : kPairTypes) {
    const std::vector<int> counts{1, 17, 64, 128, 300};
    PairCase c(type, counts);
    const auto run = [&](int sb) {
      superroc_kq_superblock(sb);
      std::vector<std::uint16_t> result(c.elements);
      const auto bytes = result.size() * sizeof(result[0]);
      CheckHip(hipMemset(c.y, sb ? 0xff : 0x7f, bytes), "pair fill");
      c.Launch();
      CheckHip(hipMemcpy(result.data(), c.y, bytes, hipMemcpyDeviceToHost),
               "pair output");
      return result;
    };
    const auto present = run(0);
    const auto next = run(1);
    std::size_t start = 0;
    for (int rows : counts) {
      const std::size_t end = start + rows * c.m;
      double delta = 0, norm = 0;
      for (std::size_t i = start; i < end; ++i) {
        const double ref = HalfToFloat(present[i]);
        const double err = HalfToFloat(next[i]) - ref;
        delta += err * err;
        norm += ref * ref;
      }
      const double l2 = std::sqrt(norm > 0 ? delta / norm : delta);
      const bool ok = std::isfinite(l2) && l2 <= 1e-3;
      std::printf("PAIR_L2 %d rows=%d relative_l2=%.9g %s\n", type, rows, l2,
                  ok ? "ok" : "FAIL");
      if (!ok)
        ++fails;
      start = end;
    }
  }
  superroc_kq_superblock(1);
  return fails;
}

/// K1 performance table: routed launches over 256 experts, 2048 tokens
/// routed to 8 experts each (16384 rows, 64 per expert, one 128 tile per
/// expert), at the two m x k shapes. Weight GB/s counts every expert's
/// weight bytes once; rows/s counts the 16384 output rows.
int BenchK1Table() {
  superroc_kq_reference_layout(0);
  superroc_kq_skip_dead(1);
  superroc_kq_superblock(1);
  superroc_kq_fetch_mode(3);
  std::printf("K1BENCH type m k experts rows us weightGB GBps rowsps\n");
  std::uint32_t seed = 4242;
  int bad = 0;
  for (const QInfo& info : kQInfos) {
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{512, 2048},
                              std::pair<std::size_t, std::size_t>{2048, 512}}) {
      const std::size_t m = shape.first, k = shape.second;
      const int experts = 256;
      const int per_expert = 64;
      const int total = experts * per_expert;  // 2048 tokens x 8
      std::vector<std::int32_t> bounds(experts + 1, 0);
      for (int e = 0; e < experts; ++e)
        bounds[e + 1] = bounds[e] + per_expert;
      std::vector<std::int32_t> rin(total), rout(total), tiles;
      for (int c = 0; c < total; ++c) {
        rin[c] = c % 2048;
        rout[c] = c;
      }
      for (int e = 0; e < experts; ++e)
        tiles.push_back(e);
      const auto w = MakeWeights(
          info.qtype, static_cast<std::size_t>(experts) * m, k, seed += 31);
      std::vector<std::uint16_t> x(static_cast<std::size_t>(2048) * k,
                                   HalfBits(0.25F));
      void *dw, *dx, *dout, *dt, *db, *din, *dro;
      CheckHip(hipMalloc(&dw, w.size()), "malloc w");
      CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
      CheckHip(hipMalloc(&dout, static_cast<std::size_t>(total) * m * 2),
               "malloc o");
      CheckHip(hipMalloc(&dt, tiles.size() * 4), "malloc t");
      CheckHip(hipMalloc(&db, bounds.size() * 4), "malloc b");
      CheckHip(hipMalloc(&din, rin.size() * 4), "malloc in");
      CheckHip(hipMalloc(&dro, rout.size() * 4), "malloc ro");
      CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
      CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice),
               "x");
      CheckHip(
          hipMemcpy(dt, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice),
          "t");
      CheckHip(hipMemcpy(db, bounds.data(), bounds.size() * 4,
                         hipMemcpyHostToDevice),
               "b");
      CheckHip(
          hipMemcpy(din, rin.data(), rin.size() * 4, hipMemcpyHostToDevice),
          "in");
      CheckHip(
          hipMemcpy(dro, rout.data(), rout.size() * 4, hipMemcpyHostToDevice),
          "ro");
      int rc =
          superroc_kq_routed_f16(info.qtype, dw, static_cast<const __half*>(dx),
                                 static_cast<const std::int32_t*>(dt),
                                 static_cast<std::uint32_t>(tiles.size()), 128,
                                 static_cast<const std::int32_t*>(db),
                                 static_cast<const std::int32_t*>(din),
                                 static_cast<const std::int32_t*>(dro),
                                 static_cast<__half*>(dout), m, k, nullptr);
      if (rc != 0) {
        std::printf("K1BENCH q%d %s m=%zu k=%zu: REFUSED\n", info.qtype,
                    info.name, m, k);
        ++bad;
      } else {
        const auto run = [&] {
          superroc_kq_routed_f16(info.qtype, dw, static_cast<const __half*>(dx),
                                 static_cast<const std::int32_t*>(dt),
                                 static_cast<std::uint32_t>(tiles.size()), 128,
                                 static_cast<const std::int32_t*>(db),
                                 static_cast<const std::int32_t*>(din),
                                 static_cast<const std::int32_t*>(dro),
                                 static_cast<__half*>(dout), m, k, nullptr);
        };
        const double us = TimeUs(run);
        const double weight_gb = static_cast<double>(w.size()) / 1e9;
        const double gbps = weight_gb / (us / 1e6);
        const double rowsps = total / (us / 1e6);
        std::printf(
            "K1BENCH q%d %s m=%zu k=%zu experts=%d rows=%d us=%.1f "
            "weightGB=%.3f GBps=%.2f rowsps=%.0f\n",
            info.qtype, info.name, m, k, experts, total, us, weight_gb, gbps,
            rowsps);
      }
      for (void* p : {dw, dx, dout, dt, db, din, dro})
        (void)hipFree(p);
    }
  }
  return bad;
}

/// bench reg [ROUNDS]: 64-row tiles on the tile kernel, the register kernel
/// and, for Q5_K and IQ4_XS, the register kernel that loads ahead. Experts as
/// a prompt of 512 or 1024 tokens routes them: 256 experts, eight per token,
/// shares (e + 1)^-0.8, those of at most 64 rows. Then narrow steps on the
/// same weights: 8 to 64 experts with one row each, other experts at every
/// launch. Down (2048 x 512) and gate/up (512 x 2048) shapes. The forms run
/// in mirrored order; the first round is not used. Median us per launch, and
/// the weight bytes read per second.
int BenchReg(int rounds) {
  const int experts = 256;
  superroc_kq_reference_layout(0);
  std::uint32_t seed = 4711;
  for (int qtype : {13, 23, 14, 12}) {
    const int forms = HasRegAhead(qtype) ? 3 : 2;
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{2048, 512},
                              std::pair<std::size_t, std::size_t>{512, 2048}}) {
      const std::size_t m = shape.first, k = shape.second;
      const auto w =
          MakeWeights(qtype, static_cast<std::size_t>(experts) * m, k, seed);
      void* dw = nullptr;
      CheckHip(hipMalloc(&dw, w.size()), "malloc w");
      CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
      for (int tokens : {512, 1024, 1, 2, 4, 8}) {
        const bool narrow = tokens <= 8;
        double wsum = 0.0;
        const auto share = [](int e) {
          return std::pow(static_cast<double>(e + 1), -0.8);
        };
        for (int e = 0; e < experts; ++e) {
          wsum += share(e);
        }
        std::vector<std::int32_t> bounds(experts + 1, 0), tiles;
        int rows = 0;
        for (int e = 0; e < experts; ++e) {
          const int c = narrow ? 1
                               : std::max(1, static_cast<int>(8.0 * tokens *
                                                              share(e) / wsum));
          bounds[e + 1] = bounds[e] + c;
          if (c <= 64) {
            tiles.push_back(e);
            rows += c;
          }
        }
        const int total = bounds[experts];
        const int per_launch =
            narrow ? 8 * tokens : static_cast<int>(tiles.size());
        std::vector<std::int32_t> rin(total), rout(total);
        for (int c = 0; c < total; ++c) {
          rin[c] = static_cast<std::int32_t>(NextRandom(&seed) % total);
          rout[c] = c;
        }
        const std::vector<std::uint16_t> x(static_cast<std::size_t>(total) * k,
                                           HalfBits(0.25F));
        void *dx, *dout, *dt, *db, *di, *dro;
        const auto put = [](void** d, const void* h, std::size_t n) {
          CheckHip(hipMalloc(d, n), "malloc");
          CheckHip(hipMemcpy(*d, h, n, hipMemcpyHostToDevice), "copy");
        };
        put(&dx, x.data(), x.size() * 2);
        put(&dt, tiles.data(), tiles.size() * 4);
        put(&db, bounds.data(), bounds.size() * 4);
        put(&di, rin.data(), rin.size() * 4);
        put(&dro, rout.data(), rout.size() * 4);
        CheckHip(hipMalloc(&dout, static_cast<std::size_t>(total) * m * 2),
                 "o");
        int at = 0;
        std::vector<double> us[3];
        const auto time_form = [&](int f) {
          superroc_kq_reg_ahead(f == 2 ? 1 : 0);
          const auto launch =
              f == 0 ? superroc_kq_routed_f16 : superroc_kq_routed_reg_f16;
          const double t = TimeUs([&] {
            if (at + per_launch > static_cast<int>(tiles.size())) {
              at = 0;
            }
            launch(qtype, dw, static_cast<const __half*>(dx),
                   static_cast<const std::int32_t*>(dt) + at,
                   static_cast<std::uint32_t>(per_launch), 64U,
                   static_cast<const std::int32_t*>(db),
                   static_cast<const std::int32_t*>(di),
                   static_cast<const std::int32_t*>(dro),
                   static_cast<__half*>(dout), m, k, nullptr);
            at += per_launch;
          });
          superroc_kq_reg_ahead(-1);
          return t;
        };
        for (int r = 0; r <= rounds; ++r) {
          for (int i = 0; i < forms; ++i) {
            const int f = r % 2 == 0 ? i : forms - 1 - i;
            const double t = time_form(f);
            if (r > 0) {
              us[f].push_back(t);
            }
          }
        }
        const double bytes = static_cast<double>(per_launch) *
                             static_cast<double>(m * QRowBytes(qtype, k));
        std::printf("REG %s %zux%zu tokens %4d experts %3d rows %4d:",
                    FindQ(qtype)->name, m, k, tokens, per_launch,
                    narrow ? per_launch : rows);
        const char* names[3] = {"tile", "reg", "ahead"};
        for (int f = 0; f < forms; ++f) {
          std::sort(us[f].begin(), us[f].end());
          const double t = us[f][us[f].size() / 2];
          std::printf(" | %s %6.1f us (%.1f-%.1f) %5.1f GB/s", names[f], t,
                      us[f].front(), us[f].back(), bytes / t / 1e3);
        }
        std::printf("\n");
        std::fflush(stdout);
        for (void* p : {dx, dout, dt, db, di, dro}) {
          (void)hipFree(p);
        }
      }
      (void)hipFree(dw);
    }
  }
  return 0;
}

/// The expert shapes (rows x width) and types stock files hold.
struct StepShape {
  int qtype;
  std::size_t m, k;
};
constexpr StepShape kStepShapes[] = {
    {12, 512, 2048},  {12, 2048, 512}, {12, 1536, 2048}, {12, 2048, 1536},
    {13, 512, 2048},  {13, 2048, 512}, {13, 1536, 2048}, {13, 2048, 1536},
    {13, 2304, 2304}, {14, 2048, 512}, {14, 2048, 1536}, {23, 512, 2048},
    {39, 4096, 768},  {39, 768, 4096}, {40, 2304, 2304}, {40, 2304, 1152},
    {8, 2304, 1152}};

/// bench pair [ROUNDS]: equal routing, 2048 tokens with eight experts each.
int BenchPair(int rounds) {
  superroc_kq_reference_layout(0);
  superroc_kq_skip_dead(1);
  superroc_kq_fetch_mode(3);
  for (int type : kPairTypes) {
    PairCase c(type, std::vector<int>(256, 64));
    std::vector<double> ms[2];
    for (int r = 0; r <= rounds; ++r) {
      for (int i = 0; i < 2; ++i) {
        const int form = (i + r) % 2;
        superroc_kq_superblock(form);
        const double us = TimeUs([&] { c.Launch(); });
        if (r > 0)
          ms[form].push_back(us / 1000.0);
      }
    }
    for (auto& samples : ms)
      std::sort(samples.begin(), samples.end());
    const int mid = rounds / 2;
    std::printf("PAIR %d present_ms=%.6f singles_product_ms=%.6f\n", type,
                ms[0][mid], ms[1][mid]);
    std::fflush(stdout);
  }
  superroc_kq_superblock(1);
  return 0;
}

/// bench step [ROUNDS]: a step of `n` experts with `rows` rows each on the
/// stock experts' kernel forms. "padded" is the 64-row tile kernel with every
/// list padded to whole tiles, the other forms take the exact lists. Other
/// experts at every launch; the forms run in mirrored order and the first
/// round is not used. Median us per launch.
int BenchStep(int rounds) {
  superroc_kq_reference_layout(0);
  std::uint32_t seed = 90210;
  for (const StepShape& shape : kStepShapes) {
    const std::size_t m = shape.m, k = shape.k;
    const std::size_t bytes = m * QRowBytes(shape.qtype, k);
    // Weights well past the last-level cache.
    const int experts =
        std::clamp(static_cast<int>((128UL << 20) / bytes) & ~31, 64, 256);
    const auto w = MakeWeights(shape.qtype,
                               static_cast<std::size_t>(experts) * m, k, seed);
    void* dw = nullptr;
    CheckHip(hipMalloc(&dw, w.size()), "malloc w");
    CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
    constexpr int kInRows = 512;
    const std::vector<std::uint16_t> x(static_cast<std::size_t>(kInRows) * k,
                                       HalfBits(0.25F));
    const auto put = [](void** d, const void* h, std::size_t n) {
      CheckHip(hipMalloc(d, n), "malloc");
      CheckHip(hipMemcpy(*d, h, n, hipMemcpyHostToDevice), "copy");
    };
    void* dx = nullptr;
    put(&dx, x.data(), x.size() * 2);
    for (int rows : {1, 2, 4, 8, 16, 32, 64}) {
      std::vector<std::int32_t> tiles(experts), exact(experts + 1),
          padded(experts + 1), in_e, out_e, in_p, out_p;
      for (int e = 0; e < experts; ++e) {
        tiles[e] = e;
        exact[e + 1] = (e + 1) * rows;
        padded[e + 1] = (e + 1) * 64;
        for (int r = 0; r < 64; ++r) {
          const bool live = r < rows;
          const auto src =
              static_cast<std::int32_t>(NextRandom(&seed) % kInRows);
          in_p.push_back(live ? src : -1);
          out_p.push_back(live ? e * rows + r : -1);
          if (live) {
            in_e.push_back(src);
            out_e.push_back(e * rows + r);
          }
        }
      }
      void *dt, *de, *dp, *die, *doe, *dip, *dop, *dout;
      put(&dt, tiles.data(), tiles.size() * 4);
      put(&de, exact.data(), exact.size() * 4);
      put(&dp, padded.data(), padded.size() * 4);
      put(&die, in_e.data(), in_e.size() * 4);
      put(&doe, out_e.data(), out_e.size() * 4);
      put(&dip, in_p.data(), in_p.size() * 4);
      put(&dop, out_p.data(), out_p.size() * 4);
      CheckHip(
          hipMalloc(&dout, static_cast<std::size_t>(experts) * rows * m * 2),
          "out");
      const auto i32 = [](void* p) {
        return static_cast<const std::int32_t*>(p);
      };
      for (int n : {8, 32}) {
        int at = 0;
        const auto next = [&] {
          at = at + 2 * n > experts ? 0 : at + n;
          return i32(dt) + at;
        };
        const auto time_form = [&](int f) {
          superroc_kq_force_form(f);
          const double t = TimeUs([&] {
            if (f < 0) {
              superroc_kq_routed_f16(
                  shape.qtype, dw, static_cast<const __half*>(dx), next(),
                  static_cast<std::uint32_t>(n), 64U, i32(dp), i32(dip),
                  i32(dop), static_cast<__half*>(dout), m, k, nullptr);
            } else {
              superroc_kq_routed_step_f16(
                  shape.qtype, dw, static_cast<const __half*>(dx), next(),
                  static_cast<std::uint32_t>(n),
                  static_cast<std::uint32_t>(rows), i32(de), i32(die), i32(doe),
                  static_cast<__half*>(dout), m, k, nullptr, nullptr);
            }
          });
          superroc_kq_force_form(-1);
          return t;
        };
        std::vector<int> forms = {-1, 0, 1};
        if (rows <= 32) {
          forms.push_back(2);
        }
        if (rows <= 16) {
          forms.push_back(3);
        }
        std::vector<std::vector<double>> us(forms.size());
        for (int r = 0; r <= rounds; ++r) {
          for (std::size_t i = 0; i < forms.size(); ++i) {
            const std::size_t f = r % 2 == 0 ? i : forms.size() - 1 - i;
            const double t = time_form(forms[f]);
            if (r > 0) {
              us[f].push_back(t);
            }
          }
        }
        const int pick = superroc_kq_routed_form(
            shape.qtype, static_cast<std::uint32_t>(rows), m, k);
        std::printf("STEP %s %zux%zu experts %2d rows %2d pick %d:",
                    FindQ(shape.qtype)->name, m, k, n, rows, pick);
        const char* names[] = {"padded", "tile64", "reg64", "reg32", "tile16"};
        for (std::size_t f = 0; f < forms.size(); ++f) {
          std::sort(us[f].begin(), us[f].end());
          std::printf(" | %s %6.1f (%.1f-%.1f)", names[f],
                      us[f][us[f].size() / 2], us[f].front(), us[f].back());
        }
        std::printf("\n");
        std::fflush(stdout);
      }
      for (void* p : {dt, de, dp, die, doe, dip, dop, dout}) {
        (void)hipFree(p);
      }
    }
    (void)hipFree(dw);
    (void)hipFree(dx);
  }
  return 0;
}

/// The form each stock shape runs on at the measured rows per expert.
int FormChoiceCases() {
  struct Pick {
    int qtype;
    std::size_t m, k;
    int small, full;  ///< experts of 1 to 32 rows, of more
  };
  const Pick picks[] = {
      {12, 512, 2048, 1, 1},  {12, 2048, 512, 1, 1},  {12, 1536, 2048, 1, 1},
      {12, 2048, 1536, 1, 1}, {13, 512, 2048, 1, 1},  {13, 2048, 512, 1, 1},
      {13, 2304, 2304, 1, 1}, {14, 2048, 512, 1, 1},  {14, 2048, 1536, 1, 1},
      {23, 512, 2048, 1, 1},  {23, 2048, 512, 0, 0},  {39, 4096, 768, 2, 0},
      {39, 768, 4096, 1, 1},  {40, 2304, 2304, 1, 1}, {40, 2304, 1152, 1, 0},
      {8, 2304, 1152, 0, 0},  {2, 2048, 512, 0, 0}};
  int bad = 0;
  for (const Pick& p : picks) {
    for (std::uint32_t rows : {1U, 2U, 8U, 16U, 32U, 33U, 64U, 1024U}) {
      const int want = rows <= 32 ? p.small : p.full;
      const int got = superroc_kq_routed_form(p.qtype, rows, p.m, p.k);
      if (got != want) {
        std::fprintf(stderr, "form pick q%d %zux%zu rows %u: got %d want %d\n",
                     p.qtype, p.m, p.k, rows, got, want);
        ++bad;
      }
    }
  }
  std::printf("expert form picks: %s\n", bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}

/// The forms of superroc_kq_routed_step_f16 on exact lists against the
/// 64-row tile kernel on padded ones: the same bits in every output row, and
/// nothing written outside the listed rows, with and without output scales.
int RunStepForms() {
  int fails = FormChoiceCases();
  std::uint32_t seed = 60607;
  superroc_kq_reference_layout(0);
  constexpr int kExperts = 24;
  const auto i32 = [](void* p) { return static_cast<const std::int32_t*>(p); };
  const auto put = [](void** d, const void* h, std::size_t n) {
    CheckHip(hipMalloc(d, n), "malloc");
    CheckHip(hipMemcpy(*d, h, n, hipMemcpyHostToDevice), "copy");
  };
  std::vector<StepShape> shapes(std::begin(kStepShapes), std::end(kStepShapes));
  // Rows that end inside a piece of 256 values: 4 * 256 + 64 and + 128.
  for (const int type : {39, 40}) {
    shapes.push_back({type, 2304, 1088});
    shapes.push_back({type, 2048, 1152});
  }
  for (const StepShape& shape : shapes) {
    const std::size_t m = shape.m, k = shape.k;
    const auto w = MakeWeights(shape.qtype,
                               static_cast<std::size_t>(kExperts) * m, k, seed);
    void* dw = nullptr;
    put(&dw, w.data(), w.size());
    std::size_t outputs = 0;
    std::size_t differ = 0;
    for (std::uint32_t cap : {1U, 3U, 16U, 17U, 32U, 33U, 64U, 150U}) {
      // Bucket sizes 0 to cap, one expert at the cap.
      std::vector<std::uint32_t> counts(kExperts);
      std::uint32_t total = 0;
      for (auto& c : counts) {
        c = NextRandom(&seed) % (cap + 1);
      }
      counts[NextRandom(&seed) % kExperts] = cap;
      for (std::uint32_t c : counts) {
        total += c;
      }
      std::vector<std::int32_t> tiles, exact(1, 0), padded(1, 0), in_e, out_e,
          in_p, out_p;
      std::uint32_t slot = 0;
      for (int e = 0; e < kExperts; ++e) {
        const std::uint32_t n_tiles = (counts[e] + 63) / 64;
        for (std::uint32_t r = 0; r < n_tiles * 64; ++r) {
          if (r % 64 == 0) {
            tiles.push_back(static_cast<std::int32_t>(
                static_cast<std::uint32_t>(e) | ((r / 64) << 16)));
          }
          const bool live = r < counts[e];
          // The first routed row is the last one of the input.
          const std::uint32_t pick = NextRandom(&seed) % 40;
          const auto src =
              static_cast<std::int32_t>(in_e.empty() && live ? 39 : pick);
          // Output rows in another order than the lists.
          const auto dst =
              static_cast<std::int32_t>(total - 1 - (live ? slot++ : 0));
          in_p.push_back(live ? src : -1);
          out_p.push_back(live ? dst : -1);
          if (live) {
            in_e.push_back(src);
            out_e.push_back(dst);
          }
        }
        exact.push_back(static_cast<std::int32_t>(in_e.size()));
        padded.push_back(static_cast<std::int32_t>(in_p.size()));
      }
      std::vector<std::uint16_t> x(40 * k);
      for (auto& v : x) {
        v = HalfBits((static_cast<float>(NextRandom(&seed) % 2001) - 1000.0F) /
                     800.0F);
      }
      // The tile kernels get a buffer that ends at its last row, the register
      // kernels one with the 256 values they may read behind it, which are
      // not numbers here and must not reach an output.
      std::vector<std::uint16_t> x_room(x);
      x_room.resize(x.size() + 256, 0x7E00);
      std::vector<float> scales(kExperts);
      for (auto& v : scales) {
        v = 0.5F + static_cast<float>(NextRandom(&seed) % 1000) / 1000.0F;
      }
      // One row past the last output guards against stray writes.
      const std::size_t n_out = static_cast<std::size_t>(total + 1) * m;
      const std::vector<std::uint16_t> poison(n_out, 0x7A5A);
      void *dx, *dr, *ds, *dt, *de, *dp, *die, *doe, *dip, *dop, *dout;
      put(&dx, x.data(), x.size() * 2);
      put(&dr, x_room.data(), x_room.size() * 2);
      put(&ds, scales.data(), scales.size() * 4);
      put(&dt, tiles.data(), tiles.size() * 4);
      put(&de, exact.data(), exact.size() * 4);
      put(&dp, padded.data(), padded.size() * 4);
      put(&die, in_e.data(), in_e.size() * 4);
      put(&doe, out_e.data(), out_e.size() * 4);
      put(&dip, in_p.data(), in_p.size() * 4);
      put(&dop, out_p.data(), out_p.size() * 4);
      put(&dout, poison.data(), n_out * 2);
      const auto n_tiles = static_cast<std::uint32_t>(tiles.size());
      for (const bool scaled : {false, true}) {
        const float* es = scaled ? static_cast<const float*>(ds) : nullptr;
        std::vector<std::uint16_t> want(n_out), got(n_out);
        const auto run = [&](int form, std::vector<std::uint16_t>* out) {
          CheckHip(
              hipMemcpy(dout, poison.data(), n_out * 2, hipMemcpyHostToDevice),
              "poison");
          int rc = 0;
          if (form < -1) {
            rc = superroc_kq_routed_scaled_f16(
                shape.qtype, dw, static_cast<const __half*>(dx), i32(dt),
                n_tiles, 64U, i32(dp), i32(dip), i32(dop),
                static_cast<__half*>(dout), m, k, es, nullptr);
          } else {
            superroc_kq_force_form(form);
            const bool tile = form == 0 || form == 3;
            rc = superroc_kq_routed_step_f16(
                shape.qtype, dw, static_cast<const __half*>(tile ? dx : dr),
                i32(dt), n_tiles, cap, i32(de), i32(die), i32(doe),
                static_cast<__half*>(dout), m, k, es, nullptr);
            superroc_kq_force_form(-1);
          }
          CheckHip(hipDeviceSynchronize(), "sync");
          CheckHip(
              hipMemcpy(out->data(), dout, n_out * 2, hipMemcpyDeviceToHost),
              "back");
          return rc;
        };
        fails += run(-2, &want);
        std::size_t zero = 0, bad_value = 0;
        for (std::size_t i = 0; i < n_out - m; ++i) {
          zero += (want[i] & 0x7FFF) == 0;
          bad_value += (want[i] & 0x7C00) == 0x7C00 || want[i] == 0x7A5A;
        }
        if (total != 0 && (zero * 2 > n_out - m || bad_value * 20 > n_out)) {
          std::fprintf(stderr, "step forms q%d: the reference has no values\n",
                       shape.qtype);
          ++fails;
        }
        for (int form = -1; form <= 3; ++form) {
          fails += run(form, &got);
          for (std::size_t i = 0; i < n_out; ++i) {
            differ += got[i] != want[i];
          }
          outputs += n_out;
        }
      }
      for (void* p : {dx, dr, ds, dt, de, dp, die, doe, dip, dop, dout}) {
        (void)hipFree(p);
      }
    }
    std::printf("step forms %s %zux%zu: %zu of %zu outputs differ\n",
                FindQ(shape.qtype)->name, m, k, differ, outputs);
    fails += differ != 0;
    (void)hipFree(dw);
  }
  return fails;
}

/// bench: per-launch time of the dense kernel on Qwen4's K-quant dense
/// shapes and of the routed down kernel on a skewed routing, for the first
/// layout and every tile of the default one. Ranking only.
/// `bench N1,N2,... [ROUNDS]` times the dense shapes at those token counts
/// with ROUNDS timed rounds per tile (every value printed) instead of the
/// default 960 and 4096 with one round each; the first-layout leg is then
/// skipped, the automatic choice is timed once.
int Bench(int argc, char** argv) {
  struct Shape {
    const char* name;
    std::size_t m, k;
  };
  const Shape shapes[] = {
      {"qkv_gate", 12288, 2048},        {"attn_q", 8192, 2048},
      {"ssm_out/attn_out", 2048, 4096}, {"attn_k/v", 512, 2048},
      {"shexp_gate/up", 512, 2048},     {"shexp_down", 2048, 512}};
  if (argc == 2 || (argc > 2 && std::strcmp(argv[2], "table") == 0)) {
    return BenchK1Table();
  }
  if (std::strcmp(argv[2], "reg") == 0) {
    return BenchReg(argc > 3 ? std::max(1, std::atoi(argv[3])) : 4);
  }
  if (std::strcmp(argv[2], "pair") == 0) {
    return BenchPair(argc > 3 ? std::max(1, std::atoi(argv[3])) : 4);
  }
  if (std::strcmp(argv[2], "step") == 0) {
    return BenchStep(argc > 3 ? std::max(1, std::atoi(argv[3])) : 4);
  }
  std::vector<std::size_t> toks = {960UL, 4096UL};
  int rounds = 1;
  bool sweep = false;
  if (argc > 2 && std::strcmp(argv[2], "old") != 0) {
    sweep = true;
    const char* p = argv[2];
    toks.clear();
    while (*p != '\0') {
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p || v <= 0) {
        std::fprintf(stderr, "bad token list %s\n", argv[2]);
        return 2;
      }
      toks.push_back(static_cast<std::size_t>(v));
      p = *end == ',' ? end + 1 : end;
    }
    if (argc > 3) {
      rounds = std::atoi(argv[3]);
    }
    if (rounds < 1 || rounds > 3) {
      std::fprintf(stderr, "rounds %d out of range\n", rounds);
      return 2;
    }
  }
  std::uint32_t seed = 777;
  for (int qtype : {12, 14}) {
    for (const Shape& sh : shapes) {
      for (std::size_t n : toks) {
        const auto w = MakeWeights(qtype, sh.m, sh.k, seed += 31);
        std::vector<std::uint16_t> x(n * sh.k, HalfBits(0.25F));
        void *dw, *dx, *dout;
        CheckHip(hipMalloc(&dw, w.size()), "malloc w");
        CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
        CheckHip(hipMalloc(&dout, n * sh.m * 4), "malloc out");
        CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
        CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice),
                 "x");
        const auto run = [&] {
          superroc_kq_dense_f16(qtype, dw, static_cast<const __half*>(dx),
                                static_cast<float*>(dout), n, sh.m, sh.k,
                                nullptr);
        };
        superroc_kq_reference_layout(1);
        superroc_kq_dense_tile(256);
        const double first = TimeUs(run);
        superroc_kq_reference_layout(0);
        double t[3][3] = {};
        const int tiles[3] = {64, 128, 256};
        for (int r = 0; r < rounds; ++r) {
          for (int i = 0; i < 3; ++i) {
            superroc_kq_dense_tile(tiles[i]);
            t[i][r] = TimeUs(run);
          }
        }
        superroc_kq_dense_tile(0);
        const double autot = TimeUs(run);
        superroc_kq_superblock(0);
        const double auto_stage = TimeUs(run);
        superroc_kq_superblock(1);
        superroc_kq_fetch_mode(1);
        const double auto_pd1 = TimeUs(run);
        superroc_kq_fetch_mode(2);
        const double auto_pd2 = TimeUs(run);
        superroc_kq_fetch_mode(3);
        if (sweep) {
          std::printf(
              "BENCH dense q%d %-16s m=%zu k=%zu n=%zu:"
              " t64 %.1f %.1f %.1f | t128 %.1f %.1f %.1f |"
              " t256 %.1f %.1f %.1f | auto %.1f us | one ahead %.1f two ahead"
              " %.1f | per-stage loop %.1f us\n",
              qtype, sh.name, sh.m, sh.k, n, t[0][0], t[0][1], t[0][2], t[1][0],
              t[1][1], t[1][2], t[2][0], t[2][1], t[2][2], autot, auto_pd1,
              auto_pd2, auto_stage);
        } else {
          std::printf(
              "BENCH dense q%d %-16s m=%zu k=%zu n=%zu: first256 %.1f us"
              " | new 64 %.1f 128 %.1f 256 %.1f | auto %.1f us"
              " | one ahead %.1f two ahead %.1f | per-stage loop %.1f us\n",
              qtype, sh.name, sh.m, sh.k, n, first, t[0][0], t[1][0], t[2][0],
              autot, auto_pd1, auto_pd2, auto_stage);
        }
        (void)hipFree(dw);
        (void)hipFree(dx);
        (void)hipFree(dout);
      }
    }
    // Routed down (m 2048, k 512) over 256 experts, eight per token, with a
    // skewed load: expert e gets a share proportional to 1 / (1 + e / 24)
    // (skew 0), or to (e + 1)^-0.8 (skew 1: about half the experts at 16
    // rows or fewer at 960 tokens, as a real prompt routes).
    for (int skew = 0; skew < 2; ++skew)
      for (std::size_t n : {960UL, 4096UL}) {
        const int experts = 256;
        const std::size_t m = 2048, k = 512;
        const auto share = [skew](int e) {
          return skew == 0 ? 1.0 / (1.0 + e / 24.0)
                           : std::pow(static_cast<double>(e + 1), -0.8);
        };
        double wsum = 0.0;
        for (int e = 0; e < experts; ++e)
          wsum += share(e);
        std::vector<std::int32_t> bounds(experts + 1, 0);
        for (int e = 0; e < experts; ++e) {
          const int c = static_cast<int>(8.0 * n * share(e) / wsum);
          bounds[e + 1] = bounds[e] + c;
        }
        const int total = bounds[experts];
        std::vector<std::int32_t> rin(total), rout(total), tiles;
        for (int c = 0; c < total; ++c) {
          rin[c] = static_cast<std::int32_t>(NextRandom(&seed) % total);
          rout[c] = c;
        }
        for (int e = 0; e < experts; ++e) {
          for (int j = 0; j * 128 < bounds[e + 1] - bounds[e]; ++j) {
            tiles.push_back(e | (j << 16));
          }
        }
        // Tile lists of the executor's SUPERROC_FN_KQ_DOWN_TILE modes: each
        // expert on the smallest listed size that holds its rows.
        const auto lists = [&](const std::vector<std::uint32_t>& sizes) {
          std::vector<std::vector<std::int32_t>> l(sizes.size());
          for (int e = 0; e < experts; ++e) {
            const int r = bounds[e + 1] - bounds[e];
            if (r == 0)
              continue;
            std::size_t pick = sizes.size() - 1;
            for (std::size_t s = 0; s < sizes.size(); ++s) {
              if (r <= static_cast<int>(sizes[s] & 0xFFFU)) {
                pick = s;
                break;
              }
            }
            for (int j = 0; j * static_cast<int>(sizes[pick] & 0xFFFU) < r;
                 ++j) {
              l[pick].push_back(e | (j << 16));
            }
          }
          return l;
        };
        const auto w = MakeWeights(qtype, experts * m, k, seed += 31);
        std::vector<std::uint16_t> x(static_cast<std::size_t>(total) * k,
                                     HalfBits(0.25F));
        void *dw, *dx, *dout, *dt, *db, *di, *dro;
        CheckHip(hipMalloc(&dw, w.size()), "malloc w");
        CheckHip(hipMalloc(&dx, x.size() * 2), "malloc x");
        CheckHip(hipMalloc(&dout, static_cast<std::size_t>(total) * m * 2),
                 "o");
        CheckHip(hipMalloc(&dt, tiles.size() * 4), "t");
        CheckHip(hipMalloc(&db, bounds.size() * 4), "b");
        CheckHip(hipMalloc(&di, rin.size() * 4), "i");
        CheckHip(hipMalloc(&dro, rout.size() * 4), "r");
        CheckHip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "w");
        CheckHip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice),
                 "x");
        CheckHip(hipMemcpy(dt, tiles.data(), tiles.size() * 4,
                           hipMemcpyHostToDevice),
                 "t");
        CheckHip(hipMemcpy(db, bounds.data(), bounds.size() * 4,
                           hipMemcpyHostToDevice),
                 "b");
        CheckHip(
            hipMemcpy(di, rin.data(), rin.size() * 4, hipMemcpyHostToDevice),
            "i");
        CheckHip(
            hipMemcpy(dro, rout.data(), rout.size() * 4, hipMemcpyHostToDevice),
            "r");
        const auto run = [&] {
          superroc_kq_routed_f16(qtype, dw, static_cast<const __half*>(dx),
                                 static_cast<const std::int32_t*>(dt),
                                 static_cast<std::uint32_t>(tiles.size()), 128,
                                 static_cast<const std::int32_t*>(db),
                                 static_cast<const std::int32_t*>(di),
                                 static_cast<const std::int32_t*>(dro),
                                 static_cast<__half*>(dout), m, k, nullptr);
        };
        superroc_kq_reference_layout(1);
        const double first = TimeUs(run);
        superroc_kq_reference_layout(0);
        superroc_kq_skip_dead(0);
        const double now = TimeUs(run);
        superroc_kq_skip_dead(1);
        superroc_kq_superblock(0);
        const double skip_stage = TimeUs(run);
        superroc_kq_superblock(1);
        superroc_kq_fetch_mode(1);
        const double skip_pd1 = TimeUs(run);
        superroc_kq_fetch_mode(2);
        const double skip_pd2 = TimeUs(run);
        superroc_kq_fetch_mode(3);
        const double skip = TimeUs(run);
        std::printf(
            "BENCH routed-down q%d skew%d n=%zu rows=%d tiles=%zu: first %.1f"
            " us | no-skip %.1f us | skip per-stage loop %.1f us | skip one"
            " ahead %.1f two ahead %.1f | skip %.1f us\n",
            qtype, skew, n, total, tiles.size(), first, now, skip_stage,
            skip_pd1, skip_pd2, skip);
        const std::vector<std::vector<std::uint32_t>> modes = {
            {64, 128},
            {0x1000U | 32U, 128},
            {0x1000U | 64U, 128},
            {0x1000U | 64U},
            {0x1000U | 32U, 0x1000U | 64U, 128}};
        for (const auto& sizes : modes) {
          const auto l = lists(sizes);
          std::vector<void*> dl(l.size(), nullptr);
          for (std::size_t i = 0; i < l.size(); ++i) {
            CheckHip(hipMalloc(&dl[i], l[i].size() * 4 + 4), "l");
            CheckHip(hipMemcpy(dl[i], l[i].data(), l[i].size() * 4,
                               hipMemcpyHostToDevice),
                     "l");
          }
          const auto run_l = [&] {
            for (std::size_t i = 0; i < l.size(); ++i) {
              // A size with bit 12 set runs on the register-weight kernel.
              const auto launch = (sizes[i] & 0x1000U) != 0
                                      ? superroc_kq_routed_reg_f16
                                      : superroc_kq_routed_f16;
              launch(qtype, dw, static_cast<const __half*>(dx),
                     static_cast<const std::int32_t*>(dl[i]),
                     static_cast<std::uint32_t>(l[i].size()), sizes[i] & 0xFFFU,
                     static_cast<const std::int32_t*>(db),
                     static_cast<const std::int32_t*>(di),
                     static_cast<const std::int32_t*>(dro),
                     static_cast<__half*>(dout), m, k, nullptr);
            }
          };
          const double t = TimeUs(run_l);
          std::printf("BENCH routed-down q%d skew%d n=%zu mode", qtype, skew,
                      n);
          for (std::size_t i = 0; i < sizes.size(); ++i)
            std::printf(" %s%u:%zu", (sizes[i] & 0x1000U) ? "reg" : "",
                        sizes[i] & 0xFFFU, l[i].size());
          std::printf(" : %.1f us\n", t);
          for (void* p : dl)
            (void)hipFree(p);
        }
        for (void* p : {dw, dx, dout, dt, db, di, dro})
          (void)hipFree(p);
      }
  }
  return 0;
}

/// The tile the rule picks at every measured point of the tile sweep (rows
/// are {m, k, n, tile for Q4_K, tile for Q6_K}) and at points around the
/// table: a launch shape the sweep did not list keeps the fill rule, and
/// the last band of a listed shape runs to every wider token count.
int TileChoiceCases() {
  struct Pick {
    std::size_t m, k, n;
    int q4, q6;
  };
  const Pick picks[] = {
      {12288, 2048, 256, 256, 256},  {12288, 2048, 512, 256, 128},
      {12288, 2048, 960, 256, 128},  {12288, 2048, 2048, 256, 128},
      {12288, 2048, 4096, 256, 128}, {8192, 2048, 256, 128, 128},
      {8192, 2048, 512, 256, 128},   {8192, 2048, 960, 256, 128},
      {8192, 2048, 2048, 256, 128},  {8192, 2048, 4096, 256, 128},
      {2048, 4096, 256, 256, 128},   {2048, 4096, 512, 256, 256},
      {2048, 4096, 960, 256, 128},   {2048, 4096, 2048, 256, 128},
      {2048, 4096, 4096, 128, 128},  {2048, 512, 256, 256, 64},
      {2048, 512, 512, 256, 256},    {2048, 512, 960, 64, 64},
      {2048, 512, 2048, 256, 128},   {2048, 512, 4096, 256, 128},
      {512, 2048, 256, 64, 64},      {512, 2048, 512, 64, 64},
      {512, 2048, 960, 64, 64},      {512, 2048, 2048, 256, 256},
      {512, 2048, 4096, 64, 128},    {512, 2048, 51200, 64, 128},
      {2560, 2048, 256, 64, 64},     {2560, 2048, 960, 128, 128},
  };
  superroc_kq_dense_tile(0);
  int bad = 0;
  for (const Pick& p : picks) {
    for (int q : {12, 14}) {
      const int want = q == 12 ? p.q4 : p.q6;
      const int got = superroc_kq_dense_tile_pick(q, p.n, p.m, p.k);
      if (got != want && bad++ < 8) {
        std::fprintf(stderr,
                     "tile pick q%d m=%zu k=%zu n=%zu: got %d want %d\n", q,
                     p.m, p.k, p.n, got, want);
      }
    }
  }
  std::printf("dense tile picks: %s (%zu rows, both qtypes)\n",
              bad ? "FAIL" : "ok", sizeof(picks) / sizeof(picks[0]));
  return bad ? 1 : 0;
}

int RunOriginal() {
  int fails = 0;
  std::uint32_t seed = 12345;
  for (int qtype : {12, 14}) {
    for (std::uint32_t tile : {16U, 48U, 64U, 128U}) {
      fails += RunCase(qtype, 2048, 512, tile, seed += 977);
    }
    fails += TileIdentity(qtype, seed += 977);
    // One superblock (k 256): no next-superblock fetch.
    fails += RunCase(qtype, 2048, 256, 64, seed += 977);
    fails += RunCase(qtype, 2048, 256, 128, seed += 977);
    fails += RunCase(qtype, 512, 2048, 64, seed += 977);
    fails += RunDense(qtype, 512, 2048, 77, seed += 977);
    fails += RunDense(qtype, 2048, 4096, 130, seed += 977);
    // Real dense shapes at prompt widths (bits against the first layout).
    fails += RunDense(qtype, 12288, 2048, 966, seed += 977, false);
    fails += RunDense(qtype, 2048, 4096, 4096, seed += 977, false);
    fails += RunDense(qtype, 512, 2048, 300, seed += 977, false);
    // The 256-token tile (512 x 2048 at 2048 tokens) on both quantizations.
    fails += RunDense(qtype, 512, 2048, 2048, seed += 977, false);
  }
  superroc_kq_reference_layout(0);
  fails += TileChoiceCases();
  if (superroc_kq_routed_supported(12, 32, 2048, 512) != 0 ||
      superroc_kq_routed_supported(12, 64, 2000, 512) != 0 ||
      superroc_kq_routed_supported(99, 64, 2048, 512) != 0) {
    std::fprintf(stderr, "supported() accepts a shape it does not serve\n");
    ++fails;
  }
  return fails;
}

/// Host decode vs ggml_dequant, supported() shapes, and the scaled
/// functions, for every served type.
int RunK1HostScaled() {
  int fails = 0;
  std::uint32_t seed = 777;
  for (const QInfo& info : kQInfos) {
    fails += RunHostDecode(info.qtype, seed += 977);
  }
  int sup_bad = 0;
  for (const QInfo& info : kQInfos) {
    for (std::size_t k : {512UL, 704UL, 768UL, 1152UL, 2048UL}) {
      const int want = QKLegal(info.qtype, k) ? 1 : 0;
      const int got = superroc_kq_routed_supported(info.qtype, 64, 2048, k);
      if (got != want) {
        if (sup_bad++ < 6) {
          std::fprintf(stderr, "supported q%d k=%zu: got %d want %d\n",
                       info.qtype, k, got, want);
        }
      }
    }
    if (superroc_kq_routed_supported(info.qtype, 32, 2048, 512) != 0 ||
        superroc_kq_routed_supported(info.qtype, 64, 2000, 512) != 0) {
      ++sup_bad;
    }
  }
  std::printf("supported k1 shapes: %s\n", sup_bad ? "FAIL" : "ok");
  fails += sup_bad ? 1 : 0;
  for (const QInfo& info : kQInfos) {
    fails += RunScaled(info.qtype, seed += 977);
  }
  return fails;
}

/// New types at the canonical routed shape: tile identity (every routed
/// tile, fetch mode and register tile) plus the hosted numeric check.
int RunK1GpuCanonical() {
  int fails = 0;
  std::uint32_t seed = 31337;
  for (const QInfo& info : kQInfos) {
    if (info.qtype == 12 || info.qtype == 14)
      continue;
    fails += TileIdentity(info.qtype, seed += 977);
    fails += RunCase(info.qtype, 2048, 512, 64, seed += 977);
  }
  return fails;
}

/// New types at the K1 shape list: one lean routed case (tile rotating
/// 16/48/64/128) and one dense case (n rotating 1/31/64/257/1024, host
/// checked for the smaller n) per legal shape.
int RunK1Shapes() {
  int fails = 0;
  std::uint32_t seed = 555;
  const std::pair<std::size_t, std::size_t> shapes[] = {
      {2048, 512},  {512, 2048}, {2816, 704}, {1408, 2816},
      {2304, 1152}, {768, 4096}, {4096, 768}};
  const std::uint32_t tiles[] = {16, 48, 64, 128};
  const std::size_t ns[] = {1, 31, 64, 257, 1024};
  for (const QInfo& info : kQInfos) {
    if (info.qtype == 12 || info.qtype == 14)
      continue;
    int si = 0;
    for (const auto& shape : shapes) {
      const std::size_t m = shape.first, k = shape.second;
      if (!QKLegal(info.qtype, k)) {
        std::printf("q%d %s m=%zu k=%zu: skip (k not served for this type)\n",
                    info.qtype, info.name, m, k);
        ++si;
        continue;
      }
      fails += RunCase(info.qtype, m, k, tiles[si % 4], seed += 977, true);
      const std::size_t n = ns[si % 5];
      fails += RunDense(info.qtype, m, k, n, seed += 977, n <= 64);
      ++si;
    }
  }
  return fails;
}

int RunPacked16() {
  using superroc::core::GgmlType;
  namespace q = superroc::quant;
  constexpr std::size_t m = 128;
  constexpr int max_rows = 512;
  std::uint32_t seed = 0x27ba91U;
  int fails = 0;
  superroc_kq_force_form(-1);
  if (qfn_mmq_init(0))
    throw std::runtime_error("vector initialization failed");
  for (auto type : {GgmlType::kIQ1_S, GgmlType::kIQ1_M, GgmlType::kIQ2_XXS,
                    GgmlType::kIQ2_XS, GgmlType::kIQ2_S, GgmlType::kIQ3_XXS,
                    GgmlType::kIQ3_S, GgmlType::kIQ4_XS, GgmlType::kQ3_K,
                    GgmlType::kQ2_0}) {
    for (int layout = 0; layout < (type == GgmlType::kIQ4_XS ? 2 : 1);
         ++layout) {
      const bool native = layout != 0;
      const auto id = static_cast<int>(type);
      const int packed_type = native ? id : kKqPacked16 | id;
      const std::size_t k = type == GgmlType::kQ2_0 ? 320 : 256;
      if (!superroc_kq_routed_supported(packed_type, 64, m, k)) {
        std::fprintf(stderr, "packed type %d rejected\n", id);
        ++fails;
        continue;
      }
      const auto row_bytes =
          native ? q::EncodedSizeBytes(type, k) : q::Packed16RowBytes(k);
      std::vector<std::uint8_t> packed(m * row_bytes);
      std::vector<float> weights(m * k);
      std::vector<std::uint8_t> raw(q::EncodedSizeBytes(type, k));
      for (std::size_t r = 0; r < m; ++r) {
        for (auto& b : raw)
          b = static_cast<std::uint8_t>(NextRandom(&seed));
        const auto block =
            q::EncodedSizeBytes(type, type == GgmlType::kQ2_0 ? 64 : 256);
        for (std::size_t off = 0; off < raw.size(); off += block) {
          auto* data = raw.data() + off;
          const auto scale =
              HalfBits((1 + NextRandom(&seed) % 2048) / 524288.0F);
          if (type == GgmlType::kIQ1_M) {
            for (int i = 0; i < 4; ++i) {
              auto& hi = data[offsetof(q::block_iq1_m, scales) + 2 * i + 1];
              hi = static_cast<std::uint8_t>((hi & 15) |
                                             (((scale >> (4 * i)) & 15) << 4));
            }
          } else {
            std::memcpy(
                data +
                    (type == GgmlType::kQ3_K ? offsetof(q::block_q3_K, d) : 0),
                &scale, sizeof(scale));
          }
        }
        if (!q::DequantizeRow(type, raw.data(), weights.data() + r * k, k))
          throw std::runtime_error("source dequantization failed");
        if (native)
          std::memcpy(packed.data() + r * row_bytes, raw.data(), row_bytes);
        else
          q::Packed16FromRow(type, raw.data(), packed.data() + r * row_bytes,
                             k);
      }
      for (auto& w : weights)
        w = HalfToFloat(HalfBits(w));
      std::vector<std::uint16_t> x(max_rows * k);
      std::vector<std::int32_t> rows(max_rows), tiles(max_rows / 64);
      std::vector<double> reference(max_rows * m);
      for (int t = 0; t < max_rows; ++t) {
        rows[t] = t;
        if (t % 64 == 0)
          tiles[t / 64] = (t / 64) << 16;
        // End with an identity matrix to check every weight individually.
        for (std::size_t j = 0; j < k; ++j) {
          const float value =
              t + k >= max_rows
                  ? static_cast<float>(t + k - max_rows == j)
                  : (static_cast<int>(NextRandom(&seed) % 257) - 128) / 512.0F;
          x[t * k + j] = HalfBits(value);
          if (value == 0)
            continue;
          for (std::size_t r = 0; r < m; ++r)
            reference[t * m + r] +=
                static_cast<double>(weights[r * k + j]) * value;
        }
      }
      const auto upload = [](const auto& host) {
        using T = typename std::decay_t<decltype(host)>::value_type;
        T* ptr = nullptr;
        const auto bytes = host.size() * sizeof(T);
        CheckHip(hipMalloc(reinterpret_cast<void**>(&ptr), bytes),
                 "packed malloc");
        CheckHip(hipMemcpy(ptr, host.data(), bytes, hipMemcpyHostToDevice),
                 "packed upload");
        return ptr;
      };
      auto* dw = upload(packed);
      // A different row permutation catches accidental reuse of gate weights.
      std::rotate(packed.begin(), packed.begin() + row_bytes, packed.end());
      auto* du = upload(packed);
      auto* dx = upload(x);
      std::vector<float> xf(x.size());
      std::transform(x.begin(), x.end(), xf.begin(),
                     [](auto h) { return HalfToFloat(h); });
      auto* dxf = upload(xf);
      auto* did = upload(std::vector<std::int32_t>(max_rows, 0));
      auto* dq =
          upload(std::vector<std::uint8_t>(qfn_mmq_q8_1_bytes(max_rows, k)));
      auto* dv = upload(std::vector<float>(max_rows * m));
      auto* dvu = upload(std::vector<float>(max_rows * m));
      auto* dr = upload(rows);
      auto* dt = upload(tiles);
      tiles.resize(max_rows / 128);
      tiles.push_back(-1);
      auto* dt_pair = upload(tiles);
      auto* db = upload(std::vector<std::int32_t>{0, max_rows});
      auto* dy = upload(std::vector<std::uint16_t>(max_rows * m));
      for (int n : {1, 2, 8, 64, max_rows}) {
        CheckHip(hipMemcpy(db + 1, &n, sizeof(n), hipMemcpyHostToDevice),
                 "packed bounds");
        const auto nt = static_cast<std::uint32_t>((n + 63) / 64);
        std::vector<std::uint16_t> y(n * m), first;
        double worst = 0;
        bool same = true, exact = true;
        for (int pass = 0; pass < 4; ++pass) {
          CheckHip(hipMemset(dy, 0xff, y.size() * sizeof(*dy)), "packed clear");
          const auto* input = reinterpret_cast<const __half*>(dx);
          auto* output = reinterpret_cast<__half*>(dy);
          const int rc =
              pass < 2
                  ? superroc_kq_routed_f16(packed_type, dw, input, dt, nt, 64,
                                           db, dr, dr, output, m, k, nullptr)
                  : superroc_kq_routed_step_f16(packed_type, dw, input, dt, nt,
                                                n, db, dr, dr, output, m, k,
                                                nullptr, nullptr);
          if (rc != 0)
            throw std::runtime_error("packed launch failed");
          CheckHip(hipMemcpy(y.data(), dy, y.size() * sizeof(*dy),
                             hipMemcpyDeviceToHost),
                   "packed result");
          if (pass == 0)
            first = y;
          same = same && y == first;
          for (int t = 0; t < n; ++t) {
            double err = 0, norm = 0;
            for (std::size_t r = 0; r < m; ++r) {
              const auto i = t * m + r;
              const double delta = HalfToFloat(y[i]) - reference[i];
              if (t + k >= max_rows && delta != 0)
                exact = false;
              err += delta * delta;
              norm += reference[i] * reference[i];
            }
            worst = std::max(worst,
                             OrInf(std::sqrt(err / (norm > 0 ? norm : 1.0))));
          }
        }
        const auto* input = reinterpret_cast<const __half*>(dx);
        auto* output = reinterpret_cast<__half*>(dy);
        const auto check = [](int rc) {
          if (rc)
            throw std::runtime_error("pair or vector launch failed");
        };
        const auto read_half = [&] {
          std::vector<std::uint16_t> values(n * m);
          CheckHip(hipMemcpy(values.data(), dy, values.size() * sizeof(*dy),
                             hipMemcpyDeviceToHost),
                   "pair result");
          return values;
        };
        check(superroc_kq_routed_f16(packed_type, du, input, dt, nt, 64, db, dr,
                                     dr, output, m, k, nullptr));
        const auto up = read_half();
        check(superroc_kq_routed_pair_f16(packed_type, dw, du, input, dt_pair,
                                          (n + 127) / 128 + (n == max_rows), db,
                                          dr, dr, output, m, k, nullptr,
                                          reinterpret_cast<__half*>(dv), n));
        const auto pair = read_half();
        check(superroc_kq_routed_step_f16(packed_type, du, input, dt, nt, n, db,
                                          dr, dr, output, m, k, nullptr,
                                          nullptr));
        const auto step_up = read_half();
        std::vector<float> gate_ref(n * m), up_ref(n * m), fused(n * m),
            pair_ref(n * m), pair_actual(n * m);
        const auto swiglu = [](float g, float u) {
          return g / (1 + std::exp(-g)) * u;
        };
        for (std::size_t i = 0; i < y.size(); ++i) {
          gate_ref[i] = HalfToFloat(y[i]);
          up_ref[i] = HalfToFloat(step_up[i]);
          fused[i] = swiglu(gate_ref[i], up_ref[i]);
          pair_ref[i] = HalfToFloat(
              HalfBits(swiglu(HalfToFloat(first[i]), HalfToFloat(up[i]))));
          pair_actual[i] = HalfToFloat(pair[i]);
        }
        const auto relative = [](const auto& actual, const auto& expected) {
          double err = 0, norm = 0;
          for (std::size_t i = 0; i < actual.size(); ++i) {
            const double delta = actual[i] - expected[i];
            err += delta * delta;
            norm += double(expected[i]) * expected[i];
          }
          return OrInf(std::sqrt(err / (norm > 0 ? norm : 1.0)));
        };
        const auto vector_error = [&](const float* result,
                                      const auto& expected) {
          std::vector<float> actual(n * m);
          CheckHip(
              hipMemcpy(actual.data(), result, actual.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "vector result");
          return relative(actual, expected);
        };
        const double pair_error = relative(pair_actual, pair_ref);
        check(qfn_mmq_moe_vec(packed_type, dw, dxf, did, dv, m, k, n, 1, 1,
                              nullptr));
        double vec = vector_error(dv, gate_ref);
        check(qfn_mmq_moe_vec(packed_type, dw, dxf, did, dv, m, k, n, 1, 1,
                              nullptr, du, dvu));
        vec = std::max(
            {vec, vector_error(dv, gate_ref), vector_error(dvu, up_ref)});
        check(qfn_mmq_moe_gated_vec(packed_type, dw, du, dxf, did, dv, m, k, n,
                                    1, 1, nullptr));
        vec = std::max(vec, vector_error(dv, fused));
        check(qfn_mmq_quantize_q8_1(dxf, dq, n, k, nullptr));
        check(qfn_mmq_moe_gated_vec_preq(packed_type, dw, du, dq, did, dv, m, k,
                                         n, 1, 1, nullptr));
        vec = std::max(vec, vector_error(dv, fused));
        const bool ok =
            same && exact && worst <= 1e-3 && pair_error <= 1e-3 && vec <= .02;
        std::printf("route type=%d rows=%d pair_l2=%.8g vector_l2=%.8g %s\n",
                    packed_type, n, pair_error, vec, ok ? "ok" : "FAIL");
        std::printf(
            "packed q%d rows=%d max_row_relative_l2=%.8g same_bits=%d "
            "identity=%d %s\n",
            id, n, worst, same, exact, ok ? "ok" : "FAIL");
        if (!ok)
          ++fails;
      }
      for (void* ptr : {static_cast<void*>(dt_pair), static_cast<void*>(du),
                        static_cast<void*>(dxf), static_cast<void*>(did),
                        static_cast<void*>(dq), static_cast<void*>(dv),
                        static_cast<void*>(dvu), static_cast<void*>(dw),
                        static_cast<void*>(dx), static_cast<void*>(dr),
                        static_cast<void*>(dt), static_cast<void*>(db),
                        static_cast<void*>(dy)})
        CheckHip(hipFree(ptr), "packed free");
    }
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    return Bench(argc, argv);
  }
  int group = 0;
  if (argc > 1 && std::strncmp(argv[1], "group", 5) == 0) {
    group = std::atoi(argv[1] + 5);
  }
  int fails = 0;
  if (group == 0 || group == 1)
    fails += RunOriginal();
  if (group == 0 || group == 2)
    fails += RunK1HostScaled();
  if (group == 0 || group == 3)
    fails += RunK1GpuCanonical();
  if (group == 0 || group == 4)
    fails += RunK1Shapes();
  if (group == 0 || group == 5)
    fails += RunRegBuckets();
  if (group == 0 || group == 6)
    fails += RunStepForms();
  if (group == 0 || group == 7) {
    fails += RunPacked16();
    fails += RunPairAccuracy();
  }
  superroc_kq_reference_layout(0);
  superroc_kq_fetch_mode(3);
  superroc_kq_superblock(1);
  superroc_kq_skip_dead(1);
  std::printf("%s\n", fails ? "KQ_ROUTED_FAIL" : "KQ_ROUTED_OK");
  return fails ? 1 : 0;
}
