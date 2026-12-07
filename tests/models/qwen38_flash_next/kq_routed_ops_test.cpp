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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
  // rows included) gives the same bits.
  if (tile_rows == 64) {
    up(dout, out.data(), out.size() * 2, "out");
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
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(reg.data(), dout, reg.size() * 2, hipMemcpyDeviceToHost),
             "back");
    const bool reg_same = reg == first;
    std::printf("q%d m=%zu k=%zu register weights vs first layout: %s\n", qtype,
                m, k, reg_same ? "same" : "DIFFER");
    same_bits = same_bits && reg_same;
  }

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
  const std::size_t row_bytes = (k / 256) * (qtype == 12 ? 144 : 210);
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
      worst = std::max(worst, err / (mag + 1e-12));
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
  std::vector<std::size_t> toks = {960UL, 4096UL};
  int rounds = 1;
  bool sweep = false;
  if (argc > 2) {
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

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    return Bench(argc, argv);
  }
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
  if (superroc_kq_routed_supported(13, 64, 2048, 512) != 0 ||
      superroc_kq_routed_supported(12, 32, 2048, 512) != 0 ||
      superroc_kq_routed_supported(12, 64, 2000, 512) != 0) {
    std::fprintf(stderr, "supported() accepts a shape it does not serve\n");
    ++fails;
  }
  std::printf("%s\n", fails ? "KQ_ROUTED_FAIL" : "KQ_ROUTED_OK");
  return fails ? 1 : 0;
}
