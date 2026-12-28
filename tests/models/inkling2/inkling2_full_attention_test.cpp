// The one-pass attention of Inkling's reply steps on synthetic data, no model
// file: against the formula in double precision, a row alone against the same
// row in a pass, and the 8-bit block it writes against its own output.
//   inkling2_full_attention_test --bench [POS...]
// times it through the engine's entries; SUPERROC_INK_FULL_ONEPASS=0 times the
// kernels it replaces.
//   inkling2_full_attention_test --bench-window [POS...]
// times the window form against the engine's local-layer kernels.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include "src/models/inkling2/hip/inkling2_full_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::test::OrInf;

constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKv = 8;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kExtent = 1024;
constexpr std::uint32_t kMaxRows = 8;
constexpr std::size_t kOut = std::size_t{kHeads} * kDim;
constexpr std::size_t kTable = std::size_t{kExtent + 1} * kHeads;

int g_fail = 0;

void Report(const std::string& name, bool pass, const std::string& what) {
  std::cout << (pass ? "PASS " : "FAIL ") << name << ": " << what << "\n";
  g_fail |= pass ? 0 : 1;
}

void Must(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::cerr << "FAIL hip " << what << ": " << hipGetErrorString(e) << "\n";
    std::exit(1);
  }
}

template<typename T>
T* Device(const std::vector<T>& v) {
  T* p = nullptr;
  Must(hipMalloc(&p, v.size() * sizeof(T)), "malloc");
  Must(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
       "copy");
  return p;
}

template<typename T>
std::vector<T> Host(const T* p, std::size_t n) {
  std::vector<T> v(n);
  Must(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "read");
  return v;
}

struct Data {
  std::uint32_t plane;
  std::vector<float> q, table, gate, ks, vs;
  std::vector<std::int8_t> k, v, codes;
  std::vector<float> partials, out, deltas;
  float *d_q, *d_table, *d_gate, *d_ks, *d_vs, *d_part, *d_out, *d_deltas;
  std::int8_t *d_k, *d_v, *d_codes;

  explicit Data(std::uint32_t rows) : plane(rows) {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> flat(-1.0F, 1.0F);
    std::uniform_int_distribution<int> byte(-127, 127);
    const auto fill = [&](std::vector<float>& x, std::size_t n, auto&& f) {
      x.resize(n);
      std::generate(x.begin(), x.end(), f);
    };
    fill(q, kOut * kMaxRows, [&] { return 5.0F * normal(rng); });
    fill(table, kTable * kMaxRows, [&] { return 2.0F * flat(rng); });
    fill(gate, kOut * kMaxRows, [&] { return 3.0F * flat(rng); });
    const std::size_t keys = std::size_t{kKv} * plane;
    fill(ks, keys, [&] { return 0.004F * (1.5F + flat(rng)); });
    fill(vs, keys, [&] { return 0.02F * (1.5F + flat(rng)); });
    k.resize(keys * kDim);
    v.resize(keys * kDim);
    for (std::size_t i = 0; i < k.size(); ++i) {
      k[i] = static_cast<std::int8_t>(byte(rng));
      v[i] = static_cast<std::int8_t>(byte(rng));
    }
    partials.assign(
        superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kDim) * kMaxRows,
        0.0F);
    out.assign(kOut * kMaxRows, 0.0F);
    codes.assign(kOut, 0);
    deltas.assign(kOut / 32, 0.0F);
    d_q = Device(q);
    d_table = Device(table);
    d_gate = Device(gate);
    d_ks = Device(ks);
    d_vs = Device(vs);
    d_k = Device(k);
    d_v = Device(v);
    d_part = Device(partials);
    d_out = Device(out);
    d_codes = Device(codes);
    d_deltas = Device(deltas);
  }

  superroc::hip::Inkling2FullAttention Rows(std::uint32_t pos0,
                                            std::uint32_t first,
                                            std::uint32_t rows,
                                            bool with_gate) const {
    superroc::hip::Inkling2FullAttention x;
    x.q = d_q + first * kOut;
    x.q_stride = kOut;
    x.k = d_k;
    x.v = d_v;
    x.k_scale = d_ks;
    x.v_scale = d_vs;
    x.table = d_table + first * kTable;
    x.table_stride = kTable;
    x.gate = with_gate ? d_gate + first * kOut : nullptr;
    x.gate_stride = kOut;
    x.partials = d_part;
    x.partials_stride = static_cast<std::uint32_t>(partials.size() / kMaxRows);
    x.out = d_out;
    x.out_stride = kOut;
    x.heads = kHeads;
    x.kv_heads = kKv;
    x.head_dim = kDim;
    x.plane_rows = plane;
    x.pos0 = pos0 + first;
    x.extent = kExtent;
    x.rows = rows;
    return x;
  }

  /// Largest error of row `r` at `pos` against the formula, over the largest
  /// value of the row.
  [[nodiscard]] double Error(const float* got, std::uint32_t pos,
                             std::uint32_t r, bool with_gate) const {
    double worst = 0.0;
    double size = 0.0;
    std::vector<double> s(pos + 1);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      const std::size_t head = std::size_t{h / 3} * plane;
      const float* qh = q.data() + (r * kHeads + h) * std::size_t{kDim};
      double top = 0.0;  // the silent key
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const std::int8_t* kt = k.data() + (head + t) * kDim;
        double x = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          x += static_cast<double>(qh[d]) * kt[d];
        }
        s[t] = x * ks[head + t] / std::sqrt(128.0) +
               table[r * kTable +
                     std::size_t{std::min(pos - t, kExtent)} * kHeads + h];
        top = std::max(top, s[t]);
      }
      double sum = std::exp(-top);
      std::vector<double> o(kDim, 0.0);
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const double p = std::exp(s[t] - top);
        sum += p;
        const std::int8_t* vt = v.data() + (head + t) * kDim;
        const double w = p * vs[head + t];
        for (std::uint32_t d = 0; d < kDim; ++d) {
          o[d] += w * vt[d];
        }
      }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double want = o[d] / sum;
        const std::size_t at = std::size_t{h} * kDim + d;
        if (with_gate) {
          want /= 1.0 + std::exp(-static_cast<double>(gate[r * kOut + at]));
        }
        worst = std::max(worst, OrInf(std::abs(want - got[at])));
        size = std::max(size, std::abs(want));
      }
    }
    return worst / size;
  }
};

void Check(const Data& data, std::uint32_t pos0, std::uint32_t rows,
           bool with_gate, bool reference) {
  const std::string name = "pos0=" + std::to_string(pos0) +
                           " rows=" + std::to_string(rows) +
                           (with_gate ? " gate" : "");
  if (!LaunchInkling2FullAttentionRows(data.Rows(pos0, 0, rows, with_gate),
                                       nullptr)) {
    Report(name, false, "refused");
    return;
  }
  Must(hipDeviceSynchronize(), "sync");
  const std::vector<float> all = Host(data.d_out, kOut * rows);
  std::size_t differ = 0;
  bool codes = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    auto one = data.Rows(pos0, r, 1, with_gate);
    one.codes = data.d_codes;
    one.deltas = data.d_deltas;
    if (!LaunchInkling2FullAttentionRows(one, nullptr)) {
      Report(name, false, "one row refused");
      return;
    }
    Must(hipDeviceSynchronize(), "sync");
    const std::vector<float> alone = Host(data.d_out, kOut);
    differ += std::memcmp(alone.data(), all.data() + r * kOut,
                          kOut * sizeof(float)) == 0
                  ? 0
                  : 1;
    const auto c = Host(data.d_codes, kOut);
    const auto d = Host(data.d_deltas, kOut / 32);
    for (std::size_t i = 0; i < kOut; ++i) {
      // Half a step, and the rounding of the step itself.
      codes = codes && std::abs(alone[i] - c[i] * d[i / 32]) <=
                           0.501F * std::abs(d[i / 32]) + 1e-12F;
    }
  }
  double worst = 0.0;
  if (reference) {
    for (const std::uint32_t r : {0U, rows - 1}) {
      worst = std::max(worst, OrInf(data.Error(all.data() + r * kOut, pos0 + r,
                                               r, with_gate)));
    }
  }
  char what[160];
  std::snprintf(what, sizeof(what),
                "%zu rows differ alone, blocks %s, error %.2e", differ,
                codes ? "ok" : "WRONG", worst);
  Report(name, differ == 0 && codes && worst < 1.5e-3, what);
}

int Bench(const Data& data, const std::vector<std::uint32_t>& at) {
  const std::vector<__half> none(1);
  const std::size_t part = data.partials.size() / kMaxRows;
  const std::size_t scores_row = std::size_t{kHeads} * data.plane;
  float* scores = nullptr;
  Must(hipMalloc(&scores, scores_row * 5 * sizeof(float)), "malloc");
  for (const std::uint32_t pos : at) {
    for (std::uint32_t rows = 1; rows <= 5; ++rows) {
      const auto go = [&] {
        if (rows == 1) {
          (void)superroc::hip::LaunchInkling2DecodeAttentionV2(
              data.d_q, nullptr, nullptr, data.d_table, scores, data.plane,
              data.d_out, data.d_part, kHeads, kKv, kDim, pos + 1, data.plane,
              0, pos, kExtent, nullptr, data.d_gate, nullptr, nullptr, data.d_k,
              data.d_v, data.d_ks, data.d_vs);
          return true;
        }
        return superroc::hip::LaunchInkling2DecodeAttentionV6SharedRows(
            data.d_q, kOut, nullptr, nullptr, data.d_table, kTable, scores,
            data.plane, scores_row, data.d_out, kOut, data.d_part, part, kHeads,
            kKv, kDim, data.plane, pos, kExtent, rows, nullptr, data.d_gate,
            kOut, data.d_k, data.d_v, data.d_ks, data.d_vs);
      };
      if (!go()) {
        std::printf("BENCH pos %u rows %u refused\n", pos, rows);
        continue;
      }
      Must(hipDeviceSynchronize(), "sync");
      constexpr int kTimes = 200;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kTimes; ++i) {
        (void)go();
      }
      Must(hipDeviceSynchronize(), "sync");
      const double us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0)
                            .count() /
                        kTimes;
      std::printf("BENCH pos %6u rows %u: %7.1f us", pos, rows, us);
      if (rows == 1 && pos < 20000) {
        const std::vector<float> out = Host(data.d_out, kOut);
        std::printf(", error %.2e", data.Error(out.data(), pos, 0, true));
      }
      std::printf("\n");
    }
  }
  return 0;
}

constexpr std::uint32_t kWindow = 1024;
constexpr std::uint32_t kWindowPlane = 1100;
constexpr std::uint32_t kWindowPos = 33000;

struct WindowData {
  std::uint32_t plane;
  std::uint32_t n_pos;
  std::vector<float> q, table, gate;
  std::vector<__half> k_pos, v_pos, k, v;
  std::vector<std::int8_t> codes;
  std::vector<float> partials, out, deltas;
  float *d_q, *d_table, *d_gate, *d_part, *d_out, *d_deltas;
  __half *d_k, *d_v;
  std::int8_t* d_codes;

  explicit WindowData(std::uint32_t rows, std::uint32_t positions = kWindowPos)
      : plane(rows), n_pos(positions) {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> flat(-1.0F, 1.0F);
    const auto fill = [&](std::vector<float>& x, std::size_t n, auto&& f) {
      x.resize(n);
      std::generate(x.begin(), x.end(), f);
    };
    fill(q, kOut * kMaxRows, [&] { return 5.0F * normal(rng); });
    fill(table, kTable * kMaxRows, [&] { return 2.0F * flat(rng); });
    fill(gate, kOut * kMaxRows, [&] { return 3.0F * flat(rng); });
    const std::size_t keys = std::size_t{kKv} * n_pos;
    k_pos.resize(keys * kDim);
    v_pos.resize(keys * kDim);
    for (std::size_t i = 0; i < k_pos.size(); ++i) {
      k_pos[i] = __float2half(0.35F * normal(rng));
      v_pos[i] = __float2half(1.0F * normal(rng));
    }
    k.assign(std::size_t{kKv} * plane * kDim, __float2half(8.0F));
    v.assign(std::size_t{kKv} * plane * kDim, __float2half(8.0F));
    partials.assign(
        superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kDim) * kMaxRows,
        0.0F);
    out.assign(kOut * kMaxRows, 0.0F);
    codes.assign(kOut, 0);
    deltas.assign(kOut / 32, 0.0F);
    d_q = Device(q);
    d_table = Device(table);
    d_gate = Device(gate);
    d_k = Device(k);
    d_v = Device(v);
    d_part = Device(partials);
    d_out = Device(out);
    d_codes = Device(codes);
    d_deltas = Device(deltas);
  }

  void Fill(std::uint32_t pos0, std::uint32_t rows) {
    std::fill(k.begin(), k.end(), __float2half(8.0F));
    std::fill(v.begin(), v.end(), __float2half(8.0F));
    const std::uint32_t end = pos0 + rows;
    const std::uint32_t begin = end > plane ? end - plane : 0U;
    for (std::uint32_t h = 0; h < kKv; ++h) {
      for (std::uint32_t t = begin; t < end; ++t) {
        const std::size_t from =
            (std::size_t{h} * n_pos + t) * std::size_t{kDim};
        const std::size_t to =
            (std::size_t{h} * plane + t % plane) * std::size_t{kDim};
        std::copy(k_pos.begin() + static_cast<std::ptrdiff_t>(from),
                  k_pos.begin() + static_cast<std::ptrdiff_t>(from + kDim),
                  k.begin() + static_cast<std::ptrdiff_t>(to));
        std::copy(v_pos.begin() + static_cast<std::ptrdiff_t>(from),
                  v_pos.begin() + static_cast<std::ptrdiff_t>(from + kDim),
                  v.begin() + static_cast<std::ptrdiff_t>(to));
      }
    }
    Must(hipMemcpy(d_k, k.data(), k.size() * sizeof(__half),
                   hipMemcpyHostToDevice),
         "copy");
    Must(hipMemcpy(d_v, v.data(), v.size() * sizeof(__half),
                   hipMemcpyHostToDevice),
         "copy");
  }

  superroc::hip::Inkling2WindowAttention Rows(std::uint32_t pos0,
                                              std::uint32_t first,
                                              std::uint32_t rows,
                                              bool with_gate) const {
    superroc::hip::Inkling2WindowAttention x;
    x.q = d_q + first * kOut;
    x.q_stride = kOut;
    x.k = d_k;
    x.v = d_v;
    x.table = d_table + first * kTable;
    x.table_stride = kTable;
    x.gate = with_gate ? d_gate + first * kOut : nullptr;
    x.gate_stride = kOut;
    x.partials = d_part;
    x.partials_stride = static_cast<std::uint32_t>(partials.size() / kMaxRows);
    x.out = d_out;
    x.out_stride = kOut;
    x.heads = kHeads;
    x.kv_heads = kKv;
    x.head_dim = kDim;
    x.plane_rows = plane;
    x.pos0 = pos0 + first;
    x.extent = kExtent;
    x.rows = rows;
    x.window = kWindow;
    return x;
  }

  [[nodiscard]] double Error(const float* got, std::uint32_t pos,
                             std::uint32_t r, bool with_gate) const {
    double worst = 0.0;
    double size = 0.0;
    const std::uint32_t first = pos >= kWindow ? pos + 1 - kWindow : 0U;
    std::vector<double> s(pos + 1);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      const std::size_t head = std::size_t{h / 3} * n_pos;
      const float* qh = q.data() + (r * kHeads + h) * std::size_t{kDim};
      double top = 0.0;
      for (std::uint32_t t = first; t <= pos; ++t) {
        const __half* kt = k_pos.data() + (head + t) * kDim;
        double x = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          x += static_cast<double>(qh[d]) *
               static_cast<double>(__half2float(kt[d]));
        }
        s[t] = x / std::sqrt(128.0) +
               table[r * kTable +
                     std::size_t{std::min(pos - t, kExtent)} * kHeads + h];
        top = std::max(top, s[t]);
      }
      double sum = std::exp(-top);
      std::vector<double> o(kDim, 0.0);
      for (std::uint32_t t = first; t <= pos; ++t) {
        const double p = std::exp(s[t] - top);
        sum += p;
        const __half* vt = v_pos.data() + (head + t) * kDim;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          o[d] += p * static_cast<double>(__half2float(vt[d]));
        }
      }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double want = o[d] / sum;
        const std::size_t at = std::size_t{h} * kDim + d;
        if (with_gate) {
          want /= 1.0 + std::exp(-static_cast<double>(gate[r * kOut + at]));
        }
        worst = std::max(worst, OrInf(std::abs(want - got[at])));
        size = std::max(size, std::abs(want));
      }
    }
    return worst / size;
  }
};

void CheckWindow(WindowData& data, std::uint32_t pos0, std::uint32_t rows,
                 bool with_gate) {
  const std::string name = "window pos0=" + std::to_string(pos0) +
                           " rows=" + std::to_string(rows) +
                           (with_gate ? " gate" : "");
  data.Fill(pos0, rows);
  if (!superroc::hip::LaunchInkling2WindowAttentionRows(
          data.Rows(pos0, 0, rows, with_gate), nullptr)) {
    Report(name, false, "refused");
    return;
  }
  Must(hipDeviceSynchronize(), "sync");
  const std::vector<float> all = Host(data.d_out, kOut * rows);
  std::size_t differ = 0;
  bool codes = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    auto one = data.Rows(pos0, r, 1, with_gate);
    one.codes = data.d_codes;
    one.deltas = data.d_deltas;
    if (!superroc::hip::LaunchInkling2WindowAttentionRows(one, nullptr)) {
      Report(name, false, "one row refused");
      return;
    }
    Must(hipDeviceSynchronize(), "sync");
    const std::vector<float> alone = Host(data.d_out, kOut);
    differ += std::memcmp(alone.data(), all.data() + r * kOut,
                          kOut * sizeof(float)) == 0
                  ? 0
                  : 1;
    const auto c = Host(data.d_codes, kOut);
    const auto d = Host(data.d_deltas, kOut / 32);
    for (std::size_t i = 0; i < kOut; ++i) {
      codes = codes && std::abs(alone[i] - c[i] * d[i / 32]) <=
                           0.501F * std::abs(d[i / 32]) + 1e-12F;
    }
  }
  double worst = 0.0;
  for (const std::uint32_t r : {0U, rows - 1}) {
    worst = std::max(worst, OrInf(data.Error(all.data() + r * kOut, pos0 + r, r,
                                             with_gate)));
  }
  char what[160];
  std::snprintf(what, sizeof(what),
                "%zu rows differ alone, blocks %s, error %.2e", differ,
                codes ? "ok" : "WRONG", worst);
  Report(name, differ == 0 && codes && worst < 1.5e-3, what);
}

int BenchWindow(WindowData& data, const std::vector<std::uint32_t>& at) {
  const std::size_t part = data.partials.size() / kMaxRows;
  const std::size_t scores_row = std::size_t{kHeads} * data.plane;
  float* scores = nullptr;
  Must(hipMalloc(&scores, scores_row * kMaxRows * sizeof(float)), "malloc");
  for (const std::uint32_t pos : at) {
    for (std::uint32_t rows = 1; rows <= 8; ++rows) {
      data.Fill(pos, rows);
      const auto today = [&] {
        if (rows == 1) {
          (void)superroc::hip::LaunchInkling2DecodeAttentionV2(
              data.d_q, data.d_k, data.d_v, data.d_table, scores, data.plane,
              data.d_out, data.d_part, kHeads, kKv, kDim,
              std::min(pos + 1U, kWindow), data.plane, 1, pos, kExtent, nullptr,
              data.d_gate, nullptr, nullptr);
          return true;
        }
        std::uint32_t r = 0;
        while (r + 2U <= rows) {
          const std::uint32_t rc = std::min(rows - r, 4U);
          const std::size_t rb = r;
          if (!superroc::hip::LaunchInkling2DecodeAttentionS2SharedRows(
                  data.d_q + rb * kOut, kOut, data.d_k, data.d_v,
                  data.d_table + rb * kTable, kTable, scores + rb * scores_row,
                  data.plane, scores_row, data.d_out + rb * kOut, kOut,
                  data.d_part + rb * part, part, kHeads, kKv, kDim, data.plane,
                  kWindow, pos + r, kExtent, rc, nullptr,
                  data.d_gate + rb * kOut, kOut)) {
            break;
          }
          r += rc;
        }
        for (; r < rows; ++r) {
          const std::size_t rr = r;
          const std::uint32_t pos_r = pos + r;
          (void)superroc::hip::LaunchInkling2DecodeAttentionV2(
              data.d_q + rr * kOut, data.d_k, data.d_v,
              data.d_table + rr * kTable, scores + rr * scores_row, data.plane,
              data.d_out + rr * kOut, data.d_part + rr * part, kHeads, kKv,
              kDim, std::min(pos_r + 1U, kWindow), data.plane, 1, pos_r,
              kExtent, nullptr, data.d_gate + rr * kOut, nullptr, nullptr);
        }
        return true;
      };
      const auto neu = [&] {
        return superroc::hip::LaunchInkling2WindowAttentionRows(
            data.Rows(pos, 0, rows, true), nullptr);
      };
      if (!today() || !neu()) {
        std::printf("BENCH-WINDOW pos %u rows %u refused\n", pos, rows);
        continue;
      }
      Must(hipDeviceSynchronize(), "sync");
      constexpr int kTimes = 200;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kTimes; ++i) {
        (void)today();
      }
      Must(hipDeviceSynchronize(), "sync");
      const double us_a = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count() /
                          kTimes;
      t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kTimes; ++i) {
        (void)neu();
      }
      Must(hipDeviceSynchronize(), "sync");
      const double us_b = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count() /
                          kTimes;
      std::printf("BENCH-WINDOW pos %6u rows %u: A %7.1f us B %7.1f us\n", pos,
                  rows, us_a, us_b);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "no HIP device; skipping\n";
    return 77;
  }
  (void)::setenv("SUPERROC_INK_DATTN_COMBINE_WIDE", "1", 0);
  if (argc > 1 && std::string(argv[1]) == "--bench-window") {
    std::vector<std::uint32_t> at;
    for (int i = 2; i < argc; ++i) {
      at.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
    }
    if (at.empty()) {
      at = {700, 1500, 5000};
    }
    WindowData data(kWindowPlane, *std::max_element(at.begin(), at.end()) + 8);
    return BenchWindow(data, at);
  }
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    std::vector<std::uint32_t> at;
    for (int i = 2; i < argc; ++i) {
      at.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
      if (at.back() < 1024U) {
        std::cout << "--bench: positions from 1024 on (shorter rows read the "
                     "half-precision keys, which this test has not)\n";
        return 1;
      }
    }
    if (at.empty()) {
      at = {2050, 4100, 8200, 16400, 32700};
    }
    return Bench(Data(*std::max_element(at.begin(), at.end()) + 8), at);
  }
  const Data data(33000);
  // Tile and split borders, the end of the bias table, the change of a split's
  // length inside a pass (1280 and 2560 keys), and long conversations.
  for (const std::uint32_t pos0 :
       {0U, 14U, 15U, 16U, 1023U, 1024U, 1039U, 1277U, 2047U, 2557U, 4099U}) {
    for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 5U, 6U, 8U}) {
      Check(data, pos0, rows, rows % 2 == 0, rows != 3);
    }
  }
  Check(data, 8190, 5, true, true);
  Check(data, 32767, 4, true, true);
  Check(data, 32992, 8, false, true);
  auto wrong = data.Rows(32995, 0, 8, false);
  Report("behind the plane", !LaunchInkling2FullAttentionRows(wrong, nullptr),
         "refused");
  WindowData window(kWindowPlane);
  for (const std::uint32_t pos0 :
       {0U, 14U, 15U, 16U, 127U, 500U, 1019U, 1022U, 1023U, 1024U, 1039U, 1099U,
        1100U, 1151U, 2199U, 5000U, 32990U}) {
    for (std::uint32_t rows = 1; rows <= 8; ++rows) {
      CheckWindow(window, pos0, rows, rows % 2 == 0);
    }
  }
  auto tight = window.Rows(5000, 0, 8, false);
  tight.plane_rows = 1028;
  Report("window plane 1028",
         !superroc::hip::LaunchInkling2WindowAttentionRows(tight, nullptr),
         "refused");
  std::cout << (g_fail == 0 ? "RESULT PASS\n" : "RESULT FAIL\n");
  return g_fail;
}
