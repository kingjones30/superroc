// The one launch of a layer's recurrent half against the launches it stands
// for: convolution, recurrence and the 8-bit copy of the output, over rounds
// that keep some of their rows: the same values but for rounding, no further
// from the exact ones. And against itself: a row has the same bits whatever
// passes it and the rows before it were in. No model file.
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

namespace sh = superroc::hip;

constexpr std::size_t kDim = 128;
std::uint32_t g_slots = 64;
int failures = 0;
int cases = 0;

#define CHECK_HIP(call)                                           \
  do {                                                            \
    if (const hipError_t e = (call); e != hipSuccess) {           \
      std::printf("FAIL: %s: %s\n", #call, hipGetErrorString(e)); \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

template<typename T>
struct Device {
  T* p{nullptr};
  std::size_t n;
  explicit Device(std::size_t count) : n(count) {
    CHECK_HIP(hipMalloc(&p, count * sizeof(T)));
    CHECK_HIP(hipMemset(p, 0x5A, count * sizeof(T)));
    // Streams of their own do not wait for a fill.
    CHECK_HIP(hipDeviceSynchronize());
  }
  explicit Device(const std::vector<T>& v) : Device(v.size()) { Put(v); }
  ~Device() { (void)hipFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void Put(const std::vector<T>& v) {
    CHECK_HIP(
        hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    CHECK_HIP(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

template<typename T>
bool Same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// The largest difference, as a share of the largest value.
double Apart(const std::vector<float>& a, const std::vector<double>& b) {
  double most = 0;
  double size = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    // Not std::max: it drops a NaN.
    const double d = std::abs(a[i] - b[i]);
    if (!(d <= most))
      most = d;
    size = std::max(size, std::abs(b[i]));
  }
  return a.size() == b.size() ? most / size : 1.0;
}

double Apart(const std::vector<float>& a, const std::vector<float>& b) {
  return Apart(a, std::vector<double>(b.begin(), b.end()));
}

// No code further than one step off, and few that far.
bool Near(const std::vector<std::int8_t>& a,
          const std::vector<std::int8_t>& b) {
  std::size_t off = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    if (std::abs(a[i] - b[i]) > 1)
      return false;
    off += a[i] != b[i];
  }
  return a.size() == b.size() && off * 500 <= b.size();
}

constexpr double kClose = 2e-5;

std::uint32_t seed = 161803;

std::vector<float> Values(std::size_t n, float size, float middle = 0.F) {
  std::vector<float> v(n);
  for (float& x : v) {
    seed = seed * 1664525U + 1013904223U;
    x = middle + static_cast<float>(static_cast<int>(seed >> 8) - (1 << 23)) /
                     static_cast<float>(1 << 23) * size;
  }
  return v;
}

struct Shape {
  std::uint32_t key_heads;
  std::uint32_t heads;
  std::size_t stride;  // of a row's alpha and beta
};

struct Layer {
  Shape shape;
  std::size_t qkv, inner;
  Device<float> conv, decay, step, norm, conv0, state0;
  explicit Layer(const Shape& s)
      : shape(s),
        qkv((2 * s.key_heads + s.heads) * kDim),
        inner(s.heads * kDim),
        conv(Values(qkv * 4, 0.4F, 0.2F)),
        decay(Values(s.heads, 0.03F, -0.05F)),
        step(Values(s.heads, 0.2F)),
        norm(Values(kDim, 0.3F, 1.F)),
        conv0(Values(qkv * 4, 0.5F)),
        state0(Values(s.heads * kDim * kDim, 0.05F)) {}
};

// The same in double precision: what both sides are measured against.
struct Exact {
  std::uint32_t key_heads, heads;
  std::size_t qkv;
  std::vector<float> taps, decay, step, norm;
  std::vector<double> window, state;

  explicit Exact(const Layer& l)
      : key_heads(l.shape.key_heads),
        heads(l.shape.heads),
        qkv(l.qkv),
        taps(l.conv.Get()),
        decay(l.decay.Get()),
        step(l.step.Get()),
        norm(l.norm.Get()) {
    const auto w = l.conv0.Get();
    const auto s = l.state0.Get();
    window.assign(w.begin(), w.end());
    state.assign(s.begin(), s.end());
  }

  static double Silu(double x) { return x / (1.0 + std::exp(-x)); }

  std::vector<double> Row(const float* raw, const float* alpha,
                          const float* beta, const float* gate) {
    std::vector<double> mixed(qkv);
    for (std::size_t c = 0; c < qkv; ++c) {
      double* w = &window[4 * c];
      w[0] = w[1], w[1] = w[2], w[2] = w[3], w[3] = raw[c];
      double dot = 0;
      for (int k = 0; k < 4; ++k)
        dot += w[k] * taps[4 * c + k];
      mixed[c] = Silu(dot);
    }
    std::vector<double> out(heads * kDim);
    for (std::size_t h = 0; h < heads; ++h) {
      const double a = std::exp(
          std::log1p(std::exp(static_cast<double>(alpha[h]) + step[h])) *
          decay[h]);
      const double pace = 1.0 / (1.0 + std::exp(-static_cast<double>(beta[h])));
      const double* q = &mixed[h % key_heads * kDim];
      const double* k = &mixed[(key_heads + h % key_heads) * kDim];
      const double* v = &mixed[(2 * key_heads + h) * kDim];
      double kk = 1e-6;
      double qq = 1e-6;
      for (std::size_t i = 0; i < kDim; ++i)
        kk += k[i] * k[i], qq += q[i] * q[i];
      const double k_scale = 1.0 / std::sqrt(kk);
      const double q_scale = 1.0 / std::sqrt(qq * kDim);
      double total = 0;
      for (std::size_t j = 0; j < kDim; ++j) {
        double* row = &state[(h * kDim + j) * kDim];
        double u = 0;
        for (std::size_t i = 0; i < kDim; ++i)
          u += row[i] * a * k[i] * k_scale;
        const double d = (v[j] - u) * pace;
        double o = 0;
        for (std::size_t i = 0; i < kDim; ++i) {
          row[i] = row[i] * a + d * k[i] * k_scale;
          o += row[i] * q[i] * q_scale;
        }
        out[h * kDim + j] = o;
        total += o * o;
      }
      const double rms = 1.0 / std::sqrt(total / kDim + 1e-6);
      for (std::size_t j = 0; j < kDim; ++j) {
        out[h * kDim + j] *= rms * norm[j];
        if (gate != nullptr)
          out[h * kDim + j] *= Silu(gate[h * kDim + j]);
      }
    }
    return out;
  }
};

// A layer's states and logs, as passes leave them.
struct Logged {
  const Layer& layer;
  Device<float> conv{layer.conv0.Get()}, state{layer.state0.Get()};
  Device<float> log_qkv{static_cast<std::size_t>(g_slots) * layer.qkv},
      learned{sh::kRecurrentLogRows *
              sh::RecurrentLogStride(layer.shape.key_heads, layer.shape.heads)};
  Device<sh::RecurrentPlace> live{1};
  sh::RecurrentPlace place;

  Logged(const Layer& l, std::uint32_t start)
      : layer(l), place{start, start, start} {}

  sh::RecurrentRows Rows() const {
    return {.conv = layer.conv.p,
            .decay = layer.decay.p,
            .step = layer.step.p,
            .norm = layer.norm.p,
            .key_heads = layer.shape.key_heads,
            .heads = layer.shape.heads,
            .qkv_size = layer.qkv,
            .conv_state = conv.p,
            .state = state.p,
            .log_qkv = log_qkv.p,
            .log_learned = learned.p,
            .place = place,
            .slots = g_slots};
  }

  // `pass` has the rows. Counts `kept` of them.
  bool Pass(sh::RecurrentRows pass, std::uint32_t kept, bool recorded,
            hipStream_t s) {
    if (recorded) {
      live.Put({place});
      pass.live = live.p;
    }
    if (!sh::TryLaunchRecurrentRows(pass, s)) {
      std::printf("FAIL: refused %u rows at %u, the state at %u\n", pass.rows,
                  place.position, place.state_at);
      ++failures;
      return false;
    }
    CHECK_HIP(hipStreamSynchronize(s));
    place.state_at = sh::RecurrentStateAt(place.state_at, place.position);
    place.position += kept;
    return true;
  }

  void Settle(hipStream_t s) {
    sh::LaunchRecurrentSettle(Rows(), s);
    CHECK_HIP(hipStreamSynchronize(s));
    place.state_at = place.conv_at = place.position;
  }
};

// Rounds of checks as a drafter makes them: some rows, of which some are kept.
// The reference keeps the state with the launches the one launch stands for,
// from a copy and again for the kept rows alone.
struct Chain {
  const Layer& layer;
  std::size_t qkv = layer.qkv, inner = layer.inner, heads = layer.shape.heads;
  std::size_t tile = heads * kDim * kDim;
  Device<float> want_conv{layer.conv0.Get()}, want_state{layer.state0.Get()};
  Logged logged;
  // Of a layer small enough: the largest errors of the two sides so far.
  std::optional<Exact> exact;
  double error = 0, want_error = 0;

  Chain(const Layer& l, std::uint32_t start) : layer(l), logged(l, start) {
    // RECURRENT_EXACT=1: every layer, slow; says which side is wrong.
    if (heads <= 8 || std::getenv("RECURRENT_EXACT") != nullptr)
      exact.emplace(l);
  }

  void Reference(const float* raw, const float* alpha, const float* beta,
                 std::size_t stride, const float* gate, std::uint32_t rows,
                 float* conv_out, float* state_out, float* out, hipStream_t s) {
    Device<float> mixed(rows * qkv);
    sh::LaunchSSMConvRecurrenceRows(
        raw, layer.conv.p, {want_conv.p, conv_out, want_state.p, state_out},
        mixed.p, alpha, beta, layer.decay.p, layer.step.p,
        out != nullptr ? layer.norm.p : nullptr, gate, out, 0, qkv,
        layer.shape.key_heads, layer.shape.heads, kDim, kDim, rows, stride,
        inner, s);
    CHECK_HIP(hipStreamSynchronize(s));
  }

  void Settle(hipStream_t s) {
    const auto at = logged.place;
    logged.Settle(s);
    ++cases;
    const double apart = Apart(logged.state.Get(), want_state.Get());
    const bool conv = Same(logged.conv.Get(), want_conv.Get());
    if (!(apart < kClose) || !conv) {
      ++failures;
      std::printf("FAIL: %u heads written back at %u from %u: %.1e, conv %d\n",
                  layer.shape.heads, at.position, at.state_at, apart, conv);
    }
  }

  void Round(std::uint32_t rows, std::uint32_t kept, bool gated, bool coded,
             bool recorded, hipStream_t s) {
    const std::size_t stride = layer.shape.stride;
    const Device<float> raw(Values(rows * qkv, 0.9F)),
        alpha(Values(rows * stride, 0.7F, 1.F)),
        beta(Values(rows * stride, 0.7F)), gates(Values(rows * inner, 2.F));
    const float* const gate = gated ? gates.p : nullptr;
    Device<float> next_conv(qkv * 4), next_state(tile), want_out(rows * inner);
    Reference(raw.p, alpha.p, beta.p, stride, gate, rows, next_conv.p,
              next_state.p, want_out.p, s);
    std::vector<std::int8_t> want_codes(rows * inner);
    std::vector<float> want_scales(rows * inner / 32);
    for (std::size_t r = 0; r < rows; ++r) {
      std::int8_t* q = nullptr;
      float* d = nullptr;
      if (superroc_fp4_ffn_x_map(static_cast<int>(inner), s, &q, &d) != 0 ||
          superroc_fp4_quant_q8(want_out.p + r * inner, static_cast<int>(inner),
                                SUPERROC_FP4_Q8_SLOT_FFN_X, s) != 0) {
        std::printf("FAIL: the reference copy\n");
        std::exit(1);
      }
      CHECK_HIP(hipMemcpyAsync(&want_codes[r * inner], q, inner,
                               hipMemcpyDeviceToHost, s));
      CHECK_HIP(hipMemcpyAsync(&want_scales[r * inner / 32], d,
                               inner / 32 * sizeof(float),
                               hipMemcpyDeviceToHost, s));
      CHECK_HIP(hipStreamSynchronize(s));
    }

    const auto at = logged.place;
    const auto state_before = logged.state.Get();
    const auto conv_before = logged.conv.Get();
    Device<float> out(rows * inner), scales(rows * inner / 32);
    Device<std::int8_t> codes(rows * inner);
    auto pass = logged.Rows();
    pass.qkv = raw.p;
    pass.alpha = alpha.p;
    pass.beta = beta.p;
    pass.alpha_stride = stride;
    pass.gate = gate;
    pass.out = out.p;
    pass.codes = coded ? codes.p : nullptr;
    pass.scales = coded ? scales.p : nullptr;
    pass.rows = rows;
    if (!logged.Pass(pass, kept, recorded, s))
      return;
    const bool moved = logged.place.state_at != at.state_at;
    const bool ok[] = {Apart(out.Get(), want_out.Get()) < kClose,
                       !coded || Near(codes.Get(), want_codes),
                       !coded || Apart(scales.Get(), want_scales) < kClose,
                       Same(logged.state.Get(), state_before) != moved,
                       Same(logged.conv.Get(), conv_before)};
    ++cases;
    if (!std::all_of(std::begin(ok), std::end(ok), [](bool b) { return b; })) {
      ++failures;
      std::printf(
          "FAIL: %u of %u heads, %u rows at %u, state at %u, gate %d, recorded "
          "%d: out %d (%.1e) codes %d scales %d state %d conv %d\n",
          layer.shape.key_heads, layer.shape.heads, rows, at.position,
          at.state_at, gated, recorded, ok[0], Apart(out.Get(), want_out.Get()),
          ok[1], ok[2], ok[3], ok[4]);
    }

    if (exact) {
      const auto got = out.Get();
      const auto want = want_out.Get();
      const auto in = raw.Get();
      const auto in_alpha = alpha.Get();
      const auto in_beta = beta.Get();
      const auto in_gate = gates.Get();
      Exact kept_exact = *exact;
      double mine = 0, theirs = 0;
      for (std::size_t r = 0; r < rows; ++r) {
        if (r == kept)
          kept_exact = *exact;
        const auto row = exact->Row(&in[r * qkv], &in_alpha[r * stride],
                                    &in_beta[r * stride],
                                    gated ? &in_gate[r * inner] : nullptr);
        const auto part = [&](const std::vector<float>& all) {
          return std::vector<float>(all.begin() + r * inner,
                                    all.begin() + (r + 1) * inner);
        };
        mine = std::max(mine, superroc::test::OrInf(Apart(part(got), row)));
        theirs =
            std::max(theirs, superroc::test::OrInf(Apart(part(want), row)));
      }
      if (!(mine < kClose) || !(theirs < kClose))
        std::printf(
            "      %u heads, %u rows at %u: from the exact result %.1e, the "
            "reference launches %.1e\n",
            layer.shape.heads, rows, at.position, mine, theirs);
      error = std::max(error, superroc::test::OrInf(mine));
      want_error = std::max(want_error, superroc::test::OrInf(theirs));
      if (kept < rows)
        *exact = kept_exact;
    }

    // The kept rows alone, for the reference; the other side only counts them.
    if (kept != 0) {
      Reference(raw.p, alpha.p, beta.p, stride, nullptr, kept, next_conv.p,
                next_state.p, nullptr, s);
      want_conv.Put(next_conv.Get());
      want_state.Put(next_state.Get());
    }
  }
};

std::uint32_t Pick(std::uint32_t n) {
  seed = seed * 1664525U + 1013904223U;
  return (seed >> 12) % n;
}

void Check(const Layer& layer, std::uint32_t start, std::uint32_t most,
           hipStream_t s) {
  Chain chain(layer, start);
  for (int round = 0; round < 24; ++round) {
    if (Pick(6) == 0)
      chain.Settle(s);
    const std::uint32_t rows = 1 + Pick(most);
    chain.Round(rows, Pick(rows + 1), Pick(4) != 0, Pick(4) != 0, Pick(3) == 0,
                s);
  }
  chain.Settle(s);
  if (chain.exact) {
    std::printf(
        "largest error in 24 rounds: %.1e, of the launches apart %.1e\n",
        chain.error, chain.want_error);
    // As accurate as those, but for the luck of the last bits.
    if (!(chain.error < 4 * chain.want_error)) {
      std::printf("FAIL: less accurate\n");
      ++failures;
    }
  }
}

// The same rows one by one and in passes of up to `most`, of which some rows
// turn out to be others and come again: the same bits.
void CheckPasses(const Layer& layer, std::uint32_t start, hipStream_t s) {
  constexpr std::size_t kRows = 45;
  const std::size_t stride = layer.shape.stride;
  const auto raw = Values(kRows * layer.qkv, 0.9F);
  const auto alpha = Values(kRows * stride, 0.7F, 1.F);
  const auto beta = Values(kRows * stride, 0.7F);
  const auto gate = Values(kRows * layer.inner, 2.F);
  struct Result {
    std::vector<float> out, state, conv;
    std::vector<std::int8_t> codes;
  };
  const auto run = [&](std::uint32_t most, bool recorded) {
    Logged logged(layer, start);
    Result result;
    for (std::size_t done = 0; done < kRows;) {
      const std::uint32_t rows = 1 + Pick(most);
      const std::size_t kept =
          std::min<std::size_t>(Pick(rows + 1), kRows - done);
      // The rows after those have other inputs.
      const auto cut = [&](const std::vector<float>& all, std::size_t width) {
        std::vector<float> part = Values(rows * width, 0.8F);
        std::copy_n(&all[done * width], kept * width, part.begin());
        return part;
      };
      const Device<float> d_raw(cut(raw, layer.qkv)),
          d_alpha(cut(alpha, stride)), d_beta(cut(beta, stride)),
          d_gate(cut(gate, layer.inner));
      Device<float> out(rows * layer.inner), scales(rows * layer.inner / 32);
      Device<std::int8_t> codes(rows * layer.inner);
      auto pass = logged.Rows();
      pass.qkv = d_raw.p;
      pass.alpha = d_alpha.p;
      pass.beta = d_beta.p;
      pass.alpha_stride = stride;
      pass.gate = d_gate.p;
      pass.out = out.p;
      pass.codes = codes.p;
      pass.scales = scales.p;
      pass.rows = static_cast<std::uint32_t>(rows);
      if (!logged.Pass(pass, static_cast<std::uint32_t>(kept), recorded, s))
        return result;
      const auto got = out.Get();
      const auto got_codes = codes.Get();
      result.out.insert(result.out.end(), got.begin(),
                        got.begin() + kept * layer.inner);
      result.codes.insert(result.codes.end(), got_codes.begin(),
                          got_codes.begin() + kept * layer.inner);
      done += kept;
    }
    logged.Settle(s);
    result.state = logged.state.Get();
    result.conv = logged.conv.Get();
    return result;
  };
  const Result one = run(1, false);
  for (const std::uint32_t most : {1U, 2U, 3U, 4U, 6U, 8U, 8U}) {
    const bool recorded = most == 1 || most == 4;
    const Result got = run(most, recorded);
    ++cases;
    const bool ok[] = {Same(got.out, one.out), Same(got.codes, one.codes),
                       Same(got.state, one.state), Same(got.conv, one.conv)};
    if (std::all_of(std::begin(ok), std::end(ok), [](bool b) { return b; }))
      continue;
    ++failures;
    std::size_t row = 0;
    while (row < kRows && got.out.size() == one.out.size() &&
           std::equal(&got.out[row * layer.inner],
                      &got.out[row * layer.inner] + layer.inner,
                      &one.out[row * layer.inner]))
      ++row;
    std::printf(
        "FAIL: %u heads from %u, passes of up to %u, recorded %d: out %d codes "
        "%d state %d conv %d, first at row %zu\n",
        layer.shape.heads, start, most, recorded, ok[0], ok[1], ok[2], ok[3],
        row);
  }
}

// The other forms of a pass: rows further apart, the convolution's state by
// row, the output as blocks, and a sigmoid for the gate.
void CheckForms(const Layer& layer, hipStream_t s) {
  constexpr std::uint32_t kRows = 5;
  constexpr std::size_t kGap = 64;
  const std::size_t stride = layer.shape.stride;
  const std::size_t qkv = layer.qkv, inner = layer.inner;
  Logged packed(layer, 21), apart(layer, 21);
  const auto four = layer.conv0.Get();
  std::vector<float> by_row(qkv * 4);
  for (std::size_t c = 0; c < qkv; ++c) {
    for (std::size_t k = 1; k < 4; ++k)
      by_row[(k - 1) * qkv + c] = four[c * 4 + k];
  }
  apart.conv.Put(by_row);
  for (int round = 0; round < 6; ++round) {
    const auto raw = Values(kRows * qkv, 0.9F);
    const auto gate = Values(kRows * inner, 2.F);
    std::vector<float> wide((kRows * (qkv + inner + kGap)), 7.F);
    for (std::size_t r = 0; r < kRows; ++r) {
      float* row = &wide[r * (qkv + inner + kGap)];
      std::copy_n(&raw[r * qkv], qkv, row);
      std::copy_n(&gate[r * inner], inner, row + qkv);
    }
    const Device<float> d_raw(raw), d_gate(gate), d_wide(wide),
        alpha(Values(kRows * stride, 0.7F, 1.F)),
        beta(Values(kRows * stride, 0.7F));
    Device<float> bare(kRows * inner), out(kRows * inner), plain(kRows * inner),
        scales(kRows * inner / 32);
    Device<std::int8_t> codes(kRows * inner), blocks(kRows * inner / 32 * 36);
    auto a = packed.Rows();
    a.qkv = d_raw.p;
    a.alpha = alpha.p;
    a.beta = beta.p;
    a.alpha_stride = stride;
    a.out = bare.p;
    a.rows = kRows;
    auto b = apart.Rows();
    b.qkv = d_wide.p;
    b.qkv_stride = b.gate_stride = qkv + inner + kGap;
    b.gate = d_wide.p + qkv;
    b.sigmoid_gate = true;
    b.conv_by_row = true;
    b.alpha = alpha.p;
    b.beta = beta.p;
    b.alpha_stride = stride;
    b.out = out.p;
    b.codes = codes.p;
    b.scales = scales.p;
    b.blocks = blocks.p;
    b.rows = kRows;
    const std::uint32_t kept = 1 + Pick(kRows);
    if (!packed.Pass(a, kept, false, s) || !apart.Pass(b, kept, true, s))
      return;
    auto want = bare.Get();
    for (std::size_t i = 0; i < want.size(); ++i)
      want[i] /= 1.F + std::exp(-gate[i]);
    const auto got_codes = codes.Get();
    const auto got_scales = scales.Get();
    const auto got_blocks = blocks.Get();
    bool same = true;
    for (std::size_t i = 0; i < got_scales.size(); ++i) {
      const std::int8_t* block = &got_blocks[i * 36];
      same &=
          std::equal(&got_codes[i * 32], &got_codes[i * 32] + 32, block + 4);
    }
    ++cases;
    const double off = Apart(out.Get(), want);
    if (!(off < kClose) || !same) {
      ++failures;
      std::printf(
          "FAIL: %u heads, other forms, round %d: out %.1e, blocks %d\n",
          layer.shape.heads, round, off, same);
    }
  }
  packed.Settle(s);
  auto settle = apart.Rows();
  settle.conv_by_row = true;
  sh::LaunchRecurrentSettle(settle, s);
  CHECK_HIP(hipStreamSynchronize(s));
  const auto want_conv = packed.conv.Get();
  const auto got_conv = apart.conv.Get();
  bool conv = true;
  for (std::size_t c = 0; c < qkv; ++c) {
    for (std::size_t k = 1; k < 4; ++k)
      conv &= got_conv[(k - 1) * qkv + c] == want_conv[c * 4 + k];
  }
  ++cases;
  if (!conv || !Same(packed.state.Get(), apart.state.Get())) {
    ++failures;
    std::printf("FAIL: %u heads, other forms written back: conv %d\n",
                layer.shape.heads, conv);
  }
}

void Bench(const Layer& layer, hipStream_t s) {
  const auto& shape = layer.shape;
  constexpr std::uint32_t kMost = 8;
  Device<float> qkv(Values(kMost * layer.qkv, 0.9F));
  Device<float> alpha(Values(kMost * shape.stride, 0.7F));
  Device<float> gate(Values(kMost * layer.inner, 2.F));
  Device<float> out(kMost * layer.inner), mixed(kMost * layer.qkv),
      conv(layer.qkv * 4), scales(kMost * layer.inner / 32);
  Device<std::int8_t> codes(kMost * layer.inner);
  // A pass reads the state of one layer after the other, so none is in a cache
  // when its turn comes.
  const std::size_t tile = shape.heads * kDim * kDim;
  const std::size_t layers = std::max<std::size_t>(1, (64U << 20U) / 4 / tile);
  Device<float> before(layers * tile), after(layers * tile);
  CHECK_HIP(hipMemset(before.p, 0, layers * tile * sizeof(float)));
  CHECK_HIP(hipDeviceSynchronize());
  std::size_t turn = 0;
  const auto next = [&] {
    turn = (turn + 1) % layers;
    return turn * tile;
  };
  Device<float> log(
      Values(static_cast<std::size_t>(g_slots) * layer.qkv, 0.9F));
  Device<float> learned(
      Values(sh::kRecurrentLogRows *
                 sh::RecurrentLogStride(shape.key_heads, shape.heads),
             0.01F));
  const auto one = [&](std::uint32_t rows, const sh::RecurrentPlace& place) {
    return sh::RecurrentRows{.qkv = qkv.p,
                             .alpha = alpha.p,
                             .beta = alpha.p,
                             .alpha_stride = shape.stride,
                             .gate = gate.p,
                             .out = out.p,
                             .codes = codes.p,
                             .scales = scales.p,
                             .rows = rows,
                             .conv = layer.conv.p,
                             .decay = layer.decay.p,
                             .step = layer.step.p,
                             .norm = layer.norm.p,
                             .key_heads = shape.key_heads,
                             .heads = shape.heads,
                             .qkv_size = layer.qkv,
                             .conv_state = conv.p,
                             .state = before.p + next(),
                             .log_qkv = log.p,
                             .log_learned = learned.p,
                             .place = place,
                             .slots = g_slots};
  };
  const auto time = [&](const auto& run) {
    double best = 1e9;
    for (int round = 0; round < 9; ++round) {
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 100; ++i)
        run();
      CHECK_HIP(hipStreamSynchronize(s));
      best = std::min(best, std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - start)
                                    .count() /
                                100);
    }
    return best;
  };
  for (const std::uint32_t rows : {1U, 2U, 3U, 5U, 8U}) {
    const double apart = time([&] {
      const std::size_t at = next();
      sh::LaunchSSMConvRecurrenceRows(
          qkv.p, layer.conv.p,
          {layer.conv0.p, conv.p, before.p + at, after.p + at}, mixed.p,
          alpha.p, alpha.p, layer.decay.p, layer.step.p, layer.norm.p, gate.p,
          out.p, 0, layer.qkv, shape.key_heads, shape.heads, kDim, kDim, rows,
          shape.stride, layer.inner, s);
      (void)superroc_fp4_quant_q8(out.p, static_cast<int>(layer.inner),
                                  SUPERROC_FP4_Q8_SLOT_FFN_X, s);
    });
    std::printf("%u heads, %u rows: apart %.1f us, as one", shape.heads, rows,
                apart);
    struct Form {
      const char* name;
      sh::RecurrentPlace place;
    };
    for (const Form& form :
         {Form{"", {96, 96, 96}}, Form{"after 8", {104, 96, 0}},
          Form{"across", {111, 96, 0}}, Form{"written", {112, 96, 0}},
          Form{"both", {119, 96, 0}}}) {
      const double us = time(
          [&] { (void)sh::TryLaunchRecurrentRows(one(rows, form.place), s); });
      const Device<sh::RecurrentPlace> live(std::vector{form.place});
      const double recorded = time([&] {
        auto pass = one(rows, form.place);
        pass.live = live.p;
        (void)sh::TryLaunchRecurrentRows(pass, s);
      });
      std::printf(" %s %.1f (%.1f)", form.name, us, recorded);
    }
    std::printf("\n");
  }
  std::printf(
      "%u heads, 16 rows written back: %.1f us\n", shape.heads,
      time([&] { sh::LaunchRecurrentSettle(one(1, {112, 96, 96}), s); }));
}

}  // namespace

int main() {
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  for (const std::uint32_t slots : {16U, 64U}) {
    g_slots = slots;
    for (const Shape& shape :
         {Shape{16, 32, 32}, Shape{16, 48, 96}, Shape{8, 8, 8}}) {
      const Layer layer(shape);
      Check(layer, 0, 4, s);
      Check(layer, 13, 8, s);
      Check(layer, 40961, 8, s);
      Check(layer, 40975, 3, s);
      for (const std::uint32_t start : {0U, 5U, 4096U, 40967U})
        CheckPasses(layer, start, s);
      CheckForms(layer, s);
      Bench(layer, s);
    }
  }
  sh::RecurrentRows none;
  if (sh::TryLaunchRecurrentRows(none, s)) {
    std::printf("FAIL: an empty pass was taken\n");
    ++failures;
  }
  CHECK_HIP(hipStreamDestroy(s));
  std::printf("recurrent rows: %d cases, %d failures\n", cases, failures);
  return failures == 0 ? 0 : 1;
}
