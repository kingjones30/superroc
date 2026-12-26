// Ling's chunked prompt recurrence on the GPU against the token-by-token rule
// in double precision: two passes of uneven length that carry the state, so
// chunk edges, a part chunk and the convolution history are all covered.
// The established F32 kernels run on the same inputs for comparison.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

#include "src/models/ling3/kernels/ling3_kda.hpp"
#include "tests/models/ling3/guarded_upload.hpp"

namespace {

constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kInner = kHeads * kDim;
constexpr int kPasses[2] = {53, 70};

int failures = 0;
void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

using guarded::Release;
using guarded::Upload;
template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  if (hipDeviceSynchronize() != hipSuccess ||
      hipMemcpy(host.data(), device, count * sizeof(T),
                hipMemcpyDeviceToHost) != hipSuccess) {
    std::printf("FAIL device copy\n");
    std::exit(1);
  }
  return host;
}

struct Inputs {
  std::vector<float> q, k, v, f, g, beta;
};
struct Fixed {
  std::vector<float> wq, wk, wv, a_exp, dt, norm;
};

std::vector<float> Random(std::mt19937& rng, std::size_t count, float mean,
                          float spread) {
  std::normal_distribution<float> normal(mean, spread);
  std::vector<float> x(count);
  for (float& value : x)
    value = normal(rng);
  return x;
}

double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

// The rule itself, one token at a time. conv [3][kInner][3], ssm
// [kHeads][kDim value][kDim key].
std::vector<double> Reference(const Inputs& in, const Fixed& w, int n,
                              std::vector<double>* conv,
                              std::vector<double>* ssm) {
  std::vector<double> out(static_cast<std::size_t>(n) * kInner);
  for (int t = 0; t < n; ++t) {
    std::vector<double> stream[3];
    const std::vector<float>* raw[3] = {&in.q, &in.k, &in.v};
    const std::vector<float>* taps[3] = {&w.wq, &w.wk, &w.wv};
    for (int s = 0; s < 3; ++s) {
      stream[s].resize(kInner);
      for (std::size_t c = 0; c < kInner; ++c) {
        double* h =
            conv->data() + (static_cast<std::size_t>(s) * kInner + c) * 3;
        const double x = static_cast<double>(
            (*raw[s])[static_cast<std::size_t>(t) * kInner + c]);
        const float* tap = taps[s]->data() + c * 4;
        const double sum = static_cast<double>(tap[0]) * h[0] +
                           static_cast<double>(tap[1]) * h[1] +
                           static_cast<double>(tap[2]) * h[2] +
                           static_cast<double>(tap[3]) * x;
        stream[s][c] = sum * Sigmoid(sum);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x;
      }
    }
    for (int head = 0; head < kHeads; ++head) {
      const std::size_t at = static_cast<std::size_t>(head) * kDim;
      double qq = 0, kk = 0;
      for (std::size_t i = 0; i < kDim; ++i) {
        qq += stream[0][at + i] * stream[0][at + i];
        kk += stream[1][at + i] * stream[1][at + i];
      }
      std::vector<double> q(kDim), k(kDim), decay(kDim), o(kDim);
      for (std::size_t i = 0; i < kDim; ++i) {
        q[i] = stream[0][at + i] / std::sqrt(std::max(qq, 1e-12));
        k[i] = stream[1][at + i] / std::sqrt(std::max(kk, 1e-12));
        const std::size_t row = static_cast<std::size_t>(t) * kInner + at + i;
        decay[i] = std::exp(
            -5.0 * Sigmoid((static_cast<double>(in.f[row]) +
                            static_cast<double>(w.dt[at + i])) *
                           static_cast<double>(
                               w.a_exp[static_cast<std::size_t>(head)])));
      }
      const double beta = Sigmoid(static_cast<double>(
          in.beta[static_cast<std::size_t>(t * kHeads + head)]));
      double square = 0;
      for (std::size_t j = 0; j < kDim; ++j) {
        double* s = ssm->data() + (at + j) * kDim;
        double kv = 0;
        for (std::size_t i = 0; i < kDim; ++i) {
          s[i] *= decay[i];
          kv += s[i] * k[i];
        }
        const double step = beta * (stream[2][at + j] - kv);
        for (std::size_t i = 0; i < kDim; ++i) {
          s[i] += k[i] * step;
          o[j] += s[i] * q[i];
        }
        o[j] /= std::sqrt(128.0);
        square += o[j] * o[j];
      }
      const double r = 1.0 / std::sqrt(square / kDim + 1e-6);
      for (std::size_t j = 0; j < kDim; ++j) {
        const std::size_t row = static_cast<std::size_t>(t) * kInner + at + j;
        out[row] = o[j] * r * static_cast<double>(w.norm[j]) *
                   Sigmoid(static_cast<double>(in.g[row]));
      }
    }
  }
  return out;
}

// Root mean square of the difference in parts of the reference's.
template<typename T, typename F>
double Off(const std::vector<T>& got, const std::vector<double>& want,
           F&& value) {
  double diff = 0, size = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(value(got[i])) - want[i];
    diff += std::isfinite(d) ? d * d : 1e30;
    size += want[i] * want[i];
  }
  return size > 0 ? std::sqrt(diff / size) : 1e30;
}

}  // namespace

// --time: milliseconds of one layer's whole block over a pass, the forms in
// turn on the same inputs: the token-by-token scan, the scan with its key axis
// over the lanes (both tiles) and the chunked launch. No checks.
void Time(const ling3::KdaShape& shape, const ling3::KdaScalars& scalars,
          const ling3::KdaWeights& w, const ling3::KdaState& st) {
  constexpr int kForms = 4, kRounds = 15;
  const char* const names[kForms] = {"token by token", "keys over lanes, 8x16",
                                     "keys over lanes, 16x8",
                                     "16 tokens in one launch"};
  std::mt19937 rng(31);
  for (const int n : {512, 2048}) {
    const std::size_t rows = static_cast<std::size_t>(n) * kInner;
    float* in[5];
    __half* half[5];
    for (int i = 0; i < 5; ++i) {
      const std::vector<float> x = Random(rng, rows, 0.0F, 1.0F);
      std::vector<__half> h(rows);
      std::transform(x.begin(), x.end(), h.begin(),
                     [](float v) { return __float2half(v); });
      in[i] = Upload(x);
      half[i] = Upload(h);
    }
    float* beta =
        Upload(Random(rng, static_cast<std::size_t>(n) * kHeads, 0.5F, 1.0F));
    __half* out = Upload(std::vector<__half>(rows));
    float* t[6];
    for (float*& p : t)
      p = Upload(std::vector<float>(rows));
    ling3::KdaInputs wide;
    wide.q = ling3::make_view(in[0], kInner, n);
    wide.k = ling3::make_view(in[1], kInner, n);
    wide.v = ling3::make_view(in[2], kInner, n);
    wide.f = ling3::make_view(in[3], kInner, n);
    wide.g2 = ling3::make_view(in[4], kInner, n);
    wide.beta = ling3::make_view(beta, kHeads, n);
    wide.n_tokens = n;
    wide.n_seqs = 1;
    const ling3::KdaHalfInputs narrow{half[0], half[1], half[2], half[3],
                                      half[4], beta,    n};
    const auto view = [&](float* p) { return ling3::make_view(p, kInner, n); };
    const auto run = [&](int form) {
      if (form == 0) {
        ling3::kda_forward(shape, scalars, w, wide, st, view(t[5]), nullptr);
      } else if (form == 3) {
        if (!ling3::kda_forward_chunked(shape, scalars, w, narrow, st, out,
                                        nullptr))
          Check(false, "chunked launch");
      } else {
        const ling3::View bv = ling3::make_view(t[4], kHeads, n);
        ling3::kda_conv_silu_qkv(shape, wide.q, wide.k, wide.v, view(t[0]),
                                 view(t[1]), view(t[2]), w.conv_wq, w.conv_wk,
                                 w.conv_wv, st.conv_state, n, 1, nullptr);
        ling3::kda_gate_beta(shape, scalars, w, wide.f, wide.beta, view(t[3]),
                             bv, n, 1, nullptr, true);
        ling3::kda_l2_norm(shape, scalars.l2_eps, view(t[0]), view(t[0]), n, 1,
                           nullptr);
        ling3::kda_l2_norm(shape, scalars.l2_eps, view(t[1]), view(t[1]), n, 1,
                           nullptr);
        ling3::kda_scan2(form - 1, shape, scalars, view(t[0]), view(t[1]),
                         view(t[3]), view(t[2]), bv, view(t[5]), st.ssm_state,
                         n, 1, nullptr);
        ling3::kda_out_norm_gate(shape, scalars, w, view(t[5]), wide.g2,
                                 view(t[5]), n, 1, nullptr);
      }
    };
    std::vector<double> ms[kForms];
    for (int round = -2; round < kRounds; ++round) {
      for (int i = 0; i < kForms; ++i) {
        const int form = (i + (round & 3)) % kForms;
        (void)hipDeviceSynchronize();
        const auto from = std::chrono::steady_clock::now();
        run(form);
        (void)hipDeviceSynchronize();
        if (round >= 0) {
          ms[form].push_back(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - from)
                                 .count());
        }
      }
    }
    for (int form = 0; form < kForms; ++form) {
      std::sort(ms[form].begin(), ms[form].end());
      std::printf("TIME %4d tokens %-24s %7.3f ms (%.3f to %.3f)\n", n,
                  names[form], ms[form][kRounds / 2], ms[form].front(),
                  ms[form].back());
    }
    for (int i = 0; i < 5; ++i) {
      Release(in[i]);
      Release(half[i]);
    }
    for (float* p : t)
      Release(p);
    Release(beta);
    Release(out);
  }
}

int main(int argc, char** argv) {
  std::mt19937 rng(30);
  Fixed w;
  w.wq = Random(rng, std::size_t{4} * kInner, 0.25F, 0.3F);
  w.wk = Random(rng, std::size_t{4} * kInner, 0.25F, 0.3F);
  w.wv = Random(rng, std::size_t{4} * kInner, 0.25F, 0.3F);
  w.a_exp = Random(rng, kHeads, 1.0F, 0.2F);
  // Decays from nearly one to nearly nothing.
  w.dt = Random(rng, kInner, -3.0F, 2.5F);
  w.norm = Random(rng, kDim, 1.0F, 0.2F);
  ling3::KdaWeights weights;
  weights.conv_wq = Upload(w.wq);
  weights.conv_wk = Upload(w.wk);
  weights.conv_wv = Upload(w.wv);
  weights.a_exp = Upload(w.a_exp);
  weights.dt_bias = Upload(w.dt);
  weights.o_norm = Upload(w.norm);

  const std::vector<float> conv0 =
      Random(rng, std::size_t{9} * kInner, 0.0F, 1.0F);
  const std::vector<float> ssm0 =
      Random(rng, std::size_t{kInner} * kDim, 0.0F, 0.3F);
  std::vector<double> conv(conv0.begin(), conv0.end());
  std::vector<double> ssm(ssm0.begin(), ssm0.end());
  const ling3::KdaShape shape;
  const ling3::KdaScalars scalars;
  ling3::KdaState chunked, serial;
  chunked.conv_state = Upload(conv0);
  chunked.ssm_state = Upload(ssm0);
  serial.conv_state = Upload(conv0);
  serial.ssm_state = Upload(ssm0);

  if (argc > 1 && std::string_view(argv[1]) == "--time") {
    Time(shape, scalars, weights, chunked);
    return failures == 0 ? 0 : 1;
  }

  for (const int n : kPasses) {
    const std::size_t rows = static_cast<std::size_t>(n) * kInner;
    Inputs in;
    in.q = Random(rng, rows, 0.0F, 1.0F);
    in.k = Random(rng, rows, 0.0F, 1.0F);
    in.v = Random(rng, rows, 0.0F, 2.0F);
    in.f = Random(rng, rows, 0.0F, 1.0F);
    in.g = Random(rng, rows, 0.0F, 1.5F);
    in.beta = Random(rng, static_cast<std::size_t>(n) * kHeads, 0.5F, 1.0F);
    const std::vector<double> want = Reference(in, w, n, &conv, &ssm);

    ling3::KdaInputs ki;
    ki.q = ling3::make_view(Upload(in.q), kInner, n);
    ki.k = ling3::make_view(Upload(in.k), kInner, n);
    ki.v = ling3::make_view(Upload(in.v), kInner, n);
    ki.f = ling3::make_view(Upload(in.f), kInner, n);
    ki.g2 = ling3::make_view(Upload(in.g), kInner, n);
    ki.beta = ling3::make_view(Upload(in.beta), kHeads, n);
    ki.n_tokens = n;
    ki.n_seqs = 1;
    __half* out = Upload(std::vector<__half>(rows));
    float* plain = Upload(std::vector<float>(rows));
    char what[160];
    Check(ling3::kda_forward_chunked(shape, scalars, weights, ki, chunked, out,
                                     nullptr),
          "chunked launch");
    ling3::kda_forward(shape, scalars, weights, ki, serial,
                       ling3::make_view(plain, kInner, n), nullptr);
    const auto same = [](float x) { return x; };
    const auto wide = [](__half x) { return __half2float(x); };
    const double outputs = Off(Download(out, rows), want, wide);
    const double outputs_f32 = Off(Download(plain, rows), want, same);
    std::snprintf(what, sizeof(what),
                  "%d tokens: outputs off by %.2e of their size (1e-3 allowed; "
                  "F32 kernels %.2e)",
                  n, outputs, outputs_f32);
    Check(outputs <= 1e-3, what);
    const double state =
        Off(Download(chunked.ssm_state, ssm.size()), ssm, same);
    const double state_f32 =
        Off(Download(serial.ssm_state, ssm.size()), ssm, same);
    std::snprintf(what, sizeof(what),
                  "%d tokens: state off by %.2e (1e-3 allowed; F32 kernels "
                  "%.2e)",
                  n, state, state_f32);
    Check(state <= 1e-3, what);
    Check(Off(Download(chunked.conv_state, conv.size()), conv, same) < 1e-7,
          "the convolution history holds the last three samples");
  }
  // The same numbers through F16 projections: eighths, exact in F16.
  {
    constexpr int kTokens = 41;
    const std::size_t rows = static_cast<std::size_t>(kTokens) * kInner;
    std::vector<float> x[5];
    std::vector<__half> hx[5];
    for (int i = 0; i < 5; ++i) {
      x[i] = Random(rng, rows, 0.0F, 1.0F);
      for (float& value : x[i]) {
        value = std::round(value * 8.0F) / 8.0F;
        hx[i].push_back(__float2half(value));
      }
    }
    const float* beta =
        Upload(Random(rng, std::size_t{kTokens} * kHeads, 0.5F, 1.0F));
    ling3::KdaState a, b;
    a.conv_state = Upload(conv0);
    a.ssm_state = Upload(ssm0);
    b.conv_state = Upload(conv0);
    b.ssm_state = Upload(ssm0);
    ling3::KdaInputs wide;
    wide.q = ling3::make_view(Upload(x[0]), kInner, kTokens);
    wide.k = ling3::make_view(Upload(x[1]), kInner, kTokens);
    wide.v = ling3::make_view(Upload(x[2]), kInner, kTokens);
    wide.f = ling3::make_view(Upload(x[3]), kInner, kTokens);
    wide.g2 = ling3::make_view(Upload(x[4]), kInner, kTokens);
    wide.beta = ling3::make_view(beta, kHeads, kTokens);
    wide.n_tokens = kTokens;
    wide.n_seqs = 1;
    ling3::KdaHalfInputs half;
    half.q = Upload(hx[0]);
    half.k = Upload(hx[1]);
    half.v = Upload(hx[2]);
    half.f = Upload(hx[3]);
    half.g2 = Upload(hx[4]);
    half.beta = beta;
    half.n_tokens = kTokens;
    __half* out_a = Upload(std::vector<__half>(rows));
    __half* out_b = Upload(std::vector<__half>(rows));
    const bool ran = ling3::kda_forward_chunked(shape, scalars, weights, wide,
                                                a, out_a, nullptr) &&
                     ling3::kda_forward_chunked(shape, scalars, weights, half,
                                                b, out_b, nullptr);
    const auto value = [](__half v) { return __half2float(v); };
    const auto equal = [&](const std::vector<__half>& p,
                           const std::vector<__half>& q) {
      return std::equal(p.begin(), p.end(), q.begin(), [&](__half u, __half v) {
        return value(u) == value(v);
      });
    };
    Check(ran && equal(Download(out_a, rows), Download(out_b, rows)) &&
              Download(a.ssm_state, ssm.size()) ==
                  Download(b.ssm_state, ssm.size()) &&
              Download(a.conv_state, conv.size()) ==
                  Download(b.conv_state, conv.size()),
          "F16 projections with the same values give the same bits");
  }
  // Refusals: too few tokens, the other gate sign.
  ling3::KdaInputs none;
  none.n_tokens = 2;
  Check(!ling3::kda_forward_chunked(shape, scalars, weights, none, chunked,
                                    nullptr, nullptr),
        "two tokens are refused");
  Check(guarded::AllIntact(), "nothing is written behind a buffer");
  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
}
