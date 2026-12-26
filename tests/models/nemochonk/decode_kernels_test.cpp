// Single-token fused delta-rule kernels against the plain-loop CPU contract
// reference (f64 accumulators). Several tokens run as consecutive single-token
// steps through the carried conv and delta state; the fused outputs must match
// the whole-token reference, and the fused pair must match the separate
// launchers it replaces.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/decode.hpp"
#include "src/models/nemochonk/kernels/rocm/gdp.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace rocm = superroc::models::nemochonk::rocm;

namespace {

constexpr int kHeads = rocm::kGdpHeads;
constexpr int kKeyDim = rocm::kGdpKeyDim;
constexpr int kValueDim = rocm::kGdpValueDim;
constexpr int kSteps = rocm::kGdpSubSteps;
constexpr int kTaps = rocm::kGdpConvTaps;
constexpr int kChannels = rocm::kGdpChannels;
constexpr int kQWidth = rocm::kGdpQWidth;
constexpr int kKOffset = rocm::kGdpKOffset;
constexpr int kVOffset = rocm::kGdpVOffset;
constexpr int kGateWidth = rocm::kGdpGateWidth;
constexpr int kBetaWidth = rocm::kGdpBetaWidth;
constexpr std::size_t kState =
    static_cast<std::size_t>(kHeads) * kKeyDim * kValueDim;
constexpr double kTolerance = 1e-3;
constexpr double kNormBar = 2e-3;
constexpr double kNormBarEpi = 3e-3;
// Fused against the separate launchers: same arithmetic, so only rounding
// differences are allowed.
constexpr double kSameBar = 1e-4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }
  void Upload(const std::vector<T>& host) {
    if (host.size() != count_) {
      throw std::runtime_error("upload size mismatch");
    }
    CheckHip(hipMemcpy(data_, host.data(), bytes(), hipMemcpyHostToDevice),
             "hipMemcpy H2D");
  }
  std::vector<T> Download() const {
    std::vector<T> host(count_);
    CheckHip(hipMemcpy(host.data(), data_, bytes(), hipMemcpyDeviceToHost),
             "hipMemcpy D2H");
    return host;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

double Silu(double x) {
  return x / (1.0 + std::exp(-x));
}
double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}
double Softplus(double x) {
  return x > 20.0 ? x : std::log1p(std::exp(x));
}

struct Inputs {
  std::vector<float> x;
  std::vector<float> weight;
  std::vector<float> conv_state;
  std::vector<float> beta_in;
  std::vector<float> alpha_in;
  std::vector<float> dt_b;
  std::vector<float> ssm_a;
  std::vector<float> delta_state;
  std::vector<float> gate;
  std::vector<float> norm_w;
};

Inputs MakeInputs(int tokens, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> positive(0.5, 1.5);
  Inputs in;
  auto fill = [&](std::size_t count, double scale) {
    std::vector<float> v(count);
    for (auto& value : v) {
      value = static_cast<float>(normal(rng) * scale);
    }
    return v;
  };
  in.x = fill(static_cast<std::size_t>(tokens) * kChannels, 1.0);
  in.weight = fill(static_cast<std::size_t>(kChannels) * kTaps, 0.5);
  in.conv_state = fill(static_cast<std::size_t>(kTaps - 1) * kChannels, 0.5);
  in.beta_in = fill(static_cast<std::size_t>(tokens) * kBetaWidth, 1.0);
  in.alpha_in = fill(static_cast<std::size_t>(tokens) * kHeads, 0.5);
  in.dt_b = fill(kHeads, 0.2);
  in.ssm_a.resize(kHeads);
  for (auto& value : in.ssm_a) {
    value = static_cast<float>(-positive(rng));
  }
  in.delta_state = fill(kState, 0.5);
  in.gate = fill(static_cast<std::size_t>(tokens) * kGateWidth, 1.0);
  in.norm_w.resize(kGateWidth);
  for (auto& value : in.norm_w) {
    value = static_cast<float>(positive(rng));
  }
  return in;
}

struct CpuOutputs {
  std::vector<double> mixed;
  std::vector<double> conv_state;
  std::vector<double> beta;
  std::vector<double> g;
  std::vector<double> state;
  std::vector<double> epi;
};

CpuOutputs CpuLayer(const Inputs& in, int tokens) {
  CpuOutputs out;
  out.mixed.assign(static_cast<std::size_t>(tokens) * kChannels, 0.0);
  out.beta.assign(static_cast<std::size_t>(tokens) * kBetaWidth, 0.0);
  out.g.assign(static_cast<std::size_t>(tokens) * kHeads, 0.0);
  out.epi.assign(static_cast<std::size_t>(tokens) * kGateWidth, 0.0);
  std::vector<double> conv_state(in.conv_state.begin(), in.conv_state.end());
  std::vector<double> state(in.delta_state.begin(), in.delta_state.end());
  for (int c = 0; c < kChannels; ++c) {
    for (int t = 0; t < tokens; ++t) {
      double acc = 0.0;
      for (int k = 0; k < kTaps; ++k) {
        const int ti = t - (kTaps - 1) + k;
        const double value =
            ti >= 0 ? in.x[static_cast<std::size_t>(ti) * kChannels + c]
                    : conv_state[(ti + kTaps - 1) * kChannels + c];
        acc += static_cast<double>(in.weight[c * kTaps + k]) * value;
      }
      out.mixed[static_cast<std::size_t>(t) * kChannels + c] = Silu(acc);
    }
    std::vector<double> next(kTaps - 1);
    for (int r = 0; r < kTaps - 1; ++r) {
      const int ti = tokens - (kTaps - 1) + r;
      next[r] = ti >= 0 ? in.x[static_cast<std::size_t>(ti) * kChannels + c]
                        : conv_state[(ti + kTaps - 1) * kChannels + c];
    }
    for (int r = 0; r < kTaps - 1; ++r) {
      conv_state[r * kChannels + c] = next[r];
    }
  }
  out.conv_state = conv_state;
  auto normalise = [&](int t, int offset) {
    double sum = 0.0;
    double* row = &out.mixed[static_cast<std::size_t>(t) * kChannels + offset];
    for (int i = 0; i < kKeyDim; ++i) {
      sum += row[i] * row[i];
    }
    const double scale = 1.0 / std::sqrt(sum + 1e-6);
    for (int i = 0; i < kKeyDim; ++i) {
      row[i] *= scale;
    }
  };
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      normalise(t, h * kKeyDim);
      for (int s = 0; s < kSteps; ++s) {
        normalise(t, kKOffset + s * kQWidth + h * kKeyDim);
      }
      const std::size_t at = static_cast<std::size_t>(t) * kBetaWidth + h;
      for (int s = 0; s < kSteps; ++s) {
        out.beta[at + s * kHeads] = Sigmoid(in.beta_in[at + s * kHeads]);
      }
      out.g[static_cast<std::size_t>(t) * kHeads + h] =
          Softplus(static_cast<double>(
                       in.alpha_in[static_cast<std::size_t>(t) * kHeads + h]) +
                   in.dt_b[h]) *
          in.ssm_a[h];
    }
  }
  const double inv_sqrt_key = 1.0 / std::sqrt(static_cast<double>(kKeyDim));
  for (int t = 0; t < tokens; ++t) {
    const double* row = &out.mixed[static_cast<std::size_t>(t) * kChannels];
    for (int h = 0; h < kHeads; ++h) {
      const double decay =
          std::exp(out.g[static_cast<std::size_t>(t) * kHeads + h]);
      double* S = &state[static_cast<std::size_t>(h) * kValueDim * kKeyDim];
      for (int s = 0; s < kSteps; ++s) {
        const double* k = row + kKOffset + s * kQWidth + h * kKeyDim;
        const double* v =
            row + kVOffset + s * kHeads * kValueDim + h * kValueDim;
        const double beta =
            out.beta[static_cast<std::size_t>(t) * kBetaWidth + s * kHeads + h];
        for (int j = 0; j < kValueDim; ++j) {
          double u = 0.0;
          for (int i = 0; i < kKeyDim; ++i) {
            if (s == 0) {
              S[static_cast<std::size_t>(j) * kKeyDim + i] *= decay;
            }
            u += S[static_cast<std::size_t>(j) * kKeyDim + i] * k[i];
          }
          const double delta = (v[j] - u) * beta;
          for (int i = 0; i < kKeyDim; ++i) {
            S[static_cast<std::size_t>(j) * kKeyDim + i] += k[i] * delta;
          }
        }
      }
      const double* q = row + h * kKeyDim;
      std::vector<double> o(kValueDim);
      for (int j = 0; j < kValueDim; ++j) {
        double acc = 0.0;
        for (int i = 0; i < kKeyDim; ++i) {
          acc += S[static_cast<std::size_t>(j) * kKeyDim + i] * q[i];
        }
        o[j] = acc * inv_sqrt_key;
      }
      const std::size_t gate_base =
          static_cast<std::size_t>(t) * kGateWidth + h * kValueDim;
      double mean = 0.0;
      std::vector<double> value(kValueDim);
      for (int j = 0; j < kValueDim; ++j) {
        value[j] = o[j] * Silu(in.gate[gate_base + j]);
        mean += value[j] * value[j];
      }
      const double norm_scale = 1.0 / std::sqrt(mean / kValueDim + 1e-5);
      for (int j = 0; j < kValueDim; ++j) {
        out.epi[gate_base + j] =
            value[j] * norm_scale * in.norm_w[h * kValueDim + j];
      }
    }
  }
  out.state = state;
  return out;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<double>& want) {
  if (got.size() != want.size()) {
    throw std::runtime_error("comparison size mismatch");
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double error = std::abs(static_cast<double>(got[i]) - want[i]);
    worst = std::max(worst, OrInf(error / std::max(1e-3, std::abs(want[i]))));
  }
  return worst;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& want) {
  if (got.size() != want.size()) {
    throw std::runtime_error("comparison size mismatch");
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double error =
        std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    worst = std::max(
        worst,
        OrInf(error / std::max(1e-3, std::abs(static_cast<double>(want[i])))));
  }
  return worst;
}

double NormRowWorst(const std::vector<float>& got,
                    const std::vector<double>& want, int row_values) {
  if (got.size() != want.size() || row_values <= 0 ||
      got.size() % static_cast<std::size_t>(row_values) != 0) {
    throw std::runtime_error("norm comparison size mismatch");
  }
  double worst = 0.0;
  for (std::size_t base = 0; base < got.size();
       base += static_cast<std::size_t>(row_values)) {
    double diff2 = 0.0;
    double ref2 = 0.0;
    for (int i = 0; i < row_values; ++i) {
      const double g = static_cast<double>(got[base + i]);
      const double c = want[base + i];
      const double d = g - c;
      diff2 += d * d;
      ref2 += c * c;
    }
    worst = std::max(worst,
                     OrInf(std::sqrt(diff2) / std::max(std::sqrt(ref2), 1e-6)));
  }
  return worst;
}

struct GpuOutputs {
  std::vector<float> mixed;
  std::vector<float> conv_state;
  std::vector<float> beta;
  std::vector<float> g;
  std::vector<float> state;
  std::vector<float> epi;
};

// Runs `tokens` single-token steps. When `fused` is true the two fused
// launchers run; otherwise the four separate launchers run per token.
GpuOutputs RunSteps(const Inputs& in, int tokens, bool fused) {
  HipBuffer<float> d_x(in.x.size());
  HipBuffer<float> d_weight(in.weight.size());
  HipBuffer<float> d_conv(in.conv_state.size());
  HipBuffer<float> d_mixed(static_cast<std::size_t>(tokens) * kChannels);
  HipBuffer<float> d_conved(kChannels);
  HipBuffer<float> d_beta_in(in.beta_in.size());
  HipBuffer<float> d_alpha_in(in.alpha_in.size());
  HipBuffer<float> d_dt_b(in.dt_b.size());
  HipBuffer<float> d_a(in.ssm_a.size());
  HipBuffer<float> d_beta(in.beta_in.size());
  HipBuffer<float> d_g(in.alpha_in.size());
  HipBuffer<float> d_state(in.delta_state.size());
  HipBuffer<float> d_o(kHeads * kValueDim);
  HipBuffer<float> d_gate(in.gate.size());
  HipBuffer<float> d_norm_w(in.norm_w.size());
  HipBuffer<float> d_epi(in.gate.size());
  d_x.Upload(in.x);
  d_weight.Upload(in.weight);
  d_conv.Upload(in.conv_state);
  d_beta_in.Upload(in.beta_in);
  d_alpha_in.Upload(in.alpha_in);
  d_dt_b.Upload(in.dt_b);
  d_a.Upload(in.ssm_a);
  d_state.Upload(in.delta_state);
  d_gate.Upload(in.gate);
  d_norm_w.Upload(in.norm_w);

  for (int t = 0; t < tokens; ++t) {
    const std::size_t x_at = static_cast<std::size_t>(t) * kChannels;
    const std::size_t b_at = static_cast<std::size_t>(t) * kBetaWidth;
    const std::size_t a_at = static_cast<std::size_t>(t) * kHeads;
    const std::size_t gate_at = static_cast<std::size_t>(t) * kGateWidth;
    bool ok = true;
    if (fused) {
      float* row = d_mixed.get() + x_at;
      ok = rocm::GdpFrontFused(d_x.get() + x_at, d_weight.get(), d_conv.get(),
                               row, d_beta_in.get() + b_at,
                               d_alpha_in.get() + a_at, d_dt_b.get(), d_a.get(),
                               d_beta.get() + b_at, d_g.get() + a_at, nullptr);
      ok = ok && rocm::GdpRecurrentEpilogue(
                     row, d_beta.get() + b_at, d_g.get() + a_at, d_state.get(),
                     d_gate.get() + gate_at, d_norm_w.get(),
                     d_epi.get() + gate_at, nullptr);
    } else {
      rocm::GdpConvSiluLauncher(d_x.get() + x_at, d_weight.get(), d_conv.get(),
                                d_conved.get(), d_conv.get(), 1, nullptr);
      rocm::GdpPrepLauncher(d_conved.get(), d_beta_in.get() + b_at,
                            d_alpha_in.get() + a_at, d_dt_b.get(), d_a.get(),
                            d_beta.get() + b_at, d_g.get() + a_at, 1, nullptr);
      rocm::GdpRecurrentLauncher(d_conved.get(), d_beta.get() + b_at,
                                 d_g.get() + a_at, d_state.get(), d_o.get(), 1,
                                 nullptr);
      rocm::GdpEpilogueLauncher(d_o.get(), d_gate.get() + gate_at,
                                d_norm_w.get(), d_epi.get() + gate_at, 1,
                                nullptr);
      CheckHip(hipDeviceSynchronize(), "sync separate");
      // The fused path's mixed row is the normalised conv output; copy the
      // separate path's row back for the same comparison.
      CheckHip(hipMemcpy(d_mixed.get() + x_at, d_conved.get(),
                         kChannels * sizeof(float), hipMemcpyDeviceToDevice),
               "copy mixed row");
    }
    if (!ok) {
      throw std::runtime_error("fused launch returned false");
    }
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  GpuOutputs out;
  out.mixed = d_mixed.Download();
  out.conv_state = d_conv.Download();
  out.beta = d_beta.Download();
  out.g = d_g.Download();
  out.state = d_state.Download();
  out.epi = d_epi.Download();
  return out;
}

bool RunCase(int tokens, std::uint32_t seed) {
  const Inputs in = MakeInputs(tokens, seed);
  const CpuOutputs cpu = CpuLayer(in, tokens);
  const GpuOutputs fused = RunSteps(in, tokens, true);

  const double e_mixed = MaxRelativeError(fused.mixed, cpu.mixed);
  const double e_conv = MaxRelativeError(fused.conv_state, cpu.conv_state);
  const double e_beta = MaxRelativeError(fused.beta, cpu.beta);
  const double e_g = MaxRelativeError(fused.g, cpu.g);
  const double n_state = NormRowWorst(fused.state, cpu.state, kKeyDim);
  const double n_epi = NormRowWorst(fused.epi, cpu.epi, kValueDim);
  const bool ok = e_mixed <= kTolerance && e_conv <= kTolerance &&
                  e_beta <= kTolerance && e_g <= kTolerance &&
                  n_state <= kNormBar && n_epi <= kNormBarEpi;
  std::printf(
      "decode fused T=%d: mixed %.3e conv %.3e beta %.3e g %.3e "
      "state %.3e epi %.3e %s\n",
      tokens, e_mixed, e_conv, e_beta, e_g, n_state, n_epi, ok ? "ok" : "FAIL");

  // The fused pair against the four separate launchers, same inputs.
  const GpuOutputs separate = RunSteps(in, tokens, false);
  const double s_mixed = MaxRelativeError(fused.mixed, separate.mixed);
  const double s_conv = MaxRelativeError(fused.conv_state, separate.conv_state);
  const double s_beta = MaxRelativeError(fused.beta, separate.beta);
  const double s_g = MaxRelativeError(fused.g, separate.g);
  const double s_state = MaxRelativeError(fused.state, separate.state);
  const double s_epi = MaxRelativeError(fused.epi, separate.epi);
  const double worst = std::max({s_mixed, s_conv, s_beta, s_g, s_state, s_epi});
  const bool same_ok = worst <= kSameBar;
  std::printf(
      "decode fused vs separate T=%d: mixed %.3e conv %.3e beta %.3e g %.3e "
      "state %.3e epi %.3e %s\n",
      tokens, s_mixed, s_conv, s_beta, s_g, s_state, s_epi,
      same_ok ? "ok" : "FAIL");
  return ok && same_ok;
}

bool RunRouterCase(std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> sc(rocm::kMoeRouterIn);
  std::vector<float> gate(static_cast<std::size_t>(rocm::kMoeExperts) *
                          rocm::kMoeRouterIn);
  std::vector<float> bias(rocm::kMoeExperts);
  for (auto& v : sc)
    v = static_cast<float>(normal(rng));
  for (auto& v : gate)
    v = static_cast<float>(normal(rng) * 0.05);
  for (auto& v : bias)
    v = static_cast<float>(normal(rng) * 0.02);
  HipBuffer<float> d_sc(sc.size());
  HipBuffer<float> d_gate(gate.size());
  HipBuffer<float> d_bias(bias.size());
  HipBuffer<std::int32_t> d_ids_ref(rocm::kMoeTopK);
  HipBuffer<std::int32_t> d_ids_new(rocm::kMoeTopK);
  HipBuffer<float> d_w_ref(rocm::kMoeTopK);
  HipBuffer<float> d_w_new(rocm::kMoeTopK);
  d_sc.Upload(sc);
  d_gate.Upload(gate);
  d_bias.Upload(bias);
  const bool ran_ref =
      rocm::MoeRouter(d_sc.get(), d_gate.get(), d_bias.get(), d_ids_ref.get(),
                      d_w_ref.get(), 1, nullptr);
  const bool ran_new =
      rocm::MoeRouterDecode(d_sc.get(), d_gate.get(), nullptr, d_bias.get(),
                            d_ids_new.get(), d_w_new.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync router");
  const std::vector<std::int32_t> ids_ref = d_ids_ref.Download();
  const std::vector<std::int32_t> ids_new = d_ids_new.Download();
  const std::vector<float> w_ref = d_w_ref.Download();
  const std::vector<float> w_new = d_w_new.Download();
  const bool ids_same = ids_ref == ids_new;
  const bool w_same = std::memcmp(w_ref.data(), w_new.data(),
                                  w_ref.size() * sizeof(float)) == 0;
  const bool ok = ran_ref && ran_new && ids_same && w_same;
  std::printf("router decode: ids %s weights %s %s\n",
              ids_same ? "same" : "DIFF", w_same ? "same" : "DIFF",
              ok ? "ok" : "FAIL");
  return ok;
}

/// Router floor on the decode path: floor 0 is byte-equal to the call
/// without the new parameters, and floor 0.05 matches MoeRouter with floor
/// 0.05 on the same inputs, for one row (decode) and two to four rows
/// (verify), with and without leave_out. The crafted rows give expert 0
/// about 0.71 of the weight and the next nine about 0.03, below the floor
/// with room for float rounding on both sides; the tied experts compare
/// equal in every arithmetic, so the f16 verify picks agree exactly.
bool RunRouterFloorCase(std::uint32_t seed) {
  constexpr unsigned kRows = 4;
  std::vector<float> sc(kRows * rocm::kMoeRouterIn, 1.0f);
  std::vector<float> gate(
      static_cast<std::size_t>(rocm::kMoeExperts) * rocm::kMoeRouterIn,
      -0.001f);
  for (std::uint32_t d = 0; d < rocm::kMoeRouterIn; ++d) {
    gate[d] = 0.001f;
  }
  std::vector<float> bias(rocm::kMoeExperts, 0.0f);
  HipBuffer<float> d_sc(sc.size());
  HipBuffer<float> d_gate(gate.size());
  HipBuffer<float> d_bias(bias.size());
  HipBuffer<__half> d_gate16(gate.size());
  HipBuffer<float> d_scores(2 * kRows * rocm::kMoeExperts);
  HipBuffer<std::int32_t> d_got(kRows * rocm::kMoeTopK);
  HipBuffer<std::int32_t> d_ref(kRows * rocm::kMoeTopK);
  HipBuffer<float> d_got_w(kRows * rocm::kMoeTopK);
  HipBuffer<float> d_ref_w(kRows * rocm::kMoeTopK);
  d_sc.Upload(sc);
  d_gate.Upload(gate);
  d_bias.Upload(bias);
  if (!rocm::RouterToFp16(d_gate.get(), d_gate16.get(), gate.size(), nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router floor fp16");
  for (unsigned n : {1u, 2u, 3u, 4u}) {
    for (bool leave_out : {false, true}) {
      const std::size_t count = static_cast<std::size_t>(n) * rocm::kMoeTopK;
      // Floor 0 matches the call without the new parameters byte for byte.
      const bool ran_plain =
          n == 1 ? rocm::MoeRouterDecode(d_sc.get(), d_gate.get(), nullptr,
                                         d_bias.get(), d_ref.get(),
                                         d_ref_w.get(), nullptr)
                 : rocm::MoeRouterVerify(
                       d_sc.get(), d_gate.get(), d_gate16.get(), d_bias.get(),
                       d_ref.get(), d_ref_w.get(), d_scores.get(), n, nullptr);
      const bool ran_zero =
          n == 1
              ? rocm::MoeRouterDecode(d_sc.get(), d_gate.get(), nullptr,
                                      d_bias.get(), d_got.get(), d_got_w.get(),
                                      nullptr, 0.0f, false)
              : rocm::MoeRouterVerify(d_sc.get(), d_gate.get(), d_gate16.get(),
                                      d_bias.get(), d_got.get(), d_got_w.get(),
                                      d_scores.get(), n, nullptr, 0.0f, false);
      if (!ran_plain || !ran_zero) {
        return false;
      }
      CheckHip(hipDeviceSynchronize(), "sync router floor zero");
      const std::vector<std::int32_t> plain_ids = d_ref.Download();
      const std::vector<std::int32_t> zero_ids = d_got.Download();
      const std::vector<float> plain_w = d_ref_w.Download();
      const std::vector<float> zero_w = d_got_w.Download();
      for (std::size_t i = 0; i < count; ++i) {
        if (zero_ids[i] != plain_ids[i] ||
            std::memcmp(&zero_w[i], &plain_w[i], sizeof(float)) != 0) {
          std::printf("router floor n=%u: floor 0 differs from no floor\n", n);
          return false;
        }
      }
      // Floor 0.05 matches the generic router with floor 0.05.
      if (!rocm::MoeRouter(d_sc.get(), d_gate.get(), d_bias.get(), d_ref.get(),
                           d_ref_w.get(), n, nullptr, 0.05f, leave_out)) {
        return false;
      }
      const bool ran =
          n == 1
              ? rocm::MoeRouterDecode(d_sc.get(), d_gate.get(), nullptr,
                                      d_bias.get(), d_got.get(), d_got_w.get(),
                                      nullptr, 0.05f, leave_out)
              : rocm::MoeRouterVerify(d_sc.get(), d_gate.get(), d_gate16.get(),
                                      d_bias.get(), d_got.get(), d_got_w.get(),
                                      d_scores.get(), n, nullptr, 0.05f,
                                      leave_out);
      if (!ran) {
        return false;
      }
      CheckHip(hipDeviceSynchronize(), "sync router floor compare");
      const std::vector<std::int32_t> got = d_got.Download();
      const std::vector<std::int32_t> ref = d_ref.Download();
      const std::vector<float> got_w = d_got_w.Download();
      const std::vector<float> ref_w = d_ref_w.Download();
      for (std::size_t i = 0; i < count; ++i) {
        if (got[i] != ref[i]) {
          std::printf("router floor n=%u leave=%d: id differs\n", n,
                      leave_out ? 1 : 0);
          return false;
        }
      }
      if (n == 1) {
        // The exact f32 score pass matches bit for bit.
        for (std::size_t i = 0; i < count; ++i) {
          if (std::memcmp(&got_w[i], &ref_w[i], sizeof(float)) != 0) {
            std::printf("router floor n=1 leave=%d: weight differs\n",
                        leave_out ? 1 : 0);
            return false;
          }
        }
      } else {
        // The f16 score pass stays close; floored slots read exactly 0.
        double worst = 0.0;
        for (unsigned row = 0; row < n; ++row) {
          const std::size_t base =
              static_cast<std::size_t>(row) * rocm::kMoeTopK;
          if (got_w[base] == 0.0f) {
            std::printf("router floor n=%u: heaviest slot dropped\n", n);
            return false;
          }
          for (unsigned k = 1; k < rocm::kMoeTopK; ++k) {
            if (got_w[base + k] != 0.0f) {
              std::printf("router floor n=%u: slot below the floor kept\n", n);
              return false;
            }
          }
          for (unsigned k = 0; k < rocm::kMoeTopK; ++k) {
            const double error = std::abs(static_cast<double>(got_w[base + k]) -
                                          static_cast<double>(ref_w[base + k]));
            worst = std::max(
                worst,
                OrInf(error / std::max(1e-3, std::abs(static_cast<double>(
                                                 ref_w[base + k])))));
          }
        }
        if (!(worst <= 2e-3)) {
          std::printf("router floor n=%u: weight error %.3e\n", n, worst);
          return false;
        }
      }
      std::printf("router floor n=%u leave=%d ok\n", n, leave_out ? 1 : 0);
    }
  }
  // One random row on the exact f32 path matches bit for bit.
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> rsc(rocm::kMoeRouterIn);
  std::vector<float> rgate(static_cast<std::size_t>(rocm::kMoeExperts) *
                           rocm::kMoeRouterIn);
  std::vector<float> rbias(rocm::kMoeExperts);
  for (auto& v : rsc)
    v = static_cast<float>(normal(rng));
  for (auto& v : rgate)
    v = static_cast<float>(normal(rng) * 0.05);
  for (auto& v : rbias)
    v = static_cast<float>(normal(rng) * 0.02);
  HipBuffer<float> d_rsc(rsc.size());
  HipBuffer<float> d_rgate(rgate.size());
  HipBuffer<float> d_rbias(rbias.size());
  HipBuffer<std::int32_t> d_rids(rocm::kMoeTopK);
  HipBuffer<std::int32_t> d_rrids(rocm::kMoeTopK);
  HipBuffer<float> d_rw(rocm::kMoeTopK);
  HipBuffer<float> d_rrw(rocm::kMoeTopK);
  d_rsc.Upload(rsc);
  d_rgate.Upload(rgate);
  d_rbias.Upload(rbias);
  for (bool leave_out : {false, true}) {
    if (!rocm::MoeRouter(d_rsc.get(), d_rgate.get(), d_rbias.get(),
                         d_rrids.get(), d_rrw.get(), 1, nullptr, 0.05f,
                         leave_out)) {
      return false;
    }
    if (!rocm::MoeRouterDecode(d_rsc.get(), d_rgate.get(), nullptr,
                               d_rbias.get(), d_rids.get(), d_rw.get(), nullptr,
                               0.05f, leave_out)) {
      return false;
    }
    CheckHip(hipDeviceSynchronize(), "sync router floor random");
    if (d_rids.Download() != d_rrids.Download() ||
        std::memcmp(d_rw.Download().data(), d_rrw.Download().data(),
                    rocm::kMoeTopK * sizeof(float)) != 0) {
      std::printf("router floor random leave=%d: differs from MoeRouter\n",
                  leave_out ? 1 : 0);
      return false;
    }
  }
  std::printf("router floor random ok\n");
  return true;
}

// Compare each candidate against the single-row path. The second row
// reverses the near-tie winner, the others have unrelated activations.
bool CheckVerifyRows(const std::vector<float>& sc, const float* gate,
                     const __half* gate16, const float* bias) {
  for (unsigned n : {2U, 3U, 4U}) {
    std::vector<float> input(sc.size() * n);
    for (std::size_t i = 0; i < sc.size(); ++i) {
      input[i] = sc[i];
      input[sc.size() + i] = -sc[i];
      for (unsigned row = 2; row < n; ++row)
        input[row * sc.size() + i] = sc[(i + (47 * (row - 1))) % sc.size()];
    }
    const unsigned count = n * rocm::kMoeTopK;
    HipBuffer<float> rows(input.size()), scores(2 * n * rocm::kMoeExperts);
    HipBuffer<std::int32_t> ids(count), expected_ids(count);
    HipBuffer<float> weights(count), expected_weights(count);
    rows.Upload(input);
    for (unsigned i = 0; i < n; ++i) {
      if (!rocm::MoeRouterDecode(rows.get() + i * sc.size(), gate, gate16, bias,
                                 expected_ids.get() + i * rocm::kMoeTopK,
                                 expected_weights.get() + i * rocm::kMoeTopK,
                                 nullptr))
        return false;
    }
    if (!rocm::MoeRouterVerify(rows.get(), gate, gate16, bias, ids.get(),
                               weights.get(), scores.get(), n, nullptr))
      return false;
    CheckHip(hipDeviceSynchronize(), "verify router sync");
    const auto actual = weights.Download();
    const auto expected = expected_weights.Download();
    if (ids.Download() != expected_ids.Download() ||
        std::memcmp(actual.data(), expected.data(), count * sizeof(float)))
      return false;
    std::printf("verify router %u rows, IDs and weights identical\n", n);
  }
  return true;
}

bool RunRouterFp16Case(std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> sc(rocm::kMoeRouterIn);
  std::vector<float> gate(static_cast<std::size_t>(rocm::kMoeExperts) *
                          rocm::kMoeRouterIn);
  std::vector<float> bias(rocm::kMoeExperts);
  for (auto& v : sc)
    v = static_cast<float>(normal(rng));
  for (auto& v : gate)
    v = static_cast<float>(normal(rng) * 0.02);
  for (auto& v : bias)
    v = static_cast<float>(normal(rng) * 0.02);
  HipBuffer<float> d_sc(sc.size());
  HipBuffer<float> d_gate(gate.size());
  HipBuffer<float> d_bias(bias.size());
  HipBuffer<__half> d_gate16(gate.size());
  HipBuffer<std::int32_t> d_ids_ref(rocm::kMoeTopK);
  HipBuffer<std::int32_t> d_ids_new(rocm::kMoeTopK);
  HipBuffer<float> d_w_ref(rocm::kMoeTopK);
  HipBuffer<float> d_w_new(rocm::kMoeTopK);
  d_sc.Upload(sc);
  d_gate.Upload(gate);
  d_bias.Upload(bias);
  const bool converted =
      rocm::RouterToFp16(d_gate.get(), d_gate16.get(), gate.size(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync router fp16");
  const std::vector<__half> gate16 = d_gate16.Download();
  std::size_t rounded = 0;
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const float back = __half2float(gate16[i]);
    if (std::memcmp(&back, &gate[i], sizeof(float)) != 0) {
      ++rounded;
    }
  }
  const bool ran_ref =
      rocm::MoeRouter(d_sc.get(), d_gate.get(), d_bias.get(), d_ids_ref.get(),
                      d_w_ref.get(), 1, nullptr);
  const bool ran_new = rocm::MoeRouterDecode(
      d_sc.get(), d_gate.get(), d_gate16.get(), d_bias.get(), d_ids_new.get(),
      d_w_new.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync router fp16 decode");
  const std::vector<std::int32_t> ids_ref = d_ids_ref.Download();
  const std::vector<std::int32_t> ids_new = d_ids_new.Download();
  const std::vector<float> w_ref = d_w_ref.Download();
  const std::vector<float> w_new = d_w_new.Download();
  const bool ids_same = ids_ref == ids_new;
  double max_w = 0.0;
  for (std::size_t k = 0; k < w_ref.size(); ++k) {
    max_w = std::max(
        max_w, OrInf(static_cast<double>(std::fabs(w_ref[k] - w_new[k]))));
  }
  const bool w_close = max_w <= 2e-3;
  const bool ok =
      converted && rounded > 0 && ran_ref && ran_new && ids_same && w_close;
  std::printf("router fp16: rounded %zu ids %s max weight diff %.3e %s\n",
              rounded, ids_same ? "same" : "DIFF", max_w, ok ? "ok" : "FAIL");
  return ok && CheckVerifyRows(sc, d_gate.get(), d_gate16.get(), d_bias.get());
}

// Two experts whose exact F32 scores differ by ~2e-5 compete for the 10th and
// 11th place: the approximate half pass triggers the exact F32 boundary
// recheck and must return the reference ids and bitwise reference weights.
bool RunRouterFp16NearTieCase(std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> sc(rocm::kMoeRouterIn);
  std::vector<float> gate(static_cast<std::size_t>(rocm::kMoeExperts) *
                          rocm::kMoeRouterIn);
  std::vector<float> bias(rocm::kMoeExperts);
  double norm2 = 0.0;
  for (auto& v : sc) {
    v = static_cast<float>(normal(rng));
    norm2 += static_cast<double>(v) * v;
  }
  for (auto& v : gate)
    v = static_cast<float>(normal(rng) * 0.02);
  for (auto& v : bias)
    v = static_cast<float>(normal(rng) * 0.005);
  // Experts 100 and 200: row 200 is row 100 plus delta * sc / ||sc||^2, so
  // their dot products differ by delta.
  const double delta = 2e-5;
  for (std::uint32_t d = 0; d < rocm::kMoeRouterIn; ++d) {
    const std::size_t at0 = std::size_t{100} * rocm::kMoeRouterIn + d;
    const std::size_t at1 = std::size_t{200} * rocm::kMoeRouterIn + d;
    gate[at1] = gate[at0] + static_cast<float>(delta * sc[d] / norm2);
  }
  // Nine experts clearly above; 100 and 200 become the 10th/11th pair with
  // expert 200 (the +delta row) winning the exact comparison.
  for (std::uint32_t e = 0; e < 9; ++e) {
    bias[e] = static_cast<float>(bias[e] + 3.0);
  }
  bias[100] = static_cast<float>(bias[100] + 2.0);
  bias[200] = bias[100];
  HipBuffer<float> d_sc(sc.size());
  HipBuffer<float> d_gate(gate.size());
  HipBuffer<float> d_bias(bias.size());
  HipBuffer<__half> d_gate16(gate.size());
  HipBuffer<std::int32_t> d_ids_ref(rocm::kMoeTopK);
  HipBuffer<std::int32_t> d_ids_new(rocm::kMoeTopK);
  HipBuffer<float> d_w_ref(rocm::kMoeTopK);
  HipBuffer<float> d_w_new(rocm::kMoeTopK);
  d_sc.Upload(sc);
  d_gate.Upload(gate);
  d_bias.Upload(bias);
  const bool converted =
      rocm::RouterToFp16(d_gate.get(), d_gate16.get(), gate.size(), nullptr);
  const bool ran_ref =
      rocm::MoeRouter(d_sc.get(), d_gate.get(), d_bias.get(), d_ids_ref.get(),
                      d_w_ref.get(), 1, nullptr);
  const bool ran_new = rocm::MoeRouterDecode(
      d_sc.get(), d_gate.get(), d_gate16.get(), d_bias.get(), d_ids_new.get(),
      d_w_new.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync router near tie");
  const std::vector<std::int32_t> ids_ref = d_ids_ref.Download();
  const std::vector<std::int32_t> ids_new = d_ids_new.Download();
  const std::vector<float> w_ref = d_w_ref.Download();
  const std::vector<float> w_new = d_w_new.Download();
  const bool ids_same = ids_ref == ids_new;
  const bool w_same = std::memcmp(w_ref.data(), w_new.data(),
                                  w_ref.size() * sizeof(float)) == 0;
  // The two competing experts straddle the 10/11 boundary: the exact winner
  // 200 is picked, 100 is not.
  const bool picked =
      std::find(ids_ref.begin(), ids_ref.end(), 200) != ids_ref.end() &&
      std::find(ids_ref.begin(), ids_ref.end(), 100) == ids_ref.end();
  const bool ok =
      converted && ran_ref && ran_new && ids_same && w_same && picked;
  std::printf("router fp16 near tie: ids %s weights %s picked %d %s\n",
              ids_same ? "same" : "DIFF", w_same ? "same" : "DIFF",
              picked ? 1 : 0, ok ? "ok" : "FAIL");
  return ok && CheckVerifyRows(sc, d_gate.get(), d_gate16.get(), d_bias.get());
}

}  // namespace

int main() {
  try {
    int devices = 0;
    CheckHip(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices <= 0) {
      std::printf("SKIP: no HIP device\n");
      return 77;
    }
    bool pass = true;
    pass = RunCase(1, 0x51ED270Bu) && pass;
    pass = RunCase(3, 0x9E3779B9u) && pass;
    pass = RunRouterCase(0x13579BDFu) && pass;
    pass = RunRouterCase(0x2468ACE0u) && pass;
    pass = RunRouterFloorCase(0x1F10A2u) && pass;
    pass = RunRouterFp16Case(0x13579BDFu) && pass;
    pass = RunRouterFp16Case(0x2468ACE0u) && pass;
    pass = RunRouterFp16NearTieCase(0x0BADF00Du) && pass;
    // Unusable arguments launch nothing.
    pass = !rocm::GdpFrontFused(nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr) &&
           pass;
    pass = !rocm::GdpRecurrentEpilogue(nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr) &&
           pass;
    pass = !rocm::RouterToFp16(nullptr, nullptr, 4, nullptr) && pass;
    pass = !rocm::MoeRouterDecode(nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr) &&
           pass;
    std::printf("%s\n", pass ? "PASS decode kernels" : "FAIL decode kernels");
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::printf("FAIL decode kernels: %s\n", error.what());
    return 1;
  }
}
