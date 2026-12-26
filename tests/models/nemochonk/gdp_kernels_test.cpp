// GDP layer kernel test: the ROCm kernels against a plain-loop CPU
// implementation of the layer contract (f64 accumulators) on random data.
// Tokens 1, 7 and 300 run whole; 300 tokens also run as 100 + 1 + 199
// through the carried conv and delta state, which must equal the whole run.
// The chunked prefill kernel is held to the same reference at 1, 7, 300 and
// 2048 tokens and at the 100 + 1 + 199 split.
//
// Error metric, two forms:
//  - normwise per row: ||gpu - cpu|| / max(||cpu||, 1e-6), worst row, over
//    rows of one token-head pair (o, epilogue) or one head-value pair
//    (state). This is the gate for the F16 matrix paths: <= 2e-3 on o and
//    the delta state, <= 3e-3 on the epilogue (the accepted accuracy of
//    the F16 WY form; the F32 per-token path sits far below it).
//  - per element |gpu - cpu| / max(1e-3, |cpu|), gated at <= 1e-3 only for
//    the buffers the fused front end writes (mixed, read back from the
//    packed planes; conv state, beta, g). For o, the state and the
//    epilogue it is printed as information:
//    it is dominated by rounding on near-zero elements.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/gdp.hpp"
#include "src/models/nemochonk/kernels/rocm/glue.hpp"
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
// Normwise bars for the F16 matrix paths (o, delta state, epilogue).
constexpr double kNormBar = 2e-3;
constexpr double kNormBarEpi = 3e-3;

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

// Everything the test feeds the layer for one token count.
struct Inputs {
  std::vector<float> x;            // [T][channels]
  std::vector<float> weight;       // [channels][4]
  std::vector<float> conv_state;   // [3][channels]
  std::vector<float> beta_in;      // [T][72]
  std::vector<float> alpha_in;     // [T][24]
  std::vector<float> dt_b;         // [24]
  std::vector<float> ssm_a;        // [24]
  std::vector<float> delta_state;  // [24][64][128]
  std::vector<float> gate;         // [T][1536]
  std::vector<float> norm_w;       // [1536]
};

Inputs MakeInputs(int tokens, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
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

// CPU reference of the whole layer, state carried through the token loop.
struct CpuOutputs {
  std::vector<double> mixed;       // [T][channels], conv + in-place norm
  std::vector<double> conv_state;  // [3][channels]
  std::vector<double> beta;        // [T][72]
  std::vector<double> g;           // [T][24]
  std::vector<double> o;           // [T][24][64]
  std::vector<double> state;       // [24][64][128]
  std::vector<double> epi;         // [T][1536]
};

CpuOutputs CpuLayer(const Inputs& in, int tokens,
                    std::vector<double> conv_state, std::vector<double> state) {
  CpuOutputs out;
  out.mixed.assign(static_cast<std::size_t>(tokens) * kChannels, 0.0);
  out.beta.assign(static_cast<std::size_t>(tokens) * kBetaWidth, 0.0);
  out.g.assign(static_cast<std::size_t>(tokens) * kHeads, 0.0);
  out.o.assign(static_cast<std::size_t>(tokens) * kHeads * kValueDim, 0.0);
  out.epi.assign(static_cast<std::size_t>(tokens) * kGateWidth, 0.0);
  // Conv + SiLU, then the state update.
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
  // In-place L2 normalisation of q and every k sub-step.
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
  // Three sub-steps per token on the 64 x 128 state.
  for (int t = 0; t < tokens; ++t) {
    const double* row = &out.mixed[static_cast<std::size_t>(t) * kChannels];
    for (int h = 0; h < kHeads; ++h) {
      double decay = std::exp(out.g[static_cast<std::size_t>(t) * kHeads + h]);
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
      const double scale = 1.0 / std::sqrt(static_cast<double>(kKeyDim));
      for (int j = 0; j < kValueDim; ++j) {
        double acc = 0.0;
        for (int i = 0; i < kKeyDim; ++i) {
          acc += S[static_cast<std::size_t>(j) * kKeyDim + i] * q[i];
        }
        out.o[(static_cast<std::size_t>(t) * kHeads + h) * kValueDim + j] =
            acc * scale;
      }
    }
  }
  out.state = state;
  // Gate, per-head RMSNorm over the value dims, channel scale.
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      const std::size_t base =
          (static_cast<std::size_t>(t) * kHeads + h) * kValueDim;
      double mean = 0.0;
      for (int j = 0; j < kValueDim; ++j) {
        const std::size_t gate_at =
            static_cast<std::size_t>(t) * kGateWidth + h * kValueDim + j;
        const double value = out.o[base + j] * Silu(in.gate[gate_at]);
        out.epi[gate_at] = value;
        mean += value * value;
      }
      const double scale = 1.0 / std::sqrt(mean / kValueDim + 1e-5);
      for (int j = 0; j < kValueDim; ++j) {
        const std::size_t gate_at =
            static_cast<std::size_t>(t) * kGateWidth + h * kValueDim + j;
        out.epi[gate_at] *= scale * in.norm_w[h * kValueDim + j];
      }
    }
  }
  return out;
}

struct GpuOutputs {
  std::vector<float> mixed;
  std::vector<float> conv_state;
  std::vector<float> beta;
  std::vector<float> g;
  std::vector<float> o;
  std::vector<float> state;
  std::vector<float> epi;
};

// Which delta-rule kernel runs.
enum class Recurrence { kPerToken, kChunked };

// F16 -> F32 for the packed read-back.
float HalfToFloat(std::uint16_t bits) {
  const std::uint32_t sign = (bits >> 15) & 1u;
  const std::uint32_t exp = (bits >> 10) & 0x1fu;
  const std::uint32_t frac = bits & 0x3ffu;
  std::uint32_t out;
  if (exp == 0) {
    if (frac == 0) {
      out = sign << 31;
    } else {
      std::uint32_t f = frac;
      std::int32_t e = -14;
      while ((f & 0x400u) == 0) {
        f <<= 1;
        --e;
      }
      out = (sign << 31) | (static_cast<std::uint32_t>(e + 127) << 23) |
            ((f & 0x3ffu) << 13);
    }
  } else if (exp == 31u) {
    out = (sign << 31) | (255u << 23) | (frac << 13);
  } else {
    out = (sign << 31) | ((exp - 15u + 127u) << 23) | (frac << 13);
  }
  float value;
  std::memcpy(&value, &out, sizeof value);
  return value;
}

// Runs the launchers over the given token segments. Every segment continues
// the conv and delta state of the previous one. The packed buffer is sized
// by its segment's token count, so each segment's planes are read back into
// the mixed rows before the next segment overwrites them.
GpuOutputs RunGpu(const Inputs& in, const std::vector<int>& segments,
                  Recurrence mode) {
  int tokens = 0;
  int max_segment = 0;
  for (int n : segments) {
    tokens += n;
    max_segment = std::max(max_segment, n);
  }
  HipBuffer<float> d_x(in.x.size());
  HipBuffer<float> d_weight(in.weight.size());
  HipBuffer<float> d_conv(in.conv_state.size());
  HipBuffer<char> d_packed(rocm::GdpPackedBytes(max_segment));
  HipBuffer<float> d_beta_in(in.beta_in.size());
  HipBuffer<float> d_alpha_in(in.alpha_in.size());
  HipBuffer<float> d_dt_b(in.dt_b.size());
  HipBuffer<float> d_a(in.ssm_a.size());
  HipBuffer<float> d_beta(static_cast<std::size_t>(tokens) * kBetaWidth);
  HipBuffer<float> d_g(static_cast<std::size_t>(tokens) * kHeads);
  HipBuffer<float> d_state(in.delta_state.size());
  HipBuffer<float> d_o(static_cast<std::size_t>(tokens) * kHeads * kValueDim);
  HipBuffer<float> d_gate(in.gate.size());
  HipBuffer<float> d_norm_w(in.norm_w.size());
  HipBuffer<float> d_epi(static_cast<std::size_t>(tokens) * kGateWidth);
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
  auto* packed = reinterpret_cast<__half*>(d_packed.get());

  std::vector<float> mixed_all(static_cast<std::size_t>(tokens) * kChannels);
  int offset = 0;
  for (int count : segments) {
    if (count <= 0) {
      continue;
    }
    float* x = d_x.get() + static_cast<std::size_t>(offset) * kChannels;
    float* beta_in =
        d_beta_in.get() + static_cast<std::size_t>(offset) * kBetaWidth;
    float* alpha_in =
        d_alpha_in.get() + static_cast<std::size_t>(offset) * kHeads;
    float* beta = d_beta.get() + static_cast<std::size_t>(offset) * kBetaWidth;
    float* g = d_g.get() + static_cast<std::size_t>(offset) * kHeads;
    float* o =
        d_o.get() + static_cast<std::size_t>(offset) * kHeads * kValueDim;
    float* gate = d_gate.get() + static_cast<std::size_t>(offset) * kGateWidth;
    float* epi = d_epi.get() + static_cast<std::size_t>(offset) * kGateWidth;
    rocm::GdpConvPrepLauncher(x, d_weight.get(), d_conv.get(), beta_in,
                              alpha_in, d_dt_b.get(), d_a.get(), packed,
                              d_conv.get(), beta, g, count, nullptr);
    if (mode == Recurrence::kChunked) {
      // The fused epilogue writes epi; o is kept for its own check.
      rocm::GdpChunkPrefillLauncher(packed, beta, g, gate, d_norm_w.get(),
                                    d_state.get(), o, epi, count, nullptr);
    } else {
      rocm::GdpRecurrentLauncher(packed, beta, g, d_state.get(), o, count,
                                 nullptr);
      rocm::GdpEpilogueLauncher(o, gate, d_norm_w.get(), epi, count, nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    const std::vector<char> host_bytes = d_packed.Download();
    const auto* host_packed =
        reinterpret_cast<const std::uint16_t*>(host_bytes.data());
    const std::size_t q_elems =
        static_cast<std::size_t>(kHeads) * count * kKeyDim;
    const std::size_t k_elems =
        static_cast<std::size_t>(kHeads) * 3 * count * kKeyDim;
    const auto* v_plane = reinterpret_cast<const float*>(
        host_bytes.data() + (q_elems + k_elems) * sizeof(std::uint16_t));
    for (int t = 0; t < count; ++t) {
      float* row = &mixed_all[static_cast<std::size_t>(offset + t) * kChannels];
      for (int h = 0; h < kHeads; ++h) {
        for (int i = 0; i < kKeyDim; ++i) {
          row[h * kKeyDim + i] = HalfToFloat(
              host_packed[static_cast<std::size_t>(h) * count * kKeyDim +
                          static_cast<std::size_t>(t) * kKeyDim + i]);
        }
        for (int s = 0; s < kSteps; ++s) {
          for (int i = 0; i < kKeyDim; ++i) {
            row[kKOffset + s * kQWidth + h * kKeyDim + i] = HalfToFloat(
                host_packed[q_elems +
                            static_cast<std::size_t>(h) * 3 * count * kKeyDim +
                            static_cast<std::size_t>(t * kSteps + s) * kKeyDim +
                            i]);
          }
          for (int j = 0; j < kValueDim; ++j) {
            row[kVOffset + s * kHeads * kValueDim + h * kValueDim + j] =
                v_plane[static_cast<std::size_t>(h) * 3 * count * kValueDim +
                        static_cast<std::size_t>(t * kSteps + s) * kValueDim +
                        j];
          }
        }
      }
    }
    offset += count;
  }

  GpuOutputs out;
  out.mixed = std::move(mixed_all);
  out.conv_state = d_conv.Download();
  out.beta = d_beta.Download();
  out.g = d_g.Download();
  out.o = d_o.Download();
  out.state = d_state.Download();
  out.epi = d_epi.Download();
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

// Worst normwise row: ||gpu - cpu|| / max(||cpu||, 1e-6) over rows of
// `row_values` elements, plus the worst elementwise ratio as information.
struct NormWorst {
  double norm;
  std::size_t row;
  double elem;
};

NormWorst NormRow(const std::vector<float>& got,
                  const std::vector<double>& want, int row_values) {
  if (got.size() != want.size() || row_values <= 0 ||
      got.size() % static_cast<std::size_t>(row_values) != 0) {
    throw std::runtime_error("norm comparison size mismatch");
  }
  NormWorst worst{0.0, 0, 0.0};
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
      worst.elem = std::max(worst.elem,
                            OrInf(std::abs(d) / std::max(1e-3, std::abs(c))));
    }
    const double norm = std::sqrt(diff2) / std::max(std::sqrt(ref2), 1e-6);
    if (OrInf(norm) > worst.norm) {
      worst.norm = OrInf(norm);
      worst.row = base / static_cast<std::size_t>(row_values);
    }
  }
  return worst;
}

// The element behind MaxRelativeError, for SUPERROC_GDP_DUMP runs.
struct Worst {
  double error;
  std::size_t index;
  float got;
  double want;
};

Worst WorstRelative(const std::vector<float>& got,
                    const std::vector<double>& want) {
  Worst worst{0.0, 0, 0.0f, 0.0};
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double error = std::abs(static_cast<double>(got[i]) - want[i]);
    const double ratio = error / std::max(1e-3, std::abs(want[i]));
    if (OrInf(ratio) > worst.error) {
      worst.error = OrInf(ratio);
      worst.index = i;
      worst.got = got[i];
      worst.want = want[i];
    }
  }
  return worst;
}

// Prints one case's table and returns whether every gated check holds.
// The conv and prep buffers are gated elementwise; o, the delta state and
// the epilogue are gated normwise per row (elements printed, not gated).
// SUPERROC_GDP_DUMP=1 also prints the worst element of every buffer.
bool Report(const char* label, const GpuOutputs& gpu, const CpuOutputs& cpu,
            bool with_scalars) {
  std::printf("%s\n", label);
  const bool dump = std::getenv("SUPERROC_GDP_DUMP") != nullptr;
  bool pass = true;
  auto elementwise = [&](const char* name, const std::vector<float>& got,
                         const std::vector<double>& want) {
    const double error = MaxRelativeError(got, want);
    const bool ok = error <= kTolerance;
    pass = pass && ok;
    std::printf("  %-10s max rel %.3e %s", name, error, ok ? "ok" : "FAIL");
    if (dump) {
      const Worst worst = WorstRelative(got, want);
      std::printf("  worst i=%zu gpu=%.6g cpu=%.6g", worst.index,
                  static_cast<double>(worst.got), worst.want);
    }
    std::printf("\n");
  };
  auto normwise = [&](const char* name, const std::vector<float>& got,
                      const std::vector<double>& want, int row_values,
                      double bar) {
    const NormWorst worst = NormRow(got, want, row_values);
    const bool ok = worst.norm <= bar;
    pass = pass && ok;
    std::printf("  %-10s norm %.3e (row %zu of %zu; elem %.3e) %s", name,
                worst.norm, worst.row, got.size() / row_values, worst.elem,
                ok ? "ok" : "FAIL");
    if (dump) {
      const std::size_t base = worst.row * static_cast<std::size_t>(row_values);
      double sum_gpu = 0.0;
      double sum_cpu = 0.0;
      for (int j = 0; j < row_values; ++j) {
        sum_gpu += static_cast<double>(got[base + j]) *
                   static_cast<double>(got[base + j]);
        sum_cpu += want[base + j] * want[base + j];
      }
      std::printf(" rms=%.6g/%.6g", std::sqrt(sum_gpu / row_values),
                  std::sqrt(sum_cpu / row_values));
    }
    std::printf("\n");
  };
  elementwise("mixed", gpu.mixed, cpu.mixed);
  elementwise("conv_state", gpu.conv_state, cpu.conv_state);
  if (with_scalars) {
    elementwise("beta", gpu.beta, cpu.beta);
    elementwise("g", gpu.g, cpu.g);
  }
  normwise("o", gpu.o, cpu.o, kValueDim, kNormBar);
  normwise("state", gpu.state, cpu.state, kKeyDim, kNormBar);
  normwise("epilogue", gpu.epi, cpu.epi, kValueDim, kNormBarEpi);
  return pass;
}

bool SameBits(const char* what, const std::vector<float>& a,
              const std::vector<float>& b) {
  if (a.size() != b.size()) {
    std::printf("  bitwise %-12s size %zu vs %zu FAIL\n", what, a.size(),
                b.size());
    return false;
  }
  std::size_t diffs = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      if (diffs == 0) {
        first = i;
      }
      ++diffs;
    }
  }
  const bool ok = diffs == 0;
  std::printf("  bitwise %-12s diffs %zu%s", what, diffs,
              ok ? " PASS" : " FAIL");
  if (!ok) {
    std::printf(" (first i=%zu %.9g vs %.9g)", first, a[first], b[first]);
  }
  std::printf("\n");
  return ok;
}

bool CheckSmallFrontBitwise(int tokens, std::uint32_t seed) {
  const Inputs in = MakeInputs(tokens, seed);
  const std::size_t rows = static_cast<std::size_t>(tokens);
  std::vector<float> q(rows * kQWidth);
  std::vector<float> k(rows * rocm::kGdpKWidth);
  std::vector<float> v(rows * rocm::kGdpVWidth);
  for (int t = 0; t < tokens; ++t) {
    const float* row = &in.x[static_cast<std::size_t>(t) * kChannels];
    std::memcpy(&q[static_cast<std::size_t>(t) * kQWidth], row,
                kQWidth * sizeof(float));
    std::memcpy(&k[static_cast<std::size_t>(t) * rocm::kGdpKWidth],
                row + kKOffset, rocm::kGdpKWidth * sizeof(float));
    std::memcpy(&v[static_cast<std::size_t>(t) * rocm::kGdpVWidth],
                row + kVOffset, rocm::kGdpVWidth * sizeof(float));
  }
  HipBuffer<float> d_x(in.x.size());
  HipBuffer<float> d_q(q.size());
  HipBuffer<float> d_k(k.size());
  HipBuffer<float> d_v(v.size());
  HipBuffer<float> d_weight(in.weight.size());
  HipBuffer<float> d_conv_old(in.conv_state.size());
  HipBuffer<float> d_conv_new(in.conv_state.size());
  HipBuffer<float> d_beta_in(in.beta_in.size());
  HipBuffer<float> d_alpha_in(in.alpha_in.size());
  HipBuffer<float> d_dt_b(in.dt_b.size());
  HipBuffer<float> d_a(in.ssm_a.size());
  HipBuffer<float> d_gate(in.gate.size());
  HipBuffer<float> d_norm_w(in.norm_w.size());
  HipBuffer<float> d_mixed_new(rows * kChannels);
  HipBuffer<float> d_conved_old(rows * kChannels);
  HipBuffer<float> d_conved_new(rows * kChannels);
  HipBuffer<float> d_beta_old(rows * kBetaWidth);
  HipBuffer<float> d_beta_new(rows * kBetaWidth);
  HipBuffer<float> d_g_old(rows * kHeads);
  HipBuffer<float> d_g_new(rows * kHeads);
  HipBuffer<float> d_delta_old(in.delta_state.size());
  HipBuffer<float> d_delta_new(in.delta_state.size());
  HipBuffer<float> d_o_old(rows * kHeads * kValueDim);
  HipBuffer<float> d_o_new(rows * kHeads * kValueDim);
  HipBuffer<float> d_epi_old(rows * kGateWidth);
  HipBuffer<float> d_epi_new(rows * kGateWidth);
  d_x.Upload(in.x);
  d_q.Upload(q);
  d_k.Upload(k);
  d_v.Upload(v);
  d_weight.Upload(in.weight);
  d_conv_old.Upload(in.conv_state);
  d_conv_new.Upload(in.conv_state);
  d_beta_in.Upload(in.beta_in);
  d_alpha_in.Upload(in.alpha_in);
  d_dt_b.Upload(in.dt_b);
  d_a.Upload(in.ssm_a);
  d_gate.Upload(in.gate);
  d_norm_w.Upload(in.norm_w);
  d_delta_old.Upload(in.delta_state);
  d_delta_new.Upload(in.delta_state);

  rocm::GdpConvSiluLauncher(d_x.get(), d_weight.get(), d_conv_old.get(),
                            d_conved_old.get(), d_conv_old.get(), tokens,
                            nullptr);
  rocm::GdpPrepLauncher(d_conved_old.get(), d_beta_in.get(), d_alpha_in.get(),
                        d_dt_b.get(), d_a.get(), d_beta_old.get(),
                        d_g_old.get(), tokens, nullptr);
  // Compare a pair against two independent one-row dispatches. A pair
  // against another pair would miss a shared change to the recurrence.
  if (tokens == 2) {
    for (int t = 0; t < tokens; ++t) {
      rocm::GdpRecurrentLauncher(
          d_conved_old.get() + t * kChannels, d_beta_old.get() + t * kBetaWidth,
          d_g_old.get() + t * kHeads, d_delta_old.get(),
          d_o_old.get() + t * kHeads * kValueDim, 1, nullptr);
    }
  } else {
    rocm::GdpRecurrentLauncher(d_conved_old.get(), d_beta_old.get(),
                               d_g_old.get(), d_delta_old.get(), d_o_old.get(),
                               tokens, nullptr);
  }
  rocm::GdpEpilogueLauncher(d_o_old.get(), d_gate.get(), d_norm_w.get(),
                            d_epi_old.get(), tokens, nullptr);

  rocm::GdpSmallFrontLauncher(
      d_q.get(), d_k.get(), d_v.get(), d_weight.get(), d_conv_new.get(),
      d_beta_in.get(), d_alpha_in.get(), d_dt_b.get(), d_a.get(),
      d_mixed_new.get(), d_conved_new.get(), d_conv_new.get(), d_beta_new.get(),
      d_g_new.get(), tokens, nullptr);
  rocm::GdpRecurrentLauncher(d_conved_new.get(), d_beta_new.get(),
                             d_g_new.get(), d_delta_new.get(), d_o_new.get(),
                             tokens, nullptr);
  rocm::GdpEpilogueLauncher(d_o_new.get(), d_gate.get(), d_norm_w.get(),
                            d_epi_new.get(), tokens, nullptr);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");

  bool ok = true;
  ok = SameBits("mixed", d_mixed_new.Download(), in.x) && ok;
  ok = SameBits("conved", d_conved_new.Download(), d_conved_old.Download()) &&
       ok;
  ok = SameBits("conv_state", d_conv_new.Download(), d_conv_old.Download()) &&
       ok;
  ok = SameBits("beta", d_beta_new.Download(), d_beta_old.Download()) && ok;
  ok = SameBits("g", d_g_new.Download(), d_g_old.Download()) && ok;
  ok = SameBits("o", d_o_new.Download(), d_o_old.Download()) && ok;
  ok = SameBits("state", d_delta_new.Download(), d_delta_old.Download()) && ok;
  ok = SameBits("epilogue", d_epi_new.Download(), d_epi_old.Download()) && ok;
  // The prompt pass takes the epilogue as halves: the same as floats and a
  // cast after them. Two halves travel as one float here.
  const std::size_t halves = static_cast<std::size_t>(tokens) * 1536;
  HipBuffer<float> d_cast(halves / 2);
  HipBuffer<float> d_half(halves / 2);
  if (!rocm::CastToFp16Vec8(d_epi_new.get(),
                            reinterpret_cast<__half*>(d_cast.get()), halves,
                            nullptr)) {
    std::fprintf(stderr, "epilogue cast refused\n");
    return false;
  }
  rocm::GdpEpilogueLauncher(d_o_new.get(), d_gate.get(), d_norm_w.get(),
                            d_half.get(), tokens, nullptr, true);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  ok = SameBits("epilogue halves", d_half.Download(), d_cast.Download()) && ok;
  return ok;
}

// The plane front end over half planes must give the same bytes as over
// float planes holding the same values rounded to half first: the load
// converts to float and every later step is unchanged.
bool CheckPlanePrepHalfBitwise(int tokens, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(-8.0f, 8.0f);
  const std::size_t count = static_cast<std::size_t>(tokens) * kChannels;
  std::vector<float> planar(count);
  for (std::size_t i = 0; i < count; ++i) {
    planar[i] = (i % 23 == 0) ? 0.0f : uniform(rng);
  }
  // The float route sees the half-rounded values, so both routes load the
  // same floats.
  std::vector<float> planar_f32(count);
  std::vector<__half> planar_f16(count);
  for (std::size_t i = 0; i < count; ++i) {
    planar_f16[i] = __float2half_rn(planar[i]);
    planar_f32[i] = __half2float(planar_f16[i]);
  }
  const Inputs in = MakeInputs(tokens, seed ^ 0x5eedU);
  HipBuffer<float> d_x32(count);
  HipBuffer<__half> d_x16(count);
  HipBuffer<float> d_weight(in.weight.size());
  HipBuffer<float> d_conv32(in.conv_state.size());
  HipBuffer<float> d_conv16(in.conv_state.size());
  HipBuffer<float> d_beta_in(in.beta_in.size());
  HipBuffer<float> d_alpha_in(in.alpha_in.size());
  HipBuffer<float> d_dt_b(in.dt_b.size());
  HipBuffer<float> d_a(in.ssm_a.size());
  HipBuffer<char> d_packed32(rocm::GdpPackedBytes(tokens));
  HipBuffer<char> d_packed16(rocm::GdpPackedBytes(tokens));
  const std::size_t rows = static_cast<std::size_t>(tokens);
  HipBuffer<float> d_beta32(rows * kBetaWidth);
  HipBuffer<float> d_beta16(rows * kBetaWidth);
  HipBuffer<float> d_g32(rows * kHeads);
  HipBuffer<float> d_g16(rows * kHeads);
  d_x32.Upload(planar_f32);
  d_x16.Upload(planar_f16);
  d_weight.Upload(in.weight);
  d_conv32.Upload(in.conv_state);
  d_conv16.Upload(in.conv_state);
  d_beta_in.Upload(in.beta_in);
  d_alpha_in.Upload(in.alpha_in);
  d_dt_b.Upload(in.dt_b);
  d_a.Upload(in.ssm_a);
  auto* packed32 = reinterpret_cast<__half*>(d_packed32.get());
  auto* packed16 = reinterpret_cast<__half*>(d_packed16.get());
  rocm::GdpPlanePrepLauncher(d_x32.get(), d_weight.get(), d_conv32.get(),
                             d_beta_in.get(), d_alpha_in.get(), d_dt_b.get(),
                             d_a.get(), packed32, d_conv32.get(),
                             d_beta32.get(), d_g32.get(), tokens, nullptr);
  rocm::GdpPlanePrepLauncher(reinterpret_cast<const float*>(d_x16.get()),
                             d_weight.get(), d_conv16.get(), d_beta_in.get(),
                             d_alpha_in.get(), d_dt_b.get(), d_a.get(),
                             packed16, d_conv16.get(), d_beta16.get(),
                             d_g16.get(), tokens, nullptr, true);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  bool ok = true;
  const std::vector<char> bytes32 = d_packed32.Download();
  const std::vector<char> bytes16 = d_packed16.Download();
  const bool packed_same =
      bytes32.size() == bytes16.size() &&
      std::memcmp(bytes32.data(), bytes16.data(), bytes32.size()) == 0;
  std::printf("  bitwise %-12s %s (T=%d)\n", "packed",
              packed_same ? "PASS" : "FAIL", tokens);
  ok = packed_same && ok;
  ok = SameBits("conv_state", d_conv32.Download(), d_conv16.Download()) && ok;
  ok = SameBits("beta", d_beta32.Download(), d_beta16.Download()) && ok;
  ok = SameBits("g", d_g32.Download(), d_g16.Download()) && ok;
  return ok;
}

// Snapshot copy gathers every block's two recurrent states and the residual
// streams into one contiguous buffer and restore scatters it back bit for
// bit.
bool CheckSnapshotRoundTrip() {
  constexpr std::uint32_t kBlocks = 3;
  constexpr std::uint32_t kConvFloats = 48;
  constexpr std::uint32_t kDeltaFloats = 192;
  constexpr std::uint32_t kStreamFloats = 32;
  constexpr std::uint32_t kConvVecs = kConvFloats / 4;
  constexpr std::uint32_t kDeltaVecs = kDeltaFloats / 4;
  constexpr std::uint32_t kStreamVecs = kStreamFloats / 4;
  std::vector<std::unique_ptr<HipBuffer<float>>> conv(kBlocks);
  std::vector<std::unique_ptr<HipBuffer<float>>> delta(kBlocks);
  std::vector<std::vector<float>> conv_data(kBlocks);
  std::vector<std::vector<float>> delta_data(kBlocks);
  std::vector<float*> ptrs;
  std::vector<float> expected;
  expected.reserve(kBlocks * (kConvFloats + kDeltaFloats) + kStreamFloats);
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    conv_data[b].resize(kConvFloats);
    delta_data[b].resize(kDeltaFloats);
    for (std::uint32_t i = 0; i < kConvFloats; ++i) {
      conv_data[b][i] = 100.0f * static_cast<float>(b) + static_cast<float>(i);
    }
    for (std::uint32_t i = 0; i < kDeltaFloats; ++i) {
      delta_data[b][i] =
          1000.0f * static_cast<float>(b) + 0.5f * static_cast<float>(i);
    }
    conv[b] = std::make_unique<HipBuffer<float>>(kConvFloats);
    delta[b] = std::make_unique<HipBuffer<float>>(kDeltaFloats);
    conv[b]->Upload(conv_data[b]);
    delta[b]->Upload(delta_data[b]);
  }
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    ptrs.push_back(conv[b]->get());
  }
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    ptrs.push_back(delta[b]->get());
  }
  std::vector<float> stream_data(kStreamFloats);
  for (std::uint32_t i = 0; i < kStreamFloats; ++i) {
    stream_data[i] = -3.25f * static_cast<float>(i);
  }
  auto streams = std::make_unique<HipBuffer<float>>(kStreamFloats);
  streams->Upload(stream_data);
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    expected.insert(expected.end(), conv_data[b].begin(), conv_data[b].end());
    expected.insert(expected.end(), delta_data[b].begin(), delta_data[b].end());
  }
  expected.insert(expected.end(), stream_data.begin(), stream_data.end());
  HipBuffer<float*> table(2 * kBlocks);
  table.Upload(ptrs);
  HipBuffer<float> snapshot(expected.size());
  rocm::GdpSnapshotCopyLauncher(table.get(), table.get() + kBlocks, kBlocks,
                                streams->get(), snapshot.get(), kConvVecs,
                                kDeltaVecs, kStreamVecs, nullptr);
  CheckHip(hipDeviceSynchronize(), "snapshot copy sync");
  bool ok = SameBits("snapshot", snapshot.Download(), expected);
  std::vector<float> zero_conv(kConvFloats, -7.0f);
  std::vector<float> zero_delta(kDeltaFloats, -9.0f);
  std::vector<float> zero_stream(kStreamFloats, -11.0f);
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    conv[b]->Upload(zero_conv);
    delta[b]->Upload(zero_delta);
  }
  streams->Upload(zero_stream);
  rocm::GdpSnapshotRestoreLauncher(table.get(), table.get() + kBlocks, kBlocks,
                                   streams->get(), snapshot.get(), kConvVecs,
                                   kDeltaVecs, kStreamVecs, nullptr);
  CheckHip(hipDeviceSynchronize(), "snapshot restore sync");
  for (std::uint32_t b = 0; b < kBlocks; ++b) {
    ok = SameBits("restore conv", conv[b]->Download(), conv_data[b]) && ok;
    ok = SameBits("restore delta", delta[b]->Download(), delta_data[b]) && ok;
  }
  ok = SameBits("restore streams", streams->Download(), stream_data) && ok;
  return ok;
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
    char label[96];
    // One CPU reference per token count; both recurrence forms are held
    // to it.
    const int counts[] = {1, 7, 300, 2048};
    for (int tokens : counts) {
      const Inputs in = MakeInputs(tokens, 0x51ED270Bu + tokens);
      const std::vector<double> conv_state(in.conv_state.begin(),
                                           in.conv_state.end());
      std::vector<double> state(in.delta_state.begin(), in.delta_state.end());
      const CpuOutputs cpu = CpuLayer(in, tokens, conv_state, state);
      if (tokens <= 300) {
        std::snprintf(label, sizeof label, "T=%d", tokens);
        pass = Report(label, RunGpu(in, {tokens}, Recurrence::kPerToken), cpu,
                      true) &&
               pass;
      }
      std::snprintf(label, sizeof label, "T=%d chunked", tokens);
      pass = Report(label, RunGpu(in, {tokens}, Recurrence::kChunked), cpu,
                    true) &&
             pass;
    }
    // 300 tokens as 100 + 1 + 199 through the carried state must equal the
    // whole run, for both kernels.
    {
      constexpr int kTokens = 300;
      const Inputs in = MakeInputs(kTokens, 0x51ED270Bu + kTokens);
      const std::vector<double> conv_state(in.conv_state.begin(),
                                           in.conv_state.end());
      std::vector<double> state(in.delta_state.begin(), in.delta_state.end());
      const CpuOutputs cpu = CpuLayer(in, kTokens, conv_state, state);
      const GpuOutputs whole = RunGpu(in, {100, 1, 199}, Recurrence::kPerToken);
      pass = Report("T=300 split 100+1+199", whole, cpu, false) && pass;
      const GpuOutputs chunked_split =
          RunGpu(in, {100, 1, 199}, Recurrence::kChunked);
      pass =
          Report("T=300 split 100+1+199 chunked", chunked_split, cpu, false) &&
          pass;
    }
    // Small verify front end vs the two-step chain, bit for bit.
    for (int tokens : {2, 7}) {
      pass = CheckSmallFrontBitwise(tokens, 0x51ED270Bu + tokens) && pass;
    }
    // Half planes vs half-rounded float planes, bit for bit.
    for (int tokens : {1, 9, 100, 512, 2048}) {
      std::printf("plane prep half T=%d\n", tokens);
      pass = CheckPlanePrepHalfBitwise(tokens, 0x51ED270Bu + tokens) && pass;
    }
    pass = CheckSnapshotRoundTrip() && pass;
    std::printf("%s\n", pass ? "PASS gdp kernels" : "FAIL gdp kernels");
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::printf("FAIL gdp kernels: %s\n", error.what());
    return 1;
  }
}
