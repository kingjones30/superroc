// Latent-MoE kernels against host formulas with double accumulators: the
// router over 512 experts, and the routed experts over real-size random
// MXFP4 weights (512 experts, 768 -> 4096 -> 768 blocks in the GGUF layout).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kRmsEps = 1e-5f;  // CONTRACT §1 layer_norm_rms_epsilon
/// The CPU reference's clamped squared ReLU (reference.cpp
/// ClampedSquaredRelu, limit 16): relu(16 * tanh(x / 16))^2. The float
/// overload is what the device kernels apply element by element.
constexpr float kReluClamp = 16.0f;
float ClampedSquaredRelu(float x) {
  const float clamped = std::max(0.0f, kReluClamp * std::tanh(x / kReluClamp));
  return clamped * clamped;
}
double ClampedSquaredRelu(double x) {
  const double clamped = std::max(0.0, 16.0 * std::tanh(x / 16.0));
  return clamped * clamped;
}
// f32 paths against the exact formula, and how far the 8-bit activation path
// may sit from it (CONTRACT §8's reduced-precision allowance).
constexpr double kTolerance = 1e-3;
constexpr double kQuantizedTolerance = 2e-2;

/// Progress to stderr, which is unbuffered: a launch that never returns is
/// then visible even when stdout is a pipe.
void Stage(const char* what) {
  std::fprintf(stderr, "  stage: %s\n", what);
}

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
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

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref) {
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  }
  if (scale == 0.0) {
    scale = 1.0;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double error =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    worst = std::max(worst, OrInf(error / scale));
  }
  return worst;
}

/// The sixteen E2M1 values, in the nibble order GGUF stores.
constexpr float kE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                             4.0f,  6.0f,  0.0f,  -0.5f, -1.0f, -1.5f,
                             -2.0f, -3.0f, -4.0f, -6.0f};

double E8m0ToDouble(std::uint8_t e) {
  return e == 0 ? std::ldexp(1.0, -126) : std::ldexp(1.0, e - 127);
}

/// One MXFP4 row product in double: sum_d w[row][d] * x[d]. Byte q of a block
/// carries element q in its low nibble and element q + 16 in its high nibble.
double Mxfp4Row(const std::uint8_t* matrix, std::size_t row, std::size_t blocks,
                const std::vector<double>& x) {
  const std::uint8_t* base = matrix + row * blocks * 17;
  double total = 0.0;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = base + b * 17;
    const double scale = E8m0ToDouble(blk[0]);
    const std::uint8_t* qs = blk + 1;
    double part = 0.0;
    for (std::size_t q = 0; q < 16; ++q) {
      part += x[b * 32 + q] * kE2m1[qs[q] & 0xF];
      part += x[b * 32 + q + 16] * kE2m1[qs[q] >> 4];
    }
    total += scale * part;
  }
  return total;
}

struct RouterRef {
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
};

RouterRef CpuRouter(const std::vector<float>& sc,
                    const std::vector<float>& gate, const std::vector<float>& b,
                    std::uint32_t tokens) {
  RouterRef out;
  out.ids.assign(static_cast<std::size_t>(tokens) * nc::kMoeTopK, 0);
  out.weights.assign(static_cast<std::size_t>(tokens) * nc::kMoeTopK, 0.0f);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* row =
        sc.data() + static_cast<std::size_t>(t) * nc::kMoeRouterIn;
    std::vector<double> prob(nc::kMoeExperts, 0.0);
    std::vector<double> score(nc::kMoeExperts, 0.0);
    for (std::uint32_t e = 0; e < nc::kMoeExperts; ++e) {
      const float* g =
          gate.data() + static_cast<std::size_t>(e) * nc::kMoeRouterIn;
      double s = 0.0;
      for (std::uint32_t d = 0; d < nc::kMoeRouterIn; ++d) {
        s += static_cast<double>(row[d]) * static_cast<double>(g[d]);
      }
      prob[e] = 1.0 / (1.0 + std::exp(-s));
      score[e] = prob[e] + b[e];
    }
    std::vector<std::uint32_t> order(nc::kMoeExperts);
    for (std::uint32_t e = 0; e < nc::kMoeExperts; ++e) {
      order[e] = e;
    }
    std::sort(order.begin(), order.end(),
              [&](std::uint32_t a, std::uint32_t c) {
                if (score[a] != score[c]) {
                  return score[a] > score[c];
                }
                return a < c;
              });
    double sum = 0.0;
    for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
      sum += prob[order[k]];
    }
    const double norm = sum > 0.0 ? nc::kMoeWeightsScale / sum : 0.0;
    for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
      out.ids[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          static_cast<std::int32_t>(order[k]);
      out.weights[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          static_cast<float>(prob[order[k]] * norm);
    }
  }
  return out;
}

std::vector<float> CpuRouted(const std::vector<float>& z,
                             const std::vector<std::int32_t>& ids,
                             const std::vector<float>& weights,
                             const std::uint8_t* up, const std::uint8_t* down,
                             const std::vector<float>& routed_norm,
                             std::uint32_t tokens) {
  std::vector<float> out(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    std::vector<double> zt(nc::kMoeLatent);
    for (std::uint32_t d = 0; d < nc::kMoeLatent; ++d) {
      zt[d] = z[static_cast<std::size_t>(t) * nc::kMoeLatent + d];
    }
    std::vector<double> acc(nc::kMoeLatent, 0.0);
    for (std::uint32_t slot = 0; slot < nc::kMoeTopK; ++slot) {
      const std::uint32_t expert = static_cast<std::uint32_t>(
          ids[static_cast<std::size_t>(t) * nc::kMoeTopK + slot]);
      const double wgt =
          weights[static_cast<std::size_t>(t) * nc::kMoeTopK + slot];
      const std::uint8_t* up_e = up + expert * nc::kMoeUpExpertBytes;
      const std::uint8_t* down_e = down + expert * nc::kMoeDownExpertBytes;
      std::vector<double> hidden(nc::kMoeExpertHidden);
      for (std::uint32_t r = 0; r < nc::kMoeExpertHidden; ++r) {
        const double v = Mxfp4Row(up_e, r, nc::kMoeLatent / 32, zt);
        hidden[r] = ClampedSquaredRelu(v);
      }
      for (std::uint32_t r = 0; r < nc::kMoeLatent; ++r) {
        acc[r] += wgt * Mxfp4Row(down_e, r, nc::kMoeExpertHidden / 32, hidden);
      }
    }
    double ss = 0.0;
    for (std::uint32_t d = 0; d < nc::kMoeLatent; ++d) {
      ss += acc[d] * acc[d];
    }
    const double scale = 1.0 / std::sqrt(ss / nc::kMoeLatent + kRmsEps);
    for (std::uint32_t d = 0; d < nc::kMoeLatent; ++d) {
      out[static_cast<std::size_t>(t) * nc::kMoeLatent + d] =
          static_cast<float>(acc[d] * scale * routed_norm[d]);
    }
  }
  return out;
}

/// Round to nearest even in half precision, the conversion the device stores
/// each q8_1 block scale with. The scales here stay well inside the half
/// range; a value outside it is returned unchanged.
float HalfRound(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = bits & 0x80000000u;
  std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
  const std::uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent < -14 || exponent > 15) {
    return value;
  }
  std::uint32_t mant = mantissa | 0x800000u;
  constexpr std::uint32_t kShift = 13;
  const std::uint32_t dropped = mant & ((1u << kShift) - 1u);
  const std::uint32_t halfway = 1u << (kShift - 1u);
  mant >>= kShift;
  if (dropped > halfway || (dropped == halfway && (mant & 1u) != 0u)) {
    ++mant;
  }
  if (mant == 0x800u) {
    mant = 0x400u;
    ++exponent;
  }
  // mant is the half significand in units of 2^-10: expand it as an ordinary
  // float, mant / 1024 * 2^exponent, instead of reinterpreting half bits as
  // float bits.
  const float result = std::ldexp(static_cast<float>(mant) / 1024.0f, exponent);
  return sign != 0 ? -result : result;
}

/// One q8_1 block as the device writes it.
struct Q8BlockRef {
  float d;
  std::int8_t q[32];
};

/// The device quantization of 32 contiguous values: amax / 127 in float, the
/// quants rounded from the float quotient, the scale stored as half.
Q8BlockRef QuantizeBlock(const std::vector<float>& x, std::size_t base) {
  float amax = 0.0f;
  for (std::size_t i = 0; i < 32; ++i) {
    amax = std::max(amax, std::fabs(x[base + i]));
  }
  const float d = amax / 127.0f;
  Q8BlockRef out{};
  out.d = HalfRound(d);
  for (std::size_t i = 0; i < 32; ++i) {
    out.q[i] = amax == 0.0f
                   ? 0
                   : static_cast<std::int8_t>(std::round(x[base + i] / d));
  }
  return out;
}

/// The device block dot in double: one 32-value MXFP4 block against one q8_1
/// block. The device lookup table carries the doubled code values and the
/// kernel's 0.5 scale factor halves them back, so the dot equals the plain
/// kE2m1 table times the block scale — exactly this reference. (An earlier
/// version halved the scale here as well, which relu(x)^2's uniform scaling
/// hid behind the rmsnorm; the clamped activation exposes it.)
double Mxfp4Q8BlockRef(const std::uint8_t* matrix, std::size_t row,
                       std::size_t blocks_per_row, std::size_t block,
                       const Q8BlockRef& q8) {
  const std::uint8_t* blk = matrix + (row * blocks_per_row + block) * 17;
  const double d = E8m0ToDouble(blk[0]) * static_cast<double>(q8.d);
  double sum = 0.0;
  for (std::size_t i = 0; i < 16; ++i) {
    sum += static_cast<double>(kE2m1[blk[1 + i] & 0xF]) * q8.q[i];
    sum += static_cast<double>(kE2m1[blk[1 + i] >> 4]) * q8.q[i + 16];
  }
  return d * sum;
}

/// The quantized-activation routed path as the kernels run it: z to q8_1,
/// the up projections with the clamped squared ReLU, h to q8_1, the down
/// projections, the
/// weighted sum and rmsnorm * routed_norm.
std::vector<float> CpuRoutedQuantized(const std::vector<float>& z,
                                      const std::vector<std::int32_t>& ids,
                                      const std::vector<float>& weights,
                                      const std::uint8_t* up,
                                      const std::uint8_t* down,
                                      const std::vector<float>& routed_norm,
                                      std::uint32_t tokens) {
  constexpr std::size_t kUpBlocks = nc::kMoeLatent / 32;
  constexpr std::size_t kDownBlocks = nc::kMoeExpertHidden / 32;
  std::vector<float> out(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  std::vector<Q8BlockRef> z8(static_cast<std::size_t>(tokens) * kUpBlocks);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::size_t b = 0; b < kUpBlocks; ++b) {
      z8[static_cast<std::size_t>(t) * kUpBlocks + b] = QuantizeBlock(
          z, static_cast<std::size_t>(t) * nc::kMoeLatent + b * 32);
    }
  }
  for (std::uint32_t t = 0; t < tokens; ++t) {
    std::vector<float> h(
        static_cast<std::size_t>(nc::kMoeTopK) * nc::kMoeExpertHidden, 0.0f);
    for (std::size_t slot = 0; slot < nc::kMoeTopK; ++slot) {
      const std::uint32_t expert = static_cast<std::uint32_t>(
          ids[static_cast<std::size_t>(t) * nc::kMoeTopK + slot]);
      const std::uint8_t* up_e = up + expert * nc::kMoeUpExpertBytes;
      float* hrow = h.data() + slot * nc::kMoeExpertHidden;
      for (std::size_t r = 0; r < nc::kMoeExpertHidden; ++r) {
        double s = 0.0;
        for (std::size_t b = 0; b < kUpBlocks; ++b) {
          s += Mxfp4Q8BlockRef(up_e, r, kUpBlocks, b,
                               z8[static_cast<std::size_t>(t) * kUpBlocks + b]);
        }
        hrow[r] = ClampedSquaredRelu(static_cast<float>(s));
      }
    }
    std::vector<Q8BlockRef> h8(static_cast<std::size_t>(nc::kMoeTopK) *
                               kDownBlocks);
    for (std::size_t slot = 0; slot < nc::kMoeTopK; ++slot) {
      for (std::size_t b = 0; b < kDownBlocks; ++b) {
        h8[slot * kDownBlocks + b] =
            QuantizeBlock(h, slot * nc::kMoeExpertHidden + b * 32);
      }
    }
    std::vector<double> acc(nc::kMoeLatent, 0.0);
    for (std::size_t slot = 0; slot < nc::kMoeTopK; ++slot) {
      const std::uint32_t expert = static_cast<std::uint32_t>(
          ids[static_cast<std::size_t>(t) * nc::kMoeTopK + slot]);
      const double wgt =
          weights[static_cast<std::size_t>(t) * nc::kMoeTopK + slot];
      const std::uint8_t* down_e = down + expert * nc::kMoeDownExpertBytes;
      for (std::size_t r = 0; r < nc::kMoeLatent; ++r) {
        double s = 0.0;
        for (std::size_t b = 0; b < kDownBlocks; ++b) {
          s += Mxfp4Q8BlockRef(down_e, r, kDownBlocks, b,
                               h8[slot * kDownBlocks + b]);
        }
        acc[r] += wgt * s;
      }
    }
    double ss = 0.0;
    for (std::size_t d = 0; d < nc::kMoeLatent; ++d) {
      ss += acc[d] * acc[d];
    }
    const double scale = 1.0 / std::sqrt(ss / nc::kMoeLatent + kRmsEps);
    for (std::size_t d = 0; d < nc::kMoeLatent; ++d) {
      out[static_cast<std::size_t>(t) * nc::kMoeLatent + d] =
          static_cast<float>(acc[d] * scale * routed_norm[d]);
    }
  }
  return out;
}

/// Random block bytes with a tame E8M0 scale (2^-7..2^0) in every block.
void FillMxfp4(std::vector<std::uint32_t>* storage, std::uint32_t seed,
               std::size_t bytes) {
  storage->resize(bytes / sizeof(std::uint32_t));
  std::uint32_t state = seed;
  for (std::uint32_t& word : *storage) {
    word = NextRandom(&state);
  }
  auto* data = reinterpret_cast<std::uint8_t*>(storage->data());
  const std::size_t blocks = bytes / 17;
  for (std::size_t b = 0; b < blocks; ++b) {
    data[b * 17] = static_cast<std::uint8_t>(120 + (b % 8));
  }
}

bool RunRouted(std::uint32_t tokens, std::uint32_t seed) {
  const std::size_t experts = nc::kMoeExperts;
  const std::size_t up_bytes = experts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = experts * nc::kMoeDownExpertBytes;
  std::vector<std::uint32_t> up_words;
  std::vector<std::uint32_t> down_words;
  FillMxfp4(&up_words, seed + 1, up_bytes);
  FillMxfp4(&down_words, seed + 2, down_bytes);
  auto* up = reinterpret_cast<const std::uint8_t*>(up_words.data());
  auto* down = reinterpret_cast<const std::uint8_t*>(down_words.data());

  const std::vector<float> sc = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeRouterIn, seed + 3, 1.0f);
  const std::vector<float> gate =
      MakeValues(experts * nc::kMoeRouterIn, seed + 4, 0.05f);
  const std::vector<float> bias = MakeValues(experts, seed + 5, 0.5f);
  const std::vector<float> z = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeLatent, seed + 6, 0.5f);
  const std::vector<float> norm = MakeValues(nc::kMoeLatent, seed + 7, 1.0f);

  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<std::int32_t> dids(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  HipBuffer<float> dweights(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  HipBuffer<float> dz(z.size());
  HipBuffer<float> dnorm(norm.size());
  HipBuffer<float> dout(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  HipBuffer<std::uint8_t> dup(up_bytes);
  HipBuffer<std::uint8_t> ddown(down_bytes);
  CheckHip(hipMemcpy(dsc.get(), sc.data(), dsc.bytes(), hipMemcpyHostToDevice),
           "copy sc");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "copy gate");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "copy bias");
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy z");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "copy norm");
  CheckHip(hipMemcpy(dup.get(), up, up_bytes, hipMemcpyHostToDevice),
           "copy up experts");
  CheckHip(hipMemcpy(ddown.get(), down, down_bytes, hipMemcpyHostToDevice),
           "copy down experts");

  Stage("moe: router launch");
  const bool router_ran =
      nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                    dweights.get(), tokens, nullptr);
  Stage("moe: router sync");
  CheckHip(hipDeviceSynchronize(), "sync router");
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) *
                                nc::kMoeTopK);
  std::vector<float> weights(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  CheckHip(
      hipMemcpy(ids.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");
  CheckHip(hipMemcpy(weights.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "read weights");
  const RouterRef ref = CpuRouter(sc, gate, bias, tokens);
  const bool ids_ok = ids == ref.ids;
  const double weight_error = MaxRelativeError(weights, ref.weights);

  Stage("moe: routed launch");
  const bool routed_ran = nc::MoeRouted(dz.get(), dids.get(), dweights.get(),
                                        dup.get(), ddown.get(), dnorm.get(),
                                        dout.get(), tokens, kRmsEps, nullptr);
  Stage("moe: routed sync");
  CheckHip(hipDeviceSynchronize(), "sync routed");
  Stage("moe: host compare");
  std::vector<float> gpu(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  CheckHip(
      hipMemcpy(gpu.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "read routed");
  const std::vector<float> exact =
      CpuRouted(z, ids, weights, up, down, norm, tokens);
  const double exact_error = MaxRelativeError(gpu, exact);
  // The quantized-activation path is checked twice: against the same
  // quantization computed here (tight), and against the exact formula, which
  // is what 8-bit activations cost.
  const bool fast = tokens <= nc::kMoeRoutedFastTokens;
  double routed_error = exact_error;
  if (fast) {
    const std::vector<float> model =
        CpuRoutedQuantized(z, ids, weights, up, down, norm, tokens);
    routed_error = MaxRelativeError(gpu, model);
  }
  std::printf(
      "moe tokens=%u: router ids %s weights rel %.3e routed rel %.3e "
      "exact rel %.3e\n",
      tokens, ids_ok ? "ok" : "BAD", weight_error, routed_error, exact_error);
  if (tokens == 2 || tokens == 3 || tokens == 4) {
    // All rows share the same experts in different positions. Their
    // activations and combination weights remain independent.
    auto routes = ids;
    for (unsigned row = 1; row < tokens; ++row)
      for (unsigned i = 0; i < nc::kMoeTopK; ++i)
        routes[row * nc::kMoeTopK + i] = ids[(i + row) % nc::kMoeTopK];
    CheckHip(hipMemcpy(dids.get(), routes.data(), dids.bytes(),
                       hipMemcpyHostToDevice),
             "repeated routes");
    std::vector<float> results[2] = {gpu, gpu};
    for (int grouped = 0; grouped < 2; ++grouped) {
      if (!nc::MoeRouted(dz.get(), dids.get(), dweights.get(), dup.get(),
                         ddown.get(), dnorm.get(), dout.get(), tokens, kRmsEps,
                         nullptr, grouped != 0))
        return false;
      CheckHip(hipMemcpy(results[grouped].data(), dout.get(), dout.bytes(),
                         hipMemcpyDeviceToHost),
               "read repeated experts");
    }
    if (results[0] != results[1])
      return false;
  }
  const bool exact_ok = !fast || exact_error <= kQuantizedTolerance;
  return router_ran && routed_ran && ids_ok && weight_error <= kTolerance &&
         routed_error <= kTolerance && exact_ok;
}

bool SameBytes(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

/// Router with floor 0 matches the call without the new parameters byte for
/// byte; with floor 0.05 slots below the share read weight 0 (and id -2 with
/// leave_out, the real id without), every other slot byte-equal.
bool TestRouterFloor() {
  Stage("floor: router");
  const std::uint32_t tokens = 2;
  const std::size_t slots = static_cast<std::size_t>(tokens) * nc::kMoeTopK;
  // One stream row of ones; expert 0 sees +3.072, the rest -3.072. Expert 0
  // takes about 0.71 of the weight, each of the next nine about 0.03: below
  // 0.05 with room for float rounding on both sides.
  std::vector<float> sc(slots / nc::kMoeTopK * nc::kMoeRouterIn, 1.0f);
  std::vector<float> gate(
      static_cast<std::size_t>(nc::kMoeExperts) * nc::kMoeRouterIn, -0.001f);
  for (std::uint32_t d = 0; d < nc::kMoeRouterIn; ++d) {
    gate[d] = 0.001f;
  }
  std::vector<float> bias(nc::kMoeExperts, 0.0f);
  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<std::int32_t> dids(slots);
  HipBuffer<float> dweights(slots);
  CheckHip(hipMemcpy(dsc.get(), sc.data(), dsc.bytes(), hipMemcpyHostToDevice),
           "copy sc");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "copy gate");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "copy bias");
  std::vector<std::int32_t> ids0(slots), ids1(slots), ids2(slots);
  std::vector<float> w0(slots), w1(slots), w2(slots);
  const auto readback = [&] {
    CheckHip(
        hipMemcpy(ids1.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
        "read ids");
    CheckHip(hipMemcpy(w1.data(), dweights.get(), dweights.bytes(),
                       hipMemcpyDeviceToHost),
             "read weights");
  };
  if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router");
  CheckHip(
      hipMemcpy(ids0.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");
  CheckHip(hipMemcpy(w0.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "read weights");
  if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr, 0.0f, false)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router");
  readback();
  if (ids1 != ids0 || !SameBytes(w1, w0)) {
    std::printf("floor 0 differs from the call without floor\n");
    return false;
  }
  if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr, 0.05f, true)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router");
  readback();
  if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr, 0.05f, false)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router");
  CheckHip(
      hipMemcpy(ids2.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");
  CheckHip(hipMemcpy(w2.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "read weights");
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::size_t base = static_cast<std::size_t>(t) * nc::kMoeTopK;
    if (ids1[base] != ids0[base] || w1[base] != w0[base] || w1[base] == 0.0f ||
        w0[base + 1] == 0.0f) {
      std::printf("floor 0.05: slot 0 not kept or nothing to leave out\n");
      return false;
    }
    for (std::uint32_t k = 1; k < nc::kMoeTopK; ++k) {
      if (ids1[base + k] != -2 || w1[base + k] != 0.0f ||
          ids2[base + k] != ids0[base + k] || w2[base + k] != 0.0f) {
        std::printf("floor 0.05: slot %u not left out\n", k);
        return false;
      }
    }
    if (ids2[base] != ids0[base] || w2[base] != w0[base]) {
      std::printf("floor 0.05 without leave_out changed slot 0\n");
      return false;
    }
  }
  std::printf("floor router crafted: ok\n");
  // Random rows: a zeroed slot holds less than the 0.05 share (within float
  // rounding), any other slot is byte-equal to the run without the floor.
  for (std::uint32_t seed : {11u, 12u}) {
    sc = MakeValues(static_cast<std::size_t>(tokens) * nc::kMoeRouterIn,
                    seed + 1, 1.0f);
    gate =
        MakeValues(static_cast<std::size_t>(nc::kMoeExperts) * nc::kMoeRouterIn,
                   seed + 2, 0.05f);
    bias = MakeValues(nc::kMoeExperts, seed + 3, 0.5f);
    CheckHip(
        hipMemcpy(dsc.get(), sc.data(), dsc.bytes(), hipMemcpyHostToDevice),
        "copy sc");
    CheckHip(hipMemcpy(dgate.get(), gate.data(), dgate.bytes(),
                       hipMemcpyHostToDevice),
             "copy gate");
    CheckHip(hipMemcpy(dbias.get(), bias.data(), dbias.bytes(),
                       hipMemcpyHostToDevice),
             "copy bias");
    if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                       dweights.get(), tokens, nullptr)) {
      return false;
    }
    CheckHip(hipDeviceSynchronize(), "sync router");
    CheckHip(
        hipMemcpy(ids0.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
        "read ids");
    CheckHip(hipMemcpy(w0.data(), dweights.get(), dweights.bytes(),
                       hipMemcpyDeviceToHost),
             "read weights");
    if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                       dweights.get(), tokens, nullptr, 0.05f, true)) {
      return false;
    }
    CheckHip(hipDeviceSynchronize(), "sync router");
    readback();
    // Picks are ordered by biased score, so the largest probability need not
    // sit in slot 0: the slot that always stays is the heaviest weight.
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::size_t base = static_cast<std::size_t>(t) * nc::kMoeTopK;
      std::size_t top = base;
      for (std::uint32_t k = 1; k < nc::kMoeTopK; ++k) {
        if (w0[base + k] > w0[top]) {
          top = base + k;
        }
      }
      for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
        const std::size_t i = base + k;
        if (i == top) {
          if (ids1[i] != ids0[i] || w1[i] != w0[i]) {
            std::printf("floor 0.05: heaviest slot changed\n");
            return false;
          }
          continue;
        }
        if (w1[i] == 0.0f) {
          if (ids1[i] != -2 ||
              !(w0[i] <= 0.05f * nc::kMoeWeightsScale + 1e-6f)) {
            std::printf("floor 0.05: zeroed slot above the share\n");
            return false;
          }
        } else {
          if (ids1[i] != ids0[i] || w1[i] != w0[i] ||
              !(w0[i] >= 0.05f * nc::kMoeWeightsScale - 1e-6f)) {
            std::printf("floor 0.05: kept slot changed or below the share\n");
            return false;
          }
        }
      }
    }
  }
  std::printf("floor router random: ok\n");
  return true;
}

/// Routed passes with left-out slots: id -2 and weight 0 reads no expert and
/// writes nothing the combine uses, so the output is byte-equal to the run
/// where those slots keep their id with weight 0, to a rerun after NaN
/// inputs poisoned the slot scratch, and across dedup on and off.
bool TestRoutedLeftOut(std::uint32_t tokens) {
  Stage("left-out: routed");
  const std::size_t slots = static_cast<std::size_t>(tokens) * nc::kMoeTopK;
  const std::size_t up_bytes = nc::kMoeExperts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = nc::kMoeExperts * nc::kMoeDownExpertBytes;
  std::vector<std::uint32_t> up_words;
  std::vector<std::uint32_t> down_words;
  FillMxfp4(&up_words, tokens + 1, up_bytes);
  FillMxfp4(&down_words, tokens + 2, down_bytes);
  const auto* up = reinterpret_cast<const std::uint8_t*>(up_words.data());
  const auto* down = reinterpret_cast<const std::uint8_t*>(down_words.data());
  const std::vector<float> sc = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeRouterIn, tokens + 3, 1.0f);
  const std::vector<float> gate =
      MakeValues(nc::kMoeExperts * nc::kMoeRouterIn, tokens + 4, 0.05f);
  const std::vector<float> bias = MakeValues(nc::kMoeExperts, tokens + 5, 0.5f);
  std::vector<float> z = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeLatent, tokens + 6, 0.5f);
  const std::vector<float> norm = MakeValues(nc::kMoeLatent, tokens + 7, 1.0f);
  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<std::int32_t> dids(slots);
  HipBuffer<float> dweights(slots);
  HipBuffer<float> dz(z.size());
  HipBuffer<float> dnorm(norm.size());
  HipBuffer<float> dout(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  HipBuffer<std::uint8_t> dup(up_bytes);
  HipBuffer<std::uint8_t> ddown(down_bytes);
  CheckHip(hipMemcpy(dsc.get(), sc.data(), dsc.bytes(), hipMemcpyHostToDevice),
           "copy sc");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "copy gate");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "copy bias");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "copy norm");
  CheckHip(hipMemcpy(dup.get(), up, up_bytes, hipMemcpyHostToDevice),
           "copy up experts");
  CheckHip(hipMemcpy(ddown.get(), down, down_bytes, hipMemcpyHostToDevice),
           "copy down experts");
  if (!nc::MoeRouter(dsc.get(), dgate.get(), dbias.get(), dids.get(),
                     dweights.get(), tokens, nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync router");
  std::vector<std::int32_t> ids(slots);
  std::vector<float> weights(slots);
  CheckHip(
      hipMemcpy(ids.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");
  CheckHip(hipMemcpy(weights.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "read weights");
  const auto run = [&](const std::vector<std::int32_t>& in_ids,
                       const std::vector<float>& in_weights, bool dedup,
                       std::vector<float>* out) {
    CheckHip(hipMemcpy(dids.get(), in_ids.data(), dids.bytes(),
                       hipMemcpyHostToDevice),
             "copy ids");
    CheckHip(hipMemcpy(dweights.get(), in_weights.data(), dweights.bytes(),
                       hipMemcpyHostToDevice),
             "copy weights");
    if (!nc::MoeRouted(dz.get(), dids.get(), dweights.get(), dup.get(),
                       ddown.get(), dnorm.get(), dout.get(), tokens, kRmsEps,
                       nullptr, dedup)) {
      return false;
    }
    CheckHip(hipDeviceSynchronize(), "sync routed");
    CheckHip(
        hipMemcpy(out->data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
        "read routed");
    return true;
  };
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy z");
  // Some slots left out, and all but slot 0 left out.
  std::vector<std::int32_t> ids_some = ids, ids_all = ids;
  std::vector<float> w_some = weights, w_all = weights;
  std::vector<std::int32_t> ref_some = ids, ref_all = ids;
  std::vector<float> refw_some = weights, refw_all = weights;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::size_t base = static_cast<std::size_t>(t) * nc::kMoeTopK;
    for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
      const bool some = k >= nc::kMoeTopK - 2;
      const bool all = k >= 1;
      if (some) {
        ids_some[base + k] = -2;
        w_some[base + k] = 0.0f;
        refw_some[base + k] = 0.0f;
      }
      if (all) {
        ids_all[base + k] = -2;
        w_all[base + k] = 0.0f;
        refw_all[base + k] = 0.0f;
      }
    }
  }
  std::vector<float> plain_some(slots / nc::kMoeTopK * nc::kMoeLatent);
  std::vector<float> plain_all(plain_some.size());
  std::vector<float> ref_out(plain_some.size());
  std::vector<float> rerun(plain_some.size());
  if (!run(ids_some, w_some, false, &plain_some) ||
      !run(ids_some, w_some, true, &rerun) || rerun != plain_some) {
    std::printf("left-out tokens=%u: dedup changed the output\n", tokens);
    return false;
  }
  if (!run(ref_some, refw_some, false, &ref_out) || ref_out != plain_some) {
    std::printf("left-out tokens=%u: zero weight with id differs\n", tokens);
    return false;
  }
  if (!run(ref_some, refw_some, true, &ref_out) || ref_out != plain_some) {
    std::printf("left-out tokens=%u: zero weight with id differs (dedup)\n",
                tokens);
    return false;
  }
  // Poison the slot scratch with NaN inputs, then rerun over it.
  std::vector<float> nan_z(z.size(), NAN);
  CheckHip(hipMemcpy(dz.get(), nan_z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy nan z");
  if (!nc::MoeRouted(dz.get(), dids.get(), dweights.get(), dup.get(),
                     ddown.get(), dnorm.get(), dout.get(), tokens, kRmsEps,
                     nullptr, false)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync poisoned routed");
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "restore z");
  if (!run(ids_some, w_some, false, &rerun) || rerun != plain_some) {
    std::printf("left-out tokens=%u: NaN scratch leaked\n", tokens);
    return false;
  }
  if (!run(ids_all, w_all, false, &plain_all) ||
      !run(ids_all, w_all, true, &rerun) || rerun != plain_all) {
    std::printf("left-out tokens=%u: all-but-one dedup changed output\n",
                tokens);
    return false;
  }
  if (!run(ref_all, refw_all, false, &ref_out) || ref_out != plain_all) {
    std::printf("left-out tokens=%u: all-but-one zero weight differs\n",
                tokens);
    return false;
  }
  std::printf("left-out tokens=%u: ok\n", tokens);
  return true;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunRouted(2, 0x7f4a7c15u) && ok;  // quantized-activation path
  ok = RunRouted(3, 0x7f4a7c18u) && ok;
  ok = RunRouted(4, 0x7f4a7c17u) && ok;
  ok = RunRouted(9, 0x7f4a7c16u) && ok;  // one-block-per-token path
  ok = TestRouterFloor() && ok;
  ok = TestRoutedLeftOut(1) && ok;
  ok = TestRoutedLeftOut(2) && ok;
  ok = TestRoutedLeftOut(4) && ok;
  ok = TestRoutedLeftOut(8) && ok;
  ok =
      !nc::MoeRouter(nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr) &&
      ok;
  ok = !nc::MoeRouted(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, 1, kRmsEps, nullptr) &&
       ok;
  std::printf("moe kernels: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
