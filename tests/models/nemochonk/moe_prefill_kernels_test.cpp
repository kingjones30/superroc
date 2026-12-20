// MoePrefill checks: the tiled prefill path (router GEMM + top-10, counting
// sort, grouped W8A8 WMMA experts, combine) against the same host formulas
// in double as the routed-kernel test, at real size: 512 experts of
// 768 -> 4096 -> 768 GGUF MXFP4. The int8-activation GEMM is the quantised
// class of CONTRACT §8, so the routed tolerance is 2e-2, not the f32 1e-3.
// The router's selected ids and weights are additionally required to EQUAL
// the decode router's f16 math (the f16 gate copy, SPEC step 9) on 4,096
// random tokens: the prefill router's rechecked dots run the decode
// kernel's accumulation order on the same f16 values, so both must match
// exactly.
//
// The MXFP4 oracle decodes rows with the shared dequantizer
// (src/core/quant/ggml_dequant.hpp: byte j holds element j in its low
// nibble and element j + 16 in its high nibble), and the expert activation
// is the clamped squared relu of CONTRACT §0,
// act(x) = (max(0, 16 * tanh(x / 16)))^2. Given a model file (argv[1] or
// $NEMOCHONK_MODEL), a few real layer-3 experts are additionally checked
// end to end against the same oracle.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "src/models/nemochonk/kernels/rocm/moe_prefill.hpp"
#include "tests/models/nemochonk/moe_prefill_decode_ref.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace ref = superroc::models::nemochonk::rocm::moe_prefill_test;
namespace {

constexpr float kRmsEps = 1e-5f;           // CONTRACT §1
constexpr double kRouterTolerance = 1e-3;  // weights vs the double oracle
constexpr double kRoutedTolerance = 2e-2;  // W8A8 quantised class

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
    worst = std::max(worst, error / scale);
  }
  return worst;
}

/// One MXFP4 row times `x`, decoded by the shared dequantizer
/// (src/core/quant/ggml_dequant.hpp) and dotted in double. `blocks` is the
/// row's 32-element block count.
double Mxfp4Row(const std::uint8_t* matrix, std::size_t row, std::size_t blocks,
                const std::vector<double>& x) {
  const std::size_t k = blocks * 32;
  thread_local std::vector<float> w;
  w.resize(k);
  superroc::quant::DequantizeMXFP4(matrix + row * blocks * 17, w.data(), k);
  double total = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    total += static_cast<double>(w[i]) * x[i];
  }
  return total;
}

/// act(x) = (max(0, 16 * tanh(x / 16)))^2, CONTRACT §0.
double ClampedSquaredRelu(double x) {
  const double clamped = std::max(0.0, 16.0 * std::tanh(x / 16.0));
  return clamped * clamped;
}

/// The exact f32 value an f16 bit pattern stands for (all f16 -> f32
/// conversions are exact), for the host oracles: the decode router's f16
/// math multiplies these values.
float F16ToF32(std::uint16_t h) {
  const std::uint32_t bits16 = h;
  const std::uint32_t sign = bits16 >> 15;
  const std::uint32_t exp = (bits16 >> 10) & 0x1fu;
  const std::uint32_t man = bits16 & 0x3ffu;
  std::uint32_t bits = 0u;
  if (exp == 0u) {
    if (man == 0u) {
      bits = sign << 31;
    } else {
      // Subnormal: value = man * 2^-24; shift the leading one into the
      // hidden bit (n left shifts reach bit 10).
      std::uint32_t n = 0u;
      while ((man << n & 0x400u) == 0u) {
        ++n;
      }
      bits = (sign << 31) | ((113u - n) << 23) |
             (((man << (13u + n)) & 0x7fffffu));
    }
  } else if (exp == 31u) {
    bits = (sign << 31) | 0x7f800000u | (man != 0u ? 0x200000u : 0u);
  } else {
    bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

/// The device f16 gate copy read back as the exact f32 values the decode
/// math and the oracles use.
std::vector<float> HostGateF16Values(const std::uint16_t* dgate_f16) {
  std::vector<std::uint16_t> f16(static_cast<std::size_t>(nc::kMoeExperts) *
                                 nc::kMoeRouterIn);
  CheckHip(hipMemcpy(f16.data(), dgate_f16, f16.size() * sizeof(std::uint16_t),
                     hipMemcpyDeviceToHost),
           "read gate_f16");
  std::vector<float> values(f16.size());
  for (std::size_t i = 0; i < f16.size(); ++i) {
    values[i] = F16ToF32(f16[i]);
  }
  return values;
}

/// The router oracle (double accumulation over the f16 gate values), as in
/// the routed-kernel test.
void CpuRouterRange(const std::vector<float>& sc,
                    const std::vector<float>& gate, const std::vector<float>& b,
                    std::uint32_t tokens, std::uint32_t t_begin,
                    std::vector<std::int32_t>& ids,
                    std::vector<float>& weights) {
  for (std::uint32_t t = t_begin; t < tokens; ++t) {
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
      ids[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          static_cast<std::int32_t>(order[k]);
      weights[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          static_cast<float>(prob[order[k]] * norm);
    }
  }
}

/// The routed-path oracle over a token range (double), multithreaded by the
/// caller splitting the range.
void CpuRoutedRange(const std::vector<float>& z,
                    const std::vector<std::int32_t>& ids,
                    const std::vector<float>& weights, const std::uint8_t* up,
                    const std::uint8_t* down,
                    const std::vector<float>& routed_norm, std::uint32_t tokens,
                    std::uint32_t t_begin, std::uint32_t t_end,
                    std::vector<float>& out) {
  for (std::uint32_t t = t_begin; t < t_end; ++t) {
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
}

void ParallelRanges(
    std::uint32_t count,
    const std::function<void(std::uint32_t, std::uint32_t)>& fn) {
  const std::uint32_t threads =
      std::min<std::uint32_t>(std::thread::hardware_concurrency() == 0
                                  ? 8u
                                  : std::thread::hardware_concurrency(),
                              count == 0 ? 1u : count);
  std::vector<std::thread> pool;
  for (std::uint32_t i = 0; i < threads; ++i) {
    const std::uint32_t begin = count * i / threads;
    const std::uint32_t end = count * (i + 1) / threads;
    pool.emplace_back([&fn, begin, end]() { fn(begin, end); });
  }
  for (std::thread& th : pool) {
    th.join();
  }
}

/// Random block bytes with a tame E8M0 scale (2^-7..2^-1) in every block.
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

/// SPEC step 9: the prefill router's selected ids and weights must equal
/// the decode router's f16 math (the f16 gate copy) on 4,096 random tokens.
bool RunRouter(std::uint32_t tokens, std::uint32_t seed) {
  const std::vector<float> sc = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeRouterIn, seed + 1, 1.0f);
  const std::vector<float> gate =
      MakeValues(nc::kMoeExperts * nc::kMoeRouterIn, seed + 2, 0.05f);
  const std::vector<float> bias = MakeValues(nc::kMoeExperts, seed + 3, 0.5f);

  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<float> dlogits(static_cast<std::size_t>(tokens) * nc::kMoeExperts);
  HipBuffer<std::uint16_t> dgate_f16(static_cast<std::size_t>(nc::kMoeExperts) *
                                     nc::kMoeRouterIn);
  HipBuffer<std::int32_t> dids(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  HipBuffer<float> dweights(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  HipBuffer<std::int32_t> dref_ids(static_cast<std::size_t>(tokens) *
                                   nc::kMoeTopK);
  HipBuffer<float> dref_weights(static_cast<std::size_t>(tokens) *
                                nc::kMoeTopK);
  HipBuffer<float> dref_prob(static_cast<std::size_t>(tokens) *
                             nc::kMoeExperts);
  HipBuffer<float> dref_score(static_cast<std::size_t>(tokens) *
                              nc::kMoeExperts);
  CheckHip(hipMemcpy(dsc.get(), sc.data(), dsc.bytes(), hipMemcpyHostToDevice),
           "copy sc");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "copy gate");
  CheckHip(
      hipMemcpy(dbias.get(), bias.data(), dbias.bytes(), hipMemcpyHostToDevice),
      "copy bias");
  if (!nc::MoePrefillGateToF16(dgate.get(), dgate_f16.get(), nullptr)) {
    std::printf("moe_prefill router tokens=%u: gate f16 round failed\n",
                tokens);
    return false;
  }
  const std::vector<float> gate_f16 = HostGateF16Values(dgate_f16.get());

  Stage("router: decode-f16 reference");
  const bool ref_ran = ref::MoeDecodeF16Router(
      dsc.get(), dgate_f16.get(), dbias.get(), dref_prob.get(),
      dref_score.get(), dref_ids.get(), dref_weights.get(), tokens, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync reference router");
  Stage("router: prefill router");
  const bool prefill_ran = nc::MoePrefillRouter(
      dsc.get(), dgate_f16.get(), dbias.get(), dlogits.get(), dids.get(),
      dweights.get(), tokens, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync prefill router");

  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) *
                                nc::kMoeTopK);
  std::vector<float> weights(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
  std::vector<std::int32_t> ref_ids(static_cast<std::size_t>(tokens) *
                                    nc::kMoeTopK);
  std::vector<float> ref_weights(static_cast<std::size_t>(tokens) *
                                 nc::kMoeTopK);
  CheckHip(
      hipMemcpy(ids.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");
  CheckHip(hipMemcpy(weights.data(), dweights.get(), dweights.bytes(),
                     hipMemcpyDeviceToHost),
           "read weights");
  CheckHip(hipMemcpy(ref_ids.data(), dref_ids.get(), dref_ids.bytes(),
                     hipMemcpyDeviceToHost),
           "read reference ids");
  CheckHip(hipMemcpy(ref_weights.data(), dref_weights.get(),
                     dref_weights.bytes(), hipMemcpyDeviceToHost),
           "read reference weights");

  const bool sets_equal = ids == ref_ids;
  const double ref_weight_error = MaxRelativeError(weights, ref_weights);
  Stage("router: double oracle");
  std::vector<std::int32_t> oracle_ids(static_cast<std::size_t>(tokens) *
                                       nc::kMoeTopK);
  std::vector<float> oracle_weights(static_cast<std::size_t>(tokens) *
                                    nc::kMoeTopK);
  ParallelRanges(tokens, [&](std::uint32_t b, std::uint32_t e) {
    CpuRouterRange(sc, gate_f16, bias, tokens, b, oracle_ids, oracle_weights);
  });
  int set_flips = 0;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    std::vector<std::int32_t> a(ids.begin() + t * nc::kMoeTopK,
                                ids.begin() + (t + 1) * nc::kMoeTopK);
    std::vector<std::int32_t> c(oracle_ids.begin() + t * nc::kMoeTopK,
                                oracle_ids.begin() + (t + 1) * nc::kMoeTopK);
    std::sort(a.begin(), a.end());
    std::sort(c.begin(), c.end());
    if (a != c) {
      ++set_flips;
    }
  }
  const double weight_error = MaxRelativeError(weights, oracle_weights);
  std::printf(
      "moe_prefill router tokens=%u: vs decode-f16 router %s; weights rel vs"
      " ref %.3e; vs double oracle set flips %d weights rel %.3e\n",
      tokens, sets_equal ? "EQUAL" : "DIFFER", ref_weight_error, set_flips,
      weight_error);
  return ref_ran && prefill_ran && sets_equal && ref_weight_error <= 1e-6 &&
         set_flips == 0 && weight_error <= kRouterTolerance;
}

bool RunPrefill(std::uint32_t tokens, std::uint32_t seed) {
  const std::size_t experts = nc::kMoeExperts;
  const std::size_t up_bytes = experts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = experts * nc::kMoeDownExpertBytes;
  static std::vector<std::uint32_t> up_words;
  static std::vector<std::uint32_t> down_words;
  if (up_words.empty()) {
    Stage("prefill: random MXFP4 experts (host)");
    FillMxfp4(&up_words, seed + 1, up_bytes);
    FillMxfp4(&down_words, seed + 2, down_bytes);
  }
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
  HipBuffer<std::uint16_t> dgate_f16(experts * nc::kMoeRouterIn);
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
  if (!nc::MoePrefillGateToF16(dgate.get(), dgate_f16.get(), nullptr)) {
    std::printf("moe_prefill tokens=%u: gate f16 round failed\n", tokens);
    return false;
  }
  const std::vector<float> gate_f16 = HostGateF16Values(dgate_f16.get());
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy z");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "copy norm");
  CheckHip(hipMemcpy(dup.get(), up, up_bytes, hipMemcpyHostToDevice),
           "copy up experts");
  CheckHip(hipMemcpy(ddown.get(), down, down_bytes, hipMemcpyHostToDevice),
           "copy down experts");

  HipBuffer<std::uint8_t> dwork(nc::MoePrefillWorkBytes(tokens));
  Stage("prefill: MoePrefill launch");
  const bool ran =
      nc::MoePrefill(dsc.get(), dgate_f16.get(), dbias.get(), dz.get(),
                     dup.get(), ddown.get(), dnorm.get(), dout.get(), tokens,
                     kRmsEps, dwork.get(), dwork.bytes(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync MoePrefill");
  Stage("prefill: host compare");
  std::vector<float> gpu(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
  CheckHip(
      hipMemcpy(gpu.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "read out");

  std::vector<float> cpu(gpu.size());
  std::vector<std::int32_t> oracle_ids(static_cast<std::size_t>(tokens) *
                                       nc::kMoeTopK);
  std::vector<float> oracle_weights(static_cast<std::size_t>(tokens) *
                                    nc::kMoeTopK);
  Stage("prefill: router oracle");
  ParallelRanges(tokens, [&](std::uint32_t b, std::uint32_t e) {
    CpuRouterRange(sc, gate_f16, bias, tokens, b, oracle_ids, oracle_weights);
  });
  Stage("prefill: routed oracle");
  ParallelRanges(tokens, [&](std::uint32_t b, std::uint32_t e) {
    CpuRoutedRange(z, oracle_ids, oracle_weights, up, down, norm, tokens, b, e,
                   cpu);
  });
  const double error = MaxRelativeError(gpu, cpu);
  std::printf("moe_prefill tokens=%u: rel %.3e\n", tokens, error);
  return ran && error <= kRoutedTolerance;
}

/// Determinism gate (SPEC step 7): the same inputs must give bit-identical
/// token rows over 3 runs. The scatter is deterministic, so the sorted
/// layout, every per-pair tile and every combine sum is a pure function of
/// the routing; the three runs are compared bitwise (out) and by the sort
/// maps (pos_of_pair, token_of_pair).
bool RunDeterminism(std::uint32_t tokens, std::uint32_t seed) {
  const std::size_t experts = nc::kMoeExperts;
  const std::size_t up_bytes = experts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = experts * nc::kMoeDownExpertBytes;
  static std::vector<std::uint32_t> up_words;
  static std::vector<std::uint32_t> down_words;
  if (up_words.empty()) {
    Stage("determinism: random MXFP4 experts (host)");
    FillMxfp4(&up_words, seed + 11, up_bytes);
    FillMxfp4(&down_words, seed + 12, down_bytes);
  }
  auto* up = reinterpret_cast<const std::uint8_t*>(up_words.data());
  auto* down = reinterpret_cast<const std::uint8_t*>(down_words.data());

  const std::vector<float> sc = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeRouterIn, seed + 13, 1.0f);
  const std::vector<float> gate =
      MakeValues(experts * nc::kMoeRouterIn, seed + 14, 0.05f);
  const std::vector<float> bias = MakeValues(experts, seed + 15, 0.5f);
  const std::vector<float> z = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kMoeLatent, seed + 16, 0.5f);
  const std::vector<float> norm = MakeValues(nc::kMoeLatent, seed + 17, 1.0f);

  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<std::uint16_t> dgate_f16(gate.size());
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
  if (!nc::MoePrefillGateToF16(dgate.get(), dgate_f16.get(), nullptr)) {
    std::printf("moe_prefill determinism tokens=%u: gate f16 round failed\n",
                tokens);
    return false;
  }
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy z");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "copy norm");
  CheckHip(hipMemcpy(dup.get(), up, up_bytes, hipMemcpyHostToDevice),
           "copy up experts");
  CheckHip(hipMemcpy(ddown.get(), down, down_bytes, hipMemcpyHostToDevice),
           "copy down experts");

  HipBuffer<std::uint8_t> dwork(nc::MoePrefillWorkBytes(tokens));
  const nc::MoePrefillWork w = nc::MoePrefillMakeWork(dwork.get(), tokens);
  const std::size_t pairs = static_cast<std::size_t>(tokens) * nc::kMoeTopK;
  std::vector<float> first_out;
  std::vector<std::int32_t> first_pos;
  std::vector<std::int32_t> first_token;
  bool identical = true;
  for (int run = 0; run < 3; ++run) {
    Stage("determinism: MoePrefill launch");
    const bool ran =
        nc::MoePrefill(dsc.get(), dgate_f16.get(), dbias.get(), dz.get(),
                       dup.get(), ddown.get(), dnorm.get(), dout.get(), tokens,
                       kRmsEps, dwork.get(), dwork.bytes(), nullptr);
    CheckHip(hipDeviceSynchronize(), "sync MoePrefill");
    std::vector<float> out(static_cast<std::size_t>(tokens) * nc::kMoeLatent);
    std::vector<std::int32_t> pos(pairs);
    std::vector<std::int32_t> tok(pairs);
    CheckHip(
        hipMemcpy(out.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
        "read out");
    CheckHip(hipMemcpy(pos.data(), w.pos_of_pair, pairs * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost),
             "read pos_of_pair");
    CheckHip(hipMemcpy(tok.data(), w.token_of_pair,
                       pairs * sizeof(std::int32_t), hipMemcpyDeviceToHost),
             "read token_of_pair");
    if (run == 0) {
      first_out = out;
      first_pos = pos;
      first_token = tok;
      identical = ran;
      continue;
    }
    identical = identical && ran &&
                std::memcmp(out.data(), first_out.data(),
                            out.size() * sizeof(float)) == 0 &&
                pos == first_pos && tok == first_token;
  }
  std::printf("moe_prefill determinism tokens=%u: 3 runs %s\n", tokens,
              identical ? "IDENTICAL" : "DIFFER");
  return identical;
}

/// Real-weights check: layer-3 experts 0..9 read from the model file, run
/// end to end against the dequantizer oracle. The router is forced onto
/// exactly those experts (zero gate, so every probability is 0.5; the bias
/// ranks experts 0..9 first), so the other experts' zero-filled slots are
/// never read.
bool RunRealWeights(const char* model_path) {
  using superroc::core::GgmlType;
  using superroc::core::GgufReader;
  std::string error;
  const auto reader = GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::printf("moe_prefill real-weights: open failed: %s\n", error.c_str());
    return false;
  }
  const auto* up_info = reader->FindTensor("blk.3.ffn_up_exps.weight");
  const auto* down_info = reader->FindTensor("blk.3.ffn_down_exps.weight");
  if (up_info == nullptr || down_info == nullptr) {
    std::printf("moe_prefill real-weights: layer-3 expert tensors missing\n");
    return false;
  }
  const bool shapes_ok =
      up_info->type == GgmlType::kMXFP4 &&
      down_info->type == GgmlType::kMXFP4 &&
      up_info->dimensions == std::vector<std::uint64_t>{nc::kMoeLatent,
                                                        nc::kMoeExpertHidden,
                                                        nc::kMoeExperts} &&
      down_info->dimensions == std::vector<std::uint64_t>{nc::kMoeExpertHidden,
                                                          nc::kMoeLatent,
                                                          nc::kMoeExperts} &&
      up_info->size_bytes == nc::kMoeExperts * nc::kMoeUpExpertBytes &&
      down_info->size_bytes == nc::kMoeExperts * nc::kMoeDownExpertBytes;
  if (!shapes_ok) {
    std::printf(
        "moe_prefill real-weights: unexpected tensor type/shape (up type "
        "%d size %zu, down type %d size %zu)\n",
        static_cast<int>(up_info->type), up_info->size_bytes,
        static_cast<int>(down_info->type), down_info->size_bytes);
    return false;
  }

  constexpr std::uint32_t kTokens = 64;
  constexpr std::uint32_t kSeed = 0x5eed3eafu;
  const std::size_t up_bytes = nc::kMoeExperts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = nc::kMoeExperts * nc::kMoeDownExpertBytes;
  std::vector<std::uint8_t> up(up_bytes, 0);
  std::vector<std::uint8_t> down(down_bytes, 0);
  for (std::uint32_t e = 0; e < nc::kMoeTopK; ++e) {
    std::memcpy(up.data() + e * nc::kMoeUpExpertBytes,
                static_cast<const std::uint8_t*>(up_info->data) +
                    e * nc::kMoeUpExpertBytes,
                nc::kMoeUpExpertBytes);
    std::memcpy(down.data() + e * nc::kMoeDownExpertBytes,
                static_cast<const std::uint8_t*>(down_info->data) +
                    e * nc::kMoeDownExpertBytes,
                nc::kMoeDownExpertBytes);
  }

  const std::vector<float> sc = MakeValues(
      static_cast<std::size_t>(kTokens) * nc::kMoeRouterIn, kSeed + 1, 1.0f);
  const std::vector<float> gate(nc::kMoeExperts * nc::kMoeRouterIn, 0.0f);
  std::vector<float> bias(nc::kMoeExperts, -10.0f);
  for (std::uint32_t e = 0; e < nc::kMoeTopK; ++e) {
    bias[e] = 10.0f - 0.01f * static_cast<float>(e);
  }
  const std::vector<float> z = MakeValues(
      static_cast<std::size_t>(kTokens) * nc::kMoeLatent, kSeed + 2, 0.5f);
  const std::vector<float> norm = MakeValues(nc::kMoeLatent, kSeed + 3, 1.0f);

  HipBuffer<float> dsc(sc.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<float> dbias(bias.size());
  HipBuffer<std::uint16_t> dgate_f16(gate.size());
  HipBuffer<float> dz(z.size());
  HipBuffer<float> dnorm(norm.size());
  HipBuffer<float> dout(static_cast<std::size_t>(kTokens) * nc::kMoeLatent);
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
  if (!nc::MoePrefillGateToF16(dgate.get(), dgate_f16.get(), nullptr)) {
    std::printf("moe_prefill real-weights: gate f16 round failed\n");
    return false;
  }
  CheckHip(hipMemcpy(dz.get(), z.data(), dz.bytes(), hipMemcpyHostToDevice),
           "copy z");
  CheckHip(
      hipMemcpy(dnorm.get(), norm.data(), dnorm.bytes(), hipMemcpyHostToDevice),
      "copy norm");
  CheckHip(hipMemcpy(dup.get(), up.data(), up_bytes, hipMemcpyHostToDevice),
           "copy up experts");
  CheckHip(
      hipMemcpy(ddown.get(), down.data(), down_bytes, hipMemcpyHostToDevice),
      "copy down experts");

  HipBuffer<std::uint8_t> dwork(nc::MoePrefillWorkBytes(kTokens));
  Stage("real-weights: MoePrefill launch");
  const bool ran =
      nc::MoePrefill(dsc.get(), dgate_f16.get(), dbias.get(), dz.get(),
                     dup.get(), ddown.get(), dnorm.get(), dout.get(), kTokens,
                     kRmsEps, dwork.get(), dwork.bytes(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync MoePrefill");
  std::vector<float> gpu(static_cast<std::size_t>(kTokens) * nc::kMoeLatent);
  CheckHip(
      hipMemcpy(gpu.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "read out");

  std::vector<std::int32_t> ids(static_cast<std::size_t>(kTokens) *
                                nc::kMoeTopK);
  std::vector<float> weights(static_cast<std::size_t>(kTokens) * nc::kMoeTopK);
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
      ids[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          static_cast<std::int32_t>(k);
      weights[static_cast<std::size_t>(t) * nc::kMoeTopK + k] =
          0.5f / (0.5f * nc::kMoeTopK) * nc::kMoeWeightsScale;
    }
  }
  std::vector<float> cpu(gpu.size());
  Stage("real-weights: routed oracle");
  ParallelRanges(kTokens, [&](std::uint32_t b, std::uint32_t e) {
    CpuRoutedRange(z, ids, weights, up.data(), down.data(), norm, kTokens, b, e,
                   cpu);
  });
  const double rel = MaxRelativeError(gpu, cpu);
  std::printf(
      "moe_prefill real-weights layer 3 experts 0..9 tokens=%u: rel %.3e\n",
      kTokens, rel);
  return ran && rel <= kRoutedTolerance;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunRouter(4096, 0x51ed270bu) && ok;
  ok = RunPrefill(33, 0x7f4a7c15u) && ok;
  ok = RunPrefill(512, 0x2545f491u) && ok;
  ok = RunPrefill(2048, 0x9e3779b9u) && ok;
  ok = RunDeterminism(2048, 0x2f6e2b1u) && ok;
  const char* model_path = argc > 1 ? argv[1] : std::getenv("NEMOCHONK_MODEL");
  if (model_path != nullptr && model_path[0] != '\0') {
    ok = RunRealWeights(model_path) && ok;
  } else {
    std::printf("moe_prefill real-weights: SKIPPED (no model path)\n");
  }
  ok = !nc::MoePrefill(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, 1, kRmsEps, nullptr, 0, nullptr) &&
       ok;
  std::printf("moe_prefill test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
