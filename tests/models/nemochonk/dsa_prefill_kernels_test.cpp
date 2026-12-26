// DsaPrefill checks against host formulas in double: the dense tiled flash
// attention (context 300 from zero, and a short pass on top of a cached
// prefix), and the sparse path at context 3,000 (indexer scores kernel,
// top-2048 against a host selection from the same scores, then the sparse
// gather attention). Tolerances per CONTRACT §8 f16 class.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/dsa.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa_prefill.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kTolerance = 2e-2f;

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
    worst = std::max(worst, OrInf(error / scale));
  }
  return worst;
}

/// Attention oracle in double over f16-decoded caches; with a list, row t
/// attends the keys list[t*stride .. t*stride + count[t]] that are causal.
std::vector<float> CpuAttention(const std::vector<float>& q,
                                const std::vector<double>& k_cache,
                                const std::vector<double>& v_cache,
                                std::uint32_t tokens, std::uint32_t start_pos,
                                const std::vector<std::int32_t>* list,
                                const std::vector<std::int32_t>* counts,
                                std::uint32_t stride) {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  std::vector<float> out(static_cast<std::size_t>(tokens) * nc::kDsaHeads *
                         kDim);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t pos = start_pos + t;
    const std::int32_t* row = nullptr;
    std::uint32_t n = pos + 1;
    if (list != nullptr) {
      row = list->data() + static_cast<std::size_t>(t) * stride;
      n = counts != nullptr ? static_cast<std::uint32_t>((*counts)[t]) : stride;
    }
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      const float* qrow =
          q.data() + (static_cast<std::size_t>(t) * nc::kDsaHeads + h) * kDim;
      double best = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(n, -std::numeric_limits<double>::infinity());
      for (std::uint32_t c = 0; c < n; ++c) {
        const std::int32_t j =
            row != nullptr ? row[c] : static_cast<std::int32_t>(c);
        if (j < 0 || static_cast<std::uint32_t>(j) > pos) {
          continue;
        }
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          dot += static_cast<double>(qrow[d]) *
                 k_cache[static_cast<std::size_t>(j) * kDim + d];
        }
        scores[c] = dot / 16.0;
        best = std::max(best, scores[c]);
      }
      std::vector<double> weights(n, 0.0);
      double sum = 0.0;
      for (std::uint32_t c = 0; c < n; ++c) {
        if (scores[c] == -std::numeric_limits<double>::infinity()) {
          continue;
        }
        weights[c] = std::exp(scores[c] - best);
        sum += weights[c];
      }
      std::vector<double> acc(kDim, 0.0);
      for (std::uint32_t c = 0; c < n; ++c) {
        if (weights[c] == 0.0) {
          continue;
        }
        const std::int32_t j =
            row != nullptr ? row[c] : static_cast<std::int32_t>(c);
        for (std::uint32_t d = 0; d < kDim; ++d) {
          acc[d] +=
              weights[c] * v_cache[static_cast<std::size_t>(j) * kDim + d];
        }
      }
      float* orow =
          out.data() + (static_cast<std::size_t>(t) * nc::kDsaHeads + h) * kDim;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        orow[d] = sum > 0.0 ? static_cast<float>(acc[d] / sum) : 0.0f;
      }
    }
  }
  return out;
}

std::vector<double> Decode(const std::vector<std::uint16_t>& halves) {
  std::vector<double> out(halves.size());
  for (std::size_t i = 0; i < halves.size(); ++i) {
    __half h;
    std::memcpy(&h, &halves[i], sizeof(h));
    out[i] = static_cast<double>(__half2float(h));
  }
  return out;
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

/// One WMMA with known operands, raw C fragments printed. A = identity
/// (lane m holds e_m); lane n holds K[n][k] = 100 n + k (the QK staging
/// convention: lane = key, halves = dims). The printed values reveal both
/// the B orientation and the k-pairing order.
bool RunWmmaProbe() {
  std::vector<__half> a(16 * 16);
  std::vector<__half> b(16 * 16);
  for (int m = 0; m < 16; ++m) {
    a[m * 16 + m] = __float2half_rn(1.0f);
  }
  for (int n = 0; n < 16; ++n) {
    for (int k = 0; k < 16; ++k) {
      b[n * 16 + k] = __float2half_rn(100.0f * n + k);
    }
  }
  HipBuffer<__half> da(256);
  HipBuffer<__half> db(256);
  HipBuffer<float> dfrags(256);
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "probe a");
  CheckHip(hipMemcpy(db.get(), b.data(), db.bytes(), hipMemcpyHostToDevice),
           "probe b");
  const bool ran =
      nc::DsaPrefillWmmaProbe(da.get(), db.get(), dfrags.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "sync wmma probe");
  std::vector<float> frags(256);
  CheckHip(hipMemcpy(frags.data(), dfrags.get(), dfrags.bytes(),
                     hipMemcpyDeviceToHost),
           "read frags");
  for (int lane = 0; lane < 32; ++lane) {
    std::printf("lane %2d:", lane);
    for (int l = 0; l < 8; ++l) {
      std::printf(" %6.1f", frags[lane * 8 + l]);
    }
    std::printf("\n");
  }
  return ran;
}

/// Analytic probes for the dense kernel. Keys are one-hot at their own
/// dim (k[j] = e_j), V rows are 100 + 10 d + j, and the queries are 480 at
/// one dim, so the attention score is 480/16 = 30 against 0 and the
/// softmax lands on the matching key with e^-30 leakage.
///
/// probe 1: single key tile; head h of token 15 must return V[h].
/// probe 2: two key tiles; the matching key sits in the SECOND tile, so
///          the earlier tile's state must be rescaled down (corr path).
/// probe 3: a block on top of a prefix (start 32); the matching key is in
///          an unattended tile, so the row falls back to the uniform mean
///          of the four causal keys.
bool RunProbe() {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  auto make_cache = [](std::uint32_t context, std::vector<__half>& k_host,
                       std::vector<__half>& v_host) {
    std::vector<float> kf(static_cast<std::size_t>(context) * kDim, 0.0f);
    std::vector<float> vf(static_cast<std::size_t>(context) * kDim, 0.0f);
    for (std::uint32_t j = 0; j < context; ++j) {
      kf[j * kDim + j] = 1.0f;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        vf[j * kDim + d] =
            100.0f + 10.0f * static_cast<float>(d) + static_cast<float>(j);
      }
    }
    k_host.resize(kf.size());
    v_host.resize(vf.size());
    for (std::size_t i = 0; i < k_host.size(); ++i) {
      k_host[i] = __float2half_rn(kf[i]);
      v_host[i] = __float2half_rn(vf[i]);
    }
  };
  auto run = [&](std::uint32_t tokens, std::uint32_t context,
                 std::uint32_t start_pos, std::uint32_t token,
                 std::uint32_t qdim, const char* name) {
    std::vector<__half> k_host;
    std::vector<__half> v_host;
    make_cache(context, k_host, v_host);
    std::vector<float> q(static_cast<std::size_t>(tokens) * nc::kDsaHeads *
                         kDim);
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      q[(token * nc::kDsaHeads + h) * kDim + (qdim + h) % kDim] = 480.0f;
    }
    HipBuffer<float> dq(q.size());
    HipBuffer<__half> dk(k_host.size());
    HipBuffer<__half> dv(v_host.size());
    HipBuffer<float> dout(q.size());
    CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
             "probe q");
    CheckHip(
        hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
        "probe k");
    CheckHip(
        hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
        "probe v");
    const bool ran =
        nc::DsaPrefillAttentionDense(dq.get(), dk.get(), dv.get(), dout.get(),
                                     tokens, start_pos, context, nullptr);
    CheckHip(hipDeviceSynchronize(), "sync probe");
    std::vector<float> out(dout.bytes() / sizeof(float));
    CheckHip(
        hipMemcpy(out.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
        "probe out");
    // expect out[token][h][d] = V[(qdim + h) % context][d]
    int bad = 0;
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      const std::uint32_t jstar = (qdim + h) % context;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const float want =
            100.0f + 10.0f * static_cast<float>(d) + static_cast<float>(jstar);
        const float got = out[(token * nc::kDsaHeads + h) * kDim + d];
        const float tol = want >= 2048.0f ? 1.5f : 5e-2f;
        if (std::fabs(got - want) > tol) {
          if (bad == 0) {
            std::printf("  first mismatch h=%u d=%u got %.2f want %.2f\n", h, d,
                        got, want);
          }
          ++bad;
        }
      }
    }
    std::printf("dsa_prefill %s: bad %d / 4096\n", name, bad);
    return ran && bad == 0;
  };
  bool ok = true;
  ok = run(16, 16, 0, 15, 0, "probe1 single-tile argmax") && ok;
  ok = run(32, 32, 0, 31, 16, "probe2 second-tile argmax (corr)") && ok;
  // probe 3: the matching dim is in the unattended prefix; the row's four
  // causal keys score 0, so the output is the uniform mean over them.
  {
    std::vector<__half> k_host;
    std::vector<__half> v_host;
    const std::uint32_t context = 36;
    make_cache(context, k_host, v_host);
    std::vector<float> q(4 * nc::kDsaHeads * kDim, 0.0f);
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      q[h * kDim + h] = 480.0f;  // keys 32..35 are one-hot at 32..35: no match
    }
    HipBuffer<float> dq(q.size());
    HipBuffer<__half> dk(k_host.size());
    HipBuffer<__half> dv(v_host.size());
    HipBuffer<float> dout(q.size());
    CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
             "probe3 q");
    CheckHip(
        hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
        "probe3 k");
    CheckHip(
        hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
        "probe3 v");
    const bool ran = nc::DsaPrefillAttentionDense(
        dq.get(), dk.get(), dv.get(), dout.get(), 4, 32, context, nullptr);
    CheckHip(hipDeviceSynchronize(), "sync probe3");
    std::vector<float> out(dout.bytes() / sizeof(float));
    CheckHip(
        hipMemcpy(out.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
        "probe3 out");
    // Token 0's heads have the one-hot q: out[0][h] = V[h]. Tokens 1..3
    // have zero q: uniform over keys 0..pos, mean key = pos / 2.
    int bad = 0;
    for (std::uint32_t tt = 0; tt < 4; ++tt) {
      for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
        const float jmean = tt == 0 ? static_cast<float>(h)
                                    : static_cast<float>(32 + tt) / 2.0f;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          const float want = 100.0f + 10.0f * static_cast<float>(d) + jmean;
          const float got = out[(tt * nc::kDsaHeads + h) * kDim + d];
          const float tol = want >= 2048.0f ? 1.5f : 5e-2f;
          if (std::fabs(got - want) > tol) {
            if (bad == 0) {
              std::printf(
                  "  probe3 first mismatch t=%u h=%u d=%u got %.2f "
                  "want %.2f\n",
                  tt, h, d, got, want);
            }
            ++bad;
          }
        }
      }
    }
    std::printf("dsa_prefill probe3 prefix argmax: bad %d / 4096\n", bad);
    ok = ran && bad == 0 && ok;
  }
  return ok;
}

/// Random-data weight probe: V = identity (V[j][d] = delta(d, j)), so
/// out[t][h][d] IS the softmax weight of key d. Compares the weight rows
/// against the double oracle to localise a random-data defect to the
/// scores or the PV path.
bool RunWeightsProbe(std::uint32_t tokens, std::uint32_t context,
                     std::uint32_t seed) {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads * kDim, seed, 1.0f);
  const std::vector<float> kf =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 1, 1.0f);
  const std::vector<float> vf =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 2, 1.0f);
  std::vector<__half> k_host(kf.size());
  std::vector<__half> v_host(vf.size());
  for (std::size_t i = 0; i < k_host.size(); ++i) {
    k_host[i] = __float2half_rn(kf[i]);
    v_host[i] = __float2half_rn(vf[i]);
  }
  HipBuffer<float> dq(q.size());
  HipBuffer<__half> dk(k_host.size());
  HipBuffer<__half> dv(v_host.size());
  HipBuffer<float> dout(q.size());
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "wp q");
  CheckHip(
      hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
      "wp k");
  CheckHip(
      hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
      "wp v");
  const bool ran = nc::DsaPrefillAttentionDense(
      dq.get(), dk.get(), dv.get(), dout.get(), tokens, 0, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync wp");
  std::vector<float> out(dout.bytes() / sizeof(float));
  CheckHip(
      hipMemcpy(out.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "wp out");
  // oracle weights in double from the f16 cache
  double worst = 0.0;
  std::vector<std::vector<double>> w_cache(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads,
      std::vector<double>(context, 0.0));
  std::uint32_t worst_t = 0, worst_h = 0, worst_d = 0;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      double best = -1e300;
      std::vector<double> sc(context, -1e300);
      for (std::uint32_t j = 0; j <= t; ++j) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          dot += static_cast<double>(q[(t * nc::kDsaHeads + h) * kDim + d]) *
                 static_cast<double>(__half2float(k_host[j * kDim + d]));
        }
        sc[j] = dot / 16.0;
        best = std::max(best, sc[j]);
      }
      double sum = 0.0;
      std::vector<double>& w = w_cache[(t * nc::kDsaHeads + h)];
      std::fill(w.begin(), w.end(), 0.0);
      for (std::uint32_t j = 0; j <= t; ++j) {
        w[j] = std::exp(sc[j] - best);
        sum += w[j];
      }
      for (std::uint32_t j = 0; j <= t; ++j) {
        w[j] /= sum;
      }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double want_n = 0.0;
        for (std::uint32_t j = 0; j <= t; ++j) {
          want_n += w_cache[t * nc::kDsaHeads + h][j] *
                    static_cast<double>(__half2float(v_host[j * kDim + d]));
        }
        const double got = out[(t * nc::kDsaHeads + h) * kDim + d];
        if (OrInf(std::fabs(got - want_n)) > worst) {
          worst = OrInf(std::fabs(got - want_n));
          worst_t = t;
          worst_h = h;
          worst_d = d;
        }
      }
    }
  }
  std::printf(
      "dsa_prefill weights probe (random V) t=%u ctx=%u: max "
      "|got - normal| %.3e (t=%u h=%u d=%u)\n",
      tokens, context, worst, worst_t, worst_h, worst_d);
  // Dump the weight row of the worst (t, h) for the first 8 keys and the
  // per-token worst error, to expose the pattern.
  for (std::uint32_t t = 0; t < tokens; ++t) {
    double wt = 0.0;
    for (std::uint32_t h = 0; h < nc::kDsaHeads; ++h) {
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double want_n = 0.0;
        for (std::uint32_t j = 0; j <= t; ++j) {
          want_n += (w_cache[t * nc::kDsaHeads + h][j]) *
                    static_cast<double>(__half2float(v_host[j * kDim + d]));
        }
        const double got = out[(t * nc::kDsaHeads + h) * kDim + d];
        wt = std::max(wt, OrInf(std::fabs(got - want_n)));
      }
    }
    if (t < 20 || wt > 0.01) {
      std::printf("  t=%u worst %.3e\n", t, wt);
    }
  }
  {
    const std::uint32_t t = worst_t;
    const std::uint32_t h = worst_h;
    std::printf("  row t=%u h=%u got : ", t, h);
    for (std::uint32_t d = 0; d < 8; ++d) {
      std::printf("%.4f ", out[(t * nc::kDsaHeads + h) * kDim + d]);
    }
    std::printf("\n  row t=%u h=%u want: ", t, h);
    for (std::uint32_t d = 0; d < 8; ++d) {
      double want_n = 0.0;
      for (std::uint32_t j = 0; j <= t; ++j) {
        want_n += (w_cache[t * nc::kDsaHeads + h][j]) *
                  static_cast<double>(__half2float(v_host[j * kDim + d]));
      }
      std::printf("%.4f ", want_n);
    }
    std::printf("\n");
  }
  return ran && worst <= 5e-3;
}

bool RunDense(std::uint32_t context, std::uint32_t tokens,
              std::uint32_t start_pos, std::uint32_t seed) {
  const std::size_t kDim = nc::kDsaHeadDim;
  const std::vector<float> k_new =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, seed + 1, 1.0f);
  const std::vector<float> v_new =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, seed + 2, 1.0f);
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads * kDim, seed + 3, 1.0f);
  // The whole cache is random; rows before start_pos stand in for a prefix.
  const std::vector<float> k_all =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 4, 1.0f);
  const std::vector<float> v_all =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 5, 1.0f);
  std::vector<std::uint16_t> k_host(static_cast<std::size_t>(context) * kDim);
  std::vector<std::uint16_t> v_host(static_cast<std::size_t>(context) * kDim);
  for (std::size_t i = 0; i < k_host.size(); ++i) {
    const __half h = __float2half_rn(k_all[i]);
    std::memcpy(&k_host[i], &h, sizeof(h));
    const __half hv = __float2half_rn(v_all[i]);
    std::memcpy(&v_host[i], &hv, sizeof(hv));
  }

  HipBuffer<float> dq(q.size());
  HipBuffer<std::uint16_t> dk(k_host.size());
  HipBuffer<std::uint16_t> dv(v_host.size());
  HipBuffer<float> dout(static_cast<std::size_t>(tokens) * nc::kDsaHeads *
                        kDim);
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "copy q");
  CheckHip(
      hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
      "copy k cache");
  CheckHip(
      hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
      "copy v cache");

  Stage("dense attention launch");
  const bool ran = nc::DsaPrefillAttentionDense(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dout.get(), tokens, start_pos,
      context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync dense attention");
  std::vector<float> gpu(dout.bytes() / sizeof(float));
  CheckHip(
      hipMemcpy(gpu.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "read out");
  const std::vector<double> kd = Decode(k_host);
  const std::vector<double> vd = Decode(v_host);
  const std::vector<float> cpu =
      CpuAttention(q, kd, vd, tokens, start_pos, nullptr, nullptr, 0);
  const double error = MaxRelativeError(gpu, cpu);
  std::printf("dsa_prefill dense context=%u tokens=%u start=%u rel %.3e\n",
              context, tokens, start_pos, error);
  return ran && error <= kTolerance;
}

/// The host top-2048 of row[t], causal, ties any (sorted for a set compare).
std::vector<std::vector<std::int32_t>> CpuTopk(const std::vector<float>& scores,
                                               std::uint32_t tokens,
                                               std::uint32_t start_pos,
                                               std::uint32_t context) {
  std::vector<std::vector<std::int32_t>> lists(tokens);
  ParallelRanges(tokens, [&](std::uint32_t b, std::uint32_t e) {
    for (std::uint32_t t = b; t < e; ++t) {
      const std::int32_t pos = static_cast<std::int32_t>(start_pos + t);
      const int n = pos + 1 < static_cast<std::int32_t>(context)
                        ? pos + 1
                        : static_cast<std::int32_t>(context);
      const int keep = n < static_cast<int>(nc::kDsaTopK)
                           ? n
                           : static_cast<int>(nc::kDsaTopK);
      const float* row = scores.data() + static_cast<std::size_t>(t) * context;
      std::vector<std::uint32_t> order(static_cast<std::size_t>(n));
      for (int j = 0; j < n; ++j) {
        order[static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(j);
      }
      std::sort(order.begin(), order.end(),
                [&](std::uint32_t a, std::uint32_t c) {
                  if (row[a] != row[c]) {
                    return row[a] > row[c];
                  }
                  return a < c;
                });
      lists[t].assign(order.begin(), order.begin() + keep);
    }
  });
  return lists;
}

bool RunSparse(std::uint32_t context, std::uint32_t tokens,
               std::uint32_t start_pos, std::uint32_t seed) {
  const std::size_t kDim = nc::kDsaHeadDim;
  const std::size_t kIdim = nc::kDsaIndexerDim;

  const std::vector<float> k_proj =
      MakeValues(static_cast<std::size_t>(context) * kIdim, seed + 1, 1.0f);
  const std::vector<float> norm_w = MakeValues(kIdim, seed + 2, 1.0f);
  const std::vector<float> norm_b = MakeValues(kIdim, seed + 3, 1.0f);
  const std::vector<float> q_index = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads * kIdim, seed + 4,
      1.0f);
  const std::vector<float> w_index = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads, seed + 5, 1.0f);
  const std::vector<float> k_new =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 6, 1.0f);
  const std::vector<float> v_new =
      MakeValues(static_cast<std::size_t>(context) * kDim, seed + 7, 1.0f);
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaHeads * kDim, seed + 8, 1.0f);

  HipBuffer<float> dproj(k_proj.size());
  HipBuffer<float> dnw(norm_w.size());
  HipBuffer<float> dnb(norm_b.size());
  HipBuffer<std::uint16_t> dkey(static_cast<std::size_t>(context) * kIdim);
  HipBuffer<float> dq_index(q_index.size());
  HipBuffer<float> dw(w_index.size());
  HipBuffer<float> dscores(static_cast<std::size_t>(tokens) * context);
  HipBuffer<std::int32_t> dids(static_cast<std::size_t>(tokens) * nc::kDsaTopK);
  HipBuffer<std::int32_t> dcount(tokens);
  HipBuffer<float> dq(q.size());
  HipBuffer<std::uint16_t> dk(static_cast<std::size_t>(context) * kDim);
  HipBuffer<std::uint16_t> dv(static_cast<std::size_t>(context) * kDim);
  HipBuffer<float> dout(static_cast<std::size_t>(tokens) * nc::kDsaHeads *
                        kDim);

  CheckHip(hipMemcpy(dproj.get(), k_proj.data(), dproj.bytes(),
                     hipMemcpyHostToDevice),
           "copy k_proj");
  CheckHip(
      hipMemcpy(dnw.get(), norm_w.data(), dnw.bytes(), hipMemcpyHostToDevice),
      "copy norm_w");
  CheckHip(
      hipMemcpy(dnb.get(), norm_b.data(), dnb.bytes(), hipMemcpyHostToDevice),
      "copy norm_b");
  CheckHip(hipMemcpy(dq_index.get(), q_index.data(), dq_index.bytes(),
                     hipMemcpyHostToDevice),
           "copy q_index");
  CheckHip(
      hipMemcpy(dw.get(), w_index.data(), dw.bytes(), hipMemcpyHostToDevice),
      "copy w_index");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "copy q");

  Stage("indexer keys");
  const bool keyed = nc::DsaIndexerKey(dproj.get(), dnw.get(), dnb.get(),
                                       reinterpret_cast<__half*>(dkey.get()),
                                       context, 0, 1e-6f, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync indexer keys");
  Stage("indexer scores");
  const bool scored = nc::DsaPrefillIndexerScores(
      dq_index.get(), dw.get(), reinterpret_cast<const __half*>(dkey.get()),
      dscores.get(), tokens, start_pos, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync indexer scores");
  Stage("topk launch");
  const bool topk =
      nc::DsaPrefillIndexerTopk(dscores.get(), dids.get(), dcount.get(), tokens,
                                start_pos, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync topk");

  std::vector<float> scores(static_cast<std::size_t>(tokens) * context);
  CheckHip(hipMemcpy(scores.data(), dscores.get(), dscores.bytes(),
                     hipMemcpyDeviceToHost),
           "read scores");
  std::vector<std::int32_t> counts(tokens);
  CheckHip(hipMemcpy(counts.data(), dcount.get(), dcount.bytes(),
                     hipMemcpyDeviceToHost),
           "read counts");
  std::vector<std::int32_t> ids(dids.bytes() / sizeof(std::int32_t));
  CheckHip(
      hipMemcpy(ids.data(), dids.get(), dids.bytes(), hipMemcpyDeviceToHost),
      "read ids");

  // Poison every score, then compute only the keys actually inspected
  // by top-k. The selected positions must still match in exact order.
  CheckHip(hipMemset(dscores.get(), 0xff, dscores.bytes()), "poison scores");
  CheckHip(hipMemset(dids.get(), 0xff, dids.bytes()), "poison index list");
  CheckHip(hipMemset(dcount.get(), 0xff, dcount.bytes()), "poison counts");
  if (!nc::DsaPrefillIndexerScores(
          dq_index.get(), dw.get(), reinterpret_cast<const __half*>(dkey.get()),
          dscores.get(), tokens, start_pos, context, nullptr, true) ||
      !nc::DsaPrefillIndexerTopk(dscores.get(), dids.get(), dcount.get(),
                                 tokens, start_pos, context, nullptr))
    return false;
  std::vector<std::int32_t> causal_ids(ids.size()),
      causal_counts(counts.size());
  CheckHip(hipMemcpy(causal_ids.data(), dids.get(), dids.bytes(),
                     hipMemcpyDeviceToHost),
           "read causal ids");
  CheckHip(hipMemcpy(causal_counts.data(), dcount.get(), dcount.bytes(),
                     hipMemcpyDeviceToHost),
           "read causal counts");
  if (counts != causal_counts)
    return false;
  for (std::size_t i = 0; i < tokens; ++i) {
    if (counts[i] < 0 || static_cast<unsigned>(counts[i]) > nc::kDsaTopK)
      return false;
    for (int j = 0; j < counts[i]; ++j) {
      const auto at = i * nc::kDsaTopK + j;
      if (ids[at] != causal_ids[at])
        return false;
    }
  }
  Stage("causal index order exact");

  // The engine selects in row blocks when the scores of a whole pass do not
  // fit. Any block size must give the same lists.
  for (const std::size_t rows : {16U, 48U}) {
    CheckHip(hipMemset(dscores.get(), 0xff, dscores.bytes()), "poison scores");
    CheckHip(hipMemset(dids.get(), 0xff, dids.bytes()), "poison index list");
    CheckHip(hipMemset(dcount.get(), 0xff, dcount.bytes()), "poison counts");
    const std::size_t room =
        std::min(dscores.bytes() / sizeof(float), rows * context);
    if (room < std::size_t{16} * context)
      break;
    if (!nc::DsaPrefillIndexerSelect(
            dq_index.get(), dw.get(),
            reinterpret_cast<const __half*>(dkey.get()), dscores.get(), room,
            dids.get(), dcount.get(), tokens, start_pos, context, nullptr,
            rows == 48))
      return false;
    CheckHip(hipMemcpy(causal_ids.data(), dids.get(), dids.bytes(),
                       hipMemcpyDeviceToHost),
             "read block ids");
    CheckHip(hipMemcpy(causal_counts.data(), dcount.get(), dcount.bytes(),
                       hipMemcpyDeviceToHost),
             "read block counts");
    if (counts != causal_counts)
      return false;
    for (std::size_t i = 0; i < tokens; ++i)
      for (int j = 0; j < counts[i]; ++j)
        if (ids[i * nc::kDsaTopK + j] != causal_ids[i * nc::kDsaTopK + j])
          return false;
    Stage("row blocks exact");
  }

  Stage("host top-k compare");
  const std::vector<std::vector<std::int32_t>> cpu_lists =
      CpuTopk(scores, tokens, start_pos, context);
  // Tie-tolerant selection check, the routed-kernel test's criterion: every
  // kept id scores within tolerance of the keep-th score and no unkept id
  // scores above it (the contract allows any tie resolution).
  int selection_bad = 0;
  int count_mismatch = 0;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::int32_t pos = static_cast<std::int32_t>(start_pos + t);
    const int n = pos + 1 < static_cast<std::int32_t>(context)
                      ? pos + 1
                      : static_cast<std::int32_t>(context);
    const int keep =
        n < static_cast<int>(nc::kDsaTopK) ? n : static_cast<int>(nc::kDsaTopK);
    if (counts[t] != keep) {
      ++count_mismatch;
      continue;
    }
    const float* row = scores.data() + static_cast<std::size_t>(t) * context;
    std::vector<float> sorted(row, row + n);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const float threshold = sorted[static_cast<std::size_t>(keep) - 1];
    const float spread = sorted.front() - sorted.back();
    const float tolerance = 1e-4f * spread + 1e-9f;
    std::vector<std::uint8_t> kept(static_cast<std::size_t>(n), 0);
    bool row_ok = true;
    for (int c = 0; c < keep; ++c) {
      const std::int32_t j =
          ids[static_cast<std::size_t>(t) * nc::kDsaTopK + c];
      if (j < 0 || j >= n || kept[static_cast<std::size_t>(j)] != 0) {
        row_ok = false;
        continue;
      }
      kept[static_cast<std::size_t>(j)] = 1;
      if (row[j] < threshold - tolerance) {
        row_ok = false;
      }
    }
    for (int j = 0; j < n; ++j) {
      if (row[j] > threshold + tolerance &&
          kept[static_cast<std::size_t>(j)] == 0) {
        row_ok = false;
      }
    }
    if (!row_ok) {
      ++selection_bad;
    }
  }
  std::printf(
      "dsa_prefill topk context=%u: count mismatches %d, selection "
      "rows bad %d of %u\n",
      context, count_mismatch, selection_bad, tokens);

  // Real K/V caches for the attention runs.
  std::vector<std::uint16_t> k_host(dk.bytes() / 2);
  std::vector<std::uint16_t> v_host(dv.bytes() / 2);
  for (std::size_t i = 0; i < k_host.size(); ++i) {
    const __half h = __float2half_rn(k_new[i]);
    std::memcpy(&k_host[i], &h, sizeof(h));
    const __half hv = __float2half_rn(v_new[i]);
    std::memcpy(&v_host[i], &hv, sizeof(hv));
  }
  CheckHip(
      hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
      "copy k cache");
  CheckHip(
      hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
      "copy v cache");

  const std::vector<double> kd = Decode(k_host);
  const std::vector<double> vd = Decode(v_host);
  std::vector<std::int32_t> cpu_flat(
      static_cast<std::size_t>(tokens) * nc::kDsaTopK, -1);
  std::vector<std::int32_t> cpu_counts(tokens);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    cpu_counts[t] = static_cast<std::int32_t>(cpu_lists[t].size());
    for (std::size_t i = 0; i < cpu_lists[t].size(); ++i) {
      cpu_flat[static_cast<std::size_t>(t) * nc::kDsaTopK + i] =
          cpu_lists[t][i];
    }
  }
  const std::vector<float> cpu_out = CpuAttention(
      q, kd, vd, tokens, start_pos, &cpu_flat, &cpu_counts, nc::kDsaTopK);

  Stage("sparse attention over the host lists");
  HipBuffer<std::int32_t> dcpu_ids(cpu_flat.size());
  HipBuffer<std::int32_t> dcpu_counts(cpu_counts.size());
  CheckHip(hipMemcpy(dcpu_ids.get(), cpu_flat.data(), dcpu_ids.bytes(),
                     hipMemcpyHostToDevice),
           "copy cpu lists");
  CheckHip(hipMemcpy(dcpu_counts.get(), cpu_counts.data(), dcpu_counts.bytes(),
                     hipMemcpyHostToDevice),
           "copy cpu counts");
  const bool sparse = nc::DsaPrefillAttentionSparse(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dcpu_ids.get(),
      dcpu_counts.get(), dout.get(), tokens, start_pos, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync sparse attention");
  std::vector<float> gpu_out(dout.bytes() / sizeof(float));
  CheckHip(hipMemcpy(gpu_out.data(), dout.get(), dout.bytes(),
                     hipMemcpyDeviceToHost),
           "read out");
  const double error = MaxRelativeError(gpu_out, cpu_out);
  std::printf("dsa_prefill sparse (same lists) context=%u: rel %.3e\n", context,
              error);

  Stage("sparse attention over the gpu lists (end to end)");
  const bool sparse_gpu = nc::DsaPrefillAttentionSparse(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dids.get(), dcount.get(),
      dout.get(), tokens, start_pos, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync sparse attention gpu lists");
  std::vector<float> gpu_out2(dout.bytes() / sizeof(float));
  CheckHip(hipMemcpy(gpu_out2.data(), dout.get(), dout.bytes(),
                     hipMemcpyDeviceToHost),
           "read out 2");
  const double error_gpu = MaxRelativeError(gpu_out2, cpu_out);
  std::printf("dsa_prefill sparse (gpu lists) context=%u: rel %.3e\n", context,
              error_gpu);
  // The gpu-lists number is reported, not gated: the top-k contract allows
  // any tie resolution, and tied boundary keys move the attention output.
  (void)error_gpu;
  return keyed && scored && topk && sparse && sparse_gpu &&
         count_mismatch == 0 && selection_bad == 0 && error <= kTolerance;
}

/// Indexer scores against the double oracle from host f16 keys (the q is
/// f16-rounded exactly as the kernel stages it). Causal entries must
/// match; entries past the query position must be -inf (CONTRACT §4); a
/// sentinel past the end of the scores buffer must survive. The shapes
/// exercised have tokens and context that are not multiples of the
/// kernel tiles.
bool RunIndexerScoresOracle(std::uint32_t tokens, std::uint32_t start_pos,
                            std::uint32_t context, std::uint32_t seed) {
  const std::size_t kIdim = nc::kDsaIndexerDim;
  const std::vector<float> q_index = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads * kIdim, seed + 1,
      1.0f);
  const std::vector<float> w_index = MakeValues(
      static_cast<std::size_t>(tokens) * nc::kDsaIndexerHeads, seed + 2, 1.0f);
  const std::vector<float> kf =
      MakeValues(static_cast<std::size_t>(context) * kIdim, seed + 3, 1.0f);
  std::vector<std::uint16_t> k_host(kf.size());
  for (std::size_t i = 0; i < kf.size(); ++i) {
    const __half h = __float2half_rn(kf[i]);
    std::memcpy(&k_host[i], &h, sizeof(h));
  }
  constexpr std::size_t kCanary = 256;
  constexpr float kSentinel = 12345.0f;
  const std::size_t need = static_cast<std::size_t>(tokens) * context;
  HipBuffer<float> dq_index(q_index.size());
  HipBuffer<float> dw(w_index.size());
  HipBuffer<std::uint16_t> dkey(k_host.size());
  HipBuffer<float> dscores(need + kCanary);
  std::vector<float> preset(need + kCanary, kSentinel);
  CheckHip(hipMemcpy(dscores.get(), preset.data(), dscores.bytes(),
                     hipMemcpyHostToDevice),
           "preset scores");
  CheckHip(hipMemcpy(dq_index.get(), q_index.data(), dq_index.bytes(),
                     hipMemcpyHostToDevice),
           "copy q_index");
  CheckHip(
      hipMemcpy(dw.get(), w_index.data(), dw.bytes(), hipMemcpyHostToDevice),
      "copy w_index");
  CheckHip(
      hipMemcpy(dkey.get(), k_host.data(), dkey.bytes(), hipMemcpyHostToDevice),
      "copy key cache");
  const bool ran = nc::DsaPrefillIndexerScores(
      dq_index.get(), dw.get(), reinterpret_cast<const __half*>(dkey.get()),
      dscores.get(), tokens, start_pos, context, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync scores oracle");
  std::vector<float> got(need + kCanary);
  CheckHip(hipMemcpy(got.data(), dscores.get(), dscores.bytes(),
                     hipMemcpyDeviceToHost),
           "read scores");
  int canary_bad = 0;
  for (std::size_t i = need; i < got.size(); ++i) {
    if (got[i] != kSentinel) {
      ++canary_bad;
    }
  }
  const std::vector<double> kd = Decode(k_host);
  std::vector<double> qd(q_index.size());
  for (std::size_t i = 0; i < q_index.size(); ++i) {
    qd[i] = static_cast<double>(__half2float(__float2half_rn(q_index[i])));
  }
  double scale = 0.0;
  double worst = 0.0;
  std::uint32_t worst_t = 0;
  std::uint32_t worst_j = 0;
  int future_bad = 0;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t pos = start_pos + t;
    for (std::uint32_t j = 0; j < context; ++j) {
      const float g = got[static_cast<std::size_t>(t) * context + j];
      if (j > pos) {
        if (g != -std::numeric_limits<float>::infinity()) {
          ++future_bad;
        }
        continue;
      }
      double want = 0.0;
      for (std::uint32_t h = 0; h < nc::kDsaIndexerHeads; ++h) {
        double dot = 0.0;
        const double* qrow =
            qd.data() +
            (static_cast<std::size_t>(t) * nc::kDsaIndexerHeads + h) * kIdim;
        const double* krow = kd.data() + static_cast<std::size_t>(j) * kIdim;
        for (std::uint32_t d = 0; d < kIdim; ++d) {
          dot += qrow[d] * krow[d];
        }
        want += static_cast<double>(
                    w_index[static_cast<std::size_t>(t) * nc::kDsaIndexerHeads +
                            h]) *
                (dot > 0.0 ? dot : 0.0);
      }
      scale = std::max(scale, std::fabs(want));
      const double err = std::fabs(static_cast<double>(g) - want);
      if (OrInf(err) > worst) {
        worst = OrInf(err);
        worst_t = t;
        worst_j = j;
      }
    }
  }
  const double rel = scale > 0.0 ? worst / scale : worst;
  std::printf(
      "dsa_prefill scores tokens=%u start=%u context=%u: rel %.3e "
      "(t=%u j=%u) future-not-masked %d canary-bad %d\n",
      tokens, start_pos, context, rel, worst_t, worst_j, future_bad,
      canary_bad);
  return ran && rel <= kTolerance && future_bad == 0 && canary_bad == 0;
}

/// Sparse attention with hand-built lists: token 0 reports a count above
/// the top-k row length (must clamp to the row), token 1 reports a count
/// that is not a multiple of the gather chunk with the rest of its row
/// poisoned by far out-of-range positions (must never be read). The
/// oracle attends exactly the first counts entries of each row.
// A threshold tie spanning every wave must pick the same positions,
// even when the final wave has a partial tile.
bool RunStableTie() {
  constexpr std::uint32_t n = 8195;
  std::vector<float> scores(n, 1.0f);
  scores[n - 1] = 2.0f;
  HipBuffer<float> input(n);
  HipBuffer<std::int32_t> ids(nc::kDsaTopK), count(1);
  CheckHip(hipMemcpy(input.get(), scores.data(), input.bytes(),
                     hipMemcpyHostToDevice),
           "upload tie scores");
  for (int trial = 0; trial < 4; ++trial) {
    if (!nc::DsaPrefillIndexerTopk(input.get(), ids.get(), count.get(), 1,
                                   n - 1, n, nullptr))
      return false;
    std::vector<std::int32_t> actual(nc::kDsaTopK);
    CheckHip(
        hipMemcpy(actual.data(), ids.get(), ids.bytes(), hipMemcpyDeviceToHost),
        "download tie ids");
    if (actual.front() != n - 1)
      return false;
    for (std::size_t j = 1; j < actual.size(); ++j)
      if (actual[j] != static_cast<std::int32_t>(j - 1))
        return false;
  }
  return true;
}

bool RunSparseEdge(std::uint32_t seed) {
  const std::size_t kDim = nc::kDsaHeadDim;
  constexpr std::uint32_t kContext = 3100;
  constexpr std::uint32_t kTokens = 2;
  constexpr std::uint32_t kStart = kContext - kTokens;
  const std::vector<float> q = MakeValues(
      static_cast<std::size_t>(kTokens) * nc::kDsaHeads * kDim, seed + 1, 1.0f);
  const std::vector<float> k_all =
      MakeValues(static_cast<std::size_t>(kContext) * kDim, seed + 2, 1.0f);
  const std::vector<float> v_all =
      MakeValues(static_cast<std::size_t>(kContext) * kDim, seed + 3, 1.0f);
  std::vector<std::uint16_t> k_host(k_all.size());
  std::vector<std::uint16_t> v_host(v_all.size());
  for (std::size_t i = 0; i < k_all.size(); ++i) {
    const __half h = __float2half_rn(k_all[i]);
    std::memcpy(&k_host[i], &h, sizeof(h));
    const __half hv = __float2half_rn(v_all[i]);
    std::memcpy(&v_host[i], &hv, sizeof(hv));
  }
  std::vector<std::int32_t> ids(
      static_cast<std::size_t>(kTokens) * nc::kDsaTopK, 1 << 22);
  for (std::uint32_t i = 0; i < nc::kDsaTopK; ++i) {
    ids[i] = static_cast<std::int32_t>(i);
  }
  constexpr std::int32_t kCount1 = 37;
  for (std::int32_t i = 0; i < kCount1; ++i) {
    ids[static_cast<std::size_t>(nc::kDsaTopK) + i] = 100 + 7 * i;
  }
  const std::vector<std::int32_t> counts = {5000, kCount1};
  HipBuffer<float> dq(q.size());
  HipBuffer<std::uint16_t> dk(k_host.size());
  HipBuffer<std::uint16_t> dv(v_host.size());
  HipBuffer<std::int32_t> dids(ids.size());
  HipBuffer<std::int32_t> dcount(counts.size());
  HipBuffer<float> dout(q.size());
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "edge q");
  CheckHip(
      hipMemcpy(dk.get(), k_host.data(), dk.bytes(), hipMemcpyHostToDevice),
      "edge k");
  CheckHip(
      hipMemcpy(dv.get(), v_host.data(), dv.bytes(), hipMemcpyHostToDevice),
      "edge v");
  CheckHip(
      hipMemcpy(dids.get(), ids.data(), dids.bytes(), hipMemcpyHostToDevice),
      "edge ids");
  CheckHip(hipMemcpy(dcount.get(), counts.data(), dcount.bytes(),
                     hipMemcpyHostToDevice),
           "edge counts");
  const bool ran = nc::DsaPrefillAttentionSparse(
      dq.get(), reinterpret_cast<const __half*>(dk.get()),
      reinterpret_cast<const __half*>(dv.get()), dids.get(), dcount.get(),
      dout.get(), kTokens, kStart, kContext, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync sparse edge");
  std::vector<float> gpu(q.size());
  CheckHip(
      hipMemcpy(gpu.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "edge out");
  const std::vector<double> kd = Decode(k_host);
  const std::vector<double> vd = Decode(v_host);
  const std::vector<std::int32_t> oracle_counts = {
      static_cast<std::int32_t>(nc::kDsaTopK), kCount1};
  const std::vector<float> cpu = CpuAttention(q, kd, vd, kTokens, kStart, &ids,
                                              &oracle_counts, nc::kDsaTopK);
  const double error = MaxRelativeError(gpu, cpu);
  std::printf("dsa_prefill sparse edge (clamp + poisoned tail): rel %.3e\n",
              error);
  // A count that is not clamped attends keys from the next row and moves
  // the output by far more than the f16 rounding this gate allows.
  return ran && error <= 2e-3;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunWmmaProbe() && ok;
  ok = RunProbe() && ok;
  ok = RunWeightsProbe(8, 64, 0xc0ffeeu) && ok;
  ok = RunWeightsProbe(64, 64, 0x11111111u) && ok;
  ok = RunWeightsProbe(64, 300, 0x22222222u) && ok;
  ok = RunWeightsProbe(300, 300, 0x33333333u) && ok;
  ok = RunDense(300, 300, 0, 0x1a2b3c4du) && ok;
  ok = RunDense(300, 64, 236, 0x5d5d5d5du) && ok;
  ok = RunDense(512, 512, 0, 0x512a512au) && ok;
  ok = RunDense(2048, 128, 1920, 0x2048a04u) && ok;
  ok = RunDense(8192, 32, 8160, 0x8192a05u) && ok;
  ok = RunDense(32768, 8, 32760, 0x3276a06u) && ok;
  ok = RunSparse(3000, 3000, 0, 0x2f6e2b1fu) && ok;
  ok = RunSparse(3000, 33, 2967, 0x3000a07u) && ok;
  ok = RunSparse(8192, 64, 8128, 0x8192a08u) && ok;
  ok = RunSparse(32768, 64, 32704, 0x3276a09u) && ok;
  ok = RunIndexerScoresOracle(32, 16, 48, 0x5c0a0001u) && ok;
  ok = RunIndexerScoresOracle(17, 2034, 2051, 0x5c0a0002u) && ok;
  ok = RunIndexerScoresOracle(33, 2967, 3000, 0x5c0a0003u) && ok;
  ok = RunIndexerScoresOracle(16, 32752, 32768, 0x5c0a0004u) && ok;
  ok = RunStableTie() && ok;
  ok = RunSparseEdge(0x5c0a0005u) && ok;
  ok = !nc::DsaPrefillAttentionDense(nullptr, nullptr, nullptr, nullptr, 1, 0,
                                     300, nullptr) &&
       ok;
  ok = !nc::DsaPrefillIndexerTopk(nullptr, nullptr, nullptr, 1, 0, 300,
                                  nullptr) &&
       ok;
  std::printf("dsa_prefill test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
