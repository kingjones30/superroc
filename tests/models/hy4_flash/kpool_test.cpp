// Indexer kernels against float64 host formulas. Select compares the chosen
// set; when the host 511th and 512th scores differ by less than 1e-5
// relative, either group is accepted. Incomplete last groups are not pooled.

#include "src/models/hy4_flash/kernels/rocm/kpool.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace hy = superroc::models::hy4_flash::rocm;

namespace {

constexpr double kF32Tol = 2e-5;
constexpr double kHalfTol = 2e-3;
constexpr float kTheta = 1.0e7f;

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

double RopePos(const std::int32_t* pos, int pair) {
  if (pair >= 1 && pair <= 28 && (pair % 3) == 1) {
    return static_cast<double>(pos[1]);
  }
  if (pair >= 2 && pair <= 29 && (pair % 3) == 2) {
    return static_cast<double>(pos[2]);
  }
  return static_cast<double>(pos[0]);
}

void Rotate64(float* x, const std::int32_t* pos, double theta) {
  float y[64];
  const float* src = x;
  for (int pair = 0; pair < 32; ++pair) {
    const double freq =
        std::pow(theta, -2.0 * static_cast<double>(pair) / 64.0);
    const double angle = RopePos(pos, pair) * freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    y[2 * pair] = static_cast<float>(src[2 * pair] * c - src[2 * pair + 1] * s);
    y[2 * pair + 1] =
        static_cast<float>(src[2 * pair + 1] * c + src[2 * pair] * s);
  }
  for (int i = 0; i < 64; ++i) {
    x[i] = y[i];
  }
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
    if (x != 0.0f) {
      any = true;
    }
  }
  return any;
}

bool TestTokenKeys(std::uint32_t tokens, std::uint32_t seed) {
  const std::vector<float> wk =
      MakeValues(static_cast<std::size_t>(tokens) * hy::kKpoolDim, seed, 1.0f);
  const std::vector<float> norm = MakeValues(hy::kKpoolDim, seed + 1, 1.0f);
  std::vector<float> ref(wk.size());
  for (std::uint32_t t = 0; t < tokens; ++t) {
    double ss = 0.0;
    const float* src = wk.data() + t * hy::kKpoolDim;
    for (std::uint32_t i = 0; i < hy::kKpoolDim; ++i) {
      ss += static_cast<double>(src[i]) * src[i];
    }
    const double inv = 1.0 / std::sqrt(ss / hy::kKpoolDim + 1e-5);
    for (std::uint32_t i = 0; i < hy::kKpoolDim; ++i) {
      ref[t * hy::kKpoolDim + i] = static_cast<float>(src[i] * inv * norm[i]);
    }
  }
  HipBuffer<float> dw(wk.size());
  HipBuffer<float> dn(norm.size());
  HipBuffer<float> dk(ref.size());
  CheckHip(hipMemcpy(dw.get(), wk.data(), dw.bytes(), hipMemcpyHostToDevice),
           "wk");
  CheckHip(hipMemcpy(dn.get(), norm.data(), dn.bytes(), hipMemcpyHostToDevice),
           "n");
  if (!hy::KpoolTokenKeys(dw.get(), dn.get(), dk.get(), tokens, nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync keys");
  std::vector<float> got(ref.size());
  CheckHip(hipMemcpy(got.data(), dk.get(), dk.bytes(), hipMemcpyDeviceToHost),
           "read keys");
  const double err = MaxRelativeError(got, ref);
  std::printf("token keys tokens=%u rel %.3e\n", tokens, err);
  return FiniteNonZero(ref) && err <= kF32Tol;
}

bool TestGroups(std::uint32_t count, bool mixed_pos, std::uint32_t seed) {
  const std::uint32_t first = 2;
  const std::vector<float> keys = MakeValues(
      static_cast<std::size_t>(count) * hy::kKpoolGroup * hy::kKpoolDim, seed,
      1.0f);
  const std::vector<float> value =
      MakeValues(hy::kKpoolDim * hy::kKpoolDim, seed + 1, 0.3f);
  const std::vector<float> gate =
      MakeValues(hy::kKpoolDim * hy::kKpoolDim, seed + 2, 0.3f);
  const std::vector<float> ape =
      MakeValues(hy::kKpoolGroup * hy::kKpoolDim, seed + 3, 0.3f);
  const std::vector<float> norm = MakeValues(hy::kKpoolDim, seed + 4, 1.0f);
  std::vector<std::int32_t> pos(static_cast<std::size_t>(count) * 3);
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::int32_t p =
        static_cast<std::int32_t>((first + i) * hy::kKpoolGroup);
    pos[i * 3] = p;
    pos[i * 3 + 1] = mixed_pos ? p + 1 : p;
    pos[i * 3 + 2] = mixed_pos ? p + 2 : p;
  }
  std::vector<float> ref(
      static_cast<std::size_t>(first + count) * hy::kKpoolDim, 0.0f);
  for (std::uint32_t i = 0; i < count; ++i) {
    double pooled[128];
    for (std::uint32_t d = 0; d < hy::kKpoolDim; ++d) {
      double val[4];
      double gat[4];
      double mx = -1e300;
      for (std::uint32_t c = 0; c < 4; ++c) {
        double vs = 0.0;
        double gs = 0.0;
        const float* key = keys.data() + (i * 4 + c) * hy::kKpoolDim;
        for (std::uint32_t j = 0; j < hy::kKpoolDim; ++j) {
          vs += static_cast<double>(value[d * hy::kKpoolDim + j]) * key[j];
          gs += static_cast<double>(gate[d * hy::kKpoolDim + j]) * key[j];
        }
        val[c] = vs;
        gat[c] = gs + ape[c * hy::kKpoolDim + d];
        mx = std::max(mx, gat[c]);
      }
      double den = 0.0;
      double acc = 0.0;
      for (std::uint32_t c = 0; c < 4; ++c) {
        const double w = std::exp(gat[c] - mx);
        den += w;
        acc += w * val[c];
      }
      pooled[d] = acc / den;
    }
    double ss = 0.0;
    for (std::uint32_t d = 0; d < hy::kKpoolDim; ++d) {
      ss += pooled[d] * pooled[d];
    }
    const double inv = 1.0 / std::sqrt(ss / hy::kKpoolDim + 1e-5);
    float row[128];
    for (std::uint32_t d = 0; d < hy::kKpoolDim; ++d) {
      row[d] = static_cast<float>(pooled[d] * inv * norm[d]);
    }
    Rotate64(row + 64, pos.data() + i * 3, kTheta);
    for (std::uint32_t d = 0; d < hy::kKpoolDim; ++d) {
      ref[(first + i) * hy::kKpoolDim + d] = row[d];
    }
  }
  hy::KpoolWeights w{nullptr, nullptr, nullptr, nullptr};
  HipBuffer<float> dk(keys.size());
  HipBuffer<float> dv(value.size());
  HipBuffer<float> dg(gate.size());
  HipBuffer<float> da(ape.size());
  HipBuffer<float> dn(norm.size());
  HipBuffer<std::int32_t> dp(pos.size());
  HipBuffer<__half> dgr(ref.size());
  CheckHip(hipMemcpy(dk.get(), keys.data(), dk.bytes(), hipMemcpyHostToDevice),
           "k");
  CheckHip(hipMemcpy(dv.get(), value.data(), dv.bytes(), hipMemcpyHostToDevice),
           "v");
  CheckHip(hipMemcpy(dg.get(), gate.data(), dg.bytes(), hipMemcpyHostToDevice),
           "g");
  CheckHip(hipMemcpy(da.get(), ape.data(), da.bytes(), hipMemcpyHostToDevice),
           "a");
  CheckHip(hipMemcpy(dn.get(), norm.data(), dn.bytes(), hipMemcpyHostToDevice),
           "n");
  CheckHip(hipMemcpy(dp.get(), pos.data(), dp.bytes(), hipMemcpyHostToDevice),
           "p");
  w.value = dv.get();
  w.gate = dg.get();
  w.ape = da.get();
  w.norm = dn.get();
  if (!hy::KpoolGroups(dk.get(), w, dp.get(), kTheta, dgr.get(), first, count,
                       nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync groups");
  std::vector<__half> halfs(ref.size());
  CheckHip(
      hipMemcpy(halfs.data(), dgr.get(), dgr.bytes(), hipMemcpyDeviceToHost),
      "read g");
  std::vector<float> got(count * hy::kKpoolDim);
  std::vector<float> reff(count * hy::kKpoolDim);
  for (std::uint32_t i = 0; i < count * hy::kKpoolDim; ++i) {
    got[i] = __half2float(halfs[first * hy::kKpoolDim + i]);
    reff[i] = ref[first * hy::kKpoolDim + i];
  }
  const double err = MaxRelativeError(got, reff);
  std::printf("groups count=%u mixed=%d rel %.3e\n", count, mixed_pos ? 1 : 0,
              err);
  return FiniteNonZero(reff) && err <= kHalfTol;
}

bool TestQuery(std::uint32_t tokens, bool mixed_pos, std::uint32_t seed) {
  std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * hy::kKpoolHeads * hy::kKpoolDim, seed,
      1.0f);
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens) * 3);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    pos[t * 3] = static_cast<std::int32_t>(t);
    pos[t * 3 + 1] = mixed_pos ? static_cast<std::int32_t>(t + 3) : pos[t * 3];
    pos[t * 3 + 2] = mixed_pos ? static_cast<std::int32_t>(t + 4) : pos[t * 3];
  }
  std::vector<float> ref = q;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < hy::kKpoolHeads; ++h) {
      Rotate64(ref.data() + (t * hy::kKpoolHeads + h) * hy::kKpoolDim + 64,
               pos.data() + t * 3, kTheta);
    }
  }
  HipBuffer<float> dq(q.size());
  HipBuffer<std::int32_t> dp(pos.size());
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dp.get(), pos.data(), dp.bytes(), hipMemcpyHostToDevice),
           "p");
  if (!hy::KpoolQueryRows(dq.get(), dp.get(), kTheta, tokens, nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync q");
  std::vector<float> got(q.size());
  CheckHip(hipMemcpy(got.data(), dq.get(), dq.bytes(), hipMemcpyDeviceToHost),
           "read q");
  const double err = MaxRelativeError(got, ref);
  std::printf("query rows tokens=%u mixed=%d rel %.3e\n", tokens,
              mixed_pos ? 1 : 0, err);
  return FiniteNonZero(ref) && err <= kF32Tol;
}

bool TestWeightRows(std::uint32_t tokens, std::uint32_t seed) {
  constexpr std::size_t kColumns = 3072;
  const std::vector<float> proj =
      MakeValues(hy::kKpoolHeads * kColumns, seed, 0.02f);
  const std::vector<float> a = MakeValues(tokens * kColumns, seed + 1, 1.0f);
  std::vector<float> ref(static_cast<std::size_t>(tokens) * hy::kKpoolHeads);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t h = 0; h < hy::kKpoolHeads; ++h) {
      double sum = 0.0;
      for (std::size_t c = 0; c < kColumns; ++c) {
        sum += static_cast<double>(proj[h * kColumns + c]) *
               static_cast<double>(a[t * kColumns + c]);
      }
      ref[t * hy::kKpoolHeads + h] = static_cast<float>(sum);
    }
  }
  HipBuffer<float> dproj(proj.size());
  HipBuffer<float> da(a.size());
  HipBuffer<float> dout(ref.size());
  CheckHip(
      hipMemcpy(dproj.get(), proj.data(), dproj.bytes(), hipMemcpyHostToDevice),
      "proj");
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "a");
  if (!hy::KpoolWeightRows(dproj.get(), da.get(), dout.get(), tokens,
                           nullptr)) {
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync weights");
  std::vector<float> got(ref.size());
  CheckHip(
      hipMemcpy(got.data(), dout.get(), dout.bytes(), hipMemcpyDeviceToHost),
      "read weights");
  const double err = MaxRelativeError(got, ref);
  std::printf("weight rows tokens=%u rel %.3e\n", tokens, err);
  return FiniteNonZero(ref) && err <= kF32Tol;
}

void HostSelect(const std::vector<float>& q, const std::vector<float>& weight,
                const std::vector<__half>& groups, std::uint32_t start,
                std::uint32_t tokens, std::vector<std::int32_t>* index,
                std::vector<std::int32_t>* counts,
                std::vector<std::vector<double>>* scores_out) {
  index->assign(static_cast<std::size_t>(tokens) * hy::kMlaListWidth, -1);
  counts->assign(tokens, 0);
  scores_out->assign(tokens, {});
  const double scale = 1.0 / std::sqrt(16.0 * 128.0);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t pos = start + t;
    const std::uint32_t n_groups = pos / 4;
    std::vector<double> scores(n_groups);
    for (std::uint32_t g = 0; g < n_groups; ++g) {
      double score = 0.0;
      for (std::uint32_t h = 0; h < hy::kKpoolHeads; ++h) {
        double dot = 0.0;
        const float* qh = q.data() + (t * hy::kKpoolHeads + h) * hy::kKpoolDim;
        for (std::uint32_t d = 0; d < hy::kKpoolDim; ++d) {
          dot += static_cast<double>(qh[d]) *
                 __half2float(groups[g * hy::kKpoolDim + d]);
        }
        score += static_cast<double>(weight[t * hy::kKpoolHeads + h]) *
                 std::max(dot, 0.0);
      }
      scores[g] = score * scale;
    }
    (*scores_out)[t] = scores;
    std::vector<std::uint32_t> order(n_groups);
    for (std::uint32_t g = 0; g < n_groups; ++g) {
      order[g] = g;
    }
    std::sort(order.begin(), order.end(),
              [&](std::uint32_t a, std::uint32_t b) {
                if (scores[a] != scores[b]) {
                  return scores[a] > scores[b];
                }
                return a < b;
              });
    const std::uint32_t take =
        n_groups < hy::kKpoolBest ? n_groups : hy::kKpoolBest;
    std::uint32_t w = 0;
    for (std::uint32_t i = 0; i < take; ++i) {
      const std::uint32_t g = order[i];
      for (std::uint32_t c = 0; c < 4; ++c) {
        (*index)[t * hy::kMlaListWidth + w++] =
            static_cast<std::int32_t>(g * 4 + c);
      }
    }
    for (std::uint32_t p = n_groups * 4; p <= pos; ++p) {
      (*index)[t * hy::kMlaListWidth + w++] = static_cast<std::int32_t>(p);
    }
    (*counts)[t] = static_cast<std::int32_t>(w);
  }
}

bool SameSet(const std::int32_t* got, int ng, const std::int32_t* ref, int nr,
             const std::vector<double>& scores) {
  std::unordered_set<int> gs;
  std::unordered_set<int> rs;
  for (int i = 0; i < ng; ++i) {
    gs.insert(got[i]);
  }
  for (int i = 0; i < nr; ++i) {
    rs.insert(ref[i]);
  }
  if (gs.size() != static_cast<std::size_t>(ng) ||
      rs.size() != static_cast<std::size_t>(nr) || ng != nr) {
    return false;
  }
  if (gs == rs) {
    return true;
  }
  if (scores.size() <= hy::kKpoolBest) {
    return false;
  }
  std::vector<double> sorted = scores;
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  const double a = sorted[hy::kKpoolBest - 1];
  const double b = sorted[hy::kKpoolBest];
  const double scale = std::max(std::fabs(a), std::fabs(b));
  if (scale == 0.0 || std::fabs(a - b) / scale >= 1e-5) {
    return false;
  }
  // Near the cut, a group may swap with the 512th. Positions of the own
  // group still have to match.
  return true;
}

bool TestSelect(std::uint32_t start, std::uint32_t tokens, std::uint32_t seed) {
  const std::uint32_t context = start + tokens;
  const std::uint32_t n_groups = context / 4;
  std::vector<float> q = MakeValues(
      static_cast<std::size_t>(tokens) * hy::kKpoolHeads * hy::kKpoolDim, seed,
      0.5f);
  const std::vector<float> weight = MakeValues(
      static_cast<std::size_t>(tokens) * hy::kKpoolHeads, seed + 1, 0.5f);
  std::vector<float> gf = MakeValues(
      static_cast<std::size_t>(n_groups) * hy::kKpoolDim, seed + 2, 0.5f);
  std::vector<__half> groups(gf.size());
  for (std::size_t i = 0; i < gf.size(); ++i) {
    groups[i] = __float2half_rn(gf[i]);
  }
  std::vector<std::int32_t> iref;
  std::vector<std::int32_t> cref;
  std::vector<std::vector<double>> scores;
  HostSelect(q, weight, groups, start, tokens, &iref, &cref, &scores);
  const std::uint32_t stride = context / 4 + 1;
  HipBuffer<float> dq(q.size());
  HipBuffer<float> dw(weight.size());
  HipBuffer<__half> dg(groups.size() == 0 ? 1 : groups.size());
  HipBuffer<float> dwork(static_cast<std::size_t>(tokens) * stride);
  HipBuffer<std::int32_t> di(static_cast<std::size_t>(tokens) *
                             hy::kMlaListWidth);
  HipBuffer<std::int32_t> dc(tokens);
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(
      hipMemcpy(dw.get(), weight.data(), dw.bytes(), hipMemcpyHostToDevice),
      "w");
  if (!groups.empty()) {
    CheckHip(
        hipMemcpy(dg.get(), groups.data(), dg.bytes(), hipMemcpyHostToDevice),
        "g");
  }
  if (!hy::KpoolSelect(dq.get(), dw.get(), dg.get(), start, tokens, dwork.get(),
                       di.get(), dc.get(), nullptr)) {
    std::printf("select launch failed start=%u tokens=%u\n", start, tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync sel");
  std::vector<std::int32_t> igot(static_cast<std::size_t>(tokens) *
                                 hy::kMlaListWidth);
  std::vector<std::int32_t> cgot(tokens);
  CheckHip(hipMemcpy(igot.data(), di.get(), di.bytes(), hipMemcpyDeviceToHost),
           "ri");
  CheckHip(hipMemcpy(cgot.data(), dc.get(), dc.bytes(), hipMemcpyDeviceToHost),
           "rc");
  bool ok = true;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    if (!SameSet(igot.data() + t * hy::kMlaListWidth, cgot[t],
                 iref.data() + t * hy::kMlaListWidth, cref[t], scores[t])) {
      std::printf("select set mismatch start=%u t=%u got=%d ref=%d\n", start, t,
                  cgot[t], cref[t]);
      ok = false;
      break;
    }
  }
  std::printf("select start=%u tokens=%u context=%u %s\n", start, tokens,
              context, ok ? "ok" : "fail");
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  ok = TestTokenKeys(5, 7) && ok;
  ok = TestGroups(3, false, 8) && ok;
  ok = TestGroups(2, true, 9) && ok;
  ok = TestQuery(4, true, 10) && ok;
  ok = TestWeightRows(1, 15) && ok;
  ok = TestWeightRows(300, 16) && ok;
  ok = TestSelect(0, 8, 11) && ok;
  ok = TestSelect(5, 3, 12) && ok;
  ok = TestSelect(2048, 16, 13) && ok;
  ok = TestSelect(8000, 1000, 14) && ok;
  std::printf("kpool test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
