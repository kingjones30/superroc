// Band prompt attention against float64 host formulas. The kernel reads
// queries and cache rows as halves and weighs values in 16-bit steps, so it is
// held to two limits: 1.5e-3 of the largest value (3e-3 where the scores are
// far apart) against the same formula with those steps, where a wrong row, mask
// or weight shows, and 5e-3 against the exact formula, what the steps cost.

#include "src/models/hy4_flash/kernels/rocm/band.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace hy = superroc::models::hy4_flash::rocm;

namespace {

constexpr double kHalfTol = 5e-3;
constexpr double kStepTol = 1.5e-3;
constexpr double kFarStepTol = 3e-3;
constexpr std::size_t kGuardBytes = 4096;
constexpr unsigned char kGuardPat = 0xA5;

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

bool FiniteOnly(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
  }
  return true;
}

void HostOne(const std::vector<__half>& query, const std::vector<double>& cache,
             const std::vector<float>& sinks, std::uint32_t heads,
             std::uint32_t start, std::uint32_t token, std::uint32_t head,
             bool window, float* out) {
  const __half* qrow =
      query.data() +
      (static_cast<std::size_t>(token) * heads + head) * hy::kMlaRow;
  std::int32_t first = 0;
  std::int32_t last = static_cast<std::int32_t>(start + token);
  if (window) {
    first = last >= 511 ? last - 511 : 0;
  }
  std::vector<double> scores;
  scores.reserve(static_cast<std::size_t>(last - first + 1));
  double mx = sinks[head];
  for (std::int32_t r = first; r <= last; ++r) {
    double dot = 0.0;
    const double* crow =
        cache.data() + static_cast<std::size_t>(r) * hy::kMlaRow;
    for (std::uint32_t d = 0; d < hy::kMlaRow; ++d) {
      dot += static_cast<double>(__half2float(qrow[d])) * crow[d];
    }
    const double score = dot / 16.0;
    scores.push_back(score);
    mx = std::max(mx, score);
  }
  double den = std::exp(static_cast<double>(sinks[head]) - mx);
  for (double s : scores) {
    den += std::exp(s - mx);
  }
  for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
    double acc = 0.0;
    std::size_t i = 0;
    for (std::int32_t r = first; r <= last; ++r) {
      const double p = std::exp(scores[i] - mx) / den;
      acc += p * cache[static_cast<std::size_t>(r) * hy::kMlaRow + l];
      ++i;
    }
    out[l] = static_cast<float>(acc);
  }
}

void HostOneInt16(const std::vector<__half>& query,
                  const std::vector<double>& cache,
                  const std::vector<float>& sinks, std::uint32_t heads,
                  std::uint32_t start, std::uint32_t token, std::uint32_t head,
                  bool window, float* out) {
  const __half* qrow =
      query.data() +
      (static_cast<std::size_t>(token) * heads + head) * hy::kMlaRow;
  std::int32_t first = 0;
  std::int32_t last = static_cast<std::int32_t>(start + token);
  if (window) {
    first = last >= 511 ? last - 511 : 0;
  }
  std::vector<int> qs;
  qs.reserve(static_cast<std::size_t>(last - first + 1));
  double mx = sinks[head];
  for (std::int32_t r = first; r <= last; ++r) {
    double dot = 0.0;
    const double* crow =
        cache.data() + static_cast<std::size_t>(r) * hy::kMlaRow;
    for (std::uint32_t d = 0; d < hy::kMlaRow; ++d) {
      dot += static_cast<double>(__half2float(qrow[d])) * crow[d];
    }
    const double score = dot / 16.0;
    int q = static_cast<int>(lrint(score * 128.0));
    if (q > 32767) {
      q = 32767;
    }
    if (q < -32767) {
      q = -32767;
    }
    qs.push_back(q);
    mx = std::max(mx, static_cast<double>(q) / 128.0);
  }
  double den = std::exp(static_cast<double>(sinks[head]) - mx);
  for (int q : qs) {
    den += std::exp(static_cast<double>(q) / 128.0 - mx);
  }
  for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
    double acc = 0.0;
    std::size_t i = 0;
    for (std::int32_t r = first; r <= last; ++r) {
      const double p = std::exp(static_cast<double>(qs[i]) / 128.0 - mx) / den;
      acc += p * cache[static_cast<std::size_t>(r) * hy::kMlaRow + l];
      ++i;
    }
    out[l] = static_cast<float>(acc);
  }
}

bool GuardsHold(const unsigned char* guard, const char* name) {
  for (std::size_t i = 0; i < kGuardBytes; ++i) {
    if (guard[i] != kGuardPat) {
      std::printf("guard %s overwritten\n", name);
      return false;
    }
  }
  return true;
}

bool RunBand(bool window, std::uint32_t heads, std::uint32_t start,
             std::uint32_t tokens, std::uint32_t seed, double tol, float qscale,
             float cscale, float sink_value, bool force_sink) {
  if (!window && start + tokens > 2048) {
    return true;
  }
  const std::uint32_t first = window ? (start >= 512 ? start - 512 : 0) : 0;
  const std::uint32_t cache_rows = start + tokens - first;
  const std::uint32_t start_row = start - first;
  std::vector<float> cache_f = MakeValues(
      static_cast<std::size_t>(cache_rows) * hy::kMlaRow, seed, cscale);
  std::vector<__half> cache(cache_f.size());
  std::vector<double> cache_d(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
    cache_d[i] = static_cast<double>(__half2float(cache[i]));
  }
  const std::vector<float> query_f = MakeValues(
      static_cast<std::size_t>(tokens) * heads * hy::kMlaRow, seed + 1, qscale);
  std::vector<__half> query(query_f.size());
  for (std::size_t i = 0; i < query_f.size(); ++i) {
    query[i] = __float2half_rn(query_f[i]);
  }
  std::vector<float> sinks = MakeValues(heads, seed + 2, 0.5f);
  if (force_sink) {
    for (float& s : sinks) {
      s = sink_value;
    }
  }

  const std::size_t q_count = query.size();
  const std::size_t l_count =
      static_cast<std::size_t>(tokens) * heads * hy::kMlaLatent;
  const std::size_t q_guard_n = kGuardBytes / sizeof(__half);
  const std::size_t l_guard_n = kGuardBytes / sizeof(__half);
  HipBuffer<__half> dq(q_count + q_guard_n);
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<__half> dl(l_count + l_guard_n);
  HipBuffer<unsigned char> dw(hy::MlaBandWorkBytes(tokens, heads));
  std::vector<__half> q_upload(q_count + q_guard_n);
  std::memcpy(q_upload.data(), query.data(), q_count * sizeof(__half));
  std::memset(q_upload.data() + q_count, kGuardPat, kGuardBytes);
  std::vector<__half> l_upload(l_count + l_guard_n, __float2half_rn(0.0f));
  std::memset(l_upload.data() + l_count, kGuardPat, kGuardBytes);
  CheckHip(
      hipMemcpy(dq.get(), q_upload.data(), dq.bytes(), hipMemcpyHostToDevice),
      "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  CheckHip(
      hipMemcpy(dl.get(), l_upload.data(), dl.bytes(), hipMemcpyHostToDevice),
      "l");

  if (!hy::MlaBandAttend(dq.get(), dc.get(), ds.get(), heads, start_row, tokens,
                         window ? 1 : 0, dw.get(), dl.get(), nullptr)) {
    std::printf("band launch failed window=%d tokens=%u start=%u\n",
                window ? 1 : 0, tokens, start);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync band");
  std::vector<__half> got_h(l_count + l_guard_n);
  std::vector<__half> q_back(q_count + q_guard_n);
  CheckHip(hipMemcpy(got_h.data(), dl.get(), dl.bytes(), hipMemcpyDeviceToHost),
           "read lat");
  CheckHip(
      hipMemcpy(q_back.data(), dq.get(), dq.bytes(), hipMemcpyDeviceToHost),
      "read query");
  if (!GuardsHold(reinterpret_cast<unsigned char*>(q_back.data() + q_count),
                  "query") ||
      !GuardsHold(reinterpret_cast<unsigned char*>(got_h.data() + l_count),
                  "lat")) {
    return false;
  }

  const bool sample = tokens >= 300;
  std::vector<std::uint32_t> tok_ids;
  std::vector<std::uint32_t> head_ids;
  if (sample) {
    std::uint32_t rng = seed + 99;
    tok_ids.resize(2000);
    head_ids.resize(2000);
    for (int i = 0; i < 2000; ++i) {
      tok_ids[static_cast<std::size_t>(i)] = NextRandom(&rng) % tokens;
      head_ids[static_cast<std::size_t>(i)] = NextRandom(&rng) % heads;
    }
  } else {
    tok_ids.reserve(static_cast<std::size_t>(tokens) * heads);
    head_ids.reserve(static_cast<std::size_t>(tokens) * heads);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t h = 0; h < heads; ++h) {
        tok_ids.push_back(t);
        head_ids.push_back(h);
      }
    }
  }

  std::vector<float> got;
  std::vector<float> ref;
  std::vector<float> ref16;
  got.reserve(tok_ids.size() * hy::kMlaLatent);
  ref.reserve(tok_ids.size() * hy::kMlaLatent);
  ref16.reserve(tok_ids.size() * hy::kMlaLatent);
  std::vector<float> one(hy::kMlaLatent);
  std::vector<float> one16(hy::kMlaLatent);
  for (std::size_t i = 0; i < tok_ids.size(); ++i) {
    const std::uint32_t t = tok_ids[i];
    const std::uint32_t h = head_ids[i];
    HostOne(query, cache_d, sinks, heads, start_row, t, h, window, one.data());
    HostOneInt16(query, cache_d, sinks, heads, start_row, t, h, window,
                 one16.data());
    const __half* gh =
        got_h.data() +
        (static_cast<std::size_t>(t) * heads + h) * hy::kMlaLatent;
    for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
      got.push_back(__half2float(gh[l]));
      ref.push_back(one[l]);
      ref16.push_back(one16[l]);
    }
  }
  if (!FiniteOnly(got)) {
    std::printf("band window=%d start=%u tokens=%u nonfinite\n", window ? 1 : 0,
                start, tokens);
    return false;
  }
  if (force_sink) {
    double peak = 0.0;
    for (float v : got) {
      peak = std::max(peak, std::fabs(static_cast<double>(v)));
    }
    std::printf("band sink window=%d start=%u tokens=%u peak %.3e\n",
                window ? 1 : 0, start, tokens, peak);
    return FiniteOnly(ref) && peak <= 1e-3;
  }
  const double err = MaxRelativeError(got, ref);
  const double err16 = MaxRelativeError(got, ref16);
  // The old kernel on the same inputs, for the decision on the limit.
  double old_err = -1.0;
  {
    HipBuffer<float> oq(query_f.size());
    HipBuffer<float> ol(l_count);
    const std::vector<float> old_zero(l_count, 0.0F);
    if (hipMemcpy(oq.get(), query_f.data(), oq.bytes(),
                  hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ol.get(), old_zero.data(), ol.bytes(),
                  hipMemcpyHostToDevice) == hipSuccess) {
      const bool old_ok =
          window ? hy::MlaAttendWindow(oq.get(), dc.get(), ds.get(), heads,
                                       start_row, tokens, ol.get(), nullptr)
                 : hy::MlaAttendRows(oq.get(), dc.get(), ds.get(), heads,
                                     nullptr, nullptr, start_row, tokens,
                                     ol.get(), nullptr);
      if (old_ok && hipDeviceSynchronize() == hipSuccess) {
        std::vector<float> old_full(l_count);
        if (hipMemcpy(old_full.data(), ol.get(), ol.bytes(),
                      hipMemcpyDeviceToHost) == hipSuccess) {
          std::vector<float> old_got;
          old_got.reserve(tok_ids.size() * hy::kMlaLatent);
          for (std::size_t i = 0; i < tok_ids.size(); ++i) {
            const std::uint32_t t = tok_ids[i];
            const std::uint32_t h = head_ids[i];
            const float* oh =
                old_full.data() +
                (static_cast<std::size_t>(t) * heads + h) * hy::kMlaLatent;
            for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
              old_got.push_back(oh[l]);
            }
          }
          if (FiniteOnly(old_got)) {
            old_err = MaxRelativeError(old_got, ref);
          }
        }
      }
    }
  }
  std::printf(
      "band window=%d heads=%u start=%u tokens=%u rel %.3e rel16 %.3e old "
      "%.3e\n",
      window ? 1 : 0, heads, start, tokens, err, err16, old_err);
  return FiniteNonZero(ref) && FiniteNonZero(ref16) && err16 <= tol &&
         err <= kHalfTol;
}

bool TestReject() {
  HipBuffer<__half> q(9 * 4 * hy::kMlaRow);
  HipBuffer<__half> c(32 * hy::kMlaRow);
  HipBuffer<float> s(4);
  HipBuffer<__half> l(9 * 4 * hy::kMlaLatent);
  HipBuffer<unsigned char> w(hy::MlaBandWorkBytes(9, 4));
  bool ok = true;
  if (hy::MlaBandAttend(nullptr, c.get(), s.get(), 4, 0, 9, 1, w.get(), l.get(),
                        nullptr)) {
    std::printf("null query accepted\n");
    ok = false;
  }
  if (hy::MlaBandAttend(q.get(), c.get(), s.get(), 4, 0, 8, 1, w.get(), l.get(),
                        nullptr)) {
    std::printf("tokens 8 accepted\n");
    ok = false;
  }
  if (hy::MlaBandAttend(q.get(), c.get(), s.get(), 6, 0, 9, 1, w.get(), l.get(),
                        nullptr)) {
    std::printf("heads 6 accepted\n");
    ok = false;
  }
  if (hy::MlaBandAttend(q.get(), c.get(), s.get(), 4, 2040, 9, 0, w.get(),
                        l.get(), nullptr)) {
    std::printf("no-window overrun accepted\n");
    ok = false;
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const char* fault = argc > 1 ? argv[1] : "";
  if (std::strcmp(fault, "faultlive") == 0) {
    hy::MlaBandSetFault(1);
    const bool pass =
        RunBand(true, 64, 512, 33, 11, kStepTol, 0.5f, 0.5f, 0.0f, false);
    hy::MlaBandSetFault(0);
    std::printf("band test fault live: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }
  if (std::strcmp(fault, "faultbegin") == 0) {
    hy::MlaBandSetFault(2);
    const bool pass =
        RunBand(true, 64, 512, 33, 12, kStepTol, 0.5f, 0.5f, 0.0f, false);
    hy::MlaBandSetFault(0);
    std::printf("band test fault begin: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }
  if (std::strcmp(fault, "faultsink") == 0) {
    hy::MlaBandSetFault(3);
    const bool pass =
        RunBand(true, 64, 512, 33, 13, kStepTol, 0.5f, 0.5f, 0.0f, false);
    hy::MlaBandSetFault(0);
    std::printf("band test fault sink: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }

  bool ok = TestReject();
  const std::uint32_t win_starts[] = {0, 1, 500, 511, 512, 5000};
  const std::uint32_t win_tokens[] = {9, 17, 32, 33, 300};
  bool ran_2048 = false;
  for (std::uint32_t start : win_starts) {
    for (std::uint32_t tokens : win_tokens) {
      ok = RunBand(true, 64, start, tokens, 100 + start + tokens, kStepTol,
                   0.5f, 0.5f, 0.0f, false) &&
           ok;
    }
    if (!ran_2048) {
      ok = RunBand(true, 64, start, 2048, 200 + start, kStepTol, 0.5f, 0.5f,
                   0.0f, false) &&
           ok;
      ran_2048 = true;
    }
  }
  const std::uint32_t full_starts[] = {0, 700};
  const std::uint32_t full_tokens[] = {9, 300, 1348};
  for (std::uint32_t start : full_starts) {
    for (std::uint32_t tokens : full_tokens) {
      ok = RunBand(false, 32, start, tokens, 300 + start + tokens, kStepTol,
                   0.5f, 0.5f, 0.0f, false) &&
           ok;
    }
  }
  ok = RunBand(true, 64, 20, 9, 401, kStepTol, 0.5f, 0.5f, 80.0f, true) && ok;
  ok = RunBand(false, 32, 10, 9, 402, kStepTol, 0.5f, 0.5f, 80.0f, true) && ok;
  ok =
      RunBand(true, 64, 20, 9, 403, kFarStepTol, 2.6f, 2.6f, 0.0f, false) && ok;
  ok =
      RunBand(false, 32, 0, 9, 404, kFarStepTol, 2.6f, 2.6f, 0.0f, false) && ok;
  std::printf("band test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
