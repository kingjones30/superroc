// Ling's prompt attention over expanded keys and values on the GPU against
// the rule in double precision, with the whole prefix in one window and in
// several. A token must give the same bits alone in its pass or among others.

#include "src/models/ling3/kernels/ling3_mla_wide.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "tests/models/ling3/guarded_upload.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr int kPositions = 610;
constexpr int kPass = 170;  // the last tokens
constexpr int kMaxPositions = 640;

int failures = 0;
void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

using guarded::Release;
using guarded::Upload;

std::vector<float> Random(std::mt19937& rng, std::size_t count, float spread) {
  std::normal_distribution<float> normal(0.0F, spread);
  std::vector<float> x(count);
  for (float& value : x)
    value = normal(rng);
  return x;
}

double D(float x) {
  return static_cast<double>(x);
}

}  // namespace

int main() {
  const ling3::MlaShape shape;
  const ling3::MlaScalars scalars;
  const std::size_t heads = static_cast<std::size_t>(shape.n_head);
  const std::size_t row = static_cast<std::size_t>(shape.kv_a());
  const std::size_t latent = 512, plain = 128, rope = 64, value = 128;
  std::mt19937 rng(42);
  std::vector<float> cache =
      Random(rng, static_cast<std::size_t>(kMaxPositions) * row, 1.0F);
  // Rows after the last position hold what an older conversation left.
  for (std::size_t i = static_cast<std::size_t>(kPositions) * row;
       i < cache.size(); ++i)
    cache[i] = 1e6F;
  const std::vector<float> wk = Random(rng, heads * latent * plain, 0.06F);
  const std::vector<float> wv = Random(rng, heads * value * latent, 0.05F);
  const std::vector<float> query =
      Random(rng, static_cast<std::size_t>(kPass * shape.q_dim()), 1.5F);
  const std::vector<float> gate =
      Random(rng, static_cast<std::size_t>(kPass) * heads, 1.0F);

  // Expand, score, weigh, in double precision: once with the exact factors,
  // once with every factor rounded to F16 where the kernels round it.
  double sharpest = 0;
  const auto reference = [&](bool rounded) {
    const auto r16 = [&](double x) {
      return rounded ? D(__half2float(__float2half(static_cast<float>(x)))) : x;
    };
    std::vector<double> keys(heads * kPositions * (plain + rope));
    std::vector<double> values(heads * kPositions * value);
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t p = 0; p < kPositions; ++p) {
        const float* c = cache.data() + p * row;
        double* k = keys.data() + (h * kPositions + p) * (plain + rope);
        double* v = values.data() + (h * kPositions + p) * value;
        for (std::size_t r = 0; r < latent; ++r)
          for (std::size_t i = 0; i < plain; ++i)
            k[i] += r16(D(wk[(h * latent + r) * plain + i])) * r16(D(c[r]));
        for (std::size_t i = 0; i < plain; ++i)
          k[i] = r16(k[i]);
        for (std::size_t i = 0; i < rope; ++i)
          k[plain + i] = r16(D(c[latent + i]));
        for (std::size_t j = 0; j < value; ++j) {
          for (std::size_t r = 0; r < latent; ++r)
            v[j] += r16(D(wv[(h * value + j) * latent + r])) * r16(D(c[r]));
          v[j] = r16(v[j]);
        }
      }
    // Scores are exponents of two.
    const double scale = 1.4426950408889634 / std::sqrt(192.0);
    std::vector<double> want(static_cast<std::size_t>(kPass) * heads * value);
    for (std::size_t t = 0; t < kPass; ++t)
      for (std::size_t h = 0; h < heads; ++h) {
        const std::size_t limit = kPositions - kPass + t;
        std::vector<double> q(plain + rope);
        for (std::size_t i = 0; i < q.size(); ++i)
          q[i] = r16(D(query[(t * heads + h) * (plain + rope) + i]) * scale);
        std::vector<double> score(limit + 1);
        double most = -1e300;
        for (std::size_t p = 0; p <= limit; ++p) {
          const double* k = keys.data() + (h * kPositions + p) * (plain + rope);
          for (std::size_t i = 0; i < plain + rope; ++i)
            score[p] += q[i] * k[i];
          most = std::max(most, score[p]);
        }
        double sum = 0;
        for (double& x : score) {
          x = std::exp2(x - most);
          sum += x;
        }
        sharpest = std::max(sharpest, 1.0 / sum);
        const double g = 1.0 / (1.0 + std::exp(-D(gate[t * heads + h])));
        double* out = want.data() + (t * heads + h) * value;
        for (std::size_t p = 0; p <= limit; ++p) {
          const double* v = values.data() + (h * kPositions + p) * value;
          for (std::size_t j = 0; j < value; ++j)
            out[j] += g * r16(score[p]) / sum * v[j];
        }
      }
    return want;
  };
  const std::vector<double> want = reference(false);
  const std::vector<double> want16 = reference(true);
  double square = 0;
  for (double x : want)
    square += x * x;
  const double size = std::sqrt(square / static_cast<double>(want.size()));

  ling3::MlaWeights weights;
  weights.wk_b = Upload(wk);
  weights.wv_b = Upload(wv);
  ling3::MlaCache kv;
  kv.kv = Upload(cache);
  kv.s_pos = static_cast<int64_t>(row);
  kv.max_pos = kMaxPositions;
  const float* dq = Upload(query);
  const float* dg = Upload(gate);
  __half* out = Upload(std::vector<__half>(want.size()));

  const auto run = [&](ling3::MlaWide* s, int first, int n) {
    ling3::MlaInputs in;
    in.q = ling3::make_view(dq + static_cast<std::size_t>(first) *
                                     static_cast<std::size_t>(shape.q_dim()),
                            shape.q_dim(), n);
    in.gate = ling3::make_view(dg + static_cast<std::size_t>(first) * heads,
                               shape.n_head, n);
    in.n_tokens = n;
    in.n_seqs = 1;
    std::vector<__half> host(static_cast<std::size_t>(n) * heads * value);
    if (!ling3::mla_wide_attn(shape, scalars, weights, kv,
                              kPositions - kPass + first + n, in, s, out,
                              nullptr) ||
        hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(host.data(), out, host.size() * sizeof(__half),
                  hipMemcpyDeviceToHost) != hipSuccess)
      host.clear();
    return host;
  };
  const auto same = [](__half a, __half b) {
    return __half2float(a) == __half2float(b);
  };
  for (const int window : {1024, 128, 256}) {
    ling3::MlaWide* s = ling3::mla_wide_new(kPass, window, shape);
    if (s == nullptr) {
      Check(false, "scratch");
      continue;
    }
    const std::vector<__half> got = run(s, 0, kPass);
    // Two builds of the kernels give the same bits when this is the same.
    std::uint64_t bits = 14695981039346656037ULL;
    for (const __half x : got)
      bits = (bits ^ __builtin_bit_cast(std::uint16_t, x)) * 1099511628211ULL;
    std::printf("windows of %d: result %016llx\n", window,
                static_cast<unsigned long long>(bits));
    // Against each row's own size: half a step of the F16 result alone is
    // 2.2e-3 of it for a value of 4.5 times that size.
    double worst16 = got.empty() ? 1e30 : 0;
    double off = 0;
    for (std::size_t at = 0; at < got.size(); at += value) {
      double row_square = 0, row_worst = 0;
      for (std::size_t i = at; i < at + value; ++i) {
        const double x = D(__half2float(got[i]));
        row_square += want16[i] * want16[i];
        row_worst = std::isfinite(x)
                        ? std::max(row_worst, std::abs(x - want16[i]))
                        : 1e30;
        off += (x - want[i]) * (x - want[i]);
      }
      worst16 = std::max(
          worst16,
          superroc::test::OrInf(
              row_worst / std::sqrt(row_square / static_cast<double>(value))));
    }
    char what[200];
    std::snprintf(what, sizeof(what),
                  "windows of %d: at most %.2e of a row's size from the "
                  "rule with F16 factors (3e-3 allowed; sharpest weight %.2f)",
                  window, worst16, sharpest);
    Check(worst16 <= 3e-3 && sharpest > 0.3, what);
    off = got.empty() ? 1e30
                      : std::sqrt(off / static_cast<double>(got.size())) / size;
    std::snprintf(what, sizeof(what),
                  "windows of %d: %.2e from the exact rule on average (2e-3 "
                  "allowed)",
                  window, off);
    Check(off <= 2e-3, what);
    // The same tokens in two passes of other lengths.
    constexpr int kCut = 45;
    const std::vector<__half> tail = run(s, kCut, kPass - kCut);
    const std::vector<__half> head = run(s, 0, kCut);
    const auto cut = static_cast<std::ptrdiff_t>(head.size());
    Check(got.size() == head.size() + tail.size() && !head.empty() &&
              std::equal(head.begin(), head.end(), got.begin(), same) &&
              std::equal(tail.begin(), tail.end(), got.begin() + cut, same),
          "other pass lengths give the same bits");
    ling3::mla_wide_free(s);
  }
  ling3::MlaInputs none;
  none.n_tokens = 1;
  Check(!ling3::mla_wide_attn(shape, scalars, weights, kv, 1, none, nullptr,
                              out, nullptr),
        "missing scratch is refused");
  Check(guarded::AllIntact(), "nothing is written behind a buffer");
  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
}
