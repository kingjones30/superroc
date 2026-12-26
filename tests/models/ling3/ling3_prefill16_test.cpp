// Ling's half-precision prompt route on the GPU against double-precision sums
// over the decoded weights: a plain projection, the plain gated layer and the
// routed experts, with and without a bound on the activation. A token's
// result must also be the same bits in a short pass as in a long one.

#include "src/models/ling3/kernels/ling3_prefill16.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "src/models/ling3/kernels/ling3_gemm.hpp"
#include "src/models/ling3/kernels/ling3_quant.hpp"
#include "tests/models/ling3/guarded_upload.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

namespace {

constexpr int kHidden = 2560;
constexpr int kFf = 128;
constexpr int kExperts = 16;
constexpr int kUsed = 4;
constexpr int kRows = 300;
constexpr int kShort = 37;

int failures = 0;

void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

using guarded::Release;
using guarded::Upload;

// Weights with random codes and scales that decode to values near 0.1, and
// the same weights decoded on the host.
struct Weights {
  int type;
  std::vector<std::uint8_t> bytes;
  std::vector<float> values;
  std::uint8_t* device;

  Weights(std::mt19937& rng, int weight_type, int rows, int k)
      : type(weight_type) {
    const std::size_t block =
        static_cast<std::size_t>(ling3_type_size(weight_type));
    bytes.resize(ling3_row_bytes(weight_type, k) *
                 static_cast<std::size_t>(rows));
    // The scale bytes whose decoded value lies between 1/64 and 1/16.
    std::vector<std::uint8_t> scales;
    for (int b = 0; b < 256; ++b) {
      const float f = ling3_ue4m3_half(static_cast<std::uint8_t>(b));
      if (f >= 1.0F / 64 && f <= 1.0F / 16)
        scales.push_back(static_cast<std::uint8_t>(b));
    }
    if (scales.empty()) {
      std::printf("FAIL no usable scale\n");
      std::exit(1);
    }
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = i % block < 16 ? static_cast<std::uint8_t>(rng())
                                : scales[rng() % scales.size()];
    }
    values.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(k));
    const std::size_t row_bytes = ling3_row_bytes(weight_type, k);
    for (int r = 0; r < rows; ++r) {
      ling3_dequant_row(weight_type,
                        bytes.data() + static_cast<std::size_t>(r) * row_bytes,
                        values.data() + static_cast<std::size_t>(r) *
                                            static_cast<std::size_t>(k),
                        k);
    }
    device = Upload(bytes);
  }
};

double Dot(const float* w, const float* x, int k) {
  double sum = 0;
  for (int i = 0; i < k; ++i)
    sum += static_cast<double>(w[i]) * static_cast<double>(x[i]);
  return sum;
}

// down(min(silu(gate x), limit) * clamp(up x)) for expert e, added to `out`
// with weight w. `reached` counts activations the bound changes.
void Gated(const Weights& gate, const Weights& up, const Weights& down, int e,
           const float* x, double limit, double w, std::vector<double>* out,
           long* reached) {
  std::vector<float> h(kFf);
  const float* g =
      gate.values.data() + static_cast<std::size_t>(e) * kFf * kHidden;
  const float* u =
      up.values.data() + static_cast<std::size_t>(e) * kFf * kHidden;
  const float* d =
      down.values.data() + static_cast<std::size_t>(e) * kFf * kHidden;
  for (int i = 0; i < kFf; ++i) {
    const double a = Dot(g + static_cast<std::size_t>(i) * kHidden, x, kHidden);
    const double b = Dot(u + static_cast<std::size_t>(i) * kHidden, x, kHidden);
    const double s = a / (1.0 + std::exp(-a));
    double product = s * b;
    if (limit > 0) {
      product = std::min(s, limit) * std::clamp(b, -limit, limit);
      *reached += s > limit || std::abs(b) > limit ? 1 : 0;
    }
    h[static_cast<std::size_t>(i)] = static_cast<float>(product);
  }
  for (int j = 0; j < kHidden; ++j)
    (*out)[static_cast<std::size_t>(j)] +=
        w * Dot(d + static_cast<std::size_t>(j) * kFf, h.data(), kFf);
}

// Largest difference in parts of the row's root mean square.
double Worst(const std::vector<float>& got, const std::vector<double>& want,
             int rows, int width) {
  double worst = 0;
  for (int t = 0; t < rows; ++t) {
    double square = 0, most = 0;
    for (int j = 0; j < width; ++j) {
      const std::size_t i =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(width) +
          static_cast<std::size_t>(j);
      square += want[i] * want[i];
      const double off = std::abs(static_cast<double>(got[i]) - want[i]);
      most = std::isfinite(off) ? std::max(most, off) : 1e30;
    }
    const double rms = std::sqrt(square / width);
    worst = std::max(worst, superroc::test::OrInf(rms > 0 ? most / rms : 1e30));
  }
  return worst;
}

std::vector<float> Download(const float* device, std::size_t count) {
  std::vector<float> host(count);
  if (hipDeviceSynchronize() != hipSuccess ||
      hipMemcpy(host.data(), device, count * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    std::printf("FAIL device copy\n");
    std::exit(1);
  }
  return host;
}

void Run(int type, float limit) {
  std::mt19937 rng(static_cast<unsigned>(type * 7 + (limit > 0 ? 1 : 0)));
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const Weights gate(rng, type, kExperts * kFf, kHidden);
  const Weights up(rng, type, kExperts * kFf, kHidden);
  const Weights down(rng, type, kExperts * kHidden, kFf);
  // Sixteenths: exact in F16.
  std::vector<float> x(static_cast<std::size_t>(kRows) * kHidden);
  for (float& v : x)
    v = std::clamp(std::round(normal(rng) * 4.0F) / 16.0F, -8.0F, 8.0F);
  // Expert 3 takes a slot of every token (more rows than one tile), expert 5
  // none.
  std::vector<int> ids, rc(kRows, 0);
  std::vector<float> weights;
  for (int t = 0; t < kRows; ++t) {
    std::vector<int> order;
    for (int e = 0; e < kExperts; ++e)
      if (e != 3 && e != 5)
        order.push_back(e);
    std::shuffle(order.begin(), order.end(), rng);
    order.resize(kUsed - 1);
    order.insert(order.begin() + t % kUsed, 3);
    for (int e : order) {
      ids.push_back(e);
      weights.push_back(0.05F + 0.01F * static_cast<float>(rng() % 60));
    }
  }

  std::vector<double> dense(static_cast<std::size_t>(kRows) * kFf);
  std::vector<double> routed(x.size()), plain(x.size()), both(x.size());
  long reached = 0;
  for (int t = 0; t < kRows; ++t) {
    const float* row = x.data() + static_cast<std::size_t>(t) * kHidden;
    for (int i = 0; i < kFf; ++i)
      dense[static_cast<std::size_t>(t) * kFf + static_cast<std::size_t>(i)] =
          Dot(gate.values.data() + static_cast<std::size_t>(i) * kHidden, row,
              kHidden);
    std::vector<double> sum(kHidden), one(kHidden);
    for (int s = 0; s < kUsed; ++s) {
      const std::size_t slot = static_cast<std::size_t>(t * kUsed + s);
      Gated(gate, up, down, ids[slot], row, static_cast<double>(limit),
            static_cast<double>(weights[slot]), &sum, &reached);
    }
    Gated(gate, up, down, 0, row, static_cast<double>(limit), 1.0, &one,
          &reached);
    for (std::size_t j = 0; j < kHidden; ++j) {
      const std::size_t i = static_cast<std::size_t>(t) * kHidden + j;
      routed[i] = sum[j];
      plain[i] = one[j];
      both[i] = sum[j] + one[j];
    }
  }

  ling3::Prefill16* s =
      ling3::prefill16_new(kRows, kUsed, kExperts, kHidden, kHidden, kFf, kFf);
  float* dx = Upload(x);
  int* dids = Upload(ids);
  int* drc = Upload(rc);
  float* dw = Upload(weights);
  std::vector<float> zero(x.size(), 0.0F);
  float* y = Upload(zero);
  char what[160];
  const auto line = [&](const char* name, double worst, double allowed) {
    std::snprintf(what, sizeof(what),
                  "type %d limit %.0f: %s, worst difference %.2e of the row's "
                  "size (%.0e allowed)",
                  type, static_cast<double>(limit), name, worst, allowed);
    Check(worst <= allowed, what);
  };
  if (s == nullptr) {
    Check(false, "scratch");
    return;
  }
  ling3::prefill16_narrow(dx, s->x, x.size(), nullptr);
  Check(ling3::prefill16_dense(type, gate.device, s->x, y, kRows, kFf, kHidden,
                               nullptr),
        "dense launch");
  line("dense", Worst(Download(y, dense.size()), dense, kRows, kFf), 2e-5);

  // The half-precision output is the same product, rounded.
  {
    constexpr int kWide = 1536;
    const Weights big(rng, type, kWide, kHidden);
    const std::size_t count = static_cast<std::size_t>(kRows) * kWide;
    float* full = Upload(std::vector<float>(count, 0.0F));
    __half* half = Upload(std::vector<__half>(count));
    const bool ran =
        ling3::prefill16_dense(type, big.device, s->x, full, kRows, kWide,
                               kHidden, nullptr) &&
        ling3::prefill16_dense_half(type, big.device, s->x, half, kRows, kWide,
                                    kHidden, nullptr);
    const std::vector<float> a = Download(full, count);
    std::vector<__half> b(count);
    hipMemcpy(b.data(), half, count * sizeof(__half), hipMemcpyDeviceToHost);
    bool equal = ran;
    for (std::size_t i = 0; equal && i < count; ++i)
      equal = __half2float(b[i]) == __half2float(__float2half(a[i]));
    Check(equal, "the half-precision output is the F32 one, rounded");
    Release(full);
    Release(half);
    Release(big.device);
  }

  bool fault = false;
  Check(ling3::prefill16_experts(s, type, gate.device, up.device, type,
                                 down.device, dids, drc, kRows, kFf, limit,
                                 &fault, nullptr),
        "expert launch");
  ling3::prefill16_sum(s, dw, true, false, nullptr, nullptr, 0.0F, y, nullptr,
                       kRows, nullptr);
  line("routed experts",
       Worst(Download(y, routed.size()), routed, kRows, kHidden), 3e-3);
  Check(ling3::prefill16_gated(s, type, gate.device, up.device, type,
                               down.device, kRows, kFf, limit, nullptr),
        "plain gated launch");
  ling3::prefill16_sum(s, dw, false, true, nullptr, nullptr, 0.0F, y, nullptr,
                       kRows, nullptr);
  line("plain gated layer",
       Worst(Download(y, plain.size()), plain, kRows, kHidden), 3e-3);
  // The plain layer's launches used the activation buffer; the routed partial
  // rows are still there.
  ling3::prefill16_sum(s, dw, true, true, nullptr, nullptr, 0.0F, y, nullptr,
                       kRows, nullptr);
  const std::vector<float> full = Download(y, both.size());
  line("both", Worst(full, both, kRows, kHidden), 3e-3);
  if (limit > 0) {
    std::snprintf(what, sizeof(what),
                  "the bound changes activations here (%ld of them)", reached);
    Check(reached > 100, what);
  }

  // With a residual and the next norm in the same launch, and the norm alone.
  {
    std::vector<float> residual(x.size()), gamma(kHidden);
    std::vector<__half> small(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      residual[i] = normal(rng) * 3.0F;
      small[i] = __float2half(x[i]);
    }
    for (float& v : gamma)
      v = 1.0F + 0.2F * normal(rng);
    float* dr = Upload(residual);
    float* dg = Upload(gamma);
    __half* da = Upload(small);
    __half* dn = Upload(std::vector<__half>(x.size()));
    float* sum = Upload(zero);
    const auto normed = [&](const std::vector<float>& rows) {
      std::vector<double> out(rows.size());
      for (int t = 0; t < kRows; ++t) {
        const std::size_t at = static_cast<std::size_t>(t) * kHidden;
        double square = 0;
        for (std::size_t j = 0; j < kHidden; ++j)
          square += static_cast<double>(rows[at + j]) *
                    static_cast<double>(rows[at + j]);
        const double r = 1.0 / std::sqrt(square / kHidden + 1e-6);
        for (std::size_t j = 0; j < kHidden; ++j)
          out[at + j] = static_cast<double>(rows[at + j]) * r *
                        static_cast<double>(gamma[j]);
      }
      return out;
    };
    const auto halves = [&] {
      std::vector<__half> h(x.size());
      std::vector<float> f(x.size());
      hipDeviceSynchronize();
      hipMemcpy(h.data(), dn, h.size() * sizeof(__half), hipMemcpyDeviceToHost);
      for (std::size_t i = 0; i < h.size(); ++i)
        f[i] = __half2float(h[i]);
      return f;
    };
    ling3::prefill16_sum(s, dw, true, true, dr, dg, 1e-6F, y, dn, kRows,
                         nullptr);
    const std::vector<float> all = Download(y, both.size());
    bool equal = true;
    for (std::size_t i = 0; i < all.size(); ++i)
      equal = equal && all[i] == residual[i] + full[i];
    Check(equal, "the residual is added to the same sum");
    line("norm after the sum", Worst(halves(), normed(all), kRows, kHidden),
         5e-3);
    ling3::prefill16_norm(dr, da, dg, 1e-6F, sum, dn, kRows, nullptr);
    const std::vector<float> added = Download(sum, x.size());
    equal = true;
    for (std::size_t i = 0; i < added.size(); ++i)
      equal = equal && added[i] == residual[i] + x[i];
    Check(equal, "the norm's own sum");
    line("norm after an addition",
         Worst(halves(), normed(added), kRows, kHidden), 5e-3);
    ling3::prefill16_norm(dr, nullptr, dg, 1e-6F, nullptr, dn, kRows, nullptr);
    line("norm alone", Worst(halves(), normed(residual), kRows, kHidden), 5e-3);
    for (void* p : {static_cast<void*>(dr), static_cast<void*>(dg),
                    static_cast<void*>(da), static_cast<void*>(dn),
                    static_cast<void*>(sum)})
      Release(p);
  }

  // The first rows alone.
  ling3::prefill16_narrow(dx, s->x, static_cast<std::size_t>(kShort) * kHidden,
                          nullptr);
  const bool again =
      ling3::prefill16_experts(s, type, gate.device, up.device, type,
                               down.device, dids, drc, kShort, kFf, limit,
                               &fault, nullptr) &&
      ling3::prefill16_gated(s, type, gate.device, up.device, type, down.device,
                             kShort, kFf, limit, nullptr);
  ling3::prefill16_sum(s, dw, true, true, nullptr, nullptr, 0.0F, y, nullptr,
                       kShort, nullptr);
  const std::vector<float> part =
      Download(y, static_cast<std::size_t>(kShort) * kHidden);
  Check(again && std::equal(part.begin(), part.end(), full.begin()),
        "a token gives the same bits in a short pass");

  // A refused token stops the route.
  rc[5] = 1;
  int* bad = Upload(rc);
  fault = false;
  Check(!ling3::prefill16_experts(s, type, gate.device, up.device, type,
                                  down.device, dids, bad, kRows, kFf, limit,
                                  &fault, nullptr) &&
            fault,
        "a router fault is reported");
  ling3::prefill16_free(s);
  for (void* p :
       {static_cast<void*>(dx), static_cast<void*>(dids),
        static_cast<void*>(drc), static_cast<void*>(dw), static_cast<void*>(y),
        static_cast<void*>(bad), static_cast<void*>(gate.device),
        static_cast<void*>(up.device), static_cast<void*>(down.device)})
    Release(p);
}

// The router: 512 experts, eight used, from the `used` best of `groups` groups,
// against double precision.
void RunRouter(int groups, int used) {
  constexpr int kMany = 512, kPicks = 8;
  std::mt19937 rng(8);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> w(static_cast<std::size_t>(kMany) * kHidden);
  for (float& v : w)
    v = normal(rng) * 0.1F;
  std::vector<float> bias(kMany);
  for (float& v : bias)
    v = normal(rng) * 0.05F;
  std::vector<float> x(static_cast<std::size_t>(kRows) * kHidden);
  for (float& v : x)
    v = std::round(normal(rng) * 16.0F) / 16.0F;
  // One token with values that are no numbers.
  constexpr int kBroken = 7;
  x[static_cast<std::size_t>(kBroken) * kHidden] = std::nanf("");
  ling3::Prefill16* s =
      ling3::prefill16_new(kRows, kPicks, kMany, kHidden, kHidden, kFf, kFf);
  if (s == nullptr) {
    Check(false, "router scratch");
    return;
  }
  const std::size_t slots = static_cast<std::size_t>(kRows) * kPicks;
  float* dw = Upload(w);
  float* db = Upload(bias);
  float* dx = Upload(x);
  int* ids = Upload(std::vector<int>(slots, -1));
  float* weights = Upload(std::vector<float>(slots, -1.0F));
  int* rc = Upload(std::vector<int>(kRows, -1));
  ling3::prefill16_narrow(dx, s->x, x.size(), nullptr);
  Check(ling3::prefill16_route(s, dw, db, kRows, groups, used, 2.5F, true, ids,
                               weights, rc, nullptr),
        "router launch");
  std::vector<int> got(slots), codes(kRows);
  std::vector<float> got_w(slots);
  hipDeviceSynchronize();
  hipMemcpy(got.data(), ids, slots * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(got_w.data(), weights, slots * sizeof(float),
            hipMemcpyDeviceToHost);
  hipMemcpy(codes.data(), rc, sizeof(int) * kRows, hipMemcpyDeviceToHost);
  int wrong = 0, close = 0, moved = 0;
  const int size = kMany / groups;
  double worst = 0;
  bool fine = codes[kBroken] != 0;
  for (int t = 0; t < kRows; ++t) {
    if (t == kBroken)
      continue;
    fine = fine && codes[static_cast<std::size_t>(t)] == 0;
    std::vector<std::pair<double, int>> order;
    std::vector<double> p(kMany);
    for (int e = 0; e < kMany; ++e) {
      const std::size_t i = static_cast<std::size_t>(e);
      p[i] =
          1.0 /
          (1.0 + std::exp(-Dot(w.data() + i * kHidden,
                               x.data() + static_cast<std::size_t>(t) * kHidden,
                               kHidden)));
      order.emplace_back(-(p[i] + static_cast<double>(bias[i])), e);
    }
    double gap = 1;
    if (groups > 1) {
      // A group counts as much as its two best experts together.
      std::vector<std::pair<double, int>> rank;
      for (int g = 0; g < groups; ++g) {
        std::vector<std::pair<double, int>> part(
            order.begin() + g * size, order.begin() + (g + 1) * size);
        std::sort(part.begin(), part.end());
        rank.emplace_back(part[0].first + part[1].first, g);
      }
      std::sort(rank.begin(), rank.end());
      const std::size_t last = static_cast<std::size_t>(used);
      if (used < groups)
        gap = rank[last].first - rank[last - 1].first;
      std::vector<std::pair<double, int>> all = order;
      std::vector<std::pair<double, int>> kept;
      for (std::size_t r = 0; r < last; ++r) {
        const auto from = order.begin() + rank[r].second * size;
        kept.insert(kept.end(), from, from + size);
      }
      order = kept;
      std::sort(all.begin(), all.end());
      std::sort(order.begin(), order.end());
      moved += !std::equal(order.begin(), order.begin() + kPicks, all.begin());
    }
    std::sort(order.begin(), order.end());
    double sum = 0;
    for (std::size_t i = 0; i < kPicks; ++i) {
      sum += p[static_cast<std::size_t>(order[i].second)];
      gap = std::min(gap, order[i + 1].first - order[i].first);
    }
    // Neighbours closer than the F16 factors resolve may change places.
    if (gap < 1e-4) {
      ++close;
      continue;
    }
    for (std::size_t i = 0; i < kPicks; ++i) {
      const std::size_t at = static_cast<std::size_t>(t) * kPicks + i;
      wrong += got[at] != order[i].second;
      worst = std::max(
          worst,
          superroc::test::OrInf(std::abs(
              static_cast<double>(got_w[at]) -
              2.5 * p[static_cast<std::size_t>(order[i].second)] / sum)));
    }
  }
  char what[160];
  std::snprintf(what, sizeof(what),
                "router, %d of %d groups: %d wrong picks, weights off by %.1e "
                "at most (1e-3 allowed), %d of %d tokens too close to call, "
                "the groups change %d",
                used, groups, wrong, worst, close, kRows, moved);
  Check(wrong == 0 && worst < 1e-3 && close < kRows / 2, what);
  // Without this the test would pass for a router that ignores the groups.
  Check(used == groups || moved > kRows / 4, "the groups matter in this test");
  Check(fine, "only the token without numbers is refused");
  ling3::prefill16_free(s);
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(db),
                  static_cast<void*>(dx), static_cast<void*>(ids),
                  static_cast<void*>(weights), static_cast<void*>(rc)})
    Release(p);
}

// The picks a router would make that keeps the lower number first among equal
// scores, for experts and groups alike.
std::vector<int> LowerNumberFirst(const std::vector<float>& logits, int picks,
                                  int groups, int used) {
  const int many = static_cast<int>(logits.size());
  const int size = many / groups;
  const auto better = [&logits](int a, int b) {
    const float x = logits[static_cast<std::size_t>(a)];
    const float y = logits[static_cast<std::size_t>(b)];
    return x != y ? x > y : a < b;
  };
  const auto p = [&logits](int e) {
    return 1.0F / (1.0F + std::exp(-logits[static_cast<std::size_t>(e)]));
  };
  std::vector<std::pair<float, int>> rank;
  for (int g = 0; g < groups; ++g) {
    std::vector<int> part(static_cast<std::size_t>(size));
    std::iota(part.begin(), part.end(), g * size);
    std::sort(part.begin(), part.end(), better);
    rank.emplace_back(-(p(part[0]) + p(part[1])), g);
  }
  std::sort(rank.begin(), rank.end());
  std::vector<int> kept;
  for (int r = 0; r < used; ++r)
    for (int i = 0; i < size; ++i)
      kept.push_back(rank[static_cast<std::size_t>(r)].second * size + i);
  std::sort(kept.begin(), kept.end(), better);
  kept.resize(static_cast<std::size_t>(picks));
  return kept;
}

// Exact ties: row t of `rows` holds the logits of token t, values that half
// precision holds exactly. A token is a unit vector, so both routers see
// these very numbers and have to make the same choice in the same order, the
// one the sorting network of ling3_route_batch leaves among equal scores.
// Returns the picks.
std::vector<int> RunTies(const char* name,
                         const std::vector<std::vector<float>>& rows, int picks,
                         int groups, int used, bool with_bias) {
  const int n = static_cast<int>(rows.size());
  const int many = static_cast<int>(rows[0].size());
  std::vector<float> w(static_cast<std::size_t>(many) * kHidden, 0.0F);
  std::vector<float> x(static_cast<std::size_t>(n) * kHidden, 0.0F);
  for (std::size_t t = 0; t < rows.size(); ++t) {
    x[t * kHidden + t] = 1.0F;
    for (std::size_t e = 0; e < rows[t].size(); ++e)
      w[e * kHidden + t] = rows[t][e];
  }
  const std::size_t slots =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(picks);
  std::vector<int> got(slots, -1), want(slots, -2);
  ling3::Prefill16* s =
      ling3::prefill16_new(n, picks, many, kHidden, kHidden, kFf, kFf);
  if (s == nullptr) {
    Check(false, "router scratch");
    return got;
  }
  float* dw = Upload(w);
  float* dx = Upload(x);
  float* db =
      with_bias
          ? Upload(std::vector<float>(static_cast<std::size_t>(many), 0.25F))
          : nullptr;
  int* ids[2];
  float* weights[2];
  int* rc[2];
  for (int k = 0; k < 2; ++k) {
    ids[k] = Upload(std::vector<int>(slots, -1));
    weights[k] = Upload(std::vector<float>(slots, -1.0F));
    rc[k] = Upload(std::vector<int>(rows.size(), -1));
  }
  ling3::prefill16_narrow(dx, s->x, x.size(), nullptr);
  const bool ran =
      ling3::prefill16_route(s, dw, db, n, groups, used, 2.5F, true, ids[0],
                             weights[0], rc[0], nullptr) &&
      ling3_route_batch(dx, dw, db, kHidden, n, many, picks, groups, used, 2.5F,
                        1, ids[1], weights[1], rc[1]) == LING3_OK;
  hipDeviceSynchronize();
  std::vector<float> got_w(slots), want_w(slots);
  std::vector<int> codes(rows.size());
  hipMemcpy(got.data(), ids[0], slots * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(want.data(), ids[1], slots * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(got_w.data(), weights[0], slots * sizeof(float),
            hipMemcpyDeviceToHost);
  hipMemcpy(want_w.data(), weights[1], slots * sizeof(float),
            hipMemcpyDeviceToHost);
  hipMemcpy(codes.data(), rc[0], codes.size() * sizeof(int),
            hipMemcpyDeviceToHost);
  int wrong = 0, other = 0;
  bool fine = ran;
  double worst = 0;
  for (std::size_t t = 0; t < rows.size(); ++t) {
    const std::size_t at = t * static_cast<std::size_t>(picks);
    const auto first = want.begin() + static_cast<std::ptrdiff_t>(at);
    wrong += !std::equal(first, first + picks,
                         got.begin() + static_cast<std::ptrdiff_t>(at));
    const std::vector<int> lower =
        LowerNumberFirst(rows[t], picks, groups, used);
    other += !std::equal(first, first + picks, lower.begin());
    fine = fine && codes[t] == 0;
    for (std::size_t i = at; i < at + static_cast<std::size_t>(picks); ++i)
      worst = std::max(worst, superroc::test::OrInf(std::abs(
                                  static_cast<double>(got_w[i]) - want_w[i])));
  }
  char what[200];
  std::snprintf(what, sizeof(what),
                "%s, %d of %d groups%s: %d of %d tokens chosen unlike the "
                "sorting network, weights off by %.1e at most",
                name, used, groups, with_bias ? ", bias" : "", wrong, n, worst);
  Check(fine && wrong == 0 && worst < 1e-5, what);
  // Without this the test would pass for a router with a rule of its own.
  std::snprintf(what, sizeof(what),
                "%s: the lower number first would change %d tokens", name,
                other);
  Check(other > 0, what);
  ling3::prefill16_free(s);
  Release(dw);
  Release(dx);
  if (db != nullptr)
    Release(db);
  for (int k = 0; k < 2; ++k) {
    Release(ids[k]);
    Release(weights[k]);
    Release(rc[k]);
  }
  return got;
}

void TiedChoices() {
  // Two cases small enough to follow by hand.
  const std::vector<int> pair =
      RunTies("three equal experts of four", {{0, 2, 2, 2}}, 2, 1, 1, false);
  Check(pair == std::vector<int>({1, 3}), "it keeps experts 1 and 3");
  std::vector<float> level;
  for (const float v : {0.0F, 1.0F, 2.0F, 0.0F, 1.0F, 1.0F, 0.0F, 1.0F})
    level.insert(level.end(), 4, v);
  std::vector<int> of_group =
      RunTies("four equal groups of eight", {level}, 16, 8, 4, false);
  for (int& id : of_group)
    id /= 4;
  std::sort(of_group.begin(), of_group.end());
  of_group.erase(std::unique(of_group.begin(), of_group.end()), of_group.end());
  Check(of_group == std::vector<int>({1, 2, 4, 7}),
        "it keeps groups 1, 2, 4 and 7");

  // The shape of the model. Experts: all different but for one planted pair
  // that takes in one of the nine best. Groups: two whole groups with the same
  // scores. Crowded: five values for 512 experts.
  constexpr int kMany = 512, kPicks = 8;
  std::mt19937 rng(9);
  std::vector<std::vector<float>> experts, whole, crowded;
  for (int t = 0; t < kRows; ++t) {
    std::vector<float> values(2 * kMany);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = (static_cast<float>(i) - kMany) / 256.0F;
    std::shuffle(values.begin(), values.end(), rng);
    values.resize(kMany);
    std::vector<int> order(kMany);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&values](int a, int b) {
      return values[static_cast<std::size_t>(a)] >
             values[static_cast<std::size_t>(b)];
    });
    experts.push_back(values);
    const int one = order[static_cast<std::size_t>(t % (kPicks + 1))];
    const int two =
        one / 64 * 64 + (one + 1 + static_cast<int>(rng() % 63U)) % 64;
    experts.back()[static_cast<std::size_t>(two)] =
        values[static_cast<std::size_t>(one)];
    whole.push_back(values);
    const int from = order[0] / 64;
    const int to = (from + 1 + static_cast<int>(rng() % 7U)) % 8;
    for (int i = 0; i < 64; ++i)
      whole.back()[static_cast<std::size_t>(to * 64 + i)] =
          values[static_cast<std::size_t>(from * 64 + 63 - i)];
    crowded.push_back(values);
    for (float& v : crowded.back())
      v = static_cast<float>(static_cast<int>(rng() % 5U) - 2);
  }
  for (const bool bias : {false, true}) {
    RunTies("one equal pair of experts", experts, kPicks, 1, 1, bias);
    RunTies("one equal pair of experts", experts, kPicks, 8, 4, bias);
    RunTies("two equal groups", whole, kPicks, 8, 4, bias);
    RunTies("many equal scores", crowded, kPicks, 1, 1, bias);
    RunTies("many equal scores", crowded, kPicks, 8, 4, bias);
  }
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  RunRouter(1, 1);
  RunRouter(8, 4);
  TiedChoices();
  for (const int type : {LING3_Q4_0_ROCMFP4_FAST, LING3_Q4_0_ROCMFP4})
    for (const float limit : {0.0F, 4.0F})
      Run(type, limit);
  Check(guarded::AllIntact(), "nothing is written behind a buffer");
  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
}
