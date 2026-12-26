// The attention steps of several requests in one launch each. Every request
// must get the context rows, K/V and indexer cache contents its own launches
// give it, whatever its neighbours hold, and a request that is no longer
// served must keep its caches untouched.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen/vision/rope.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

namespace q = superroc::models::qwen38_flash_next::rocm;
using superroc::models::qwen::vision::DeviceRope;

constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRotary = 64;
constexpr std::uint32_t kIndexHeads = 4;
constexpr std::uint32_t kIndexDim = 128;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kTopK = 2048;
constexpr std::uint32_t kBudget = kTopK / kRatio;
constexpr std::uint32_t kContext = 9216;
constexpr std::uint32_t kRing = 4096;
constexpr std::uint32_t kMaskWords = (kContext / kRatio + 31) / 32;
constexpr std::uint32_t kSplits = 8;
constexpr float kTheta = 1e7F;
constexpr float kEps = 1e-6F;

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Random {
  std::uint64_t state;
  float Uniform(float scale) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return scale * (static_cast<float>(state & 0xffffU) - 32767.5F) / 32768.F;
  }
};

/// Device memory for one case, freed with it.
class Pool {
public:
  ~Pool() {
    (void)hipDeviceSynchronize();
    for (void* p : pointers_)
      (void)hipFree(p);
  }
  template<class T>
  T* Make(std::size_t count) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, count * sizeof(T)), "allocate");
    pointers_.push_back(p);
    // A value no step leaves behind, so a missing write shows.
    CheckHip(hipMemset(p, 0x5A, count * sizeof(T)), "fill");
    return static_cast<T*>(p);
  }
  template<class T>
  T* Upload(const std::vector<T>& host) {
    T* p = Make<T>(host.size());
    CheckHip(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "upload");
    return p;
  }

private:
  std::vector<void*> pointers_;
};

template<class T>
std::vector<T> Read(const T* p, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(hipMemcpy(host.data(), p, count * sizeof(T), hipMemcpyDeviceToHost),
           "read");
  return host;
}

template<class T>
bool Same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

struct Request {
  std::uint32_t position;
  std::uint32_t rows;
  std::uint32_t blocks;  ///< pooled before this pass
  bool active{true};
  bool rope{false};
};

struct Caches {
  __half* k;
  __half* v;
  float* index;
  __half* blocks;
};

std::vector<float> Floats(Random& random, std::size_t count, float scale) {
  std::vector<float> x(count);
  for (auto& v : x)
    v = random.Uniform(scale);
  return x;
}

std::vector<__half> Halves(Random& random, std::size_t count, float scale) {
  std::vector<__half> x(count);
  for (auto& v : x)
    v = __float2half(random.Uniform(scale));
  return x;
}

void RunCase(const char* name, std::uint32_t heads, bool stacked,
             const std::vector<Request>& requests, std::uint64_t seed) {
  Pool pool;
  Random random{seed};
  const std::size_t q_dim = std::size_t{heads} * kDim;
  const std::size_t kv_dim = std::size_t{kKvHeads} * kDim;
  const std::size_t index_q = std::size_t{kIndexHeads} * kIndexDim;
  std::uint32_t rows = 0;
  for (const auto& r : requests)
    rows += r.rows;
  const std::size_t stride = stacked ? 2 * (q_dim + kv_dim) : 2 * q_dim;

  // Shared inputs: projections of every row and the layer's norms.
  const auto* qg = pool.Upload(Floats(random, rows * stride, 1.5F));
  const auto* k_in = pool.Upload(Floats(random, rows * kv_dim, 1.5F));
  const auto* v_in = pool.Upload(Floats(random, rows * kv_dim, 1.5F));
  const auto* ik =
      pool.Upload(Floats(random, rows * std::size_t{kIndexDim}, 1.F));
  const auto iq = Floats(random, rows * index_q, 1.F);
  const auto gamma = [&](std::size_t n) {
    auto g = Floats(random, n, 0.25F);
    for (auto& v : g)
      v += 1.F;
    return pool.Upload(g);
  };
  const auto* q_gamma = gamma(kDim);
  const auto* k_gamma = gamma(kDim);
  const auto* index_gamma = gamma(kIndexDim);
  const auto* query_gamma = gamma(kIndexDim);

  std::vector<Caches> alone, together;
  std::vector<std::vector<__half>> k0, v0, b0;
  std::vector<std::vector<float>> i0;
  std::vector<const DeviceRope*> ropes;
  for (const auto& r : requests) {
    k0.push_back(Halves(random, kContext * kv_dim, 1.5F));
    v0.push_back(Halves(random, kContext * kv_dim, 1.5F));
    i0.push_back(Floats(random, kRing * std::size_t{kIndexDim}, 1.F));
    b0.push_back(
        Halves(random, (kContext / kRatio + 1) * std::size_t{kIndexDim}, 1.F));
    for (auto* set : {&alone, &together})
      set->push_back({pool.Upload(k0.back()), pool.Upload(v0.back()),
                      pool.Upload(i0.back()), pool.Upload(b0.back())});
    const DeviceRope* rope = nullptr;
    if (r.rope) {
      std::vector<std::int32_t> positions(64 * 3);
      for (std::size_t i = 0; i < positions.size(); ++i)
        positions[i] = static_cast<std::int32_t>(i / 5 + i % 3);
      rope = pool.Upload(
          std::vector<DeviceRope>{{pool.Upload(positions), 64, -37}});
    }
    ropes.push_back(rope);
  }

  // One request at a time, as the single-request decode and check passes do.
  const std::size_t partial = std::size_t{heads} * kSplits * (kDim + 2);
  auto* out_alone = pool.Make<float>(rows * q_dim);
  std::vector<const float*> queries_alone(requests.size());
  std::uint32_t first = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    const auto n = r.rows;
    const auto end = r.position + n;
    const bool sparse = end > kTopK;
    const std::vector<std::uint32_t> control{r.position, r.blocks};
    const auto* pos = pool.Upload(control);
    auto* q_rows = pool.Make<float>(n * q_dim);
    auto* gate = pool.Make<float>(n * q_dim);
    auto* out = out_alone + first * q_dim;
    const auto& c = alone[i];
    const bool prepared =
        stacked ? q::PrepareAttention(qg + first * stride, stride, q_gamma,
                                      k_gamma, q_rows, gate, c.k, c.v, n, heads,
                                      kKvHeads, kDim, kRotary, pos, kTheta,
                                      kEps, nullptr, ropes[i])
                : q::PrepareAttentionSplit(
                      qg + first * stride, stride, k_in + first * kv_dim,
                      v_in + first * kv_dim, q_gamma, k_gamma, q_rows, gate,
                      c.k, c.v, n, heads, kKvHeads, kDim, kRotary, pos, kTheta,
                      kEps, nullptr, ropes[i]);
    Require(prepared, "one-request preparation refused");
    q::StoreRows(ik + first * kIndexDim, c.index, n, kIndexDim, pos, kRing,
                 nullptr);
    std::uint32_t* mask = nullptr;
    if (sparse) {
      auto* queries = pool.Upload(std::vector<float>(
          iq.begin() + first * index_q, iq.begin() + (first + n) * index_q));
      queries_alone[i] = queries;
      mask = pool.Make<std::uint32_t>(std::size_t{n} * kMaskWords);
      auto* scores = pool.Make<float>(std::size_t{n} * kMaskWords * 32);
      q::RmsNormRows(queries, query_gamma, queries, n * kIndexHeads, kIndexDim,
                     1, kEps, nullptr);
      q::Rope(queries, n, kIndexHeads, kIndexDim, kRotary, pos, kTheta, nullptr,
              ropes[i]);
      q::PoolIndexerBlocks(c.index, index_gamma, c.blocks, pos + 1, pos, n,
                           end / kRatio - r.blocks, kRatio, kIndexDim, kRotary,
                           kTheta, kEps, kRing, nullptr, ropes[i]);
      q::SelectBlocks(queries, c.blocks, mask, scores, n, pos, 0, kIndexHeads,
                      kIndexDim, kRatio, kBudget, kMaskWords, kMaskWords * 32,
                      nullptr);
    }
    q::Attention(q_rows, c.k, c.v, mask, kMaskWords, out,
                 pool.Make<float>(n * partial), kSplits, n, pos, heads,
                 kKvHeads, kDim, kRatio, nullptr,
                 pool.Make<std::uint32_t>(std::size_t{n} * kBudget),
                 pool.Make<std::uint32_t>(n), kBudget, false, 0, kTopK);
    q::SigmoidMul(out, gate, n * q_dim, nullptr);
    first += n;
  }

  // All requests in one launch per step.
  std::vector<q::AttentionBatchItem> items;
  std::uint32_t active = 0, pooled = 0, live = 0;
  first = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    const auto end = r.position + r.rows;
    const bool sparse = end > kTopK;
    const auto grow = sparse ? end / kRatio - r.blocks : 0;
    const auto& c = together[i];
    items.push_back({c.k, c.v, c.index, c.blocks, ropes[i], first, r.rows,
                     r.position, r.position - first, kRing, pooled, grow,
                     r.blocks - pooled, sparse ? 1U : 0U});
    active |= r.active ? 1U << i : 0U;
    pooled += grow;
    live = std::max(live, sparse ? end / kRatio : 0U);
    first += r.rows;
  }
  q::BatchedAttentionPlan p{};
  p.batch = {pool.Upload(items), static_cast<std::uint32_t>(items.size()),
             active};
  p.rows = rows;
  p.qg = qg;
  p.qg_stride = static_cast<std::uint32_t>(stride);
  p.k_in = stacked ? nullptr : k_in;
  p.v_in = stacked ? nullptr : v_in;
  p.q_gamma = q_gamma;
  p.k_gamma = k_gamma;
  p.q = pool.Make<float>(rows * q_dim);
  p.gate = pool.Make<float>(rows * q_dim);
  p.index_rows = ik;
  p.index_queries = pool.Upload(iq);
  p.index_k_gamma = index_gamma;
  p.index_q_gamma = query_gamma;
  p.score_stride = (live + 31) / 32 * 32;
  p.scores = pool.Make<float>(std::size_t{rows} * std::max(p.score_stride, 1U));
  p.live_blocks = live;
  p.pool_blocks = pooled;
  p.mask = pool.Make<std::uint32_t>(std::size_t{rows} * kMaskWords);
  p.mask_words = kMaskWords;
  p.lists = pool.Make<std::uint32_t>(std::size_t{rows} * kBudget);
  p.counts = pool.Make<std::uint32_t>(rows);
  p.budget = kBudget;
  p.dense_below = kTopK;
  p.partials = pool.Make<float>(rows * partial);
  p.splits = kSplits;
  p.out = pool.Make<float>(rows * q_dim);
  p.heads = heads;
  p.kv_heads = kKvHeads;
  p.d = kDim;
  p.rotary_dim = kRotary;
  p.indexer_heads = kIndexHeads;
  p.indexer_dim = kIndexDim;
  p.ratio = kRatio;
  p.theta = kTheta;
  p.eps = kEps;
  Require(q::BatchedAttention(p, nullptr), "batched attention refused");
  CheckHip(hipDeviceSynchronize(), "synchronize");

  const auto expected = Read(out_alone, rows * q_dim);
  const auto actual = Read(p.out, rows * q_dim);
  first = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    const auto at = std::string(name) + " request " + std::to_string(i);
    const auto same = [&](const auto* p_alone, const auto* p_batch,
                          const auto& before, const char* what) {
      const auto got = Read(p_batch, before.size());
      if (!r.active) {
        Require(Same(got, before),
                at + ": " + what + " of an inactive request changed");
        return;
      }
      Require(Same(got, Read(p_alone, before.size())),
              at + ": " + what + " differs");
    };
    same(alone[i].k, together[i].k, k0[i], "K cache");
    same(alone[i].v, together[i].v, v0[i], "V cache");
    same(alone[i].index, together[i].index, i0[i], "indexer keys");
    same(alone[i].blocks, together[i].blocks, b0[i], "pooled keys");
    // The selection hides a last bit of the queries that chose it.
    if (r.active && queries_alone[i] != nullptr)
      Require(Same(Read(p.index_queries + first * index_q, r.rows * index_q),
                   Read(queries_alone[i], r.rows * index_q)),
              at + ": indexer queries differ");
    if (r.active) {
      double magnitude = 0;
      for (std::size_t j = first * q_dim; j < (first + r.rows) * q_dim; ++j) {
        Require(std::isfinite(expected[j]), at + ": value is not finite");
        magnitude += std::fabs(expected[j]);
        Require(std::memcmp(&expected[j], &actual[j], sizeof(float)) == 0,
                at + ": context row " + std::to_string(j / q_dim - first) +
                    " differs");
      }
      Require(magnitude > 0, at + ": the context is all zero");
    }
    first += r.rows;
  }
  // A launch that would write what its other groups still read is refused.
  const auto refused = [&](auto&& change) {
    auto plan = p;
    change(plan);
    try {
      (void)q::BatchedAttention(plan, nullptr);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  Require(refused([&](auto& plan) { plan.qg = plan.q; }) &&
              refused([](auto& plan) { plan.out = plan.partials; }) &&
              refused([](auto& plan) { plan.out = plan.gate; }),
          std::string(name) + ": an overlapping launch was not refused");

  std::cout << "EQUAL " << name << " heads=" << heads
            << " requests=" << requests.size() << " rows=" << rows << '\n';
}

}  // namespace

int main() {
  try {
    // Below, across and past the selection budget, one, several and many
    // completed blocks, a rotary table, and one request that has left.
    const std::vector<Request> mixed = {{17, 3, 0},
                                        {2046, 5, 0},
                                        {6001, 1, 1500},
                                        {9002, 2, 2250},
                                        {2047, 1, 0},
                                        {5002, 2, 1250, false},
                                        {300, 1, 0, true, true},
                                        {3000, 8, 750, true, true}};
    // As many rows as a pass can have, eight for each request.
    const std::vector<Request> wide = {{17, 8, 0},
                                       {2044, 8, 0},
                                       {6001, 8, 1500},
                                       {9002, 8, 2250},
                                       {300, 8, 0, true, true},
                                       {5002, 8, 1250, false},
                                       {4093, 8, 1023},
                                       {3000, 8, 750, true, true}};
    const std::vector<Request> steps = {{6001, 1, 1500}, {4095, 1, 1023}};
    const std::vector<Request> dense = {{40, 4, 0}, {1000, 6, 0}, {0, 1, 0}};
    std::uint64_t seed = 0x5EED0B5C1D2E3F41ULL;
    for (const std::uint32_t heads : {16U, 24U}) {
      for (const bool stacked : {false, true}) {
        const char* kind = stacked ? "stacked" : "split";
        RunCase((std::string("mixed ") + kind).c_str(), heads, stacked, mixed,
                seed++);
        RunCase((std::string("wide ") + kind).c_str(), heads, stacked, wide,
                seed++);
        RunCase((std::string("steps ") + kind).c_str(), heads, stacked, steps,
                seed++);
        RunCase((std::string("dense ") + kind).c_str(), heads, stacked, dense,
                seed++);
      }
    }
    std::cout << "batch_attention_ops: ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
