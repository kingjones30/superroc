#pragma once
// Device code of the two-stage output head (split_head.hpp) that a family
// compiles beside its own kernels: the second stage around the family's row.
//
// `Row` is a small trivially copyable struct:
//   template<int n> __device__ void Values(int row, float (&logit)[n]) const;
//     one row of the full head for the pass's inputs, computed by one wave of
//     32 lanes (threadIdx.x & 31) with the arithmetic of the full head's own
//     kernel for n inputs; lane 0 holds the values.
//   __device__ float Bend(float logit) const;
//     what the full head does to a finished logit (non-decreasing).
//   __device__ double Below(double bent) const;
//     a logit that no row with Bend(logit) >= bent lies under; -INFINITY when
//     there is none.
// Plain heads derive from PlainRow, capped ones from CappedRow.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

#include "src/core/hip/split_head.hpp"

namespace superroc::hip::split_head {

struct PlainRow {
  __device__ float Bend(float logit) const { return logit; }
  __device__ double Below(double bent) const { return bent; }
};

/// logit -> cap tanh(logit scale / cap), as a family writes it down in floats.
/// `Below` leaves room for the float tanh and its products: 8 roundings of
/// 2^-24 of the cap.
struct CappedRow {
  float cap;
  float scale{1.0F};
  __device__ double Below(double bent) const {
    if (!(cap > 0.0F))
      return bent / scale - 1e-6 * fabs(bent / scale);
    const double level = bent / cap - 5e-7;
    if (level <= -1.0)
      return -INFINITY;
    // Above the cap every logit that comes near it counts.
    const double raw = cap * atanh(fmin(level, 1.0 - 5e-7));
    return (raw - 1e-6 * fabs(raw)) / scale;
  }
};

namespace detail {

inline constexpr int kListWaves = 2048;

inline constexpr int kPartRows = 32;  ///< rows with one largest estimate
__host__ __device__ constexpr std::size_t Parts(std::size_t rows) {
  return (rows + kPartRows - 1) / kPartRows;
}

struct State {
  int listed;
  int open;
  float below[kInputs];              ///< the floors under the bend
  unsigned long long best[kInputs];  ///< Key of the largest logit
};

/// One input's 16 values that share a step, with what the draws need.
struct alignas(32) InputGroup {
  int q[4];      // bytes
  float scale;   // of q
  float offset;  // sum (1.5 + dither) h
  float energy;  // kSigmas^2 times the variance over step^2
  float unused;
};

struct Scratch {
  InputGroup* input;         // [inputs][groups]
  State* state;              //
  unsigned long long* best;  // [inputs][Parts(rows)]
  float* bound;              // [inputs][rows]
  int* list;                 // [rows]
};
[[nodiscard]] Scratch Layout(void* base, std::size_t rows);

/// Order of finite floats as integers, equal values by lower row. 0 = none.
__device__ __forceinline__ unsigned long long Key(float v, int row) {
  if (!isfinite(v))
    return 0;
  unsigned u = __float_as_uint(v == 0.0F ? 0.0F : v);
  u = (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
  return (static_cast<unsigned long long>(u) << 32) |
         (0xFFFFFFFFu - static_cast<unsigned>(row));
}
__device__ __forceinline__ int KeyRow(unsigned long long key) {
  return static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(key));
}

/// One block per input: the row with the largest estimate, its logit less the
/// slack, is the floor.
template<int n, class Row>
__launch_bounds__(256) __global__
    void SetFloor(Row row, const unsigned long long* __restrict__ best,
                  int parts, float slack, const float* __restrict__ slack_at,
                  State* __restrict__ state, Top* __restrict__ top) {
  __shared__ unsigned long long keys[256];
  const int t = blockIdx.x;
  unsigned long long key = 0;
  for (int p = threadIdx.x; p < parts; p += 256)
    key = max(key, best[static_cast<std::size_t>(t) * parts + p]);
  keys[threadIdx.x] = key;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s && keys[threadIdx.x + s] > keys[threadIdx.x])
      keys[threadIdx.x] = keys[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x >= 32)
    return;
  const bool any = keys[0] != 0;
  float logit[n];
  row.template Values<n>(any ? KeyRow(keys[0]) : 0, logit);
  if (threadIdx.x != 0)
    return;
  const double floor =
      static_cast<double>(row.Bend(logit[t])) -
      static_cast<double>(slack_at != nullptr ? *slack_at : slack);
  const float rounded = static_cast<float>(floor);
  top->floor[t] = static_cast<double>(rounded) > floor
                      ? nextafterf(rounded, -INFINITY)
                      : rounded;
  const double below = row.Below(top->floor[t]);
  const float lower = static_cast<float>(below);
  state->below[t] =
      static_cast<double>(lower) > below ? nextafterf(lower, -INFINITY) : lower;
  top->count[t] = 0;
  state->best[t] = 0;
  if (!any || !isfinite(floor) || !isfinite(below))
    atomicOr(&state->open, 1);
}

/// The candidates whose logits a raised floor for the `top` best tokens is
/// taken from: some more, as estimates do not order the rows exactly.
__host__ __device__ constexpr int FloorRows(int top) {
  return top + top / 2 + 2;
}
static_assert(FloorRows(kFloorTop) <= 64);

/// One block per input, behind SetFloor: the floor rises to the `top`-th best
/// logit of the rows with the largest estimates, one from each thread's share
/// of the parts.
template<int n, class Row>
__launch_bounds__(256) __global__
    void RaiseFloor(Row row, const unsigned long long* __restrict__ best,
                    int parts, const std::int32_t* __restrict__ top_at,
                    State* __restrict__ state, Top* __restrict__ top) {
  __shared__ unsigned long long keys[256];
  __shared__ int rows[64];
  __shared__ float value[64];
  const int want = *top_at;
  if (want < 1 || want > kFloorTop)
    return;
  const int self = threadIdx.x;
  const int t = blockIdx.x;
  unsigned long long key = 0;
  for (int p = self; p < parts; p += 256)
    key = max(key, best[static_cast<std::size_t>(t) * parts + p]);
  keys[self] = key;
  if (self < 64) {
    rows[self] = -1;
    value[self] = -INFINITY;
  }
  __syncthreads();
  // Keys hold their row, so no two are equal but the empty ones.
  int rank = 0;
  for (int i = 0; i < 256; ++i)
    rank += keys[i] > key;
  if (key != 0 && rank < FloorRows(want))
    rows[rank] = KeyRow(key);
  __syncthreads();
  for (int i = self / 32; i < 64; i += 8) {
    const int candidate = rows[i];
    if (candidate < 0)
      break;
    float logit[n];
    row.template Values<n>(candidate, logit);
    if (self % 32 == 0) {
      const float bent = row.Bend(logit[t]);
      value[i] = isfinite(bent) ? bent : -INFINITY;
    }
  }
  __syncthreads();
  if (self >= 64)
    return;
  const float mine = value[self];
  int better = 0;
  for (int i = 0; i < 64; ++i)
    better += value[i] > mine || (value[i] == mine && i < self);
  // Exactly one thread has `want` - 1 values before its own.
  if (better != want - 1 || !(mine > top->floor[t]))
    return;
  const double below = row.Below(mine);
  if (!isfinite(below))
    return;
  const float lower = static_cast<float>(below);
  top->floor[t] = mine;
  state->below[t] =
      static_cast<double>(lower) > below ? nextafterf(lower, -INFINITY) : lower;
}

/// Stage two: the listed rows, and the tokens at or above each floor.
template<int n, class Row>
__launch_bounds__(32, 1) __global__
    void ComputeRows(Row head, State* __restrict__ state,
                     const int* __restrict__ list, int limit,
                     Top* __restrict__ top) {
  const bool open = state->open != 0 || state->listed > limit;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    top->computed = open ? 0 : state->listed;
    top->open = open;
  }
  if (open)
    return;
  const int count = state->listed;
  for (int i = blockIdx.x; i < count; i += gridDim.x) {
    const int row = list[i];
    float logit[n];
    head.template Values<n>(row, logit);
    if (threadIdx.x != 0)
      continue;
    for (int t = 0; t < n; ++t) {
      const float value = head.Bend(logit[t]);
      if (value >= top->floor[t]) {
        atomicMax(&state->best[t], Key(value, row));
        const int at = atomicAdd(&top->count[t], 1);
        if (at < kTop)
          top->entries[t][at] = {row, value};
      }
    }
  }
}

/// Counts the values of the row code that differ from a full pass's.
template<int n, class Row>
__launch_bounds__(32, 1) __global__
    void CompareRows(Row head, const float* __restrict__ full,
                     int* __restrict__ different, int rows) {
  const int row = static_cast<int>(static_cast<std::int64_t>(blockIdx.x) *
                                   rows / gridDim.x);
  float logit[n];
  head.template Values<n>(row, logit);
  if (threadIdx.x != 0)
    return;
  int count = 0;
  for (int t = 0; t < n; ++t)
    count += __float_as_uint(head.Bend(logit[t])) !=
             __float_as_uint(full[static_cast<std::size_t>(t) * rows + row]);
  if (count != 0)
    atomicAdd(different, count);
}

/// Writes the pass's best tokens; opens a pass that found none.
[[nodiscard]] bool LaunchVerdict(const RowsPass& pass);

/// Calls `body` with n as a constant.
template<int n = 1, class Body>
bool ForInputs(int inputs, const Body& body) {
  if (inputs == n)
    return body(std::integral_constant<int, n>{});
  if constexpr (n < kInputs)
    return ForInputs<n + 1>(inputs, body);
  return false;
}

}  // namespace detail

/// Floor, list and second stage of a pass whose LaunchBounds is launched.
template<class Row>
[[nodiscard]] bool LaunchRows(const Row& row, const RowsPass& pass) {
  return detail::ForInputs(pass.n, [&](auto inputs) {
    constexpr int n = decltype(inputs)::value;
    const auto s =
        detail::Layout(pass.scratch, static_cast<std::size_t>(pass.rows));
    detail::SetFloor<n, Row><<<n, 256, 0, pass.stream>>>(
        row, s.best, static_cast<int>(detail::Parts(pass.rows)), pass.slack,
        pass.device_slack, s.state, pass.top);
    if (pass.device_top != nullptr)
      detail::RaiseFloor<n, Row><<<n, 256, 0, pass.stream>>>(
          row, s.best, static_cast<int>(detail::Parts(pass.rows)),
          pass.device_top, s.state, pass.top);
    if (!LaunchList(pass.rows, n, pass.scratch, pass.stream))
      return false;
    detail::ComputeRows<n, Row><<<detail::kListWaves, 32, 0, pass.stream>>>(
        row, s.state, s.list, RowLimit(pass.rows), pass.top);
    return hipGetLastError() == hipSuccess &&
           (!pass.best || detail::LaunchVerdict(pass));
  });
}

template<class Row>
[[nodiscard]] bool LaunchCompare(const Row& row, const float* full, int n,
                                 int rows, std::int32_t* different,
                                 hipStream_t stream) {
  const int compared = rows < 1024 ? rows : 1024;
  return detail::ForInputs(n, [&](auto inputs) {
    detail::CompareRows<decltype(inputs)::value, Row>
        <<<compared, 32, 0, stream>>>(row, full, different, rows);
    return hipGetLastError() == hipSuccess;
  });
}

/// Rows from three pieces of a family whose head reads floats [n][width]:
/// `make(x)` gives the Row for inputs at x, `full(x, logits, n, stream)`
/// launches the full head with everything that follows it.
template<class Make, class FullHead>
class FloatRows final : public Rows {
public:
  FloatRows(int width, Make make, FullHead full)
      : width_(width), make_(std::move(make)), full_(std::move(full)) {}
  const void* At(const void* x, int first) const override {
    return static_cast<const float*>(x) +
           static_cast<std::size_t>(first) * width_;
  }
  Input InputOf(const void* x) const override {
    return {x, InputType::kF32, static_cast<std::size_t>(width_)};
  }
  std::size_t InputBytes(int n) const override {
    return sizeof(float) * static_cast<std::size_t>(n) * width_;
  }
  bool MakeInput(const float* h, void* x, int n,
                 hipStream_t stream) const override {
    return hipMemcpyAsync(x, h, InputBytes(n), hipMemcpyDeviceToDevice,
                          stream) == hipSuccess;
  }
  bool Launch(const RowsPass& pass) const override {
    return LaunchRows(make_(static_cast<const float*>(pass.input)), pass);
  }
  bool Full(const void* x, float* logits, int n,
            hipStream_t stream) const override {
    return full_(static_cast<const float*>(x), logits, n, stream);
  }
  bool Compare(const void* x, const float* logits, int n, int rows,
               std::int32_t* different, hipStream_t stream) const override {
    return LaunchCompare(make_(static_cast<const float*>(x)), logits, n, rows,
                         different, stream);
  }

private:
  int width_;
  Make make_;
  FullHead full_;
};
template<class Make, class FullHead>
std::unique_ptr<Rows> MakeFloatRows(int width, Make make, FullHead full) {
  return std::make_unique<FloatRows<Make, FullHead>>(width, std::move(make),
                                                     std::move(full));
}

}  // namespace superroc::hip::split_head
