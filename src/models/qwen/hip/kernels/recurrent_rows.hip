#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/core/hip/q8_group.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/kernels/deltanet_decode.hpp"
#include "src/models/qwen/hip/kernels/held_row_norm.hpp"
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKeyParts = kDim / 16;
// Each of the sixteen lanes of a half wave stands for a row, by its position.
constexpr std::uint32_t kLanes = 16;
constexpr std::uint32_t kStep = kRecurrentStep;
static_assert(kLanes == 2 * kStep, "a row starts from 8 to 15 rows back");
static_assert(kSsmReplayCapacity >= 4 + kRecurrentPassRows);

using matrix_rows::KeepOrder;
using matrix_rows::Neighbour;

// The value of lane N of the sixteen lanes a thread is one of, as an operand of
// the instruction that uses it.
template<int N>
__device__ __forceinline__ float Lane(float x) {
  constexpr int kRowShare = 0x150;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), kRowShare + N,
                                      0xF, 0xF, true));
}

// sum + (the value of lane N) * y, rounded once. Written out, because the
// compiler takes a lane as an operand of a product but not of a fused sum.
template<int N>
__device__ __forceinline__ void AddLane(float& sum, float x, float y) {
  asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf"
      : "+v"(sum)
      : "v"(x), "v"(y), "i"(N));
}

// Finishes a product here: loose arithmetic would fuse it with a later sum.
__device__ __forceinline__ float Rounded(float x) {
  asm volatile("" : "+v"(x));
  return x;
}

__device__ __forceinline__ float SumOfWave(float x) {
  x = Rounded(x);
  x += Neighbour<16>(x);
  x += Neighbour<8>(x);
  x += Neighbour<4>(x);
  x += Neighbour<2>(x);
  return x + Neighbour<1>(x);
}

// f(integral constant 0), f(1), ... f(N - 1).
template<int N, typename F>
__device__ __forceinline__ void Each(F&& f) {
  [&]<int... I>(std::integer_sequence<int, I...>)
      __attribute__((always_inline)) {
        (f(std::integral_constant<int, I>{}), ...);
      }(std::make_integer_sequence<int, N>{});
}

// Moves the values down by N, so that a loop finds the next ones in the same
// registers. Code that is written out per row or column outgrows the
// instruction cache, and a launch starts with none of it there.
template<int N, int Size>
__device__ __forceinline__ void MoveDown(float (&values)[Size]) {
#pragma unroll
  for (int i = 0; i + N < Size; ++i)
    values[i] = values[i + N];
}

// The same with the first values behind the last ones.
template<int N, int Size>
__device__ __forceinline__ void Turn(float (&values)[Size]) {
#pragma unroll
  for (int i = 0; i + N < Size; ++i) {
    const float x = values[i];
    values[i] = values[i + N];
    values[i + N] = x;
  }
}

// The values of `own` over the sixteen lanes, against sixteen values that this
// lane holds.
__device__ __forceinline__ float Against(const float (&mine)[16], float own) {
  float sum = 0.0F;
  Each<16>([&](auto x) __attribute__((always_inline)) {
    AddLane<x>(sum, own, mine[x]);
  });
  return sum;
}

struct CodeBlock {
  __half2 scale;  // and that times the sum of the codes
  std::int8_t code[32];
};
static_assert(sizeof(CodeBlock) == 36);

// Where the layer's logs hold a position, and what a row there changed.
struct Logs {
  const RecurrentRows& pass;
  std::size_t stride;
  __device__ __forceinline__ explicit Logs(const RecurrentRows& p)
      : pass(p), stride(RecurrentLogStride(p.key_heads, p.heads)) {}
  __device__ __forceinline__ float* Learned(std::uint32_t position) const {
    return pass.log_learned + position % kRecurrentLogRows * stride;
  }
  __device__ __forceinline__ float* Inputs(std::uint32_t position) const {
    return pass.log_qkv + (position & (pass.slots - 1)) * pass.qkv_size;
  }
  __device__ __forceinline__ std::uint32_t DeltaAt(std::uint32_t head) const {
    return (pass.key_heads + head) * kDim;
  }
  __device__ __forceinline__ std::uint32_t LeftAt(std::uint32_t head) const {
    return (pass.key_heads + pass.heads) * kDim + head * 20;
  }
  __device__ __forceinline__ std::uint32_t DecayAt(std::uint32_t head) const {
    return LeftAt(pass.heads) + head;
  }
};

// What the decays up to a row leave of earlier ones: of the row that a lane
// stands for, then of the state that the row starts from, and of a row before
// the last eighth position. The products are taken row by row in this order,
// whichever pass a row is in.
constexpr std::uint32_t kLeftOfState = kLanes;
constexpr std::uint32_t kLeftOfBlock = kLanes + 1;
constexpr std::uint32_t kLefts = kLanes + 2;

// The channels of a thread in the three projections.
struct Channels {
  std::uint32_t at[3];
  __device__ __forceinline__ Channels(const RecurrentRows& pass,
                                      std::uint32_t h, std::uint32_t kh,
                                      std::uint32_t tid)
      : at{kh * kDim + tid, (pass.key_heads + kh) * kDim + tid,
           (2 * pass.key_heads + h) * kDim + tid} {}
};

// The inputs of the four rows before the pass, from the state or the log.
__device__ __forceinline__ void ReadWindow(const RecurrentRows& pass,
                                           const RecurrentPlace& place,
                                           const Logs& logs,
                                           const Channels& channel,
                                           float (&window)[3][4]) {
  const std::uint32_t since = place.position - place.conv_at;
#pragma unroll
  for (std::uint32_t k = 0; k < 4; ++k) {
    const float* row = logs.Inputs(place.position + k + pass.slots - 4);
    std::size_t step = 1;
    if (since + k < 4) {
      row = pass.conv_state;
      if (pass.conv_by_row) {
        // Nobody reads the fourth row back.
        row += (since + k == 0 ? 0 : since + k - 1) * pass.qkv_size;
      } else {
        row += since + k;
        step = 4;
      }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c)
      window[c][k] = row[channel.at[c] * step];
  }
}

// Rows that a state lacks, in the memory of a group.
template<int Most>
struct Due {
  float key[Most][kDim];
  float delta[Most][kDim];
  float decay[Most];
};

template<int Most>
struct DueInFlight {
  float key[Most];
  float delta[Most];
  float decay;
};

// `count` rows of the log from `first` on, thread by thread.
template<int Most>
__device__ __forceinline__ void ReadDue(const Logs& logs, std::uint32_t h,
                                        std::uint32_t kh, std::uint32_t tid,
                                        std::uint32_t first,
                                        std::uint32_t count,
                                        DueInFlight<Most>& rows) {
#pragma unroll
  for (std::uint32_t i = 0; i < Most; ++i) {
    rows.key[i] = rows.delta[i] = 0.0F;
    if (i < count) {
      const float* row = logs.Learned(first + i);
      rows.key[i] = row[kh * kDim + tid];
      rows.delta[i] = row[logs.DeltaAt(h) + tid];
    }
  }
  rows.decay = 0.0F;
  if (tid < count)
    rows.decay = logs.Learned(first + tid)[logs.DecayAt(h)];
}

template<int Most>
__device__ __forceinline__ void KeepDue(const DueInFlight<Most>& rows,
                                        std::uint32_t tid, std::uint32_t count,
                                        Due<Most>& due) {
#pragma unroll
  for (std::uint32_t i = 0; i < Most; ++i) {
    if (i < count) {
      due.key[i][tid] = rows.key[i];
      due.delta[i][tid] = rows.delta[i];
    }
  }
  if (tid < count)
    due.decay[tid] = rows.decay;
}

__device__ __forceinline__ void ReadState(const float* tile, std::uint32_t tid,
                                          float (&state)[kDim]) {
#pragma unroll
  for (std::uint32_t vi = 0; vi < kDim / 4; ++vi) {
    const float4 four = detail::LoadRecurrentState4(tile + tid * kDim, vi);
    state[4 * vi] = four.x;
    state[4 * vi + 1] = four.y;
    state[4 * vi + 2] = four.z;
    state[4 * vi + 3] = four.w;
  }
}

__device__ __forceinline__ void WriteState(const float (&state)[kDim],
                                           float* tile, std::uint32_t tid) {
  float4 resident[kDim / 4];
#pragma unroll
  for (std::uint32_t vi = 0; vi < kDim / 4; ++vi)
    resident[vi] = float4{state[4 * vi], state[4 * vi + 1], state[4 * vi + 2],
                          state[4 * vi + 3]};
  StoreResidentState(resident, tile, tid);
}

// Moves a thread's row of the state on by `count` rows. Everything that moves
// it does it here, so that a state has the same bits however it got there.
// Row i has its key, delta and decay at row `first + i` of these tables, which
// have a power of two of rows or all that are needed.
template<int Rows, int Decays>
__device__ __forceinline__ void MoveOn(float (&state)[kDim],
                                       const float (&key)[Rows][kDim],
                                       const float (&delta)[Rows][kDim],
                                       const float (&decay)[Decays],
                                       std::uint32_t first, std::uint32_t count,
                                       std::uint32_t tid) {
#pragma nounroll
  for (std::uint32_t i = 0; i < count; ++i) {
    std::uint32_t row = first + i;
    if constexpr (Rows == kLanes)
      row &= kLanes - 1;
    const float left = decay[i];
    const float learned = delta[row][tid];
    float parts[kKeyParts];
#pragma unroll
    for (std::uint32_t part = 0; part < kKeyParts; ++part)
      parts[part] = key[row][part * 16 + (tid & 15U)];
#pragma unroll
    for (std::uint32_t x = 0; x < kDim; ++x)
      state[x] = Rounded(state[x] * left);
    Each<kDim>([&](auto x) __attribute__((always_inline)) {
      AddLane<x % 16>(state[x], parts[x / 16], learned);
    });
  }
}

// Writes the state back with all rows before the pass. One head per group,
// thread t holds row t.
__global__ void __launch_bounds__(128, 1)
    RecurrentSettleKernel(const RecurrentRows pass) {
  constexpr int kMost = kLanes - 1 + kRecurrentPassRows;
  __shared__ Due<kMost> s_due;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % pass.key_heads;
  const Logs logs(pass);
  const Channels channel(pass, h, kh, tid);
  const RecurrentPlace& place = pass.place;
  const std::uint32_t count = place.position - place.state_at;
  float* const tile = pass.state + static_cast<std::size_t>(h) * kDim * kDim;

  float window[3][4];
  ReadWindow(pass, place, logs, channel, window);
  DueInFlight<kMost> rows;
  ReadDue(logs, h, kh, tid, place.state_at, count, rows);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    if (c < 2 && h != kh)
      continue;  // heads that share a key write its history once
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (!pass.conv_by_row)
        pass.conv_state[channel.at[c] * 4 + k] = window[c][k];
      else if (k != 0)
        pass.conv_state[(k - 1) * pass.qkv_size + channel.at[c]] = window[c][k];
    }
  }
  if (count == 0)
    return;
  KeepDue(rows, tid, count, s_due);
  NormMeet();
  float state[kDim];
  ReadState(tile, tid, state);
  MoveOn(state, s_due.key, s_due.delta, s_due.decay, 0, count, tid);
  WriteState(state, tile, tid);
}

// `Rows` rows of one head per group; thread t has row t of the head's state S.
// S is only read, and once: with a row's decay a, unit key k and delta d, the
// state after row n is
//   A S + sum of w_i d_i k_i over the rows i <= n since S,
// A the product of all decays and w_i that of the decays after row i. So a row
// needs S k and S q of its own key and query, and beyond these only the
// products of the keys k_i with them, which are few and the same for all
// threads.
//
// The S of a row is that of RecurrentStateAt, so the rows of a pass can start
// from two of them, eight rows apart: those up to the next eighth position from
// one, those after it from the other, which is made in the registers. Only with
// Turns. And the one in memory can be eight rows further back; then it is
// written. Only with Late.
template<int Rows, bool Turns, bool Late>
__global__ void __launch_bounds__(128, 1)
    RecurrentRowsKernel(const RecurrentRows pass) {
  __shared__ float s_k[Rows][kDim];
  __shared__ float s_q[Rows][kDim];
  __shared__ float s_part[Rows][8];  // of the key's and the query's norm
  __shared__ float s_control[Rows][2];
  __shared__ float s_key_by[Rows][4][16];  // keys of the lanes by a row's key
  __shared__ float s_query_by[Rows][4][16];
  __shared__ float s_out[Rows][4];
  // The rows that the state in memory lacks, and those of the lanes.
  __shared__ Due<kStep> s_due;
  __shared__ float s_key[kLanes][kDim];
  __shared__ float s_delta[kLanes][kDim];
  __shared__ float s_decay[kStep];  // of the first of them
  __shared__ float s_left[kLefts];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 15U;
  const std::uint32_t wave = tid >> 5;
  const bool first_lane = (tid & 31U) == 0U;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % pass.key_heads;
  const Logs logs(pass);
  const Channels channel(pass, h, kh, tid);
  const std::size_t inner = static_cast<std::size_t>(pass.heads) * kDim;
  const std::size_t qkv_stride =
      pass.qkv_stride != 0 ? pass.qkv_stride : pass.qkv_size;
  const std::size_t gate_stride =
      pass.gate_stride != 0 ? pass.gate_stride : inner;
  const std::uint32_t at = h * kDim + tid;
  float* const tile = pass.state + static_cast<std::size_t>(h) * kDim * kDim;

  const RecurrentPlace place = pass.live != nullptr ? *pass.live : pass.place;
  const std::uint32_t begin = place.position;
  const std::uint32_t turn = (begin / kStep + 1) * kStep;
  const std::uint32_t first = RecurrentStateAt(place.state_at, begin);
  const std::uint32_t second = RecurrentStateAt(first, turn);
  const bool turns = Turns && turn < begin + Rows;
  const std::uint32_t due = Late ? first - place.state_at : 0U;
  const std::uint32_t later = turns ? second - first : 0U;

  // The rows that a pass can need are those of the sixteen positions before
  // `turn`, and from there on the eight before it and the eight after. A lane
  // has one of either.
  const auto place_of = [&](std::uint32_t i) __attribute__((always_inline)) {
    return (i + kLanes - (turn & 15U)) & 15U;
  };
  const auto kept_at = [&](std::uint32_t i) __attribute__((always_inline)) {
    return turn + place_of(i) - kLanes;  // wraps below zero: not kept then
  };
  const auto kept = [&](std::uint32_t position) __attribute__((always_inline)) {
    return position - first < begin - first;
  };

  DueInFlight<kStep> late;
  if (Late && due != 0)
    ReadDue(logs, h, kh, tid, place.state_at, due, late);
  float delta[kLanes];
#pragma unroll
  for (std::uint32_t i = 0; i < kLanes; ++i) {
    const std::uint32_t position = kept_at(i);
    delta[i] = 0.0F;
    if (kept(position))
      delta[i] = logs.Learned(position)[logs.DeltaAt(h) + tid];
  }
  // Sixteen entries of the key of the lane's row.
  float mine[16];
  const std::uint32_t my_position = kept_at(lane);
  if (kept(my_position)) {
    const auto* four = reinterpret_cast<const float4*>(
        logs.Learned(my_position) + kh * kDim + (tid & ~15U));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 x = four[i];
      mine[4 * i] = x.x;
      mine[4 * i + 1] = x.y;
      mine[4 * i + 2] = x.z;
      mine[4 * i + 3] = x.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i)
      mine[i] = 0.0F;
  }
  float my_left = 1.0F;
  if (tid < kLefts && begin != place.state_at) {
    // A row at an eighth position starts from the state eight rows back, the
    // row before it from an earlier one.
    std::uint32_t which = tid;
    if (tid == kLeftOfState && begin % kStep == 0 && begin - first == kStep)
      which = kLeftOfBlock;
    if (tid != kLeftOfBlock || begin % kStep != 0)
      my_left = logs.Learned(begin - 1)[logs.LeftAt(h) + which];
  }

  float raw[3][Rows];
  float gate[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const float* qkv = pass.qkv + r * qkv_stride;
#pragma unroll
    for (int c = 0; c < 3; ++c)
      raw[c][r] = qkv[channel.at[c]];
    gate[r] = pass.gate == nullptr ? 0.0F : (pass.gate + r * gate_stride)[at];
  }
  float window[3][4];
  ReadWindow(pass, place, logs, channel, window);
  float taps[3][4];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      taps[c][k] = pass.conv[channel.at[c] * 4 + k];
  }
  const float weight = pass.norm != nullptr ? pass.norm[tid] : 1.0F;
  float later_decay = 0.0F;
  if (Turns && tid < later)
    later_decay = logs.Learned(first + tid)[logs.DecayAt(h)];
  if (Late && due != 0)
    KeepDue(late, tid, due, s_due);
#pragma unroll
  for (std::uint32_t i = 0; i < kLanes; ++i)
    s_delta[i][tid] = delta[i];
#pragma unroll
  for (std::uint32_t i = 0; i < 16; ++i)
    s_key[lane][(tid & ~15U) + i] = mine[i];
  if (Turns && tid < kStep)
    s_decay[tid] = later_decay;
  if (tid < kLefts)
    s_left[tid] = my_left;

  // The state is most of what a group reads, so it goes out after the inputs
  // that the work before it needs.
  float state[kDim];
  ReadState(tile, tid, state);

  float value[Rows];
  const float dt = pass.step != nullptr ? pass.step[h] : 0.0F;
  const float rate = pass.decay != nullptr ? pass.decay[h] : -0.05F;
#pragma nounroll
  for (int r = 0; r < Rows; ++r) {
    float* const log = logs.Inputs(begin + r);
    if (h == kh) {
      log[channel.at[0]] = raw[0][0];
      log[channel.at[1]] = raw[1][0];
    }
    log[channel.at[2]] = raw[2][0];

    // The short convolution of the three channels.
    float mixed[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      window[c][0] = window[c][1];
      window[c][1] = window[c][2];
      window[c][2] = window[c][3];
      window[c][3] = raw[c][0];
      MoveDown<1>(raw[c]);
      float dot = 0.0F;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        dot += window[c][k] * taps[c][k];
      const float sig = 1.0F / (1.0F + expf(-dot));
      mixed[c] = Rounded(dot * sig);
    }
    s_q[r][tid] = mixed[0];
    s_k[r][tid] = mixed[1];
    MoveDown<1>(value);
    value[Rows - 1] = mixed[2];
    const float k_part = SumOfWave(mixed[1] * mixed[1]);
    const float q_part = SumOfWave(mixed[0] * mixed[0]);
    if (first_lane) {
      s_part[r][wave] = k_part;
      s_part[r][4 + wave] = q_part;
    }
    // The head's two controls, one wave per row.
    if (wave == (static_cast<std::uint32_t>(r) & 3U)) {
      const float alpha = pass.alpha[r * pass.alpha_stride + h];
      const float beta = pass.beta[r * pass.alpha_stride + h];
      const float alpha_biased = alpha + dt;
      const float alpha_softplus =
          (alpha_biased > 20.0F) ? alpha_biased : log1pf(expf(alpha_biased));
      const float decay = expf(alpha_softplus * rate);
      const float pace = 1.0F / (1.0F + expf(-beta));
      if (first_lane) {
        s_control[r][0] = decay;
        s_control[r][1] = pace;
        logs.Learned(begin + r)[logs.DecayAt(h)] = decay;
      }
    }
  }
  NormMeet();

  // The unit keys and the scaled unit queries.
  float own_key[Rows];
  float own_query[Rows];
#pragma nounroll
  for (int r = 0; r < Rows; ++r) {
    float sums[8];
#pragma unroll
    for (int w = 0; w < 8; ++w)
      sums[w] = s_part[r][w];
    float k_sq = 0.0F;
    float q_sq = 0.0F;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      k_sq += sums[w];
      q_sq += sums[4 + w];
    }
    MoveDown<1>(own_key);
    MoveDown<1>(own_query);
    const float k = s_k[r][tid] * (1.0F / sqrtf(k_sq + 1e-6F));
    const float q = s_q[r][tid] * ((1.0F / sqrtf(static_cast<float>(kDim))) *
                                   (1.0F / sqrtf(q_sq + 1e-6F)));
    own_key[Rows - 1] = k;
    own_query[Rows - 1] = q;
    s_k[r][tid] = k;
    s_q[r][tid] = q;
    if (h == kh)
      logs.Learned(begin + r)[kh * kDim + tid] = k;
  }
  NormMeet();

  // The keys of the lanes by those of the rows. A half wave has an eighth of
  // them: two meet here, four waves below.
  constexpr int kHalves = Turns ? 2 : 1;
  const std::uint32_t split = turns ? turn - begin : Rows;
  const auto in_half = [&](std::uint32_t r, int half)
                           __attribute__((always_inline)) {
                             return !Turns || (r < split) == (half == 0);
                           };
#pragma nounroll
  for (int half = 0; half < kHalves; ++half) {
    // From `turn` on, half of the lanes stand for the rows after it.
    std::uint32_t position = my_position;
    if (half != 0 && place_of(lane) < kStep)
      position += kLanes;
    const std::uint32_t ahead = position - begin;  // the lane's row in the pass
    const bool new_row = ahead < Rows;
#pragma unroll
    for (std::uint32_t i = 0; i < 16; ++i) {
      const std::uint32_t at_key = (tid & ~15U) + i;
      mine[i] =
          new_row ? s_k[new_row ? ahead : 0][at_key] : s_key[lane][at_key];
      if (!new_row && position != my_position)
        mine[i] = 0.0F;
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (in_half(r, half)) {
        float by_key = Against(mine, own_key[r]);
        float by_query = Against(mine, own_query[r]);
        by_key += Neighbour<16>(by_key);
        by_query += Neighbour<16>(by_query);
        if ((tid & 16U) == 0) {
          s_key_by[r][wave][lane] = by_key;
          s_query_by[r][wave][lane] = by_query;
        }
      }
    }
    if (!turns)
      break;
  }

  // S k and S q of every row while S comes in, sixteen columns at a time: a
  // register holds those entries of a key. The next ones are on their way.
  constexpr int kTurns = Rows > 4 && !Turns ? 4 : Rows > 1 ? 2 : 1;
  constexpr int kTurnParts = kKeyParts / kTurns;
  float recalled[Rows];
  float answered[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    recalled[r] = answered[r] = 0.0F;
  if (Late && due != 0) {
    MoveOn(state, s_due.key, s_due.delta, s_due.decay, 0, due, tid);
    WriteState(state, tile, tid);
  }
#pragma nounroll
  for (int half = 0; half < kHalves; ++half) {
    if (Turns && half != 0)
      MoveOn(state, s_key, s_delta, s_decay, first, later, tid);
    float next[2 * Rows];
    // Rows of the other half count as zero.
    const auto fetch = [&](std::uint32_t part) __attribute__((always_inline)) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float k = s_k[r][part * 16 + lane];
        const float q = s_q[r][part * 16 + lane];
        next[r] = in_half(r, half) ? k : 0.0F;
        next[Rows + r] = in_half(r, half) ? q : 0.0F;
      }
    };
    fetch(0);
#pragma nounroll
    for (int turned = 0; turned < kTurns; ++turned) {
      Each<kTurnParts>([&](auto part) __attribute__((always_inline)) {
        float by[2 * Rows];
#pragma unroll
        for (int r = 0; r < 2 * Rows; ++r)
          by[r] = Rounded(next[r]);
        // After the last part the first again, which nobody reads.
        fetch((turned * kTurnParts + part + 1) % kKeyParts);
        Each<16>([&](auto i) __attribute__((always_inline)) {
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            AddLane<i>(recalled[r], by[r], state[16 * part + i]);
            AddLane<i>(answered[r], by[Rows + r], state[16 * part + i]);
          }
        });
        KeepOrder();
      });
      if constexpr (kTurns > 1 && Turns)
        Turn<16 * kTurnParts>(state);
      else if constexpr (kTurns > 1)
        MoveDown<16 * kTurnParts>(state);
    }
    if (!turns)
      break;
  }
  NormMeet();

  // Row after row: what is left of S and of the deltas since.
  float keys[Rows];
  float queries[Rows];
  float decays[Rows];
  float paces[Rows];
  float left[kLefts];
#pragma unroll
  for (std::uint32_t i = 0; i < kLefts; ++i)
    left[i] = s_left[i];
#pragma unroll
  for (std::uint32_t i = 0; i < kLanes; ++i)
    delta[i] = s_delta[i][tid];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float by_key[4];
    float by_query[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      by_key[w] = s_key_by[r][w][lane];
      by_query[w] = s_query_by[r][w][lane];
    }
    decays[r] = s_control[r][0];
    paces[r] = s_control[r][1];
    keys[r] = Rounded((by_key[0] + by_key[1]) + (by_key[2] + by_key[3]));
    queries[r] =
        Rounded((by_query[0] + by_query[1]) + (by_query[2] + by_query[3]));
  }
#pragma nounroll
  for (std::uint32_t r = 0; r < Rows; ++r) {
    const std::uint32_t position = begin + r;
    if (Turns && position == turn) {
      if (second != first)
        left[kLeftOfState] = left[kLeftOfBlock];
      left[kLeftOfBlock] = 1.0F;
#pragma unroll
      for (std::uint32_t i = 0; i < kLanes; ++i) {
        if (place_of(i) < kStep)
          delta[i] = 0.0F;
      }
    }
    const float decay = decays[0];
    left[kLeftOfState] = Rounded(left[kLeftOfState] * decay);
    left[kLeftOfBlock] = Rounded(left[kLeftOfBlock] * decay);
    float part[kLanes];
#pragma unroll
    for (std::uint32_t i = 0; i < kLanes; ++i) {
      left[i] = Rounded(left[i] * decay);
      part[i] = Rounded(delta[i] * left[i]);
    }
    float sum = Rounded(recalled[0] * left[kLeftOfState]);
    Each<kLanes>([&](auto i) __attribute__((always_inline)) {
      AddLane<i>(sum, keys[0], part[i]);
    });
    const float missing = Rounded(value[0] - sum);
    const float learned = Rounded(missing * paces[0]);
#pragma unroll
    for (std::uint32_t i = 0; i < kLanes; ++i) {
      if (i == (position & 15U)) {
        delta[i] = part[i] = learned;
        left[i] = 1.0F;
      }
    }
    float* const log = logs.Learned(position);
    log[logs.DeltaAt(h) + tid] = learned;
    if (tid == 0) {
      auto* four = reinterpret_cast<float4*>(log + logs.LeftAt(h));
#pragma unroll
      for (int i = 0; i < 4; ++i)
        four[i] = float4{left[4 * i], left[4 * i + 1], left[4 * i + 2],
                         left[4 * i + 3]};
      four[4] = float4{left[kLeftOfState], left[kLeftOfBlock], 0.0F, 0.0F};
    }
    float answer = Rounded(answered[0] * left[kLeftOfState]);
    Each<kLanes>([&](auto i) __attribute__((always_inline)) {
      AddLane<i>(answer, queries[0], part[i]);
    });
    // The answers come in behind the products they are made of.
    MoveDown<1>(answered);
    answered[Rows - 1] = answer;
    MoveDown<1>(recalled);
    MoveDown<1>(value);
    MoveDown<1>(keys);
    MoveDown<1>(queries);
    MoveDown<1>(decays);
    MoveDown<1>(paces);
    const float squares = SumOfWave(answer * answer);
    if (first_lane)
      s_out[r][wave] = squares;
  }
  NormMeet();

#pragma nounroll
  for (int r = 0; r < Rows; ++r) {
    float total_sq = 0.0F;
#pragma unroll
    for (int w = 0; w < 4; ++w)
      total_sq += s_out[r][w];
    const float mean_sq = total_sq / static_cast<float>(kDim);
    const float rms = rsqrtf(mean_sq + 1e-6F);
    float out = Rounded(Rounded(answered[0] * rms) * weight);
    if (pass.gate != nullptr) {
      const float sig = 1.0F / (1.0F + expf(-gate[0]));
      out = Rounded(out * (pass.sigmoid_gate ? sig : Rounded(gate[0] * sig)));
    }
    (pass.out + r * inner)[at] = out;
    if (pass.codes != nullptr || pass.blocks != nullptr) {
      std::int8_t code[1];
      float scale[1];
      Q8Groups({out}, code, scale);
      if (pass.codes != nullptr) {
        (pass.codes + r * inner)[at] = code[0];
        if (first_lane)
          (pass.scales + r * (inner / 32))[at / 32] = scale[0];
      }
      if (pass.blocks != nullptr) {
        const float sum = SumOfWave(static_cast<float>(code[0]));  // exact
        CodeBlock& block =
            static_cast<CodeBlock*>(pass.blocks)[r * (inner / 32) + at / 32];
        block.code[tid & 31U] = code[0];
        if (first_lane)
          block.scale = make_half2(scale[0], scale[0] * sum);
      }
    }
    MoveDown<1>(answered);
    MoveDown<1>(gate);
  }
}

template<int Rows, bool Turns, bool Late>
void LaunchForm(const RecurrentRows& pass, hipStream_t stream) {
  RecurrentRowsKernel<Rows, Turns, Late><<<pass.heads, kDim, 0, stream>>>(pass);
  SUPERROC_CHECK_LAUNCH("RecurrentRowsKernel<Rows>");
}

template<int Rows = kRecurrentPassRows>
void LaunchRows(const RecurrentRows& pass, hipStream_t stream) {
  if constexpr (Rows > 1) {
    if (pass.rows != static_cast<std::uint32_t>(Rows))
      return LaunchRows<Rows - 1>(pass, stream);
  }
  const RecurrentPlace& at = pass.place;
  // A recorded launch finds out where it stands when it runs.
  const bool turns =
      pass.live != nullptr ||
      at.position % kStep + static_cast<std::uint32_t>(Rows) > kStep;
  const bool late = pass.live != nullptr ||
                    RecurrentStateAt(at.state_at, at.position) != at.state_at;
  if constexpr (Rows > 1) {
    if (turns) {
      return late ? LaunchForm<Rows, true, true>(pass, stream)
                  : LaunchForm<Rows, true, false>(pass, stream);
    }
  }
  late ? LaunchForm<Rows, false, true>(pass, stream)
       : LaunchForm<Rows, false, false>(pass, stream);
}

}  // namespace

bool RecurrentRowsEnabled() {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_RECURRENT_ROWS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

bool TryLaunchRecurrentRows(const RecurrentRows& pass, hipStream_t stream) {
  const RecurrentPlace& at = pass.place;
  if (!RecurrentRowsEnabled() || pass.rows == 0 ||
      pass.rows > kRecurrentPassRows || pass.qkv == nullptr ||
      pass.alpha == nullptr || pass.beta == nullptr || pass.out == nullptr ||
      pass.conv == nullptr || pass.conv_state == nullptr ||
      pass.state == nullptr || pass.log_qkv == nullptr ||
      pass.log_learned == nullptr || pass.key_heads == 0 || pass.heads == 0 ||
      pass.qkv_size !=
          static_cast<std::size_t>(2 * pass.key_heads + pass.heads) * kDim ||
      (pass.codes == nullptr) != (pass.scales == nullptr) ||
      at.state_at > at.position || at.conv_at > at.position ||
      RecurrentStateAt(at.state_at, at.position) - at.state_at > kStep) {
    return false;
  }
  LaunchRows(pass, stream);
  return true;
}

void LaunchRecurrentSettle(const RecurrentRows& layer, hipStream_t stream) {
  const RecurrentPlace& at = layer.place;
  if (at.state_at > at.position || at.conv_at > at.position ||
      at.position - at.state_at >= kLanes + kRecurrentPassRows) {
    throw std::logic_error("the logs do not reach back to the state");
  }
  RecurrentSettleKernel<<<layer.heads, kDim, 0, stream>>>(layer);
  SUPERROC_CHECK_LAUNCH("RecurrentSettleKernel");
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
