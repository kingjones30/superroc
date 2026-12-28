// The common stages of the two-stage output head; see split_head.hpp.
#include <hip/hip_fp16.h>

#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/core/hip/split_head.hpp"
#include "src/core/hip/split_head_rows.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"

namespace superroc::hip::split_head {
namespace detail {

Scratch Layout(void* base, std::size_t rows) {
  auto* p = static_cast<std::uint8_t*>(base);
  const auto take = [&](std::size_t bytes) {
    auto* at = p;
    p += (bytes + 255) & ~std::size_t{255};
    return static_cast<void*>(at);
  };
  Scratch s{};
  s.input = static_cast<InputGroup*>(
      take(sizeof(InputGroup) * kInputs * (kMaxWidth / kGroup)));
  s.state = static_cast<State*>(take(sizeof(State)));
  s.best = static_cast<unsigned long long*>(
      take(sizeof(unsigned long long) * kInputs * Parts(rows)));
  s.bound = static_cast<float*>(take(sizeof(float) * kInputs * rows));
  s.list = static_cast<int*>(take(sizeof(int) * rows));
  return s;
}

namespace {

constexpr int kUnitGroups = 16;  // groups that share a float unit

/// Bytes of one row of the copy: the codes, the steps as bytes, the units.
__host__ __device__ constexpr std::size_t RowBytes(int groups) {
  return static_cast<std::size_t>(groups) * 5 +
         sizeof(float) *
             static_cast<std::size_t>((groups + kUnitGroups - 1) / kUnitGroups);
}

/// The input block of heads that quantize their input.
struct Q8Block {
  __half scale;
  std::uint16_t unused;
  std::int8_t q[32];
};
static_assert(sizeof(Q8Block) == 36);

/// A column's draw, uniform in [0, 1): `Draw(c, 0) - 1/2` is its dither, and
/// Draw(c, 1) rounds the input.
__device__ __forceinline__ float Draw(int column, int stream) {
  std::uint64_t z = static_cast<std::uint64_t>(column + 1 + stream * 0x100000) *
                    0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return static_cast<float>(z >> 40) * (1.0F / 16777216.0F);
}
__device__ __forceinline__ float Dither(int column) {
  return Draw(column, 0) - 0.5F;
}

/// The 16 weights of group `g` of a head row, exactly.
__device__ void Weights(const void* head, core::GgmlType type, int row, int g,
                        int width, double (&w)[kGroup]) {
  const std::size_t first =
      static_cast<std::size_t>(row) * width + static_cast<std::size_t>(g) * 16;
  switch (type) {
    case core::GgmlType::kF32:
      for (int i = 0; i < kGroup; ++i)
        w[i] = static_cast<const float*>(head)[first + i];
      return;
    case core::GgmlType::kF16:
      for (int i = 0; i < kGroup; ++i)
        w[i] = __half2float(static_cast<const __half*>(head)[first + i]);
      return;
    case core::GgmlType::kBF16:
      for (int i = 0; i < kGroup; ++i)
        w[i] = __uint_as_float(
            static_cast<unsigned>(
                static_cast<const std::uint16_t*>(head)[first + i])
            << 16);
      return;
    default:
      break;
  }
  QuantSub16 sub;
  DecodeQuantSub16(type,
                   static_cast<const char*>(head) +
                       static_cast<std::size_t>(row) *
                           QuantRowBytes(type, static_cast<std::size_t>(width)),
                   static_cast<std::size_t>(g), sub);
  for (int i = 0; i < kGroup; ++i)
    w[i] = static_cast<double>(sub.scale) * sub.q[i] -
           static_cast<double>(sub.offset);
}

/// One wave per head row, one group per lane and pass.
__launch_bounds__(256) __global__
    void BuildCopy(const void* __restrict__ head, core::GgmlType type,
                   std::uint8_t* __restrict__ copy, int rows, int width) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows)
    return;
  const int groups = width / kGroup;
  std::uint8_t* out = copy + static_cast<std::size_t>(row) * RowBytes(groups);
  for (int first = 0; first < groups; first += 32) {
    const int g = first + lane;
    double w[kGroup] = {};
    if (g < groups)
      Weights(head, type, row, g, width, w);
    double largest = 0.0;
    for (int i = 0; i < kGroup; ++i)
      largest = fmax(largest, fabs(w[i]));
    // Four levels cover [-largest, largest] at every dither.
    const double need = largest / 1.5;
    // The unit of 16 groups: their largest step over 255, rounded up.
    float unit = __double2float_ru(need / 255.0);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      unit = fmaxf(unit, __shfl_xor(unit, off, 32));
    if (g >= groups)
      continue;
    const int units =
        unit > 0.0F ? min(255, static_cast<int>(ceil(need / unit))) : 0;
    const double step = static_cast<double>(unit) * units;
    std::uint32_t word = 0;
    for (int i = 0; i < kGroup; ++i) {
      const double dither = Dither(g * kGroup + i);
      const int level =
          step > 0.0 ? static_cast<int>(rint(w[i] / step + 1.5 + dither)) : 0;
      word |= static_cast<std::uint32_t>(min(3, max(0, level)))
              << (8 * (i % 4) + 2 * (i / 4));
    }
    reinterpret_cast<std::uint32_t*>(out)[g] = word;
    out[4 * groups + g] = static_cast<std::uint8_t>(units);
    if (g % kUnitGroups == 0)
      reinterpret_cast<float*>(out + 5 * groups)[g / kUnitGroups] = unit;
  }
}

/// Repacks the inputs by group in eight bits and clears the pass state.
template<InputType kType>
__launch_bounds__(256) __global__
    void PrepareInput(const void* __restrict__ input, std::size_t stride, int n,
                      InputGroup* __restrict__ packed,
                      State* __restrict__ state, int groups) {
  if (threadIdx.x == 0 && state != nullptr)
    *state = {};
  __syncthreads();
  bool open = false;
  for (int at = threadIdx.x; at < n * groups; at += 256) {
    const int g = at % groups;
    const std::size_t t = at / groups;
    InputGroup out{};
    if constexpr (kType == InputType::kQ8) {
      const Q8Block* block =
          static_cast<const Q8Block*>(input) + t * stride + g / 2;
      out.scale = __half2float(block->scale);
      for (int i = 0; i < kGroup; ++i) {
        const float h =
            static_cast<float>(block->q[(g % 2) * kGroup + i]) * out.scale;
        out.offset += (1.5F + Dither(g * kGroup + i)) * h;
        out.energy += h * h;
      }
      out.energy *= kSigmas * kSigmas / 12.0F;
      __builtin_memcpy(out.q, block->q + (g % 2) * kGroup, sizeof(out.q));
    } else {
      float h[kGroup];
      float largest = 0.0F;
      for (int i = 0; i < kGroup; ++i) {
        const std::size_t c = t * stride + g * kGroup + i;
        if constexpr (kType == InputType::kF16)
          h[i] = __half2float(static_cast<const __half*>(input)[c]);
        else
          h[i] = static_cast<const float*>(input)[c];
        open |= !isfinite(h[i]);
        largest = fmaxf(largest, fabsf(h[i]));
      }
      std::int8_t q[kGroup] = {};
      // Below this a value moves no logit by more than the bound's constant.
      if (largest > 1e-30F) {
        out.scale = largest / 126.0F;
        for (int i = 0; i < kGroup; ++i) {
          const int c = g * kGroup + i;
          q[i] = static_cast<std::int8_t>(fminf(
              127.0F, fmaxf(-127.0F, floorf(h[i] / out.scale + Draw(c, 1)))));
          out.offset +=
              (1.5F + Dither(c)) * (static_cast<float>(q[i]) * out.scale);
          const float reach = fabsf(h[i]) + out.scale;
          out.energy += reach * reach;
        }
        // The second term: 16 weights of up to 1.5 steps, times c^2 / 4.
        out.energy = kSigmas * kSigmas *
                     (out.energy / 12.0F + 9.0F * out.scale * out.scale);
      }
      __builtin_memcpy(out.q, q, sizeof(out.q));
    }
    open |= !isfinite(out.energy) || !isfinite(out.offset);
    packed[at] = out;
  }
  if (open && state != nullptr)
    atomicOr(&state->open, 1);
}

/// How the groups of a row are dealt out: `waves` waves take a row together,
/// each lane the same `per` neighbouring groups of every row. What it needs of
/// the input then stays in its registers.
struct Deal {
  int waves;
  int per;
};
__host__ __device__ constexpr Deal DealOf(int groups) {
  const int waves = (groups + 191) / 192;
  const int per = (groups + 32 * waves - 1) / (32 * waves);
  return {waves, per < 4 ? 4 : per};
}
/// Inputs whose groups fit into the registers of a wave.
constexpr int HeldInputs(int per) {
  return per == 4 ? 4 : 3;
}

constexpr int kStepRows = 8;  // read, summed up and finished together

/// Values of a row for kIn inputs, summed over a lane's groups; after SumRows
/// those of kStepRows rows, summed over a wave: lane l has row l % kStepRows.
template<int kIn>
struct RowSums {
  float sum[kIn];
  float spread[kIn];
};

/// Two values become one: a lane whose bit kBit is clear gets the sum of its
/// own and its neighbour's `a`, the neighbour that of both `b`.
template<int kBit>
__device__ __forceinline__ float Fold(float a, float b, bool upper) {
  a += matrix_rows::Neighbour<kBit>(a);
  b += matrix_rows::Neighbour<kBit>(b);
  return upper ? b : a;
}
template<int kIn, int kRows, int kFirst, class Row>
__device__ __forceinline__ RowSums<kIn> SumRows(const Row& row, int lane) {
  if constexpr (kRows == 1) {
    return row(kFirst);
  } else {
    constexpr int kBit = kRows / 2;
    const RowSums<kIn> a = SumRows<kIn, kBit, kFirst>(row, lane);
    const RowSums<kIn> b = SumRows<kIn, kBit, kFirst + kBit>(row, lane);
    const bool upper = (lane & kBit) != 0;
    RowSums<kIn> out;
#pragma unroll
    for (int t = 0; t < kIn; ++t) {
      out.sum[t] = Fold<kBit>(a.sum[t], b.sum[t], upper);
      out.spread[t] = Fold<kBit>(a.spread[t], b.spread[t], upper);
    }
    return out;
  }
}

/// Stage one: each row's estimate and upper bound for every input, and the
/// largest estimate of each kPartRows rows. The estimates go to `estimate`, if
/// any; with kEstimate nothing else is written.
///
/// A task is kPartRows rows for kIn of the inputs, done by the waves that
/// share a row. A block does as many tasks as it has waves for.
template<int kPer, int kIn, bool kEstimate>
__launch_bounds__(256) __global__
    void BoundRows(const std::uint8_t* __restrict__ copy,
                   const InputGroup* __restrict__ input,
                   float* __restrict__ out, float* __restrict__ estimate,
                   unsigned long long* __restrict__ best, int rows, int groups,
                   int n, int waves) {
  using matrix_rows::LoadAt;
  using matrix_rows::Neighbour;
  constexpr int kSteps = kPartRows / kStepRows;
  // The sums of the waves that share a row.
  __shared__ float part[8][kSteps][kIn][2][kStepRows];
  const int lane = threadIdx.x % 32;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int crews = (n + kIn - 1) / kIn;  // that share the inputs
  const int tasks = blockDim.x / 32 / (waves * crews);
  const int task = wave / (waves * crews);
  const int crew = wave / waves % crews;
  const int mine = wave % waves;
  const int row0 = (blockIdx.x * tasks + task) * kPartRows;
  const std::uint32_t row_bytes = static_cast<std::uint32_t>(RowBytes(groups));

  // The lane's groups are those from g0 on that exist. Near the end of a row
  // it reads some of its neighbour's, which weigh nothing here.
  const int g0 = (mine * 32 + lane) * kPer;
  const int at = min(g0, groups - kPer);
  int q[kIn][kPer][4];
  float scale[kIn][kPer];
  float offset[kIn][kPer];
  float energy[kIn][kPer];
#pragma unroll
  for (int t = 0; t < kIn; ++t) {
    const int from = min(crew * kIn + t, n - 1);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const bool live = at + k >= g0;
      const InputGroup& x = input[from * groups + at + k];
      const int4 bytes = *reinterpret_cast<const int4*>(x.q);
      const float4 rest = *reinterpret_cast<const float4*>(&x.scale);
      q[t][k][0] = live ? bytes.x : 0;
      q[t][k][1] = live ? bytes.y : 0;
      q[t][k][2] = live ? bytes.z : 0;
      q[t][k][3] = live ? bytes.w : 0;
      scale[t][k] = rest.x;
      offset[t][k] = live ? rest.y : 0.0F;
      energy[t][k] = live ? rest.z : 0.0F;
    }
  }
  const std::uint32_t units = 5U * groups;
  const std::uint32_t unit0 = at / kUnitGroups;
  const std::uint32_t unit1 = (at + kPer - 1) / kUnitGroups;
  const int turn = kUnitGroups - at % kUnitGroups;  // groups of the first unit

  float top[kIn];
  int top_row[kIn];
#pragma unroll
  for (int t = 0; t < kIn; ++t) {
    top[t] = -INFINITY;
    top_row[t] = -1;
  }
  // Lane l < kStepRows finishes row l of a step.
  const auto finish = [&](int step, int t, float sum, float spread) {
    const int row = row0 + step * kStepRows + lane;
    const int to = crew * kIn + t;
    if (row >= rows || to >= n)
      return;
    const std::uint32_t slot = static_cast<std::uint32_t>(to) * rows + row;
    if (kEstimate || estimate != nullptr)
      estimate[slot] = sum;
    if (kEstimate)
      return;
    // The last factor covers float arithmetic. Here both sum terms stay
    // below 1,600 s with fewer than 30 roundings of 2^-24, 4e-4 of 8 s; in
    // the full head's row the terms stay below 480 s with up to 300
    // roundings, 1.1e-3 of 8 s.
    out[slot] = sum + sqrtf(spread) * 1.002F + 1e-6F;
    if (isfinite(sum) && sum > top[t]) {
      top[t] = sum;
      top_row[t] = row;
    }
  };

  for (int step = 0; step < kSteps; ++step) {
    uint4 codes[kStepRows];
    std::uint32_t more[kStepRows][2];
    std::uint32_t steps[kStepRows][2];
    float unit[kStepRows][2];
#pragma unroll
    for (int i = 0; i < kStepRows; ++i) {
      const std::uint32_t row = min(row0 + step * kStepRows + i, rows - 1);
      const std::uint32_t from = row * row_bytes;
      codes[i] = LoadAt<uint4>(copy, from + 4U * at);
      steps[i][0] = LoadAt<std::uint32_t>(copy, from + 4U * groups + at);
      unit[i][0] = LoadAt<float>(copy, from + units + 4U * unit0);
      if constexpr (kPer > 4) {
        more[i][0] = LoadAt<std::uint32_t>(copy, from + 4U * (at + 4));
        steps[i][1] = LoadAt<std::uint8_t>(copy, from + 4U * groups + at + 4);
        unit[i][1] = LoadAt<float>(copy, from + units + 4U * unit1);
      }
      if constexpr (kPer > 5) {
        more[i][1] = LoadAt<std::uint32_t>(copy, from + 4U * (at + 5));
        steps[i][1] |= LoadAt<std::uint8_t>(copy, from + 4U * groups + at + 5)
                       << 8;
      }
    }
    const auto row_sums = [&](int i) {
      RowSums<kIn> x;
#pragma unroll
      for (int t = 0; t < kIn; ++t) {
        x.sum[t] = 0.0F;
        x.spread[t] = 0.0F;
      }
      const std::uint32_t c[6] = {codes[i].x, codes[i].y, codes[i].z,
                                  codes[i].w, more[i][0], more[i][1]};
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        const std::uint32_t byte = steps[i][k / 4] >> (k % 4 * 8) & 0xFFU;
        const float size = (kPer == 4 || k < turn ? unit[i][0] : unit[i][1]) *
                           static_cast<float>(byte);
        const float square = size * size;
        const int c0 = static_cast<int>(c[k] & 0x03030303U);
        const int c1 = static_cast<int>(c[k] >> 2 & 0x03030303U);
        const int c2 = static_cast<int>(c[k] >> 4 & 0x03030303U);
        const int c3 = static_cast<int>(c[k] >> 6 & 0x03030303U);
#pragma unroll
        for (int t = 0; t < kIn; ++t) {
          int dot =
              __builtin_amdgcn_sudot4(true, q[t][k][0], false, c0, 0, false);
          dot =
              __builtin_amdgcn_sudot4(true, q[t][k][1], false, c1, dot, false);
          dot =
              __builtin_amdgcn_sudot4(true, q[t][k][2], false, c2, dot, false);
          dot =
              __builtin_amdgcn_sudot4(true, q[t][k][3], false, c3, dot, false);
          x.sum[t] +=
              size * (scale[t][k] * static_cast<float>(dot) - offset[t][k]);
          x.spread[t] += square * energy[t][k];
        }
      }
      return x;
    };
    RowSums<kIn> x = SumRows<kIn, kStepRows, 0>(row_sums, lane);
#pragma unroll
    for (int t = 0; t < kIn; ++t) {
      x.sum[t] += Neighbour<8>(x.sum[t]);
      x.sum[t] += Neighbour<16>(x.sum[t]);
      x.spread[t] += Neighbour<8>(x.spread[t]);
      x.spread[t] += Neighbour<16>(x.spread[t]);
    }
    if (lane < kStepRows) {
#pragma unroll
      for (int t = 0; t < kIn; ++t) {
        if (waves == 1) {
          finish(step, t, x.sum[t], x.spread[t]);
        } else {
          part[wave][step][t][0][lane] = x.sum[t];
          part[wave][step][t][1][lane] = x.spread[t];
        }
      }
    }
  }
  if (waves > 1) {
    __syncthreads();
    if (mine == 0 && lane < kStepRows) {
      for (int step = 0; step < kSteps; ++step) {
        for (int t = 0; t < kIn; ++t) {
          float sum = 0.0F;
          float spread = 0.0F;
          for (int w = 0; w < waves; ++w) {
            sum += part[wave + w][step][t][0][lane];
            spread += part[wave + w][step][t][1][lane];
          }
          finish(step, t, sum, spread);
        }
      }
    }
  }
  if (kEstimate || mine != 0 || row0 >= rows)
    return;
#pragma unroll
  for (int t = 0; t < kIn; ++t) {
    // Lanes from kStepRows on hold no row.
    unsigned long long key = top_row[t] < 0 ? 0ULL : Key(top[t], top_row[t]);
#pragma unroll
    for (int bit = kStepRows / 2; bit > 0; bit >>= 1)
      key = max(key, static_cast<unsigned long long>(__shfl_xor(key, bit, 32)));
    if (lane == 0 && crew * kIn + t < n)
      best[(crew * kIn + t) * Parts(rows) + row0 / kPartRows] = key;
  }
}

/// Launches it for `n` inputs; false for a copy beyond 32-bit offsets.
template<bool kEstimate>
bool LaunchBoundRows(const std::uint8_t* copy, const InputGroup* input,
                     float* out, float* estimate, unsigned long long* best,
                     int rows, int groups, int n, hipStream_t stream) {
  if (static_cast<std::uint64_t>(rows) * RowBytes(groups) > 0xFFFFFFFFULL)
    return false;
  const Deal deal = DealOf(groups);
  const int held = HeldInputs(deal.per);
  // A block has eight waves: very wide rows take the inputs in two launches.
  if (const int most = 8 / deal.waves * held; n > most)
    return LaunchBoundRows<kEstimate>(copy, input, out, estimate, best, rows,
                                      groups, most, stream) &&
           LaunchBoundRows<kEstimate>(
               copy, input + most * groups,
               out == nullptr ? nullptr
                              : out + static_cast<std::size_t>(most) * rows,
               estimate == nullptr
                   ? nullptr
                   : estimate + static_cast<std::size_t>(most) * rows,
               best == nullptr ? nullptr : best + most * Parts(rows), rows,
               groups, n - most, stream);
  const int crews = (n + held - 1) / held;
  const auto launch = [&]<int kPer, int kIn>() {
    // What a block of eight waves has room for.
    const int crew_waves = deal.waves * ((n + kIn - 1) / kIn);
    const int tasks = 8 / crew_waves;
    const int parts = static_cast<int>(Parts(rows));
    BoundRows<kPer, kIn, kEstimate>
        <<<(parts + tasks - 1) / tasks, 32 * crew_waves * tasks, 0, stream>>>(
            copy, input, out, estimate, best, rows, groups, n, deal.waves);
  };
  const auto with_inputs = [&]<int kPer>() {
    switch ((n + crews - 1) / crews) {
      case 1:
        return launch.template operator()<kPer, 1>();
      case 2:
        return launch.template operator()<kPer, 2>();
      case 3:
        return launch.template operator()<kPer, 3>();
      default:
        return launch.template operator()<kPer, HeldInputs(kPer)>();
    }
  };
  switch (deal.per) {
    case 4:
      with_inputs.template operator()<4>();
      break;
    case 5:
      with_inputs.template operator()<5>();
      break;
    default:
      with_inputs.template operator()<6>();
      break;
  }
  return hipGetLastError() == hipSuccess;
}

/// Lists the rows whose bound reaches a floor.
template<int n>
__launch_bounds__(256) __global__
    void ListRows(const float* __restrict__ bound, State* __restrict__ state,
                  int* __restrict__ list, int rows) {
  const int row = blockIdx.x * 256 + threadIdx.x;
  if (row >= rows)
    return;
  bool keep = false;
#pragma unroll
  for (int t = 0; t < n; ++t)
    keep |=
        !(bound[static_cast<std::size_t>(t) * rows + row] < state->below[t]);
  if (keep)
    list[atomicAdd(&state->listed, 1)] = row;
}

__global__ void Verdict(const State* __restrict__ state, int n,
                        Top* __restrict__ top,
                        std::uint32_t* __restrict__ token) {
  bool open = top->open != 0;
  for (int t = 0; t < n; ++t)
    open |= state->best[t] == 0;
  if (open) {
    top->computed = 0;
    top->open = 1;
  }
  for (int t = 0; t < n; ++t) {
    const int best = open ? -1 : KeyRow(state->best[t]);
    top->token[t] = best;
    if (token != nullptr)
      token[t] = open ? 0u : static_cast<std::uint32_t>(best);
  }
}

/// The full logits' tokens at or above a floor, and any token better than the
/// pass's best one.
__launch_bounds__(256) __global__
    void AuditLogits(const Top* __restrict__ top,
                     const float* __restrict__ logits, int rows, int n,
                     Audit* __restrict__ audit) {
  if (top->open != 0)
    return;
  const int t = blockIdx.y;
  const int first = blockIdx.x * 256 + threadIdx.x;
  if (first >= rows)
    return;
  const float* line = logits + static_cast<std::size_t>(t) * rows;
  const int token = top->token[t];
  const float value = line[first];
  if (value >= top->floor[t])
    atomicAdd(&audit->lost, 1ULL);
  if (isfinite(value) &&
      (value > line[token] || (value == line[token] && first < token)))
    atomicAdd(&audit->changed, 1ULL);
}
__launch_bounds__(256) __global__
    void AuditKept(const Top* __restrict__ top,
                   const float* __restrict__ logits, int rows, int n,
                   Audit* __restrict__ audit) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    atomicAdd(&audit->inputs, static_cast<unsigned long long>(n));
  if (top->open != 0)
    return;
  const int t = blockIdx.x;
  if (threadIdx.x == 0)
    atomicAdd(&audit->lost, static_cast<unsigned long long>(
                                -static_cast<long long>(top->count[t])));
  const int kept = min(top->count[t], kTop);
  for (int i = threadIdx.x; i < kept; i += 256) {
    const Entry& e = top->entries[t][i];
    if (__float_as_uint(e.logit) !=
        __float_as_uint(logits[static_cast<std::size_t>(t) * rows + e.token]))
      atomicAdd(&audit->changed, 1ULL);
  }
}

/// One block: the kept rows' values over their estimates.
__launch_bounds__(256) __global__
    void PlaceKept(const Top* __restrict__ top, float* __restrict__ logits) {
  if (top->open != 0)
    return;
  const int kept = min(top->count[0], kTop);
  for (int i = threadIdx.x; i < kept; i += 256)
    logits[top->entries[0][i].token] = top->entries[0][i].logit;
}

template<InputType kType>
void LaunchPrepare(const Input& input, int n, int groups, const Scratch& s,
                   State* state, hipStream_t stream) {
  PrepareInput<kType><<<1, 256, 0, stream>>>(input.data, input.stride, n,
                                             s.input, state, groups);
}
void Prepare(const Input& input, int n, int groups, const Scratch& s,
             State* state, hipStream_t stream) {
  switch (input.type) {
    case InputType::kF32:
      return LaunchPrepare<InputType::kF32>(input, n, groups, s, state, stream);
    case InputType::kF16:
      return LaunchPrepare<InputType::kF16>(input, n, groups, s, state, stream);
    case InputType::kQ8:
      return LaunchPrepare<InputType::kQ8>(input, n, groups, s, state, stream);
  }
}

}  // namespace

bool LaunchVerdict(const RowsPass& pass) {
  const auto s = Layout(pass.scratch, static_cast<std::size_t>(pass.rows));
  Verdict<<<1, 1, 0, pass.stream>>>(s.state, pass.n, pass.top, pass.token);
  return hipGetLastError() == hipSuccess;
}

}  // namespace detail

bool SupportedType(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return true;
    default:
      return false;
  }
}

std::size_t CopyBytes(std::size_t rows, int width) {
  return rows * detail::RowBytes(width / kGroup);
}

std::size_t ScratchBytes(std::size_t rows) {
  const auto s = detail::Layout(nullptr, rows);
  return reinterpret_cast<std::uintptr_t>(s.list + rows);
}

Memory Allocate(std::size_t rows, int width, std::size_t beside,
                const Device* device, int tops) {
  const auto padded = [](std::size_t bytes) {
    return (bytes + 255) & ~std::size_t{255};
  };
  const std::size_t copy = padded(CopyBytes(rows, width));
  const std::size_t scratch = padded(ScratchBytes(rows));
  const std::size_t top = padded(sizeof(Top) * static_cast<std::size_t>(tops));
  const std::size_t bytes = copy + scratch + top + 256 + 512;
  // A chip that shares the processor's memory takes the copy wherever it can
  // be had: free memory there says little, files in the page cache fill it.
  const Device real{RequiresLocalVram() ? &hipMemGetInfo : nullptr,
                    [](void** pointer, std::size_t size) {
                      return AllocateDevice(pointer, size);
                    }};
  if (device == nullptr)
    device = &real;
  std::size_t free = 0;
  std::size_t total = 0;
  void* base = nullptr;
  if ((device->free_bytes != nullptr &&
       (device->free_bytes(&free, &total) != hipSuccess ||
        !HeapFitsAboveReserve(free, bytes + beside))) ||
      device->allocate(&base, bytes) != hipSuccess || base == nullptr) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
    return {};
  }
  auto* p = static_cast<std::uint8_t*>(base);
  Memory memory;
  memory.bytes = bytes;
  memory.copy = p;
  memory.scratch = p + copy;
  memory.top = reinterpret_cast<Top*>(p + copy + scratch);
  memory.slack = reinterpret_cast<float*>(p + copy + scratch + top);
  memory.draw_top = reinterpret_cast<std::int32_t*>(memory.slack + 1);
  memory.list = reinterpret_cast<std::int32_t*>(p + copy + scratch + top + 256);
  return memory;
}

void Free(Memory* memory) {
  (void)hipFree(memory->copy);
  *memory = {};
}

const float* Bounds(const void* scratch, std::size_t rows) {
  return detail::Layout(const_cast<void*>(scratch), rows).bound;
}

bool Build(const void* head, core::GgmlType type, void* copy, int rows,
           int width, hipStream_t stream) {
  if (!head || !copy || !ValidShape(rows, width) || !SupportedType(type))
    return false;
  detail::BuildCopy<<<(rows + 7) / 8, 256, 0, stream>>>(
      head, type, static_cast<std::uint8_t*>(copy), rows, width);
  return hipGetLastError() == hipSuccess;
}

bool LaunchBounds(const void* copy, const Input& input, int rows, int n,
                  int width, void* scratch, hipStream_t stream,
                  float* estimates) {
  if (!copy || !input.data || !scratch || !ValidShape(rows, width))
    return false;
  const auto s = detail::Layout(scratch, static_cast<std::size_t>(rows));
  const int groups = width / kGroup;
  if (n < 1 || n > kInputs)
    return false;
  detail::Prepare(input, n, groups, s, s.state, stream);
  return detail::LaunchBoundRows<false>(static_cast<const std::uint8_t*>(copy),
                                        s.input, s.bound, estimates, s.best,
                                        rows, groups, n, stream);
}

bool LaunchPlace(const Top* top, float* logits, hipStream_t stream) {
  detail::PlaceKept<<<1, 256, 0, stream>>>(top, logits);
  return hipGetLastError() == hipSuccess;
}

bool LaunchList(int rows, int n, void* scratch, hipStream_t stream) {
  const auto s = detail::Layout(scratch, static_cast<std::size_t>(rows));
  return detail::ForInputs(n, [&](auto inputs) {
    detail::ListRows<decltype(inputs)::value>
        <<<(rows + 255) / 256, 256, 0, stream>>>(s.bound, s.state, s.list,
                                                 rows);
    return hipGetLastError() == hipSuccess;
  });
}

bool LaunchEstimate(const void* copy, const Input& input, float* logits,
                    int rows, int width, void* scratch, hipStream_t stream) {
  if (!copy || !input.data || !logits || !scratch || !ValidShape(rows, width))
    return false;
  const auto s = detail::Layout(scratch, 0);
  const int groups = width / kGroup;
  detail::Prepare(input, 1, groups, s, nullptr, stream);
  return detail::LaunchBoundRows<true>(static_cast<const std::uint8_t*>(copy),
                                       s.input, nullptr, logits, nullptr, rows,
                                       groups, 1, stream);
}

bool LaunchAudit(const Top* top, const float* logits, int rows, int n,
                 Audit* audit, hipStream_t stream) {
  if (!top || !logits || !audit || n < 1 || n > kInputs)
    return false;
  detail::AuditLogits<<<dim3((rows + 255) / 256, n), 256, 0, stream>>>(
      top, logits, rows, n, audit);
  detail::AuditKept<<<n, 256, 0, stream>>>(top, logits, rows, n, audit);
  return hipGetLastError() == hipSuccess;
}

}  // namespace superroc::hip::split_head
