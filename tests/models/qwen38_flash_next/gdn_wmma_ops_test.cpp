// Unit check of the chunked F16 recurrence (GdnWmmaRecurrence) against the
// row-split GatedDeltaNet path that writes the same unnormalized rows, plus a
// microbenchmark of the two over long prompt passes.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

// The model's linear-attention geometry: 16 key heads, a 128-wide state and
// a kernel-4 causal convolution. The value heads vary per case.
constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;
constexpr float kEps = 1e-6F;

// Sentinel floats kept behind every buffer a call may write.
constexpr std::size_t kGuard = 32;
constexpr std::uint32_t kPoison = 0xFFFFFFFFU;

// Fails the run at the end, after every case has printed its line.
int g_failures = 0;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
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
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale, float offset = 0.0F) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = offset +
            scale *
                static_cast<float>(
                    static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                32768.0F;
  }
  return values;
}

// Uniform in [-1, 1).
float Unit(std::uint32_t* state) noexcept {
  return static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  if (source.size() * sizeof(float) != destination->bytes())
    throw std::runtime_error("upload size mismatch");
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

// Uploads the leading rows of a buffer that carries sentinel floats behind
// them, or a prefix of a scratch buffer.
void UploadFloats(float* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination, source.data(), source.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload rows");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  if (count > source->bytes() / sizeof(float))
    throw std::runtime_error("invalid test download size");
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

void Poison(HipBuffer<float>* buffer) {
  CheckHip(hipMemset(buffer->get(), 0xFF, buffer->bytes()), "poison");
}

void PoisonRange(HipBuffer<float>* buffer, std::size_t first,
                 std::size_t count) {
  if ((first + count) * sizeof(float) > buffer->bytes())
    throw std::runtime_error("invalid poison range");
  CheckHip(hipMemset(buffer->get() + first, 0xFF, count * sizeof(float)),
           "poison range");
}

// The live rows carry `initial`; the sentinel tail stays poisoned.
void ResetState(HipBuffer<float>* buffer, const std::vector<float>& initial) {
  Poison(buffer);
  UploadFloats(buffer->get(), initial);
}

bool GuardIntact(const std::vector<float>& values, std::size_t live) {
  if (values.size() < live + kGuard)
    return false;
  for (std::size_t i = live; i < live + kGuard; ++i) {
    if (std::memcmp(&values[i], &kPoison, sizeof(kPoison)) != 0)
      return false;
  }
  return true;
}

bool SameBytes(const std::vector<float>& left, const std::vector<float>& right,
               std::size_t count) {
  return left.size() >= count && right.size() >= count &&
         std::memcmp(left.data(), right.data(), count * sizeof(float)) == 0;
}

struct Inputs {
  std::uint32_t v_heads = 0;
  std::uint32_t n = 0;
  std::uint32_t channels = 0;
  std::vector<float> conv;        // [n][channels], the convolved q | k | v
  std::vector<float> alpha_beta;  // [n][alpha(v_heads) | beta(v_heads)]
  std::vector<float> a;           // [v_heads]
  std::vector<float> dt;          // [v_heads]
  std::vector<float> norm_w;      // [kDim]
  std::vector<float> z;           // [n][v_heads * kDim]
  std::vector<float> state;       // [v_heads][kDim][kDim]
};

std::size_t RawCount(const Inputs& in) {
  return static_cast<std::size_t>(in.n) * in.v_heads * kDim;
}

std::size_t ConvCount(const Inputs& in) {
  return static_cast<std::size_t>(in.n) * in.channels;
}

Inputs MakeInputs(std::uint32_t v_heads, std::uint32_t n, bool zero_state) {
  Inputs in;
  in.v_heads = v_heads;
  in.n = n;
  in.channels = (2 * kKHeads + v_heads) * kDim;
  in.conv = MakeValues(ConvCount(in), 0x1234ABCDU, 0.5F);
  in.z = MakeValues(RawCount(in), 0x0BADF00DU, 1.0F);
  in.a.assign(v_heads, 0.0F);
  in.dt.assign(v_heads, 0.0F);
  std::uint32_t head_seed = 0xBADC0FFEU;
  for (std::uint32_t h = 0; h < v_heads; ++h) {
    in.a[h] = -1.5F + Unit(&head_seed);
    in.dt[h] = Unit(&head_seed);
  }
  in.norm_w.assign(kDim, 1.0F);
  std::uint32_t norm_seed = 0x600DCAFEU;
  for (std::uint32_t i = 0; i < kDim; ++i)
    in.norm_w[i] = 1.0F + 0.15F * Unit(&norm_seed);
  // Gates span a fast decay (alpha near -10) up to a near-one decay, so the
  // state stays bounded over thousands of rows.
  in.alpha_beta.assign(static_cast<std::size_t>(n) * 2 * v_heads, 0.0F);
  std::uint32_t row_seed = 0x2468ACE0U;
  for (std::uint32_t t = 0; t < n; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * 2 * v_heads;
    for (std::uint32_t h = 0; h < v_heads; ++h) {
      const float alpha_u = Unit(&row_seed);
      const float beta_u = Unit(&row_seed);
      in.alpha_beta[row + h] =
          -8.0F + 10.0F * static_cast<float>(h % 8) / 7.0F + 2.0F * alpha_u;
      in.alpha_beta[row + v_heads + h] = 3.0F * beta_u;
    }
  }
  const std::size_t state_count =
      static_cast<std::size_t>(v_heads) * kDim * kDim;
  if (zero_state) {
    in.state.assign(state_count, 0.0F);
  } else {
    in.state = MakeValues(state_count, 0x13579BDFU, 0.1F);
  }
  return in;
}

// Everything today's path needs for one pass over the convolved rows.
struct ReferenceBuffers {
  explicit ReferenceBuffers(const Inputs& in)
      : qkv(ConvCount(in)),
        z(in.z.size()),
        alpha_beta(in.alpha_beta.size()),
        conv_w(static_cast<std::size_t>(in.channels) * kKernel),
        a(in.a.size()),
        dt(in.dt.size()),
        norm_w(in.norm_w.size()),
        conv_state(static_cast<std::size_t>(kKernel - 1) * in.channels),
        conv_scratch((static_cast<std::size_t>(in.n) + kKernel) * in.channels),
        qn(static_cast<std::size_t>(in.n) * kKHeads * kDim),
        kn(static_cast<std::size_t>(in.n) * kKHeads * kDim),
        raw(RawCount(in) + kGuard),
        state(in.state.size() + kGuard),
        out(RawCount(in)) {
    Upload(&qkv, in.conv);
    Upload(&z, in.z);
    Upload(&alpha_beta, in.alpha_beta);
    Upload(&conv_w, MakeValues(static_cast<std::size_t>(in.channels) * kKernel,
                               0xDEADBEEFU, 0.5F));
    Upload(&a, in.a);
    Upload(&dt, in.dt);
    Upload(&norm_w, in.norm_w);
    Upload(&conv_state,
           std::vector<float>(
               static_cast<std::size_t>(kKernel - 1) * in.channels, 0.0F));
    // The convolved rows the recurrence consumes.
    UploadFloats(conv_scratch.get(), in.conv);
  }

  // Poison the rows the pass writes; `state` is loaded afterwards.
  void PoisonOutputs() {
    Poison(&raw);
    Poison(&out);
  }

  void Launch(const Inputs& in, hipStream_t stream) {
    q::GatedDeltaNet(qkv.get(), in.channels, z.get(), in.v_heads * kDim,
                     alpha_beta.get(), conv_w.get(), a.get(), dt.get(),
                     norm_w.get(), conv_state.get(), conv_scratch.get(),
                     qn.get(), kn.get(), raw.get(), state.get(), out.get(),
                     nullptr, {}, {}, in.n, kKHeads, in.v_heads, kDim, kKernel,
                     /*row_split=*/true, /*convolved=*/true, kEps, stream);
  }

  void Run(const Inputs& in, hipStream_t stream) {
    Launch(in, stream);
    CheckHip(hipDeviceSynchronize(), "reference synchronization");
  }

  HipBuffer<float> qkv, z, alpha_beta, conv_w, a, dt, norm_w, conv_state,
      conv_scratch, qn, kn, raw, state, out;
};

// Everything the chunked recurrence needs for the same rows.
struct WmmaBuffers {
  explicit WmmaBuffers(const Inputs& in)
      : conv(ConvCount(in)),
        alpha_beta(in.alpha_beta.size()),
        a(in.a.size()),
        dt(in.dt.size()),
        state(in.state.size() + kGuard),
        raw(RawCount(in) + kGuard) {
    Upload(&conv, in.conv);
    Upload(&alpha_beta, in.alpha_beta);
    Upload(&a, in.a);
    Upload(&dt, in.dt);
  }

  // `rows` rows starting at row `first`, on the state as it stands.
  bool Launch(std::uint32_t rows, std::uint32_t first,
              q::GdnCheckpoint checkpoint, q::GdnCheckpoint checkpoint2,
              const Inputs& in, hipStream_t stream) {
    const std::size_t offset = first;
    const float* conv_rows = conv.get() + offset * in.channels;
    const float* gate_rows = alpha_beta.get() + offset * 2 * in.v_heads;
    float* raw_rows = raw.get() + offset * in.v_heads * kDim;
    return q::GdnWmmaRecurrence(
        conv_rows, gate_rows, a.get(), dt.get(), state.get(), raw_rows, rows,
        kKHeads, in.v_heads, kDim, kEps, checkpoint, checkpoint2, 1, stream);
  }

  bool Run(std::uint32_t rows, std::uint32_t first, q::GdnCheckpoint checkpoint,
           q::GdnCheckpoint checkpoint2, const Inputs& in, hipStream_t stream) {
    const bool taken = Launch(rows, first, checkpoint, checkpoint2, in, stream);
    CheckHip(hipDeviceSynchronize(), "recurrence synchronization");
    return taken;
  }

  HipBuffer<float> conv, alpha_beta, a, dt, state, raw;
};

struct Metrics {
  double state_rel = 0.0;
  double raw_rel_max = 0.0;
  double raw_rel_p999 = 0.0;
  std::size_t nonfinite = 0;
};

// Row error of one (token, head) group: the largest absolute difference over
// the larger of the group's own magnitude and 1e-6.
double RowError(const std::vector<float>& reference,
                const std::vector<float>& candidate, std::size_t base,
                double floor) {
  double scale = std::max(floor, 1e-6);
  double diff = 0.0;
  for (std::size_t i = 0; i < kDim; ++i) {
    const double expected = static_cast<double>(reference[base + i]);
    const double actual = static_cast<double>(candidate[base + i]);
    scale = std::max(scale, std::abs(expected));
    if (!std::isfinite(actual)) {
      diff = std::numeric_limits<double>::infinity();
      continue;
    }
    diff = std::max(diff, OrInf(std::abs(actual - expected)));
  }
  return diff / scale;
}

Metrics Measure(const Inputs& in, const std::vector<float>& ref_raw,
                const std::vector<float>& raw,
                const std::vector<float>& ref_state,
                const std::vector<float>& state) {
  const std::size_t raw_count = RawCount(in);
  const std::size_t state_count = in.state.size();
  Metrics metrics;
  for (std::size_t i = 0; i < raw_count; ++i)
    if (!std::isfinite(raw[i]))
      ++metrics.nonfinite;
  for (std::size_t i = 0; i < state_count; ++i)
    if (!std::isfinite(state[i]))
      ++metrics.nonfinite;

  double state_scale = 0.0;
  double state_diff = 0.0;
  for (std::size_t i = 0; i < state_count; ++i) {
    const double expected = static_cast<double>(ref_state[i]);
    const double actual = static_cast<double>(state[i]);
    state_scale = std::max(state_scale, std::abs(expected));
    if (!std::isfinite(actual)) {
      state_diff = std::numeric_limits<double>::infinity();
      continue;
    }
    state_diff = std::max(state_diff, OrInf(std::abs(actual - expected)));
  }
  if (state_scale > 0.0) {
    metrics.state_rel = state_diff / state_scale;
  } else {
    metrics.state_rel =
        state_diff > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  }

  // Rows whose own magnitude is far below the output's RMS (fast-decay
  // heads) are measured against that RMS: F16 operands carry an error
  // relative to the operand norms, not to a small result.
  double ref_ss = 0.0;
  for (std::size_t i = 0; i < raw_count; ++i)
    ref_ss += static_cast<double>(ref_raw[i]) * ref_raw[i];
  const double ref_rms =
      raw_count ? std::sqrt(ref_ss / static_cast<double>(raw_count)) : 0.0;
  const std::size_t groups = static_cast<std::size_t>(in.n) * in.v_heads;
  std::vector<double> errors;
  errors.reserve(groups);
  for (std::size_t group = 0; group < groups; ++group)
    errors.push_back(RowError(ref_raw, raw, group * kDim, ref_rms));
  std::sort(errors.begin(), errors.end());
  metrics.raw_rel_max = errors.back();
  // Nearest-rank 99.9th percentile of the sorted row errors.
  const std::size_t rank =
      std::min(errors.size(), static_cast<std::size_t>(std::ceil(
                                  0.999 * static_cast<double>(errors.size()))));
  metrics.raw_rel_p999 = errors[rank == 0 ? 0 : rank - 1];
  return metrics;
}

void ReportGuard(const char* context, std::uint32_t v_heads, std::uint32_t n,
                 bool ok) {
  if (ok)
    return;
  std::printf("GDNW-GUARD vh=%u n=%u %s FAIL\n", v_heads, n, context);
  ++g_failures;
}

void AccuracyCase(std::uint32_t v_heads, std::uint32_t n, bool zero_state,
                  hipStream_t stream) {
  const Inputs in = MakeInputs(v_heads, n, zero_state);
  const std::size_t raw_count = RawCount(in);
  const std::size_t state_count = in.state.size();

  ReferenceBuffers reference(in);
  reference.PoisonOutputs();
  ResetState(&reference.state, in.state);
  reference.Run(in, stream);
  const std::vector<float> ref_raw =
      Download(&reference.raw, raw_count + kGuard);
  const std::vector<float> ref_state =
      Download(&reference.state, state_count + kGuard);

  WmmaBuffers wmma(in);
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  const bool taken = wmma.Run(n, 0, {}, {}, in, stream);
  const std::vector<float> raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> state = Download(&wmma.state, state_count + kGuard);

  const Metrics metrics = Measure(in, ref_raw, raw, ref_state, state);
  std::printf(
      "GDNW vh=%u n=%u state_rel=%.3e raw_rel_max=%.3e raw_rel_p999=%.3e "
      "nonfinite=%zu\n",
      v_heads, n, metrics.state_rel, metrics.raw_rel_max, metrics.raw_rel_p999,
      metrics.nonfinite);

  if (!taken) {
    std::printf("GDNW-CALL vh=%u n=%u refused the shape\n", v_heads, n);
    ++g_failures;
  }
  ReportGuard(
      "reference", v_heads, n,
      GuardIntact(ref_raw, raw_count) && GuardIntact(ref_state, state_count));
  ReportGuard("recurrence", v_heads, n,
              GuardIntact(raw, raw_count) && GuardIntact(state, state_count));
  if (metrics.nonfinite > 0 || metrics.state_rel > 5e-3 ||
      metrics.raw_rel_p999 > 2e-2 || metrics.raw_rel_max > 6e-2)
    ++g_failures;
}

void ReportBit(const char* name, bool ok) {
  std::printf("GDNW-BIT %s %s\n", name, ok ? "ok" : "FAIL");
  if (!ok)
    ++g_failures;
}

// Bit properties of the chunked recurrence: splitting the rows, capturing a
// state mid-pass and repeating a pass must not move a single byte.
void BitProperties(hipStream_t stream) {
  constexpr std::uint32_t kHeads = 32;
  constexpr std::uint32_t kRows = 300;
  constexpr std::uint32_t kSplit = 160;
  const Inputs in = MakeInputs(kHeads, kRows, false);
  const std::size_t raw_count = RawCount(in);
  const std::size_t state_count = in.state.size();
  const std::size_t row_floats = static_cast<std::size_t>(kHeads) * kDim;

  WmmaBuffers wmma(in);
  HipBuffer<float> first_capture(state_count + kGuard);
  HipBuffer<float> second_capture(state_count + kGuard);

  // Baseline: one call over every row.
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  bool taken = wmma.Run(kRows, 0, {}, {}, in, stream);
  const std::vector<float> base_raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> base_state =
      Download(&wmma.state, state_count + kGuard);
  taken = taken && GuardIntact(base_raw, raw_count) &&
          GuardIntact(base_state, state_count);

  // split32: 300 rows at once against 160 rows then 140 rows on the same
  // state buffer.
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  bool split = wmma.Run(kSplit, 0, {}, {}, in, stream);
  PoisonRange(&wmma.raw, static_cast<std::size_t>(kSplit) * row_floats,
              (kRows - kSplit) * row_floats + kGuard);
  split = split && wmma.Run(kRows - kSplit, kSplit, {}, {}, in, stream);
  const std::vector<float> split_raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> split_state =
      Download(&wmma.state, state_count + kGuard);
  split = split && SameBytes(split_raw, base_raw, raw_count) &&
          SameBytes(split_state, base_state, state_count) &&
          GuardIntact(split_raw, raw_count) &&
          GuardIntact(split_state, state_count);
  ReportBit("split32", split);

  // capture: a checkpoint at row e freezes the state of an e-row pass and
  // leaves the full pass untouched.
  constexpr std::uint32_t kBoundaries[] = {7, 31, 32, 33, 299};
  std::vector<float> boundary_state[5];
  bool capture = taken;
  for (std::size_t i = 0; i < 5; ++i) {
    const std::uint32_t rows = kBoundaries[i];
    Poison(&wmma.raw);
    ResetState(&wmma.state, in.state);
    Poison(&first_capture);
    bool ok = wmma.Run(kRows, 0, {first_capture.get(), nullptr, rows}, {}, in,
                       stream);
    const std::vector<float> pass_raw = Download(&wmma.raw, raw_count + kGuard);
    const std::vector<float> pass_state =
        Download(&wmma.state, state_count + kGuard);
    const std::vector<float> captured =
        Download(&first_capture, state_count + kGuard);
    Poison(&wmma.raw);
    ResetState(&wmma.state, in.state);
    ok = ok && wmma.Run(rows, 0, {}, {}, in, stream);
    boundary_state[i] = Download(&wmma.state, state_count + kGuard);
    // A capture must not change the pass (memcmp below). The captured state
    // itself is checked against an e-row pass to a few F32 ulps: it is
    // formed by a separate product, and resumes chunk from the capture row
    // anyway, so last-bit identity buys nothing.
    double cap_err = 0.0;
    double cap_max = 0.0;
    for (std::size_t k = 0; k < state_count; ++k) {
      cap_err =
          std::max(cap_err, OrInf(std::abs(static_cast<double>(captured[k]) -
                                           boundary_state[i][k])));
      cap_max = std::max(cap_max,
                         std::abs(static_cast<double>(boundary_state[i][k])));
    }
    ok = ok && std::isfinite(cap_err) && cap_err <= 1e-6 * cap_max &&
         SameBytes(pass_raw, base_raw, raw_count) &&
         SameBytes(pass_state, base_state, state_count) &&
         GuardIntact(captured, state_count) &&
         GuardIntact(pass_raw, raw_count) &&
         GuardIntact(pass_state, state_count);
    double cap_diff = 0.0;
    double cap_ref = 0.0;
    std::size_t cap_count = 0;
    for (std::size_t k = 0; k < state_count; ++k) {
      const double d =
          std::abs(static_cast<double>(captured[k]) - boundary_state[i][k]);
      cap_ref = std::max(cap_ref,
                         std::abs(static_cast<double>(boundary_state[i][k])));
      if (OrInf(d) > cap_diff)
        cap_diff = OrInf(d);
      if (std::memcmp(&captured[k], &boundary_state[i][k], 4) != 0)
        ++cap_count;
    }
    std::printf(
        "GDNW-BIT-DETAIL capture e=%u differing=%zu max_abs=%.3e "
        "max_ref=%.3e\n",
        rows, cap_count, cap_diff, cap_ref);
    std::printf(
        "GDNW-BIT-DETAIL capture e=%u taken=%d state=%d raw_same=%d "
        "state_same=%d guards=%d\n",
        rows, static_cast<int>(ok),
        static_cast<int>(SameBytes(captured, boundary_state[i], state_count)),
        static_cast<int>(SameBytes(pass_raw, base_raw, raw_count)),
        static_cast<int>(SameBytes(pass_state, base_state, state_count)),
        static_cast<int>(GuardIntact(captured, state_count) &&
                         GuardIntact(pass_raw, raw_count) &&
                         GuardIntact(pass_state, state_count)));
    capture = capture && ok;
  }

  // Two captures in one scan: the later boundary first, the earlier second.
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  Poison(&first_capture);
  Poison(&second_capture);
  bool dual = wmma.Run(kRows, 0, {first_capture.get(), nullptr, 33},
                       {second_capture.get(), nullptr, 7}, in, stream);
  const std::vector<float> dual_raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> dual_state =
      Download(&wmma.state, state_count + kGuard);
  const std::vector<float> dual_first =
      Download(&first_capture, state_count + kGuard);
  const std::vector<float> dual_second =
      Download(&second_capture, state_count + kGuard);
  const auto close = [&](const std::vector<float>& got,
                         const std::vector<float>& want) {
    double err = 0.0;
    double mag = 0.0;
    for (std::size_t k = 0; k < state_count; ++k) {
      err =
          std::max(err, OrInf(std::abs(static_cast<double>(got[k]) - want[k])));
      mag = std::max(mag, std::abs(static_cast<double>(want[k])));
    }
    return std::isfinite(err) && err <= 1e-6 * mag;
  };
  dual = dual && close(dual_first, boundary_state[3]) &&
         close(dual_second, boundary_state[0]) &&
         SameBytes(dual_raw, base_raw, raw_count) &&
         SameBytes(dual_state, base_state, state_count) &&
         GuardIntact(dual_first, state_count) &&
         GuardIntact(dual_second, state_count) &&
         GuardIntact(dual_raw, raw_count) &&
         GuardIntact(dual_state, state_count);
  std::printf(
      "GDNW-BIT-DETAIL dual first=%d second=%d raw=%d state=%d\n",
      static_cast<int>(SameBytes(dual_first, boundary_state[3], state_count)),
      static_cast<int>(SameBytes(dual_second, boundary_state[0], state_count)),
      static_cast<int>(SameBytes(dual_raw, base_raw, raw_count)),
      static_cast<int>(SameBytes(dual_state, base_state, state_count)));
  ReportBit("capture", capture && dual);

  // repeat: the same pass twice gives the same bytes.
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  bool repeat = wmma.Run(kRows, 0, {}, {}, in, stream);
  const std::vector<float> repeat_raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> repeat_state =
      Download(&wmma.state, state_count + kGuard);
  Poison(&wmma.raw);
  ResetState(&wmma.state, in.state);
  repeat = repeat && wmma.Run(kRows, 0, {}, {}, in, stream);
  const std::vector<float> again_raw = Download(&wmma.raw, raw_count + kGuard);
  const std::vector<float> again_state =
      Download(&wmma.state, state_count + kGuard);
  repeat = repeat && SameBytes(repeat_raw, again_raw, raw_count) &&
           SameBytes(repeat_state, again_state, state_count) &&
           SameBytes(again_raw, base_raw, raw_count) &&
           SameBytes(again_state, base_state, state_count) &&
           GuardIntact(again_raw, raw_count) &&
           GuardIntact(again_state, state_count);
  ReportBit("repeat", repeat);
}

int RunDefault(hipStream_t stream) {
  for (const std::uint32_t n : {7U, 31U, 32U, 33U, 300U, 2048U})
    AccuracyCase(32, n, false, stream);
  for (const std::uint32_t n : {33U, 300U})
    AccuracyCase(48, n, false, stream);
  AccuracyCase(32, 300, true, stream);
  BitProperties(stream);
  return g_failures == 0 ? 0 : 1;
}

// Median over seven timings of three back-to-back calls, reported per call.
// `prepare` runs before each timing, outside the measured region.
template<typename Prepare, typename Callable>
float MedianCallMs(hipStream_t stream, hipEvent_t begin, hipEvent_t end,
                   Prepare&& prepare, Callable&& call) {
  std::array<float, 7> times{};
  for (float& ms : times) {
    prepare();
    CheckHip(hipEventRecord(begin, stream), "begin event");
    for (int rep = 0; rep < 3; ++rep)
      call();
    CheckHip(hipEventRecord(end, stream), "end event");
    CheckHip(hipEventSynchronize(end), "timing");
    CheckHip(hipEventElapsedTime(&ms, begin, end), "elapsed");
    ms /= 3.0F;
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int RunBench(hipStream_t stream) {
  hipEvent_t begin = nullptr;
  hipEvent_t end = nullptr;
  CheckHip(hipEventCreate(&begin), "begin event");
  CheckHip(hipEventCreate(&end), "end event");
  for (const std::uint32_t v_heads : {32U, 48U}) {
    for (const std::uint32_t n : {4096U, 8192U}) {
      const Inputs in = MakeInputs(v_heads, n, false);
      {
        ReferenceBuffers reference(in);
        const auto prepare = [&] { ResetState(&reference.state, in.state); };
        const auto call = [&] { reference.Launch(in, stream); };
        const float ms = MedianCallMs(stream, begin, end, prepare, call);
        std::printf("BENCH ref vh=%u n=%u ms=%.3f\n", v_heads, n, ms);
      }
      {
        WmmaBuffers wmma(in);
        bool taken = true;
        const auto prepare = [&] { ResetState(&wmma.state, in.state); };
        const auto call = [&] {
          taken = taken && wmma.Launch(n, 0, {}, {}, in, stream);
        };
        const float ms = MedianCallMs(stream, begin, end, prepare, call);
        const double bytes = static_cast<double>(n) * in.channels * 4.0 +
                             static_cast<double>(n) * v_heads * kDim * 4.0 +
                             2.0 * v_heads * kDim * kDim * 4.0;
        const double gbps = bytes / (static_cast<double>(ms) * 1e-3) / 1.0e9;
        std::printf("BENCH wmma vh=%u n=%u ms=%.3f gbps=%.1f\n", v_heads, n, ms,
                    gbps);
        if (!taken) {
          std::printf("BENCH wmma vh=%u n=%u refused the shape\n", v_heads, n);
          ++g_failures;
        }
      }
    }
  }
  CheckHip(hipEventDestroy(begin), "free begin");
  CheckHip(hipEventDestroy(end), "free end");
  return g_failures == 0 ? 0 : 1;
}

// The epilogue done inside the matrix recurrence against the separate launch:
// same F16 rows (packed or padded) up to rounding, same state and checkpoint.
void EpilogueCase(std::uint32_t v_heads, std::uint32_t n, std::uint32_t pad,
                  hipStream_t stream) {
  const Inputs in = MakeInputs(v_heads, n, false);
  const std::size_t row = static_cast<std::size_t>(v_heads) * kDim;
  const std::size_t stride = row + pad;
  ReferenceBuffers separate(in);
  ReferenceBuffers fused(in);
  HipBuffer<float> saved(in.state.size());
  HipBuffer<float> saved_fused(in.state.size());
  HipBuffer<__half> want(static_cast<std::size_t>(n) * row);
  HipBuffer<__half> got(static_cast<std::size_t>(n) * stride);
  CheckHip(hipMemset(got.get(), 0xA5, got.bytes()), "poison rows");
  ResetState(&separate.state, in.state);
  ResetState(&fused.state, in.state);
  const std::uint32_t mark = n - 5;
  const auto run = [&](ReferenceBuffers& b, __half* half, float* save) {
    q::GatedDeltaNet(
        b.qkv.get(), in.channels, b.z.get(), row, b.alpha_beta.get(),
        b.conv_w.get(), b.a.get(), b.dt.get(), b.norm_w.get(),
        b.conv_state.get(), b.conv_scratch.get(), b.qn.get(), b.kn.get(),
        b.raw.get(), b.state.get(), b.out.get(), nullptr, {}, {}, in.n, kKHeads,
        v_heads, kDim, kKernel, true, true, kEps, stream, half,
        q::GdnCheckpoint{save, nullptr, mark}, half != nullptr ? stride : 0);
  };
  run(separate, nullptr, saved.get());
  q::NarrowActivations(separate.out.get(), want.get(), false,
                       static_cast<std::size_t>(n) * row, stream);
  run(fused, got.get(), saved_fused.get());
  CheckHip(hipStreamSynchronize(stream), "epilogue synchronization");
  const auto bytes = [](void* data, std::size_t count) {
    std::vector<std::byte> host(count);
    CheckHip(hipMemcpy(host.data(), data, count, hipMemcpyDeviceToHost),
             "epilogue download");
    return host;
  };
  const auto a = bytes(want.get(), want.bytes());
  const auto b = bytes(got.get(), got.bytes());
  // Both launches evaluate one expression, but the compiler may order its
  // products differently: allow the last F16 bit, on few elements.
  std::size_t rounded = 0;
  std::size_t wrong = 0;
  const auto code = [](const std::vector<std::byte>& rows, std::size_t at) {
    std::int16_t bits = 0;
    std::memcpy(&bits, &rows[at * 2], sizeof(bits));
    return bits < 0 ? -(bits & 0x7FFF) : static_cast<int>(bits);
  };
  for (std::size_t t = 0; t < n; ++t)
    for (std::size_t i = 0; i < row; ++i) {
      const int steps =
          std::abs(code(a, t * row + i) - code(b, t * stride + i));
      rounded += steps == 1 ? 1U : 0U;
      wrong += steps > 1 ? 1U : 0U;
    }
  const std::size_t state_bytes = in.state.size() * sizeof(float);
  const bool state = bytes(separate.state.get(), state_bytes) ==
                     bytes(fused.state.get(), state_bytes);
  const bool checkpoint =
      bytes(saved.get(), state_bytes) == bytes(saved_fused.get(), state_bytes);
  std::printf(
      "GDNW-EPILOGUE vh=%u n=%u pad=%u rounded=%zu wrong=%zu state=%d "
      "mark=%d\n",
      v_heads, n, pad, rounded, wrong, state ? 1 : 0, checkpoint ? 1 : 0);
  if (wrong != 0 || rounded * 1000 > n * row || !state || !checkpoint)
    ++g_failures;
}

int RunEpilogue(hipStream_t stream) {
  for (const std::uint32_t v_heads : {32U, 48U})
    for (const std::uint32_t n : {64U, 71U, 1000U, 2048U})
      EpilogueCase(v_heads, n, n % 2U == 0 ? 32U : 0U, stream);
  return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreate(&stream), "stream");
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    // The recurrence form of GatedDeltaNet is read once per process: the
    // row-split form is the reference of the default run, the matrix form
    // is what the epilogue run needs.
    const bool epilogue = argc > 1 && std::strcmp(argv[1], "--epilogue") == 0;
    (void)setenv("SUPERROC_FN_GDN_WMMA", epilogue ? "1" : "0", 1);
    const int status = bench      ? RunBench(stream)
                       : epilogue ? RunEpilogue(stream)
                                  : RunDefault(stream);
    CheckHip(hipStreamDestroy(stream), "free stream");
    return status;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
