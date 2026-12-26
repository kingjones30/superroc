// The two-stage output head against a full one: the tokens it keeps, their
// values, the bound behind it for every weight format and input form, capped
// logits, and the passes it must refuse.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/core/hip/split_head.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/core/hip/split_head_rows.hpp"
#include "src/models/qwen/hip/kernels/gemv_head_row.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"
#include "tests/testing/kept_row.hpp"
#include "tests/testing/step_set.hpp"

namespace sh = superroc::hip::split_head;
using superroc::core::GgmlType;

namespace {

constexpr int kVocab = 262144;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Random {
  std::uint64_t state;
  std::uint32_t operator()() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<std::uint32_t>(z >> 32);
  }
  float Normal() {
    double sum = 0.0;
    for (int i = 0; i < 12; ++i)
      sum += (*this)() / 4294967296.0;
    return static_cast<float>(sum - 6.0);
  }
};

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(count) {
    Require(hipMalloc(&data_, std::max<std::size_t>(1, count) * sizeof(T)) ==
                hipSuccess,
            "device allocation");
  }
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
    Write(host.data(), host.size());
  }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Write(const T* host, std::size_t count, std::size_t at = 0) {
    Require(hipMemcpy(data_ + at, host, count * sizeof(T),
                      hipMemcpyHostToDevice) == hipSuccess,
            "upload");
  }
  [[nodiscard]] std::vector<T> Read(std::size_t count = 0) const {
    std::vector<T> host(count == 0 ? count_ : count);
    Require(hipMemcpy(host.data(), data_, host.size() * sizeof(T),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "download");
    return host;
  }
  [[nodiscard]] T* data() const { return data_; }

private:
  T* data_{nullptr};
  std::size_t count_;
};

// ---- A head of any format, and its plain row code ------------------------

__device__ float Weight(const void* head, GgmlType type, int row, int width,
                        int c) {
  const std::size_t at = static_cast<std::size_t>(row) * width + c;
  if (type == GgmlType::kF32)
    return static_cast<const float*>(head)[at];
  if (type == GgmlType::kF16)
    return __half2float(static_cast<const __half*>(head)[at]);
  if (type == GgmlType::kBF16)
    return __uint_as_float(
        static_cast<unsigned>(static_cast<const std::uint16_t*>(head)[at])
        << 16);
  return superroc::hip::QuantBlockElement(
      type,
      static_cast<const char*>(head) +
          row * superroc::hip::QuantRowBytes(type, width),
      static_cast<std::size_t>(c));
}

__global__ void DecodeHead(const void* head, GgmlType type, int rows, int width,
                           float* out) {
  const std::size_t at =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (at < static_cast<std::size_t>(rows) * width)
    out[at] = Weight(head, type, static_cast<int>(at / width), width,
                     static_cast<int>(at % width));
}

/// Reads the input as the first stage's form says and multiplies in floats.
template<class BendT>
struct TestRow : BendT {
  const void* head;
  GgmlType type;
  sh::Input input;
  int width;
  template<int n>
  __device__ void Values(int row, float (&sum)[n]) const {
    for (int t = 0; t < n; ++t)
      sum[t] = 0.0F;
    for (int c = threadIdx.x & 31; c < width; c += 32) {
      const float w = Weight(head, type, row, width, c);
      for (int t = 0; t < n; ++t) {
        float h;
        if (input.type == sh::InputType::kQ8) {
          const auto* block = static_cast<const std::int8_t*>(input.data) +
                              36 * (t * input.stride + c / 32);
          h = __half2float(*reinterpret_cast<const __half*>(block)) *
              block[4 + c % 32];
        } else if (input.type == sh::InputType::kF16) {
          h = __half2float(
              static_cast<const __half*>(input.data)[t * input.stride + c]);
        } else {
          h = static_cast<const float*>(input.data)[t * input.stride + c];
        }
        sum[t] += w * h;
      }
    }
    for (int t = 0; t < n; ++t)
      for (int off = 16; off > 0; off >>= 1)
        sum[t] += __shfl_xor(sum[t], off);
  }
};

template<int n, class Row>
__global__ void FullHead(Row head, int rows, float* logits) {
  const int row = blockIdx.x;
  float sum[n];
  head.template Values<n>(row, sum);
  if (threadIdx.x == 0)
    for (int t = 0; t < n; ++t)
      logits[static_cast<std::size_t>(t) * rows + row] = head.Bend(sum[t]);
}

/// cap tanh(x / cap), as two float products around the tanh.
struct TestCap : sh::CappedRow {
  __device__ float Bend(float logit) const {
    return tanhf(logit * scale * (1.0F / cap)) * cap;
  }
};

template<class BendT>
class TestRows final : public sh::Rows {
public:
  TestRows(const void* head, GgmlType type, int rows, int width,
           sh::InputType input, BendT bend)
      : head_(head),
        type_(type),
        rows_(rows),
        width_(width),
        input_(input),
        bend_(bend) {}
  const void* At(const void* x, int first) const override {
    return static_cast<const char*>(x) + InputBytes(first);
  }
  sh::Input InputOf(const void* x) const override {
    return {x, input_,
            static_cast<std::size_t>(input_ == sh::InputType::kQ8 ? width_ / 32
                                                                  : width_)};
  }
  std::size_t InputBytes(int n) const override {
    const std::size_t each = input_ == sh::InputType::kQ8
                                 ? static_cast<std::size_t>(width_ / 32) * 36
                             : input_ == sh::InputType::kF16
                                 ? static_cast<std::size_t>(width_) * 2
                                 : static_cast<std::size_t>(width_) * 4;
    return each * static_cast<std::size_t>(n);
  }
  bool MakeInput(const float*, void*, int, hipStream_t) const override {
    return false;
  }
  bool Launch(const sh::RowsPass& pass) const override {
    return sh::LaunchRows(Row(pass.input), pass);
  }
  bool Full(const void* x, float* logits, int n,
            hipStream_t stream) const override {
    return sh::detail::ForInputs(n, [&](auto inputs) {
      FullHead<decltype(inputs)::value>
          <<<rows_, 32, 0, stream>>>(Row(x), rows_, logits);
      return hipGetLastError() == hipSuccess;
    });
  }
  bool Compare(const void* x, const float* logits, int n, int rows,
               std::int32_t* different, hipStream_t stream) const override {
    return sh::LaunchCompare(Row(x), logits, n, rows, different, stream);
  }

private:
  TestRow<BendT> Row(const void* x) const {
    return {bend_, head_, type_, InputOf(x), width_};
  }
  const void* head_;
  GgmlType type_;
  int rows_, width_;
  sh::InputType input_;
  BendT bend_;
};

/// Blocks of one format with scales in the range of a model's head and random
/// codes: every weight finite, none of the groups all zero.
std::vector<std::uint8_t> MakeHead(GgmlType type, int rows, int width,
                                   Random& random) {
  const std::size_t count = static_cast<std::size_t>(rows) * width;
  const auto half = [&](float v) { return __float2half(v); };
  const auto normal8 = [&](float size) {
    return static_cast<std::int8_t>(
        std::clamp(std::lround(size * random.Normal()), -127L, 127L));
  };
  std::vector<std::uint8_t> head;
  const auto blocks = [&](std::size_t values, std::size_t bytes, auto fill) {
    head.resize(count / values * bytes);
    for (auto& byte : head)
      byte = static_cast<std::uint8_t>(random());
    for (std::size_t b = 0; b < count / values; ++b)
      fill(head.data() + b * bytes);
  };
  const auto scale = [&] { return 0.001F * (1.0F + 0.125F * (random() % 8)); };
  switch (type) {
    case GgmlType::kF32:
      blocks(1, 4, [&](std::uint8_t* p) {
        const float v = 0.03F * random.Normal();
        std::memcpy(p, &v, 4);
      });
      break;
    case GgmlType::kF16:
      blocks(1, 2, [&](std::uint8_t* p) {
        const __half v = half(0.03F * random.Normal());
        std::memcpy(p, &v, 2);
      });
      break;
    case GgmlType::kBF16:
      blocks(1, 2, [&](std::uint8_t* p) {
        const float v = 0.03F * random.Normal();
        std::memcpy(p, reinterpret_cast<const char*>(&v) + 2, 2);
      });
      break;
    case GgmlType::kQ8_0:
      blocks(32, 34, [&](std::uint8_t* p) {
        const __half d = half(scale());
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i)
          p[2 + i] = static_cast<std::uint8_t>(normal8(40.0F));
      });
      break;
    case GgmlType::kQ6_K:
      blocks(256, 210, [&](std::uint8_t* p) {
        for (int s = 0; s < 16; ++s)
          p[192 + s] = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(20 + random() % 41));
        const __half d = half(scale() / 30.0F);
        std::memcpy(p + 208, &d, 2);
      });
      break;
    case GgmlType::kQ5_K:
    case GgmlType::kQ4_K:
      // Six-bit scales and minimums; the minimum moves the codes' centre near
      // zero as a quantizer does.
      blocks(256, type == GgmlType::kQ5_K ? 176 : 144, [&](std::uint8_t* p) {
        const float middle = type == GgmlType::kQ5_K ? 15.0F : 7.0F;
        const float d = scale() / 30.0F;
        const __half pair[2] = {half(d), half(d * middle)};
        std::memcpy(p, pair, 4);
        // Equal scales and minimums of 32 in all eight sub-blocks.
        for (int i = 0; i < 8; ++i)
          p[4 + i] = 32;
        for (int i = 8; i < 12; ++i)
          p[4 + i] = 0;
        for (int i = 0; i < 4; ++i) {
          p[4 + i] |= 2 << 6;
          p[4 + i + 4] |= 2 << 6;
        }
      });
      break;
    case GgmlType::kQ4_0_ROCMFP4:
      blocks(32, 18, [&](std::uint8_t* p) {
        p[16] = static_cast<std::uint8_t>(0x18 + random() % 16);
        p[17] = static_cast<std::uint8_t>(0x18 + random() % 16);
      });
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      blocks(32, 17, [&](std::uint8_t* p) {
        p[16] = static_cast<std::uint8_t>(0x18 + random() % 16);
      });
      break;
    default:
      throw std::runtime_error("no head of this format");
  }
  return head;
}

/// One head on the device with its copy, its decoded weights and a pass's
/// buffers.
struct Fixture {
  GgmlType type;
  int rows, width;
  Buffer<std::uint8_t> head;
  std::vector<float> weights;
  std::unique_ptr<sh::Rows> code;
  sh::InputType form;
  sh::Memory memory;
  Buffer<std::uint8_t> x;
  Buffer<float> full;
  Buffer<sh::Audit> audit{1};

  Fixture(const std::vector<std::uint8_t>& bytes, GgmlType type_, int rows_,
          int width_, sh::InputType form_ = sh::InputType::kF32,
          float cap = 0.0F)
      : type(type_),
        rows(rows_),
        width(width_),
        head(bytes),
        form(form_),
        x(static_cast<std::size_t>(sh::kInputs) * width_ * 4 + 256),
        full(static_cast<std::size_t>(sh::kInputs) * rows_) {
    if (cap > 0.0F)
      code = std::make_unique<TestRows<TestCap>>(head.data(), type, rows, width,
                                                 form, TestCap{{cap}});
    else
      code = std::make_unique<TestRows<sh::PlainRow>>(
          head.data(), type, rows, width, form, sh::PlainRow{});
    memory = sh::Allocate(static_cast<std::size_t>(rows), width);
    Require(memory.copy != nullptr &&
                sh::Build(head.data(), type, memory.copy, rows, width, nullptr),
            "copy build");
    const std::size_t count = static_cast<std::size_t>(rows) * width;
    if (rows <= 20000) {
      Buffer<float> decoded(count);
      DecodeHead<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                   nullptr>>>(head.data(), type, rows, width, decoded.data());
      weights = decoded.Read();
      double squares = 0.0;
      for (const float w : weights) {
        Require(std::isfinite(w), "a weight of the test head is not finite");
        squares += static_cast<double>(w) * w;
      }
      Require(squares / static_cast<double>(count) > 1e-8,
              "the test head is empty");
    }
  }
  ~Fixture() { sh::Free(&memory); }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;

  void Input(const std::vector<float>& h) {
    if (form == sh::InputType::kF32) {
      x.Write(reinterpret_cast<const std::uint8_t*>(h.data()),
              h.size() * sizeof(float));
    } else if (form == sh::InputType::kF16) {
      std::vector<__half> half(h.size());
      for (std::size_t i = 0; i < h.size(); ++i)
        half[i] = __float2half(h[i]);
      x.Write(reinterpret_cast<const std::uint8_t*>(half.data()),
              half.size() * 2);
    } else {
      std::vector<std::uint8_t> blocks(h.size() / 32 * 36);
      for (std::size_t b = 0; b < h.size() / 32; ++b) {
        float largest = 0.0F;
        for (int i = 0; i < 32; ++i)
          largest = std::max(largest, std::fabs(h[b * 32 + i]));
        const __half d = __float2half(largest / 127.0F);
        std::memcpy(blocks.data() + b * 36, &d, 2);
        const float unit = __half2float(d);
        for (int i = 0; i < 32; ++i)
          blocks[b * 36 + 4 + i] =
              static_cast<std::uint8_t>(static_cast<std::int8_t>(
                  unit > 0.0F ? std::clamp(std::lround(h[b * 32 + i] / unit),
                                           -127L, 127L)
                              : 0));
      }
      x.Write(blocks.data(), blocks.size());
    }
  }
  sh::Top Run(int n, float slack) {
    sh::RowsPass pass;
    pass.input = x.data();
    pass.n = n;
    pass.rows = rows;
    pass.slack = slack;
    pass.scratch = memory.scratch;
    pass.top = memory.top;
    const sh::Audit none{};
    audit.Write(&none, 1);
    Require(sh::LaunchBounds(memory.copy, code->InputOf(x.data()), rows, n,
                             width, memory.scratch, nullptr) &&
                code->Launch(pass),
            "two-stage launch");
    Require(code->Full(x.data(), full.data(), n, nullptr), "full launch");
    Require(sh::LaunchAudit(memory.top, full.data(), rows, n, audit.data(),
                            nullptr),
            "audit launch");
    auto top = std::make_unique<sh::Top>();
    Require(hipMemcpy(top.get(), memory.top, sizeof(sh::Top),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "result download");
    return *top;
  }
  std::vector<float> Bounds(int n) const {
    std::vector<float> bound(static_cast<std::size_t>(n) * rows);
    Require(hipMemcpy(bound.data(), sh::Bounds(memory.scratch, rows),
                      bound.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "bounds download");
    return bound;
  }
};

/// Inputs of a model that is fairly sure: noise plus the direction of one
/// head row, whose logit stands `sure` deviations above the others.
std::vector<float> PeakedInput(const Fixture& f, int n, Random& random,
                               float sure = 9.0F, float size = 1.0F) {
  std::vector<float> h(static_cast<std::size_t>(n) * f.width);
  for (int t = 0; t < n; ++t) {
    const float* w = f.weights.data() +
                     static_cast<std::size_t>((4 + 7 * t) % f.rows) * f.width;
    double norm = 0.0;
    for (int c = 0; c < f.width; ++c)
      norm += static_cast<double>(w[c]) * w[c];
    for (int c = 0; c < f.width; ++c)
      h[static_cast<std::size_t>(t) * f.width + c] =
          size *
          (random.Normal() + static_cast<float>(sure / std::sqrt(norm)) * w[c]);
  }
  return h;
}

/// The kept tokens are the full head's tokens at or above the floor, with its
/// values bit for bit; the best token is its argmax. `bent`: logits and
/// bounds are not on one scale.
/// Tokens within each slack besides the best one, over all checks.
std::map<float, std::size_t> more_in_reach;

void CheckKept(Fixture& f, int n, float slack, const std::string& what,
               bool bent = false) {
  const auto top = std::make_unique<sh::Top>(f.Run(n, slack));
  const auto audit = f.audit.Read()[0];
  const auto full = f.full.Read(static_cast<std::size_t>(n) * f.rows);
  if (top->open != 0) {
    std::cout << what << " inputs=" << n << " slack=" << slack << ": open, "
              << top->computed << " rows listed\n";
    for (int t = 0; t < n; ++t)
      Require(top->token[t] == -1, what + ": an open pass names a token");
    return;
  }
  Require(top->computed <= sh::RowLimit(f.rows), what + ": too many rows");
  const auto bound = f.Bounds(n);
  std::size_t kept = 0;
  for (int t = 0; t < n; ++t) {
    const float* row = full.data() + static_cast<std::size_t>(t) * f.rows;
    const float* upper = bound.data() + static_cast<std::size_t>(t) * f.rows;
    const auto best = std::max_element(row, row + f.rows);
    Require(top->floor[t] <= *best - slack,
            what + ": the floor leaves out the best token");
    Require(top->token[t] == best - row, what + ": another best token");
    int expected = 0;
    for (int j = 0; j < f.rows; ++j) {
      Require(bent || row[j] <= upper[j], what + ": a logit above its bound");
      expected += row[j] >= top->floor[t];
    }
    Require(top->count[t] == expected, what + ": a token is missing");
    std::vector<bool> seen(f.rows);
    for (int i = 0; i < std::min(expected, sh::kTop); ++i) {
      const auto& entry = top->entries[t][i];
      Require(entry.token >= 0 && entry.token < f.rows && !seen[entry.token],
              what + ": a token is repeated");
      seen[entry.token] = true;
      Require(std::memcmp(&entry.logit, &row[entry.token], 4) == 0,
              what + ": a value differs from the full head's");
    }
    const std::span<const float> whole(row, f.rows);
    const auto reach = superroc::testing::InReach(whole, slack);
    superroc::sampling::PartialLogitRow list;
    sh::ReadKept(*top, t, whole.size(), &list);
    Require(list.complete
                ? superroc::testing::KeptMatches(list, whole) &&
                      superroc::testing::ReachIsKept(list, whole, slack)
                : reach <= static_cast<std::size_t>(top->count[t]),
            what + ": a token within the slack is missing");
    more_in_reach[slack] += reach - 1;
    kept += static_cast<std::size_t>(expected);
  }
  Require(audit.inputs == static_cast<std::uint64_t>(n) && audit.lost == 0 &&
              audit.changed == 0,
          what + ": the audit disagrees");
  if (n == 1 || n == sh::kInputs)
    std::cout << what << " inputs=" << n << " slack=" << slack
              << " computed=" << top->computed << " kept=" << kept << '\n';
}

/// A floor that is 0.01 too high: its own rule holds, the whole row's does not.
/// The slack ends exactly on a token of the row, the twentieth best.
void CheckRaisedFloor(Fixture& f, const std::string& what) {
  (void)f.Run(1, 0.0F);
  const auto full = f.full.Read(f.rows);
  const std::span<const float> whole(full.data(), f.rows);
  std::vector<float> order(whole.begin(), whole.end());
  std::ranges::sort(order, std::greater<>());
  const float last = order[19];
  float slack = order[0] - last;
  while (static_cast<double>(order[0]) - static_cast<double>(slack) >
         static_cast<double>(last))
    slack = std::nextafter(slack, INFINITY);
  for (const float raised : {0.0F, 0.01F}) {
    const auto top = std::make_unique<sh::Top>(f.Run(1, slack - raised));
    superroc::sampling::PartialLogitRow kept;
    sh::ReadKept(*top, 0, whole.size(), &kept);
    Require(superroc::testing::KeptMatches(kept, whole),
            what + ": the kept tokens against the pass's own floor");
    Require(
        superroc::testing::ReachIsKept(kept, whole, slack) == (raised == 0.0F),
        what + (raised == 0.0F ? ": a token on the edge of the slack is lost"
                               : ": a floor 0.01 too high goes unseen"));
  }
}

struct Format {
  GgmlType type;
  std::vector<int> widths;
};
const std::vector<Format>& Formats() {
  static const std::vector<Format> formats{
      {GgmlType::kF32, {64, 2304}},
      {GgmlType::kF16, {320, 2816}},
      {GgmlType::kBF16, {576, 2048}},
      {GgmlType::kQ8_0, {320, 2304, 3072}},
      {GgmlType::kQ6_K, {256, 2816, 5376}},
      {GgmlType::kQ5_K, {1024}},
      {GgmlType::kQ4_K, {2560}},
      {GgmlType::kQ4_0_ROCMFP4, {1536}},
      {GgmlType::kQ4_0_ROCMFP4_FAST, {6656}},
  };
  return formats;
}
std::string Name(GgmlType type, int width) {
  return std::string(superroc::core::ToString(type)) +
         " K=" + std::to_string(width);
}

/// Every format and input form, small vocabularies, every pass size.
void CheckFormats() {
  Random random{17};
  for (const auto& format : Formats()) {
    for (const int width : format.widths) {
      for (const int rows : {9, 1025, 12000}) {
        for (const auto form :
             {sh::InputType::kF32, sh::InputType::kF16, sh::InputType::kQ8}) {
          if (form != sh::InputType::kF32 && rows != 1025)
            continue;
          auto head = MakeHead(format.type, rows, width, random);
          // Rows 5 and 6 equal row 4: ties keep every copy, the lowest wins.
          const std::size_t row_bytes =
              head.size() / static_cast<std::size_t>(rows);
          for (const int copy : {5, 6})
            std::memcpy(head.data() + copy * row_bytes,
                        head.data() + 4 * row_bytes, row_bytes);
          Fixture f(head, format.type, rows, width, form);
          for (int n = 1; n <= sh::kInputs; ++n) {
            f.Input(PeakedInput(f, n, random));
            for (const float slack : {0.0F, 1.5F, 6.0F})
              CheckKept(f, n, slack,
                        Name(format.type, width) +
                            " rows=" + std::to_string(rows) + " input " +
                            std::to_string(static_cast<int>(form)));
          }
          if (rows == 1025)
            CheckRaisedFloor(f, Name(format.type, width));
        }
      }
    }
  }
}

/// The error model the bound stands on: estimate minus logit in units of its
/// own deviation has unit variance and stays far inside kSigmas. With
/// `crafted` every group of the input rounds the same way, and all weights
/// have one sign: errors that add up in a copy or an input without draws.
void CheckErrorModel(GgmlType type, int width, sh::InputType form,
                     bool crafted) {
  Random random{static_cast<std::uint64_t>(width) * 2 + crafted};
  constexpr int kRows = 20000;
  std::vector<std::uint8_t> head;
  if (crafted) {
    // Weights 1.0 to 1.8 of the group's step level; one row's all equal.
    std::vector<float> w(static_cast<std::size_t>(kRows) * width);
    for (int j = 0; j < kRows; ++j)
      for (int c = 0; c < width; ++c)
        w[static_cast<std::size_t>(j) * width + c] =
            c % 16 == 0 ? 0.03F : 0.0001F * (1 + j % 290);
    head.resize(w.size() * sizeof(float));
    std::memcpy(head.data(), w.data(), head.size());
    type = GgmlType::kF32;
  } else {
    head = MakeHead(type, kRows, width, random);
  }
  Fixture f(head, type, kRows, width, form);
  double squares = 0.0, largest = 0.0, count = 0.0;
  Buffer<float> estimate(kRows);
  for (int round = 0; round < 8; ++round) {
    std::vector<float> h(width);
    for (int c = 0; c < width; ++c)
      h[c] = !crafted      ? random.Normal()
             : c % 16 == 0 ? 126.0F
                           : 40.45F + 0.01F * static_cast<float>(round);
    f.Input(h);
    (void)f.Run(1, 0.0F);
    const auto full = f.full.Read(kRows);
    const auto bound = f.Bounds(1);
    Require(sh::LaunchEstimate(f.memory.copy, f.code->InputOf(f.x.data()),
                               estimate.data(), kRows, width, f.memory.scratch,
                               nullptr),
            "estimate launch");
    const auto guess = estimate.Read();
    for (int j = 0; j < kRows; ++j) {
      const double deviation =
          (static_cast<double>(bound[j]) - guess[j]) / sh::kSigmas;
      const double error =
          (static_cast<double>(full[j]) - guess[j]) / deviation;
      squares += error * error;
      count += 1.0;
      largest = std::max(largest, std::fabs(error));
      Require(full[j] <= bound[j], "a logit above its bound");
    }
  }
  const double variance = squares / count;
  std::cout << "error model " << Name(type, width) << " input "
            << static_cast<int>(form) << (crafted ? " crafted" : " random")
            << " variance " << variance << " largest " << largest << '\n';
  // One draw serves every row, so rows of one shape err alike: the crafted
  // head draws few independent errors and only its bound is checked.
  Require(crafted || (variance > 0.7 && variance < 1.2),
          "the error deviation is not the model's");
  Require(largest < sh::kSigmas, "an error beyond the bound");
}

/// What the bound's proof takes for granted, on every column: the copy's
/// weight is within half a step of the head's (nothing clips, whatever the
/// dither), and the errors in steps are uniform and independent.
void CheckNothingClips(GgmlType type, int width) {
  Random random{static_cast<std::uint64_t>(width) + 1};
  constexpr int kRows = 64;
  Fixture f(MakeHead(type, kRows, width, random), type, kRows, width,
            sh::InputType::kQ8);
  // Unit inputs of either sign. Their two bounds give the copy's weight and
  // the step: b(+h) = w' h + 8 s, b(-h) = -w' h + 8 s, s = step h / sqrt(12).
  const float h = __half2float(__float2half(1.0F / 127.0F)) * 127.0F;
  constexpr int kPairs = sh::kInputs / 2;
  std::vector<float> x(static_cast<std::size_t>(sh::kInputs) * width);
  double sum = 0.0, squares = 0.0, neighbours = 0.0, largest = 0.0;
  std::vector<double> last(kRows);
  for (int c = 0; c < width; c += kPairs) {
    std::ranges::fill(x, 0.0F);
    for (int p = 0; p < kPairs; ++p) {
      x[static_cast<std::size_t>(2 * p) * width + c + p] = 1.0F;
      x[static_cast<std::size_t>(2 * p + 1) * width + c + p] = -1.0F;
    }
    f.Input(x);
    (void)f.Run(sh::kInputs, 0.0F);
    const auto bound = f.Bounds(sh::kInputs);
    for (int p = 0; p < kPairs; ++p) {
      for (int row = 0; row < kRows; ++row) {
        const double up = bound[static_cast<std::size_t>(2 * p) * kRows + row];
        const double down =
            bound[static_cast<std::size_t>(2 * p + 1) * kRows + row];
        const double copied = (up - down) / 2.0;
        const double step =
            ((up + down) / 2.0 - 1e-6) / 1.002 / sh::kSigmas * std::sqrt(12.0);
        const double w =
            f.weights[static_cast<std::size_t>(row) * width + c + p];
        const double error = (copied - w * h) / step;
        Require(step > 0.0 && std::fabs(error) <= 0.501,
                "a weight of the copy is further than half a step away");
        largest = std::max(largest, std::fabs(error));
        sum += error;
        squares += error * error;
        neighbours += error * last[row];
        last[row] = error;
      }
    }
  }
  const double count = static_cast<double>(kRows) * width;
  std::cout << "no clipping " << Name(type, width) << ": largest error "
            << largest << " steps, mean " << sum / count << ", variance x 12 "
            << 12.0 * squares / count << ", neighbours x 12 "
            << 12.0 * neighbours / count << '\n';
  // One dither serves all rows, so a column's draw counts once: the mean of
  // K uniform draws has a deviation of 0.29 / sqrt(K).
  Require(std::fabs(sum / count) < 1.5 / std::sqrt(width) &&
              std::fabs(12.0 * squares / count - 1.0) < 0.12 &&
              std::fabs(12.0 * neighbours / count) < 0.15,
          "the copy's errors are not uniform and independent");
}

/// Capped logits: values that the cap rounds to one are ties, the lowest
/// token wins them, and a pass on the flat part goes to the full head.
void CheckCap() {
  Random random{41};
  constexpr int kRows = 12000, kWidth = 2816;
  constexpr float kCap = 30.0F;
  auto head = MakeHead(GgmlType::kF32, kRows, kWidth, random);
  // Row 6 is row 4 but for column 0, whose small input lifts its raw logit by
  // less than the cap can show.
  const std::size_t row_bytes = kWidth * sizeof(float);
  std::memcpy(head.data() + 6 * row_bytes, head.data() + 4 * row_bytes,
              row_bytes);
  float first;
  std::memcpy(&first, head.data() + 6 * row_bytes, sizeof(first));
  first += 0.003F;
  std::memcpy(head.data() + 6 * row_bytes, &first, sizeof(first));
  Fixture f(head, GgmlType::kF32, kRows, kWidth, sh::InputType::kF32, kCap);
  Fixture raw(head, GgmlType::kF32, kRows, kWidth);
  int ties = 0, flat = 0, decided = 0;
  for (const float size : {0.3F, 1.0F, 3.0F, 4.0F, 5.0F, 6.0F, 20.0F, 100.0F}) {
    for (int round = 0; round < 6; ++round) {
      const int n = 1 + round;
      auto h = PeakedInput(f, n, random, 9.0F, size);
      h[0] = 0.01F;
      f.Input(h);
      CheckKept(f, n, round % 2 == 0 ? 0.0F : 1.5F,
                "cap size " + std::to_string(size), true);
      auto top = std::make_unique<sh::Top>();
      Require(hipMemcpy(top.get(), f.memory.top, sizeof(sh::Top),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "result download");
      flat += top->open;
      decided += top->open == 0;
      if (top->open != 0)
        continue;
      raw.Input(h);
      (void)raw.Run(n, 0.0F);
      const auto plain = raw.full.Read(static_cast<std::size_t>(n) * kRows);
      const auto best = std::max_element(plain.begin(), plain.begin() + kRows) -
                        plain.begin();
      ties += best == 6 && top->token[0] == 4;
    }
  }
  std::cout << "cap: " << decided << " passes decided, " << flat << " open, "
            << ties << " whose best raw logit is not the capped row's token\n";
  Require(decided > 12 && flat > 0 && ties > 0,
          "the capped inputs do not reach the cases they are for");
}

/// Passes that must keep nothing, and a row too long for the result.
void CheckOpenPasses() {
  Random random{5};
  constexpr int kWidth = 2048, kRows = 12000, kTies = sh::kTop + 76;
  auto head = MakeHead(GgmlType::kQ8_0, kRows, kWidth, random);
  const std::size_t row_bytes = head.size() / kRows;
  for (int row = 100; row < 100 + kTies; ++row)
    std::memcpy(head.data() + row * row_bytes, head.data() + 11 * row_bytes,
                row_bytes);
  for (const auto form :
       {sh::InputType::kF32, sh::InputType::kF16, sh::InputType::kQ8}) {
    Fixture f(head, GgmlType::kQ8_0, kRows, kWidth, form);
    f.Input(std::vector<float>(kWidth, 0.0F));
    Require(f.Run(1, 0.0F).open != 0, "a zero input ties every token");
    for (const float bad : {std::nanf(""), INFINITY, -INFINITY}) {
      f.Input(PeakedInput(f, 3, random));
      // The second input's value 165; an eight-bit input's fifth scale.
      if (form == sh::InputType::kF32) {
        f.x.Write(reinterpret_cast<const std::uint8_t*>(&bad), 4,
                  (kWidth + 165) * 4);
      } else {
        const __half value = __float2half(bad);
        f.x.Write(reinterpret_cast<const std::uint8_t*>(&value), 2,
                  form == sh::InputType::kF16 ? (kWidth + 165) * 2
                                              : (kWidth / 32 + 5) * 36);
      }
      Require(f.Run(3, 0.0F).open != 0, "a non-finite input was accepted");
    }
    f.Input(PeakedInput(f, 2, random));
    Require(f.Run(2, 1e6F).open != 0, "a floor below the whole vocabulary");
    Require(f.Run(2, 0.0F).open == 0, "the state of an open pass stays");
    // The second input's best token, row 11, has more copies than a row
    // holds.
    const auto top = f.Run(2, 0.0F);
    Require(top.open == 0 && top.count[0] < sh::kTop &&
                top.count[1] == kTies + 1 && top.token[1] == 11,
            "a long row must report its true length");
  }
  std::cout << "open passes ok\n";
}

/// The copy that does not fit: no memory, no pending error.
void CheckNoRoom() {
  static std::size_t asked;
  const auto refuse = [](void** pointer, std::size_t bytes) {
    asked = bytes;
    return hipMalloc(pointer, std::size_t{1} << 50);
  };
  const sh::Device full{nullptr, refuse};
  auto memory = sh::Allocate(kVocab, 2048, 0, &full);
  Require(asked > sh::CopyBytes(kVocab, 2048) + sh::ScratchBytes(kVocab) +
                      sizeof(sh::Top) &&
              memory.copy == nullptr && memory.scratch == nullptr &&
              memory.top == nullptr && memory.slack == nullptr &&
              memory.list == nullptr && memory.bytes == 0,
          "a refused allocation must leave nothing");
  Require(hipGetLastError() == hipSuccess, "a refused allocation's error");
  sh::Free(&memory);
  // A card of its own memory: the copy only goes where a session still fits.
  constexpr std::size_t kSession = std::size_t{3} << 30;
  static std::size_t free_now;
  const sh::Device card{[](std::size_t* free, std::size_t* total) {
                          *free = free_now;
                          *total = std::size_t{16} << 30;
                          return hipSuccess;
                        },
                        [](void** pointer, std::size_t bytes) {
                          return hipMalloc(pointer, bytes);
                        }};
  const std::size_t need = asked;
  std::size_t room = need;  // the least free memory the copy accepts alone
  while (!superroc::hip::HeapFitsAboveReserve(room, need))
    room += std::size_t{1} << 20;
  free_now = room;
  memory = sh::Allocate(kVocab, 2048, 0, &card);
  Require(memory.copy != nullptr && memory.bytes == need, "a card with room");
  sh::Free(&memory);
  memory = sh::Allocate(kVocab, 2048, kSession, &card);
  Require(memory.copy == nullptr, "a card whose room the session needs");
  free_now = room + 2 * kSession;
  memory = sh::Allocate(kVocab, 2048, kSession, &card);
  Require(memory.copy != nullptr, "a card with room for the session as well");
  sh::Free(&memory);
  // The chip of this machine, asked to leave room for far more than it has.
  memory = sh::Allocate(kVocab, 2048, std::size_t{1} << 46, nullptr);
  Require((memory.copy != nullptr) == !superroc::hip::RequiresLocalVram(),
          "shared memory takes the copy, a card of its own keeps the room");
  sh::Free(&memory);
  std::cout << "no room ok\n";
}

/// The case that gives a wrong token. The bound is a probability over the
/// copy's rounding errors and holds for inputs that know nothing of them. This
/// input is built from the errors of one row, all pulling its estimate down:
/// the full head puts that row first and the two-stage head loses it: it
/// answers with the best of the rows it did compute, and with that row's own
/// value. A model computes its inputs without the copy, so it cannot build one.
/// A second strong row keeps the floor high; without one a quarter of the rows
/// reaches it and the pass decides nothing.
void CheckInputAgainstTheCopy() {
  constexpr int kRows = 4096, kRow = 77, kOther = 1300, kWidth = 2048;
  Random random{kWidth + 3};
  Fixture f(MakeHead(GgmlType::kQ8_0, kRows, kWidth, random), GgmlType::kQ8_0,
            kRows, kWidth);
  const float* w = f.weights.data() + static_cast<std::size_t>(kRow) * kWidth;
  const float* other =
      f.weights.data() + static_cast<std::size_t>(kOther) * kWidth;
  double norm = 0.0;
  for (int c = 0; c < kWidth; ++c)
    norm += static_cast<double>(w[c]) * w[c];
  Buffer<float> estimate(kRow + 1);
  std::vector<float> x(kWidth), adverse(kWidth);
  for (int c = 0; c < kWidth; ++c) {
    x[c] = 1.0F;
    f.Input(x);
    x[c] = 0.0F;
    Require(sh::LaunchEstimate(f.memory.copy, f.code->InputOf(f.x.data()),
                               estimate.data(), kRow + 1, kWidth,
                               f.memory.scratch, nullptr),
            "estimate launch");
    const float error = estimate.Read()[kRow] - w[c];
    adverse[c] = (error > 0.0F ? -1.0F : 1.0F) +
                 static_cast<float>(9.0 / std::sqrt(norm)) * w[c] +
                 static_cast<float>(6.0 / std::sqrt(norm)) * other[c];
  }
  f.Input(adverse);
  const auto top = f.Run(1, 0.0F);
  const auto full = f.full.Read(kRows);
  Require(std::max_element(full.begin(), full.end()) - full.begin() == kRow,
          "the crafted input must put its row first");
  Require(top.open == 0, "the crafted input leaves the pass undecided");
  Require(top.token[0] != kRow && f.audit.Read()[0].lost > 0,
          "an input built from the copy's errors no longer defeats the bound: "
          "update the bound's description");
  float kept = 0.0F;
  for (int i = 0; i < std::min(top.count[0], sh::kTop); ++i)
    if (top.entries[0][i].token == top.token[0])
      kept = top.entries[0][i].logit;
  Require(kept == full[top.token[0]], "a lost token must not change a value");
  std::cout << "crafted input: the full head's best token " << kRow
            << " is lost, as documented; the reply would be " << top.token[0]
            << " with its own value\n";
}

/// The heads that the shared matrix kernels serve, through the class a family
/// holds: values bit for bit, passes of up to 16 rows, best tokens on the
/// device and on the host.
void CheckHead(float sure) {
  Random random{71};
  int decided = 0;
  int undecided = 0;
  for (const auto& [type, width] :
       std::vector<std::pair<GgmlType, int>>{{GgmlType::kQ8_0, 2304},
                                             {GgmlType::kQ6_K, 2816},
                                             {GgmlType::kQ5_K, 2048},
                                             {GgmlType::kQ4_K, 1024}}) {
    constexpr int kRows = 16384;
    const std::string what = "head " + Name(type, width);
    Fixture f(MakeHead(type, kRows, width, random), type, kRows, width);
    std::string log;
    sh::HeadOptions options;
    options.name = "test";
    options.inputs = sh::kMaxInputs;
    const auto head = sh::Head::Create(
        superroc::hip::GemvSplitHeadRows(f.head.data(), type, kRows, width),
        f.head.data(), type, kRows, width, options, nullptr, &log);
    std::cout << what << ": " << log << '\n';
    Require(head != nullptr, what + " stays whole");
    Buffer<float> x(static_cast<std::size_t>(sh::kMaxInputs) * width);
    Buffer<float> logits(static_cast<std::size_t>(sh::kMaxInputs) * kRows);
    Buffer<std::uint32_t> token(sh::kMaxInputs);
    Buffer<float> alone(kRows);
    // A drafter reads part of the rows; the last block of them is not full.
    constexpr int kDraftRows = 12012;
    Buffer<float> draft(kRows);
    Buffer<std::uint8_t> draft_memory(sh::Head::DraftBytes(kDraftRows));
    std::uint64_t opened = 0;
    for (const int n : {1, 3, 8, 9, 16}) {
      std::vector<float> h;
      for (int first = 0; first < n; first += 8) {
        const auto part = PeakedInput(f, std::min(8, n - first), random, sure);
        h.insert(h.end(), part.begin(), part.end());
      }
      x.Write(h.data(), h.size());
      Require(head->Launch(x.data(), n, 3.0F, true, token.data(), nullptr) &&
                  hipStreamSynchronize(nullptr) == hipSuccess,
              what + ": pass");
      // Passes of up to 8 inputs decide alone. An undecided one names no
      // token, keeps nothing and is counted; the full head answers instead.
      std::vector<bool> open(static_cast<std::size_t>(n));
      std::uint64_t now = 0;
      for (int t = 0; t < n; ++t)
        open[t] = !head->Best(t).has_value();
      for (int t = 0; t < n; t += 8) {
        for (int j = t; j < std::min(t + 8, n); ++j)
          Require(open[j] == open[t], what + ": half a pass undecided");
        now += open[t] ? 1 : 0;
        (open[t] ? undecided : decided) += 1;
      }
      Require(head->open() == (now != 0), what + ": undecided not reported");
      Require(head->stats().open == opened + now,
              what + ": count of undecided");
      opened += now;
      for (int t = 0; t < n; t += 8)
        Require(head->Full(x.data() + static_cast<std::size_t>(t) * width,
                           logits.data() + static_cast<std::size_t>(t) * kRows,
                           std::min(8, n - t), nullptr),
                what + ": full pass");
      const auto full = logits.Read();
      const auto best = token.Read();
      for (int t = 0; t < n; ++t) {
        const float* row = full.data() + static_cast<std::size_t>(t) * kRows;
        const auto argmax = static_cast<std::uint32_t>(
            std::max_element(row, row + kRows) - row);
        superroc::sampling::PartialLogitRow kept;
        head->Read(t, kRows, &kept);
        // The full head's values, whoever asks for them: one row at a time
        // from the kernel that a model without the two stages runs.
        superroc::hip::LaunchGEMV(
            f.head.data(), type, x.data() + static_cast<std::size_t>(t) * width,
            alone.data(), kRows, width, nullptr);
        Require(
            std::memcmp(alone.Read().data(), row, kRows * sizeof(float)) == 0,
            what + ": the full head behind a pass");
        // Behind sure inputs a drafter's largest logits are the full head's.
        if (sure >= 30.0F) {
          Require(
              hipMemset(draft.data(), 0x7F, kRows * sizeof(float)) ==
                      hipSuccess &&
                  head->Draft(x.data() + static_cast<std::size_t>(t) * width,
                              kDraftRows, 3.0F, draft_memory.data(),
                              draft.data(), nullptr) &&
                  hipStreamSynchronize(nullptr) == hipSuccess,
              what + ": draft");
          const auto drafted = draft.Read();
          const float top = *std::max_element(row, row + kDraftRows);
          double off = 0.0;
          for (int i = 0; i < kDraftRows; ++i) {
            Require(row[i] < top - 3.0F
                        ? drafted[i] < top - 3.0F + 1e-3F
                        : std::memcmp(&drafted[i], &row[i], sizeof(float)) == 0,
                    what + ": a drafter's logit");
            off += std::abs(static_cast<double>(drafted[i]) - row[i]);
          }
          Require(off / kDraftRows < 0.2 * std::abs(top),
                  what + ": a drafter's estimates are far off");
          for (int i = kDraftRows; i < kRows; ++i)
            Require(drafted[i] == drafted[kRows - 1],
                    what + ": a draft wrote behind its rows");
        }
        if (open[t]) {
          Require(best[t] == 0 && !kept.complete && kept.ids.empty(),
                  what + ": an undecided pass keeps something");
          continue;
        }
        Require(best[t] == argmax && head->Best(t) == argmax && kept.complete,
                what + ": best token");
        std::size_t at = 0;
        for (int j = 0; j < kRows; ++j) {
          if (row[j] < kept.floor)
            continue;
          Require(at < kept.ids.size() &&
                      kept.ids[at] == static_cast<std::uint32_t>(j) &&
                      kept.logits[at] == row[j],
                  what + ": kept row");
          ++at;
        }
        Require(at == kept.ids.size(), what + ": kept row length");
      }
    }
    // The first stage's estimates beside the pass.
    Buffer<float> estimates(static_cast<std::size_t>(9) * kRows);
    Buffer<std::uint8_t> scratch(sh::ScratchBytes(kRows));
    Require(head->Launch(x.data(), 9, 0.0F, true, nullptr, nullptr,
                         estimates.data()),
            what + ": a pass with estimates");
    const auto beside = estimates.Read();
    for (const int t : {0, 5, 8}) {
      Require(
          sh::LaunchEstimate(
              f.memory.copy,
              {x.data() + static_cast<std::size_t>(t) * width,
               sh::InputType::kF32, static_cast<std::size_t>(width)},
              alone.data(), kRows, width, scratch.data(), nullptr) &&
              std::memcmp(alone.Read().data(),
                          beside.data() + static_cast<std::size_t>(t) * kRows,
                          kRows * sizeof(float)) == 0,
          what + ": estimates");
    }
    // Best tokens alone: no lists on the host.
    superroc::sampling::PartialLogitRow none;
    Require(head->Launch(x.data(), 2, 0.0F, false, nullptr, nullptr) &&
                hipStreamSynchronize(nullptr) == hipSuccess,
            what + ": a pass without lists");
    head->Read(0, kRows, &none);
    Require(head->Best(1).has_value() && !head->Best(2).has_value() &&
                !none.complete,
            what + ": a pass without lists");
    Require(head->stats().inputs == 1 + 3 + 8 + 9 + 16 + 9 + 2 &&
                head->stats().open == opened,
            what + ": counters");
  }
  // Rows that are not the full head's keep the head whole.
  constexpr int kRows = 4096, kWidth = 1024;
  Fixture f(MakeHead(GgmlType::kQ8_0, kRows, kWidth, random), GgmlType::kQ8_0,
            kRows, kWidth);
  Fixture other(MakeHead(GgmlType::kQ8_0, kRows, kWidth, random),
                GgmlType::kQ8_0, kRows, kWidth);
  std::string log;
  const auto head = sh::Head::Create(
      superroc::hip::GemvHeadRows(
          f.head.data(), GgmlType::kQ8_0, kWidth, sh::PlainRow{},
          [&](const float* x, float* logits, int n, hipStream_t stream) {
            return other.code->Full(x, logits, n, stream);
          }),
      f.head.data(), GgmlType::kQ8_0, kRows, kWidth, {}, nullptr, &log);
  Require(head == nullptr && log.find("off") != std::string::npos,
          "rows of another head were accepted");
  std::cout << "refused: " << log << '\n';
  std::cout << "head, inputs of strength " << sure << ": " << decided
            << " passes decided, " << undecided
            << " undecided and answered by the full head\n";
  Require(decided > 0 && (undecided > 0) == (sure < 30.0F),
          "head: the inputs do not reach the case they are for");
}

/// Time of the first stage over a copy of `rows` rows. What the copy holds
/// does not change it.
void Bench(int rows, int width) {
  Buffer<std::uint8_t> copy(sh::CopyBytes(rows, width));
  Buffer<std::uint8_t> scratch(sh::ScratchBytes(rows));
  Require(
      hipMemset(copy.data(), 0x3A, sh::CopyBytes(rows, width)) == hipSuccess,
      "memset");
  Random random{7};
  std::vector<float> h(static_cast<std::size_t>(sh::kInputs) * width);
  for (auto& value : h)
    value = random.Normal();
  Buffer<float> x(h);
  std::cout << "BENCH " << rows << " x " << width << ", "
            << static_cast<double>(sh::CopyBytes(rows, width)) / 1e6 << " MB:";
  for (const int n : {1, 2, 3, 4, 5, 6, 8}) {
    const sh::Input input{x.data(), sh::InputType::kF32,
                          static_cast<std::size_t>(width)};
    const auto go = [&](int times) {
      for (int i = 0; i < times; ++i)
        Require(sh::LaunchBounds(copy.data(), input, rows, n, width,
                                 scratch.data(), nullptr),
                "launch");
      Require(hipDeviceSynchronize() == hipSuccess, "sync");
    };
    go(3);
    const auto start = std::chrono::steady_clock::now();
    go(40);
    std::cout << "  " << n << ": "
              << std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - start)
                         .count() /
                     40.0
              << " us";
  }
  std::cout << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    try {
      Bench(248320, 2048);
      Bench(98304, 2048);
      Bench(248320, 2560);
      Bench(262144, 2816);
      Bench(150144, 2048);
      Bench(248320, 5120);
    } catch (const std::exception& error) {
      std::cerr << "FAILED: " << error.what() << '\n';
      return 1;
    }
    return 0;
  }
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    CheckFormats();
    for (const float slack : {0.0F, 1.5F, 6.0F}) {
      std::cout << "slack " << slack << ": " << more_in_reach[slack]
                << " tokens in reach besides the best ones, all kept\n";
      Require(more_in_reach[slack] > 0, "no token to miss at this slack");
    }
    for (const auto& format : Formats()) {
      const int width = format.widths.back();
      CheckErrorModel(format.type, width, sh::InputType::kF32, false);
      if (width <= 3072)
        CheckNothingClips(format.type, width);
    }
    CheckErrorModel(GgmlType::kQ8_0, 3072, sh::InputType::kQ8, false);
    CheckErrorModel(GgmlType::kQ8_0, 3072, sh::InputType::kF16, false);
    CheckErrorModel(GgmlType::kF32, 2048, sh::InputType::kF32, true);
    CheckErrorModel(GgmlType::kF32, 6656, sh::InputType::kF32, true);
    CheckCap();
    CheckOpenPasses();
    CheckNoRoom();
    CheckInputAgainstTheCopy();
    // Sure inputs must be decided. With random weights every row is as large
    // as the next, so less sure ones reach more rows than a pass computes:
    // that has to happen here, or the undecided case is not tested.
    CheckHead(30.0F);
    CheckHead(9.0F);
  } catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << '\n';
    return 1;
  }
  std::cout << "split head tests passed\n";
  return 0;
}
