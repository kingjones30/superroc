// ConvertTensors load conversion (convload lane): one tensor in each of
// Q3_K, IQ4_XS and Q8_0. The plan (ConversionTarget) converts the Q3_K
// tensor to Q8_0 and leaves the other two alone; the conversion writes the
// Q8_0 bytes the reference dequantize+quantize path produces, the converted
// floats stay within half a Q8_0 step of the dequantized source, and the
// untouched tensors keep their address. A type no host reader reads is
// refused with the tensor's name. A file cut short in the last tensor is
// refused with its name, no crash. ConversionFits refuses only when the
// bytes plus 2 GiB of headroom do not fit, and lets unknown memory through
// to the fallocate reserve behind it. ReleaseConvertedPages drops the
// converted shmem pages while the mapping stays valid. The converted line
// prints only through LogConversionLine, never during the conversion.
// CPU only.
#include <fcntl.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

int fails = 0;

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    ++fails;
  } else {
    std::cout << "PASS " << msg << "\n";
  }
}

// Minimal GGUF image builder (same layout as tests/core/gguf_reader_test.cpp).
class GgufBuilder {
public:
  GgufBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    tensor_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  void AddMetadataString(std::string_view key, std::string_view val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
  }

  void AddTensor(std::string_view name, const std::vector<std::uint64_t>& dims,
                 superroc::core::GgmlType type, std::uint64_t offset) {
    tensors_to_write_.push_back({std::string(name), dims, type, offset});
  }

  std::vector<std::uint8_t> Build(std::size_t payload_bytes) {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    const std::uint64_t tensor_count = tensors_to_write_.size();
    std::memcpy(buffer_.data() + tensor_count_pos_, &tensor_count,
                sizeof(tensor_count));
    for (const auto& t : tensors_to_write_) {
      AppendString(t.name);
      AppendPod(static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims) {
        AppendPod(d);
      }
      AppendPod(static_cast<std::uint32_t>(t.type));
      AppendPod(t.offset);
    }
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }
    for (const auto& tensor : tensors_to_write_) {
      std::size_t elements = 1;
      for (auto dimension : tensor.dims)
        elements *= dimension;
      payload_bytes = std::max(
          payload_bytes,
          static_cast<std::size_t>(tensor.offset) +
              superroc::quant::EncodedSizeBytes(tensor.type, elements));
    }
    buffer_.resize(buffer_.size() + payload_bytes, 0xAB);
    return buffer_;
  }

private:
  struct TensorRecord {
    std::string name;
    std::vector<std::uint64_t> dims;
    superroc::core::GgmlType type;
    std::uint64_t offset;
  };

  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }

  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }

  void AppendString(std::string_view s) {
    const std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
  std::vector<TensorRecord> tensors_to_write_;
};

using superroc::core::GgmlType;
using superroc::core::GgufReader;

constexpr std::uint64_t kCols = 256;  // one K-quant block, eight Q8_0 blocks

// The plan step: ConversionTarget picks the best accepted type, or nothing.
void TestPlan() {
  const std::vector<GgmlType> experts = {GgmlType::kQ8_0, GgmlType::kIQ4_XS};
  const std::span<const GgmlType> accepted(experts.data(), experts.size());
  Expect(GgufReader::ConversionTarget(GgmlType::kQ3_K, accepted) ==
             GgmlType::kQ8_0,
         "Q3_K plans to Q8_0 when the experts take it");
  Expect(!GgufReader::ConversionTarget(GgmlType::kIQ4_XS, accepted).has_value(),
         "IQ4_XS plans to nothing when it is accepted");
  Expect(!GgufReader::ConversionTarget(GgmlType::kQ8_0, accepted).has_value(),
         "Q8_0 plans to nothing when it is accepted");
  const std::vector<GgmlType> mixed = {GgmlType::kQ4_K, GgmlType::kQ8_0};
  Expect(!GgufReader::ConversionTarget(GgmlType::kQ4_K,
                                       {mixed.data(), mixed.size()})
              .has_value(),
         "an accepted type plans to nothing even beside other targets");

  const std::vector<GgmlType> floats = {GgmlType::kBF16, GgmlType::kF16,
                                        GgmlType::kF32};
  Expect(
      GgufReader::ConversionTarget(
          GgmlType::kQ3_K, {floats.data(), floats.size()}) == GgmlType::kBF16,
      "Q3_K plans to BF16 when Q8_0 is not accepted");
  const std::vector<GgmlType> halves = {GgmlType::kF16, GgmlType::kF32};
  Expect(GgufReader::ConversionTarget(
             GgmlType::kQ3_K, {halves.data(), halves.size()}) == GgmlType::kF16,
         "Q3_K plans to F16 when Q8_0 and BF16 are not accepted");
  const std::vector<GgmlType> singles = {GgmlType::kF32};
  Expect(
      GgufReader::ConversionTarget(
          GgmlType::kQ3_K, {singles.data(), singles.size()}) == GgmlType::kF32,
      "Q3_K plans to F32 as the last resort");
  Expect(!GgufReader::ConversionTarget(GgmlType::kQ3_K,
                                       std::span<const GgmlType>{})
              .has_value(),
         "Q3_K plans to nothing when no target is accepted");
  // A type nobody can read is refused with no target, whatever is accepted.
  Expect(!GgufReader::ConversionTarget(GgmlType::kQ8_1, accepted).has_value(),
         "Q8_1 plans to nothing: the host cannot read it");
  Expect(!GgufReader::ConversionTarget(GgmlType::kI32,
                                       {singles.data(), singles.size()})
              .has_value(),
         "I32 plans to nothing: the host cannot read it");
}

struct Fixture {
  std::vector<std::uint8_t> image;
  std::size_t data_base = 0;
  std::uint64_t q3_rows = 6;
  std::uint64_t f32_rows = 3;
};

// One tensor in Q3_K (converted), IQ4_XS and Q8_0 (untouched), three F32
// tensors with exactly representable values (one per float target), and one
// Q8_1 tensor no host reader reads.
Fixture BuildFixture() {
  Fixture f;
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen4exp");
  std::size_t offset = 0;
  std::vector<std::size_t> at;
  const auto place = [&](std::string_view name, std::vector<std::uint64_t> dims,
                         GgmlType type) {
    // GGUF tensor offsets are multiples of the file alignment (32).
    offset = (offset + 31) / 32 * 32;
    builder.AddTensor(name, dims, type, offset);
    at.push_back(offset);
    std::size_t elements = 1;
    for (auto d : dims) {
      elements *= d;
    }
    offset += superroc::quant::EncodedSizeBytes(type, elements);
  };
  place("blk.0.ffn_gate_exps.weight", {kCols, f.q3_rows, 1}, GgmlType::kQ3_K);
  place("blk.0.ffn_up_exps.weight", {kCols, f.q3_rows, 1}, GgmlType::kIQ4_XS);
  place("blk.0.ffn_down_exps.weight", {kCols, f.q3_rows, 1}, GgmlType::kQ8_0);
  place("blk.0.ffn_gate_shexp.weight", {kCols, f.f32_rows}, GgmlType::kF32);
  place("blk.0.ffn_up_shexp.weight", {kCols, f.f32_rows}, GgmlType::kF32);
  place("blk.0.ffn_down_shexp.weight", {kCols, f.f32_rows}, GgmlType::kF32);
  place("blk.0.unreadable.weight", {kCols, 1}, GgmlType::kQ8_1);
  f.image = builder.Build(offset);
  f.data_base = f.image.size() - offset;
  auto* base = f.image.data() + f.data_base;
  // Patterned Q3_K bytes: every byte pattern decodes to something, so no
  // test-side K-quant encoder is needed.
  const std::size_t q3_bytes =
      superroc::quant::EncodedSizeBytes(GgmlType::kQ3_K, kCols * f.q3_rows);
  for (std::size_t i = 0; i < q3_bytes; ++i) {
    base[at[0] + i] = static_cast<std::uint8_t>((i * 31 + 11) & 0xFF);
  }
  // Exactly representable values: right under every correct rounding.
  const float values[] = {0.0F,
                          1.0F,
                          -1.0F,
                          0.5F,
                          2.5F,
                          65504.0F,
                          1.00390625F /* 0x3F808000 */,
                          1.01171875F /* 0x3F818000 */};
  for (std::size_t t = 3; t < 6; ++t) {
    for (std::uint64_t r = 0; r < f.f32_rows; ++r) {
      auto* row = reinterpret_cast<float*>(base + at[t] + r * kCols * 4);
      for (std::uint64_t i = 0; i < kCols; ++i) {
        row[i] = values[(r * kCols + i) % 8];
      }
    }
  }
  return f;
}

void TestConvert() {
  Fixture f = BuildFixture();
  std::string error;
  auto reader = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(reader != nullptr, "fixture opens: " + error);
  if (reader == nullptr) {
    return;
  }

  // An empty list returns the same reader: the old path, no new line.
  {
    const auto* before = reader.get();
    std::vector<GgufReader::TensorConversion> empty;
    auto same = GgufReader::ConvertTensors(
        std::move(reader), {empty.data(), empty.size()}, &error);
    Expect(same.get() == before, "empty plan returns the same reader");
    reader = std::move(same);
  }

  // A name the file does not hold fails with the name.
  {
    const std::vector<GgufReader::TensorConversion> missing = {
        {"blk.0.absent.weight", GgmlType::kQ8_0}};
    error.clear();
    auto bad = GgufReader::ConvertTensors(
        std::move(reader), {missing.data(), missing.size()}, &error);
    Expect(bad == nullptr &&
               error.find("blk.0.absent.weight") != std::string::npos,
           "missing tensor is refused with its name: " + error);
    // The failed call consumed the reader; reopen the fixture.
    reader = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
    Expect(reader != nullptr, "fixture reopens: " + error);
  }

  // A type nobody can read is refused with the tensor's name.
  {
    const std::vector<GgufReader::TensorConversion> unreadable = {
        {"blk.0.unreadable.weight", GgmlType::kQ8_0}};
    error.clear();
    auto bad = GgufReader::ConvertTensors(
        std::move(reader), {unreadable.data(), unreadable.size()}, &error);
    Expect(bad == nullptr &&
               error.find("blk.0.unreadable.weight") != std::string::npos,
           "unreadable type is refused with its name: " + error);
    reader = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
    Expect(reader != nullptr, "fixture reopens: " + error);
  }

  const void* iq4xs_before =
      reader->FindTensor("blk.0.ffn_up_exps.weight")->data;
  const void* q8_before =
      reader->FindTensor("blk.0.ffn_down_exps.weight")->data;

  const std::vector<GgufReader::TensorConversion> plan = {
      {"blk.0.ffn_gate_exps.weight", GgmlType::kQ8_0},
      {"blk.0.ffn_gate_shexp.weight", GgmlType::kF32},
      {"blk.0.ffn_up_shexp.weight", GgmlType::kF16},
      {"blk.0.ffn_down_shexp.weight", GgmlType::kBF16},
  };
  auto converted = GgufReader::ConvertTensors(
      std::move(reader), {plan.data(), plan.size()}, &error);
  Expect(converted != nullptr, "conversion succeeds: " + error);
  if (converted == nullptr) {
    return;
  }

  // The Q3_K tensor is Q8_0 with the reference bytes: dequantize the source
  // row, then QuantizeQ8_0.
  const auto* q3 = converted->FindTensor("blk.0.ffn_gate_exps.weight");
  Expect(q3 != nullptr && q3->type == GgmlType::kQ8_0,
         "gate expert is Q8_0 after the conversion");
  auto src_reader =
      GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(src_reader != nullptr, "source reader opens: " + error);
  const auto* q3_src = src_reader->FindTensor("blk.0.ffn_gate_exps.weight");
  const std::size_t q8_row_bytes =
      superroc::quant::QuantizedRowBytes(GgmlType::kQ8_0, kCols);
  std::vector<std::uint8_t> expected(f.q3_rows * q8_row_bytes);
  std::vector<float> src_row(kCols), src_all(f.q3_rows * kCols);
  for (std::uint64_t r = 0; r < f.q3_rows; ++r) {
    const auto* src_bytes =
        static_cast<const std::uint8_t*>(q3_src->data) +
        r * superroc::quant::EncodedSizeBytes(GgmlType::kQ3_K, kCols);
    Expect(superroc::quant::DequantizeRow(GgmlType::kQ3_K, src_bytes,
                                          src_row.data(), kCols),
           "source row dequantizes");
    std::memcpy(src_all.data() + r * kCols, src_row.data(), kCols * 4);
    superroc::quant::QuantizeQ8_0(src_row.data(),
                                  expected.data() + r * q8_row_bytes, kCols);
  }
  Expect(q3->size_bytes == expected.size(), "converted gate has Q8_0 size");
  Expect(std::memcmp(q3->data, expected.data(), expected.size()) == 0,
         "converted bytes match dequantize+QuantizeQ8_0");

  // The converted floats against the dequantized source: at most half a
  // Q8_0 step (the quantum is the block scale; rounding to nearest keeps
  // every element within half of it).
  float max_err = 0.0F;
  float max_d = 0.0F;
  std::vector<float> got_row(kCols);
  for (std::uint64_t r = 0; r < f.q3_rows; ++r) {
    const auto* cvt_bytes =
        static_cast<const std::uint8_t*>(q3->data) + r * q8_row_bytes;
    superroc::quant::DequantizeQ8_0(cvt_bytes, got_row.data(), kCols);
    for (std::size_t b = 0; b < kCols / 32; ++b) {
      std::uint16_t d_bits = 0;
      std::memcpy(&d_bits, cvt_bytes + b * 34, 2);
      max_d = std::max(max_d, superroc::quant::Fp16ToFloat(d_bits));
    }
    for (std::uint64_t i = 0; i < kCols; ++i) {
      max_err = std::max(max_err, superroc::test::OrInf(std::fabs(
                                      got_row[i] - src_all[r * kCols + i])));
    }
  }
  std::cout << "max converted-vs-source error " << max_err
            << " against Q8_0 scales up to " << max_d << "\n";
  Expect(max_d > 0.0F && max_err <= max_d / 2.0F,
         "converted floats are within half a Q8_0 step of the source");

  // The float targets carry the source values: byte-exact for F32, through
  // the public half encoders for F16, and the exact BF16 codes.
  const auto* to_f32 = converted->FindTensor("blk.0.ffn_gate_shexp.weight");
  Expect(to_f32 != nullptr && to_f32->type == GgmlType::kF32 &&
             to_f32->size_bytes == f.f32_rows * kCols * 4,
         "F32 target keeps the type and size");
  {
    const auto* fresh = src_reader->FindTensor("blk.0.ffn_gate_shexp.weight");
    Expect(fresh != nullptr &&
               std::memcmp(to_f32->data, fresh->data, to_f32->size_bytes) == 0,
           "F32 target bytes equal the source floats");
  }
  const auto* to_f16 = converted->FindTensor("blk.0.ffn_up_shexp.weight");
  Expect(to_f16 != nullptr && to_f16->type == GgmlType::kF16,
         "F16 target keeps the type");
  {
    const auto* fresh = src_reader->FindTensor("blk.0.ffn_up_shexp.weight");
    bool ok = fresh != nullptr;
    for (std::uint64_t i = 0; i < f.f32_rows * kCols && ok; ++i) {
      float v = 0.0F;
      std::memcpy(&v, static_cast<const std::uint8_t*>(fresh->data) + 4 * i, 4);
      std::uint16_t want = superroc::quant::FloatToFp16(v);
      std::uint16_t got = 0;
      std::memcpy(&got, static_cast<const std::uint8_t*>(to_f16->data) + 2 * i,
                  2);
      ok = got == want;
    }
    Expect(ok, "F16 target bytes match FloatToFp16 of the source");
  }
  const auto* to_bf16 = converted->FindTensor("blk.0.ffn_down_shexp.weight");
  Expect(to_bf16 != nullptr && to_bf16->type == GgmlType::kBF16,
         "BF16 target keeps the type");
  {
    // 0x3F808000 is even below the half-way bit (rounds down to 0x3F80),
    // 0x3F818000 is odd below it (rounds up to 0x3F82): round to nearest
    // even, both ways. 65504.0F is 0x477FE000, 0.875 of a BF16 step above
    // 0x477F, so it rounds up to 0x4780 (65536).
    const std::uint16_t want[8] = {0x0000, 0x3F80, 0xBF80, 0x3F00,
                                   0x4020, 0x4780, 0x3F80, 0x3F82};
    bool ok = true;
    for (std::uint64_t i = 0; i < f.f32_rows * kCols && ok; ++i) {
      std::uint16_t got = 0;
      std::memcpy(&got, static_cast<const std::uint8_t*>(to_bf16->data) + 2 * i,
                  2);
      ok = got == want[i % 8];
    }
    Expect(ok, "BF16 target bytes are the exact round-to-nearest-even codes");
  }

  // Untouched tensors keep their address, and the converted tensors live
  // in the memfd-backed region beside the base shard.
  const auto* iq4xs = converted->FindTensor("blk.0.ffn_up_exps.weight");
  Expect(iq4xs != nullptr && iq4xs->type == GgmlType::kIQ4_XS &&
             iq4xs->data == iq4xs_before,
         "untouched IQ4_XS keeps its address and type");
  const auto* q8 = converted->FindTensor("blk.0.ffn_down_exps.weight");
  Expect(q8 != nullptr && q8->type == GgmlType::kQ8_0 && q8->data == q8_before,
         "untouched Q8_0 keeps its address and type");
  const auto regions = converted->GetMappedRegions();
  Expect(regions.size() == 2, "base shard plus one converted region");
  if (regions.size() == 2) {
    Expect(!regions[1].anonymous && regions[1].file_descriptor >= 0,
           "converted region is memfd-backed, not anonymous");
    const auto begin = reinterpret_cast<std::uintptr_t>(q3->data);
    const auto base = reinterpret_cast<std::uintptr_t>(regions[1].data);
    Expect(begin >= base && q3->size_bytes <= regions[1].size - (begin - base),
           "converted tensor lives inside the converted region");
  }
  Expect(converted->GetMetadataString("general.architecture") == "qwen4exp",
         "metadata still readable after the conversion");
}

// A file cut short inside the last tensor: the header claims rows the
// mapping does not hold. The open refuses it with the tensor's name, so no
// reader ever points behind the mapping and nothing crashes. ConvertTensors
// re-checks every source extent itself ("tensor NAME is truncated"): defense
// for the plan-mode hole where the binder's inside check passes a stored
// type without a Format (SizeBytes 0). That branch is unreachable through
// the public open, which validates first; this test pins the end-to-end
// refusal the user sees.
void TestTruncated() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen4exp");
  builder.AddTensor("blk.0.cut.weight", {kCols, 6}, GgmlType::kQ3_K, 0);
  std::vector<std::uint8_t> image = builder.Build(0);
  const std::size_t full =
      superroc::quant::EncodedSizeBytes(GgmlType::kQ3_K, kCols * 6);
  Expect(full > 100, "the Q3_K fixture tensor is longer than the cut");
  image.resize(image.size() - full + 100);
  std::string error;
  auto reader = GgufReader::OpenMemory(image.data(), image.size(), &error);
  Expect(
      reader == nullptr && error.find("blk.0.cut.weight") != std::string::npos,
      "cut-short tensor is refused with its name, no crash: " + error);
}

// Runs body with stderr captured and returns what it printed.
std::string CaptureStderr(const std::function<void()>& body) {
  std::fflush(nullptr);
  const int saved = dup(STDERR_FILENO);
  int fds[2];
  if (saved < 0 || pipe(fds) != 0) {
    return "<capture failed>";
  }
  fcntl(fds[0], F_SETFL, O_NONBLOCK);
  dup2(fds[1], STDERR_FILENO);
  body();
  std::fflush(nullptr);
  dup2(saved, STDERR_FILENO);
  close(saved);
  close(fds[1]);
  std::string out;
  char buf[4096];
  while (true) {
    const ssize_t n = read(fds[0], buf, sizeof(buf));
    if (n <= 0) {
      break;
    }
    out.append(buf, static_cast<std::size_t>(n));
  }
  close(fds[0]);
  return out;
}

// The order check: ConvertTensors records the line but prints nothing, so a
// bind that then fails shows only its error; LogConversionLine prints it
// after a good bind. A reader that converted nothing stays silent.
void TestDeferredLine() {
  Fixture f = BuildFixture();
  std::string error;
  auto reader = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(reader != nullptr, "line fixture opens: " + error);
  if (reader == nullptr) {
    return;
  }
  const std::vector<GgufReader::TensorConversion> plan = {
      {"blk.0.ffn_gate_exps.weight", GgmlType::kQ8_0}};
  std::unique_ptr<GgufReader> converted;
  const std::string during = CaptureStderr([&] {
    converted = GgufReader::ConvertTensors(std::move(reader),
                                           {plan.data(), plan.size()}, &error);
  });
  Expect(converted != nullptr, "line fixture converts: " + error);
  Expect(during.find("converted") == std::string::npos,
         "no converted line while converting: " + during);
  const std::string after =
      CaptureStderr([&] { converted->LogConversionLine(); });
  Expect(after.find("[load] converted 1 tensors for this engine: 1 x Q3_K "
                    "-> Q8_0") != std::string::npos,
         "LogConversionLine prints the recorded line: " + after);
  auto plain = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(plain != nullptr, "plain fixture opens: " + error);
  if (plain == nullptr) {
    return;
  }
  const std::string none = CaptureStderr([&] { plain->LogConversionLine(); });
  Expect(none.empty(), "a reader that converted nothing stays silent: " + none);
}

// The memfd pre-check: only the bytes plus 2 GiB of headroom count, and an
// unknown available value (nullopt) means go on to the fallocate reserve.
void TestReserveInPieces() {
  constexpr std::size_t kPiece = std::size_t{256} << 20;
  const std::size_t total = 3 * kPiece + 5;
  std::size_t done = 0;
  int calls = 0;
  int waits = 0;
  const auto run = [&](const std::function<int(int)>& answer) {
    done = 0;
    calls = 0;
    waits = 0;
    return GgufReader::ReserveInPieces(
        total,
        [&](std::size_t offset, std::size_t length) {
          Expect(offset == done, "the piece that failed is asked for again");
          const int error = answer(calls++);
          done += error == 0 ? length : 0;
          return error;
        },
        [&] { ++waits; });
  };
  Expect(run([](int) { return 0; }) == 0 && done == total && calls == 4 &&
             waits == 0,
         "four pieces, the last one short");
  Expect(run([](int n) { return n == 1 ? EINTR : 0; }) == 0 && done == total &&
             calls == 5 && waits == 0,
         "an interrupted piece goes on without a wait");
  Expect(run([](int n) { return n >= 2 && n < 5 ? ENOMEM : 0; }) == 0 &&
             done == total && calls == 7 && waits == 3,
         "memory that comes back is used");
  Expect(
      run([](int) { return ENOMEM; }) == ENOMEM && calls == 21 && waits == 20,
      "memory that stays away is an error after 20 waits");
  Expect(run([](int) { return EBADF; }) == EBADF && calls == 1 && waits == 0,
         "any other error ends at once");
}

void TestConversionFits() {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  const auto mem = [](std::uint64_t bytes) {
    return std::optional<std::uint64_t>(bytes);
  };
  Expect(GgufReader::ConversionFits(0, std::nullopt),
         "unknown memory goes on to fallocate");
  Expect(GgufReader::ConversionFits(3 * kGiB, std::nullopt),
         "unknown memory goes on whatever the size");
  Expect(GgufReader::ConversionFits(0, mem(3 * kGiB)),
         "nothing fits when the headroom is free");
  Expect(!GgufReader::ConversionFits(0, mem(kGiB)),
         "even nothing refuses when less than the headroom is free");
  Expect(GgufReader::ConversionFits(3 * kGiB, mem(10 * kGiB)),
         "3 GiB fits 10 GiB with headroom");
  Expect(GgufReader::ConversionFits(8 * kGiB, mem(10 * kGiB)),
         "8 GiB fits 10 GiB with exactly the headroom left");
  Expect(!GgufReader::ConversionFits(8 * kGiB + 1, mem(10 * kGiB)),
         "one byte past the headroom refuses");
  Expect(!GgufReader::ConversionFits(11 * kGiB, mem(10 * kGiB)),
         "more bytes than memory refuses");
}

// Giving the converted pages back: the mapping and its pointers stay valid
// (a second call is a no-op) while the shmem pages stop being resident.
void TestReleaseConvertedPages() {
  Fixture f = BuildFixture();
  std::string error;
  auto reader = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(reader != nullptr, "release fixture opens: " + error);
  if (reader == nullptr) {
    return;
  }
  // The whole fixture converts, so the region spans a full page for the
  // residency check below.
  const std::vector<GgufReader::TensorConversion> plan = {
      {"blk.0.ffn_gate_exps.weight", GgmlType::kQ8_0},
      {"blk.0.ffn_gate_shexp.weight", GgmlType::kF32},
      {"blk.0.ffn_up_shexp.weight", GgmlType::kF16},
      {"blk.0.ffn_down_shexp.weight", GgmlType::kBF16},
  };
  auto converted = GgufReader::ConvertTensors(
      std::move(reader), {plan.data(), plan.size()}, &error);
  Expect(converted != nullptr, "release fixture converts: " + error);
  if (converted == nullptr) {
    return;
  }
  const auto* q3 = converted->FindTensor("blk.0.ffn_gate_exps.weight");
  Expect(q3 != nullptr, "converted tensor is bound");
  const auto regions = converted->GetMappedRegions();
  Expect(regions.size() == 2, "release fixture has a converted region");
  if (regions.size() != 2) {
    return;
  }
#if defined(__linux__)
  const std::size_t pages = regions[1].size / 4096;
  std::vector<unsigned char> before(pages, 0), after(pages, 0);
  Expect(mincore(const_cast<void*>(regions[1].data), pages * 4096,
                 before.data()) == 0,
         "residency is readable before the release");
  bool resident_before = false;
  for (auto v : before) {
    resident_before = resident_before || (v & 1);
  }
  Expect(resident_before, "converted pages are resident before the release");
#endif
  converted->ReleaseConvertedPages();
  converted->ReleaseConvertedPages();
  Expect(converted->FindTensor("blk.0.ffn_gate_exps.weight")->data == q3->data,
         "tensor pointers stay valid after the release");
  Expect(converted->GetMetadataString("general.architecture") == "qwen4exp",
         "metadata still readable after the release");
#if defined(__linux__)
  Expect(mincore(const_cast<void*>(regions[1].data), pages * 4096,
                 after.data()) == 0,
         "residency is readable after the release");
  bool resident_after = false;
  for (auto v : after) {
    resident_after = resident_after || (v & 1);
  }
  Expect(!resident_after, "converted pages are dropped after the release");
#endif
  // A reader that converted nothing has no pages to give back.
  auto plain = GgufReader::OpenMemory(f.image.data(), f.image.size(), &error);
  Expect(plain != nullptr, "plain fixture opens: " + error);
  if (plain != nullptr) {
    plain->ReleaseConvertedPages();
    Expect(true, "releasing a plain reader is a no-op");
  }
}

}  // namespace

int main() {
  TestPlan();
  TestReserveInPieces();
  TestConversionFits();
  TestConvert();
  TestTruncated();
  TestDeferredLine();
  TestReleaseConvertedPages();
  if (fails != 0) {
    std::cerr << fails << " assertion(s) failed\n";
    return 1;
  }
  std::cout << "gguf_convert_test passed\n";
  return 0;
}
