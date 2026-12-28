// qwen35moe expert re-encode (review fix F1): the plan names exactly the
// routed/shared expert tensors whose type the expert kernels do not take but
// the host dequantizers read, and RepackQwenMoeExperts re-encodes those to
// Q8_0 in one anonymous region while every already-supported tensor keeps
// its bytes and its pointer. CPU only.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"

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

constexpr std::uint64_t kRow = 256;  // one K-quant block, eight Q8_0 blocks

struct Layout {
  const char* name;
  std::vector<std::uint64_t> dims;
  GgmlType type;
  std::uint64_t offset;
};

// One qwen35moe image: blk.0 keeps unsupported expert types (the community
// "dynamic" pattern), blk.1 carries kernel-taken types, blk.2 a type no host
// dequantizer reads, and one attention tensor that is not an expert.
const Layout kTensors[] = {
    {"blk.0.attn_q.weight", {kRow, 8}, GgmlType::kF32, 0},
    {"blk.0.ffn_gate_exps.weight", {kRow, 8, 2}, GgmlType::kBF16, 8 * 1024},
    {"blk.0.ffn_up_exps.weight", {kRow, 8, 2}, GgmlType::kBF16, 16 * 1024},
    {"blk.0.ffn_down_exps.weight", {kRow, 8, 2}, GgmlType::kQ4_0, 24 * 1024},
    {"blk.0.ffn_gate_shexp.weight", {kRow, 8}, GgmlType::kF16, 24576 + 2304},
    {"blk.0.ffn_up_shexp.weight",
     {kRow, 8},
     GgmlType::kF16,
     24576 + 2304 + 4096},
    {"blk.0.ffn_down_shexp.weight",
     {kRow, 8},
     GgmlType::kBF16,
     24576 + 2304 + 8192},
    {"blk.1.ffn_gate_exps.weight", {kRow, 8, 2}, GgmlType::kQ8_0, 39168},
    {"blk.1.ffn_up_exps.weight", {kRow, 8, 2}, GgmlType::kQ8_0, 39168 + 4352},
    {"blk.1.ffn_down_exps.weight", {kRow, 8, 2}, GgmlType::kQ6_K, 39168 + 8704},
    {"blk.1.ffn_gate_shexp.weight",
     {kRow, 8},
     GgmlType::kQ8_0,
     39168 + 8704 + 3360},
    {"blk.1.ffn_up_shexp.weight",
     {kRow, 8},
     GgmlType::kQ8_0,
     39168 + 8704 + 3360 + 2176},
    {"blk.1.ffn_down_shexp.weight",
     {kRow, 8},
     GgmlType::kQ8_0,
     39168 + 8704 + 3360 + 4352},
    {"blk.2.ffn_gate_exps.weight", {kRow, 8, 2}, GgmlType::kQ2_K, 57760},
    {"blk.2.ffn_up_exps.weight", {kRow, 8, 2}, GgmlType::kQ2_K, 57760 + 1344},
    {"blk.2.ffn_down_exps.weight", {kRow, 8, 2}, GgmlType::kQ2_K, 57760 + 2688},
    // blk.3: the ROCmFP4 rule mix of the lean files. 4096 elements ->
    // 128*17 = 2176 bytes; 2048 elements -> 64*17 = 1088 bytes.
    {"blk.3.ffn_gate_exps.weight",
     {kRow, 8, 2},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824},
    {"blk.3.ffn_up_exps.weight",
     {kRow, 8, 2},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824 + 2176},
    {"blk.3.ffn_down_exps.weight",
     {kRow, 8, 2},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824 + 2 * 2176},
    {"blk.3.ffn_gate_shexp.weight",
     {kRow, 8},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824 + 3 * 2176},
    {"blk.3.ffn_up_shexp.weight",
     {kRow, 8},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824 + 3 * 2176 + 1088},
    {"blk.3.ffn_down_shexp.weight",
     {kRow, 8},
     GgmlType::kQ4_0_ROCMFP4_FAST,
     61824 + 3 * 2176 + 2 * 1088},
    // blk.4: gate Q4_K (kernel-taken alone) beside up BF16; the fused
    // gate+up kernel needs one type, so both sides lift to Q8_0. down Q4_K
    // and the Q8_0 shared experts stay. 4096 elements of Q4_K -> 16*144 =
    // 2304 bytes.
    {"blk.4.ffn_gate_exps.weight", {kRow, 8, 2}, GgmlType::kQ4_K, 71616},
    {"blk.4.ffn_up_exps.weight", {kRow, 8, 2}, GgmlType::kBF16, 71616 + 2304},
    {"blk.4.ffn_down_exps.weight", {kRow, 8, 2}, GgmlType::kQ4_K, 71616 + 4608},
    {"blk.4.ffn_gate_shexp.weight", {kRow, 8}, GgmlType::kQ8_0, 71616 + 6912},
    {"blk.4.ffn_up_shexp.weight",
     {kRow, 8},
     GgmlType::kQ8_0,
     71616 + 6912 + 2176},
    {"blk.4.ffn_down_shexp.weight",
     {kRow, 8},
     GgmlType::kQ8_0,
     71616 + 6912 + 2 * 2176},
};

std::size_t TotalPayload() {
  return 71616 + 6912 + 3 * 2176;
}

// Fills one tensor's payload with a pattern and returns the expected Q8_0
// encoding (dequantize the source row, then QuantizeQ8_0), which is what the
// repack must produce byte for byte.
std::vector<std::uint8_t> FillTensor(std::vector<std::uint8_t>& image,
                                     std::size_t data_base, const Layout& t,
                                     std::uint64_t salt) {
  const std::uint64_t elements =
      t.dims[0] * t.dims[1] * (t.dims.size() > 2 ? t.dims[2] : 1);
  const std::uint64_t rows = elements / t.dims[0];
  auto* payload = image.data() + data_base + static_cast<std::size_t>(t.offset);
  std::vector<float> row(static_cast<std::size_t>(t.dims[0]));
  const std::size_t dst_row_bytes =
      superroc::quant::QuantizedRowBytes(GgmlType::kQ8_0, t.dims[0]);
  std::vector<std::uint8_t> expected(static_cast<std::size_t>(rows) *
                                     dst_row_bytes);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < t.dims[0]; ++i) {
      row[static_cast<std::size_t>(i)] =
          static_cast<float>(((r * 31 + i * 7 + salt) % 512) - 256) * 0.25F;
    }
    if (t.type == GgmlType::kF32) {
      std::memcpy(payload + r * t.dims[0] * 4, row.data(), row.size() * 4);
    } else if (t.type == GgmlType::kBF16) {
      for (std::size_t i = 0; i < row.size(); ++i) {
        const auto bits = static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(row[i]) >> 16U);
        std::memcpy(payload + r * row.size() * 2 + i * 2, &bits, 2);
      }
    } else if (t.type == GgmlType::kF16) {
      for (std::size_t i = 0; i < row.size(); ++i) {
        const auto bits = superroc::quant::FloatToFp16(row[i]);
        std::memcpy(payload + r * row.size() * 2 + i * 2, &bits, 2);
      }
    } else if (t.type == GgmlType::kQ4_0) {
      superroc::quant::QuantizeQ4_0(
          row.data(), payload + r * (row.size() / 32) * 18, row.size());
    } else {
      continue;  // Q8_0/Q6_K/Q2_K payloads stay 0xAB-filled; not re-encoded
    }
    std::vector<float> decoded(row.size());
    // Decode through the same host dequantizer the repack uses.
    if (t.type == GgmlType::kF32) {
      std::memcpy(decoded.data(), payload + r * t.dims[0] * 4,
                  decoded.size() * 4);
    } else if (t.type == GgmlType::kBF16) {
      for (std::size_t i = 0; i < decoded.size(); ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, payload + r * decoded.size() * 2 + i * 2, 2);
        decoded[i] =
            std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
      }
    } else if (t.type == GgmlType::kF16) {
      for (std::size_t i = 0; i < decoded.size(); ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, payload + r * decoded.size() * 2 + i * 2, 2);
        decoded[i] = superroc::quant::Fp16ToFloat(bits);
      }
    } else if (t.type == GgmlType::kQ4_0) {
      superroc::quant::DequantizeQ4_0(payload + r * (decoded.size() / 32) * 18,
                                      decoded.data(), decoded.size());
    }
    superroc::quant::QuantizeQ8_0(
        decoded.data(),
        expected.data() + static_cast<std::size_t>(r) * dst_row_bytes,
        decoded.size());
  }
  return expected;
}

void TestPlanAndRepack() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen35moe");
  for (const auto& t : kTensors) {
    builder.AddTensor(t.name, t.dims, t.type, t.offset);
  }
  auto image = builder.Build(TotalPayload());
  const std::size_t data_base = image.size() - TotalPayload();

  // Fill the blk.0 payloads (kTensors[1..5]) and blk.4's up payload with
  // patterns, and snapshot the Q8_0 encodings the repack must produce.
  // kTensors[0] is the attention tensor, kTensors[4] the blk.4 gate (Q4_K
  // has no test-side encoder, so its payload stays unfilled and only its
  // type and size are asserted).
  std::vector<std::vector<std::uint8_t>> expected;
  for (std::size_t i = 1; i <= 6; ++i) {
    expected.push_back(FillTensor(image, data_base, kTensors[i],
                                  static_cast<std::uint64_t>(i) * 13));
  }
  const auto blk4_up_expected = FillTensor(image, data_base, kTensors[23], 99);

  std::string error;
  auto reader = superroc::core::GgufReader::OpenMemory(image.data(),
                                                       image.size(), &error);
  Expect(reader != nullptr, "OpenMemory succeeds: " + error);

  // blk.0 keeps unsupported types (all six re-encoded), blk.1 and blk.3
  // hold kernel-taken mixes (nothing moves), blk.2 is incomplete (left for
  // the bind audit), blk.4 lifts its gate+up pair to one type.
  const auto plan =
      superroc::core::GgufReader::QwenMoeExpertReencodePlan(*reader);
  Expect(plan.size() == 8,
         "plan holds eight tensors, got " + std::to_string(plan.size()));
  for (std::size_t i = 0; i < plan.size(); ++i) {
    const std::size_t table = i < 6 ? i + 1 : (i == 6 ? 22 : 23);
    Expect(plan[i].name == kTensors[table].name,
           "plan entry " + std::to_string(i) + " names " +
               std::string(kTensors[table].name));
    Expect(plan[i].from == kTensors[table].type,
           "plan entry " + std::to_string(i) + " carries the source type");
  }

  const void* before[9] = {};
  for (std::size_t i = 0; i < 9; ++i) {
    before[i] = reader->FindTensor(kTensors[i].name)->data;
  }
  const void* kquant_before =
      reader->FindTensor("blk.1.ffn_gate_exps.weight")->data;
  const void* fp4_before =
      reader->FindTensor("blk.3.ffn_gate_exps.weight")->data;
  const void* fp4_shexp_before =
      reader->FindTensor("blk.3.ffn_down_shexp.weight")->data;
  const void* blk4_down_before =
      reader->FindTensor("blk.4.ffn_down_exps.weight")->data;

  auto repacked = superroc::core::GgufReader::RepackQwenMoeExperts(
      std::move(reader), &error);
  Expect(repacked != nullptr, "repack succeeds: " + error);

  for (std::size_t i = 1; i <= 6; ++i) {
    const auto* tensor = repacked->FindTensor(kTensors[i].name);
    Expect(tensor != nullptr && tensor->type == GgmlType::kQ8_0,
           std::string(kTensors[i].name) + " is Q8_0 after the repack");
    if (tensor == nullptr) {
      continue;
    }
    const std::uint64_t rows =
        kTensors[i].dims[1] *
        (kTensors[i].dims.size() > 2 ? kTensors[i].dims[2] : 1);
    Expect(tensor->size_bytes ==
               static_cast<std::size_t>(rows) *
                   superroc::quant::QuantizedRowBytes(GgmlType::kQ8_0, kRow),
           std::string(kTensors[i].name) + " has the Q8_0 size");
    Expect(std::memcmp(tensor->data, expected[i - 1].data(),
                       expected[i - 1].size()) == 0,
           std::string(kTensors[i].name) +
               " bytes match the direct dequant+QuantizeQ8_0 encoding");
  }

  const auto* attn = repacked->FindTensor("blk.0.attn_q.weight");
  Expect(attn != nullptr && attn->type == GgmlType::kF32 &&
             attn->data == before[0],
         "non-expert tensor keeps its pointer, type and bytes");

  const auto* kquant = repacked->FindTensor("blk.1.ffn_gate_exps.weight");
  Expect(kquant != nullptr && kquant->type == GgmlType::kQ8_0 &&
             kquant->data == kquant_before,
         "K-quant mix keeps its pointer (old code path)");
  const auto* kquant_down = repacked->FindTensor("blk.1.ffn_down_exps.weight");
  Expect(kquant_down != nullptr && kquant_down->type == GgmlType::kQ6_K,
         "K-quant down expert keeps its type");

  const auto* unreadable = repacked->FindTensor("blk.2.ffn_gate_exps.weight");
  Expect(unreadable != nullptr && unreadable->type == GgmlType::kQ2_K,
         "incomplete block with an unreadable type is left for the audit");

  const auto* fp4 = repacked->FindTensor("blk.3.ffn_gate_exps.weight");
  Expect(fp4 != nullptr && fp4->type == GgmlType::kQ4_0_ROCMFP4_FAST &&
             fp4->data == fp4_before,
         "FP4-rule routed expert keeps its pointer and type (old path)");
  const auto* fp4_shexp = repacked->FindTensor("blk.3.ffn_down_shexp.weight");
  Expect(fp4_shexp != nullptr &&
             fp4_shexp->type == GgmlType::kQ4_0_ROCMFP4_FAST &&
             fp4_shexp->data == fp4_shexp_before,
         "FP4-rule shared expert keeps its pointer and type (old path)");

  const auto* blk4_gate = repacked->FindTensor("blk.4.ffn_gate_exps.weight");
  Expect(blk4_gate != nullptr && blk4_gate->type == GgmlType::kQ8_0,
         "gate+up fixup lifts the Q4_K gate to Q8_0");
  const auto* blk4_up = repacked->FindTensor("blk.4.ffn_up_exps.weight");
  Expect(blk4_up != nullptr && blk4_up->type == GgmlType::kQ8_0 &&
             blk4_up->size_bytes == blk4_up_expected.size() &&
             std::memcmp(blk4_up->data, blk4_up_expected.data(),
                         blk4_up_expected.size()) == 0,
         "blk.4 up is Q8_0 and matches the direct encoding");
  const auto* blk4_down = repacked->FindTensor("blk.4.ffn_down_exps.weight");
  Expect(blk4_down != nullptr && blk4_down->type == GgmlType::kQ4_K &&
             blk4_down->data == blk4_down_before,
         "blk.4 down keeps its Q4_K bytes (kernel-taken)");

  const auto regions = repacked->GetMappedRegions();
  Expect(regions.size() == 2, "base region plus one anonymous region");
  const auto& anon = regions[1];
  Expect(anon.file_descriptor == -1 && anon.anonymous,
         "re-encode region is anonymous");
  const auto* gate = repacked->FindTensor("blk.0.ffn_gate_exps.weight");
  const auto begin = reinterpret_cast<std::uintptr_t>(gate->data);
  const auto region_base = reinterpret_cast<std::uintptr_t>(anon.data);
  Expect(begin >= region_base &&
             gate->size_bytes <= anon.size - (begin - region_base),
         "re-encoded tensor lives inside the anonymous region");
  Expect(repacked->GetIdentityRegions().data() != regions.data(),
         "identity regions stay the pre-repack regions");
  Expect(repacked->GetMetadataString("general.architecture") == "qwen35moe",
         "metadata still readable after the repack");
  Expect(
      superroc::core::GgufReader::QwenMoeExpertReencodePlan(*repacked).empty(),
      "plan on the repacked reader is empty (idempotent)");
}

void TestNoopCases() {
  std::string error;
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35moe");
    builder.AddTensor("blk.0.ffn_gate_exps.weight", {kRow, 8, 2},
                      GgmlType::kQ8_0, 0);
    builder.AddTensor("blk.0.ffn_up_exps.weight", {kRow, 8, 2}, GgmlType::kQ8_0,
                      4352);
    builder.AddTensor("blk.0.ffn_down_exps.weight", {kRow, 8, 2},
                      GgmlType::kQ8_0, 8704);
    builder.AddTensor("blk.0.ffn_gate_shexp.weight", {kRow, 8}, GgmlType::kQ8_0,
                      13056);
    builder.AddTensor("blk.0.ffn_up_shexp.weight", {kRow, 8}, GgmlType::kQ8_0,
                      13056 + 2176);
    builder.AddTensor("blk.0.ffn_down_shexp.weight", {kRow, 8}, GgmlType::kQ8_0,
                      13056 + 4352);
    auto image = builder.Build(13056 + 6528);
    auto reader = superroc::core::GgufReader::OpenMemory(image.data(),
                                                         image.size(), &error);
    Expect(reader != nullptr, "supported file opens: " + error);
    const auto* before = reader.get();
    auto same = superroc::core::GgufReader::RepackQwenMoeExperts(
        std::move(reader), &error);
    Expect(same.get() == before,
           "all-supported qwen35moe returns the same reader (old path)");
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35moe");
    builder.AddTensor("blk.0.ffn_gate_exps.weight", {kRow, 8, 2},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 0);
    builder.AddTensor("blk.0.ffn_up_exps.weight", {kRow, 8, 2},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 2176);
    builder.AddTensor("blk.0.ffn_down_exps.weight", {kRow, 8, 2},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 2 * 2176);
    builder.AddTensor("blk.0.ffn_gate_shexp.weight", {kRow, 8},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 3 * 2176);
    builder.AddTensor("blk.0.ffn_up_shexp.weight", {kRow, 8},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 3 * 2176 + 1088);
    builder.AddTensor("blk.0.ffn_down_shexp.weight", {kRow, 8},
                      GgmlType::kQ4_0_ROCMFP4_FAST, 3 * 2176 + 2 * 1088);
    auto image = builder.Build(3 * 2176 + 3 * 1088);
    auto reader = superroc::core::GgufReader::OpenMemory(image.data(),
                                                         image.size(), &error);
    Expect(reader != nullptr, "FP4-rule file opens: " + error);
    const auto* before = reader.get();
    auto same = superroc::core::GgufReader::RepackQwenMoeExperts(
        std::move(reader), &error);
    Expect(same.get() == before,
           "FP4-rule qwen35moe returns the same reader (old path)");
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "llama");
    builder.AddTensor("blk.0.ffn_gate_exps.weight", {kRow, 8, 2},
                      GgmlType::kBF16, 0);
    auto image = builder.Build(8192);
    auto reader = superroc::core::GgufReader::OpenMemory(image.data(),
                                                         image.size(), &error);
    Expect(reader != nullptr, "other-architecture file opens: " + error);
    const auto* before = reader.get();
    auto same = superroc::core::GgufReader::RepackQwenMoeExperts(
        std::move(reader), &error);
    Expect(same.get() == before,
           "non-qwen35moe architecture returns the same reader");
  }
}

// Flint keeps three expert matrices in a layer, Gemma 4 two (gate and up in
// one). A layer the kernels take as it is stays; of the others exactly the
// tensors that stand in the way go to Q8_0.
void TestOtherFamilies() {
  constexpr auto kFast = GgmlType::kQ4_0_ROCMFP4_FAST;
  constexpr auto kDual = GgmlType::kQ4_0_ROCMFP4;
  constexpr auto kQ4K = GgmlType::kQ4_K;
  constexpr auto kQ8 = GgmlType::kQ8_0;
  struct Layer {
    std::vector<GgmlType> types;
    std::vector<int> moved;
  };
  struct Family {
    const char* name;
    std::vector<const char*> tensors;
    std::vector<Layer> layers;
  };
  const Family families[] = {
      {"flint",
       {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"},
       {{{kFast, kFast, kFast}, {}},
        {{kQ4K, kQ4K, GgmlType::kQ5_K}, {}},
        {{GgmlType::kIQ4_XS, GgmlType::kIQ4_XS, kQ4K}, {0, 1}},
        {{kQ4K, GgmlType::kQ5_K, GgmlType::kIQ3_S}, {0, 1, 2}},
        {{kQ8, GgmlType::kBF16, kQ4K}, {1}},
        {{kDual, kFast, kFast}, {0, 1, 2}},
        {{kFast, kFast, kQ4K}, {0, 1}}}},
      {"gemma4",
       {"ffn_gate_up_exps", "ffn_down_exps"},
       {{{kFast, kFast}, {}},
        {{kQ8, kQ8}, {}},
        {{kQ4K, kQ4K}, {0, 1}},
        {{kQ8, kQ4K}, {1}},
        {{kDual, kFast}, {0, 1}}}}};
  for (const Family& family : families) {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", family.name);
    std::vector<std::string> names;
    std::vector<std::string> moved;
    std::size_t offset = 0;
    for (std::size_t il = 0; il < family.layers.size(); ++il) {
      const Layer& layer = family.layers[il];
      for (std::size_t i = 0; i < family.tensors.size(); ++i) {
        names.push_back("blk." + std::to_string(il) + "." + family.tensors[i] +
                        ".weight");
        builder.AddTensor(names.back(), {kRow, 8, 2}, layer.types[i], offset);
        offset +=
            (superroc::quant::EncodedSizeBytes(layer.types[i], kRow * 8 * 2) +
             31) /
            32 * 32;
      }
      for (const int i : layer.moved) {
        moved.push_back(names[names.size() - family.tensors.size() +
                              static_cast<std::size_t>(i)]);
      }
    }
    auto image = builder.Build(offset);
    std::string error;
    auto reader = superroc::core::GgufReader::OpenMemory(image.data(),
                                                         image.size(), &error);
    Expect(reader != nullptr, std::string(family.name) + " opens: " + error);
    if (reader == nullptr) {
      continue;
    }
    std::vector<std::string> planned;
    for (const auto& item :
         superroc::core::GgufReader::QwenMoeExpertReencodePlan(*reader)) {
      planned.emplace_back(item.name);
    }
    std::sort(planned.begin(), planned.end());
    std::sort(moved.begin(), moved.end());
    Expect(planned == moved, std::string(family.name) + ": the plan holds " +
                                 std::to_string(planned.size()) +
                                 " tensors, not the " +
                                 std::to_string(moved.size()) + " expected");
    auto repacked = superroc::core::GgufReader::RepackQwenMoeExperts(
        std::move(reader), &error);
    Expect(repacked != nullptr,
           std::string(family.name) + " repacks: " + error);
    if (repacked == nullptr) {
      continue;
    }
    for (const std::string& name : moved) {
      Expect(repacked->FindTensor(name)->type == kQ8, name + " is Q8_0");
    }
    Expect(superroc::core::GgufReader::QwenMoeExpertReencodePlan(*repacked)
               .empty(),
           std::string(family.name) + ": nothing is left to do");
  }
}

}  // namespace

int main() {
  TestPlanAndRepack();
  TestOtherFamilies();
  TestNoopCases();
  if (fails != 0) {
    std::cerr << fails << " assertion(s) failed\n";
    return 1;
  }
  std::cout << "gguf_qwen_moe_expert_repack_test passed\n";
  return 0;
}
