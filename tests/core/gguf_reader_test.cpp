#include "src/core/gguf_reader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/mapped_prefetch.hpp"
#include "src/core/model_config.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/text_sampling_defaults.hpp"

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

// Helper to construct a synthetic valid GGUF binary in memory
class GgufBuilder {
public:
  GgufBuilder(std::uint32_t version = 3) {
    // Magic "GGUF"
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(version);
    // Reserve space for tensor_count and metadata_count (filled on Build)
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

  void AddMetadataUint32(std::string_view key, std::uint32_t val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kUint32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataUint64(std::string_view key, std::uint64_t val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kUint64));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataInt32(std::string_view key, std::int32_t val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kInt32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataFloat32(std::string_view key, float val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kFloat32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataBool(std::string_view key, bool val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(superroc::core::GgufValueType::kBool));
    std::uint8_t b = val ? 1 : 0;
    AppendPod(b);
    metadata_count_++;
  }

  void AddMetadataInt32Array(std::string_view key,
                             const std::vector<std::int32_t>& values) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kArray));
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kInt32));
    AppendPod(static_cast<std::uint64_t>(values.size()));
    for (const auto value : values) {
      AppendPod(value);
    }
    metadata_count_++;
  }

  template<class T>
  void AddMetadataArray(std::string_view key,
                        superroc::core::GgufValueType type,
                        const std::vector<T>& values) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kArray));
    AppendPod(static_cast<std::uint32_t>(type));
    AppendPod(static_cast<std::uint64_t>(values.size()));
    for (const auto value : values)
      AppendPod(value);
    ++metadata_count_;
  }

  void AddTensor(std::string_view name, const std::vector<std::uint64_t>& dims,
                 superroc::core::GgmlType type, std::uint64_t offset) {
    tensors_to_write_.push_back({std::string(name), dims, type, offset});
  }

  std::vector<std::uint8_t> Build(std::size_t payload_bytes = 1024) {
    // Patch metadata count
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));

    // Write tensors
    std::uint64_t tensor_count = tensors_to_write_.size();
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

    // Align to 32 bytes
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }

    // Fixtures carry the complete declared payload, just like real files.
    for (const auto& tensor : tensors_to_write_) {
      std::size_t elements = 1;
      for (auto dimension : tensor.dims)
        elements *= dimension;
      payload_bytes = std::max(
          payload_bytes,
          static_cast<std::size_t>(tensor.offset) +
              superroc::quant::EncodedSizeBytes(tensor.type, elements));
    }
    // Append payload dummy data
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
    std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
  std::vector<TensorRecord> tensors_to_write_;
};

void TestBasicGgufParsing() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen35");
  builder.AddMetadataString("general.name", "qwen3.5-4b-text");
  builder.AddMetadataUint32("qwen35.block_count", 36);
  builder.AddMetadataUint32("qwen35.embedding_length", 2560);
  builder.AddMetadataUint32("qwen35.feed_forward_length", 9728);
  builder.AddMetadataUint32("qwen35.attention.head_count", 20);
  builder.AddMetadataUint32("qwen35.attention.head_count_kv", 4);
  builder.AddMetadataUint32("qwen35.attention.key_length", 128);
  builder.AddMetadataUint32("qwen35.context_length", 32768);
  builder.AddMetadataUint32("qwen35.full_attention_interval", 4);
  builder.AddMetadataFloat32("qwen35.rope.freq_base", 1000000.0F);
  builder.AddMetadataInt32Array("qwen35.rope.dimension_sections",
                                {64, 0, 0, 0});

  builder.AddTensor("token_embd.weight", {2560, 8},
                    superroc::core::GgmlType::kBF16, 0);
  builder.AddTensor("blk.0.attn_q.weight", {256, 8},
                    superroc::core::GgmlType::kQ4_K, 64);
  builder.AddTensor("mtp.0.proj.weight", {256, 8},
                    superroc::core::GgmlType::kQ8_0, 128);

  auto binary = builder.Build(512);

  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds: " + err);
  Expect(reader->GetVersion() == 3, "GGUF version 3");
  Expect(reader->GetTensorCount() == 3, "3 tensors parsed");
  Expect(reader->GetMetadataCount() == 12, "12 metadata entries");

  // Metadata retrieval
  Expect(reader->GetMetadataString("general.architecture") == "qwen35",
         "Architecture is qwen35");
  Expect(reader->GetMetadataUint32("qwen35.block_count") == 36, "36 layers");
  Expect(reader->GetMetadataUint32("qwen35.embedding_length") == 2560,
         "Hidden size 2560");
  const auto* rope_sections =
      reader->FindMetadata("qwen35.rope.dimension_sections");
  Expect(rope_sections != nullptr, "signed integer array found");
  Expect(
      std::holds_alternative<std::vector<std::int64_t>>(rope_sections->value),
      "signed integer array retains its type");
  Expect(std::get<std::vector<std::int64_t>>(rope_sections->value) ==
             std::vector<std::int64_t>({64, 0, 0, 0}),
         "signed integer array values match");

  // Tensor inspection
  const auto* t0 = reader->FindTensor("token_embd.weight");
  Expect(t0 != nullptr, "token_embd.weight found");
  Expect(t0->dimensions.size() == 2, "2 dimensions");
  Expect(t0->dimensions[0] == 2560 && t0->dimensions[1] == 8,
         "Dimensions match");
  Expect(t0->type == superroc::core::GgmlType::kBF16, "BF16 type");
  Expect(t0->data != nullptr, "Valid memory mapped data pointer");

  const auto* t1 = reader->FindTensor("blk.0.attn_q.weight");
  Expect(t1 != nullptr, "blk.0.attn_q.weight found");
  Expect(t1->type == superroc::core::GgmlType::kQ4_K, "Q4_K type");

  // MTP presence
  Expect(reader->HasMtpTensors(), "MTP tensors detected");
  Expect(!reader->HasVisionTensors(), "No vision tensors");

  // Config extraction
  auto config = reader->ExtractModelConfig(&err);
  Expect(config.has_value(), "ExtractModelConfig succeeds: " + err);
  Expect(config->num_layers == 36, "36 layers");
  Expect(config->hidden_size == 2560, "2560 hidden size");
  Expect(config->head_dim == 128, "128 head dim");
  Expect(config->full_attention_interval == 4, "full_attention_interval 4");
  Expect(config->mtp_num_layers == 1, "MTP layer count 1");
  Expect(config->is_text_only, "is_text_only true");
  Expect(config->IsValidQwen(), "IsValidQwen true");
}

void TestQwen38_27BParsing() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen35");
  builder.AddMetadataString("general.name", "Qwen3.8-27B");
  builder.AddMetadataUint32("qwen35.block_count", 65);
  builder.AddMetadataUint32("qwen35.embedding_length", 5120);
  builder.AddMetadataUint32("qwen35.feed_forward_length", 17408);
  builder.AddMetadataUint32("qwen35.attention.head_count", 24);
  builder.AddMetadataUint32("qwen35.attention.head_count_kv", 4);
  builder.AddMetadataUint32("qwen35.attention.key_length", 256);
  builder.AddMetadataUint32("qwen35.context_length", 262144);
  builder.AddMetadataUint32("qwen35.full_attention_interval", 4);
  builder.AddMetadataUint32("qwen35.nextn_predict_layers", 1);
  builder.AddMetadataUint32("qwen35.ssm.conv_kernel", 4);
  builder.AddMetadataUint32("qwen35.ssm.state_size", 128);
  builder.AddMetadataUint32("qwen35.ssm.group_count", 16);
  builder.AddMetadataUint32("qwen35.ssm.time_step_rank", 48);
  builder.AddMetadataUint32("qwen35.ssm.inner_size", 6144);
  builder.AddMetadataUint32("qwen35.rope.dimension_count", 64);
  builder.AddMetadataFloat32("qwen35.rope.freq_base", 10000000.0F);

  builder.AddTensor("token_embd.weight", {5120, 8},
                    superroc::core::GgmlType::kBF16, 0);
  builder.AddTensor("blk.3.attn_q.weight", {256, 8},
                    superroc::core::GgmlType::kQ4_K, 64);
  builder.AddTensor("blk.63.ffn_gate.weight", {256, 8},
                    superroc::core::GgmlType::kQ4_K, 128);
  builder.AddTensor("blk.64.nextn.enorm.weight", {5120},
                    superroc::core::GgmlType::kQ8_0, 192);

  auto binary = builder.Build(512);

  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds: " + err);
  Expect(reader->GetTensorCount() == 4, "4 tensors parsed for 27B");

  // Config extraction and verification for 27B
  auto config = reader->ExtractModelConfig(&err);
  Expect(config.has_value(), "ExtractModelConfig succeeds for 27B: " + err);
  Expect(config->num_layers == 64, "64 layers for 27B");
  Expect(config->hidden_size == 5120, "5120 hidden size for 27B");
  Expect(config->intermediate_size == 17408, "17408 intermediate size for 27B");
  Expect(config->num_attention_heads == 24, "24 attention heads for 27B");
  Expect(config->num_key_value_heads == 4, "4 KV heads for 27B");
  Expect(config->head_dim == 256, "256 head dim for 27B");
  Expect(config->context_length == 262144, "262144 context length for 27B");
  Expect(config->full_attention_interval == 4,
         "full_attention_interval 4 for 27B");
  Expect(config->mtp_num_layers == 1, "MTP layer count 1 for 27B");
  Expect(config->AttentionSize() == 6144, "6144 full-attention width for 27B");
  Expect(config->FullAttentionLayerCount() == 16,
         "16 full-attention layers for 27B");
  Expect(config->SsmQkvSize() == 10240, "10240 SSM QKV width for 27B");
  Expect(config->SsmValueSize() == 128, "128 SSM value width for 27B");
  Expect(config->is_text_only, "is_text_only true for 27B");
  Expect(config->IsValidQwen(), "IsValidQwen true for 27B");
}

void WriteBinaryFile(const std::filesystem::path& path,
                     const std::vector<std::uint8_t>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  Expect(out.good(), "Write GGUF test shard");
}

void TestLoomGgufImport() {
  namespace fs = std::filesystem;
  using Reader = superroc::core::GgufReader;
  const auto root =
      fs::temp_directory_path() /
      ("superroc-loom-gguf-" + std::to_string(static_cast<long>(getpid())));
  const auto package = root / "local package";
  const auto path = package / "model.json";
  const auto request = "loom-gguf:" + package.string();
  Expect(fs::create_directory(root), "Create new temporary package root");
  fs::create_directories(package / "parameter");

  auto weight = [&](const fs::path& dst, const std::string& arch, int index) {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", arch);
    if (index >= 0) {
      builder.AddMetadataUint32("split.no", index);
      builder.AddMetadataUint32("split.count", 2);
      builder.AddMetadataInt32("split.tensors.count", 2);
    }
    builder.AddTensor(index == 1 ? "b" : "a", {4},
                      superroc::core::GgmlType::kF32, 0);
    WriteBinaryFile(dst, builder.Build(128));
  };
  const auto target = package / "parameter/model.gguf";
  weight(target, "llama", -1);
  weight(package / "parameter/model-00001.gguf", "qwen35", 0);
  weight(package / "parameter/model-00002.gguf", "qwen35", 1);
  weight(package / "unknown.gguf", "unknown", -1);
  weight(root / "outside.gguf", "llama", -1);
  fs::create_symlink(root / "outside.gguf", package / "escape.gguf");

  const std::string one =
      R"([{"path":"parameter/model.gguf","format":"gguf"}])";
  const std::string split =
      R"(["parameter/model-00001.gguf","parameter/model-00002.gguf"])";
  auto card = [&](const std::string& files, const std::string& kind = "text",
                  const std::string& other = "") {
    const auto variant = [](const std::string& list) {
      return R"({"services":{"language":{"parameters":{"model":{"files":)" +
             list + R"(},"draft":{"files":["absent.gguf"]}}}}})";
    };
    std::ofstream out(path);
    out << R"({"schema_version":1,"services":{"language":{"kind":")" << kind
        << R"("}},"variants":{"a":)" << variant(files);
    if (!other.empty())
      out << R"(,"b":)" << variant(other);
    out << R"(},"presets":{"p":{"variant":"a","service":"language"}}})";
    Expect(out.good(), "Write model card");
  };
  std::string error;
  auto reject = [&](const std::string& spec, std::string_view reason) {
    error.clear();
    Expect(!Reader::OpenFile(spec, &error) && error.find(reason) != error.npos,
           "Expected rejection " + std::string(reason) + ", got " + error);
  };
  card(one, "text", one);
  auto single = Reader::OpenFile(request, &error);
  Expect(single &&
             single->GetMetadataString("general.architecture") == "llama" &&
             single->FindTensor("a"),
         "Read unique target across variants: " + error);
  Expect(!Reader::OpenFile(request, nullptr, Reader::FileRole::kSidecar),
         "Do not silently use targets as sidecars");
  Expect(
      !Reader::OpenFile(path) && !Reader::OpenFile("loom:" + package.string()),
      "Leave raw cards and Loom programs alone");
  card(split, "text", one);
  reject(request, "multiple text targets");
  auto parts = Reader::OpenFile(request + "/model.json#p", &error,
                                Reader::FileRole::kMetadata);
  Expect(parts && parts->GetMappedRegions().size() == 2 &&
             parts->FindTensor("a") && parts->FindTensor("b"),
         "Load declared shards in order: " + error);
  reject(request + "#missing", "missing");
  card(one, "embedding");
  reject(request, "no text");
  card(R"(["parameter/model-00001.gguf"])");
  reject(request, "count");
  card(R"(["parameter/model-00002.gguf","parameter/model-00001.gguf"])");
  reject(request, "order");
  card(R"(["parameter/model.gguf","parameter/model.gguf"])");
  reject(request, "duplicate");
  card(R"(["unknown.gguf"])");
  reject(request, "unsupported target architecture");
  card(R"(["../outside.gguf"])");
  reject(request, "package-relative");
  card(R"(["escape.gguf"])");
  reject(request, "inside the package");
  card(R"([{"path":"parameter/model.gguf","format":"safetensors"}])");
  reject(request, "directly readable GGUF");
  card(R"(["missing.gguf"])");
  reject(request, "missing.gguf");
  std::ofstream(path) << R"({"schema_version":1,"schema_version":1})";
  reject(request, "duplicate");
  Expect(Reader::OpenFile(target) != nullptr, "Raw GGUF still works");
  fs::remove_all(root);
}

void TestSplitGgufDiscovery() {
  const auto temp_dir =
      std::filesystem::temp_directory_path() /
      ("superroc-gguf-reader-" + std::to_string(static_cast<long>(getpid())));
  std::filesystem::create_directories(temp_dir);
  const auto first_path = temp_dir / "model-00001-of-00002.gguf";
  const auto second_path = temp_dir / "model-00002-of-00002.gguf";

  GgufBuilder first;
  first.AddMetadataString("general.architecture", "qwen35");
  first.AddMetadataUint32("split.no", 0);
  first.AddMetadataUint32("split.count", 2);
  first.AddMetadataInt32("split.tensors.count", 2);
  first.AddTensor("token_embd.weight", {8, 4}, superroc::core::GgmlType::kBF16,
                  0);

  GgufBuilder second;
  second.AddMetadataUint32("split.no", 1);
  second.AddMetadataUint32("split.count", 2);
  second.AddMetadataInt32("split.tensors.count", 2);
  second.AddTensor("output_norm.weight", {4}, superroc::core::GgmlType::kF32,
                   0);

  WriteBinaryFile(first_path, first.Build(128));
  WriteBinaryFile(second_path, second.Build(128));

  std::string err;
  {
    GgufBuilder crowd;
    crowd.AddMetadataString("general.architecture", "qwen35");
    crowd.AddMetadataUint32("split.no", 0);
    crowd.AddMetadataUint32("split.count", 4097);
    crowd.AddTensor("token_embd.weight", {8, 4},
                    superroc::core::GgmlType::kBF16, 0);
    const auto crowd_path = temp_dir / "crowd-00001-of-04097.gguf";
    WriteBinaryFile(crowd_path, crowd.Build(128));
    Expect(superroc::core::GgufReader::OpenFile(crowd_path, &err) == nullptr &&
               err == "Invalid GGUF split count",
           "4,097 parts are refused: " + err);
  }
  const auto reader = superroc::core::GgufReader::OpenFile(second_path, &err);
  Expect(reader != nullptr, "Split reader opens from any shard: " + err);
  Expect(reader->GetTensorCount() == 2, "Split reader merges tensor indexes");
  Expect(reader->FindTensor("token_embd.weight") != nullptr,
         "Tensor from first shard found");
  Expect(reader->FindTensor("output_norm.weight") != nullptr,
         "Tensor from second shard found");
  Expect(reader->GetMappedRegions().size() == 2,
         "Split reader exposes two mapped regions");
  Expect(reader->GetData() == nullptr,
         "Split reader has no single contiguous backing pointer");

  GgufBuilder layer;
  layer.AddTensor("output_norm.weight", {4}, superroc::core::GgmlType::kBF16,
                  0);
  const auto extra = temp_dir / "extra.gguf";
  WriteBinaryFile(extra, layer.Build(128));
  setenv("SUPERROC_TENSOR_OVERLAY", extra.c_str(), 1);
  const auto joined = superroc::core::GgufReader::OpenFile(second_path, &err);
  unsetenv("SUPERROC_TENSOR_OVERLAY");
  Expect(joined && joined->GetMappedRegions().size() == 3 &&
             joined->GetIdentityRegions().size() == 3,
         "Both split parts and the overlay stay mapped: " + err);
  Expect(joined->GetMetadataString("general.architecture") == "qwen35" &&
             joined->FindTensor("token_embd.weight") &&
             joined->FindTensor("output_norm.weight") &&
             joined->FindTensor("output_norm.weight")->type ==
                 superroc::core::GgmlType::kBF16,
         "Overlay keeps split metadata and replaces the second part");

  std::filesystem::remove_all(temp_dir);
}

void TestSplitTensorTotals() {
  using Reader = superroc::core::GgufReader;
  const auto dir =
      std::filesystem::temp_directory_path() /
      ("superroc-gguf-totals-" + std::to_string(static_cast<long>(getpid())));
  Expect(std::filesystem::create_directory(dir), "Create split fixture");
  const auto first = dir / "model-00001-of-00002.gguf";
  const auto second = dir / "model-00002-of-00002.gguf";
  auto write = [&](int index, int total) {
    GgufBuilder shard;
    shard.AddMetadataUint32("split.no", index);
    shard.AddMetadataUint32("split.count", 2);
    if (total != 0)
      shard.AddMetadataInt32("split.tensors.count", total);
    shard.AddTensor(index ? "b" : "a", {4}, superroc::core::GgmlType::kF32, 0);
    WriteBinaryFile(index ? second : first, shard.Build(32));
  };
  write(0, 2);
  for (int total : {3, -1}) {
    write(1, total);
    for (const auto& entry : {first, second}) {
      std::string err;
      Expect(!Reader::OpenFile(entry, &err) &&
                 err.find("split.tensors.count") != std::string::npos,
             "Reject contradictory totals from either entry shard");
    }
    Expect(!Reader::OpenFile(first, nullptr, Reader::FileRole::kMetadata),
           "Reading only the tables rejects contradictory totals too");
  }
  write(1, 0);
  for (const auto& entry : {first, second})
    Expect(Reader::OpenFile(entry) != nullptr,
           "Secondary shards can omit the first shard's tensor total");
  write(0, 0);
  Expect(!Reader::OpenFile(first), "At least one total must be declared");
  std::filesystem::remove_all(dir);
}

void TestTensorOverlay() {
  const auto temp_dir =
      std::filesystem::temp_directory_path() /
      ("superroc-gguf-overlay-" + std::to_string(static_cast<long>(getpid())));
  std::filesystem::create_directories(temp_dir);
  const auto base_path = temp_dir / "model.gguf";
  const auto overlay_path = temp_dir / "overlay.gguf";
  const auto wrong_path = temp_dir / "wrong.gguf";
  const auto first_path = temp_dir / "first.gguf";
  const auto second_path = temp_dir / "second.gguf";
  const auto none_path = temp_dir / "none.gguf";

  GgufBuilder base;
  base.AddMetadataString("general.architecture", "qwen35");
  base.AddTensor("blk.0.attn_output.weight", {8, 4},
                 superroc::core::GgmlType::kBF16, 0);
  base.AddTensor("output_norm.weight", {4}, superroc::core::GgmlType::kF32, 64);
  GgufBuilder overlay;
  overlay.AddTensor("blk.0.attn_output.weight", {8, 4},
                    superroc::core::GgmlType::kF32, 0);
  overlay.AddTensor("blk.99.not_in_the_model.weight", {4},
                    superroc::core::GgmlType::kF32, 128);
  GgufBuilder wrong;
  wrong.AddTensor("output_norm.weight", {8}, superroc::core::GgmlType::kF32, 0);
  GgufBuilder first;
  first.AddTensor("blk.0.attn_output.weight", {8, 4},
                  superroc::core::GgmlType::kF32, 0);
  GgufBuilder second;
  second.AddTensor("blk.0.attn_output.weight", {8, 4},
                   superroc::core::GgmlType::kF16, 0);
  second.AddTensor("output_norm.weight", {4}, superroc::core::GgmlType::kBF16,
                   64);
  GgufBuilder none;
  none.AddTensor("blk.99.not_in_the_model.weight", {4},
                 superroc::core::GgmlType::kF32, 0);
  WriteBinaryFile(base_path, base.Build(128));
  WriteBinaryFile(overlay_path, overlay.Build(256));
  WriteBinaryFile(wrong_path, wrong.Build(64));
  WriteBinaryFile(first_path, first.Build(128));
  WriteBinaryFile(second_path, second.Build(256));
  WriteBinaryFile(none_path, none.Build(64));

  std::string err;
  setenv("SUPERROC_TENSOR_OVERLAY", overlay_path.c_str(), 1);
  {
    const auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr, "A model opens with an overlay: " + err);
    const auto* swapped = reader->FindTensor("blk.0.attn_output.weight");
    Expect(
        swapped != nullptr && swapped->type == superroc::core::GgmlType::kF32,
        "The overlay's tensor replaces the model's copy");
    Expect(reader->FindTensor("output_norm.weight")->type ==
               superroc::core::GgmlType::kF32,
           "A tensor the overlay does not hold stays");
    Expect(reader->FindTensor("blk.99.not_in_the_model.weight") == nullptr,
           "A tensor the model does not have is ignored");
    Expect(reader->GetTensorCount() == 2, "The tensor count stays the model's");
    Expect(reader->GetMappedRegions().size() == 2,
           "The overlay adds one mapped region");
    const auto* first =
        static_cast<const std::uint8_t*>(reader->GetMappedRegions()[1].data);
    const auto* data = static_cast<const std::uint8_t*>(swapped->data);
    Expect(data >= first && data < first + reader->GetMappedRegions()[1].size,
           "The replaced tensor's bytes come from the overlay");
  }
  {
    // A draft model, an MTP head or a vision projector is opened as a sidecar:
    // the overlay is for the model file, also when a name matches.
    const auto sidecar = superroc::core::GgufReader::OpenFile(
        base_path, &err, superroc::core::GgufReader::FileRole::kSidecar);
    Expect(sidecar != nullptr, "A sidecar opens with an overlay set: " + err);
    Expect(sidecar->FindTensor("blk.0.attn_output.weight")->type ==
               superroc::core::GgmlType::kBF16,
           "A sidecar keeps its own tensor");
    Expect(sidecar->GetMappedRegions().size() == 1,
           "A sidecar maps no overlay");
  }
  setenv("SUPERROC_TENSOR_OVERLAY", wrong_path.c_str(), 1);
  err.clear();
  Expect(superroc::core::GgufReader::OpenFile(base_path, &err) == nullptr &&
             !err.empty(),
         "An overlay tensor with other dimensions is refused");
  err.clear();
  Expect(superroc::core::GgufReader::OpenFile(
             base_path, &err, superroc::core::GgufReader::FileRole::kSidecar) !=
             nullptr,
         "A sidecar is not checked against the overlay: " + err);
  // Two files with different tensors: both replace the model's copies.
  setenv("SUPERROC_TENSOR_OVERLAY",
         (first_path.string() + ";" + second_path.string()).c_str(), 1);
  {
    err.clear();
    const auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr, "Two overlay files open: " + err);
    Expect(reader->FindTensor("blk.0.attn_output.weight")->type ==
               superroc::core::GgmlType::kF16,
           "Two files holding one tensor: the later file wins");
    Expect(reader->FindTensor("output_norm.weight")->type ==
               superroc::core::GgmlType::kBF16,
           "Two files with different tensors: both replace");
    Expect(reader->GetTensorCount() == 2, "Two files keep the tensor count");
    Expect(reader->GetMappedRegions().size() == 3,
           "Two files add two mapped regions");
  }
  // Their number has a limit, and the message names it.
  {
    std::string many;
    for (int i = 0; i < 257; ++i)
      many += first_path.string() + ";";
    setenv("SUPERROC_TENSOR_OVERLAY", many.c_str(), 1);
    err.clear();
    Expect(superroc::core::GgufReader::OpenFile(base_path, &err) == nullptr &&
               err.find("257, at most 256") != std::string::npos,
           "257 overlay files are refused: " + err);
  }
  // The other order: the first file now wins the shared tensor.
  setenv("SUPERROC_TENSOR_OVERLAY",
         (second_path.string() + ";" + first_path.string()).c_str(), 1);
  {
    err.clear();
    const auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr, "Swapped overlay files open: " + err);
    Expect(reader->FindTensor("blk.0.attn_output.weight")->type ==
               superroc::core::GgmlType::kF32,
           "Swapped files: the later file wins again");
    Expect(reader->FindTensor("output_norm.weight")->type ==
               superroc::core::GgmlType::kBF16,
           "Swapped files keep the tensor only one file holds");
  }
  // A wrong dimension in the second file fails the load.
  setenv("SUPERROC_TENSOR_OVERLAY",
         (first_path.string() + ";" + wrong_path.string()).c_str(), 1);
  {
    err.clear();
    Expect(superroc::core::GgufReader::OpenFile(base_path, &err) == nullptr &&
               err.find("output_norm.weight") != std::string::npos,
           "A wrong dimension in the second file is refused: " + err);
  }
  // A missing second file fails the load with its name in the message.
  const std::string missing = (temp_dir / "missing.gguf").string();
  setenv("SUPERROC_TENSOR_OVERLAY",
         (first_path.string() + ";" + missing).c_str(), 1);
  {
    err.clear();
    Expect(superroc::core::GgufReader::OpenFile(base_path, &err) == nullptr &&
               err.find(missing) != std::string::npos,
           "A missing second file is refused with its name: " + err);
  }
  // A file with no fitting tensor is dropped: the load reads as one file.
  setenv("SUPERROC_TENSOR_OVERLAY",
         (none_path.string() + ";" + first_path.string()).c_str(), 1);
  {
    err.clear();
    const auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr,
           "A fitting file after a dropped one opens: " + err);
    Expect(reader->FindTensor("blk.0.attn_output.weight")->type ==
               superroc::core::GgmlType::kF32,
           "The dropped file changes nothing");
    Expect(reader->GetMappedRegions().size() == 2,
           "The dropped file adds no mapped region");
  }
  // A trailing or leading ';' adds no file: both read exactly like one file.
  for (const std::string value :
       {first_path.string() + ";", ";" + first_path.string()}) {
    setenv("SUPERROC_TENSOR_OVERLAY", value.c_str(), 1);
    err.clear();
    const auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr,
           "An overlay list with an empty piece opens: " + err);
    Expect(reader->FindTensor("blk.0.attn_output.weight")->type ==
                   superroc::core::GgmlType::kF32 &&
               reader->GetTensorCount() == 2 &&
               reader->GetMappedRegions().size() == 2,
           "An empty piece behaves like the single file");
  }
  // A later file replaces only the shared name. The other tensor must
  // still point into the first overlay through a move of the whole reader.
  {
    std::string layers = second_path.string();
    for (int i = 0; i < 7; ++i)
      layers += ";" + first_path.string();
    setenv("SUPERROC_TENSOR_OVERLAY", layers.c_str(), 1);
    err.clear();
    auto reader = superroc::core::GgufReader::OpenFile(base_path, &err);
    Expect(reader != nullptr, "Eight overlays open: " + err);
    auto moved = std::move(*reader);
    reader.reset();
    const auto regions = moved.GetMappedRegions();
    Expect(regions.size() == 9 && moved.GetIdentityRegions().size() == 9,
           "All nine mappings participate in model identity");
    std::size_t total = 0;
    for (const auto& region : regions)
      total += region.size;
    Expect(moved.GetSize() == total && moved.GetData() == nullptr,
           "Multi-file reader preserves the sum of its sizes");
    Expect(moved.GetMetadataString("general.architecture") == "qwen35",
           "Base metadata survives the move");
    const auto in = [&](std::string_view name, std::size_t index) {
      const auto* tensor = moved.FindTensor(name);
      if (!tensor)
        return false;
      const auto p = reinterpret_cast<std::uintptr_t>(tensor->data);
      const auto b = reinterpret_cast<std::uintptr_t>(regions[index].data);
      return p >= b && p - b < regions[index].size;
    };
    Expect(in("output_norm.weight", 1), "First matching mapping survives");
    Expect(in("blk.0.attn_output.weight", 8), "Last matching mapping wins");
  }
  unsetenv("SUPERROC_TENSOR_OVERLAY");
  std::filesystem::remove_all(temp_dir);
}

void TestVisionExclusionValidation() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen35");
  builder.AddMetadataUint32("qwen35.block_count", 36);
  builder.AddMetadataUint32("qwen35.embedding_length", 2560);
  builder.AddMetadataUint32("qwen35.feed_forward_length", 9728);
  builder.AddMetadataUint32("qwen35.attention.head_count", 20);
  builder.AddMetadataUint32("qwen35.attention.head_count_kv", 4);
  builder.AddMetadataUint32("qwen35.attention.key_length", 128);

  // Add vision encoder tensor
  builder.AddTensor("model.visual.patch_embed.weight", {768, 3, 14, 14},
                    superroc::core::GgmlType::kF16, 0);

  auto binary = builder.Build();

  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds");
  Expect(reader->HasVisionTensors(), "Vision tensors detected");

  // Must fail closed on text-only contract
  auto config = reader->ExtractModelConfig(&err);
  Expect(!config.has_value(),
         "Config extraction fails closed when vision weights present");
  Expect(err.find("vision") != std::string::npos,
         "Error mentions vision rejection");
}

void TestQuantizationLabel() {
  // The label the benchmark table prints, derived from the tensor table rather
  // than from `general.file_type`: the Unsloth UD-Q8_K_XL artifact records
  // ftype 15 (Q4_K_M) over Q8_0 weights, so a recorded ftype cannot be trusted
  // and must not override what the tensors say.
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddMetadataUint32("general.file_type", 15);
    builder.AddTensor("token_embd.weight", {256, 256},
                      superroc::core::GgmlType::kQ8_0, 0);
    builder.AddTensor("blk.0.attn_norm.weight", {64},
                      superroc::core::GgmlType::kF32, 64);
    builder.AddTensor("blk.1.attn_norm.weight", {64},
                      superroc::core::GgmlType::kF32, 128);
    builder.AddTensor("blk.2.attn_norm.weight", {64},
                      superroc::core::GgmlType::kF32, 192);
    auto binary = builder.Build(512);
    std::string err;
    auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                         binary.size(), &err);
    Expect(reader != nullptr, "Q8_0 label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "Q8_0",
           "dominant type beats a stale ftype and F32 norms outnumbering it");
  }
  {
    // A mixed shard: no single format holds four fifths of the weights, so the
    // label has to say so instead of claiming the file is its largest format.
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddTensor("blk.0.ffn_up.weight", {256, 16},
                      superroc::core::GgmlType::kQ5_K, 0);
    builder.AddTensor("blk.0.ffn_gate.weight", {256, 8},
                      superroc::core::GgmlType::kIQ4_XS, 64);
    builder.AddTensor("blk.0.attn_qkv.weight", {256, 4},
                      superroc::core::GgmlType::kQ4_K, 128);
    auto binary = builder.Build(512);
    std::string err;
    auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                         binary.size(), &err);
    Expect(reader != nullptr, "mixed label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "Q5_K mixed",
           "a shard with no dominant format is reported as mixed");
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "qwen35");
    builder.AddTensor("blk.0.ffn_up.weight", {256, 256},
                      superroc::core::GgmlType::kBF16, 0);
    auto binary = builder.Build(512);
    std::string err;
    auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                         binary.size(), &err);
    Expect(reader != nullptr, "BF16 label reader opens: " + err);
    Expect(reader->GetQuantizationLabel() == "BF16",
           "a single-format artifact is named without a suffix");
  }
}

void TestMalformedGgufRejection() {
  // Bad magic
  const std::uint8_t bad_magic[24] = {'N', 'O', 'P', 'E', 3, 0, 0, 0};
  std::string err;
  auto r1 = superroc::core::GgufReader::OpenMemory(bad_magic, sizeof(bad_magic),
                                                   &err);
  Expect(r1 == nullptr, "Bad magic rejected");

  // Truncated buffer
  const std::uint8_t truncated[10] = {'G', 'G', 'U', 'F'};
  auto r2 = superroc::core::GgufReader::OpenMemory(truncated, sizeof(truncated),
                                                   &err);
  Expect(r2 == nullptr, "Truncated buffer rejected");
}

void TestHostileHeaders() {
  const auto rejects = [](const std::vector<std::uint8_t>& bytes) {
    std::string error;
    Expect(!superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size(),
                                                   &error),
           "malformed GGUF must fail closed");
    Expect(!error.empty(), "failed parse explains rejection");
  };
  const auto patch = [](auto& bytes, std::size_t offset, auto value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  for (std::size_t offset : {8U, 16U}) {
    auto bytes = GgufBuilder{}.Build(0);
    patch(bytes, offset, UINT64_MAX);
    rejects(bytes);
  }
  for (std::uint32_t alignment : {0U, 3U, UINT32_MAX}) {
    GgufBuilder builder;
    builder.AddMetadataUint32("general.alignment", alignment);
    rejects(builder.Build());
  }
  {
    GgufBuilder builder;
    builder.AddMetadataString("x", "y");
    auto original = builder.Build();
    for (std::size_t offset : {24U, 37U}) {
      auto bytes = original;
      patch(bytes, offset, UINT64_MAX);
      rejects(bytes);
    }
    auto bytes = original;
    patch(bytes, 33, std::uint32_t{0x108});  // Must not truncate to STRING.
    rejects(bytes);
  }
  for (const auto type : {superroc::core::GgufValueType::kString,
                          superroc::core::GgufValueType::kUint64,
                          superroc::core::GgufValueType::kInt32,
                          superroc::core::GgufValueType::kFloat32}) {
    GgufBuilder builder;
    builder.AddMetadataArray<std::uint64_t>("x", type, {});
    auto bytes = builder.Build();
    patch(bytes, 41, UINT64_MAX);
    rejects(bytes);
  }
  {
    GgufBuilder builder;
    builder.AddMetadataUint32("x", 0);
    builder.AddMetadataUint32("x", 1);
    rejects(builder.Build());
  }
  {
    GgufBuilder builder;
    builder.AddTensor("x", {32}, superroc::core::GgmlType::kQ8_0, 0);
    auto original = builder.Build(34);
    auto bytes = original;
    bytes.pop_back();
    rejects(bytes);  // Tensor start fits, final byte does not.
    bytes = original;
    patch(bytes, 37, UINT64_MAX);  // Dimension/product overflow.
    rejects(bytes);
    bytes = original;
    patch(bytes, 45, std::uint32_t{0x10008});  // No narrowing of storage type.
    rejects(bytes);
    bytes = original;
    patch(bytes, 49, UINT64_MAX);  // Tensor offset overflow.
    rejects(bytes);
    bytes = original;
    patch(bytes, 49, std::uint64_t{1});  // Unaligned offset.
    rejects(bytes);
  }
}

void TestVisionMetadataArrays() {
  GgufBuilder builder;
  builder.AddMetadataArray<float>("clip.vision.image_mean",
                                  superroc::core::GgufValueType::kFloat32,
                                  {0.5F, 0.5F, 0.5F});
  builder.AddMetadataArray<double>(
      "float64-array", superroc::core::GgufValueType::kFloat64, {1.25, -0.25});
  builder.AddMetadataArray<std::uint8_t>("clip.vision.is_deepstack_layers",
                                         superroc::core::GgufValueType::kBool,
                                         {0, 1, 0});
  auto bytes = builder.Build();
  auto reader =
      superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "vision metadata parses");
  Expect(std::get<std::vector<double>>(
             reader->FindMetadata("clip.vision.image_mean")->value) ==
             std::vector<double>({0.5, 0.5, 0.5}),
         "vision normalization metadata is retained");
  Expect(std::get<std::vector<double>>(
             reader->FindMetadata("float64-array")->value) ==
             std::vector<double>({1.25, -0.25}),
         "float64 array precision is retained");
  Expect(std::get<std::vector<std::uint64_t>>(
             reader->FindMetadata("clip.vision.is_deepstack_layers")->value) ==
             std::vector<std::uint64_t>({0, 1, 0}),
         "deepstack flags are retained");
}

void TestFileSampling() {
  using superroc::MakerModel;
  using superroc::sampling::FileSampling;
  using superroc::sampling::ReadFileSampling;
  using superroc::sampling::ResolveTextSampling;
  using superroc::sampling::SamplingConfig;
  using superroc::sampling::SamplingOverrides;
  const auto read = [](GgufBuilder& builder) {
    auto bytes = builder.Build();
    auto reader =
        superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
    Expect(reader != nullptr, "a file with sampling keys parses");
    return ReadFileSampling(*reader);
  };
  GgufBuilder full;
  full.AddMetadataInt32("general.sampling.top_k", 64);
  full.AddMetadataFloat32("general.sampling.top_p", 0.95F);
  full.AddMetadataFloat32("general.sampling.temp", 1.0F);
  const FileSampling file = read(full);
  Expect(file.temperature == 1.0F && file.top_k == 64 && file.top_p == 0.95F &&
             !file.min_p && !file.repeat_penalty && !file.repeat_last_n,
         "the file's recommendation is read, what it leaves out stays empty");

  // A family without a preset takes the file's values.
  auto got = ResolveTextSampling(MakerModel::kUnspecified, false,
                                 SamplingConfig{}, SamplingOverrides{}, file);
  Expect(got.temperature == 1.0F && got.top_k == 64 && got.top_p == 0.95F &&
             got.min_p == 0.0F && got.repeat_penalty == 1.0F,
         "a server without sampling flags follows the file");
  // The operator's own flags win one by one.
  SamplingOverrides supplied;
  supplied.temperature = true;
  got = ResolveTextSampling(MakerModel::kUnspecified, true, SamplingConfig{},
                            supplied, file);
  Expect(got.temperature == 0.0F && got.top_k == 64 &&
             got.can_use_unmodified_argmax(),
         "--temperature 0 stays greedy");
  // Presets know what changes without thinking; a file does not.
  got = ResolveTextSampling(MakerModel::kQwen38, false, SamplingConfig{},
                            SamplingOverrides{}, file);
  Expect(got.temperature == 0.7F && got.top_k == 20 && got.top_p == 0.8F,
         "a preset is not touched by the file");

  GgufBuilder none;
  none.AddMetadataString("general.architecture", "gemma4");
  got = ResolveTextSampling(MakerModel::kUnspecified, true, SamplingConfig{},
                            SamplingOverrides{}, read(none));
  Expect(got.temperature == 0.0F && got.top_k == 0 && got.top_p == 1.0F,
         "a file without the keys stays greedy");

  // Where the file says nothing the maker's own values count.
  got = ResolveTextSampling(MakerModel::kFlint, true, SamplingConfig{},
                            SamplingOverrides{}, read(none));
  Expect(got.temperature == 1.0F && got.top_k == 20 && got.top_p == 0.95F &&
             got.min_p == 0.0F,
         "a Flint file without keys");
  got = ResolveTextSampling(MakerModel::kNemoChonk, true, SamplingConfig{},
                            SamplingOverrides{}, read(none));
  Expect(got.temperature == 1.0F && got.top_k == 0 && got.top_p == 1.0F &&
             got.min_p == 0.005F,
         "a NemoChonk file without keys");
  GgufBuilder own;
  own.AddMetadataFloat32("general.sampling.temp", 0.5F);
  got = ResolveTextSampling(MakerModel::kFlint, true, SamplingConfig{},
                            SamplingOverrides{}, read(own));
  Expect(got.temperature == 0.5F && got.top_k == 0 && got.top_p == 1.0F,
         "a file with a key of its own is taken as it is");

  // The values follow the mode, by what each maker's page names.
  struct Values {
    MakerModel model;
    bool thinking;
    float temperature;
    float top_p;
    int top_k;
    float presence;
  };
  for (const Values& want :
       {Values{MakerModel::kQwen4, true, 1.0F, 0.95F, 20, 0.0F},
        Values{MakerModel::kQwen4, false, 0.7F, 0.8F, 20, 1.5F},
        Values{MakerModel::kQwen38, true, 1.0F, 0.95F, 20, 0.0F},
        Values{MakerModel::kQwen38, false, 0.7F, 0.8F, 20, 1.5F},
        Values{MakerModel::kAgentVenus, true, 1.0F, 0.95F, 20, 0.0F},
        Values{MakerModel::kAgentVenus, false, 1.0F, 0.95F, 20, 0.0F},
        Values{MakerModel::kGemma4, true, 1.0F, 0.95F, 64, 0.0F},
        Values{MakerModel::kGemma4, false, 1.0F, 0.95F, 64, 0.0F},
        Values{MakerModel::kGlimmer15, true, 1.0F, 0.95F, 64, 0.0F},
        Values{MakerModel::kGlimmer1, true, 1.0F, 0.95F, 64, 0.0F},
        Values{MakerModel::kInkling2, true, 1.0F, 1.0F, 0, 0.0F},
        Values{MakerModel::kFlint, true, 1.0F, 0.95F, 20, 0.0F},
        Values{MakerModel::kLing3, true, 0.6F, 0.95F, 20, 0.0F}}) {
    got = ResolveTextSampling(want.model, want.thinking, SamplingConfig{},
                              SamplingOverrides{});
    Expect(got.temperature == want.temperature && got.top_p == want.top_p &&
               got.top_k == want.top_k && got.presence_penalty == want.presence,
           std::string(superroc::MakerProfileOf(want.model).name) +
               (want.thinking ? " with" : " without") + " a thought");
  }

  GgufBuilder bad;
  bad.AddMetadataFloat32("general.sampling.temp",
                         std::numeric_limits<float>::quiet_NaN());
  bad.AddMetadataFloat32("general.sampling.top_p", 0.0F);
  bad.AddMetadataFloat32("general.sampling.min_p", 1.5F);
  bad.AddMetadataInt32("general.sampling.top_k", -1);
  bad.AddMetadataFloat32("general.sampling.penalty_repeat", 0.0F);
  bad.AddMetadataString("general.sampling.penalty_last_n", "64");
  const FileSampling refused = read(bad);
  Expect(!refused.temperature && !refused.top_p && !refused.min_p &&
             !refused.top_k && !refused.repeat_penalty &&
             !refused.repeat_last_n,
         "values that no request could use are left out");
}

void TestSlidingWindowPattern() {
  GgufBuilder builder;
  builder.AddMetadataUint32("period", 4);
  builder.AddMetadataUint32("every", 1);
  builder.AddMetadataUint32("none", 0);
  builder.AddMetadataInt32Array("explicit", {0, 1, 0});
  auto binary = builder.Build(0);
  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "sliding window patterns parse");
  using Pattern = std::vector<std::uint64_t>;
  Expect(reader->SlidingWindowPattern("period", 5) == Pattern{1, 1, 1, 0, 1},
         "period counts full attention from the first layer");
  Expect(reader->SlidingWindowPattern("every", 3) == Pattern{0, 0, 0},
         "period one is full attention");
  Expect(reader->SlidingWindowPattern("none", 3).empty(),
         "period zero has no pattern");
  Expect(reader->SlidingWindowPattern("explicit", 3) == Pattern{0, 1, 0},
         "an explicit list keeps its order");
  const auto limit =
      static_cast<std::uint32_t>(superroc::core::ModelConfig{}.use_rope.size());
  Expect(reader->SlidingWindowPattern("period", limit).size() == limit,
         "the largest supported layer count fits");
  Expect(reader->SlidingWindowPattern("period", limit + 1).empty(),
         "unsupported layer counts must not expand a period");
}

void TestNarrowIntegerArrays() {
  // Writers store small integer lists in the narrowest type. Each width must
  // decode, and an array must never read back as a scalar.
  using superroc::core::GgufValueType;
  GgufBuilder builder;
  builder.AddMetadataArray<std::uint8_t>("u8", GgufValueType::kUint8,
                                         {0, 255, 7});
  builder.AddMetadataArray<std::uint16_t>("u16", GgufValueType::kUint16,
                                          {65535, 2});
  builder.AddMetadataArray<std::int8_t>("i8", GgufValueType::kInt8, {-128, 5});
  builder.AddMetadataArray<std::int16_t>("i16", GgufValueType::kInt16,
                                         {-32768, 32767});
  auto bytes = builder.Build();
  auto reader =
      superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "narrow integer arrays parse");
  Expect(
      std::get<std::vector<std::uint64_t>>(reader->FindMetadata("u8")->value) ==
          std::vector<std::uint64_t>({0, 255, 7}),
      "uint8 array is decoded");
  Expect(std::get<std::vector<std::uint64_t>>(
             reader->FindMetadata("u16")->value) ==
             std::vector<std::uint64_t>({65535, 2}),
         "uint16 array is decoded");
  Expect(
      std::get<std::vector<std::int64_t>>(reader->FindMetadata("i8")->value) ==
          std::vector<std::int64_t>({-128, 5}),
      "int8 array is decoded with its sign");
  Expect(
      std::get<std::vector<std::int64_t>>(reader->FindMetadata("i16")->value) ==
          std::vector<std::int64_t>({-32768, 32767}),
      "int16 array is decoded with its sign");
  Expect(!reader->GetMetadataUint32("u8") && !reader->GetMetadataUint64("i16"),
         "an integer array is not a scalar");
}

void TestIntegerRoutingTensor() {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "deepseek4");
  // DS4 uses dense int32 token-to-expert tables, not quantized rows.
  builder.AddTensor("blk.0.ffn_gate_tid2eid.weight", {6, 64},
                    superroc::core::GgmlType::kI32, 0);
  auto bytes = builder.Build(6 * 64 * sizeof(std::int32_t));
  std::string error;
  auto reader = superroc::core::GgufReader::OpenMemory(bytes.data(),
                                                       bytes.size(), &error);
  Expect(reader != nullptr, "integer expert routing table loads: " + error);
  const auto* table = reader->FindTensor("blk.0.ffn_gate_tid2eid.weight");
  Expect(table && table->type == superroc::core::GgmlType::kI32 &&
             table->size_bytes == 6 * 64 * sizeof(std::int32_t),
         "integer routing payload retains its storage type and exact extent");
  bytes.pop_back();
  Expect(!superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size(),
                                                 &error),
         "truncated integer routing table is rejected");
  Expect(superroc::quant::EncodedSizeBytes(
             superroc::core::GgmlType::kI32,
             std::numeric_limits<std::size_t>::max() / 4 + 1) == 0,
         "integer routing extent overflow is rejected");
}

void TestMappedPrefetch() {
  char path[] = "/tmp/superroc-prefetch-XXXXXX";
  const int fd = mkstemp(path);
  Expect(fd >= 0, "create prefetch fixture");
  unlink(path);
  constexpr std::size_t bytes = (17U << 20) + 7;
  Expect(ftruncate(fd, bytes) == 0, "size two-chunk prefetch fixture");
  const char marker = 'Q';
  Expect(pwrite(fd, &marker, 1, bytes - 1) == 1, "write tail marker");
  auto* data = static_cast<const char*>(
      mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
  Expect(data != MAP_FAILED, "map prefetch fixture");
  superroc::core::PrefaultMappedRange(data + 13, bytes - 13);
  Expect(data[13] == 0 && data[bytes - 1] == marker,
         "parallel unaligned prefetch preserves the complete readable range");
  superroc::core::PrefaultMappedRange(nullptr, 0);
  Expect(ftruncate(fd, 4096) == 0, "truncate mapped fixture");
  bool rejected = false;
  try {
    superroc::core::PrefaultMappedRange(data, bytes);
  } catch (const std::system_error&) {
    rejected = true;
  }
  Expect(rejected, "failed parallel reads are joined and propagated");
  munmap(const_cast<char*>(data), bytes);
  close(fd);
}

}  // namespace

int main() {
  TestMappedPrefetch();
  TestIntegerRoutingTensor();
  TestVisionMetadataArrays();
  TestSlidingWindowPattern();
  TestNarrowIntegerArrays();
  TestFileSampling();
  std::cout << "Running GgufReader unit tests...\n";
  TestBasicGgufParsing();
  TestQwen38_27BParsing();
  TestSplitGgufDiscovery();
  TestSplitTensorTotals();
  TestLoomGgufImport();
  TestTensorOverlay();
  TestVisionExclusionValidation();
  TestQuantizationLabel();
  TestMalformedGgufRejection();
  TestHostileHeaders();
  std::cout << "All GgufReader tests passed successfully!\n";
  return 0;
}
