// North Mini Code tokenizer: type-3 control registration is family-gated.
// Synthetic vocabulary, CPU only.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

class GgufTokenizerBuilder {
public:
  GgufTokenizerBuilder() {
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

  void AddMetadataStringArray(std::string_view key,
                              const std::vector<std::string>& arr) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kArray));
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendPod(static_cast<std::uint64_t>(arr.size()));
    for (const auto& s : arr) {
      AppendString(s);
    }
    metadata_count_++;
  }

  void AddMetadataInt32Array(std::string_view key,
                             const std::vector<std::int32_t>& arr) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kArray));
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kInt32));
    AppendPod(static_cast<std::uint64_t>(arr.size()));
    for (const auto value : arr) {
      AppendPod(value);
    }
    metadata_count_++;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }
    return buffer_;
  }

private:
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
};

struct VocabIds {
  superroc::tokenization::TokenId control{0};
  superroc::tokenization::TokenId normal{0};
};

std::unique_ptr<superroc::tokenization::QwenTokenizer> Load(
    std::string_view pre, VocabIds* ids) {
  std::vector<std::string> vocab;
  std::vector<std::int32_t> types;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
    types.push_back(1);
  }
  vocab.emplace_back("h");
  types.push_back(1);
  vocab.emplace_back("e");
  types.push_back(1);
  vocab.emplace_back("l");
  types.push_back(1);
  vocab.emplace_back("o");
  types.push_back(1);
  vocab.emplace_back("he");
  types.push_back(1);
  vocab.emplace_back("hel");
  types.push_back(1);
  vocab.emplace_back("hell");
  types.push_back(1);
  ids->control = static_cast<superroc::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("hello");
  types.push_back(3);
  ids->normal = static_cast<superroc::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("hello");
  types.push_back(1);

  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", pre);
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges",
                                 {"h e", "he l", "hel l", "hell o"});
  builder.AddMetadataInt32Array("tokenizer.ggml.token_type", types);
  auto binary = builder.Build();
  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "reader open: " + err);
  auto tok =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "tokenizer from GGUF: " + err);
  return tok;
}

}  // namespace

int main() {
  VocabIds other_ids;
  auto other = Load("qwen35", &other_ids);
  superroc::tokenization::TokenizerOptions opts;
  opts.parse_special_tokens = true;
  const auto other_encoded = other->Encode("hello", opts);
  Expect(other_encoded.size() == 1, "other family encodes hello as one id");
  Expect(other_encoded.front() == other_ids.normal,
         "other family keeps the later normal piece id");
  Expect(!other->IsSpecialToken(other_ids.control),
         "other family does not mark the type-3 duplicate special");

  VocabIds family_ids;
  auto family = Load("cohere2moe", &family_ids);
  const auto family_encoded = family->Encode("hello", opts);
  Expect(family_encoded.size() == 1, "this family encodes hello as one id");
  Expect(family_encoded.front() == family_ids.control,
         "this family maps the duplicate spelling to the control id");
  Expect(family->IsSpecialToken(family_ids.control),
         "this family marks the type-3 duplicate special");

  VocabIds seat_ids;
  auto seat = Load("tiny_aya", &seat_ids);
  const auto seat_encoded = seat->Encode("hello", opts);
  Expect(seat_encoded.size() == 1 && seat_encoded.front() == seat_ids.control,
         "tiny_aya maps the duplicate spelling to the control id");

  std::cout << "north_tokenizer_test passed\n";
  return 0;
}
