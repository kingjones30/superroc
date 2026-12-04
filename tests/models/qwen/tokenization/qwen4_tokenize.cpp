// Qwen4 tokenizer test + per-line parity probe against llama-tokenize.
//
// With no arguments (CTest): verifies qwen4 metadata flags, ignore_merges=true
// whole-piece lookup, absence of NFC normalization, and Qwen4 chat routing.
// With <gguf> <text-file> [--per-line] [--no-parse-special]: encodes the file
// (whole or line-by-line) and prints Python-style [id, ...] lists matching
// `llama-tokenize --ids`.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::kEndOfText;
using superroc::tokenization::kImEnd;
using superroc::tokenization::kImStart;
using superroc::tokenization::QwenChatTemplate;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;
using superroc::tokenization::TokenizerOptions;

void Expect(bool cond, std::string_view msg) {
  if (!cond) {
    std::cerr << "FAIL qwen4_tokenize: " << msg << "\n";
    std::exit(1);
  }
}

class GgufTokenizerBuilder {
public:
  GgufTokenizerBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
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

  void AddMetadataBool(std::string_view key, bool val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(superroc::core::GgufValueType::kBool));
    AppendPod(static_cast<std::uint8_t>(val ? 1 : 0));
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

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    const std::size_t rem = buffer_.size() % 32;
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
    const std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

int RunSelfTests() {
  std::vector<std::string> vocab;
  vocab.reserve(270);
  // Byte tokens: ASCII printable stays single char; non-ASCII/control uses GPT-2
  // spelling for bytes needed below, or raw single-char fallback.
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  const TokenId kWholeWordId = static_cast<TokenId>(vocab.size());
  vocab.emplace_back("hello");  // No merge rules produce "hello"!
  const TokenId kNfcId = static_cast<TokenId>(vocab.size());
  vocab.emplace_back("\xC3\xA9");  // U+00E9 precomposed (no GPT-2 remap for >=0xC0)
  vocab.emplace_back(kEndOfText);
  const TokenId kImStartId = static_cast<TokenId>(vocab.size());
  vocab.emplace_back(kImStart);
  const TokenId kImEndId = static_cast<TokenId>(vocab.size());
  vocab.emplace_back(kImEnd);

  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "qwen4");
  builder.AddMetadataBool("tokenizer.ggml.add_bos_token", false);
  builder.AddMetadataUint32("tokenizer.ggml.eos_token_id", kImEndId);
  builder.AddMetadataUint32("tokenizer.ggml.padding_token_id", kImStartId - 1);
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {});

  const auto bytes = builder.Build();
  std::string err;
  const auto reader =
      superroc::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &err);
  Expect(reader != nullptr, err);
  const auto tok = QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, err);

  Expect(tok->UsesQwen4PreTokenizer(), "UsesQwen4PreTokenizer is true");
  Expect(!tok->AddBosToken(), "add_bos_token is false");
  Expect(!tok->RawPromptBos().has_value(), "RawPromptBos is nullopt");
  Expect(tok->IsStopToken(kImEndId), "im_end is stop token");

  // ignore_merges=true: "hello" hits vocab directly without any merge rules.
  const auto hello = tok->Encode("hello");
  Expect(hello == std::vector<TokenId>{kWholeWordId},
         "ignore_merges emits whole-piece vocabulary token without merges");

  // No NFC normalization on qwen4: NFD "e\u0301" stays 3 raw UTF-8 bytes
  // ('e', 0xCC, 0x81), NOT collapsed into kNfcId.
  const auto nfd = tok->Encode("e\xCC\x81");
  Expect(nfd.size() == 3 &&
             std::find(nfd.begin(), nfd.end(), kNfcId) == nfd.end(),
         "qwen4 preserves decomposed NFD bytes without NFC normalization");

  // RenderAndTokenize routes Qwen4 tokenizer through Profile::kQwen4.
  const auto chat_ids = QwenChatTemplate::RenderAndTokenize(
      *tok, std::vector<ChatMessage>{{ChatRole::kUser, "hello"}}, {}, {}, &err);
  Expect(chat_ids.has_value(), err);
  const std::string decoded = tok->Decode(*chat_ids);
  Expect(decoded ==
             "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
             "<|im_start|>user\nhello<|im_end|>\n"
             "<|im_start|>assistant\n<think>",
         "RenderAndTokenize uses Qwen4 profile automatically");

  std::cout << "PASS qwen4_tokenize self-tests\n";
  return 0;
}

void PrintIds(const std::vector<TokenId>& ids) {
  std::printf("[");
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::printf(i == 0 ? "%u" : ", %u", ids[i]);
  }
  std::printf("]\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc <= 1) {
    return RunSelfTests();
  }

  bool per_line = false;
  bool parse_special = true;
  std::string gguf_path;
  std::string text_path;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--per-line") {
      per_line = true;
    } else if (arg == "--ids") {
      per_line = false;
    } else if (arg == "--no-parse-special") {
      parse_special = false;
    } else if (gguf_path.empty()) {
      gguf_path = argv[i];
    } else if (text_path.empty()) {
      text_path = argv[i];
    } else {
      std::fprintf(stderr,
                   "usage: qwen4_tokenize <gguf> <text-file> [--per-line|--ids] "
                   "[--no-parse-special]\n");
      return 2;
    }
  }
  if (gguf_path.empty() || text_path.empty()) {
    std::fprintf(stderr,
                 "usage: qwen4_tokenize <gguf> <text-file> [--per-line|--ids] "
                 "[--no-parse-special]\n");
    return 2;
  }

  std::string err;
  const auto reader = superroc::core::GgufReader::OpenFile(gguf_path, &err);
  if (!reader) {
    std::fprintf(stderr, "FAIL open gguf: %s\n", err.c_str());
    return 1;
  }
  const auto tok = QwenTokenizer::CreateFromGguf(*reader, &err);
  if (!tok) {
    std::fprintf(stderr, "FAIL tokenizer: %s\n", err.c_str());
    return 1;
  }

  TokenizerOptions opts;
  opts.add_bos = false;
  opts.add_eos = false;
  opts.parse_special_tokens = parse_special;

  std::ifstream input(text_path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "FAIL open text file: %s\n", text_path.c_str());
    return 1;
  }

  if (!per_line) {
    const std::string text{std::istreambuf_iterator<char>(input),
                           std::istreambuf_iterator<char>()};
    PrintIds(tok->Encode(text, opts));
    return 0;
  }

  std::string line;
  while (std::getline(input, line)) {
    PrintIds(tok->Encode(line, opts));
  }
  return 0;
}
