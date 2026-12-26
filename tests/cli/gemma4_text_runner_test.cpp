// gemma4_text_runner_test -- the constraint vocabulary of the Gemma 4 runner
// (CPU, no device, no model file).
//
// The vocabulary is what response_format is served through: one piece per
// token of the Gemma tokenizer, so a JSON grammar is satisfied by reply text
// alone. The checks here are the spellings that rule lives on -- a piece with
// the word mark, a byte token, the control tokens that must never match, the
// thought channel a reply may still open and close -- and one walk of a small
// schema through the mask, the accepted states and the stop.
//
// The tokenizer is read from a GGUF written into memory: the Gemma mode is
// named by tokenizer.ggml.model, and the word-mark and byte-token decodes need
// it.

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/gemma4/constraint.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::sampling::ConstraintVocabulary;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL gemma4_text_runner_test: %s\n", what.c_str());
    ++failures;
  }
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
  }
}

void PutU64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
  }
}

/// A GGUF string: u64 length, then the bytes.
void PutStr(std::vector<std::uint8_t>& out, std::string_view text) {
  PutU64(out, text.size());
  out.insert(out.end(), text.begin(), text.end());
}

/// One vocabulary row: the piece as the file stores it and its GGUF
/// token_type (3 control, 4 user-defined, 1 normal).
struct Row {
  std::string piece;
  std::uint32_t type;
};

/// The markers and the text of one reply: the control tokens of the turn
/// framing and the tool and picture markers, a byte token, pieces with the
/// word mark, and the plain pieces of a JSON answer.
const std::vector<Row>& Rows() {
  static const std::vector<Row> rows{
      {"<pad>", 3},              // 0  control
      {"<eos>", 3},              // 1  control, end of turn
      {"<bos>", 3},              // 2  control
      {"<turn|>", 3},            // 3  control, end of turn
      {"<|channel>", 4},         // 4  user-defined: the thought opens here
      {"<channel|>", 4},         // 5  user-defined: and closes here
      {"<|image|>", 4},          // 6  user-defined: picture marker
      {"<|tool_call>", 4},       // 7  user-defined: call opener
      {"<tool_call|>", 4},       // 8  user-defined: call closer
      {"<0x41>", 1},             // 9  byte A
      {"\xE2\x96\x81\"", 1},     // 10 word mark + quote
      {"name", 1},               // 11
      {"\"", 1},                 // 12
      {":", 1},                  // 13
      {",", 1},                  // 14
      {"}", 1},                  // 15
      {"{", 1},                  // 16
      {"\xE2\x96\x81Hello", 1},  // 17 word mark + Hello
      {"\xE2\x96\x81", 1},       // 18 the bare word mark
      {"thought", 1},            // 19 the header word behind <|channel>
      {"\n", 1},                 // 20 the header's newline
  };
  return rows;
}

std::unique_ptr<QwenTokenizer> GemmaTokenizer(std::string* error) {
  const auto& rows = Rows();
  std::vector<std::uint8_t> file;
  file.insert(file.end(), {'G', 'G', 'U', 'F'});
  PutU32(file, 3);  // version
  PutU64(file, 0);  // tensors
  PutU64(file, 4);  // metadata entries
  PutStr(file, "tokenizer.ggml.model");
  PutU32(file, 8);  // kString
  PutStr(file, "gemma4");
  PutStr(file, "tokenizer.ggml.tokens");
  std::vector<std::string> tokens;
  tokens.reserve(rows.size());
  for (const auto& row : rows) {
    tokens.push_back(row.piece);
  }
  PutU32(file, 9);  // kArray
  PutU32(file, 8);  // of kString
  PutU64(file, tokens.size());
  for (const auto& token : tokens) {
    PutStr(file, token);
  }
  PutStr(file, "tokenizer.ggml.merges");
  PutU32(file, 9);  // kArray
  PutU32(file, 8);  // of kString
  PutU64(file, 0);
  PutStr(file, "tokenizer.ggml.token_type");
  PutU32(file, 9);  // kArray
  PutU32(file, 4);  // of kUint32
  PutU64(file, rows.size());
  for (const auto& row : rows) {
    PutU32(file, row.type);
  }
  // The reader aligns the payload base even without tensors, so the file
  // holds the padding bytes too.
  while (file.size() % 32 != 0) {
    file.push_back(0);
  }

  const auto reader =
      superroc::core::GgufReader::OpenMemory(file.data(), file.size(), error);
  if (reader == nullptr) {
    return nullptr;
  }
  return QwenTokenizer::CreateFromGguf(*reader, error);
}

/// `{"name":"A Hello"}` in this vocabulary: the byte token writes the A, the
/// piece with the word mark writes the space before Hello.
const std::vector<TokenId>& ReplyTokens() {
  static const std::vector<TokenId> tokens{16, 12, 11, 12, 13,
                                           12, 9,  17, 12, 15};
  return tokens;
}

std::shared_ptr<const ConstraintVocabulary> Vocabulary(
    const QwenTokenizer& tokenizer) {
  return std::make_shared<const ConstraintVocabulary>(
      tokenizer.GetVocabSize(), [&tokenizer](std::uint32_t id) {
        return superroc::models::gemma4::ConstraintPiece(tokenizer, id);
      });
}

std::string PieceText(const QwenTokenizer& tokenizer, TokenId id) {
  return superroc::models::gemma4::ConstraintPiece(tokenizer, id).text;
}

std::shared_ptr<const superroc::sampling::JsonConstraint> Schema() {
  // {"type":"object","properties":{"name":{"type":"string"}},
  //  "required":["name"],"additionalProperties":false}
  static const auto schema = superroc::sampling::JsonConstraint::Compile(
      superroc::json::parse(
          R"({"type":"object","properties":{"name":{"type":"string"}},)"
          R"("required":["name"],"additionalProperties":false})"),
      false);
  return schema;
}

/// The control tokens that end nothing and name no reply text.
constexpr std::array<TokenId, 5> kRefused{1, 3, 6, 7, 8};

void TestSpellings(const QwenTokenizer& tokenizer) {
  Expect(tokenizer.UsesGemma4PreTokenizer(),
         "the file names the Gemma mode, so the decodes below are its own");
  Expect(PieceText(tokenizer, 19) == "thought",
         "an ordinary piece is the text the reply shows");
  Expect(PieceText(tokenizer, 17) == " Hello",
         "the word mark of a piece stands as a space");
  Expect(PieceText(tokenizer, 10) == " \"",
         "the word mark in front of a punctuation piece stands as a space");
  Expect(PieceText(tokenizer, 18) == " ", "the bare word mark is one space");
  Expect(PieceText(tokenizer, 9) == "A", "a <0xNN> token is its byte");
  for (const TokenId id : kRefused) {
    Expect(PieceText(tokenizer, id).empty(),
           "control token " + std::to_string(id) + " is left out");
  }
  Expect(PieceText(tokenizer, 4) == "<|channel>" &&
             PieceText(tokenizer, 5) == "<channel|>",
         "the thought channel keeps its markers");
  const auto vocabulary = Vocabulary(tokenizer);
  Expect(vocabulary->size() == tokenizer.GetVocabSize(),
         "the vocabulary holds one piece per token of the tokenizer");
  for (const TokenId id : {1, 3}) {
    Expect(vocabulary->piece(id).stop && vocabulary->piece(id).text.empty(),
           "the end-of-turn token " + std::to_string(id) +
               " stays a stop without text");
  }
  for (const TokenId id : {0, 2, 6, 7, 8}) {
    Expect(!vocabulary->piece(id).stop && vocabulary->piece(id).text.empty(),
           "a control token that ends nothing is refused everywhere");
  }
}

void TestSchemaWalk(const QwenTokenizer& tokenizer) {
  const auto vocabulary = Vocabulary(tokenizer);
  const auto grammar = Schema();
  auto state = grammar->Start();
  for (const auto id : ReplyTokens()) {
    const auto mask = vocabulary->Allowed(*grammar, state);
    Expect(mask[id], "the reply token " + std::to_string(id) +
                         " is legal where the schema asks for it");
    for (const TokenId control : kRefused) {
      Expect(!mask[control], "control token " + std::to_string(control) +
                                 " is refused while the answer is open");
    }
    state = vocabulary->Accept(*grammar, state, id);
  }
  Expect(grammar->Complete(state), "the walked reply is a complete answer");
  const auto mask = vocabulary->Allowed(*grammar, state);
  for (const TokenId id : {1, 3}) {
    Expect(mask[id], "the reply may end on token " + std::to_string(id) +
                         " once the answer is complete");
  }
  for (const TokenId id : {0, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16}) {
    Expect(!mask[id], "nothing but the end of turn follows the answer");
  }
}

void TestThoughtChannel(const QwenTokenizer& tokenizer) {
  // The reply may open its thought channel, think in free text, close it, and
  // only then write the schema's JSON. Same vocabulary, same rule as the
  // server arms for a model that opens its thought itself.
  using superroc::sampling::JsonConstraint;
  namespace gemma4 = superroc::models::gemma4;
  const auto vocabulary = Vocabulary(tokenizer);
  const auto grammar = JsonConstraint::WithOptionalReasoning(
      Schema(), gemma4::kConstraintChannelOpen,
      gemma4::kConstraintChannelClose);
  Expect(grammar->AdmitsReasoning(), "the channel grammar admits a thought");
  auto state = grammar->Start();
  // <|channel> thought \n <space> Hello, then the answer.
  const std::vector<TokenId> thought{4, 19, 20, 18, 17};
  for (const auto id : thought) {
    const auto mask = vocabulary->Allowed(*grammar, state);
    Expect(mask[id], "thought token " + std::to_string(id) +
                         " is legal inside the channel");
    Expect(!grammar->Complete(state), "a thought is no complete answer");
    for (const TokenId control : {6, 7, 8}) {
      Expect(!mask[control],
             "the picture and call markers stay out of the thought");
    }
    state = vocabulary->Accept(*grammar, state, id);
  }
  auto mask = vocabulary->Allowed(*grammar, state);
  Expect(mask[5], "the reply may close the channel");
  Expect(!mask[1], "the reply does not end inside its thought");
  state = vocabulary->Accept(*grammar, state, 5);
  for (const auto id : ReplyTokens()) {
    mask = vocabulary->Allowed(*grammar, state);
    Expect(mask[id], "the answer token " + std::to_string(id) +
                         " follows the closed channel");
    for (const TokenId control : kRefused) {
      Expect(!mask[control], "control token " + std::to_string(control) +
                                 " stays refused behind the thought");
    }
    state = vocabulary->Accept(*grammar, state, id);
  }
  Expect(grammar->Complete(state), "the answer behind the thought is complete");
  mask = vocabulary->Allowed(*grammar, state);
  Expect(mask[1], "the reply may end behind it");
  Expect(!mask[16], "no second answer follows");
}

}  // namespace

int main() {
  std::string error;
  const auto tokenizer = GemmaTokenizer(&error);
  if (tokenizer == nullptr) {
    std::fprintf(stderr, "FAIL gemma4_text_runner_test: %s\n", error.c_str());
    return 1;
  }
  TestSpellings(*tokenizer);
  TestSchemaWalk(*tokenizer);
  TestThoughtChannel(*tokenizer);
  std::printf("gemma4_text_runner_test %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
