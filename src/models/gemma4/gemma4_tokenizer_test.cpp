// gemma4_tokenizer_test -- vocabulary, byte fallback, round trip, reference
// golden ids, chat-template rendering and reasoning-channel parsing for the
// Gemma 4 tokenizer mode.
//
// Usage:
//   gemma4_tokenizer_test <model.gguf> [options]
//
// Options:
//   --tok-strings FILE    the 12 round-trip strings (a JSON array)
//   --tok-golden FILE     ids produced by the reference engine's /tokenize
//                         (JSON: {"strings":[{"text":...,"ids":[...]}, ...]})
//   --chat-ref-off FILE   reference /apply-template rendering, thinking off
//   --chat-ref-on FILE    reference /apply-template rendering, thinking on
//   --renders-out DIR     write chat-render-off.txt / chat-render-on.txt here
//   --messages-out FILE   write the rendered conversation as JSON for
//                         /apply-template
//   --encode LIST OUT     tokenize every file named in LIST (one path per
//                         line, in order, no BOS) and write the ids as raw
//                         little-endian int32 to OUT; prints the tokens per
//                         file and the total, then exits (no checks)
//   --chat-encode LIST DIR
//                         each file in LIST is one user turn. Render it with
//                         the generation prompt on and thinking off, encode
//                         with the file's BOS setting, and write DIR/stem.txt
//                         (the rendered text) and DIR/stem.ids (int32 LE).
//   --stop-check          print whether <eos> (any token type, by name) and
//                         <turn|> (control, by name) are stop tokens and
//                         bos/pad are not, then exit
//
// The model file is opened in the reader's metadata role: only the tokenizer
// arrays are read. CPU only: no HIP, no GPU. Exit 0 when every requested
// check passes, 1 otherwise, 77 without a model argument (the ctest skip
// code).
//
// The test prints one line per check:
//   specials <pass>/<n>
//   byte fallback <pass>/32
//   round trip <pass>/12
//   golden ids <pass>/12 vs reference      (when --tok-golden is given)
//   template off/on byte-equal <off>/<on>  (when both ref renders are given)
//   parser <pass>/6
// and finally TOKENIZER_OK or TOKENIZER_FAIL.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/gemma4/reasoning.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/arguments.hpp"

namespace chat = superroc::models::gemma4::chat;
namespace gemma4 = superroc::models::gemma4;
using superroc::core::GgufReader;
using superroc::json::Value;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

namespace {

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  out->assign(std::istreambuf_iterator<char>(file),
              std::istreambuf_iterator<char>());
  return true;
}

const superroc::tokenization::TokenizerOptions kNoBos{
    .add_bos = false,
    .add_eos = false,
    .parse_special_tokens = true,
};

std::string IdsToString(const std::vector<TokenId>& ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    out += std::to_string(ids[i]);
  }
  return out;
}

/// (a) Every token whose GGUF token_type is control (3) or user-defined (4)
/// encodes to exactly its own id.
void CheckSpecials(const GgufReader& reader, const QwenTokenizer& tokenizer,
                   bool* ok) {
  const auto token_types =
      reader.GetMetadataUintArray("tokenizer.ggml.token_type");
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  std::size_t total = 0;
  std::size_t pass = 0;
  std::string first_failure;
  for (std::size_t i = 0; i < token_types.size() && i < tokens.size(); ++i) {
    const std::uint64_t type = token_types[i];
    if (type != 3 && type != 4) {
      continue;
    }
    ++total;
    const std::string text(tokens[i]);
    const auto ids = tokenizer.Encode(text, kNoBos);
    const bool good = ids.size() == 1 && ids[0] == static_cast<TokenId>(i);
    if (good) {
      ++pass;
    } else if (first_failure.empty()) {
      first_failure = "first mismatch: id " + std::to_string(i) + " text '" +
                      text + "' -> " + IdsToString(ids);
    }
  }
  std::printf("specials %zu/%zu\n", pass, total);
  if (pass != total) {
    std::printf("specials FAIL: %s\n", first_failure.c_str());
    *ok = false;
  }
}

/// (b) 32 byte values whose raw one-byte spellings are absent from the
/// vocabulary encode to the `<0xXX>` id the file itself stores.
void CheckByteFallback(const GgufReader& reader, const QwenTokenizer& tokenizer,
                       bool* ok) {
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  std::unordered_set<unsigned> single_byte_tokens;
  std::unordered_map<unsigned, TokenId> hex_tokens;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const std::string_view text = tokens[i];
    if (text.size() == 1) {
      single_byte_tokens.insert(static_cast<unsigned char>(text[0]));
    } else if (text.size() == 6 && text.starts_with("<0x") &&
               text.ends_with('>')) {
      const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') {
          return c - '0';
        }
        if (c >= 'A' && c <= 'F') {
          return c - 'A' + 10;
        }
        if (c >= 'a' && c <= 'f') {
          return c - 'a' + 10;
        }
        return -1;
      };
      const int high = hex(text[3]);
      const int low = hex(text[4]);
      if (high >= 0 && low >= 0) {
        hex_tokens[static_cast<unsigned>((high << 4) | low)] =
            static_cast<TokenId>(i);
      }
    }
  }

  superroc::tokenization::TokenizerOptions options = kNoBos;
  options.parse_special_tokens = false;
  std::size_t pass = 0;
  std::string first_failure;
  for (unsigned byte = 0; byte < 256 && pass < 32; ++byte) {
    if (single_byte_tokens.contains(byte) || !hex_tokens.contains(byte)) {
      continue;
    }
    const std::string raw(1, static_cast<char>(byte));
    const auto ids = tokenizer.Encode(raw, options);
    const TokenId expected = hex_tokens[byte];
    if (ids.size() == 1 && ids[0] == expected) {
      ++pass;
    } else if (first_failure.empty()) {
      char buf[64];
      std::snprintf(buf, sizeof(buf),
                    "first mismatch: byte 0x%02X -> %s (want %u)", byte,
                    IdsToString(ids).c_str(), expected);
      first_failure = buf;
    }
  }
  std::printf("byte fallback %zu/32\n", pass);
  if (pass != 32) {
    std::printf("byte fallback FAIL: %s\n", first_failure.c_str());
    *ok = false;
  }
}

/// (c) decode(encode(s)) == s for the 12 strings of --tok-strings.
void CheckRoundTrip(const QwenTokenizer& tokenizer,
                    const std::string& strings_path, bool* ok) {
  std::string text;
  if (!ReadFile(strings_path, &text)) {
    std::printf("round trip 0/12\n");
    std::printf("round trip FAIL: cannot read %s\n", strings_path.c_str());
    *ok = false;
    return;
  }
  Value parsed;
  try {
    parsed = superroc::json::parse(text);
  } catch (const std::exception& error) {
    std::printf("round trip 0/12\n");
    std::printf("round trip FAIL: %s is not JSON: %s\n", strings_path.c_str(),
                error.what());
    *ok = false;
    return;
  }
  if (!parsed.is_array() || parsed.size() != 12) {
    std::printf("round trip 0/12\n");
    std::printf("round trip FAIL: %s must hold a 12-element array\n",
                strings_path.c_str());
    *ok = false;
    return;
  }
  std::size_t pass = 0;
  std::string first_failure;
  for (const Value& item : parsed.items()) {
    if (!item.is_string()) {
      continue;
    }
    const std::string input = item.str();
    const auto ids = tokenizer.Encode(input, kNoBos);
    const std::string decoded = tokenizer.Decode(ids);
    if (decoded == input) {
      ++pass;
    } else if (first_failure.empty()) {
      first_failure = "first mismatch on '" + input + "' -> '" + decoded +
                      "' ids " + IdsToString(ids);
    }
  }
  std::printf("round trip %zu/12\n", pass);
  if (pass != 12) {
    std::printf("round trip FAIL: %s\n", first_failure.c_str());
    *ok = false;
  }
}

/// (d) our ids equal the reference server's for the same 12 strings.
void CheckGolden(const QwenTokenizer& tokenizer, const std::string& path,
                 bool* ok) {
  std::string text;
  if (!ReadFile(path, &text)) {
    std::printf("golden ids 0/12 vs reference\n");
    std::printf("golden ids FAIL: cannot read %s\n", path.c_str());
    *ok = false;
    return;
  }
  Value parsed;
  try {
    parsed = superroc::json::parse(text);
  } catch (const std::exception& error) {
    std::printf("golden ids 0/12 vs reference\n");
    std::printf("golden ids FAIL: %s is not JSON: %s\n", path.c_str(),
                error.what());
    *ok = false;
    return;
  }
  const Value* entries = parsed.find("strings");
  if (entries == nullptr || !entries->is_array() || entries->size() != 12) {
    std::printf("golden ids 0/12 vs reference\n");
    std::printf("golden ids FAIL: %s needs a 12-element \"strings\" array\n",
                path.c_str());
    *ok = false;
    return;
  }
  std::size_t pass = 0;
  std::string first_failure;
  for (const Value& entry : entries->items()) {
    const Value* input = entry.find("text");
    const Value* ids = entry.find("ids");
    if (input == nullptr || ids == nullptr || !input->is_string() ||
        !ids->is_array()) {
      continue;
    }
    std::vector<TokenId> expected;
    expected.reserve(ids->size());
    for (const Value& id : ids->items()) {
      expected.push_back(static_cast<TokenId>(id.as_size()));
    }
    const auto ours = tokenizer.Encode(input->str(), kNoBos);
    if (ours == expected) {
      ++pass;
    } else if (first_failure.empty()) {
      first_failure = "first mismatch on '" + input->str() + "': ours " +
                      IdsToString(ours) + " reference " + IdsToString(expected);
    }
  }
  std::printf("golden ids %zu/12 vs reference\n", pass);
  if (pass != 12) {
    std::printf("golden ids FAIL: %s\n", first_failure.c_str());
    *ok = false;
  }
}

chat::Message MakeMessage(const std::string& role, const std::string& content) {
  chat::Message message;
  message.role = role;
  message.content = Value(content);
  return message;
}

/// The 2-turn conversation rendered for the reference template comparison:
/// a system preamble, a user/assistant exchange and the next user turn. It
/// ends on a user turn so the reference server's prefill-assistant heuristic
/// (a trailing assistant message is prefilled into the generation) does not
/// change the rendering.
std::vector<chat::Message> TestConversation() {
  return {
      MakeMessage("system", "You are a helpful assistant."),
      MakeMessage("user", "Hello!"),
      MakeMessage("assistant", "Hi! How can I help?"),
      MakeMessage("user", "What is the capital of France?"),
  };
}

/// Writes the conversation as the /apply-template request body (messages and
/// add_generation_prompt; no tools).
std::string ConversationJson() {
  Value body = Value::object();
  Value messages = Value::array();
  for (const chat::Message& message : TestConversation()) {
    Value entry = Value::object();
    entry["role"] = Value(message.role);
    entry["content"] = message.content;
    messages.push_back(std::move(entry));
  }
  body["messages"] = std::move(messages);
  body["add_generation_prompt"] = Value(true);
  return body.dump();
}

/// (e) renders the conversation both ways, optionally writes them, and
/// compares with the reference renderings byte for byte.
void CheckTemplate(const std::string& renders_dir,
                   const std::string& messages_out,
                   const std::string& ref_off_path,
                   const std::string& ref_on_path, bool* ok) {
  chat::RenderOptions off;
  off.add_generation_prompt = true;
  off.enable_thinking = false;
  chat::RenderOptions on = off;
  on.enable_thinking = true;

  std::string error;
  const auto rendered_off = chat::RenderChat(TestConversation(), off, &error);
  if (!rendered_off.has_value()) {
    std::printf("template off/on byte-equal no/no\n");
    std::printf("template FAIL: %s\n", error.c_str());
    *ok = false;
    return;
  }
  const auto rendered_on = chat::RenderChat(TestConversation(), on, &error);
  if (!rendered_on.has_value()) {
    std::printf("template off/on byte-equal no/no\n");
    std::printf("template FAIL: %s\n", error.c_str());
    *ok = false;
    return;
  }

  if (!renders_dir.empty()) {
    const auto write = [](const std::string& path, const std::string& body) {
      std::ofstream file(path, std::ios::binary);
      file.write(body.data(), static_cast<std::streamsize>(body.size()));
      return static_cast<bool>(file);
    };
    if (!write(renders_dir + "/chat-render-off.txt", *rendered_off) ||
        !write(renders_dir + "/chat-render-on.txt", *rendered_on)) {
      std::printf("template FAIL: cannot write renders under %s\n",
                  renders_dir.c_str());
      *ok = false;
      return;
    }
  }
  if (!messages_out.empty()) {
    std::ofstream file(messages_out, std::ios::binary);
    const std::string body = ConversationJson();
    file.write(body.data(), static_cast<std::streamsize>(body.size()));
    if (!file) {
      std::printf("template FAIL: cannot write %s\n", messages_out.c_str());
      *ok = false;
      return;
    }
  }

  if (ref_off_path.empty() || ref_on_path.empty()) {
    std::printf("template off/on byte-equal not-compared/not-compared\n");
    return;
  }

  std::string ref_off;
  std::string ref_on;
  if (!ReadFile(ref_off_path, &ref_off) || !ReadFile(ref_on_path, &ref_on)) {
    std::printf("template off/on byte-equal no/no\n");
    std::printf("template FAIL: cannot read the reference renders\n");
    *ok = false;
    return;
  }
  const bool off_equal = *rendered_off == ref_off;
  const bool on_equal = *rendered_on == ref_on;
  std::printf("template off/on byte-equal %s/%s\n", off_equal ? "yes" : "no",
              on_equal ? "yes" : "no");
  if (!off_equal || !on_equal) {
    std::printf("template FAIL: reference off %s, on %s\n",
                off_equal ? "equal" : "differs",
                on_equal ? "equal" : "differs");
    *ok = false;
  }
}

/// (f) the reasoning parser on six synthetic streams, including markers split
/// across chunks and a literal `<|channel` inside a later code block.
void CheckParser(bool* ok) {
  struct Case {
    const char* name;
    std::vector<std::string> chunks;
    std::string reasoning;
    std::string content;
  };
  const std::vector<Case> cases = {
      {"whole markers",
       {"<|channel>thought\nWe need 2+2.<channel|>The answer is 4."},
       "We need 2+2.",
       "The answer is 4."},
      {"opening marker split over 2 chunks",
       {"<|channel>thou", "ght\nReasoning here.<channel|>Answer."},
       "Reasoning here.",
       "Answer."},
      {"markers split over 3 chunks",
       {"<|channel>tho", "ught\nThink", "ing<channel|>Done."},
       "Thinking",
       "Done."},
      {"empty thought block",
       {"<|channel>thought\n", "<channel|>Hello."},
       "",
       "Hello."},
      {"no thought block", {"Plain answer only."}, "", "Plain answer only."},
      {"literal <|channel in a later code block",
       {"<|channel>thought\nCompute "
        "it.<channel|>Here:\n```\nprint('<|channel')",
        "\n```\nDone."},
       "Compute it.",
       "Here:\n```\nprint('<|channel')\n```\nDone."},
  };

  std::size_t pass = 0;
  for (const Case& test : cases) {
    gemma4::ReasoningChannelParser parser;
    std::string reasoning;
    std::string content;
    for (const std::string& chunk : test.chunks) {
      const auto delta = parser.Push(chunk);
      reasoning += delta.reasoning;
      content += delta.content;
    }
    const auto tail = parser.Finish();
    reasoning += tail.reasoning;
    content += tail.content;
    if (reasoning == test.reasoning && content == test.content) {
      ++pass;
    } else {
      std::printf("parser FAIL case '%s': reasoning '%s' content '%s'\n",
                  test.name, reasoning.c_str(), content.c_str());
    }
  }
  std::printf("parser %zu/6\n", pass);
  if (pass != 6) {
    *ok = false;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv)) {
    return 77;
  }
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf> [options]\n", argv[0]);
    return 77;
  }
  const std::string model = argv[1];
  std::string tok_strings;
  std::string tok_golden;
  std::string ref_off;
  std::string ref_on;
  std::string renders_dir;
  std::string messages_out;
  std::string encode_list;
  std::string encode_out;
  std::string chat_list;
  std::string chat_dir;
  bool stop_check = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto next = [&](std::string* out) {
      if (i + 1 >= argc) {
        return false;
      }
      *out = argv[++i];
      return true;
    };
    if (arg == "--tok-strings") {
      next(&tok_strings);
    } else if (arg == "--tok-golden") {
      next(&tok_golden);
    } else if (arg == "--chat-ref-off") {
      next(&ref_off);
    } else if (arg == "--chat-ref-on") {
      next(&ref_on);
    } else if (arg == "--renders-out") {
      next(&renders_dir);
    } else if (arg == "--messages-out") {
      next(&messages_out);
    } else if (arg == "--encode") {
      next(&encode_list);
      next(&encode_out);
    } else if (arg == "--chat-encode") {
      next(&chat_list);
      next(&chat_dir);
    } else if (arg == "--stop-check") {
      stop_check = true;
    }
  }

  std::string error;
  const auto reader =
      GgufReader::OpenFile(model, &error, GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    std::printf("TOKENIZER_FAIL open %s: %s\n", model.c_str(), error.c_str());
    return 1;
  }
  const auto tokenizer = QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::printf("TOKENIZER_FAIL tokenizer %s: %s\n", model.c_str(),
                error.c_str());
    return 1;
  }
  if (!tokenizer->UsesGemma4PreTokenizer()) {
    std::printf("TOKENIZER_FAIL %s did not select the gemma4 mode\n",
                model.c_str());
    return 1;
  }
  std::printf("FILE %s\nvocab %zu\n", model.c_str(), tokenizer->GetVocabSize());

  if (stop_check) {
    const auto eos = tokenizer->FindVocabToken("<eos>");
    const auto turn = tokenizer->FindSpecialToken("<turn|>");
    const TokenId eos_id =
        eos.value_or(superroc::tokenization::kInvalidTokenId);
    const TokenId turn_id =
        turn.value_or(superroc::tokenization::kInvalidTokenId);
    const int stop_eos = eos && tokenizer->IsStopToken(*eos) ? 1 : 0;
    const int stop_turn = turn && tokenizer->IsStopToken(*turn) ? 1 : 0;
    const int stop_bos =
        tokenizer->IsStopToken(tokenizer->GetBosTokenId()) ? 1 : 0;
    const int stop_pad =
        tokenizer->IsStopToken(tokenizer->GetPadTokenId()) ? 1 : 0;
    std::printf(
        "STOPCHECK file_eos=%u eos_tok=%u turn_tok=%u stop(<eos>)=%d "
        "stop(<turn|>)=%d stop(bos)=%d stop(pad)=%d\n",
        tokenizer->GetEosTokenId(), eos_id, turn_id, stop_eos, stop_turn,
        stop_bos, stop_pad);
    const bool pass = eos.has_value() && turn.has_value() && stop_eos == 1 &&
                      stop_turn == 1 && stop_bos == 0 && stop_pad == 0;
    std::printf("STOPCHECK %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }

  if (!encode_list.empty()) {
    std::ifstream list(encode_list);
    std::ofstream out(encode_out, std::ios::binary);
    if (!list || !out) {
      std::printf("ENCODE_FAIL open %s / %s\n", encode_list.c_str(),
                  encode_out.c_str());
      return 1;
    }
    std::size_t total = 0;
    std::string path;
    while (std::getline(list, path)) {
      if (path.empty()) {
        continue;
      }
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        std::printf("ENCODE_FAIL read %s\n", path.c_str());
        return 1;
      }
      const std::string text((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
      const auto ids = tokenizer->Encode(text, kNoBos);
      for (const auto id : ids) {
        const auto v = static_cast<std::int32_t>(id);
        out.write(reinterpret_cast<const char*>(&v), sizeof(v));
      }
      total += ids.size();
      std::printf("ENCODE %zu tokens %zu bytes %s\n", ids.size(), text.size(),
                  path.c_str());
    }
    out.close();
    std::printf("ENCODE_TOTAL %zu tokens -> %s\n", total, encode_out.c_str());
    return out ? 0 : 1;
  }

  if (!chat_list.empty()) {
    std::ifstream list(chat_list);
    if (!list) {
      std::printf("CHAT_ENCODE_FAIL open %s\n", chat_list.c_str());
      return 1;
    }
    superroc::models::gemma4::chat::RenderOptions render;
    render.add_generation_prompt = true;
    render.enable_thinking = false;
    superroc::tokenization::TokenizerOptions enc;
    enc.add_bos = tokenizer->AddBosToken();
    enc.add_eos = false;
    enc.parse_special_tokens = true;
    std::size_t total = 0;
    std::size_t files = 0;
    std::string path;
    while (std::getline(list, path)) {
      if (path.empty()) {
        continue;
      }
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        std::printf("CHAT_ENCODE_FAIL read %s\n", path.c_str());
        return 1;
      }
      std::string text((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.pop_back();
      }
      superroc::models::gemma4::chat::Message message;
      message.role = "user";
      message.content = superroc::json::Value(text);
      std::string error;
      const auto rendered =
          superroc::models::gemma4::chat::RenderChat({message}, render, &error);
      if (!rendered.has_value()) {
        std::printf("CHAT_ENCODE_FAIL render %s: %s\n", path.c_str(),
                    error.c_str());
        return 1;
      }
      const auto slash = path.find_last_of('/');
      const std::string base =
          slash == std::string::npos ? path : path.substr(slash + 1);
      const auto dot = base.find_last_of('.');
      const std::string stem =
          dot == std::string::npos ? base : base.substr(0, dot);
      const std::string text_path = chat_dir + "/" + stem + ".txt";
      const std::string ids_path = chat_dir + "/" + stem + ".ids";
      std::ofstream text_out(text_path, std::ios::binary);
      std::ofstream ids_out(ids_path, std::ios::binary);
      if (!text_out || !ids_out) {
        std::printf("CHAT_ENCODE_FAIL write %s\n", chat_dir.c_str());
        return 1;
      }
      text_out << *rendered;
      const auto ids = tokenizer->Encode(*rendered, enc);
      for (const auto id : ids) {
        const auto v = static_cast<std::int32_t>(id);
        ids_out.write(reinterpret_cast<const char*>(&v), sizeof(v));
      }
      total += ids.size();
      ++files;
      std::printf("CHAT_ENCODE %zu tokens %s\n", ids.size(), stem.c_str());
    }
    std::printf("CHAT_ENCODE_TOTAL %zu files %zu tokens -> %s\n", files, total,
                chat_dir.c_str());
    return files == 0 ? 1 : 0;
  }

  bool ok = true;
  CheckSpecials(*reader, *tokenizer, &ok);
  CheckByteFallback(*reader, *tokenizer, &ok);
  if (tok_strings.empty()) {
    std::printf(
        "round trip 0/12\nround trip FAIL: --tok-strings is required\n");
    ok = false;
  } else {
    CheckRoundTrip(*tokenizer, tok_strings, &ok);
  }
  if (!tok_golden.empty()) {
    CheckGolden(*tokenizer, tok_golden, &ok);
  }
  CheckTemplate(renders_dir, messages_out, ref_off, ref_on, &ok);
  CheckParser(&ok);

  std::printf(ok ? "TOKENIZER_OK\n" : "TOKENIZER_FAIL\n");
  return ok ? 0 : 1;
}
