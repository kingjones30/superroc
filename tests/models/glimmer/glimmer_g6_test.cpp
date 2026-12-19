// G6: does the pre-G7 per-request recipient allow mask admit the real 1.5
// tool names' own tokenizations? The mask (inference_backend.cpp
// GlimmerRecipientAllowBan, replaced in G7 by the stateful
// JsonConstraint::LiteralChoice grammar) is built once per request from
// GlimmerRecipientTokenAllowed("", text): every vocabulary token whose decoded
// text is not itself a prefix of an allowed recipient is banned. This test
// feeds each offered tool name's own token ids one by one through exactly that
// mask + sampler and reports, per name, whether the model could produce it
// exactly (every id unbanned at its step) and whether the tool-call header
// could close afterwards (the <|message|> end token unlocks only through an
// `ends` id, and only a single-token name is an `ends` id).
// CPU only. Opens GLIMMER15_GGUF (the 1.5 target tokenizer, as the serving
// runner uses). Exit 0 pass, 1 fail, 77 skipped (GLIMMER15_GGUF unset or
// unreadable). Report lines go to stdout for work/glim15/g6.md.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace tok = superroc::tokenization;
namespace sampling = superroc::sampling;

int fails = 0;

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL glimmer_g6_test: " << msg << "\n";
    ++fails;
  } else {
    std::cout << "PASS " << msg << "\n";
  }
}

std::string Show(std::string_view text) {
  std::string out;
  for (const unsigned char byte : text) {
    if (byte == '"') {
      out += "\\\"";
    } else if (byte == '\\') {
      out += "\\\\";
    } else if (byte == '\n') {
      out += "\\n";
    } else if (byte == '\t') {
      out += "\\t";
    } else if (byte < 0x20 || byte == 0x7F) {
      const char hex[] = "\\x00";
      out.append(hex, 4);
      out[out.size() - 2] = "0123456789abcdef"[(byte >> 4) & 0xF];
      out[out.size() - 1] = "0123456789abcdef"[byte & 0xF];
    } else {
      out.push_back(static_cast<char>(byte));
    }
  }
  return out;
}

// The serving path's per-request ban, rebuilt over the tokenizer directly
// (inference_backend.cpp's pre-G7 GlimmerRecipientAllowBan: same loop, same
// ends list).
std::shared_ptr<const sampling::ReasoningWordBan> BuildAllowBan(
    const tok::QwenTokenizer& tokenizer,
    std::span<const std::string> allowed) {
  auto ban = std::make_shared<sampling::ReasoningWordBan>();
  const std::size_t vocabulary = tokenizer.GetVocabSize();
  ban->banned.assign(vocabulary, false);
  std::size_t matched = 0;
  ban->ends.reserve(allowed.size());
  for (std::size_t id = 0; id < vocabulary; ++id) {
    const auto text = tokenizer.DecodeTokenCopy(static_cast<tok::TokenId>(id));
    const std::string_view decoded{text};
    if (!tok::GlimmerRecipientTokenAllowed("", decoded, allowed)) {
      ban->banned[id] = true;
      ++matched;
      continue;
    }
    const bool completes = std::any_of(
        allowed.begin(), allowed.end(),
        [&decoded](const std::string& name) { return decoded == name; });
    if (completes) {
      ban->ends.push_back(static_cast<sampling::TokenId>(id));
    }
  }
  if (matched == 0 || ban->ends.empty()) {
    return nullptr;
  }
  return ban;
}

// Feeds one recipient name's own token ids through the current mask/sampler.
// Returns the walkthrough: id, decoded text, masked state, and whether the
// name was produced exactly and the header could close afterwards.
void WalkName(const tok::QwenTokenizer& tokenizer,
              const sampling::ReasoningWordBan& ban, const std::string& name) {
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.add_eos = false;
  encode_options.parse_special_tokens = true;
  const auto ids = tokenizer.Encode(name, encode_options);

  std::cout << "NAME '" << name << "' token ids " << ids.size() << "\n";
  if (ids.empty()) {
    std::cout << "VERDICT name '" << name
              << "' produced=n (does not tokenize)\n";
    return;
  }
  std::string joined;
  for (const tok::TokenId id : ids) {
    const std::string_view text = tokenizer.DecodeToken(id);
    std::cout << "  step id=" << id << " text='" << Show(text) << "'\n";
    joined.append(text);
  }
  Expect(joined == name, "name '" + name + "' decodes back from its own ids");

  sampling::SamplingConfig config;
  auto armed = std::make_shared<const sampling::ReasoningWordBan>(ban);
  config.reasoning_word_ban = std::move(armed);
  sampling::SamplerState sampler(config);

  bool produced = true;
  std::size_t stop = 0;
  std::size_t step = 0;
  for (const tok::TokenId id : ids) {
    const sampling::TokenId runner_id = static_cast<sampling::TokenId>(id);
    if (sampler.IsBanned(runner_id)) {
      produced = false;
      stop = step;
      std::cout << "  >>> step " << step << " id=" << id << " text='"
                << Show(tokenizer.DecodeToken(id))
                << "' is BANNED with the recipient still incomplete\n";
      break;
    }
    sampler.Accept(runner_id);
    ++step;
  }
  if (produced) {
    std::cout << "  name ids all admitted (" << step << " steps)\n";
  }

  // The header closes with one <|message|> token: unbanned only when the ban
  // disarmed (the final id completed a whole allowed recipient, i.e. the
  // whole name was a single token).
  const auto message = tokenizer.Encode("<|message|>", encode_options);
  Expect(message.size() == 1, "<|message|> is one token for name '" + name +
                                  "' checks");
  bool closes = false;
  if (produced && message.size() == 1) {
    const sampling::TokenId message_id =
        static_cast<sampling::TokenId>(message.front());
    closes = !sampler.IsBanned(message_id);
    std::cout << "  header end <|message|> after the full name: "
              << (closes ? "unbanned" : "BANNED") << "\n";
  }
  std::cout << "VERDICT name '" << Show(name) << "' produced="
            << (produced ? "y" : "n") << " closes=" << (produced && closes ? "y" : "n")
            << (produced ? "" : " (stopped at step " + std::to_string(stop) +
                                   " of " + std::to_string(ids.size()) + ")")
            << "\n";
}

void Run(const tok::QwenTokenizer& tokenizer) {
  // The gate request: the three real 1.5 tools, plus a namespace tool so the
  // dotted recipient form the template writes is on the allow list too.
  std::vector<tok::ChatTool> tools;
  for (const char* name :
       {"get_current_weather", "search_web", "lookup_order"}) {
    tok::ChatTool tool;
    tool.name = name;
    tools.push_back(std::move(tool));
  }
  {
    tok::ChatTool tool;
    tool.name = "web";
    tool.is_namespace = true;
    tok::ChatTool member;
    member.name = "search";
    tool.namespace_tools.push_back(std::move(member));
    tools.push_back(std::move(tool));
  }
  const std::span<const tok::ChatTool> offered(tools.data(), tools.size());
  const std::vector<std::string> allowed =
      tok::GlimmerAllowedRecipients(offered);
  std::cout << "ALLOWED recipients (" << allowed.size() << "):\n";
  for (const std::string& name : allowed) {
    std::cout << "  '" << name << "'\n";
  }
  Expect(allowed.size() == 5 && allowed[0] == "user" &&
             allowed[1] == "get_current_weather" && allowed[2] == "search_web" &&
             allowed[3] == "lookup_order" && allowed[4] == "web.search",
         "the allow list is user + the offered tools' recipients (dotted for "
         "the namespace tool)");

  const auto ban = BuildAllowBan(tokenizer, allowed);
  Expect(ban != nullptr, "the serving-path allow ban built a mask");
  if (ban == nullptr) {
    return;
  }
  std::size_t banned_count = 0;
  for (const bool value : ban->banned) {
    banned_count += value ? 1 : 0;
  }
  std::cout << "MASK banned tokens " << banned_count << " of "
            << ban->banned.size() << "; ends " << ban->ends.size() << "\n";
  for (const sampling::TokenId id : ban->ends) {
    std::cout << "  end id=" << id << " text='" << Show(tokenizer.DecodeToken(
                                             static_cast<tok::TokenId>(id)))
              << "'\n";
  }

  // Controls: the fixed user channel must pass; the observed invented
  // recipient must be refused.
  WalkName(tokenizer, *ban, "user");
  WalkName(tokenizer, *ban, "bash");
  // The three real tool names and the dotted namespace form.
  WalkName(tokenizer, *ban, "get_current_weather");
  WalkName(tokenizer, *ban, "search_web");
  WalkName(tokenizer, *ban, "lookup_order");
  WalkName(tokenizer, *ban, "web.search");
}

}  // namespace

int main() {
  const char* env = std::getenv("GLIMMER15_GGUF");
  if (env == nullptr) {
    std::cerr << "SKIP glimmer_g6_test: GLIMMER15_GGUF is not set\n";
    return 77;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(env, &error);
  if (reader == nullptr) {
    std::cerr << "SKIP glimmer_g6_test: " << env << " unreadable: " << error
              << "\n";
    return 77;
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "FAIL glimmer_g6_test: tokenizer: " << error << "\n";
    return 1;
  }
  Run(*tokenizer);
  if (fails != 0) {
    std::cerr << "FAIL glimmer_g6_test: " << fails << " failures\n";
    return 1;
  }
  std::cout << "PASS glimmer_g6_test\n";
  return 0;
}
