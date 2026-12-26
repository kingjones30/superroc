#include "src/cli/serve/text_tools_api.hpp"

#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using Backend = superroc::server::TextGenerationBackend;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

/// A backend with no tokenizer access: every new call keeps its default.
class PlainBackend : public Backend {
public:
  std::string model_id() const override { return "test-model"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 4096; }
  SamplingDefaults sampling_defaults() const override { return {}; }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const superroc::server::ChatRequest&, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&, const TokenCallback&) override {
    return {};
  }
};

/// A byte tokenizer: one id per byte, 256 ids, id 2 opens a raw prompt.
class ByteBackend final : public PlainBackend {
public:
  std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text, bool add_special) const override {
    std::vector<std::uint32_t> out;
    if (add_special) {
      out.push_back(2);
    }
    for (const char byte : text) {
      out.push_back(static_cast<unsigned char>(byte));
    }
    return out;
  }
  std::optional<std::string> detokenize(
      std::span<const std::uint32_t> tokens) const override {
    std::string out;
    for (const std::uint32_t token : tokens) {
      if (token >= 256) {
        return std::nullopt;
      }
      out.push_back(static_cast<char>(token));
    }
    return out;
  }
  std::optional<std::string> render_chat_prompt(
      const superroc::server::ChatRequest& request) const override {
    std::string out;
    for (const auto& message : request.messages) {
      out += "<" + std::to_string(static_cast<int>(message.role)) + ">" +
             message.content + "\n";
    }
    out += "tools=" + std::to_string(request.tools.size());
    return out;
  }
};

HttpRequest Request(std::string path, std::string body) {
  HttpRequest request;
  request.method = "POST";
  request.path = std::move(path);
  request.body = std::move(body);
  request.client_id = "test-client";
  request.request_id = "req-test";
  return request;
}

std::string Code(const HttpResponse& response) {
  const auto body = superroc::json::parse(response.body);
  const auto* error = body.find("error");
  return error != nullptr ? error->member_str("code") : "";
}

void TestTokenize() {
  ByteBackend backend;
  auto reply = superroc::server::HandleTokenize(
      Request("/tokenize", R"({"content":"hi"})"), backend);
  Expect(reply.status == 200, "tokenize answers");
  auto tokens = superroc::json::parse(reply.body);
  Expect(tokens.find("tokens")->size() == 2 &&
             tokens.find("tokens")->items()[0].as_double() == 104 &&
             tokens.find("tokens")->items()[1].as_double() == 105,
         "tokenize returns the ids in order");
  reply = superroc::server::HandleTokenize(
      Request("/tokenize", R"({"content":"hi","add_special":true})"), backend);
  tokens = superroc::json::parse(reply.body);
  Expect(tokens.find("tokens")->size() == 3 &&
             tokens.find("tokens")->items()[0].as_double() == 2,
         "add_special puts the opening id first");
  reply = superroc::server::HandleTokenize(
      Request("/tokenize", "{\"content\":\"a\xC3\xA9\",\"with_pieces\":true}"),
      backend);
  tokens = superroc::json::parse(reply.body);
  const auto& items = tokens.find("tokens")->items();
  Expect(items.size() == 3 && items[0].find("id")->as_double() == 97 &&
             items[0].member_str("piece") == "a",
         "a whole character comes back as text");
  Expect(items[1].find("piece")->is_array() &&
             items[1].find("piece")->items()[0].as_double() == 195 &&
             items[2].find("piece")->items()[0].as_double() == 169,
         "half a character comes back as its bytes");
  reply = superroc::server::HandleTokenize(
      Request("/tokenize", R"({"content":""})"), backend);
  Expect(reply.status == 200 &&
             superroc::json::parse(reply.body).find("tokens")->size() == 0,
         "empty text has no tokens");
  Expect(Code(superroc::server::HandleTokenize(
             Request("/tokenize", R"({"text":"hi"})"), backend)) ==
             "invalid_content",
         "tokenize needs content");
  Expect(Code(superroc::server::HandleTokenize(
             Request("/tokenize", R"({"content":"hi","with_pieces":1})"),
             backend)) == "invalid_flag",
         "a flag that is not true or false is refused");
  Expect(
      superroc::server::HandleTokenize(Request("/tokenize", "{"), backend)
                  .status == 400 &&
          superroc::server::HandleTokenize(Request("/tokenize", "[1]"), backend)
                  .status == 400,
      "a broken body is a 400");
}

void TestDetokenize() {
  ByteBackend backend;
  auto reply = superroc::server::HandleDetokenize(
      Request("/detokenize", R"({"tokens":[104,105]})"), backend);
  Expect(reply.status == 200 &&
             superroc::json::parse(reply.body).member_str("content") == "hi",
         "detokenize returns the text");
  reply = superroc::server::HandleDetokenize(
      Request("/detokenize", R"({"tokens":[]})"), backend);
  Expect(reply.status == 200 &&
             superroc::json::parse(reply.body).member_str("content").empty(),
         "no tokens, no text");
  reply = superroc::server::HandleDetokenize(
      Request("/detokenize", R"({"tokens":[104,999]})"), backend);
  Expect(reply.status == 400 && Code(reply) == "token_out_of_range",
         "an id outside the vocabulary is refused");
  for (const char* bad :
       {R"({"tokens":[-1]})", R"({"tokens":[1.5]})", R"({"tokens":["a"]})",
        R"({"tokens":[4294967296]})", R"({"tokens":5})", R"({})"}) {
    reply = superroc::server::HandleDetokenize(Request("/detokenize", bad),
                                               backend);
    Expect(reply.status == 400 && Code(reply) == "invalid_tokens",
           std::string("refused: ") + bad);
  }
}

void TestRoundTrip() {
  ByteBackend backend;
  const std::string text = "The quick brown fox, 42 times.";
  superroc::json::Value ask = superroc::json::Value::object();
  ask["content"] = text;
  const auto ids =
      superroc::json::parse(superroc::server::HandleTokenize(
                                Request("/tokenize", ask.dump()), backend)
                                .body);
  superroc::json::Value back = superroc::json::Value::object();
  back["tokens"] = *ids.find("tokens");
  const auto reply = superroc::server::HandleDetokenize(
      Request("/detokenize", back.dump()), backend);
  Expect(superroc::json::parse(reply.body).member_str("content") == text,
         "tokenize then detokenize gives the text back");
}

void TestNoTokenizer() {
  PlainBackend backend;
  auto reply = superroc::server::HandleTokenize(
      Request("/tokenize", R"({"content":"hi"})"), backend);
  Expect(reply.status == 501 && Code(reply) == "tokenizer_unavailable",
         "tokenize says when the tokenizer is not reachable");
  reply = superroc::server::HandleDetokenize(
      Request("/detokenize", R"({"tokens":[1]})"), backend);
  Expect(reply.status == 501 && Code(reply) == "tokenizer_unavailable",
         "detokenize says when the tokenizer is not reachable");
  reply = superroc::server::HandleApplyTemplate(
      Request(
          "/apply-template",
          R"({"model":"test-model","messages":[{"role":"user","content":"x"}]})"),
      backend);
  Expect(reply.status == 501 && Code(reply) == "template_unavailable",
         "apply-template says when the template is not reachable");
}

void TestApplyTemplate() {
  ByteBackend backend;
  auto reply = superroc::server::HandleApplyTemplate(
      Request(
          "/apply-template",
          R"({"model":"test-model","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hello"}]})"),
      backend);
  Expect(reply.status == 200, "apply-template answers: " + reply.body);
  const std::string prompt =
      superroc::json::parse(reply.body).member_str("prompt");
  Expect(prompt.find("be brief") != std::string::npos &&
             prompt.find("hello") != std::string::npos &&
             prompt.find("be brief") < prompt.find("hello") &&
             prompt.ends_with("tools=0"),
         "the prompt holds every message in order: " + prompt);
  reply = superroc::server::HandleApplyTemplate(
      Request(
          "/apply-template",
          R"({"model":"test-model","messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]})"),
      backend);
  Expect(reply.status == 200 && superroc::json::parse(reply.body)
                                    .member_str("prompt")
                                    .ends_with("tools=1"),
         "tools reach the template: " + reply.body);
  Expect(superroc::server::HandleApplyTemplate(
             Request("/apply-template", R"({"model":"test-model"})"), backend)
                 .status == 400,
         "apply-template needs messages");
  Expect(superroc::server::HandleApplyTemplate(Request("/apply-template", "{"),
                                               backend)
                 .status == 400,
         "a broken body is a 400");
}

}  // namespace

int main() {
  TestTokenize();
  TestDetokenize();
  TestRoundTrip();
  TestNoTokenizer();
  TestApplyTemplate();
  std::cout << "text_tools_api_test ok\n";
  return 0;
}
