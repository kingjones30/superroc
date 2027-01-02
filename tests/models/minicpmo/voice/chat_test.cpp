#include <iostream>

#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/spoken_audio.hpp"
#include "src/models/minicpmo/prompt.hpp"

namespace srv = superroc::server;
namespace tok = superroc::tokenization;
namespace mo = superroc::models::minicpmo;
using superroc::json::parse;
using superroc::sampling::SamplingConfig;

struct Backend final : srv::TextGenerationBackend {
  bool ready() const override { return true; }
  std::string model_id() const override { return "voice"; }
  std::vector<std::string> voices() const override { return {"default"}; }
  std::size_t count_tokens(std::string_view s) const override {
    return s.size();
  }
  Result complete(std::string_view, std::size_t, const SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    throw std::runtime_error("Unexpected completion");
  }
  Result chat(const srv::ChatRequest& req, std::size_t, const SamplingConfig&,
              const CancellationCheck&, const TokenCallback& emit) override {
    Result result;
    result.text = "hello";
    if (req.spoken) {
      const float pcm[] = {-1, 0, 1};
      req.spoken->Append(pcm);
    }
    if (emit)
      emit(result.text);
    return result;
  }
};

void Check(bool ok) {
  if (!ok)
    throw std::runtime_error("Unexpected spoken chat response.");
}

int main() try {
  Backend backend;
  srv::HttpRequest request;
  auto body = parse(
      R"({"messages":[{"role":"user","content":"hello"}],"modalities":["text","audio"],"audio":{"voice":"default","format":"pcm16"}})");
  auto send = [&] {
    request.body = body.dump();
    return srv::HandleOpenAiChat(request, backend);
  };
  auto reply = send();
  Check(reply.status == 200);
  auto root = parse(reply.body);
  auto message = root["choices"].items().front().find("message");
  Check(message && message->find("content") &&
        message->find("content")->is_null());
  auto audio = message->find("audio");
  Check(audio && audio->member_str("transcript") == "hello" &&
        !audio->member_str("id").empty() &&
        !audio->member_str("data").empty() && audio->find("expires_at"));
  body["stream"] = true;
  body["stream_options"] = parse(R"({"include_usage":true})");
  reply = send();
  Check(reply.status == 200 && reply.streaming_body);
  std::string events;
  reply.streaming_body([&](auto chunk) {
    events += chunk;
    return true;
  });
  for (auto field : {"\"transcript\":\"hello\"", "\"data\"", "\"expires_at\"",
                     "\"usage\"", "[DONE]"})
    Check(events.find(field) != events.npos);
  Check(events.find("\"content\":") == events.npos);
  body["audio"]["format"] = "wav";
  Check(send().status == 400);
  body["stream"] = false;
  body["audio"]["voice"] = "missing";
  Check(send().status == 400);
  std::vector<tok::ChatMessage> turns{{tok::ChatRole::kSystem, "Be brief."},
                                      {tok::ChatRole::kUser, "hello"}};
  mo::AddVoicePrompt(turns, std::make_shared<std::vector<float>>(16000), false);
  Check(turns.size() == 2 && turns.front().content.ends_with("Be brief."));
  tok::ChatTemplateOptions options;
  options.enable_thinking = false;
  auto text = mo::Render(turns, {}, options).text;
  Check(text.find("audio prompt.<audio>./</audio>Please assist") != text.npos);
  Check(text.ends_with("<think>\n\n</think>\n\n"));
  std::cout << "Spoken chat responses passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
