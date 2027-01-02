#include <iostream>

#include "src/cli/serve/spoken_audio.hpp"

namespace srv = superroc::server;
using superroc::json::parse;

int main() try {
  auto body = parse(
      R"({"modalities":["text","audio"],"audio":{"voice":"default","format":"wav"}})");
  std::shared_ptr<srv::SpokenAudio> out;
  auto check = [&](auto request, bool valid, bool spoken) {
    out.reset();
    auto why = srv::ReadSpokenAudio(request, {"default"}, out);
    if (valid != why.empty() || bool(out) != spoken)
      throw std::runtime_error("Wrong acceptance for " + request.dump() + why);
  };
  check(parse("{}"), true, false);
  check(parse(R"({"modalities":["text"]})"), true, false);
  check(body, true, true);
  out->id = "audio_test";
  auto message = out->Message("hello", 0);
  std::string bytes;
  if (!srv::DecodeAudioBase64(message.member_str("data"), 44, &bytes) ||
      bytes.size() != 44 || bytes.substr(0, 4) != "RIFF" ||
      bytes.substr(24, 4) != std::string("\xc0\x5d\0\0", 4) ||
      message.member_str("transcript") != "hello" ||
      !message.find("expires_at"))
    throw std::runtime_error("Invalid WAV or transcript");
  body["stream"] = true;
  check(body, false, false);
  body["audio"]["format"] = "pcm16";
  check(body, true, true);
  const float samples[] = {-1, 0, 1};
  out->Append(samples);
  if (out->Message("hello", 0).member_str("data") !=
          srv::EncodeAudioBase64(srv::EncodePcm16(samples)) ||
      !out->Take().empty())
    throw std::runtime_error("Invalid PCM drain");
  for (auto key : {"tools", "response_format"}) {
    auto copy = body;
    copy[key] = parse("{}");
    check(copy, false, false);
  }
  body["audio"]["voice"] = "missing";
  check(body, false, false);
  body["audio"]["voice"] = "default";
  body["audio"]["format"] = "mp3";
  check(body, false, false);
  std::cout << "Spoken audio forms passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
