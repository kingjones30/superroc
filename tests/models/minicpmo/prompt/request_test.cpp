#include <cmath>
#include <iostream>
#include <stdexcept>

#include "src/cli/serve/audio_stream.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/models/minicpmo/audio/mel.hpp"
#include "src/models/minicpmo/prompt.hpp"

namespace srv = superroc::server;
namespace mo = superroc::models::minicpmo;
using superroc::json::Value;

std::string Wav(unsigned seconds, unsigned rate, unsigned channels) {
  std::vector<float> signal(seconds * rate * channels);
  for (std::size_t i = 0; i < signal.size(); ++i)
    signal[i] = std::sin(2.0 * std::acos(-1.0) * 440 * (i / channels) / rate);
  const auto pcm = srv::EncodePcm16(signal);
  std::string data = "RIFF";
  auto le = [&](unsigned n, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
      data.push_back(static_cast<char>(n >> (8 * i)));
  };
  le(36 + pcm.size(), 4);
  data += "WAVEfmt ";
  le(16, 4);
  le(1, 2);
  le(channels, 2);
  le(rate, 4);
  le(rate * channels * 2, 4);
  le(channels * 2, 2);
  le(16, 2);
  data += "data";
  le(pcm.size(), 4);
  return srv::EncodeAudioBase64(data + pcm);
}

void Read(const std::string& encoded, bool enabled, unsigned seconds,
          std::string_view format = "wav") {
  auto input = superroc::json::parse(R"({"role":"user","content":[]})");
  auto& parts = input["content"];
  parts.push_back(superroc::json::parse(R"({"type":"text","text":"Listen"})"));
  Value sound = Value::object();
  sound["type"] = "input_audio";
  sound["input_audio"]["format"] = std::string(format);
  sound["input_audio"]["data"] = encoded;
  parts.push_back(std::move(sound));
  parts.push_back(
      superroc::json::parse(R"({"type":"text","text":"Describe"})"));
  superroc::core::ImageReadBudget budget;
  budget.accepts_audio = enabled;
  budget.join_parts_with_newlines = true;
  superroc::tokenization::ChatMessage message;
  std::string error;
  const bool ok =
      srv::ParseOpenAiResponseMessage(input, &message, budget, &error);
  if (ok != (seconds != 0) || (!ok && error.empty()))
    throw std::runtime_error("wrong input_audio acceptance: " + error);
  if (!enabled && error.find("does not support audio") == error.npos)
    throw std::runtime_error("missing audio capability error");
  if (!ok)
    return;
  if (message.images.size() != 1 || !message.images.front().pcm ||
      message.images.front().pcm->size() != seconds * mo::audio::kRate ||
      message.images.front().offset != std::string_view("Listen\n").size())
    throw std::runtime_error("wrong sound length or placement");
  const auto rendered = mo::Render(std::span(&message, 1), {}, {});
  if (rendered.text.find("Listen\n<audio>./</audio>\nDescribe") == error.npos)
    throw std::runtime_error("missing sound marker or newline");
}

int main() try {
  constexpr auto rate = mo::audio::kRate;
  const auto one = Wav(1, rate, 1);
  Read(one, false, 0);
  Read(one, true, 1);
  Read("A=A=", true, 0);
  Read("", true, 0);
  Read(Wav(0, rate, 1), true, 0);
  Read(Wav(1, rate / 2, 1), true, 0);
  Read(Wav(1, rate, 2), true, 0);
  Read(Wav(31, rate, 1), true, 31);
  Read(one, true, 0, "mp3");
  std::cout << "input_audio request checks passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
