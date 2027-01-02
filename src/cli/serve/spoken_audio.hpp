#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/cli/serve/audio_stream.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

// The scheduler produces samples. Only the HTTP reader writes the socket.
struct SpokenAudio {
  std::string voice, id;
  bool wav = false;
  bool read_aloud = false;

  void Append(std::span<const float> samples) {
    std::lock_guard guard(lock);
    pending.insert(pending.end(), samples.begin(), samples.end());
  }

  std::vector<float> Take() {
    std::lock_guard guard(lock);
    return std::exchange(pending, {});
  }

  json::Value Delta() const {
    auto audio = json::Value::object();
    audio["id"] = id;
    return audio;
  }

  json::Value Message(std::string_view transcript, long long expires) {
    auto audio = Delta();
    const auto samples = Take();
    auto data = wav ? EncodeWav(samples, 24000) : EncodePcm16(samples);
    if (!samples.empty() && data.empty())
      throw std::runtime_error("The voice produced invalid samples.");
    audio["data"] = EncodeAudioBase64(data);
    audio["transcript"] = std::string(transcript);
    audio["expires_at"] = expires;
    return audio;
  }

private:
  std::mutex lock;
  std::vector<float> pending;
};

inline std::string ReadSpokenAudio(const json::Value& body,
                                   const std::vector<std::string>& voices,
                                   std::shared_ptr<SpokenAudio>& output) {
  const auto* modes = body.find("modalities");
  const auto* audio = body.find("audio");
  const auto present = [](const auto* v) { return v && !v->is_null(); };
  if (!present(modes) || (modes->is_array() && modes->size() == 1 &&
                          modes->items().front().is_string() &&
                          modes->items().front().str() == "text"))
    return present(audio) ? "Audio options require text and audio modalities."
                          : "";
  if (!modes->is_array() || modes->size() != 2 ||
      !modes->items().front().is_string() ||
      modes->items().front().str() != "text" ||
      !modes->items().back().is_string() ||
      modes->items().back().str() != "audio")
    return "Choose text alone or text and audio.";
  if (present(body.find("tools")) || present(body.find("response_format")))
    return "Spoken answers cannot use tools or a response format.";
  if (!present(audio) || !audio->is_object())
    return "Supply a voice and a format in audio.";
  const auto voice = audio->member_str("voice");
  if (std::ranges::find(voices, voice) == voices.end())
    return "The requested voice is unavailable.";
  const auto format = audio->member_str("format");
  if (format != "wav" && format != "pcm16")
    return "Choose wav or pcm16 for audio.";
  if (format == "wav" && body.find("stream") &&
      body.find("stream")->is_bool() && body.find("stream")->as_bool())
    return "Streaming spoken answers require pcm16.";
  output = std::make_shared<SpokenAudio>();
  output->voice = voice;
  output->wav = format == "wav";
  return {};
}

}  // namespace superroc::server
