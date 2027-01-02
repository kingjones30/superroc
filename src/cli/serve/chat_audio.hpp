#pragma once

#include "src/cli/serve/audio_stream.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/models/minicpmo/audio/mel.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

inline bool ReadChatAudio(const json::Value& part,
                          tokenization::ChatMessage& msg,
                          core::ImageReadBudget& budget, std::string& error) {
  const auto fail = [&](std::string reason) {
    error = std::move(reason);
    return false;
  };
  if (!budget.accepts_audio)
    return fail("model does not support audio input (missing audio sidecar)");
  if (msg.role != tokenization::ChatRole::kUser &&
      msg.role != tokenization::ChatRole::kTool)
    return fail("input_audio requires a user or tool message");
  const auto* audio = part.find("input_audio");
  if (!audio || !audio->is_object() || audio->member_str("format") != "wav")
    return fail("input_audio requires format 'wav'");
  const auto* data = audio->find("data");
  std::string bytes;
  if (!data || !data->is_string() || data->str().empty() ||
      !DecodeAudioBase64(data->str(), budget.remaining_bytes, &bytes))
    return fail(
        "input_audio.data must be nonempty base64 within the media budget");
  models::qwen3_asr::AudioBuffer decoded;
  std::string reason;
  if (!models::qwen3_asr::DecodeWav(std::as_bytes(std::span(bytes)), &decoded,
                                    &reason))
    return fail("invalid input_audio WAV: " + reason);
  if (decoded.channels != 1 ||
      decoded.sample_rate != models::minicpmo::audio::kRate)
    return fail("input_audio requires a 16000 Hz mono WAV");
  if (!models::minicpmo::audio::Rows(decoded.samples.size()))
    return fail("input_audio is too short to encode");
  budget.remaining_bytes -= bytes.size();
  msg.images.push_back(
      {msg.content.size(),
       {},
       false,
       std::make_shared<const std::vector<float>>(std::move(decoded.samples))});
  return true;
}

}  // namespace superroc::server
