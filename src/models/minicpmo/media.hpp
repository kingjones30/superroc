#pragma once

#include <list>
#include <mutex>

#include "src/models/minicpmo/audio/encoder.hpp"
#include "src/models/minicpmo/vision/encoder.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace superroc::models::minicpmo {

class Media;
struct MediaPart {
  std::shared_ptr<Media> encoders;
  tokenization::ChatMessage::ImagePart input;
  std::array<std::uint8_t, 32> key;
  unsigned rows;
  bool cache;
};

class Media : public std::enable_shared_from_this<Media> {
public:
  static std::shared_ptr<Media> Open(const std::filesystem::path& model,
                                     const std::string& option,
                                     const std::string& voice_dir = {});
  const auto& Voices() const { return voices_; }
  const auto& VoiceDirectory() const { return voice_dir_; }
  bool HasVision() const { return vision_ != nullptr; }
  bool HasAudio() const { return audio_ != nullptr; }
  std::size_t VoiceBytes() const noexcept {
    return voice_weights_ + voice_scratch_;
  }
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes(std::size_t context) const noexcept;

  qwen::vision::Prompt Prepare(
      const tokenization::QwenTokenizer& tokenizer,
      std::span<const tokenization::ChatMessage> messages,
      std::span<const tokenization::ChatTool> tools,
      tokenization::ChatTemplateOptions options, unsigned limit, bool cache);
  std::shared_ptr<const float> Encode(
      const MediaPart& part,
      const vision::Encoder::CancellationCheck& cancelled);

private:
  struct Entry {
    std::array<std::uint8_t, 32> key;
    std::shared_ptr<const float> data;
    std::size_t bytes;
  };
  std::shared_ptr<vision::Encoder> vision_;
  std::unique_ptr<audio::Encoder> audio_;
  std::string audio_identity_;
  std::filesystem::path voice_dir_;
  std::vector<std::string> voices_;
  std::size_t voice_weights_ = 0, voice_scratch_ = 0;
  void DiscoverVoices(const std::filesystem::path& directory);
  std::mutex mutex_;
  std::list<Entry> cache_;
  std::size_t bytes_ = 0;
};

}  // namespace superroc::models::minicpmo
