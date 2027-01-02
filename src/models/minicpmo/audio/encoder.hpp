#ifndef SUPERROC_MODELS_MINICPMO_AUDIO_ENCODER_HPP_
#define SUPERROC_MODELS_MINICPMO_AUDIO_ENCODER_HPP_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace superroc::models::minicpmo::audio {

class Encoder {
public:
  static constexpr std::size_t kWidth = 2048;
  // Segment index, stage, temporary row-major host view, row width.
  using Observer = std::function<void(std::size_t, std::string_view,
                                      std::span<const float>, std::size_t)>;

  explicit Encoder(const std::filesystem::path& audio_gguf);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Both methods return packed host rows of kWidth floats. Whole calls
  // leave the current duplex conversation intact.
  std::vector<float> Encode(std::span<const float> pcm_16k_mono,
                            const Observer& observe = {});
  std::vector<float> Push(std::span<const float> second,
                          const Observer& observe = {});
  void Reset();
  std::size_t ResidentBytes() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::minicpmo::audio

#endif  // SUPERROC_MODELS_MINICPMO_AUDIO_ENCODER_HPP_
