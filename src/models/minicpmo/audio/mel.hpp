#ifndef SUPERROC_MODELS_MINICPMO_AUDIO_MEL_HPP_
#define SUPERROC_MODELS_MINICPMO_AUDIO_MEL_HPP_

#include <cstddef>
#include <span>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"

namespace superroc::models::minicpmo::audio {

inline constexpr std::size_t kRate = qwen3_asr::kAudioSampleRate;
inline constexpr std::size_t kHop = qwen3_asr::kAudioHopLength;
inline constexpr std::size_t kWindow = qwen3_asr::kAudioFftSize;
inline constexpr std::size_t kBins = kWindow / 2 + 1;
inline constexpr std::size_t kBands = 80;
inline constexpr std::size_t kSegment = 30 * kRate;
inline constexpr std::size_t kPool = 5;
inline constexpr std::size_t kContext = 20 * kRate / 1000 / kHop;

constexpr std::size_t Frames(std::size_t samples) {
  return samples / kHop + (samples % kHop != 0);
}
constexpr std::size_t Rows(std::size_t samples) {
  return ((Frames(samples) + 1) / 2) / kPool;
}

// GGUF order [band, frequency]. Features below are [frame, band].
std::span<const float> Filters();
std::vector<float> Mel(std::span<const float> segment);

class StreamingMel {
public:
  std::vector<float> Push(std::span<const float> second);
  bool first() const { return pcm_.empty(); }

private:
  std::vector<float> pcm_;
  std::vector<float> stable_log_;
  std::size_t emitted_ = 0;
};

}  // namespace superroc::models::minicpmo::audio

#endif  // SUPERROC_MODELS_MINICPMO_AUDIO_MEL_HPP_
