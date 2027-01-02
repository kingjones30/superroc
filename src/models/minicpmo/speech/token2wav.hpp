#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/models/minicpmo/speech/talker.hpp"

namespace superroc::models::minicpmo::speech {

namespace sound {
struct DeviceModel;
}

struct Piece {
  std::vector<Id> codes;
  bool last;
};

class CodeStream {
public:
  CodeStream() = default;
  explicit CodeStream(std::size_t advance) : advance_(advance) {
    if (!advance)
      throw std::invalid_argument("A sound piece needs fresh codes.");
  }
  // A final push is the maker's final producer yield. Flush it intact.
  std::vector<Piece> Push(std::span<const Id> codes, bool last);

private:
  std::size_t advance_ = 25;
  std::vector<Id> buffer_;
  bool closed_ = false;
};

// Adapter to the maker's duplex stream boundary. The caller supplies
// flow.pre_lookahead_len and a renderer returning little-endian PCM16.
// The renderer consumes prefix_mel_floor_frames in place.
struct Prefix {
  unsigned mel_floor_frames = 2;
  unsigned notch_frame = 2 * 3;
  float notch_half_width = 30.F * 24.F / 480.F;
};

class DuplexTurn {
public:
  using Renderer =
      std::function<std::vector<std::uint8_t>(const Piece&, Prefix&)>;
  explicit DuplexTurn(unsigned lookahead);
  std::vector<Piece> Split(std::span<const Id> codes, bool final, bool force,
                           std::span<const Id> terminators = {});
  static std::vector<float> Pcm(std::span<const std::uint8_t> bytes,
                                bool final);
  std::vector<float> Push(std::span<const Id> codes, bool final,
                          const Renderer& render, bool force = false,
                          std::span<const Id> terminators = {});

private:
  Prefix prefix_;
  std::vector<Id> buffer_;
  unsigned lookahead_;
  bool flushed_ = false, closed_ = false;
};

enum class Part { kHiFT, kEncoder, kExtra, kFlow, kPrompt };

// Validated, immutable GGUF components. Keep alive while rendering.
class Token2Wav {
public:
  explicit Token2Wav(const std::filesystem::path& directory,
                     const std::filesystem::path& voice = {});
  ~Token2Wav();
  std::vector<float> Embed(std::span<const Id> codes) const;
  int VoiceSteps() const;
  int VoiceFrames() const;
  std::span<const float> CachedSpeaker() const;
  std::vector<float> SpeakerAffine(std::span<const float> speaker) const;
  std::vector<float> EncoderProjection(std::span<const float> encoded) const;
  std::vector<float> FlowInput(std::span<const float> features) const;
  std::vector<float> FlowOutput(std::span<const float> features) const;
  std::vector<float> SourceLinear(std::span<const float> harmonics) const;

  // One named linear module at a time. Caller supplies the actual GGUF
  // stem (including numeric indices) and already prepared row-major inputs.
  std::vector<float> Linear(Part part, std::string_view stem,
                            std::span<const float> rows) const;

  std::span<const float> Tensor(Part part, const std::string& name,
                                std::size_t elements) const;

private:
  friend class SoundStream;
  mutable std::mutex upload_;
  mutable std::shared_ptr<sound::DeviceModel> device_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct SoundTrace {
  std::map<std::string, std::vector<float>> stages;
  std::map<std::string, double> milliseconds;
};

// One object per utterance. Nonfinal pieces include three lookahead codes.
// Noise overrides are [frames,80] for this call and [samples,9] for the turn.
class SoundStream {
public:
  explicit SoundStream(const Token2Wav& weights, bool use_hip = false,
                       std::uint32_t seed = 0);
  ~SoundStream();
  std::vector<float> Render(const Piece& piece, SoundTrace* trace = nullptr,
                            std::span<const float> flow_noise = {},
                            std::span<const float> source_noise = {});
  // Reuse the caller's output capacity across successive pieces.
  void RenderInto(const Piece& piece, std::vector<float>& output,
                  std::span<const float> flow_noise = {},
                  std::span<const float> source_noise = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::minicpmo::speech
