#include "src/models/minicpmo/voice.hpp"

#include <array>
#include <fstream>

#include "src/models/minicpmo/audio/mel.hpp"
#include "src/models/qwen3_asr/audio.hpp"

namespace superroc::models::minicpmo {

std::shared_ptr<const std::vector<float>> ReadRecording(
    const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0)
    throw std::invalid_argument("Cannot read the voice recording.");
  std::vector<std::byte> bytes(static_cast<std::size_t>(file.tellg()));
  file.seekg(0);
  qwen3_asr::AudioBuffer wav;
  std::string error;
  if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
      !qwen3_asr::DecodeWav(bytes, &wav, &error) ||
      wav.sample_rate != audio::kRate || wav.channels != 1 ||
      !audio::Rows(wav.samples.size()))
    throw std::invalid_argument(
        "The voice needs a mono 16 kHz WAV recording. " + error);
  return std::make_shared<const std::vector<float>>(std::move(wav.samples));
}

static std::shared_ptr<speech::Token2Wav> Select(
    VoiceAssets& bank, const std::filesystem::path& dir,
    const std::string& name) {
  auto& weights = bank.weights[name];
  if (!weights)
    weights = std::make_shared<speech::Token2Wav>(
        dir, dir / "voices" / (name + ".gguf"));
  return weights;
}

VoiceAssets VoiceBank::Load(const std::filesystem::path& directory,
                            const std::vector<std::string>& voices) {
  VoiceAssets ready;
  ready.idle = std::make_unique<speech::Talker>(directory /
                                                "MiniCPM-o-5_5-tts-F16.gguf");
  for (const auto& name : voices) {
    // Creating a device stream uploads the weights and default noise.
    // The turn scratch goes away before loading the next voice.
    speech::SoundStream stream(*Select(ready, directory, name), true);
  }
  return ready;
}

void VoiceAssets::Warm() {
  // Exercise the same first projection, single-code steps and nonfinal
  // render as a live stream. Start resets the talker for the real turn.
  constexpr std::array<speech::Id, 5> ids{};
  const std::array<float, ids.size() * speech::kHidden> rows{};
  idle->Start();
  idle->Push(ids, rows);
  auto codes = idle->Next({.mode = speech::Mode::kSimplex,
                           .final = false,
                           .greedy = true,
                           .draws = 18,
                           .suppress_eos = true});
  speech::SoundStream renderer(*weights.begin()->second, true);
  std::vector<float> discard;
  renderer.RenderInto({std::move(codes), false}, discard);
}

std::unique_ptr<speech::Talker> VoiceBank::Take(
    const std::filesystem::path& directory) {
  if (loading.valid())
    assets = loading.get();
  if (assets.idle)
    return std::move(assets.idle);
  return std::make_unique<speech::Talker>(directory /
                                          "MiniCPM-o-5_5-tts-F16.gguf");
}

Voice::Voice(VoiceBank& bank, const std::filesystem::path& directory,
             const std::string& name, std::uint32_t seed, AudioSink output,
             VoiceCancelled cancelled, VoiceTiming& timing)
    : bank_(bank),
      talker_(bank.Take(directory)),
      weights_(Select(bank.assets, directory, name)),
      renderer_(*weights_, true, seed),
      sequence_(*talker_, renderer_, seed, std::move(output),
                std::move(cancelled), &timing) {}

void Voice::Push(speech::Id id, std::span<const float> row) {
  sequence_.Push(id, row);
}

void Voice::Finish() {
  sequence_.Finish();
  if (!bank_.assets.idle)
    bank_.assets.idle = std::move(talker_);
}

}  // namespace superroc::models::minicpmo
