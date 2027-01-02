#include "src/models/minicpmo/speech/token2wav.hpp"

#include <array>
#include <cmath>
#include <unordered_set>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/minicpmo/speech/arithmetic.hpp"
#include "src/models/minicpmo/speech/file.hpp"

namespace superroc::models::minicpmo::speech {
namespace {

struct FamilySpec {
  std::string_view pattern;
  std::vector<std::uint64_t> dimensions;
  unsigned count;
};

struct Layout {
  std::string_view file, architecture;
  unsigned tensors;
  std::vector<FamilySpec> families;
};

void Validate(const Reader& reader, Layout& layout) {
  std::unordered_set<std::string_view> seen;
  for (const auto& t : reader.GetTensors()) {
    auto family = detail::Family(t.name);
    auto& rules = layout.families;
    auto match = std::find_if(rules.begin(), rules.end(), [&](auto& spec) {
      return spec.pattern == family && spec.dimensions == t.dimensions &&
             spec.count;
    });
    if (match == rules.end() || !seen.insert(t.name).second ||
        t.type != Type::kF32 || t.packed16 || !t.data ||
        t.size_bytes != t.ElementCount() * sizeof(float))
      throw std::runtime_error("Unexpected tensor " + std::string(t.name) +
                               " in " + std::string(layout.file) + ".");
    --match->count;
  }
  for (auto& spec : layout.families)
    if (spec.count)
      throw std::runtime_error("Incomplete tensor family " +
                               std::string(spec.pattern) + " in " +
                               std::string(layout.file) + ".");
}

std::span<const float> View(const core::GgufTensorInfo& t) {
  return {static_cast<const float*>(t.data), t.ElementCount()};
}

}  // namespace

struct Token2Wav::Impl {
  std::array<std::unique_ptr<Reader>, 5> files;

  const Reader& Get(Part p) const {
    auto i = static_cast<std::size_t>(p);
    if (i >= files.size())
      throw std::runtime_error("Unknown token2wav component.");
    return *files[i];
  }

  int steps = 0, frames = 0;
  std::map<std::string, std::vector<float>> prompt;

  void ReadVoice(const std::filesystem::path& path, Layout& layout) {
    auto& file = files[static_cast<std::size_t>(Part::kPrompt)];
    std::string why;
    file = Reader::OpenFile(path, &why, Reader::FileRole::kSidecar);
    if (!file)
      throw std::runtime_error("Cannot open voice " + path.string() + ": " +
                               why);
    const auto& r = *file;
    const auto arch = r.GetMetadataString("general.architecture");
    if (r.GetVersion() != 3 ||
        (arch != layout.architecture && arch != "superroc-voice"))
      throw std::runtime_error(
          "Expected GGUF v3 superroc-voice or t2w_prompt_cache in " +
          path.string() + ".");
    if (arch == layout.architecture) {
      Validate(r, layout);
      steps = int(
          r.FindTensor("prompt_cache.estimator_cnn_cache")->dimensions[2] / 16);
      frames =
          int(r.FindTensor("prompt_cache.conformer_att_cache")->dimensions[1]);
      return;
    }
    const auto n = r.GetMetadataUint32("superroc.voice.steps").value_or(0);
    const auto f = r.GetMetadataUint32("superroc.voice.frames").value_or(0);
    const auto lang = r.GetMetadataString("superroc.voice.language");
    if (!n || n > 16 || !f || f >= 1000 || f % 2 ||
        (lang != "en" && lang != "zh") ||
        r.GetMetadataString("superroc.voice.name").value_or("").empty() ||
        r.GetMetadataString("superroc.voice.source").value_or("").empty())
      throw std::runtime_error("Invalid superroc-voice metadata in " +
                               path.string() + ".");
    steps = int(n);
    frames = int(f);
    Require(r, "prompt_cache.spk_cb", Type::kF32, {192, 1});
    auto half = [&](const std::string& key, std::vector<std::uint64_t> shape) {
      const auto& t = Require(r, key, Type::kF16, shape);
      return std::span(static_cast<const std::uint16_t*>(t.data),
                       t.ElementCount());
    };
    // A voice is a reset point. Reject mid-turn histories and nonzero phase.
    if (r.GetMetadataUint32("superroc.voice.mel_length") != 0 ||
        r.GetMetadataUint32("superroc.voice.source_length") != 0)
      throw std::runtime_error("Expected empty initial vocoder histories.");
    for (auto value : half("vocoder.phase", {9, 1, 1}))
      if (quant::Fp16ToFloat(value) != 0)
        throw std::runtime_error("Expected reset vocoder phase.");
    for (std::string key :
         {"mel_offset", "source_offset", "source_end", "speech_offset",
          "finalized", "first_chunk", "gate_pos"}) {
      auto value = half("vocoder." + key, {1});
      if (quant::Fp16ToFloat(value[0]) != (key == "first_chunk" ? 1.F : 0.F))
        throw std::runtime_error("Unexpected initial vocoder state for " + key +
                                 ".");
    }

    // Normalize package axes once to the branch-major prompt layout.
    auto convert = [&](const std::string& key, std::vector<std::uint64_t> shape,
                       auto index) {
      const std::string name = "prompt_cache." + key;
      auto src = half(name, shape);
      auto& dst = prompt[name];
      dst.resize(src.size());
      for (std::size_t i = 0; i < src.size(); ++i) {
        float value = quant::Fp16ToFloat(src[i]);
        if (!std::isfinite(value))
          throw std::runtime_error("Nonfinite voice cache " + name + ".");
        dst[index(i)] = value;
      }
    };
    convert("conformer_cnn_cache", {6, 512, 1},
            [](auto i) { return i % 6 * 512 + i / 6; });
    convert("conformer_att_cache", {128, f, 8, 1, 10},
            [](auto i) { return i; });
    auto slot = [n](std::size_t i) { return (i % 2) * n * 16 + i / 2; };
    convert("estimator_cnn_cache", {2, 1024, 2, 16, n}, [&](auto i) {
      return (2 * slot(i / 2048) + i % 2) * 1024 + i / 2 % 1024;
    });
    convert("estimator_att_cache", {128, f, 8, 2, 16, n}, [&](auto i) {
      const auto width = f * 1024;
      return slot(i / width) * width + i % width;
    });
  }

  Impl(const std::filesystem::path& directory,
       const std::filesystem::path& voice) {
    Layout layouts[] = {
#include "src/models/minicpmo/speech/layout.inc"
    };
    static_assert(std::size(layouts) == std::tuple_size_v<decltype(files)>);
    for (std::size_t i = 0; i < files.size(); ++i) {
      auto& layout = layouts[i];
      if (i == static_cast<std::size_t>(Part::kPrompt)) {
        ReadVoice(voice.empty() ? directory / layout.file : voice, layout);
        continue;
      }
      files[i] =
          Open(directory / layout.file, layout.architecture, layout.tensors);
      Validate(*files[i], layout);
    }
    const auto& h = Get(Part::kHiFT);
    if (h.GetMetadataFloat32("causal_hift.nsf_alpha") != 0.1F ||
        h.GetMetadataFloat32("causal_hift.nsf_sigma") != 0.003F ||
        h.GetMetadataFloat32("causal_hift.nsf_voiced_threshold") != 10.F ||
        h.GetMetadataFloat32("causal_hift.lrelu_slope") != 0.1F ||
        h.GetMetadataFloat32("causal_hift.audio_limit") != 0.99F)
      throw std::runtime_error(
          "Incompatible causal_hift.gguf source or output metadata.");
  }
};

Token2Wav::Token2Wav(const std::filesystem::path& directory,
                     const std::filesystem::path& voice)
    : impl_(std::make_unique<Impl>(directory, voice)) {}
Token2Wav::~Token2Wav() = default;

std::vector<float> Token2Wav::Embed(std::span<const Id> codes) const {
  auto& t = Require(impl_->Get(Part::kExtra), "input_embedding.weight",
                    Type::kF32, {512, 6561});
  return detail::Gather(View(t), codes);
}

int Token2Wav::VoiceSteps() const {
  return impl_->steps;
}
int Token2Wav::VoiceFrames() const {
  return impl_->frames;
}

std::span<const float> Token2Wav::CachedSpeaker() const {
  return View(Require(impl_->Get(Part::kPrompt), "prompt_cache.spk_cb",
                      Type::kF32, {192, 1}));
}

std::vector<float> Token2Wav::Linear(Part part, std::string_view stem,
                                     std::span<const float> rows) const {
  auto& file = impl_->Get(part);
  std::string name(stem);
  auto* weight = file.FindTensor(name + ".weight");
  if (!weight || weight->dimensions.size() != 2 || name == "input_embedding")
    throw std::runtime_error("Expected a speech linear weight for " + name +
                             ".");
  auto in = weight->dimensions[0], out = weight->dimensions[1];
  std::span<const float> bias;
  if (!stem.ends_with(".linear_pos"))
    bias = View(Require(file, name + ".bias", Type::kF32, {out}));
  return detail::Affine(rows, View(*weight), bias, in, out);
}

std::vector<float> Token2Wav::SpeakerAffine(
    std::span<const float> speaker) const {
  return Linear(Part::kExtra, "spk_embed_affine_layer", speaker);
}

std::vector<float> Token2Wav::EncoderProjection(
    std::span<const float> encoded) const {
  return Linear(Part::kExtra, "encoder_proj", encoded);
}

std::vector<float> Token2Wav::FlowInput(std::span<const float> features) const {
  return Linear(Part::kFlow, "estimator.in_proj", features);
}

std::vector<float> Token2Wav::FlowOutput(
    std::span<const float> features) const {
  return Linear(Part::kFlow, "estimator.final_layer.linear", features);
}

std::vector<float> Token2Wav::SourceLinear(
    std::span<const float> harmonics) const {
  return Linear(Part::kHiFT, "m_source.l_linear", harmonics);
}

std::span<const float> Token2Wav::Tensor(Part part, const std::string& name,
                                         std::size_t elements) const {
  if (part == Part::kPrompt) {
    auto it = impl_->prompt.find(name);
    if (it != impl_->prompt.end() && it->second.size() == elements)
      return it->second;
  }
  auto* t = impl_->Get(part).FindTensor(name);
  if (!t || t->type != Type::kF32 || t->ElementCount() != elements)
    throw std::runtime_error("Missing or incompatible sound tensor " + name);
  return View(*t);
}

}  // namespace superroc::models::minicpmo::speech
