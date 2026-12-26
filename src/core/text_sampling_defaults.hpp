#ifndef SUPERROC_CORE_TEXT_SAMPLING_DEFAULTS_HPP_
#define SUPERROC_CORE_TEXT_SAMPLING_DEFAULTS_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/core/model_family.hpp"
#include "src/core/sampling.hpp"

namespace superroc::sampling {

enum class TextModelPreset {
  kUnspecified,
  kQwen38,
  kDeepSeekV4Flash,
  /// Ling-3.0-flash (bailingmoe3).
  kLing3,
  /// Raon-1 mini (raon1).
  kRaon1,
};

// Presence is independent of value: an explicit zero must override a preset.
struct SamplingOverrides {
  bool temperature{false};
  bool top_k{false};
  bool top_p{false};
  bool min_p{false};
  bool min_keep{false};
  bool seed{false};
  bool repeat_penalty{false};
  bool repeat_last_n{false};
  bool frequency_penalty{false};
  bool presence_penalty{false};

  static constexpr SamplingOverrides All() noexcept {
    return {true, true, true, true, true, true, true, true, true, true};
  }
};

/// The sampling that a model file recommends (its general.sampling.* keys).
/// A field is empty when the file does not name it or names a value that no
/// request could use. Files of two families were made before those keys came
/// into use: for a file with none of them, their makers' values stand here.
struct FileSampling {
  std::optional<float> temperature;
  std::optional<std::int32_t> top_k;
  std::optional<float> top_p;
  std::optional<float> min_p;
  std::optional<float> repeat_penalty;
  std::optional<std::size_t> repeat_last_n;
};

inline FileSampling ReadFileSampling(const core::GgufReader& reader) {
  const auto number = [&](const char* key, float low,
                          float high) -> std::optional<float> {
    const auto value = reader.GetMetadataFloat32(key);
    return value && std::isfinite(*value) && *value >= low && *value <= high
               ? value
               : std::nullopt;
  };
  const auto count = [&](const char* key) -> std::optional<std::uint32_t> {
    const auto value = reader.GetMetadataUint32(key);
    return value && *value <= 1U << 20U ? value : std::nullopt;
  };
  FileSampling file;
  file.temperature = number("general.sampling.temp", 0.0F, 5.0F);
  if (const auto k = count("general.sampling.top_k"))
    file.top_k = static_cast<std::int32_t>(*k);
  file.top_p = number("general.sampling.top_p", 0.01F, 1.0F);
  file.min_p = number("general.sampling.min_p", 0.0F, 0.99F);
  file.repeat_penalty = number("general.sampling.penalty_repeat", 0.1F, 10.0F);
  if (const auto n = count("general.sampling.penalty_last_n"))
    file.repeat_last_n = *n;
  if (file.temperature || file.top_k || file.top_p || file.min_p ||
      file.repeat_penalty || file.repeat_last_n)
    return file;
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (core::IsModelFamily(architecture, core::ModelFamilyId::kFlint))
    return {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F};
  if (core::IsModelFamily(architecture, core::ModelFamilyId::kNemoChonk))
    return {.temperature = 1.0F, .top_p = 1.0F, .min_p = 0.005F};
  return file;
}

inline TextModelPreset TextPreset(const core::ModelConfig& config) {
  if (superroc::core::IsModelFamily(config.architecture,
                                    superroc::core::ModelFamilyId::kDeepSeek4))
    return TextModelPreset::kDeepSeekV4Flash;
  if (superroc::core::IsModelFamily(config.architecture,
                                    superroc::core::ModelFamilyId::kQwen4Exp) ||
      (config.num_layers == 64 && config.hidden_size == 5120 &&
       config.vocab_size == 248320))
    return TextModelPreset::kQwen38;
  return TextModelPreset::kUnspecified;
}

inline SamplingConfig ResolveTextSampling(TextModelPreset model,
                                          std::optional<bool> thinking,
                                          const SamplingConfig& configured,
                                          const SamplingOverrides& supplied,
                                          const FileSampling& file = {}) {
  // A family without a preset takes what its file recommends. The presets know
  // more than a file: what changes when thinking is off.
  if (model == TextModelPreset::kUnspecified) {
    SamplingConfig result = configured;
    if (file.temperature && !supplied.temperature)
      result.temperature = *file.temperature;
    if (file.top_k && !supplied.top_k)
      result.top_k = *file.top_k;
    if (file.top_p && !supplied.top_p)
      result.top_p = *file.top_p;
    if (file.min_p && !supplied.min_p)
      result.min_p = *file.min_p;
    if (file.repeat_penalty && !supplied.repeat_penalty)
      result.repeat_penalty = *file.repeat_penalty;
    if (file.repeat_last_n && !supplied.repeat_last_n)
      result.repeat_last_n = *file.repeat_last_n;
    return result;
  }
  SamplingConfig result;
  // Presets change sampling controls, never the caller's output grammar.
  result.constraint = configured.constraint;
  result.temperature = 1.0F;
  result.top_p = 0.95F;
  if (model == TextModelPreset::kQwen38) {
    result.top_k = 20;
    if (!thinking.value_or(true)) {
      result.temperature = 0.7F;
      result.top_p = 0.8F;
      result.presence_penalty = 1.5F;
    }
  }
  // Ling-3.0-flash fell through to the generic 1.0 / 0.95 / no
  // top-k, hot enough to drift into DeepSeek-style tool tags
  // (<\uFF5Ctool\uFF5C>, <\uFF5Ctool\u2581call\uFF5C>, ...) that no parser
  // accepts. The fork runs Ling at temperature 0.6, top-p 0.95, top-k 20;
  // use the same. A request's own sampling fields still win.
  if (model == TextModelPreset::kLing3) {
    result.temperature = 0.6F;
    result.top_k = 20;
  }
  // Raon-1 mini's published generation settings:
  // temperature 1.0, top-p 0.95, top-k 20, min-p 0. The temperature and
  // top-p are the generic base above; only top-k has to be set.
  if (model == TextModelPreset::kRaon1) {
    result.top_k = 20;
  }
  if (supplied.temperature)
    result.temperature = configured.temperature;
  if (supplied.top_k)
    result.top_k = configured.top_k;
  if (supplied.top_p)
    result.top_p = configured.top_p;
  if (supplied.min_p)
    result.min_p = configured.min_p;
  if (supplied.min_keep)
    result.min_keep = configured.min_keep;
  if (supplied.seed)
    result.seed = configured.seed;
  if (supplied.repeat_penalty)
    result.repeat_penalty = configured.repeat_penalty;
  if (supplied.repeat_last_n)
    result.repeat_last_n = configured.repeat_last_n;
  if (supplied.frequency_penalty)
    result.frequency_penalty = configured.frequency_penalty;
  if (supplied.presence_penalty)
    result.presence_penalty = configured.presence_penalty;
  return result;
}

}  // namespace superroc::sampling

#endif
