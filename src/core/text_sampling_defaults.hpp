#ifndef SUPERROC_CORE_TEXT_SAMPLING_DEFAULTS_HPP_
#define SUPERROC_CORE_TEXT_SAMPLING_DEFAULTS_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "src/core/gguf_reader.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/sampling.hpp"

namespace superroc::sampling {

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
/// request could use.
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
  return file;
}

/// The sampling of a request before its own fields. The operator's flags win
/// one by one. Below them stand the maker's values (src/core/maker_profile.hpp)
/// for a reply with or without a thought, and those of the model file: the
/// maker's win where he names more than a file can, else they only stand in for
/// a file that recommends nothing.
inline SamplingConfig ResolveTextSampling(MakerModel model,
                                          std::optional<bool> thinking,
                                          const SamplingConfig& configured,
                                          const SamplingOverrides& supplied,
                                          const FileSampling& file = {}) {
  const MakerProfile& maker = MakerProfileOf(model);
  const MakerSampling& own = thinking == false && maker.sampling_off
                                 ? *maker.sampling_off
                                 : maker.sampling;
  const bool file_speaks = file.temperature || file.top_k || file.top_p ||
                           file.min_p || file.repeat_penalty ||
                           file.repeat_last_n;
  SamplingConfig result = configured;
  const auto fill = [](auto* value, bool set_by_operator, const auto& named) {
    if (named && !set_by_operator)
      *value = *named;
  };
  if (maker.sampling_over_file || !file_speaks) {
    fill(&result.temperature, supplied.temperature, own.temperature);
    fill(&result.top_k, supplied.top_k, own.top_k);
    fill(&result.top_p, supplied.top_p, own.top_p);
    fill(&result.min_p, supplied.min_p, own.min_p);
    fill(&result.presence_penalty, supplied.presence_penalty,
         own.presence_penalty);
    return result;
  }
  fill(&result.temperature, supplied.temperature, file.temperature);
  fill(&result.top_k, supplied.top_k, file.top_k);
  fill(&result.top_p, supplied.top_p, file.top_p);
  fill(&result.min_p, supplied.min_p, file.min_p);
  fill(&result.repeat_penalty, supplied.repeat_penalty, file.repeat_penalty);
  fill(&result.repeat_last_n, supplied.repeat_last_n, file.repeat_last_n);
  return result;
}

}  // namespace superroc::sampling

#endif
