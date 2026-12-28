#ifndef SUPERROC_MODELS_MAKER_MODEL_HPP_
#define SUPERROC_MODELS_MAKER_MODEL_HPP_

#include "src/core/gguf_reader.hpp"
#include "src/core/maker_profile.hpp"

namespace superroc::models {

/// The row of the makers' table (src/core/maker_profile.hpp) for a model file,
/// from its architecture and its own chat template.
[[nodiscard]] MakerModel IdentifyMakerModel(const core::GgufReader& reader);

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_MAKER_MODEL_HPP_
