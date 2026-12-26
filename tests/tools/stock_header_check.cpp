// stock_header_check -- bind each named stock GGUF exactly as the text
// loader binds it before any GPU call, and print one line per file.
//
// Usage:
//   stock_header_check <model.gguf> [<model.gguf> ...]
//
// For each FILE argument: open the GGUF through the engine's reader (split
// files take the first part; opening any other part fails the open and
// prints REFUSED), parse the family config and bind the weights with the
// same function the serve loader's bind step calls, then print one line
// `OK arch file` or `REFUSED arch file: message`. No GPU call and no read
// of weight bytes: the headers carry empty weight data and the binders only
// check names, shapes, types and encoded sizes from the tensor table.
//
// Dispatch (src/cli/serve/inference_backend.cpp, same functions):
//   qwen4exp -> qwen38_flash_next::ModelWeights::Bind (as Model::Load does);
//   gemma4 -> Config::FromGguf + Weights::Bind on a metadata-role reader
//     (as Engine::Load does);
//   nemochonk -> ParseNemoChonkConfig + Weights::Bind (as Model::Init does);
//   every other known arch (qwen35, qwen35moe, inkling2_loop, lfm2moe,
//     flint, muse-glimmer) -> QwenModelWeights::LoadFromGguf (as
//     QwenGpuModel::CreateFromGguf does, which delegates inkling2_loop to
//     the inkling binder). Unknown arches refuse at the registry gate with
//     the loader's message. CPU only.

#include <cstdio>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_family.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/weights.hpp"
#include "src/models/qwen/state.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace {

using superroc::core::GgufReader;

bool CheckFile(const std::string& path) {
  std::string error;
  // The serve loader opens every model with the default role first.
  auto reader = GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::printf("REFUSED ? %s: %s\n", path.c_str(), error.c_str());
    return false;
  }
  const std::string arch(
      reader->GetMetadataString("general.architecture").value_or(""));
  const superroc::core::ModelFamily* family =
      superroc::core::FindModelFamily(arch);
  if (family == nullptr) {
    std::printf("REFUSED %s %s: unsupported architecture: %s\n",
                arch.empty() ? "?" : arch.c_str(), path.c_str(), arch.c_str());
    return false;
  }
  using superroc::core::ModelFamilyId;
  if (superroc::core::IsModelFamily(arch, ModelFamilyId::kQwen4Exp)) {
    auto bound = superroc::models::qwen38_flash_next::ModelWeights::Bind(
        *reader, &error);
    if (!bound.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
  } else if (superroc::core::IsModelFamily(arch, ModelFamilyId::kGemma4)) {
    // Engine::Load re-opens with the metadata role: tensor table only, no
    // load-time repack, payloads stay as stored.
    auto meta =
        GgufReader::OpenFile(path, &error, GgufReader::FileRole::kMetadata);
    if (meta == nullptr) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
    auto config = superroc::models::gemma4::Config::FromGguf(*meta, &error);
    if (!config.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
    auto bound =
        superroc::models::gemma4::Weights::Bind(*meta, *config, &error);
    if (!bound.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
  } else if (superroc::core::IsModelFamily(arch, ModelFamilyId::kNemoChonk)) {
    auto config =
        superroc::models::nemochonk::ParseNemoChonkConfig(*reader, &error);
    if (!config.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
    auto bound =
        superroc::models::nemochonk::Weights::Bind(*reader, *config, &error);
    if (!bound.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
  } else {
    auto bound =
        superroc::models::QwenModelWeights::LoadFromGguf(*reader, &error);
    if (!bound.has_value()) {
      std::printf("REFUSED %s %s: %s\n", arch.c_str(), path.c_str(),
                  error.c_str());
      return false;
    }
  }
  std::printf("OK %s %s\n", arch.c_str(), path.c_str());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf> [<model.gguf> ...]\n",
                 argv[0]);
    return 77;
  }
  int ok = 0;
  for (int i = 1; i < argc; ++i) {
    if (CheckFile(argv[i])) {
      ++ok;
    }
  }
  std::printf("RESULT header-check %d/%d\n", ok, argc - 1);
  return ok == argc - 1 ? 0 : 1;
}
