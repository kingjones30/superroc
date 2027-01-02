#pragma once

#include <stdexcept>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::minicpmo::speech {

using Reader = core::GgufReader;
using Type = core::GgmlType;

inline std::unique_ptr<Reader> Open(const std::filesystem::path& file,
                                    std::string_view arch, std::size_t count) {
  std::string why;
  auto r = Reader::OpenFile(file, &why, Reader::FileRole::kSidecar);
  if (!r)
    throw std::runtime_error("Cannot open " + file.string() + ": " + why);
  if (r->GetVersion() != 3 || r->GetTensorCount() != count ||
      r->GetMetadataString("general.architecture") != arch)
    throw std::runtime_error(
        "Wrong GGUF version, architecture or tensor count in " + file.string() +
        ". Expected " + std::string(arch) + ".");
  return r;
}

inline const core::GgufTensorInfo& Require(const Reader& file,
                                           std::string_view key, Type type,
                                           std::vector<std::uint64_t> shape) {
  auto t = file.FindTensor(key);
  if (!t || !t->data || t->packed16 || t->type != type ||
      t->dimensions != shape ||
      t->size_bytes != t->ElementCount() * (type == Type::kF32 ? 4 : 2))
    throw std::runtime_error("Missing or incompatible speech tensor " +
                             std::string(key) + ".");
  return *t;
}

}  // namespace superroc::models::minicpmo::speech
