#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

// Explicit, local weights-only import. A Loom program, preset execution policy,
// tokenizer, draft or vision tower is never loaded by this adapter.
namespace superroc::core::loom_gguf {

inline constexpr std::string_view kPrefix = "loom-gguf:";

inline const json::Value& Object(const json::Value& node,
                                 const std::string& key) {
  const auto* member = node.find(key);
  if (!member || !member->is_object())
    throw std::runtime_error("missing or invalid object '" + key + "'");
  return *member;
}

inline std::vector<std::string> Targets(const json::Value& service) {
  const auto& model = Object(Object(service, "parameters"), "model");
  const auto* files = model.find("files");
  if (!files || !files->is_array() || !files->size() || files->size() > 65535)
    throw std::runtime_error("expected 1..65535 ordered model files");
  std::vector<std::string> result;
  for (const auto& file : files->items()) {
    const auto name = file.is_string() ? file.str() : file.member_str("path");
    if (name.empty() || name.find_first_of("\\\r\n") != std::string::npos ||
        name.find('\0') != std::string::npos ||
        name.find(':') != std::string::npos)
      throw std::runtime_error("invalid local parameter path");
    const std::filesystem::path path(name);
    if (path.is_absolute() ||
        std::find(path.begin(), path.end(), "..") != path.end())
      throw std::runtime_error("expected package-relative parameter path");
    if (file.contains("transform") || file.contains("data") ||
        (file.contains("format") ? file.member_str("format") != "gguf"
                                 : path.extension() != ".gguf"))
      throw std::runtime_error("expected directly readable GGUF weights, got " +
                               name);
    result.push_back(name);
  }
  return result;
}

// Cards may bind the same model to several presets (e.g. text, vision,
// different drafts). Resolve a bare package only for a single target file set.
inline std::vector<std::string> Select(const json::Value& card,
                                       const std::string& preset) {
  if (card.member_double("schema_version") != 1)
    throw std::runtime_error("expected Loom model.json schema_version 1");
  const auto& services = Object(card, "services");
  const auto& variants = Object(card, "variants");
  if (!preset.empty()) {
    const auto& selected = Object(Object(card, "presets"), preset);
    const auto name = selected.member_str("service");
    if (Object(services, name).member_str("kind") != "text")
      throw std::runtime_error("preset does not select a text service");
    const auto& variant = Object(variants, selected.member_str("variant"));
    if (variant.contains("partitions"))
      throw std::runtime_error("partitioned Loom variants are unsupported");
    return Targets(Object(Object(variant, "services"), name));
  }
  std::vector<std::string> chosen;
  for (const auto& [id, variant] : variants.members()) {
    if (variant.contains("partitions"))
      throw std::runtime_error(
          "partitioned Loom variants require another loader");
    for (const auto& [name, binding] : Object(variant, "services").members()) {
      if (Object(services, name).member_str("kind") != "text")
        continue;
      const auto paths = Targets(binding);
      if (!chosen.empty() && chosen != paths)
        throw std::runtime_error(
            "multiple text targets, select one with #PRESET");
      chosen = paths;
    }
  }
  if (chosen.empty())
    throw std::runtime_error("no text target in this card");
  return chosen;
}

struct Package {
  std::vector<std::filesystem::path> target;
  std::vector<std::filesystem::path> companions;
};

inline bool CompanionFileName(const json::Value& file, std::string& out) {
  const auto name = file.is_string() ? file.str() : file.member_str("path");
  if (name.empty() || name.find_first_of("\\\r\n") != std::string::npos ||
      name.find('\0') != std::string::npos ||
      name.find(':') != std::string::npos)
    return false;
  const std::filesystem::path path(name);
  if (path.is_absolute() ||
      std::find(path.begin(), path.end(), "..") != path.end())
    return false;
  if (file.contains("transform") || file.contains("data") ||
      (file.contains("format") ? file.member_str("format") != "gguf"
                               : path.extension() != ".gguf"))
    return false;
  out = name;
  return true;
}

inline Package ResolvePackage(std::string_view spec) {
  namespace fs = std::filesystem;
  if (!spec.starts_with(kPrefix))
    throw std::runtime_error("invalid prefix");
  spec.remove_prefix(kPrefix.size());
  const auto hash = spec.find('#');
  std::string preset;
  if (hash != std::string_view::npos) {
    preset = spec.substr(hash + 1);
    spec = spec.substr(0, hash);
    if (preset.empty())
      throw std::runtime_error("empty preset");
  }
  if (spec.empty() || spec.find('\0') != spec.npos)
    throw std::runtime_error(
        "expected a local package directory or model.json");
  fs::path card(spec);
  if (fs::is_directory(card))
    card /= "model.json";
  if (card.filename() != "model.json" || !fs::is_regular_file(card) ||
      fs::is_symlink(card))
    throw std::runtime_error("expected a regular local model.json");
  constexpr std::size_t kMaxCardBytes = 8U << 20;
  const auto size = fs::file_size(card);
  if (!size || size > kMaxCardBytes)
    throw std::runtime_error("expected nonempty model.json up to 8 MiB");
  std::string data(static_cast<std::size_t>(size), '\0');
  std::ifstream input(card, std::ios::binary);
  if (!input.read(data.data(), static_cast<std::streamsize>(size)) ||
      input.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("failed to read a stable model.json");
  const auto card_json = json::parse(data);
  const auto names = Select(card_json, preset);
  const json::Value* chosen_params = nullptr;
  const json::Value* preset_binding = nullptr;
  if (!preset.empty()) {
    const auto& services = Object(card_json, "services");
    const auto& variants = Object(card_json, "variants");
    const auto& selected = Object(Object(card_json, "presets"), preset);
    const auto svc = selected.member_str("service");
    const auto& variant = Object(variants, selected.member_str("variant"));
    if (variant.contains("partitions"))
      throw std::runtime_error("partitioned Loom variants are unsupported");
    const auto& binding = Object(Object(variant, "services"), svc);
    if (Object(services, svc).member_str("kind") != "text")
      throw std::runtime_error("preset does not select a text service");
    preset_binding = &binding;
    chosen_params = &Object(binding, "parameters");
  } else {
    const auto& services = Object(card_json, "services");
    const auto& variants = Object(card_json, "variants");
    for (const auto& [id, variant] : variants.members()) {
      if (variant.contains("partitions"))
        throw std::runtime_error(
            "partitioned Loom variants require another loader");
      for (const auto& [svc, binding] : Object(variant, "services").members()) {
        if (Object(services, svc).member_str("kind") != "text")
          continue;
        if (Targets(binding) == names) {
          chosen_params = &Object(binding, "parameters");
          break;
        }
      }
      if (chosen_params != nullptr)
        break;
    }
  }
  const auto root = fs::canonical(card).parent_path();
  Package package;
  std::set<fs::path> seen;
  for (const auto& name : names) {
    const auto path = fs::canonical(root / name);
    const auto relative = path.lexically_relative(root);
    if (relative.empty() || *relative.begin() == ".." ||
        !fs::is_regular_file(path))
      throw std::runtime_error("expected a regular file inside the package: " +
                               name);
    if (!seen.insert(path).second)
      throw std::runtime_error("duplicate target file: " + name);
    package.target.push_back(path);
  }
  if (chosen_params != nullptr) {
    for (const auto& [param, obj] : chosen_params->members()) {
      if (param == "model" || !obj.is_object())
        continue;
      const auto* files = obj.find("files");
      if (files == nullptr || !files->is_array() || files->size() != 1)
        continue;
      std::string one;
      if (!CompanionFileName(files->items().front(), one))
        continue;
      try {
        const auto path = fs::canonical(root / one);
        const auto relative = path.lexically_relative(root);
        if (relative.empty() || *relative.begin() == ".." ||
            !fs::is_regular_file(path))
          continue;
        if (seen.contains(path))
          continue;
        seen.insert(path);
        package.companions.push_back(path);
      } catch (const std::exception&) {
        continue;
      }
    }
  }
  (void)preset_binding;
  return package;
}

inline std::vector<std::filesystem::path> Resolve(std::string_view spec) {
  namespace fs = std::filesystem;
  if (!spec.starts_with(kPrefix))
    throw std::runtime_error("invalid prefix");
  spec.remove_prefix(kPrefix.size());
  const auto hash = spec.find('#');
  std::string preset;
  if (hash != std::string_view::npos) {
    preset = spec.substr(hash + 1);
    spec = spec.substr(0, hash);
    if (preset.empty())
      throw std::runtime_error("empty preset");
  }
  if (spec.empty() || spec.find('\0') != spec.npos)
    throw std::runtime_error(
        "expected a local package directory or model.json");
  fs::path card(spec);
  if (fs::is_directory(card))
    card /= "model.json";
  if (card.filename() != "model.json" || !fs::is_regular_file(card) ||
      fs::is_symlink(card))
    throw std::runtime_error("expected a regular local model.json");
  constexpr std::size_t kMaxCardBytes = 8U << 20;
  const auto size = fs::file_size(card);
  if (!size || size > kMaxCardBytes)
    throw std::runtime_error("expected nonempty model.json up to 8 MiB");
  std::string data(static_cast<std::size_t>(size), '\0');
  std::ifstream input(card, std::ios::binary);
  if (!input.read(data.data(), static_cast<std::streamsize>(size)) ||
      input.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("failed to read a stable model.json");
  const auto names = Select(json::parse(data), preset);
  const auto root = fs::canonical(card).parent_path();
  std::vector<fs::path> paths;
  std::set<fs::path> seen;
  for (const auto& name : names) {
    const auto path = fs::canonical(root / name);
    const auto relative = path.lexically_relative(root);
    if (relative.empty() || *relative.begin() == ".." ||
        !fs::is_regular_file(path))
      throw std::runtime_error("expected a regular file inside the package: " +
                               name);
    if (!seen.insert(path).second)
      throw std::runtime_error("duplicate target file: " + name);
    paths.push_back(path);
  }
  return paths;
}

}  // namespace superroc::core::loom_gguf
