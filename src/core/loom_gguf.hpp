#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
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

// Prints stranger-chosen text to a screen. Every byte outside plain printable
// writing comes out as \xNN, so no escape order reaches the screen.
inline std::string EscapeForTerminal(std::string_view text) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(text.size());
  for (const unsigned char c : text) {
    if (c >= 0x20 && c <= 0x7e) {
      out.push_back(static_cast<char>(c));
      continue;
    }
    out.push_back('\\');
    out.push_back('x');
    out.push_back(kHex[c >> 4]);
    out.push_back(kHex[c & 0x0f]);
  }
  return out;
}

// A fetched folder keeps a record of every file's size. When the record is
// there, each file about to open must still be that size; a file changed
// afterwards stops here with a plain message instead of loading.
inline void CheckFetchedSizes(
    const std::filesystem::path& root,
    const std::vector<std::pair<std::string, std::filesystem::path>>& files) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_regular_file(root / "superroc-fetch.json", ec) || ec)
    return;
  const auto bytes = fs::file_size(root / "superroc-fetch.json", ec);
  if (ec || bytes == 0 || bytes > (1U << 20))
    return;
  std::string data(static_cast<std::size_t>(bytes), '\0');
  std::ifstream input(root / "superroc-fetch.json", std::ios::binary);
  if (!input.read(data.data(), static_cast<std::streamsize>(bytes)))
    return;
  std::map<std::string, std::uint64_t> recorded;
  try {
    const json::Value record = json::parse(data);
    const auto* list = record.find("files");
    if (list == nullptr || !list->is_array())
      return;
    for (const auto& file : list->items()) {
      if (!file.is_object())
        continue;
      const std::string path = file.member_str("path");
      const double size = file.member_double("size", -1.0);
      if (path.empty() || !std::isfinite(size) || size < 0.0 ||
          std::floor(size) != size || size >= std::ldexp(1.0, 64))
        continue;
      recorded.emplace(path, static_cast<std::uint64_t>(size));
    }
  } catch (const std::exception&) {
    return;
  }
  for (const auto& [name, path] : files) {
    const auto want = recorded.find(name);
    if (want == recorded.end())
      continue;
    const auto got = fs::file_size(path, ec);
    if (ec)
      continue;  // the open below reports a missing file in its own words
    if (got != want->second)
      throw std::runtime_error("file '" + EscapeForTerminal(name) +
                               "' changed after the fetch: expected " +
                               std::to_string(want->second) + " bytes, found " +
                               std::to_string(got));
  }
}

inline const json::Value& Object(const json::Value& node,
                                 const std::string& key) {
  const auto* member = node.find(key);
  if (!member || !member->is_object())
    throw std::runtime_error("missing or invalid object '" + key + "'");
  return *member;
}

inline void CheckParameterName(const json::Value& file, std::string& name) {
  name = file.is_string() ? file.str() : file.member_str("path");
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
}

// A card may list an MTP drafter after the model in parameters.model.files
// (e.g. `model.gguf` then `mtp-model-Q8_0.gguf`). The first files are the
// target, in declared order; a trailing `mtp-*.gguf` that is not a shard of
// the same split set is its companion, not a second target.
inline bool SplitShardName(std::string_view name, std::string_view& prefix,
                           std::string_view& total) {
  if (!name.ends_with(".gguf"))
    return false;
  const auto stem = name.substr(0, name.size() - 5);
  const auto of = stem.rfind("-of-");
  if (of == std::string_view::npos)
    return false;
  const auto digits = stem.substr(of + 4);
  if (digits.empty() ||
      std::string_view("0123456789").find_first_not_of(digits) !=
          std::string_view::npos)
    return false;
  const auto dash = stem.rfind('-', of - 1);
  if (dash == std::string_view::npos || dash + 1 == of)
    return false;
  const auto index = stem.substr(dash + 1, of - dash - 1);
  if (index.empty() ||
      std::string_view("0123456789").find_first_not_of(index) !=
          std::string_view::npos)
    return false;
  prefix = stem.substr(0, dash);
  total = digits;
  return true;
}

inline bool IsMtpSidecarName(std::string_view name) {
  const auto slash = name.find_last_of('/');
  const auto base =
      slash == std::string_view::npos ? name : name.substr(slash + 1);
  return base.starts_with("mtp-") && base.ends_with(".gguf");
}

inline std::string_view BaseName(std::string_view name) {
  const auto slash = name.find_last_of('/');
  return slash == std::string_view::npos ? name : name.substr(slash + 1);
}

// The declared model files split into target files and MTP sidecars. A
// trailing mtp-*.gguf is a sidecar unless it is a shard of the same split set
// as the first declared target.
struct ModelFiles {
  std::vector<std::string> targets;
  std::vector<std::string> sidecars;
};

inline ModelFiles SplitModelFiles(const json::Value& service) {
  const auto& model = Object(Object(service, "parameters"), "model");
  const auto* files = model.find("files");
  if (!files || !files->is_array() || !files->size() || files->size() > 65535)
    throw std::runtime_error("expected 1..65535 ordered model files");
  std::vector<std::string> names;
  names.reserve(files->size());
  for (const auto& file : files->items()) {
    std::string name;
    CheckParameterName(file, name);
    names.push_back(std::move(name));
  }
  ModelFiles out;
  std::size_t end = names.size();
  if (names.size() >= 2 && IsMtpSidecarName(names.back())) {
    std::string_view first_prefix;
    std::string_view first_total;
    std::string_view last_prefix;
    std::string_view last_total;
    const bool same_split =
        SplitShardName(BaseName(names.front()), first_prefix, first_total) &&
        SplitShardName(BaseName(names.back()), last_prefix, last_total) &&
        first_prefix == last_prefix && first_total == last_total;
    if (!same_split) {
      --end;
      out.sidecars.push_back(names.back());
    }
  }
  out.targets.assign(names.begin(),
                     names.begin() + static_cast<std::ptrdiff_t>(end));
  return out;
}

inline std::vector<std::string> Targets(const json::Value& service) {
  return SplitModelFiles(service).targets;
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
  // Declared MTP sidecars from parameters.model.files: a real drafter of the
  // target even when its metadata is too thin for the directory scan to
  // recognise it.
  std::vector<std::filesystem::path> mtp;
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
  std::vector<std::string> sidecars;
  if (preset_binding != nullptr) {
    sidecars = SplitModelFiles(*preset_binding).sidecars;
  } else {
    const auto& services = Object(card_json, "services");
    const auto& variants = Object(card_json, "variants");
    for (const auto& [id, variant] : variants.members()) {
      if (variant.contains("partitions"))
        continue;
      for (const auto& [svc, binding] : Object(variant, "services").members()) {
        if (Object(services, svc).member_str("kind") != "text")
          continue;
        if (Targets(binding) == names) {
          sidecars = SplitModelFiles(binding).sidecars;
          break;
        }
      }
      if (!sidecars.empty())
        break;
    }
  }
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
  for (const auto& name : sidecars) {
    const auto path = fs::canonical(root / name);
    const auto relative = path.lexically_relative(root);
    if (relative.empty() || *relative.begin() == ".." ||
        !fs::is_regular_file(path))
      throw std::runtime_error(
          "expected a regular MTP sidecar inside the "
          "package: " +
          name);
    if (!seen.insert(path).second)
      throw std::runtime_error("duplicate target file: " + name);
    package.mtp.push_back(path);
  }
  std::vector<std::pair<std::string, fs::path>> companion_names;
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
        companion_names.emplace_back(one, path);
      } catch (const std::exception&) {
        continue;
      }
    }
  }
  (void)preset_binding;
  // A folder the fetcher wrote carries what each file weighed then. Files
  // changed since then stop here instead of opening with new contents.
  {
    std::vector<std::pair<std::string, fs::path>> check;
    for (const auto& name : names)
      check.emplace_back(name, root / name);
    for (const auto& name : sidecars)
      check.emplace_back(name, root / name);
    check.insert(check.end(), companion_names.begin(), companion_names.end());
    CheckFetchedSizes(root, check);
  }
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
  // Same guard as the package above: a fetched folder whose files changed
  // afterwards stops here with a plain message.
  {
    std::vector<std::pair<std::string, fs::path>> check;
    for (const auto& name : names)
      check.emplace_back(name, root / name);
    CheckFetchedSizes(root, check);
  }
  return paths;
}

}  // namespace superroc::core::loom_gguf
