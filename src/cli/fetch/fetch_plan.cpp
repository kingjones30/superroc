#include "src/cli/fetch/fetch_plan.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/loom_gguf.hpp"

namespace superroc::cli::fetch {
namespace {

namespace fs = std::filesystem;

std::string Short(const std::string& revision) {
  return revision.size() > 12 ? revision.substr(0, 12) : revision;
}

std::string FoldCase(std::string_view text) {
  std::string out(text);
  std::ranges::transform(out, out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

const json::Value& Object(const json::Value& node, const std::string& key) {
  const auto* member = node.find(key);
  if (!member || !member->is_object())
    throw std::runtime_error("missing or invalid object '" + key + "'");
  return *member;
}

struct Declared {
  std::string path;
  std::string role;
  const json::Value* file{nullptr};
};

std::vector<Declared> DeclaredFiles(const json::Value& binding) {
  std::vector<Declared> out;
  // The model's own files keep their card entries, so each keeps its origin.
  // SplitModelFiles orders them: the targets first, then a trailing MTP
  // sidecar.
  const auto& params = Object(binding, "parameters");
  const auto& model = Object(params, "model");
  const auto* model_files = model.find("files");
  if (model_files == nullptr || !model_files->is_array())
    throw std::runtime_error("expected the model's files");
  const auto& entries = model_files->items();
  const auto split = core::loom_gguf::SplitModelFiles(binding);
  for (std::size_t i = 0; i < split.targets.size() && i < entries.size(); ++i)
    out.push_back({split.targets[i], "model", &entries[i]});
  if (!split.sidecars.empty() && !entries.empty())
    out.push_back({split.sidecars.front(), "mtp", &entries.back()});
  // The single-file companions the package resolver loads: a drafter or a
  // vision tower. Anything else stays out of the download.
  for (const auto& [param, obj] : params.members()) {
    if (param == "model" || !obj.is_object())
      continue;
    const auto* files = obj.find("files");
    if (files == nullptr || !files->is_array() || files->size() != 1)
      continue;
    std::string name;
    if (!core::loom_gguf::CompanionFileName(files->items().front(), name))
      continue;
    out.push_back({std::move(name), param, &files->items().front()});
  }
  return out;
}

struct TextPreset {
  std::string name;
  const json::Value* binding{nullptr};
  std::vector<std::string> targets;
};

struct Chosen {
  std::string name;
  const json::Value* binding{nullptr};
};

// The binding a preset selects, checked to be a text service without
// partitions, exactly as the loom-gguf adapter reads it.
const json::Value* TextBinding(const json::Value& card,
                               const json::Value& services,
                               const json::Value& variants,
                               const std::string& preset, std::string* err) {
  const auto& selected = Object(Object(card, "presets"), preset);
  const std::string service = selected.member_str("service");
  if (!selected.contains("service") || !selected.contains("variant")) {
    *err = "preset '" + preset + "' names no service and variant";
    return nullptr;
  }
  if (!services.contains(service) ||
      Object(services, service).member_str("kind") != "text") {
    *err = "preset '" + preset + "' does not select a text service";
    return nullptr;
  }
  if (!variants.contains(selected.member_str("variant"))) {
    *err = "preset '" + preset + "' names an unknown variant";
    return nullptr;
  }
  const auto& variant = Object(variants, selected.member_str("variant"));
  if (variant.contains("partitions")) {
    *err = "partitioned Loom variants are unsupported";
    return nullptr;
  }
  const auto* binding = variant.find("services");
  if (binding == nullptr || !binding->is_object() ||
      !binding->contains(service)) {
    *err = "preset '" + preset + "' names no binding for its service";
    return nullptr;
  }
  return binding->find(service);
}

bool ResolveDeclared(const Declared& declared, const json::Value& card,
                     const PageSpec& spec, const std::string& commit,
                     RemoteFile* out, std::string* err) {
  std::string origin;
  if (declared.file != nullptr)
    origin = declared.file->member_str("origin");
  std::string repository = spec.id();
  std::string revision = commit;
  std::string repo_path = declared.path;
  if (!origin.empty()) {
    if (origin[0] != '@') {
      *err = "origin '" + origin + "' must be @KEY/FILE";
      return false;
    }
    const auto slash = origin.find('/');
    const std::string alias = origin.substr(
        1, slash == std::string::npos ? std::string::npos : slash - 1);
    const auto* origins = card.find("origins");
    const auto* entry =
        origins != nullptr && origins->is_object() && !alias.empty()
            ? origins->find(alias)
            : nullptr;
    if (entry == nullptr || !entry->is_object()) {
      *err = "origin key '" + alias + "' is not in the card";
      return false;
    }
    if (entry->member_str("kind") != "hf") {
      *err = "origin '" + alias + "' is not a huggingface origin";
      return false;
    }
    repository = entry->member_str("repository");
    revision = entry->member_str("revision");
    if (!ValidRepository(repository)) {
      *err = "origin '" + alias + "' names no OWNER/NAME repository";
      return false;
    }
    if (!ValidRevision(revision)) {
      *err = "origin '" + alias + "' names no usable revision";
      return false;
    }
    if (slash != std::string::npos && slash + 1 < origin.size())
      repo_path = origin.substr(slash + 1);
  }
  if (!SafeRelativePath(repo_path, err))
    return false;
  out->package_path = declared.path;
  out->role = declared.role;
  out->repository = std::move(repository);
  out->revision = std::move(revision);
  out->repo_path = std::move(repo_path);
  return true;
}

}  // namespace

bool ValidName(std::string_view name) {
  if (name.empty() || name.size() > 255 || name == "." || name == "..")
    return false;
  return std::ranges::all_of(name, [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '.' ||
           c == '_' || c == '-';
  });
}

bool ValidRevision(std::string_view revision) {
  if (revision.empty() || revision.size() > 128)
    return false;
  return ValidName(revision);
}

bool ValidRepository(std::string_view repository) {
  const auto slash = repository.find('/');
  if (slash == std::string_view::npos)
    return false;
  if (repository.find('/', slash + 1) != std::string_view::npos)
    return false;
  return ValidName(repository.substr(0, slash)) &&
         ValidName(repository.substr(slash + 1));
}

bool SafeRelativePath(std::string_view path, std::string* err) {
  const auto fail = [&](std::string_view why) {
    if (err != nullptr)
      *err =
          "unsafe file path '" + std::string(path) + "': " + std::string(why);
    return false;
  };
  if (path.empty() || path.size() > 4096)
    return fail("empty or too long");
  if (path.front() == '/')
    return fail("absolute path");
  // Checked byte by byte: a NUL inside the pattern would cut a short
  // character search off before the carriage return and the newline.
  for (const char c : path) {
    if (c == '\\' || c == ':' || c == '\0' || c == '\r' || c == '\n')
      return fail("forbidden character");
  }
  std::size_t begin = 0;
  while (begin <= path.size()) {
    const auto slash = path.find('/', begin);
    const auto end = slash == std::string_view::npos ? path.size() : slash;
    const auto part = path.substr(begin, end - begin);
    if (part.empty())
      return fail("empty path segment");
    if (part.size() > 255)
      return fail("name too long");
    if (part == "." || part == "..")
      return fail("parent or current directory segment");
    if (slash == std::string_view::npos)
      break;
    begin = slash + 1;
  }
  return true;
}

std::filesystem::path ModelsRoot() {
  if (const char* dir = std::getenv("SUPERROC_MODEL_DIR");
      dir != nullptr && dir[0] != '\0')
    return fs::path(dir);
  const char* home = std::getenv("HOME");
  return fs::path(home != nullptr && home[0] != '\0' ? home : ".") /
         ".local/share/superroc/models";
}

std::filesystem::path PageDir(const PageSpec& spec) {
  return ModelsRoot() / "loom" / (spec.owner + "--" + spec.page);
}

bool ParsePageSpec(std::string_view spec, bool allow_revision, PageSpec* out,
                   std::string* err) {
  const auto fail = [&](std::string_view why) {
    if (err != nullptr)
      *err = std::string(why);
    return false;
  };
  if (!spec.starts_with(kLoomPrefix))
    return fail("expected loom:OWNER/PAGE");
  std::string rest(spec.substr(kLoomPrefix.size()));
  if (rest.find('#') != std::string::npos)
    return fail("a page spec takes @REVISION, not #PRESET");
  std::string revision;
  const auto at = rest.find('@');
  if (at != std::string::npos) {
    if (!allow_revision)
      return fail("a model spec takes #PRESET, not @REVISION");
    revision = rest.substr(at + 1);
    rest.resize(at);
    if (!ValidRevision(revision))
      return fail("invalid revision after '@'");
  }
  if (rest.find('@') != std::string::npos)
    return fail("more than one '@' in the page spec");
  const auto slash = rest.find('/');
  if (slash == std::string::npos ||
      rest.find('/', slash + 1) != std::string::npos)
    return fail("expected loom:OWNER/PAGE");
  out->owner = rest.substr(0, slash);
  out->page = rest.substr(slash + 1);
  if (!ValidName(out->owner) || !ValidName(out->page))
    return fail("owner and page must use letters, digits, '.', '_' or '-'");
  out->revision = std::move(revision);
  out->has_revision = at != std::string::npos;
  out->preset.clear();
  out->has_preset = false;
  return true;
}

bool ParseModelSpec(std::string_view spec, PageSpec* out, std::string* err) {
  std::string base(spec);
  std::string preset;
  const auto hash = base.find('#');
  if (hash != std::string::npos) {
    preset = base.substr(hash + 1);
    base.resize(hash);
    if (preset.empty()) {
      if (err != nullptr)
        *err = "empty preset after '#'";
      return false;
    }
    if (!ValidName(preset)) {
      if (err != nullptr)
        *err = "preset names use letters, digits, '.', '_' or '-'";
      return false;
    }
  }
  if (!ParsePageSpec(base, /*allow_revision=*/false, out, err))
    return false;
  out->preset = std::move(preset);
  out->has_preset = hash != std::string::npos;
  return true;
}

std::string PageSpec::fetch_command() const {
  std::string command = "superroc fetch loom:" + id();
  if (has_revision)
    command += "@" + revision;
  if (has_preset)
    command += " --preset " + preset;
  return command;
}

std::string FetchCommandFor(const PageSpec& spec) {
  return spec.fetch_command();
}

std::string ReadFetchedPreset(const std::filesystem::path& dir) {
  std::ifstream input(dir / "superroc-fetch.json", std::ios::binary);
  if (!input)
    return {};
  std::string data((std::istreambuf_iterator<char>(input)),
                   std::istreambuf_iterator<char>());
  if (data.empty() || data.size() > (1U << 20))
    return {};
  try {
    const json::Value record = json::parse(data);
    return record.member_str("preset");
  } catch (const std::exception&) {
    return {};
  }
}

PlanError PlanFromCard(const json::Value& card, const PageSpec& spec,
                       const std::string& commit, const PlanInputs& inputs,
                       Plan* plan, std::string* err) {
  const auto invalid = [&](const std::string& why) {
    if (err != nullptr)
      *err = why;
    return PlanError::kInvalid;
  };
  try {
    if (card.member_double("schema_version") != 1)
      return invalid("expected Loom model.json schema_version 1");
    const auto& services = Object(card, "services");
    const auto& variants = Object(card, "variants");
    const auto* presets = card.find("presets");
    if (presets == nullptr || !presets->is_object())
      return invalid("the card has no presets");

    // Text presets, grouped by the target list the engine would read.
    // A named preset needs no scan of the others, so a card with very many
    // presets stays quick to check.
    std::vector<TextPreset> text;
    if (!spec.has_preset) {
      for (const auto& [name, preset] : presets->members()) {
        const std::string service = preset.member_str("service");
        const auto* kind = services.find(service);
        if (kind == nullptr || !kind->is_object() ||
            kind->member_str("kind") != "text")
          continue;
        std::string binding_err;
        const json::Value* binding =
            TextBinding(card, services, variants, name, &binding_err);
        if (binding == nullptr)
          continue;  // unusable preset: not a candidate, refused when chosen
        text.push_back({name, binding, core::loom_gguf::Targets(*binding)});
      }
    }

    Chosen chosen;
    if (spec.has_preset) {
      std::string binding_err;
      chosen.name = spec.preset;
      chosen.binding =
          TextBinding(card, services, variants, spec.preset, &binding_err);
      if (chosen.binding == nullptr)
        return invalid(binding_err);
    } else {
      if (text.empty())
        return invalid("no text preset in this card");
      // Counted through an ordered map, not a search of the list so far, so
      // the check stays quick when a card holds very many presets.
      std::map<std::vector<std::string>, std::size_t> groups;
      for (const auto& preset : text)
        ++groups[preset.targets];
      if (groups.size() > 1) {
        if (err != nullptr) {
          *err =
              "the card has several text targets; choose one with "
              "--preset NAME. Text presets:";
          for (const auto& preset : text)
            *err += " " + preset.name;
        }
        return PlanError::kPresetNeeded;
      }
      const TextPreset* pick = &text.front();
      for (const auto& preset : text) {
        if (preset.name == "chat") {
          pick = &preset;
          break;
        }
      }
      chosen.name = pick->name;
      chosen.binding = pick->binding;
    }

    // The page's own files. model.json is the card that was just read;
    // tokenizer.json only when the page ships one.
    Plan result;
    result.page = spec.id();
    result.commit = commit;
    result.preset = chosen.name;
    const auto card_entry = inputs.page_tree != nullptr
                                ? inputs.page_tree->find("model.json")
                                : Tree::const_iterator{};
    RemoteFile card_file{"model.json", "card", spec.id(), commit,
                         "model.json", 0,      {}};
    if (inputs.page_tree != nullptr && card_entry != inputs.page_tree->end()) {
      card_file.size = card_entry->second.size;
      card_file.sha256 = card_entry->second.sha256;
    }
    result.page_files.push_back(std::move(card_file));
    if (inputs.page_tree != nullptr) {
      if (const auto it = inputs.page_tree->find("tokenizer.json");
          it != inputs.page_tree->end()) {
        result.page_files.push_back({"tokenizer.json", "tokenizer", spec.id(),
                                     commit, "tokenizer.json", it->second.size,
                                     it->second.sha256});
      }
    }

    std::set<std::string> seen;
    for (const RemoteFile& file : result.page_files)
      seen.insert(file.package_path);
    // Matched without regard to case as well: on some disks "A.gguf" and
    // "a.gguf" are the same file, and one would land on top of the other.
    std::set<std::string> seen_folded;
    for (const std::string& path : seen)
      seen_folded.insert(FoldCase(path));
    for (const Declared& declared : DeclaredFiles(*chosen.binding)) {
      if (!SafeRelativePath(declared.path, err))
        return PlanError::kInvalid;
      if (!seen.insert(declared.path).second)
        return invalid("duplicate file path '" + declared.path + "'");
      if (!seen_folded.insert(FoldCase(declared.path)).second)
        return invalid("duplicate file path '" + declared.path +
                       "': differs only by case");
      RemoteFile file;
      if (!ResolveDeclared(declared, card, spec, commit, &file, err))
        return PlanError::kInvalid;
      const auto tree_key = file.repository + "@" + file.revision;
      const auto tree_it = inputs.trees.find(tree_key);
      if (tree_it == inputs.trees.end() || tree_it->second == nullptr)
        return invalid("no file list for " + file.repository + "@" +
                       Short(file.revision));
      const auto entry = tree_it->second->find(file.repo_path);
      if (entry == tree_it->second->end())
        return invalid("declared file '" + declared.path + "' is not at " +
                       file.repository + "@" + Short(file.revision) + " as " +
                       file.repo_path);
      file.size = entry->second.size;
      file.sha256 = entry->second.sha256;
      result.weights_total += file.size;
      result.files.push_back(std::move(file));
    }
    result.total = result.weights_total;
    for (const auto& file : result.page_files)
      result.total += file.size;
    *plan = std::move(result);
    return PlanError::kNone;
  } catch (const std::exception& e) {
    return invalid(e.what());
  }
}

ExistingDecision DecideExisting(const LocalFileState& local,
                                std::uint64_t want_size,
                                const std::string& want_sha256) {
  if (local.full_exists && local.full_size == want_size &&
      (want_sha256.empty() || local.full_sha256 == want_sha256))
    return ExistingDecision::kKeep;
  if (local.part_exists && local.part_size > 0 && local.part_size < want_size) {
    // A continued download is only checked when a digest names what the
    // bytes must be; without one the middle starts over instead.
    if (want_sha256.empty())
      return ExistingDecision::kDownload;
    return ExistingDecision::kResume;
  }
  return ExistingDecision::kDownload;
}

bool AcquirePackageLock(const std::filesystem::path& root, PackageLock* lock,
                        std::string* err) {
  const auto fail = [&](const std::string& why) {
    if (err != nullptr)
      *err = why;
    return false;
  };
  if (lock == nullptr)
    return fail("cannot lock the package folder");
  const std::string path = (root / ".fetch.lock").string();
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
  if (fd < 0)
    return fail("cannot lock the package folder " + root.string());
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    ::close(fd);
    return fail("another fetch is already writing " + root.string());
  }
  lock->fd = fd;
  return true;
}

void ReleasePackageLock(PackageLock* lock) {
  if (lock == nullptr || lock->fd < 0)
    return;
  ::close(lock->fd);
  lock->fd = -1;
}

bool AcceptedAnswer(std::string_view answer) {
  const auto begin = answer.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos)
    return false;
  const auto end = answer.find_last_not_of(" \t\r\n");
  std::string word(answer.substr(begin, end - begin + 1));
  std::ranges::transform(word, word.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return word == "y" || word == "yes";
}

}  // namespace superroc::cli::fetch
