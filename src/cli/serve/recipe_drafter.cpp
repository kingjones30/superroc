#include "src/cli/serve/recipe_drafter.hpp"

#include <algorithm>
#include <string_view>

namespace superroc::cli {
namespace {

namespace fs = std::filesystem;

bool Letter(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
}

// One name of a page or a file: no folder, no "..", nothing hidden.
bool PlainName(std::string_view name) {
  return !name.empty() && name.size() <= 200 && name.front() != '.' &&
         name.find("..") == std::string_view::npos &&
         std::ranges::all_of(name, Letter);
}

bool Sum(std::string_view text) {
  return text.size() == 64 && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

// The sum in the name of the file a link of a Hugging Face cache leads to;
// empty for a file that is not in such a cache.
std::string SumInName(const fs::path& path) {
  std::error_code error;
  const fs::path real = fs::canonical(path, error);
  const std::string name = real.filename().string();
  return !error && real.parent_path().filename() == "blobs" && Sum(name) ? name
                                                                         : "";
}

bool Is(const fs::path& path, const RecipeDrafter& drafter) {
  std::error_code error;
  if (!fs::is_regular_file(path, error) || error)
    return false;
  const std::string sum = SumInName(path);
  return sum.empty() || sum == drafter.sha256;
}

}  // namespace

std::string DraftModeIn(const std::vector<std::string>& args) {
  constexpr std::string_view kOption = "--speculative";
  std::string mode;
  std::string before;
  for (const std::string& arg : args) {
    if (before == kOption)
      mode = arg;
    else if (arg.starts_with(std::string(kOption) + "="))
      mode = arg.substr(kOption.size() + 1);
    before = arg;
  }
  return mode;
}

std::string RecipeDraftMode(const json::Value& recipe) {
  const json::Value* const args = recipe.find("args");
  if (args == nullptr || !args->is_array())
    return "";
  std::vector<std::string> words;
  for (const json::Value& arg : args->items())
    words.push_back(arg.is_string() ? arg.str() : "");
  return DraftModeIn(words);
}

std::string DrafterOptionFor(const std::string& mode) {
  if (mode == "dflash2")
    return "--dflash-model";
  if (mode == "dspark")
    return "--dspark-model";
  if (mode == "mtp")
    return "--mtp-model";
  return "";
}

bool ModeNeedsDrafterFile(const std::string& mode) {
  // DFlash2 and DSpark draft with a file of their own: the server refuses to
  // start without it. MTP drafts with a block inside the model file, so it
  // needs no file beside it.
  return mode == "dflash2" || mode == "dspark";
}

bool DraftingSwitchedOff(std::span<const char* const> args) {
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--speculative" && i + 1 < args.size() &&
        std::string_view(args[i + 1]) == "off") {
      return true;
    }
    if (arg.starts_with("--speculative=") &&
        arg.substr(std::string_view("--speculative=").size()) == "off") {
      return true;
    }
  }
  return false;
}

std::string UnusedDrafterNote(std::string_view mode,
                              std::string_view dflash_model,
                              std::string_view dspark_model,
                              std::string_view mtp_model) {
  // An explicit "off" switched drafting off on purpose: never a warning.
  // Unknown modes are left to the backend check, which refuses them.
  if (mode == "off")
    return "";
  const bool known = mode.empty() || mode == "dflash2" || mode == "dspark" ||
                     mode == "mtp" || mode == "dflash2+mtp" ||
                     mode == "dflash2+dspark";
  if (!known)
    return "";
  const auto uses_dflash =
      mode == "dflash2" || mode == "dflash2+mtp" || mode == "dflash2+dspark";
  const auto uses_dspark = mode == "dspark" || mode == "dflash2+dspark";
  const auto uses_mtp = mode == "mtp" || mode == "dflash2+mtp";
  const bool has_dflash = !dflash_model.empty();
  const bool has_dspark = !dspark_model.empty();
  const bool has_mtp = !mtp_model.empty();
  std::vector<std::string> unused;
  if (has_dflash && !uses_dflash)
    unused.push_back("--dflash-model");
  if (has_dspark && !uses_dspark)
    unused.push_back("--dspark-model");
  if (has_mtp && !uses_mtp)
    unused.push_back("--mtp-model");
  if (unused.empty())
    return "";
  // The mode that would read every given file, when a single one does.
  std::string want;
  const int count =
      (has_dflash ? 1 : 0) + (has_dspark ? 1 : 0) + (has_mtp ? 1 : 0);
  if (count == 1) {
    want = has_dflash ? "dflash2" : (has_dspark ? "dspark" : "mtp");
  } else if (has_dflash && has_mtp && !has_dspark) {
    want = "dflash2+mtp";
  } else if (has_dflash && has_dspark && !has_mtp) {
    want = "dflash2+dspark";
  }
  if (want.empty()) {
    // No single mode reads this mix (dspark+mtp, or all three): name the
    // mode of each unused file.
    std::vector<std::string> modes;
    for (const std::string& flag : unused) {
      modes.push_back(flag == "--dflash-model"   ? "dflash2"
                      : flag == "--dspark-model" ? "dspark"
                                                 : "mtp");
    }
    want = modes[0];
    for (std::size_t i = 1; i < modes.size(); ++i) {
      want += (i + 1 == modes.size()) ? " or " : ", ";
      want += modes[i];
    }
  }
  std::string flags = unused[0];
  for (std::size_t i = 1; i < unused.size(); ++i) {
    flags += (i + 1 == unused.size()) ? " and " : ", ";
    flags += unused[i];
  }
  return "Note: " + flags + (unused.size() == 1 ? " is" : " are") +
         " given but not used: add --speculative " + want;
}

std::optional<RecipeDrafter> DrafterOfRecipe(const json::Value& recipe,
                                             std::string* error) {
  const auto wrong = [&](const std::string& what) {
    if (error != nullptr)
      *error = "notes.drafter " + what;
    return std::nullopt;
  };
  const json::Value* const notes = recipe.find("notes");
  if (notes == nullptr || !notes->is_object())
    return std::nullopt;
  const json::Value* const field = notes->find("drafter");
  if (field == nullptr)
    return std::nullopt;
  if (!field->is_object())
    return wrong("must be an object with page, file and sha256");
  for (const auto& [key, value] : field->members())
    if (key != "page" && key != "file" && key != "sha256")
      return wrong("has the unknown key '" + key + "'");

  RecipeDrafter drafter;
  drafter.page = field->member_str("page");
  drafter.file = field->member_str("file");
  drafter.sha256 = field->member_str("sha256");
  const auto slash = drafter.page.find('/');
  if (slash == std::string::npos ||
      !PlainName(std::string_view(drafter.page).substr(0, slash)) ||
      !PlainName(std::string_view(drafter.page).substr(slash + 1)))
    return wrong("needs page as OWNER/PAGE on huggingface.co");
  if (!PlainName(drafter.file) || !drafter.file.ends_with(".gguf"))
    return wrong("needs file as the plain name of a .gguf file");
  if (!Sum(drafter.sha256))
    return wrong("needs sha256 as 64 hex digits in lower case");

  drafter.mode = RecipeDraftMode(recipe);
  drafter.option = DrafterOptionFor(drafter.mode);
  if (drafter.option.empty())
    return wrong(
        "needs --speculative dflash2, dspark or mtp in the recipe's args");
  if (const json::Value* const files = recipe.find("file_args");
      files != nullptr && files->is_object() &&
      files->find(drafter.option) != nullptr)
    return wrong("and file_args both name " + drafter.option);
  return drafter;
}

fs::path FindDrafter(const fs::path& recipe_folder,
                     const RecipeDrafter& drafter,
                     const std::vector<fs::path>& caches) {
  if (const fs::path beside = recipe_folder / drafter.file; Is(beside, drafter))
    return beside;
  std::string folder = "models--" + drafter.page;
  folder.replace(folder.find('/'), 1, "--");
  for (const fs::path& cache : caches) {
    std::error_code error;
    for (fs::directory_iterator one(cache / folder / "snapshots", error), end;
         !error && one != end; one.increment(error)) {
      if (const fs::path there = one->path() / drafter.file; Is(there, drafter))
        return there;
    }
  }
  return {};
}

std::vector<fs::path> HubCaches(
    const fs::path& recipe_folder,
    const std::function<std::string(const std::string&)>& variable) {
  std::vector<fs::path> caches;
  std::error_code error;
  const fs::path here = fs::weakly_canonical(
      recipe_folder.empty() ? fs::path(".") : recipe_folder, error);
  if (const fs::path page = here.parent_path().parent_path();
      here.parent_path().filename() == "snapshots" &&
      page.filename().string().starts_with("models--"))
    caches.push_back(page.parent_path());
  if (const fs::path cache = variable("HF_HUB_CACHE"); !cache.empty())
    caches.push_back(cache);
  else if (const fs::path home = variable("HF_HOME"); !home.empty())
    caches.push_back(home / "hub");
  else if (const fs::path usual = variable("XDG_CACHE_HOME"); !usual.empty())
    caches.push_back(usual / "huggingface" / "hub");
  else if (const fs::path person = variable("HOME"); !person.empty())
    caches.push_back(person / ".cache" / "huggingface" / "hub");
  return caches;
}

}  // namespace superroc::cli
