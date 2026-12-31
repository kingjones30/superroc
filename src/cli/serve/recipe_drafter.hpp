#ifndef SUPERROC_CLI_SERVE_RECIPE_DRAFTER_HPP_
#define SUPERROC_CLI_SERVE_RECIPE_DRAFTER_HPP_

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "src/core/json.hpp"

// The drafter a recipe names: a small model that drafts for the model of the
// recipe and lies on a page of its own. `serve` finds it beside the recipe or
// in the Hugging Face cache. It is written inside `notes`,
//
//   "notes": {"drafter": {"page": "OWNER/PAGE", "file": "NAME.gguf",
//                         "sha256": "..."}}
//
// because an engine from before this field refuses a new key at the top of a
// recipe and passes over whatever is in `notes`: one recipe serves both.
namespace superroc::cli {

struct RecipeDrafter {
  std::string mode;    // what the recipe gives --speculative
  std::string option;  // the option that takes the file: "--dflash-model"
  std::string page;    // OWNER/PAGE on huggingface.co
  std::string file;    // a plain file name of that page, NAME.gguf
  std::string sha256;  // of that file, 64 hex digits in lower case
};

// The value of --speculative in a recipe's `args`; empty when it has none.
[[nodiscard]] std::string RecipeDraftMode(const json::Value& recipe);

// The value of --speculative among `args`; empty when it has none.
[[nodiscard]] std::string DraftModeIn(const std::vector<std::string>& args);

// The option that takes the file of a drafting mode: "--dflash-model" for
// dflash2, "--dspark-model" for dspark, "--mtp-model" for mtp. Empty for
// every other mode.
[[nodiscard]] std::string DrafterOptionFor(const std::string& mode);

// Whether the drafting of this mode needs a file of its own: the server
// refuses to start without one. The other modes draft with a block inside the
// model file and need nothing beside it.
[[nodiscard]] bool ModeNeedsDrafterFile(const std::string& mode);

// The drafter `recipe` names, or nothing. A field that is there and wrong sets
// `error` and gives nothing.
[[nodiscard]] std::optional<RecipeDrafter> DrafterOfRecipe(
    const json::Value& recipe, std::string* error);

// Where the drafter is on this computer: beside the recipe, or else in a
// Hugging Face cache (`caches`, the folders that hold models--OWNER--PAGE).
// Empty when it is nowhere. A link into such a cache carries the file's sum in
// its name; one with another sum is another file and is passed over.
[[nodiscard]] std::filesystem::path FindDrafter(
    const std::filesystem::path& recipe_folder, const RecipeDrafter& drafter,
    const std::vector<std::filesystem::path>& caches);

// The Hugging Face cache of this person, as the variables HF_HUB_CACHE,
// HF_HOME and XDG_CACHE_HOME or the usual place name it, and the cache the
// recipe itself lies in, when it lies in one. `variable` gives the value of an
// environment variable, empty when it is not set.
[[nodiscard]] std::vector<std::filesystem::path> HubCaches(
    const std::filesystem::path& recipe_folder,
    const std::function<std::string(const std::string&)>& variable);

}  // namespace superroc::cli

#endif  // SUPERROC_CLI_SERVE_RECIPE_DRAFTER_HPP_
