#pragma once

// Super Roc recipes. Two sources set a model's engine switches for
// `serve ... llm`:
//  - the built-in family switches: the exact (same output bytes) switches of
//    the model's family, applied by default; `--recipe tuned` adds the
//    family's quality-gated ones;
//  - a superroc-recipe.json file that ships next to a model (env, sidecar
//    files, llm flags), loaded with `--recipe auto` or `--recipe <path>`.
// The command line and the environment win over the file, and the file wins
// over the built-in switches. `--recipe off` applies nothing.

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/recipe_drafter.hpp"

namespace superroc::cli {

// A parsed superroc-recipe/1 file. `file` is the recipe path as given;
// `files` values are absolute paths resolved against the recipe's directory.
// `file_args` maps an llm model/file flag (e.g. --mtp-model) to the absolute
// path of the sidecar file resolved against the recipe's directory.
struct RecipeSpec {
  std::string file;
  std::string model;
  std::map<std::string, std::string> env;
  std::map<std::string, std::string> files;
  std::map<std::string, std::string> file_args;
  std::vector<std::string> args;
  // env/files keys this build does not read: reported and skipped, so a recipe
  // written for another engine version still loads.
  std::vector<std::string> ignored;
  bool has_context = false;
  std::uint32_t context = 0;
  // The drafter `notes` names, and where it is on this computer; the path is
  // empty until FindRecipeDrafter found the file.
  std::optional<RecipeDrafter> drafter;
  std::string drafter_path;
};

// The pieces of a `files` SUPERROC_TENSOR_OVERLAY value: the paths between
// ';' separators, in order, empty pieces dropped.
std::vector<std::string> SplitOverlayFiles(std::string_view value);

// Parse a recipe file and run the file-level checks (schema tag, unknown
// top-level keys, env key spelling, file existence). A recipe is downloaded
// with a model, so its env is limited to settings: keys that name a program
// or an output file are refused, values must be plain settings (no paths),
// and `files` may only set the engine's input-file variables. Pure: reads
// the file, touches no environment.
bool ParseRecipeFile(const std::string& path, RecipeSpec* spec,
                     std::string* err);

// Sets `spec->drafter_path` to the file of the recipe's drafter, as an absolute
// path, or leaves it empty when the file is not on this computer. False with
// `err` set only for a file that a recipe may not name: a link beside the
// recipe that leads out of its folder.
bool FindRecipeDrafter(RecipeSpec* spec, std::string* err);

// The recipe `--recipe auto` loads for `model_path`: NAME.recipe.json (for
// NAME.gguf and NAME-00001-of-0000N.gguf), else superroc-recipe.json, beside
// the model, or, when the model path is a link (a models folder that
// links into a Hugging Face cache snapshot), beside the first file along the
// link chain that has one. Falls back to the path beside the model.
std::string AutoRecipePathFor(const std::string& model_path);

// Whether `name` (a recipe's `model`) is the basename of `model_path` or of
// any file its link chain passes through, so a renamed link to a model file
// still matches that model's recipe.
bool ModelBasenameMatches(const std::string& model_path,
                          const std::string& name);

// Model + flag checks against the live command line: `model` must equal
// basename(model_path); every --flag in args must satisfy known_flag (which
// reports whether the flag takes a value and its canonical long name).
// Launcher-owned flags (server identity, secrets, write paths, --model,
// --recipe, --context) are refused here, as are launcher-owned env keys.
bool ValidateRecipeForModel(
    const RecipeSpec& spec, const std::string& model_path,
    const std::function<bool(std::string_view name, bool* takes_value,
                             std::string* canonical)>& known_flag,
    std::string* err);

// Export env + files with setenv(overwrite=0) so anything already set wins.
// Returns one `[recipe] ...` line per applied or kept item. When non-null,
// `applied_env`/`applied_files` receive only the keys this call actually set
// (kept keys are left out), for the GET /props record.
std::vector<std::string> ApplyRecipeEnv(
    const RecipeSpec& spec,
    std::map<std::string, std::string>* applied_env = nullptr,
    std::map<std::string, std::string>* applied_files = nullptr);

struct RecipeMerge {
  // Extra argv tokens to append (flags the command line did not supply).
  std::vector<std::string> extra;
  // One `[recipe] ...` line per applied or kept item.
  std::vector<std::string> log;
  std::string error;
};

// Decide which recipe args reach the parser: flags already on the command
// line (compared by canonical name, so -p matches --port) are skipped, the
// rest are appended. Context becomes --context only when the command line
// has none. The drafter of the recipe comes last: the file the recipe names
// is appended when it is on this computer, the command line's own file wins,
// and when there is no file at all the drafting is left out and one line says
// why.
RecipeMerge MergeRecipeArgs(
    const RecipeSpec& spec, const std::vector<std::string>& cmdline,
    const std::function<bool(std::string_view name, bool* takes_value,
                             std::string* canonical)>& known_flag);

// Raw argv scan before any parser runs (supports `--flag value` and
// `--flag=value`). Used to find --recipe / -m early.
std::optional<std::string> ScanRawOption(
    const std::vector<std::string>& args,
    std::initializer_list<std::string_view> names);
bool ScanRawPresent(const std::vector<std::string>& args,
                    std::initializer_list<std::string_view> names);

// ---- Built-in family switches --------------------------------------------

// kExact: the switch changes how fast a model runs and nothing else; greedy
// output is byte-identical with and without it. Applied by default.
// kTuned: the switch changes numerics inside the family's quality gate, or a
// drafting policy. Applied with `--recipe tuned`, and by default to a file that
// passed with it (kPassedFiles in recipe.cpp).
enum class FamilyTier : std::uint8_t { kExact, kTuned };

struct FamilySwitch {
  std::string_view key;
  std::string_view value;
  FamilyTier tier;
};

// The built-in switches of the family that serves a GGUF
// `general.architecture`, exact tier first. Empty for a family with none and
// for an unknown architecture. A switch that was measured on one storage layout
// only is among them when `layout` is that layout.
std::vector<FamilySwitch> FamilySwitches(std::string_view arch,
                                         std::uint64_t layout = 0);

// Every (architecture, switch) row of the built-in table, for tests and
// documentation.
std::vector<std::pair<std::string_view, FamilySwitch>> AllFamilySwitches();

// The storage layout of a model file: which tensor role is stored in which
// type. A role is the tensor name with its numeric path components replaced
// by "N" ("blk.7.attn_q.weight" -> "blk.N.attn_q.weight"); the id is the
// 64-bit FNV-1a hash of the sorted "role=TYPE" lines. Two files of one family
// quantized by the same recipe share an id, whatever their weights or depth;
// a file with another quantization of any tensor role does not.
std::uint64_t StorageLayoutId(
    const std::vector<std::pair<std::string, std::string>>& name_and_type);
// The id as 16 hex digits.
std::string LayoutIdText(std::uint64_t id);

// The layouts of the files a family's exact switches were checked on: every
// greedy reply byte-identical to no switches. Empty for a family with no
// checked file and for an unknown architecture.
std::vector<std::uint64_t> FamilyCheckedLayouts(std::string_view arch);

// What `--recipe` asks for. An absent flag is kFamily.
enum class RecipeKind : std::uint8_t { kOff, kFamily, kTuned, kFile };
struct RecipeChoice {
  RecipeKind kind = RecipeKind::kFamily;
  // kFile only: "auto" or the path as given.
  std::string file;
  // True unless the family switches were asked for by name (`family` or
  // `tuned`): with no setting, and beside a recipe file, the family's exact
  // switches are applied only to a file whose storage layout they were
  // checked with, and the tuned ones only to a file that passed with them.
  // `family` (exact) and `tuned` (both) apply theirs regardless.
  bool by_default = false;
};
RecipeChoice ParseRecipeChoice(const std::optional<std::string>& value);

// The recipe setting in force: the --recipe value when the flag was given,
// else the SUPERROC_RECIPE environment variable, else none (= family).
std::optional<std::string> RecipeSetting(
    const std::optional<std::string>& flag);

// `general.architecture` of a GGUF model file (the first shard of a split
// model). Reads the file's header only. nullopt when the file cannot be read
// or carries no architecture; `err`, when non-null, then says why.
std::optional<std::string> ReadModelArchitecture(const std::string& model_path,
                                                 std::string* err = nullptr);

// Export the family's switches with setenv(overwrite=0): a variable that is
// already set (by the command line, the environment or a recipe file) is
// left alone, whatever its value. Returns one `[recipe] ...` line per applied
// or kept switch; `applied` receives only the keys this call set. `layout`: the
// file's storage layout, for the switches of that layout alone.
std::vector<std::string> ApplyFamilyEnv(
    std::string_view arch, bool tuned,
    std::map<std::string, std::string>* applied = nullptr,
    std::uint64_t layout = 0);

// `--recipe auto` for a model without a recipe file beside it is an error,
// unless `superroc tune` stored a result for the model: then it means the
// default (no recipe file) plus that result.
RecipeChoice SettleAutoRecipe(RecipeChoice choice,
                              const std::optional<std::string>& model);

// What the pre-scan did with the built-in family switches, handed to the
// serve path once so its startup lines and /props say what took effect.
struct FamilyPrescan {
  std::string model;
  std::string arch;
  // The tuned switches were applied: asked for, or `passed` in default mode.
  bool tuned = false;
  // The file is one that passed with the family's tuned switches.
  bool passed = false;
  // The file's storage layout, and whether the family's exact switches were
  // checked with it (true for a family without exact switches).
  std::uint64_t layout_id = 0;
  bool layout_checked = true;
  // True when the switches were held back for an unchecked layout (default
  // mode only).
  bool held = false;
  std::vector<std::string> log;
  std::map<std::string, std::string> applied;
};
std::optional<FamilyPrescan> TakeFamilyPrescan(const std::string& model);

// The header facts the family recipe needs: `general.architecture`, the
// storage types of the tensors (sorted, unique), their count, the storage
// layout id, and the names of the model and of its base model (empty when the
// header has none). nullopt (and *err, when given) for a file whose header
// cannot be read or names no architecture.
struct ModelHeaderFacts {
  std::string arch;
  std::vector<std::string> types;
  std::size_t tensors = 0;
  std::uint64_t layout_id = 0;
  std::string name;
  std::string base_name;
  // The layout of the same file with its ROCmFP5 Flint attention matrices
  // counted as Q8_0; layout_id for every other file.
  std::uint64_t recipe_layout_id = 0;
};
std::optional<ModelHeaderFacts> ReadModelHeaderFacts(
    const std::string& model_path, std::string* err = nullptr);

// Applies the built-in switches of `model`'s family under `choice` (kFamily
// or kTuned) and says what happened. nullopt when the header cannot be read.
// `how_to_apply` is what the "not applied" log line tells the user to type.
std::optional<FamilyPrescan> RunFamilyRecipe(
    const std::string& model, const RecipeChoice& choice,
    std::string_view how_to_apply = "--recipe family");

// `superroc recipe <model.gguf>`: prints, as one JSON object, the model's
// architecture, its tensor types, and the built-in switches `serve llm`
// applies to it (exact) or can apply (`--recipe tuned`). Reads the file's
// header only; no GPU.
int RunRecipe(std::span<const char* const> args);

// The recipe record exposed in GET /props. `active` is false when no recipe
// file is loaded; `family_active` is false when no built-in family switches
// were considered (--recipe off, or a model whose header could not be read).
// With both false /props reports an empty object.
struct AppliedRecipe {
  bool active = false;
  std::string file;
  std::map<std::string, std::string> env;
  std::map<std::string, std::string> files;
  std::map<std::string, std::string> file_args;
  std::vector<std::string> args;
  // Keys the recipe named that this build does not read.
  std::vector<std::string> ignored;
  // Built-in family switches: the architecture they were chosen for, the
  // tier asked for, and the switches this process actually set.
  bool family_active = false;
  std::string family_arch;
  bool family_tuned = false;
  std::map<std::string, std::string> family_env;
  // The file's storage layout id (16 hex digits), whether the exact switches
  // were checked with it, and whether they were held back for it (no
  // --recipe given).
  std::string family_layout_id;
  bool family_layout_checked = true;
  bool family_held = false;
};
void SetAppliedRecipe(AppliedRecipe recipe);
const AppliedRecipe& GetAppliedRecipe();

// The pre-scan applies env/files before the first SUPERROC_/LFN_ read and
// stashes the log lines it produced; the serve path prints them so the
// startup lines say what the recipe actually did (a fresh ApplyRecipeEnv in
// the serve path would report everything as kept). Returns the stashed lines
// when they belong to `file`, else an empty vector (then the caller applies
// the env itself). When non-null, `applied_env`/`applied_files` receive only
// the keys the pre-scan actually set (kept keys are left out).
std::vector<std::string> TakePrescanLog(
    const std::string& file,
    std::map<std::string, std::string>* applied_env = nullptr,
    std::map<std::string, std::string>* applied_files = nullptr);

// Early pass at the top of main(): when argv asks for `serve ... llm` and
// --recipe is not off, load the recipe file (if one is named) and export its
// env/files, then the model family's built-in switches, NOW, before the
// first SUPERROC_/LFN_ read (RunServe falls back to SUPERROC_HOST/PORT before
// the llm options are parsed, and several engine readers cache the value in a
// function-local static on first call). Silent: the serve path logs. Returns
// an exit code when the recipe refuses to start. `engine_version` is what a
// stored `superroc tune` result must have been measured with.
std::optional<int> PrescanRecipeEnv(std::span<const char* const> args,
                                    std::string_view engine_version = {});

}  // namespace superroc::cli
