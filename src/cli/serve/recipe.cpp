#include "src/cli/serve/recipe.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>

#include "src/cli/serve/bundle.hpp"
#include "src/cli/tune/tune.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/model_family.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::cli {
namespace {

constexpr std::string_view kSchema = "superroc-recipe/1";
constexpr const char* kAutoFileName = "superroc-recipe.json";
constexpr std::uintmax_t kMaxRecipeBytes = 1U << 20;

// Every `serve llm` option that takes a model/file path, from the llm parser
// (llm_parser in serve.cpp): --mmproj, --dflash-model, --dspark-model,
// --mtp-model. The PrintServeHelp parser repeats the same options.
// -m/--model is deliberately excluded: the recipe carries the model identity
// in its `model` field and the launcher always supplies -m itself.
// --cache-disk and --trace are NOT here: they take output paths owned by the
// launcher and are refused outright (see IsLauncherOwnedFlag).
constexpr std::string_view kFileArgFlags[] = {
    "--mmproj",
    "--dflash-model",
    "--dspark-model",
    "--mtp-model",
};

// Canonical names the recipe may never set, each refused with a message that
// names it: server identity, secrets and write paths from AddServerOptions
// (serve.cpp: -i/--host, -p/--port, -j/--sessions, --max-connections,
// --max-request-bytes, --api-key, --api-key-file) plus the log-option
// adder's only write path (--trace) and the llm options owned by the
// launcher (--model, --served-model-name, --recipe, --cache-disk, --context,
// which has its own `context` field). IsRecipeArgFlag below is the complete
// rule; this list only gives these names a clearer error.
bool IsLauncherOwnedFlag(std::string_view canonical) {
  constexpr std::string_view kOwned[] = {
      "--host",
      "--port",
      "--sessions",
      "--max-connections",
      "--max-request-bytes",
      "--api-key",
      "--api-key-file",
      "--model",
      "--served-model-name",
      "--recipe",
      "--trace",
      "--cache-disk",
      "--context",
  };
  for (const std::string_view owned : kOwned) {
    if (canonical == owned) {
      return true;
    }
  }
  return false;
}

// The llm options a recipe's `args` may set: speculative decoding, prompt
// lookup, prefill chunking, thinking and sampling defaults. Every other
// option (queue and output limits, timeouts, cache budgets, logging) stays
// with the command line, and so does any option added to the parser later
// until it is listed here.
bool IsRecipeArgFlag(std::string_view canonical) {
  constexpr std::string_view kAllowed[] = {
      "--chat-template-kwargs",
      "--draft-policy",
      "--draft-tokens",
      "--frequency-penalty",
      "--min-draft-tokens",
      "--min-keep",
      "--min-p",
      "--prefill-chunk",
      "--presence-penalty",
      "--preserve-thinking",
      "--prompt-lookup",
      "--reasoning-budget",
      "--reasoning-effort",
      "--repeat-last-n",
      "--repeat-penalty",
      "--seed",
      "--speculative",
      "--temperature",
      "--think",
      "--top-k",
      "--top-p",
  };
  for (const std::string_view allowed : kAllowed) {
    if (canonical == allowed) {
      return true;
    }
  }
  return false;
}

// SUPERROC_* keys the serve path reads as server/listen defaults before the
// llm options are parsed (serve.cpp: SUPERROC_HOST, SUPERROC_PORT). No other
// engine variable read in src/cli/serve sets a listen or auth default.
bool IsLauncherEnvKey(std::string_view key) {
  // SUPERROC_RECIPE chooses the recipe mode itself: a recipe cannot set it.
  return key == "SUPERROC_HOST" || key == "SUPERROC_PORT" ||
         key == "SUPERROC_RECIPE";
}

// Variables whose value names a program to run or a file the engine writes
// (diagnostic dumps and captures), and the settings of the eval command. A
// recipe arrives with a downloaded model, so it may never set these.
bool IsRefusedEnvKey(std::string_view key) {
  constexpr std::string_view kRefused[] = {
      "LING3_KDA_CAPTURE",      "SUPERROC_FFMPEG",
      "SUPERROC_FFPROBE",       "SUPERROC_HIPBLASLT_PLAN_CACHE",
      "SUPERROC_MTP_KV_DUMP",   "SUPERROC_MTP_TF_DUMP",
      "SUPERROC_MTP_TF_LOGITS",
  };
  for (const std::string_view refused : kRefused) {
    if (key == refused) {
      return true;
    }
  }
  constexpr std::string_view kEvalPrefix = "SUPERROC_EVAL_";
  return key.substr(0, kEvalPrefix.size()) == kEvalPrefix;
}

// Diagnostic switches: traces, dumps, profiles, timing and self-check output.
// They change what the server prints, not how a model runs, so a recipe may
// not turn them on. Matched by whole words of the name (CHECKPOINT is not
// CHECK), plus the Ling-3 attention capture settings.
bool IsDiagnosticEnvKey(std::string_view key) {
  constexpr std::string_view kWords[] = {
      "CHECK", "DEBUG", "DUMP", "PROF", "PROFILE", "TIMING", "TRACE", "VERBOSE",
  };
  constexpr std::string_view kCapturePrefix = "LING3_KDA_CAPTURE";
  if (key.substr(0, kCapturePrefix.size()) == kCapturePrefix) {
    return true;
  }
  std::size_t start = 0;
  while (start <= key.size()) {
    std::size_t end = key.find('_', start);
    if (end == std::string_view::npos) {
      end = key.size();
    }
    const std::string_view word = key.substr(start, end - start);
    for (const std::string_view diagnostic : kWords) {
      if (word == diagnostic) {
        return true;
      }
    }
    start = end + 1;
  }
  return false;
}

// The variables whose value is a file the engine only reads; `files` may set
// these and nothing else.
bool IsInputFileEnvKey(std::string_view key) {
  return key == "SUPERROC_INT4_WEIGHTS" || key == "SUPERROC_INT4_SIGMA" ||
         key == "SUPERROC_INT4_DOWN_WEIGHTS" ||
         key == "SUPERROC_TENSOR_OVERLAY" || key == "SUPERROC_FN_DFLASH_MODEL";
}

// Every engine variable this build reads, generated from the source tree by
// tools/recipe/gen_env_keys.py (the recipe_env_keys_check test keeps the
// list current). Sorted, so the lookup is a binary search.
constexpr std::string_view kKnownEnvKeys[] = {
#include "src/cli/serve/recipe_env_keys.inc"
};

bool IsKnownEnvKey(std::string_view key) {
  return std::binary_search(std::begin(kKnownEnvKeys), std::end(kKnownEnvKeys),
                            key);
}

// An `env` value is a setting, never a path: 1 to 256 letters, digits and
// _ . , : + - only, not starting with a dot. Whatever variable a recipe
// names, its value then cannot point outside the working directory, and an
// empty value cannot switch on a variable that is only tested for presence.
bool IsPlainSetting(std::string_view value) {
  if (value.empty() || value.size() > 256 || value[0] == '.') {
    return false;
  }
  for (const char c : value) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '.' ||
                    c == ',' || c == ':' || c == '+' || c == '-';
    if (!ok) {
      return false;
    }
  }
  return true;
}

bool IsFileArgFlag(std::string_view name) {
  for (const std::string_view flag : kFileArgFlags) {
    if (name == flag) {
      return true;
    }
  }
  return false;
}

// The directory a sidecar must resolve inside: the recipe's own, or the
// repository directory when the recipe sits in a Hugging Face cache snapshot
// (<repo>/snapshots/<revision>/, whose files are links into <repo>/blobs/).
// Empty when the recipe's directory cannot be resolved.
std::filesystem::path SidecarRoot(const std::string& recipe_dir) {
  std::error_code ec;
  const std::filesystem::path dir = std::filesystem::weakly_canonical(
      recipe_dir.empty() ? std::filesystem::path(".")
                         : std::filesystem::path(recipe_dir),
      ec);
  if (ec) {
    return {};
  }
  if (dir.parent_path().filename() == "snapshots") {
    return dir.parent_path().parent_path();
  }
  return dir;
}

// Whether `real` (a fully resolved path) is a file in a Hugging Face cache
// blob store: <cache>/models--<org>--<name>/blobs/<40 or 64 hex digits>.
// Those files are downloaded model files, addressed by their content hash.
bool IsHubCacheBlob(const std::filesystem::path& real) {
  const std::filesystem::path blobs = real.parent_path();
  if (blobs.filename() != "blobs") {
    return false;
  }
  if (blobs.parent_path().filename().string().rfind("models--", 0) != 0) {
    return false;
  }
  const std::string name = real.filename().string();
  if (name.size() != 40 && name.size() != 64) {
    return false;
  }
  for (const char c : name) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!hex) {
      return false;
    }
  }
  return true;
}

// Whether `file`, with every symbolic link followed, is inside `root`. A
// sidecar may be a link (the Hugging Face cache stores files that way), but
// not one that leads out of the recipe's own folder or repository, except
// into a Hugging Face cache blob store: a models folder that links its files
// into that cache (or an older `--local-dir` download, which left such
// links) holds nothing but downloaded model files.
bool ResolvesInside(const std::filesystem::path& file,
                    const std::filesystem::path& root) {
  if (root.empty()) {
    return false;
  }
  std::error_code ec;
  const std::string real = std::filesystem::weakly_canonical(file, ec).string();
  if (ec) {
    return false;
  }
  if (IsHubCacheBlob(real)) {
    return true;
  }
  std::string prefix = root.string();
  if (prefix.empty() || prefix.back() != '/') {
    prefix += '/';
  }
  return real.compare(0, prefix.size(), prefix) == 0;
}

bool LooksAbsolutePath(std::string_view value) {
  return !value.empty() && value[0] == '/';
}

bool HasDotDot(const std::filesystem::path& p) {
  for (const auto& comp : p) {
    if (comp == "..") {
      return true;
    }
  }
  return false;
}

// SUPERROC_*, LFN_* or LING3_* followed by [A-Z0-9_]+.
bool ValidEnvKey(std::string_view key) {
  constexpr std::string_view kEnginePrefix = "SUPERROC_";
  constexpr std::string_view kLfnPrefix = "LFN_";
  constexpr std::string_view kLing3Prefix = "LING3_";
  std::string_view rest;
  if (key.substr(0, kEnginePrefix.size()) == kEnginePrefix) {
    rest = key.substr(kEnginePrefix.size());
  } else if (key.substr(0, kLfnPrefix.size()) == kLfnPrefix) {
    rest = key.substr(kLfnPrefix.size());
  } else if (key.substr(0, kLing3Prefix.size()) == kLing3Prefix) {
    rest = key.substr(kLing3Prefix.size());
  } else {
    return false;
  }
  if (rest.empty()) {
    return false;
  }
  for (const char c : rest) {
    const bool ok =
        (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    if (!ok) {
      return false;
    }
  }
  return true;
}

std::string BasenameOf(const std::string& path) {
  const std::string::size_type slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

// `path` followed by every file its symbolic links lead to, one link at a
// time (a relative link target is read from the link's own folder). Stops at
// the first non-link, a broken link or 16 steps.
std::vector<std::filesystem::path> LinkChain(const std::string& path) {
  std::vector<std::filesystem::path> chain;
  if (path.empty()) {
    return chain;
  }
  std::filesystem::path current(path);
  chain.push_back(current);
  for (int step = 0; step < 16; ++step) {
    std::error_code ec;
    if (!std::filesystem::is_symlink(current, ec) || ec) {
      break;
    }
    std::filesystem::path target = std::filesystem::read_symlink(current, ec);
    if (ec) {
      break;
    }
    if (target.is_relative()) {
      target = current.parent_path() / target;
    }
    current = target.lexically_normal();
    chain.push_back(current);
  }
  return chain;
}

// Long flag name without any =value suffix.
std::string_view FlagName(std::string_view token) {
  const std::string::size_type eq = token.find('=');
  return eq == std::string_view::npos ? token : token.substr(0, eq);
}

// A token matching ^-[0-9]+(\.[0-9]+)?$ is a value (e.g. `--max-tokens -1`),
// never a flag, everywhere TokenIsFlag is used.
bool IsNegativeNumber(std::string_view token) {
  if (token.size() < 2 || token[0] != '-') {
    return false;
  }
  std::size_t i = 1;
  bool digits = false;
  while (i < token.size() && token[i] >= '0' && token[i] <= '9') {
    ++i;
    digits = true;
  }
  if (!digits) {
    return false;
  }
  if (i == token.size()) {
    return true;
  }
  if (token[i] != '.') {
    return false;
  }
  ++i;
  bool frac = false;
  while (i < token.size() && token[i] >= '0' && token[i] <= '9') {
    ++i;
    frac = true;
  }
  return frac && i == token.size();
}

bool TokenIsFlag(std::string_view token) {
  return token.size() > 1 && token[0] == '-' && !IsNegativeNumber(token);
}

using FlagQuery = std::function<bool(std::string_view, bool*, std::string*)>;

// Canonical (long) name for a flag spelling; `name` itself when the query
// reports no canonical (unknown spellings are rejected by the callers).
std::string CanonicalFlag(const FlagQuery& known_flag, std::string_view name,
                          bool* takes_value) {
  bool takes = false;
  std::string canonical;
  if (!known_flag(name, &takes, &canonical) || canonical.empty()) {
    return std::string(name);
  }
  if (takes_value != nullptr) {
    *takes_value = takes;
  }
  return canonical;
}

bool CmdlineHas(const std::vector<std::string>& cmdline, std::string_view flag,
                const FlagQuery& known_flag) {
  const std::string want = CanonicalFlag(known_flag, flag, nullptr);
  for (const std::string& token : cmdline) {
    if (!TokenIsFlag(token)) {
      continue;
    }
    const std::string_view name = FlagName(token);
    if (name == flag || CanonicalFlag(known_flag, name, nullptr) == want) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::optional<std::string> ScanRawOption(
    const std::vector<std::string>& args,
    std::initializer_list<std::string_view> names) {
  // The last occurrence wins, as in the argument parser, so the recipe and
  // model this scan reports are the ones the parser ends up with.
  std::optional<std::string> found;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view token = args[i];
    for (const std::string_view name : names) {
      if (token == name) {
        found = i + 1 < args.size() ? args[i + 1] : std::string();
        ++i;  // The next token is this option's value, not an option.
        break;
      }
      if (token.size() > name.size() && token.substr(0, name.size()) == name &&
          token[name.size()] == '=') {
        found = std::string(token.substr(name.size() + 1));
        break;
      }
    }
  }
  return found;
}

bool ScanRawPresent(const std::vector<std::string>& args,
                    std::initializer_list<std::string_view> names) {
  for (const std::string& token : args) {
    if (!TokenIsFlag(token)) {
      continue;
    }
    const std::string_view name = FlagName(token);
    for (const std::string_view want : names) {
      if (name == want) {
        return true;
      }
    }
  }
  return false;
}

std::vector<std::string> SplitOverlayFiles(std::string_view value) {
  std::vector<std::string> pieces;
  std::size_t begin = 0;
  while (begin <= value.size()) {
    const std::size_t end = value.find(';', begin);
    const std::string_view piece =
        value.substr(begin, end == std::string_view::npos ? end : end - begin);
    if (!piece.empty()) {
      pieces.emplace_back(piece);
    }
    if (end == std::string_view::npos) {
      break;
    }
    begin = end + 1;
  }
  return pieces;
}

bool ParseRecipeFile(const std::string& path, RecipeSpec* spec,
                     std::string* err) {
  if (spec != nullptr) {
    *spec = RecipeSpec();
    spec->file = path;
  }
  // A recipe is a small JSON file. Anything else under that name (a device,
  // a pipe, a huge file) is refused before a byte is read.
  std::error_code stat_ec;
  if (!std::filesystem::is_regular_file(path, stat_ec) || stat_ec) {
    if (err != nullptr) {
      *err = "[recipe] cannot read file '" + path + "'";
    }
    return false;
  }
  const std::uintmax_t bytes = std::filesystem::file_size(path, stat_ec);
  if (stat_ec || bytes > kMaxRecipeBytes) {
    if (err != nullptr) {
      *err = "[recipe] file is larger than 1 MiB: '" + path + "'";
    }
    return false;
  }
  std::ifstream in(path);
  if (!in) {
    if (err != nullptr) {
      *err = "[recipe] cannot read file '" + path + "'";
    }
    return false;
  }
  std::ostringstream text;
  text << in.rdbuf();
  json::Value root;
  try {
    root = json::parse(text.str());
  } catch (const std::exception& e) {
    if (err != nullptr) {
      *err = std::string("[recipe] bad JSON in '") + path + "': " + e.what();
    }
    return false;
  }
  if (!root.is_object()) {
    if (err != nullptr) {
      *err = "[recipe] top level must be an object in '" + path + "'";
    }
    return false;
  }
  const auto fail = [&](const std::string& msg) {
    if (err != nullptr) {
      *err = "[recipe] " + msg + " in '" + path + "'";
    }
    return false;
  };
  for (const auto& member : root.members()) {
    if (member.first != "schema" && member.first != "model" &&
        member.first != "env" && member.first != "files" &&
        member.first != "file_args" && member.first != "args" &&
        member.first != "context" && member.first != "notes") {
      return fail("unknown key '" + member.first + "'");
    }
  }
  const json::Value* schema = root.find("schema");
  if (schema == nullptr || !schema->is_string() || schema->str() != kSchema) {
    return fail("schema must be \"" + std::string(kSchema) + "\"");
  }
  const json::Value* model = root.find("model");
  if (model == nullptr || !model->is_string() || model->str().empty()) {
    return fail("model must be a nonempty basename string");
  }
  RecipeSpec out;
  out.file = path;
  out.model = model->str();
  if (const json::Value* env = root.find("env")) {
    if (!env->is_object()) {
      return fail("env must be an object");
    }
    for (const auto& kv : env->members()) {
      if (!ValidEnvKey(kv.first)) {
        return fail("bad env key '" + kv.first + "'");
      }
      if (IsLauncherEnvKey(kv.first)) {
        return fail("bad env key '" + kv.first +
                    "' (launcher-owned: serve listens on SUPERROC_HOST/"
                    "SUPERROC_PORT)");
      }
      if (IsRefusedEnvKey(kv.first)) {
        return fail("bad env key '" + kv.first +
                    "' (it names a program or an output file; a recipe "
                    "cannot set it)");
      }
      if (IsDiagnosticEnvKey(kv.first)) {
        return fail("bad env key '" + kv.first +
                    "' (a diagnostic switch; a recipe cannot set it)");
      }
      if (IsInputFileEnvKey(kv.first)) {
        return fail("env key '" + kv.first +
                    "' takes a file and belongs in files");
      }
      if (!kv.second.is_string()) {
        return fail("env value for '" + kv.first + "' must be a string");
      }
      if (!IsPlainSetting(kv.second.str())) {
        return fail("env value for '" + kv.first +
                    "' must be a plain setting (letters, digits and "
                    "_ . , : + -), not a path");
      }
      if (!IsKnownEnvKey(kv.first)) {
        out.ignored.push_back(kv.first);
        continue;
      }
      out.env[kv.first] = kv.second.str();
    }
  }
  const std::string dir = std::filesystem::path(path).parent_path().string();
  const std::filesystem::path sidecar_root = SidecarRoot(dir);
  if (const json::Value* files = root.find("files")) {
    if (!files->is_object()) {
      return fail("files must be an object");
    }
    for (const auto& kv : files->members()) {
      if (!ValidEnvKey(kv.first)) {
        return fail("bad files key '" + kv.first + "'");
      }
      if (IsLauncherEnvKey(kv.first)) {
        return fail("bad files key '" + kv.first +
                    "' (launcher-owned: serve listens on SUPERROC_HOST/"
                    "SUPERROC_PORT)");
      }
      if (IsRefusedEnvKey(kv.first)) {
        return fail("bad files key '" + kv.first +
                    "' (it names a program or an output file; a recipe "
                    "cannot set it)");
      }
      if (IsDiagnosticEnvKey(kv.first)) {
        return fail("bad files key '" + kv.first +
                    "' (a diagnostic switch; a recipe cannot set it)");
      }
      if (IsKnownEnvKey(kv.first) && !IsInputFileEnvKey(kv.first)) {
        return fail("bad files key '" + kv.first +
                    "' (not an input-file variable: SUPERROC_INT4_WEIGHTS, "
                    "SUPERROC_INT4_SIGMA, SUPERROC_INT4_DOWN_WEIGHTS, "
                    "SUPERROC_TENSOR_OVERLAY or SUPERROC_FN_DFLASH_MODEL)");
      }
      if (!kv.second.is_string() || kv.second.str().empty()) {
        return fail("files value for '" + kv.first +
                    "' must be a nonempty path string");
      }
      // The overlay takes several files joined with ';': every piece is a
      // path of its own, checked and resolved like one. Other file variables
      // take one path, kept whole even when it holds a ';'.
      std::vector<std::string> pieces;
      if (kv.first == "SUPERROC_TENSOR_OVERLAY") {
        pieces = SplitOverlayFiles(kv.second.str());
      } else {
        pieces.push_back(kv.second.str());
      }
      if (pieces.empty()) {
        return fail("files value for '" + kv.first +
                    "' must be a nonempty path string");
      }
      std::string resolved;
      for (const std::string& piece : pieces) {
        const std::filesystem::path rel(piece);
        if (rel.is_absolute()) {
          return fail("files value for '" + kv.first +
                      "' must be a relative path, not an absolute path: '" +
                      rel.string() + "'");
        }
        if (HasDotDot(rel)) {
          return fail("files value for '" + kv.first +
                      "' must not contain '..': '" + rel.string() + "'");
        }
        const std::filesystem::path joined = std::filesystem::path(dir) / rel;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(joined, ec) || ec) {
          return fail("files value for '" + kv.first +
                      "' does not exist or is not a regular file: '" +
                      joined.string() + "'");
        }
        if (!ResolvesInside(joined, sidecar_root)) {
          return fail("files value for '" + kv.first +
                      "' resolves outside the recipe's folder: '" +
                      joined.string() + "'");
        }
        // Exported as an absolute path even when the recipe and the caller's
        // working directory are both relative.
        std::error_code abs_ec;
        const std::string abs =
            std::filesystem::absolute(joined, abs_ec).string();
        if (!resolved.empty()) {
          resolved += ';';
        }
        resolved += abs_ec ? joined.string() : abs;
      }
      if (!IsKnownEnvKey(kv.first)) {
        out.ignored.push_back(kv.first);
        continue;
      }
      out.files[kv.first] = resolved;
    }
  }
  if (const json::Value* file_args = root.find("file_args")) {
    if (!file_args->is_object()) {
      return fail("file_args must be an object");
    }
    for (const auto& kv : file_args->members()) {
      if (IsLauncherOwnedFlag(kv.first)) {
        return fail("bad file_args flag '" + kv.first +
                    "' (launcher-owned: the command line supplies it)");
      }
      if (!IsFileArgFlag(kv.first)) {
        return fail("bad file_args flag '" + kv.first +
                    "' (not an llm model/file option; see docs/recipes.md)");
      }
      if (!kv.second.is_string() || kv.second.str().empty()) {
        return fail("file_args value for '" + kv.first +
                    "' must be a nonempty path string");
      }
      const std::filesystem::path rel(kv.second.str());
      if (rel.is_absolute()) {
        return fail("file_args value for '" + kv.first +
                    "' must be a relative path, not an absolute path: '" +
                    rel.string() + "'");
      }
      if (HasDotDot(rel)) {
        return fail("file_args value for '" + kv.first +
                    "' must not contain '..': '" + rel.string() + "'");
      }
      const std::filesystem::path joined = std::filesystem::path(dir) / rel;
      std::error_code ec;
      if (!std::filesystem::is_regular_file(joined, ec) || ec) {
        return fail("file_args value for '" + kv.first +
                    "' does not exist or is not a regular file: '" +
                    joined.string() + "'");
      }
      if (!ResolvesInside(joined, sidecar_root)) {
        return fail("file_args value for '" + kv.first +
                    "' resolves outside the recipe's folder: '" +
                    joined.string() + "'");
      }
      std::error_code abs_ec;
      const std::string abs =
          std::filesystem::absolute(joined, abs_ec).string();
      out.file_args[kv.first] = abs_ec ? joined.string() : abs;
    }
  }
  if (const json::Value* args = root.find("args")) {
    if (!args->is_array()) {
      return fail("args must be an array of strings");
    }
    for (const auto& item : args->items()) {
      if (!item.is_string() || item.str().empty()) {
        return fail("args entries must be nonempty strings");
      }
      out.args.push_back(item.str());
    }
  }
  if (const json::Value* context = root.find("context")) {
    if (!context->is_number()) {
      return fail("context must be a number");
    }
    const std::uint32_t n = static_cast<std::uint32_t>(context->as_size(0));
    if (n == 0 || context->as_double(0.0) != static_cast<double>(n)) {
      return fail("context must be a positive integer");
    }
    out.has_context = true;
    out.context = n;
  }
  // The drafter the recipe names in `notes`: a field that is there and wrong
  // refuses to start, like any other broken part of the file.
  std::string drafter_error;
  out.drafter = DrafterOfRecipe(root, &drafter_error);
  if (!drafter_error.empty()) {
    return fail(drafter_error);
  }
  if (spec != nullptr) {
    *spec = std::move(out);
  }
  return true;
}

bool FindRecipeDrafter(RecipeSpec* spec, std::string* err) {
  spec->drafter_path.clear();
  if (!spec->drafter.has_value()) {
    return true;
  }
  const std::filesystem::path folder =
      std::filesystem::path(spec->file).parent_path();
  const auto variable = [](const std::string& name) -> std::string {
    const char* const value = core::GetEnv(name);
    return value == nullptr ? "" : value;
  };
  const std::filesystem::path found =
      FindDrafter(folder, *spec->drafter, HubCaches(folder, variable));
  if (found.empty()) {
    return true;
  }
  if (found.parent_path() == folder &&
      !ResolvesInside(found, SidecarRoot(folder.string()))) {
    if (err != nullptr) {
      *err = "[recipe] the drafter resolves outside the recipe's folder: '" +
             found.string() + "'";
    }
    return false;
  }
  std::error_code ec;
  const std::string absolute = std::filesystem::absolute(found, ec).string();
  spec->drafter_path = ec ? found.string() : absolute;
  return true;
}

// The name of the recipe of one file: NAME.recipe.json for NAME.gguf and for
// NAME-00001-of-0000N.gguf; empty for anything else.
static std::string OwnRecipeName(std::string file) {
  static constexpr std::string_view kSuffix = ".gguf";
  static constexpr std::string_view kPart = "-00001-of-00000";
  if (!file.ends_with(kSuffix))
    return "";
  file.resize(file.size() - kSuffix.size());
  if (file.size() > kPart.size()) {
    const auto part = std::string_view(file).substr(file.size() - kPart.size());
    if (part.starts_with("-00001-of-") &&
        part.substr(10).find_first_not_of("0123456789") ==
            std::string_view::npos)
      file.resize(file.size() - kPart.size());
  }
  return file + ".recipe.json";
}

std::string AutoRecipePathFor(const std::string& model_path) {
  // A loom-gguf: spec names the package, not a file: the recipe a publisher
  // ships sits beside the card, inside the package folder.
  static constexpr std::string_view kLoomPrefix = "loom-gguf:";
  if (model_path.starts_with(kLoomPrefix)) {
    std::string package = model_path.substr(kLoomPrefix.size());
    if (const auto hash = package.find('#'); hash != std::string::npos)
      package.resize(hash);
    std::error_code code;
    std::filesystem::path dir(package);
    if (!std::filesystem::is_directory(dir, code))
      dir = dir.parent_path();
    if (!dir.empty())
      return (dir / kAutoFileName).string();
  }
  const std::filesystem::path beside =
      std::filesystem::path(model_path).parent_path() / kAutoFileName;
  for (const std::filesystem::path& hop : LinkChain(model_path)) {
    // A folder with several files of a model holds one recipe for each, named
    // after its file.
    for (const std::string& name :
         {OwnRecipeName(hop.filename().string()), std::string(kAutoFileName)}) {
      const std::filesystem::path candidate = hop.parent_path() / name;
      std::error_code ec;
      if (!name.empty() && std::filesystem::exists(candidate, ec) && !ec) {
        return candidate.string();
      }
    }
  }
  return beside.string();
}

bool ModelBasenameMatches(const std::string& model_path,
                          const std::string& name) {
  for (const std::filesystem::path& hop : LinkChain(model_path)) {
    if (hop.filename().string() == name) {
      return true;
    }
  }
  return false;
}

bool ValidateRecipeForModel(
    const RecipeSpec& spec, const std::string& model_path,
    const std::function<bool(std::string_view name, bool* takes_value,
                             std::string* canonical)>& known_flag,
    std::string* err) {
  const auto fail = [&](const std::string& msg) {
    if (err != nullptr) {
      *err = "[recipe] " + msg + " in '" + spec.file + "'";
    }
    return false;
  };
  if (model_path.empty()) {
    return fail("needs --model <PATH> (model is '" + spec.model + "')");
  }
  if (!ModelBasenameMatches(model_path, spec.model)) {
    return fail("model '" + spec.model + "' does not match basename of '" +
                model_path + "'");
  }
  for (std::size_t i = 0; i < spec.args.size(); ++i) {
    const std::string_view token = spec.args[i];
    if (!TokenIsFlag(token)) {
      return fail("args entry '" + std::string(token) +
                  "' is a value without a flag");
    }
    const std::string_view name = FlagName(token);
    bool takes_value = false;
    std::string canonical;
    if (!known_flag(name, &takes_value, &canonical)) {
      return fail("unknown llm flag '" + std::string(name) + "'");
    }
    if (canonical.empty()) {
      canonical = std::string(name);
    }
    const bool inline_value = FlagName(token).size() != token.size();
    if (inline_value && !takes_value) {
      return fail("args flag '" + std::string(name) + "' takes no value");
    }
    // Compared by canonical name, so -p matches --port and -t matches
    // --temperature. Launcher-owned flags stay with the command line.
    if (IsLauncherOwnedFlag(canonical)) {
      if (canonical == "--context") {
        return fail("args flag '" + std::string(name) +
                    "' sets --context: use the recipe's `context` field");
      }
      return fail("args flag '" + std::string(name) +
                  "' sets launcher-owned '" + canonical + "'");
    }
    // A recipe ships next to the model, so it must never carry a host path:
    // file-taking flags belong in file_args, and no value may be absolute.
    if (IsFileArgFlag(canonical)) {
      return fail("args flag '" + std::string(name) +
                  "' takes a file path and belongs in file_args");
    }
    if (!IsRecipeArgFlag(canonical)) {
      return fail("args flag '" + std::string(name) + "' sets '" + canonical +
                  "', which only the command line may set (a recipe sets "
                  "speculative decoding, prompt lookup, prefill chunking, "
                  "thinking and sampling defaults)");
    }
    if (!takes_value) {
      continue;
    }
    if (inline_value) {
      if (LooksAbsolutePath(token.substr(name.size() + 1))) {
        return fail("args value for '" + std::string(name) +
                    "' is an absolute path and belongs in file_args");
      }
      continue;
    }
    if (i + 1 >= spec.args.size() || TokenIsFlag(spec.args[i + 1])) {
      return fail("llm flag '" + std::string(name) + "' needs a value");
    }
    if (LooksAbsolutePath(spec.args[i + 1])) {
      return fail("args value for '" + std::string(name) +
                  "' is an absolute path and belongs in file_args");
    }
    ++i;
  }
  // file_args flags are a subset of the llm model/file options, but confirm
  // each one against the live parser so a renamed option still refuses.
  for (const auto& kv : spec.file_args) {
    bool takes_value = false;
    std::string canonical;
    if (!known_flag(kv.first, &takes_value, &canonical) || !takes_value) {
      return fail("file_args flag '" + kv.first +
                  "' is not an llm file option");
    }
    if (canonical.empty()) {
      canonical = kv.first;
    }
    if (IsLauncherOwnedFlag(canonical)) {
      return fail("file_args must not set launcher-owned '" + canonical + "'");
    }
  }
  return true;
}

std::vector<std::string> ApplyRecipeEnv(
    const RecipeSpec& spec, std::map<std::string, std::string>* applied_env,
    std::map<std::string, std::string>* applied_files) {
  std::vector<std::string> log;
  for (const auto& kv : spec.env) {
    if (::superroc::core::GetEnv(kv.first.c_str()) != nullptr) {
      log.push_back("[recipe] kept env " + kv.first);
      continue;
    }
    ::setenv(kv.first.c_str(), kv.second.c_str(), 0);
    if (applied_env != nullptr) {
      (*applied_env)[kv.first] = kv.second;
    }
    log.push_back("[recipe] env " + kv.first + "=" + kv.second);
  }
  for (const auto& kv : spec.files) {
    if (::superroc::core::GetEnv(kv.first.c_str()) != nullptr) {
      log.push_back("[recipe] kept env " + kv.first);
      continue;
    }
    ::setenv(kv.first.c_str(), kv.second.c_str(), 0);
    if (applied_files != nullptr) {
      (*applied_files)[kv.first] = kv.second;
    }
    log.push_back("[recipe] file " + kv.first + "=" + kv.second);
  }
  for (const std::string& key : spec.ignored) {
    log.push_back("[recipe] ignored " + key + " (this build does not read it)");
  }
  return log;
}

namespace {

constexpr std::string_view kThinkingFlags[] = {
    "--think", "--reasoning-effort", "--preserve-thinking",
    "--reasoning-budget", "--chat-template-kwargs"};

// False when `flag` is not one of the thinking flags. `flags` keeps a view of
// `value`.
bool SetThinkingFlag(std::string_view flag, const std::string& value,
                     ReasoningFlags* flags) {
  if (flag == "--think") {
    flags->think = value;
  } else if (flag == "--reasoning-effort") {
    flags->effort = value;
  } else if (flag == "--preserve-thinking") {
    flags->preserve = value;
  } else if (flag == "--reasoning-budget") {
    flags->budget = std::atoll(value.c_str());
  } else if (flag == "--chat-template-kwargs") {
    flags->template_kwargs = value;
  } else {
    return false;
  }
  return true;
}

// The thinking flags depend on each other, so a recipe's one can fight the
// command line under another name: --reasoning-effort low in the recipe beside
// a typed --think off. True when the recipe's one has to give way, because the
// two cannot stand together or something that was typed would not count. A side
// that is wrong in itself is left for the start to report.
bool YieldsToThinkingFlags(const std::vector<std::string>& cmdline,
                           std::string_view flag, const std::string& value) {
  ReasoningFlags recipe;
  if (!SetThinkingFlag(flag, value, &recipe)) {
    return false;
  }
  ReasoningFlags typed;
  std::vector<std::string> values;
  values.reserve(std::size(kThinkingFlags));
  for (const std::string_view name : kThinkingFlags) {
    if (auto given = ScanRawOption(cmdline, {name}); given.has_value()) {
      values.push_back(std::move(*given));
      (void)SetThinkingFlag(name, values.back(), &typed);
    }
  }
  ReasoningFlags both = typed;
  (void)SetThinkingFlag(flag, value, &both);
  std::vector<std::string> notes;
  std::string error;
  const auto wanted = ResolveReasoningFlags(typed, &notes, &error);
  if (!wanted.has_value() ||
      !ResolveReasoningFlags(recipe, &notes, &error).has_value()) {
    return false;
  }
  const auto merged = ResolveReasoningFlags(both, &notes, &error);
  if (!merged.has_value()) {
    return true;
  }
  const auto kept = [](const auto& mine, const auto& now) {
    return !mine.has_value() || mine == now;
  };
  // A strength hides an effort on the models that have strengths.
  return !kept(wanted->enabled, merged->enabled) ||
         !kept(wanted->effort, merged->effort) ||
         !kept(wanted->preserve_thinking, merged->preserve_thinking) ||
         !kept(wanted->budget_tokens, merged->budget_tokens) ||
         !kept(wanted->reasoning_strength, merged->reasoning_strength) ||
         (wanted->effort.has_value() &&
          merged->reasoning_strength != wanted->reasoning_strength);
}

}  // namespace

RecipeMerge MergeRecipeArgs(
    const RecipeSpec& spec, const std::vector<std::string>& cmdline,
    const std::function<bool(std::string_view name, bool* takes_value,
                             std::string* canonical)>& known_flag) {
  RecipeMerge out;
  // The drafting the recipe asks for, and the file that goes with it. The
  // command line wins: its own file, or another way to draft.
  const std::string mode = DraftModeIn(spec.args);
  const std::string option = DrafterOptionFor(mode);
  const std::optional<std::string> cmd_mode =
      ScanRawOption(cmdline, {"--speculative"});
  bool use_drafter = false;    // append the file the recipe names
  bool drop_drafting = false;  // leave the recipe's --speculative out
  std::string drafter_line;    // what to say about the drafter
  if (!option.empty()) {
    if (cmd_mode.has_value() && *cmd_mode != mode) {
      // The command line drafts another way: this recipe's drafter is of no
      // use to it.
      if (spec.drafter.has_value()) {
        drafter_line = "[recipe] left out the drafter " + spec.drafter->file +
                       ": the command line sets --speculative " + *cmd_mode;
      }
    } else if (CmdlineHas(cmdline, option, known_flag)) {
      // The command line names the file: it wins.
      if (spec.drafter.has_value()) {
        drafter_line = "[recipe] kept command-line " + option;
      }
    } else if (spec.file_args.count(option) != 0) {
      // The recipe names the file in file_args already: nothing to add.
    } else if (spec.drafter.has_value() && !spec.drafter_path.empty()) {
      use_drafter = true;
    } else if (spec.drafter.has_value() || ModeNeedsDrafterFile(mode)) {
      // No file for the drafting this recipe asks for. The drafting that
      // needs a file is left out, so the server starts without a drafter,
      // and one line says why.
      std::string line = "[recipe] no drafter for --speculative " + mode + ": ";
      if (spec.drafter.has_value()) {
        line += spec.drafter->file +
                " is not on this computer; the page https://huggingface.co/" +
                spec.drafter->page + " has it";
      } else {
        line += "the recipe names none";
      }
      if (ModeNeedsDrafterFile(mode) && !cmd_mode.has_value()) {
        line += ". The server starts without a drafter.";
        drop_drafting = true;
      }
      drafter_line = std::move(line);
    }
  }
  for (std::size_t i = 0; i < spec.args.size(); ++i) {
    const std::string& token = spec.args[i];
    const std::string name(FlagName(token));
    bool takes_value = false;
    std::string canonical;
    if (!known_flag(name, &takes_value, &canonical)) {
      out.error =
          "[recipe] unknown llm flag '" + name + "' in '" + spec.file + "'";
      return out;
    }
    if (canonical.empty()) {
      canonical = name;
    }
    std::string value;
    const bool inline_value = name.size() != token.size();
    if (inline_value && !takes_value) {
      out.error = "[recipe] args flag '" + name + "' takes no value in '" +
                  spec.file + "'";
      return out;
    }
    if (takes_value && !inline_value) {
      if (i + 1 >= spec.args.size()) {
        out.error = "[recipe] llm flag '" + name + "' needs a value in '" +
                    spec.file + "'";
        return out;
      }
      value = spec.args[i + 1];
      ++i;
    } else if (inline_value) {
      value = token.substr(name.size() + 1);
    }
    if (drop_drafting && canonical == "--speculative") {
      // The drafting this recipe asks for has no file here: it is left out,
      // and the line at the end says why.
      continue;
    }
    if (CmdlineHas(cmdline, name, known_flag)) {
      out.log.push_back("[recipe] kept command-line " + canonical);
      continue;
    }
    if (YieldsToThinkingFlags(cmdline, canonical, value)) {
      out.log.push_back("[recipe] left out " + canonical + " " + value +
                        ": the command line sets thinking another way");
      continue;
    }
    out.extra.push_back(name);
    std::string line = "[recipe] arg " + name;
    if (takes_value) {
      out.extra.push_back(value);
      line += " " + value;
    }
    out.log.push_back(std::move(line));
  }
  if (spec.has_context) {
    if (CmdlineHas(cmdline, "--context", known_flag)) {
      out.log.push_back("[recipe] kept command-line --context");
    } else {
      out.extra.push_back("--context");
      out.extra.push_back(std::to_string(spec.context));
      out.log.push_back("[recipe] arg --context " +
                        std::to_string(spec.context));
    }
  }
  // Portable file arguments: resolved absolute paths, appended as
  // `<flag> <abs path>` unless the flag is already on the command line.
  for (const auto& kv : spec.file_args) {
    bool takes_value = false;
    std::string canonical;
    if (!known_flag(kv.first, &takes_value, &canonical) || !takes_value) {
      out.error = "[recipe] file_args flag '" + kv.first +
                  "' is not an llm file option in '" + spec.file + "'";
      return out;
    }
    if (canonical.empty()) {
      canonical = kv.first;
    }
    if (CmdlineHas(cmdline, kv.first, known_flag)) {
      out.log.push_back("[recipe] kept command-line " + canonical);
      continue;
    }
    out.extra.push_back(kv.first);
    out.extra.push_back(kv.second);
    out.log.push_back("[recipe] arg " + kv.first + " " + kv.second);
  }
  if (use_drafter) {
    out.extra.push_back(option);
    out.extra.push_back(spec.drafter_path);
    out.log.push_back("[recipe] arg " + option + " " + spec.drafter_path);
  }
  if (!drafter_line.empty()) {
    out.log.push_back(std::move(drafter_line));
  }
  return out;
}

// ---- Built-in family switches --------------------------------------------

namespace {

using ::superroc::core::ModelFamilyId;

struct FamilyRow {
  ModelFamilyId family;
  FamilySwitch sw;
  // Not zero: only for files of this storage layout (StorageLayoutId), the one
  // the switch was measured on.
  std::uint64_t layout = 0;
};

constexpr FamilyTier kExact = FamilyTier::kExact;
constexpr FamilyTier kTuned = FamilyTier::kTuned;

// One row per (family, switch). A switch is listed as kExact only when the
// engine code that reads it keeps every value bit for bit (same kernels'
// arithmetic in the same order, or the same bytes written by another
// launch) and a served A/B on the family's reference file returned
// byte-identical greedy texts with and without it. Everything that moves a
// logit, however little, is kTuned, and so is every drafting policy.
// A switch that needs another one to act (for example the Flint overlap,
// which needs the F16 dense route) does nothing without it.
constexpr FamilyRow kFamilyRows[] = {
    // Inkling 2 Mini.
    // Prompt pass, MMA control down (SUPERROC_INK_CTRL_MMA, tuned tier):
    // read the two inputs once (the row sums of squares come from the
    // staged values in the same order). No effect without that switch.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_CTRL_ONEREAD", "1", kExact}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_COMBINE_WIDE", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_DATTN_SWZ", "1", kExact}},
    // Prompt pass: norms and the attention gate store only the F16 copy
    // when every reader of the F32 output takes F16 (the same F16 bytes).
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_DEAD_F32", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_DECODE_KFAST", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_LOOP_FUSE", "1", kExact}},
    // Prompt pass: the multi-query depth mixes and the K / V conv epilogue
    // (same sums in the same order as the separate kernels).
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_LOOP_FUSE2", "1", kExact}},
    // Prompt pass, row-major FP4 experts on 128-row tiles: the down GEMM
    // keeps its weights in registers on 256-row blocks. Same sums in the
    // same order; no effect on other tile sizes.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_MOE_DOWN_REG", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_MOE_F16_TR", "128", kExact}},
    // Prompt pass, fused gate/up + SITU GEMM (SUPERROC_INK_MOE_SITU_FUSED,
    // tuned tier) on 128-row tiles: 256-row blocks. Same sums in the same
    // order. No effect without that switch or on other tile sizes.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_MOE_GATE256", "1", kExact}},
    // Multi-row verify pass: the routed experts read one union plan, and
    // rows that share a split count share one attention launch. Both give
    // the default kernels' results bit for bit.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_MOE_PLAN", "1", kExact}},
    // Prompt pass: the attention prologue as one wave per row and head
    // (no barriers); same sums in the same order as the block kernel.
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_PF_PROLOGUE_WAVE", "1", kExact}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_PREFILL_CHUNK", "4096", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_QFOLD_ATTN", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_QFOLD_MOE", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_QFOLD_USE", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_VATTN_SHARED", "1", kExact}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ATTN_FASTEDGE", "1", kTuned}},
    // Prompt pass: the transposed attention kernel (three query heads per
    // block, f16 band operands) and F16 routed down partials.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ATTN_T", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_MOE_DOWN16", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_CTRL_MMA", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_DATTN_QKPAR", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_MOE_SITU_FUSED", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_DSPARK_RESUME", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DSPARK_SHORTLIST", "1", kTuned}},
    // 13 = wide experts, control rows and device drafter round.
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ROWS2", "13", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_DSPARK_P_MIN", "0.8", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_DSPARK_PRIME_BATCH", "2", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_DSPARK_RING", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_DSPARK_WIDTH", "value", kTuned}},
    // 0.26.4: the DFlash2 drafter setup the seats run (8-bit K/V for the full
    // attention layers, the Q2_K shortlist head, one attention row per draft).
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_KV8_FULL", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_DFLASH_SHORTLIST", "2", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_DFLASH_ATTN_ROWS", "1", kTuned}},
    // Decode attention at depth: the shared-row forms run only inside their
    // attended-cell windows (packed rows up to 8K cells, wave rows 8K-20K).
    // Not bit-identical to the default forms: generation +2-3 % from 1K to
    // 16K context, perplexity 4.4728 -> 4.4742 (2-8K), 1.4273 -> 1.4281
    // (8-20K), top-1 agreement 98.85 %.
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_V6_MPACK", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_V6_MPACK_CELLS", "0:8192", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_V6_MPACK_MIN", "4", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_V6_WAVROW", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_DATTN_V6_WAVROW_CELLS", "8192:20480", kTuned}},
    // Prompt pass: eleven switches from an internal test build, measured
    // together (prompt at 8K context 2,375 tok/s vs 2,096 without; decode
    // unchanged; 12/12 identical replies; perplexity ratio 1.0000; tool
    // calls 18/24 as without). SLOTCONV builds on SLOT8; ATTN_GATE_F16 uses
    // the SUPERROC_INK_ATTN_T kernel. Each still works alone when set by env.
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_LARGE_PASS", "12288", kTuned}},
    {ModelFamilyId::kInkling2Loop,
     {"SUPERROC_INK_PF_RESERVE", "12288", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_PF_KEEP", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ATTN_INTERIOR", "4", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_SLOT8", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_FUSE_SLOTCONV", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ATTN_GATE_F16", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_FFN_NORM_F16", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_ROUTER_F16", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_CONV_V3", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_CONV_V4", "1", kTuned}},
    {ModelFamilyId::kInkling2Loop, {"SUPERROC_INK_TOPK_V2", "1", kTuned}},
    // Flint.
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_ATTN_SWAWIN", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_ATTN_WIDE", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_SWA_WIDEV", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_QKV_ONE", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_OPROJ_NORM", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FFN_HEAD", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FFN_TAIL", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_MOE_FOLD", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_DENSE_TILE", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FUSE_QKROPE", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FUSE_QUANT", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FUSE_RESADD", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_FUSE_ROUTER", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_SIDE", "attn", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_SNAPSHOT_SWA_COMPACT", "1", kExact}},
    // Long context: the decode combine with prefetched split loads, and the
    // prompt-pass attention scheduled for this geometry (full and window
    // layers; same bytes as the shared kernel with SUPERROC_ATTN_FASTEDGE,
    // which the two prompt switches need to act).
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_COMBINE_PF", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_PF_ATTN", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_PF_SWA", "1", kExact}},
    // The prompt pass writes its activations at half width straight from the
    // kernel that makes them, and runs its small steps inside their
    // neighbours. Same replies and log-probabilities; both act only on the
    // F16 prompt route (SUPERROC_FLINT_F16_DENSE).
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_TRAFFIC", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_PF_FUSE", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_ATTN_FASTEDGE", "1", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_F16_DENSE", "1", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_KV16_DECODE", "1", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_ROUTER_F16_PF", "1", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_SPLITS_AUTO", "512", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_MOE_F16_EXPERTS", "1", kTuned}},
    {ModelFamilyId::kFlint, {"SUPERROC_MOE_F16_SHIFT", "4", kTuned}},
    // 0.26.4: grouped q/k/v and shared gate/up launches in the verify rows
    // (replies and log-probabilities identical), and the drafter's Q4_K
    // shortlist head (drafts only).
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_VROWS_GROUP", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_ROWS_FUSED", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_FLINT_QKV_HEADS", "1", kExact}},
    {ModelFamilyId::kFlint, {"SUPERROC_DFLASH_SHORTLIST", "1", kTuned}},
    // The drafter's feed-forward, fc, K, V, Q and output matrices as 4-bit
    // copies (drafts only): generation 101.0 -> 105.9 tok/s, the same number
    // of accepted words per round (2.21 and 2.20).
    {ModelFamilyId::kFlint, {"SUPERROC_DFLASH_BLOCK4", "3", kTuned}},
    // The drafter keeps fc, K and V in the 4-bit form of its file (drafts
    // only): generation +2.2 %.
    {ModelFamilyId::kMuseGlimmer, {"SUPERROC_DFLASH_BLOCK4", "2", kTuned}},
    // Qwen4 and Qwen3.8-Flash-Next (qwen4exp): the fused small-batch FP4
    // expert route, the n-gram reads started during drafting, the MoE
    // epilogue folded into the following combine and the Q/K/V attention
    // prep in one launch.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_XPERT_FUSE", "1", kExact}},
    // Two-stage output for files whose output matrix is Q8_0: screened rows,
    // then the full rows of the candidates. Every logit that leaves it is the
    // full product's; the screen can lose a token with a probability below
    // 1.3e-14 (split_head.hpp). The engine does this for every file by itself;
    // the row keeps the switch in the list that a recipe is written from.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_SPLIT_HEAD_Q8", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_ROUND_OVERLAP", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE_MOE_COMBINE", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE_ATTN_PREP", "1", kExact}},
    // Flash-Next verify batches on ROCmFP4 FAST experts (2560 -> 640, 512
    // experts, seven or ten routed): rows 1-3 on the fused small-batch expert
    // kernels with the shared expert folded in, rows 4-8 on the planned
    // gate/up and paired-row down kernels, and the router with the shared
    // expert's projection in one GEMM. Each equals the generic route bit for
    // bit; other shapes and weight types keep the generic route.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_XPERT_THIN", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_ROUTED31", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PACK32", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PACK33", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_HALF37", "3", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_SLOTS34", "7", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_MOE50", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_SHARED31", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PLAN33", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_GU27", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_WIDE38", "2", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_DOWN27", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_WIDE34", "1", kExact}},
    // The rest of the Flash-Next seat's arithmetic switches (attention,
    // dense, hyper-connection, norm, state and head kernels; prompt pass and
    // decode) and its cache layout: each keeps every value (served A/B on
    // the reference file at ten and at seven routed experts, short and long
    // prompts: identical texts and log-probabilities).
    {ModelFamilyId::kQwen4Exp, {"LFN_VERIFY_ATTN_SHARED", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_ALPHA32", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_ATTN48", "2", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_DENSE31", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_DENSE47", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE30", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE50", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE55", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_FUSE56", "5", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_HC31", "4", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_HEAD30", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_KV32", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_MIX38", "2", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_NORM34", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_NORM60", "2", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PF_DOWN_HALF2", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_ROUTER38", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_STATE33", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_SSM_REG", "1", kExact}},
    // Exact only while the prompt stays one pass. A prompt that ends where its
    // conversation is saved (raw completions) keeps the late point inside the
    // pass only with 1024 or more new tokens and a point on a multiple of 128
    // from the pass start. Any other is read in two passes, and the second, of
    // 64 to 127 tokens, takes kernels that round differently.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_TAIL_CAPTURE", "64", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_CACHE_INPASS_GRID", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"GPU_MAX_HW_QUEUES", "2", kExact}},
    // Tuned tier: the seat's drafting policy (drafts only; the target verifies
    // every token) and seven of Flash-Next's ten routed experts (GSM8K-200
    // 0.815 at seven vs 0.810 at ten; perplexity within a one-ulp noise
    // control at 2K and 8K windows). SUPERROC_FN_TUNED_EXPERTS acts only on
    // a 512-expert, ten-routed file and never overrides
    // SUPERROC_ROUTED_EXPERTS.
    {ModelFamilyId::kQwen4Exp, {"LFN_MTP_P_MIN", "0.6", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_MTP_POLICY", "adaptive", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_MTP_SINGLE_GATE10", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_MTP_WIDE", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_MTP_REUSE_SELECT", "1", kTuned}},
    // Copies of up to eight rows priced by measured round times. The next
    // three rows act only with it.
    {ModelFamilyId::kQwen4Exp,
     {"SUPERROC_FN_COPY_VERIFY_ADAPT", "cost", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_COPY_KV_ONLY", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_COPY_RAMP", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PERIODIC_COPY", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_TUNED_EXPERTS", "1", kTuned}},
    // Draft length from measured verify and draft costs (single-request
    // greedy MTP rounds; a prior per routed count 6, 7, 8 (Qwen4) or 10, the
    // default policy for any other count). Drafts only: texts identical.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_SPEC_CTRL", "1", kTuned}},
    // 0.26.3: decode, same bytes (Q8FOLD reuses the mix rows for the shared
    // expert input; XPERT_SLOTS takes the slot-parallel expert kernels).
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_Q8FOLD", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_XPERT_SLOTS", "1", kExact}},
    // 0.26.3: prompt passes. Checkpoints captured inside one pass instead of
    // one pass per checkpoint, the chunked matrix-instruction GDN
    // recurrence and the F16 output projections (2048x4096 and 2560x6144).
    // A different pass layout rounds differently, so these are tuned.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_COLD_NO_SNAPSHOTS", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_CACHE_MAPPED", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_CACHE_FG_WHOLE", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_CACHE_FG_BATCH", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_CACHE_FG_GATHER", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_Q4_CATCHUP_GRID", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_GDN_WMMA", "1", kTuned}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_Q4_F16OUT", "3", kTuned}},
    // 0.27.1: a prompt pass is filled up to whole blocks of 128 rows, which the
    // aligned prompt kernels take.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_Q4_PAD128", "1", kTuned}},
    // Prompt pass on the 2048-wide profile (Qwen4): the linear-attention
    // projection fused with its convolution, and the attention query and
    // gate written by one split projection. Both reproduce the separate
    // kernels bit for bit; the 2560-wide profile always runs them.
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PF_SSM_2048", "1", kExact}},
    {ModelFamilyId::kQwen4Exp, {"SUPERROC_FN_PF_QSPLIT_2048", "1", kExact}},
    // Ling 3 (bailingmoe3).
    {ModelFamilyId::kBailingMoe3, {"SUPERROC_LING3_DECODE_FUSE", "1", kExact}},
    {ModelFamilyId::kBailingMoe3,
     {"SUPERROC_LING3_VERIFY_MULTIROW", "1", kExact}},
    // With MTP drafting on, the prompt cache needs the MTP head's state in
    // the snapshot; without this switch follow-up turns are not reused.
    {ModelFamilyId::kBailingMoe3, {"SUPERROC_LING3_MTP_CACHE", "1", kExact}},
    // Prompt pass: the expert grouping of a chunk runs in parallel (one
    // thread without it once a 2048-token chunk has 16,384 slots), and the
    // routed swiglu is fused with the quantise of its output. Both reproduce
    // the serial results bit for bit (kernels/ling3_moe_group.hip,
    // ling3_wmma_swiglu_quant).
    {ModelFamilyId::kBailingMoe3, {"SUPERROC_LING3_PF_GROUP_PAR", "1", kExact}},
    {ModelFamilyId::kBailingMoe3,
     {"SUPERROC_LING3_PF_FUSE_SWIGLU", "1", kExact}},
    // A prompt that is alone is read in passes of 2,048 tokens instead of 512,
    // and passes of 256 rows and more run on half-precision rows and the matrix
    // cores. Beside other requests a pass stays at --prefill-chunk tokens.
    // Measured on Ling-3.2-air-Q4_0-ROCmFP4-STRIX-imatrix-headQ6K.gguf only.
    {ModelFamilyId::kBailingMoe3,
     {"LING3_PREFILL_CHUNK", "2048", kTuned},
     0xee9fd6d0c8b750adULL},
    {ModelFamilyId::kBailingMoe3,
     {"SUPERROC_LING3_PF16", "1", kTuned},
     0xee9fd6d0c8b750adULL},
    {ModelFamilyId::kBailingMoe3, {"LING3_MLA_FW", "1", kTuned}},
    {ModelFamilyId::kBailingMoe3, {"LING3_MLA_TILE", "1", kTuned}},
    {ModelFamilyId::kBailingMoe3, {"LING3_MLA_TILE_MAX", "16384", kTuned}},
    {ModelFamilyId::kBailingMoe3, {"LING3_MLA_WMMA2", "1", kTuned}},
    {ModelFamilyId::kBailingMoe3, {"LING3_MOE_V2", "4", kTuned}},
    {ModelFamilyId::kBailingMoe3, {"SUPERROC_LING3_MTP_SAMPLED", "1", kTuned}},
    // MoE on the Qwen chassis (qwen35moe): the F16 prompt route for the
    // mixers and the experts.
    {ModelFamilyId::kQwen35Moe, {"SUPERROC_MOE_F16_EXPERTS", "1", kTuned}},
    {ModelFamilyId::kQwen35Moe, {"SUPERROC_MOE_F16_MIXERS", "1", kTuned}},
    // Raon-1.
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_MLA_ABSORB", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_MLA_WIDE", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_MLA_FW", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_MLA_W2", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_DELTA2", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_DENSE_GRP", "2", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_DENSE_MERGE", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_EXP16", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_F32Q8", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_MOE_GRP", "1", kTuned}},
    {ModelFamilyId::kRaon1, {"SUPERROC_RAON1_PF_ROUTER_BATCH", "2", kTuned}},
    // LFM2 and LFM2 MoE. Exact: the one-token attention reads each tile of
    // the F16 key / value cache in one go (same partial sums, same reduction
    // order; token streams at 2K, 16K and 32K context are identical). Tuned:
    // the first matrix-unit prompt attention, for SUPERROC_LFM2_ATTN2=0. The
    // F16 dense projections and routed experts are the default without a
    // recipe. Opt out with the variable set to 0.
    {ModelFamilyId::kLfm2, {"SUPERROC_ATTN_LFM2_WIDE", "1", kExact}},
    {ModelFamilyId::kLfm2, {"SUPERROC_LFM2_PF_F16DENSE", "1", kTuned}},
    {ModelFamilyId::kLfm2, {"SUPERROC_LFM2_PF_WMMA", "1", kTuned}},
    {ModelFamilyId::kLfm2Moe, {"SUPERROC_ATTN_LFM2_WIDE", "1", kExact}},
    {ModelFamilyId::kLfm2Moe, {"SUPERROC_LFM2_PF_F16DENSE", "1", kTuned}},
    {ModelFamilyId::kLfm2Moe, {"SUPERROC_LFM2_PF_WMMA", "1", kTuned}},
    // NemoChonk. The check pass of two, three and four rows: grouped
    // projections, experts without the float round trip between their two
    // halves, the pair's delta rule, one read-back for all rows and the
    // greedy token found on the device. Every logit of every row equals the
    // plain step's (nemochonk.verify_exact).
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_GROUP_PROJ", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_GROUP_DSA", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_GROUP_SHARED", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_VERIFY3", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_VERIFY4", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_FUSED_UP", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_EXPERT3", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_STRIPE", "2", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_SHARE_UP", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_GDP_PAIR", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_BATCH_READBACK", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_RETAIN", "1", kExact}},
    // The prompt pass (same test, the checksums of a long prompt).
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_CAUSAL_SCORES", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_SHARD_TOPK", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_WAVE_KEYS", "1", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_PACKED_ACT", "1", kExact}},
    // The draft head on a 4-bit copy of a Q8_0 output head (0.4 GiB), and
    // where a draft ends. Without a Q8_0 head there is no copy and the three
    // do nothing. The check pass decides every token.
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_MTP_SCREEN", "band", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_CHAIN_GAP", "0", kExact}},
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_EARLY_GAP", "4", kExact}},
    // With the rows above two drafts pay on every kind of text measured, and
    // choosing the number per round (draft_depth.hpp) cost up to 2 % on copies.
    {ModelFamilyId::kNemoChonk, {"SUPERROC_NEMO_ADAPT", "0", kExact}},
};

}  // namespace

std::vector<FamilySwitch> FamilySwitches(std::string_view arch,
                                         std::uint64_t layout) {
  std::vector<FamilySwitch> out;
  const ::superroc::core::ModelFamily* family =
      ::superroc::core::FindModelFamily(arch);
  if (family == nullptr) {
    return out;
  }
  for (const FamilyTier tier : {kExact, kTuned}) {
    for (const FamilyRow& row : kFamilyRows) {
      if (row.family == family->id && row.sw.tier == tier &&
          (row.layout == 0 || row.layout == layout)) {
        out.push_back(row.sw);
      }
    }
  }
  return out;
}

std::vector<std::pair<std::string_view, FamilySwitch>> AllFamilySwitches() {
  std::vector<std::pair<std::string_view, FamilySwitch>> out;
  for (const FamilyRow& row : kFamilyRows) {
    out.emplace_back(::superroc::core::ModelFamilyArch(row.family), row.sw);
  }
  return out;
}

namespace {
struct CheckedLayoutRow {
  ::superroc::core::ModelFamilyId family;
  std::uint64_t layout;
  std::string_view file;  // the file the check ran on, for the reader
};
// One row per storage layout (StorageLayoutId) of a file whose greedy
// replies, content and reasoning, were byte-identical with the family's exact
// switches and with none: tools/recipe/onboard_like.py, check
// exact_family_vs_off. `superroc recipe FILE` prints a file's layout id. A
// family with exact switches and no row here gets them only on request
// (--recipe family). The last rows have another reason, named there.
constexpr CheckedLayoutRow kCheckedLayouts[] = {
    {::superroc::core::ModelFamilyId::kInkling2Loop, 0xeecb8f7b4751b64eULL,
     "Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf"},
    {::superroc::core::ModelFamilyId::kFlint, 0xf045a4966d7345f9ULL,
     "Flint-M7.gguf"},
    // The PAS files of Flint and Flint 1.1 share this layout; the check
    // passed on both.
    {::superroc::core::ModelFamilyId::kFlint, 0x73fa828d5ef3b240ULL,
     "Flint-1.1-40B-A2.5B-Q4_0-ROCmFP4-COHERENT-PAS.gguf"},
    {::superroc::core::ModelFamilyId::kBailingMoe3, 0x2f383f1c84d397d1ULL,
     "Ling-3.0-flash-ROCmFP4-STRIX-MTP-Q4_0-00001-of-00002.gguf"},
    {::superroc::core::ModelFamilyId::kBailingMoe3, 0xee9fd6d0c8b750adULL,
     "Ling-3.2-air-Q4_0-ROCmFP4-STRIX-imatrix-headQ6K.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0xba22017383402cffULL,
     "Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0x31bb41d035763276ULL,
     "Qwen3.8-Flash-Next-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf"},
    {::superroc::core::ModelFamilyId::kLfm2, 0xe6219e06c901793bULL,
     "LFM2.5-1.2B-Instruct-Q4_0_ROCMFP4_LEAN.gguf"},
    {::superroc::core::ModelFamilyId::kLfm2Moe, 0x7f5b78389e524d66ULL,
     "LFM2.5-8B-A1B-Q4_0_ROCMFP4_LEAN.gguf"},
    {::superroc::core::ModelFamilyId::kLfm2Moe, 0x74afad4691e548abULL,
     "LFM2.5-24B-A2B-Q4_0_ROCMFP4_LEAN.gguf"},
    // The Preview and the Uncensored file share this layout.
    {::superroc::core::ModelFamilyId::kNemoChonk, 0x7772b25863105275ULL,
     "NemoChonk-Nano-95B-A7B-Q4_ROCMFP4_FAST-MXFP4.gguf"},
    // Published with a recipe that sets these switches: every score on the
    // page of the file was measured with them. The greedy replies may differ
    // from those without them in the last bits of a number.
    {::superroc::core::ModelFamilyId::kInkling2Loop, 0xca6cd1bd04d9a2c0ULL,
     "Inkling-2-Mini-ROCmFP4-FAST-w3.gguf"},
    {::superroc::core::ModelFamilyId::kInkling2Loop, 0x6ce69c6e013703c5ULL,
     "Inkling-2-Mini-ROCmFP4-LEAN-w3.gguf"},
    {::superroc::core::ModelFamilyId::kInkling2Loop, 0x1a05ee10700ca353ULL,
     "Inkling-2-Mini-ROCmFP5-COHERENT-w3.gguf"},
    {::superroc::core::ModelFamilyId::kFlint, 0x72dca1b56cf9b2c8ULL,
     "Flint-1.1-40B-A2.5B-ROCmFP4-COHERENT-w3.gguf"},
    {::superroc::core::ModelFamilyId::kFlint, 0x8fa3fe620fcc41e4ULL,
     "Flint-1.1-40B-A2.5B-ROCmFP5-FAST-w3.gguf"},
    {::superroc::core::ModelFamilyId::kNemoChonk, 0xfdd0a2e685ea31b5ULL,
     "NemoChonk-Nano-95B-A7B-ROCmFP4-FAST-w3-00001-of-00002.gguf"},
    {::superroc::core::ModelFamilyId::kNemoChonk, 0x54050404f0f6433aULL,
     "NemoChonk-Nano-95B-A7B-ROCmFP5-COHERENT-w3-00001-of-00002.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0x80168c0dfb979277ULL,
     "Qwen4-35B-A3B-ROCmFP4-FAST-w3.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0x2fb983b1a3a69566ULL,
     "Qwen4-35B-A3B-ROCmFP5-COHERENT-w3.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0xf876efc1c0096319ULL,
     "Qwen3.8-Flash-Next-ROCmFP4-LEAN-w3-00001-of-00003.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0xbac773e5e8b0f264ULL,
     "Qwen3.8-Flash-Next-ROCmFP5-COHERENT-w3-00001-of-00003.gguf"},
    {::superroc::core::ModelFamilyId::kQwen4Exp, 0xc3bb0bb0f5bc14d6ULL,
     "Qwen3.8-Flash-Next-ROCmFP5-FAST-w3-00001-of-00003.gguf"},
};
// One row per model file that passed with its family's tuned switches, which
// are then on by default for it. Passed: prompts of about 3,000 and 11,000
// tokens read at least 15 % faster; the perplexity of the prompt pass at most
// 1.005 times the one without the switches on each of three texts, no value
// that is not finite; no loss beyond chance on at least 128 questions with
// known answers; and the greedy replies that differ read one by one.
// A file is known by its storage layout and by the two names in its header,
// all three equal: models that are stored alike can still differ in how much a
// rounding costs them. BTL-4 is stored almost like KAT-Coder, which passed, and
// lost 5 of 128 answers without winning one.
// `extra` is set before the family's switches: a file that passed with a part
// of them holds the other part back with it (empty: none).
struct PassedFileRow {
  ::superroc::core::ModelFamilyId family;
  std::uint64_t layout;
  std::string_view name;  // general.name
  std::string_view base;  // general.base_model.0.name, empty when it has none
  std::string_view extra_key = {};
  std::string_view extra_value = {};
};
constexpr PassedFileRow kPassedFiles[] = {
    // KAT-Coder-V2.5-Dev-Abliterated-MTPq8-Q4_0_ROCMFP4_STRIX_LEAN.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x559160191797f1ceULL,
     "Merged", "KAT Coder V2.5 Dev"},
    // Cyber-Tiel-Coder-35B-A3B-MTP-Q4_0_ROCMFP4_STRIX_LEAN.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x559160191797f1ceULL,
     "Huihui Ornith 1.5 35B A3B Abliterated", "Ornith 1.5 35B A3B"},
    // Agents-A1-Uncensored-MTPq8-Q4_0_ROCMFP4_STRIX_LEAN.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x559160191797f1ceULL,
     "Huihui Agents A1 Abliterated", ""},
    // Ornith-1.5-35B-A3B-Q4_0_ROCMFP4_LEAN-v1.gguf, the experts only: with the
    // mixers too the perplexity was 1.0053 times.
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x369778c20c736c65ULL,
     "Ornith-1.5-35B", "", "SUPERROC_MOE_F16_MIXERS", "0"},
    // KAT-Coder-V2.5-Dev-Q4_0_ROCMFP4_STRIX-MTP.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x89ca99920e93e311ULL,
     "KAT Coder V2.5 Dev", "Qwen3.6 35B A3B"},
    // Nex-N2.5-mini-Q4_0-ROCmFP4-STRIX_LEAN.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x354049eda9e025a1ULL,
     "Nex-N2.5-mini", ""},
    // MiniCPM-V-4.7-35B-A3B-ROCmFP4-LEAN-Q6K-trunk.gguf
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x663b33972363c49bULL,
     "35a3_hf_v47_0923", ""},
    // agents-a1-abl-mtp-STRIX_LEAN-noimat-qwen35moe-v1.gguf, an unpublished
    // build with other types for the recurrent matrices
    {::superroc::core::ModelFamilyId::kQwen35Moe, 0x0ba57c4132cbdca1ULL,
     "Huihui Agents A1 Abliterated", ""},
};

// The row of a file. `layout_only`, when given, says whether a row differs from
// the file in its names alone.
const PassedFileRow* PassedFile(std::string_view arch, std::uint64_t layout,
                                std::string_view name, std::string_view base,
                                bool* layout_only = nullptr) {
  const ::superroc::core::ModelFamily* family =
      ::superroc::core::FindModelFamily(arch);
  const PassedFileRow* found = nullptr;
  bool same_layout = false;
  for (const PassedFileRow& row : kPassedFiles) {
    if (family == nullptr || row.family != family->id || row.layout != layout) {
      continue;
    }
    same_layout = true;
    if (row.name == name && row.base == base) {
      found = &row;
    }
  }
  if (layout_only != nullptr) {
    *layout_only = same_layout && found == nullptr;
  }
  return found;
}

std::string HeaderString(const ::superroc::core::GgufReader& reader,
                         const char* key) {
  return std::string(reader.GetMetadataString(key).value_or(""));
}
constexpr const char* kModelNameKey = "general.name";
constexpr const char* kBaseNameKey = "general.base_model.0.name";
}  // namespace

std::uint64_t StorageLayoutId(
    const std::vector<std::pair<std::string, std::string>>& name_and_type) {
  std::set<std::string> lines;
  for (const auto& [name, type] : name_and_type) {
    std::string role;
    std::size_t begin = 0;
    while (begin <= name.size()) {
      std::size_t end = name.find('.', begin);
      if (end == std::string::npos) {
        end = name.size();
      }
      const std::string_view part(name.data() + begin, end - begin);
      const bool number =
          !part.empty() && std::all_of(part.begin(), part.end(), [](char c) {
            return c >= '0' && c <= '9';
          });
      role += (role.empty() && begin == 0 ? "" : ".");
      role += number ? std::string("N") : std::string(part);
      begin = end + 1;
    }
    lines.insert(role + "=" + type);
  }
  std::uint64_t hash = 14695981039346656037ULL;  // FNV-1a, 64 bits
  for (const std::string& line : lines) {
    for (const char c : line + "\n") {
      hash ^= static_cast<unsigned char>(c);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

std::string LayoutIdText(std::uint64_t id) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[static_cast<std::size_t>(i)] = kHex[id & 0xFU];
    id >>= 4U;
  }
  return out;
}

std::vector<std::uint64_t> FamilyCheckedLayouts(std::string_view arch) {
  std::vector<std::uint64_t> out;
  if (const ::superroc::core::ModelFamily* family =
          ::superroc::core::FindModelFamily(arch)) {
    for (const CheckedLayoutRow& row : kCheckedLayouts) {
      if (row.family == family->id) {
        out.push_back(row.layout);
      }
    }
  }
  return out;
}

std::optional<std::string> RecipeSetting(
    const std::optional<std::string>& flag) {
  if (flag.has_value()) {
    return flag;
  }
  if (const char* env = ::superroc::core::GetEnv("SUPERROC_RECIPE")) {
    return std::string(env);
  }
  return std::nullopt;
}

RecipeChoice ParseRecipeChoice(const std::optional<std::string>& value) {
  RecipeChoice choice;
  if (!value.has_value() || *value == "family") {
    choice.kind = RecipeKind::kFamily;
    choice.by_default = !value.has_value();
  } else if (value->empty() || *value == "off") {
    choice.kind = RecipeKind::kOff;
  } else if (*value == "tuned") {
    choice.kind = RecipeKind::kTuned;
  } else {
    choice.kind = RecipeKind::kFile;
    choice.file = *value;
    choice.by_default = true;  // a recipe file does not ask for them by name
  }
  return choice;
}

RecipeChoice SettleAutoRecipe(RecipeChoice choice,
                              const std::optional<std::string>& model) {
  std::error_code code;
  if (choice.kind == RecipeKind::kFile && choice.file == "auto" &&
      model.has_value() && !model->empty() &&
      !std::filesystem::exists(AutoRecipePathFor(*model), code) &&
      HasTune(*model)) {
    choice.kind = RecipeKind::kFamily;
  }
  return choice;
}

std::optional<std::string> ReadModelArchitecture(const std::string& model_path,
                                                 std::string* err) {
  std::string reason;
  const std::unique_ptr<::superroc::core::GgufReader> reader =
      ::superroc::core::GgufReader::OpenFile(
          model_path, &reason,
          ::superroc::core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    if (err != nullptr) {
      *err = reason.empty() ? "cannot read '" + model_path + "'" : reason;
    }
    return std::nullopt;
  }
  const std::optional<std::string_view> arch =
      reader->GetMetadataString("general.architecture");
  if (!arch.has_value() || arch->empty()) {
    if (err != nullptr) {
      *err = "'" + model_path + "' has no general.architecture";
    }
    return std::nullopt;
  }
  return std::string(*arch);
}

namespace {
// Flint: a file whose attention matrices are ROCmFP5 where a checked file has
// Q8_0 runs the same family switches; those matrices take their own launches.
// Returns the layout with those matrices counted as Q8_0.
std::uint64_t RecipeLayoutId(
    std::string_view arch,
    const std::vector<std::pair<std::string, std::string>>& name_and_type,
    std::uint64_t layout) {
  const ::superroc::core::ModelFamily* family =
      ::superroc::core::FindModelFamily(arch);
  if (family == nullptr ||
      family->id != ::superroc::core::ModelFamilyId::kFlint) {
    return layout;
  }
  const std::string_view fp5 =
      ::superroc::core::ToString(::superroc::core::GgmlType::kQ5_0_ROCMFP5);
  std::vector<std::pair<std::string, std::string>> as_q8 = name_and_type;
  bool any = false;
  for (auto& [name, type] : as_q8) {
    if (type != fp5 || !name.starts_with("blk.")) {
      continue;
    }
    const std::size_t dot = name.find('.', 4);
    if (dot == std::string::npos) {
      continue;
    }
    const std::string_view role = std::string_view(name).substr(dot + 1);
    if (role == "attn_q.weight" || role == "attn_k.weight" ||
        role == "attn_v.weight" || role == "attn_output.weight") {
      type = std::string(
          ::superroc::core::ToString(::superroc::core::GgmlType::kQ8_0));
      any = true;
    }
  }
  return any ? StorageLayoutId(as_q8) : layout;
}
}  // namespace

std::optional<ModelHeaderFacts> ReadModelHeaderFacts(
    const std::string& model_path, std::string* err) {
  std::string reason;
  const std::unique_ptr<::superroc::core::GgufReader> reader =
      ::superroc::core::GgufReader::OpenFile(
          model_path, &reason,
          ::superroc::core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    if (err != nullptr) {
      *err = reason.empty() ? "cannot read '" + model_path + "'" : reason;
    }
    return std::nullopt;
  }
  const std::optional<std::string_view> arch =
      reader->GetMetadataString("general.architecture");
  if (!arch.has_value() || arch->empty()) {
    if (err != nullptr) {
      *err = "'" + model_path + "' has no general.architecture";
    }
    return std::nullopt;
  }
  ModelHeaderFacts facts;
  facts.arch = std::string(*arch);
  std::set<std::string> types;
  std::vector<std::pair<std::string, std::string>> name_and_type;
  for (const ::superroc::core::GgufTensorInfo& tensor : reader->GetTensors()) {
    const std::string type(::superroc::core::ToString(tensor.type));
    types.insert(type);
    name_and_type.emplace_back(std::string(tensor.name), type);
  }
  facts.types.assign(types.begin(), types.end());
  facts.tensors = name_and_type.size();
  facts.layout_id = StorageLayoutId(name_and_type);
  facts.recipe_layout_id =
      RecipeLayoutId(facts.arch, name_and_type, facts.layout_id);
  facts.name = HeaderString(*reader, kModelNameKey);
  facts.base_name = HeaderString(*reader, kBaseNameKey);
  return facts;
}

namespace {
/// Sets one switch unless the variable is already set; returns the log line.
std::string SetFamilyEnv(std::string_view name, std::string_view setting,
                         std::map<std::string, std::string>* applied) {
  const std::string key(name);
  const std::string value(setting);
  if (::superroc::core::GetEnv(key.c_str()) != nullptr) {
    return "[recipe] family kept env " + key;
  }
  ::setenv(key.c_str(), value.c_str(), 0);
  if (applied != nullptr) {
    (*applied)[key] = value;
  }
  return "[recipe] family env " + key + "=" + value;
}
}  // namespace

std::vector<std::string> ApplyFamilyEnv(
    std::string_view arch, bool tuned,
    std::map<std::string, std::string>* applied, std::uint64_t layout) {
  std::vector<std::string> log;
  for (const FamilySwitch& sw : FamilySwitches(arch, layout)) {
    if (sw.tier == kTuned && !tuned) {
      continue;
    }
    log.push_back(SetFamilyEnv(sw.key, sw.value, applied));
  }
  return log;
}

std::optional<FamilyPrescan> RunFamilyRecipe(const std::string& model,
                                             const RecipeChoice& choice,
                                             std::string_view how_to_apply) {
  const std::optional<ModelHeaderFacts> facts = ReadModelHeaderFacts(model);
  if (!facts.has_value()) {
    return std::nullopt;
  }
  FamilyPrescan result;
  result.model = model;
  result.arch = facts->arch;
  result.layout_id = facts->layout_id;
  if (choice.by_default) {
    const std::string unused = AutoRecipePathFor(model);
    std::error_code code;
    RecipeSpec spec;
    std::string error;
    if (std::filesystem::exists(unused, code) && !code &&
        ParseRecipeFile(unused, &spec, &error) &&
        ModelBasenameMatches(model, spec.model))
      result.log.push_back("[recipe] not used: '" + unused +
                           "' (--recipe auto uses it)");
  }
  bool layout_only = false;
  const PassedFileRow* passed =
      PassedFile(facts->arch, facts->layout_id, facts->name, facts->base_name,
                 &layout_only);
  result.passed = passed != nullptr;
  result.tuned =
      choice.kind == RecipeKind::kTuned || (result.passed && choice.by_default);
  bool has_exact = false;
  for (const FamilySwitch& sw : FamilySwitches(facts->arch)) {
    has_exact = has_exact || sw.tier == kExact;
  }
  const std::vector<std::uint64_t> checked = FamilyCheckedLayouts(facts->arch);
  // A header without tensors has no layout to check (and cannot be served).
  result.layout_checked = !has_exact || facts->tensors == 0 ||
                          std::find(checked.begin(), checked.end(),
                                    facts->recipe_layout_id) != checked.end();
  if (!result.layout_checked) {
    const std::string id = LayoutIdText(facts->layout_id);
    if (choice.by_default) {
      result.held = true;
      result.log.push_back(
          "[recipe] family switches not applied: this file's storage layout (" +
          id + ") was not checked with them (" + std::string(how_to_apply) +
          " applies them)");
      return result;
    }
    result.log.push_back("[recipe] family note: this file's storage layout (" +
                         id + ") was not checked with these switches");
  }
  if (layout_only && choice.by_default) {
    result.log.push_back(
        "[recipe] family note: the tuned switches are the default for another "
        "model that is stored like this one; '" +
        facts->name + "' was not measured with them (--recipe tuned)");
  }
  // First, so that a row can also hold one of the family's switches back.
  if (result.tuned && passed != nullptr && !passed->extra_key.empty()) {
    result.log.push_back(
        SetFamilyEnv(passed->extra_key, passed->extra_value, &result.applied));
  }
  std::vector<std::string> lines = ApplyFamilyEnv(
      facts->arch, result.tuned, &result.applied, facts->layout_id);
  result.log.insert(result.log.end(), lines.begin(), lines.end());
  return result;
}

int RunRecipe(std::span<const char* const> args) {
  std::vector<std::string> tokens;
  for (const char* a : args) {
    tokens.emplace_back(a == nullptr ? "" : a);
  }
  std::string model;
  bool help = tokens.empty();
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const std::string& t = tokens[i];
    if (t == "-h" || t == "--help") {
      help = true;
    } else if ((t == "-m" || t == "--model") && i + 1 < tokens.size()) {
      model = tokens[++i];
    } else if (!t.empty() && t[0] != '-' && model.empty()) {
      model = t;
    } else {
      std::cerr << "Error: unknown argument '" << t << "'\n";
      return 2;
    }
  }
  if (help || model.empty()) {
    std::cout
        << "Usage: superroc recipe <MODEL.gguf>\n\n"
        << "Prints one JSON object: the model's architecture, its tensor\n"
        << "types, and the built-in switches `serve llm` applies to it by\n"
        << "default (exact; tuned too for a file that passed with them) or\n"
        << "with `--recipe tuned`. Reads the file header only.\n";
    return help ? 0 : 2;
  }
  std::string reason;
  const std::unique_ptr<::superroc::core::GgufReader> reader =
      ::superroc::core::GgufReader::OpenFile(
          model, &reason, ::superroc::core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    std::cerr << "Error: "
              << (reason.empty() ? "cannot read the model" : reason) << "\n";
    return 2;
  }
  const std::string arch(
      reader->GetMetadataString("general.architecture").value_or(""));
  json::Value out = json::Value::object();
  out["model"] = BasenameOf(model);
  out["architecture"] = arch;
  out["family_known"] = ::superroc::core::FindModelFamily(arch) != nullptr;
  const std::string name = HeaderString(*reader, kModelNameKey);
  const std::string base_name = HeaderString(*reader, kBaseNameKey);
  out["name"] = name;
  out["base_name"] = base_name;
  // Tensor census by storage type: count, elements and bytes.
  std::map<std::string, std::array<std::uint64_t, 3>> census;
  for (const ::superroc::core::GgufTensorInfo& tensor : reader->GetTensors()) {
    auto& slot = census[std::string(::superroc::core::ToString(tensor.type))];
    slot[0] += 1;
    slot[1] += tensor.ElementCount();
    slot[2] += tensor.size_bytes;
  }
  json::Value types = json::Value::object();
  for (const auto& kv : census) {
    json::Value row = json::Value::object();
    row["tensors"] = static_cast<unsigned long long>(kv.second[0]);
    row["elements"] = static_cast<unsigned long long>(kv.second[1]);
    row["bytes"] = static_cast<unsigned long long>(kv.second[2]);
    types[kv.first] = std::move(row);
  }
  out["tensor_types"] = std::move(types);
  out["tensors"] = static_cast<unsigned long long>(reader->GetTensorCount());
  out["has_mtp_tensors"] = reader->HasMtpTensors();
  out["has_vision_tensors"] = reader->HasVisionTensors();
  // Community "dynamic" quants keep some experts in types the expert
  // kernels do not execute; a model-file load re-encodes exactly these
  // tensors to Q8_0 (the same plan function the load path applies, with
  // this reader opened metadata-only so no repack has run yet).
  json::Value reencoded = json::Value::array();
  const auto reencode_plan =
      ::superroc::core::GgufReader::QwenMoeExpertReencodePlan(*reader);
  for (const auto& item : reencode_plan) {
    reencoded.push_back(std::string(item.name) + ": " +
                        std::string(::superroc::core::ToString(item.from)) +
                        " -> Q8_0");
  }
  out["expert_reencode"] = std::move(reencoded);
  if (!reencode_plan.empty()) {
    std::cerr << "Warning: " << reencode_plan.size()
              << " expert tensor(s) will be re-encoded to Q8_0 at load\n";
  }
  // The file's storage layout and the layouts the exact switches were
  // checked with: `serve` holds the exact switches back for another layout
  // unless --recipe family or tuned asks for them.
  std::vector<std::pair<std::string, std::string>> name_and_type;
  for (const ::superroc::core::GgufTensorInfo& tensor : reader->GetTensors()) {
    name_and_type.emplace_back(
        std::string(tensor.name),
        std::string(::superroc::core::ToString(tensor.type)));
  }
  const std::uint64_t layout = StorageLayoutId(name_and_type);
  const std::uint64_t recipe_layout =
      RecipeLayoutId(arch, name_and_type, layout);
  json::Value exact = json::Value::object();
  json::Value tuned = json::Value::object();
  bool has_exact = false;
  for (const FamilySwitch& sw : FamilySwitches(arch, layout)) {
    (sw.tier == kExact ? exact : tuned)[std::string(sw.key)] =
        std::string(sw.value);
    has_exact = has_exact || sw.tier == kExact;
  }
  bool layout_checked = false;
  json::Value checked = json::Value::array();
  for (const std::uint64_t id : FamilyCheckedLayouts(arch)) {
    checked.push_back(LayoutIdText(id));
    layout_checked = layout_checked || id == recipe_layout;
  }
  out["layout_id"] = LayoutIdText(layout);
  out["checked_layouts"] = std::move(checked);
  out["default_applies_exact"] = has_exact && layout_checked;
  const PassedFileRow* passed = PassedFile(arch, layout, name, base_name);
  out["default_applies_tuned"] = passed != nullptr;
  if (passed != nullptr && !passed->extra_key.empty()) {
    tuned[std::string(passed->extra_key)] = std::string(passed->extra_value);
  }
  out["exact"] = std::move(exact);
  out["tuned"] = std::move(tuned);
  {
    std::string bundle_err;
    Bundle bundle = FindBundle(model, &bundle_err);
    json::Value section = json::Value::object();
    std::string target_path = BundleTargetPath(model);
    if (target_path.empty())
      target_path = model;
    const std::string drafter =
        !bundle.mtp_model.empty()      ? bundle.mtp_model
        : !bundle.dflash_model.empty() ? bundle.dflash_model
        : !bundle.dspark_model.empty() ? bundle.dspark_model
                                       : std::string{};
    section["target"] = target_path;
    section["drafter"] = drafter;
    section["tower"] = bundle.mmproj;
    json::Value notes = json::Value::array();
    if (!bundle_err.empty())
      notes.push_back(bundle_err);
    for (const std::string& note : bundle.notes)
      notes.push_back(note);
    section["notes"] = std::move(notes);
    out["bundle"] = std::move(section);
    const std::string tower =
        bundle.mmproj.empty() ? "none" : BundleCleanText(bundle.mmproj);
    std::cerr << "[bundle] target " << BundleCleanText(target_path) << "\n";
    std::cerr << "[bundle] drafter "
              << (drafter.empty() ? "none" : BundleCleanText(drafter)) << "\n";
    std::cerr << "[bundle] tower " << tower << "\n";
  }
  std::cout << out.dump() << "\n";
  return 0;
}

namespace {
AppliedRecipe& StoredRecipe() {
  static AppliedRecipe stored;
  return stored;
}

struct PrescanSlot {
  bool ran = false;
  std::string file;
  std::vector<std::string> log;
  std::map<std::string, std::string> applied_env;
  std::map<std::string, std::string> applied_files;
};

PrescanSlot& Slot() {
  static PrescanSlot slot;
  return slot;
}

struct FamilySlot {
  bool ran = false;
  FamilyPrescan result;
};

FamilySlot& FamilySlotRef() {
  static FamilySlot slot;
  return slot;
}
}  // namespace

std::optional<FamilyPrescan> TakeFamilyPrescan(const std::string& model) {
  FamilySlot& slot = FamilySlotRef();
  if (!slot.ran || slot.result.model != model) {
    return std::nullopt;
  }
  slot.ran = false;
  return std::move(slot.result);
}

void SetAppliedRecipe(AppliedRecipe recipe) {
  StoredRecipe() = std::move(recipe);
}

const AppliedRecipe& GetAppliedRecipe() {
  return StoredRecipe();
}

std::vector<std::string> TakePrescanLog(
    const std::string& file, std::map<std::string, std::string>* applied_env,
    std::map<std::string, std::string>* applied_files) {
  PrescanSlot& slot = Slot();
  if (!slot.ran || slot.file != file) {
    return {};
  }
  slot.ran = false;
  if (applied_env != nullptr) {
    *applied_env = std::move(slot.applied_env);
    slot.applied_env.clear();
  }
  if (applied_files != nullptr) {
    *applied_files = std::move(slot.applied_files);
    slot.applied_files.clear();
  }
  return std::move(slot.log);
}

std::optional<int> PrescanRecipeEnv(std::span<const char* const> args,
                                    std::string_view engine_version) {
  std::vector<std::string> tokens;
  tokens.reserve(args.size());
  for (const char* a : args) {
    tokens.emplace_back(a == nullptr ? "" : a);
  }
  // `prompt`, `bench` and `chat` load a text model too. They take no
  // --recipe and read no recipe file, but they get the model family's exact
  // switches, so a speed measured there is the speed `serve` runs at.
  // SUPERROC_RECIPE=off turns that off, =tuned adds the tuned tier.
  if (tokens.size() >= 3 &&
      (tokens[1] == "prompt" || tokens[1] == "bench" || tokens[1] == "chat")) {
    const RecipeChoice choice = ParseRecipeChoice(RecipeSetting(std::nullopt));
    if (choice.kind == RecipeKind::kOff) {
      return std::nullopt;
    }
    tokens.erase(tokens.begin(), tokens.begin() + 2);
    const std::optional<std::string> model =
        ScanRawOption(tokens, {"-m", "--model"});
    if (!model.has_value() || model->empty()) {
      return std::nullopt;
    }
    if (const std::optional<FamilyPrescan> family =
            RunFamilyRecipe(*model, choice, "SUPERROC_RECIPE=family")) {
      if (family->held) {
        std::cerr << family->log.front() << "\n";
      } else if (!family->applied.empty()) {
        std::cerr << "[recipe] family " << family->arch << ": "
                  << family->applied.size()
                  << (family->tuned ? " exact and tuned" : " exact")
                  << " switches on (SUPERROC_RECIPE=off for none)\n";
      }
    }
    return std::nullopt;
  }
  // Only `serve ... llm` takes --recipe: `serve` must be the command (the
  // first argument, as main dispatches it) and `llm` its subcommand. Other
  // serve subcommands never export a recipe's variables, and only the llm
  // arguments are scanned, as on the serve path.
  if (tokens.size() < 3 || tokens[1] != "serve") {
    return std::nullopt;
  }
  std::size_t llm_at = 2;
  while (llm_at < tokens.size() && tokens[llm_at] != "llm") {
    ++llm_at;
  }
  if (llm_at == tokens.size()) {
    return std::nullopt;
  }
  tokens.erase(tokens.begin(),
               tokens.begin() + static_cast<std::ptrdiff_t>(llm_at) + 1);
  const std::optional<std::string> model =
      ScanRawOption(tokens, {"-m", "--model"});
  const RecipeChoice choice = SettleAutoRecipe(
      ParseRecipeChoice(RecipeSetting(ScanRawOption(tokens, {"--recipe"}))),
      model);
  if (choice.kind == RecipeKind::kOff) {
    return std::nullopt;
  }
  if (choice.kind == RecipeKind::kFile) {
    std::string path = choice.file;
    if (path == "auto") {
      if (!model.has_value() || model->empty()) {
        return std::nullopt;  // The serve path reports the missing --model.
      }
      path = AutoRecipePathFor(*model);
    }
    RecipeSpec spec;
    std::string err;
    if (!ParseRecipeFile(path, &spec, &err)) {
      std::cerr << "Error: " << err << "\n";
      return 2;
    }
    if (model.has_value() && !model->empty() &&
        !ModelBasenameMatches(*model, spec.model)) {
      std::cerr << "Error: [recipe] model '" << spec.model
                << "' does not match basename of '" << *model << "' in '"
                << path << "'\n";
      return 2;
    }
    PrescanSlot& slot = Slot();
    slot.ran = true;
    slot.file = path;
    slot.applied_env.clear();
    slot.applied_files.clear();
    slot.log = ApplyRecipeEnv(spec, &slot.applied_env, &slot.applied_files);
  }
  // The family's built-in switches come last, so the recipe file's values
  // (set just above) and everything already in the environment win. A model
  // whose header cannot be read gets none here; the serve path reports the
  // model error itself.
  if (model.has_value() && !model->empty()) {
    if (std::optional<FamilyPrescan> result = RunFamilyRecipe(*model, choice)) {
      if (choice.file == "auto") {
        if (std::string line = ApplyTuneTo(*model, engine_version);
            !line.empty()) {
          result->log.push_back(std::move(line));
        }
      }
      FamilySlot& family = FamilySlotRef();
      family.ran = true;
      family.result = std::move(*result);
    }
  }
  return std::nullopt;
}

}  // namespace superroc::cli
