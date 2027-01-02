// Unit tests for superroc-recipe/1 (--recipe): parse/validate
// refusals, env safety, env and command-line precedence, relative file paths.
// CPU only.
// Style follows tests/cli/lfm2_tool_parse_test.cpp: plain main, PASS/FAIL
// lines, nonzero exit on any failure.

#include "src/cli/serve/recipe.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/cli/tune/tune.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/qwen_fp4_f16_gate.hpp"

namespace {

namespace fs = std::filesystem;
using superroc::cli::RecipeMerge;
using superroc::cli::RecipeSpec;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (condition) {
    std::cout << "PASS " << message << "\n";
  } else {
    std::cout << "FAIL " << message << "\n";
    ++failures;
  }
}

bool TestFlag(std::string_view name, bool* takes_value,
              std::string* canonical) {
  // Mirror the llm parser: short spellings resolve to their canonical long
  // name, which is what the recipe checks compare.
  std::string_view canon = name;
  if (name == "-m") {
    canon = "--model";
  } else if (name == "-p") {
    canon = "--port";
  } else if (name == "-i") {
    canon = "--host";
  } else if (name == "-j") {
    canon = "--sessions";
  } else if (name == "-c") {
    canon = "--context";
  } else if (name == "-t") {
    canon = "--temperature";
  } else if (name == "-d") {
    canon = "--draft-tokens";
  } else if (name == "-n") {
    canon = "--max-tokens";
  } else if (name == "-s") {
    canon = "--seed";
  }
  bool takes = false;
  bool known = true;
  if (canon == "--speculative" || canon == "--context" || canon == "--model" ||
      canon == "--draft-tokens" || canon == "--mtp-model" ||
      canon == "--mmproj" || canon == "--dflash-model" ||
      canon == "--dspark-model" || canon == "--cache-disk" ||
      canon == "--trace" || canon == "--draft-policy" || canon == "--think" ||
      canon == "--temperature" || canon == "--max-tokens" ||
      canon == "--reasoning-budget" || canon == "--reasoning-effort" ||
      canon == "--preserve-thinking" || canon == "--chat-template-kwargs" ||
      canon == "--seed" || canon == "--recipe" || canon == "--port" ||
      canon == "--host" || canon == "--sessions" ||
      canon == "--max-connections" || canon == "--max-request-bytes" ||
      canon == "--api-key" || canon == "--api-key-file" ||
      canon == "--served-model-name" || canon == "--max-pending" ||
      canon == "--request-timeout-ms" || canon == "--cache-ram-bytes" ||
      canon == "--log-level") {
    takes = true;
  } else if (canon == "--prompt-lookup" || canon == "--verbose") {
    takes = false;
  } else {
    known = false;
  }
  if (!known) {
    return false;
  }
  if (takes_value != nullptr) {
    *takes_value = takes;
  }
  if (canonical != nullptr) {
    *canonical = std::string(canon);
  }
  return true;
}

fs::path MakeDir(const std::string& tag) {
  fs::path dir = fs::temp_directory_path() / ("recipe_test_" + tag);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void Write(const fs::path& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
  out.close();
  if (!out.good()) {
    Check(false, "write " + path.string());
  }
}

// Parses; on failure records FAIL and returns false.
bool MustParse(const fs::path& path, RecipeSpec* spec) {
  std::string err;
  const bool ok = superroc::cli::ParseRecipeFile(path.string(), spec, &err);
  Check(ok, "parse " + path.filename().string() + (ok ? "" : ": " + err));
  return ok;
}

void TestDflashDrafterFile() {
  // The Qwen4 DFlash2 drafter is an input file a recipe may carry (files).
  const fs::path dir = MakeDir("dflashfile");
  const fs::path drafter = dir / "dflash2.gguf";
  Write(drafter, "x");
  Write(dir / "r.json",
        R"({"schema": "superroc-recipe/1", "model": "main.gguf")"
        R"(, "files": {"SUPERROC_FN_DFLASH_MODEL": "dflash2.gguf"}})");
  RecipeSpec spec;
  if (MustParse(dir / "r.json", &spec)) {
    Check(spec.files.at("SUPERROC_FN_DFLASH_MODEL") == drafter.string(),
          "dflash drafter file resolves against recipe dir");
  }
  fs::remove_all(dir);
}

void TestGoodFile() {
  const fs::path dir = MakeDir("good");
  const fs::path overlay = dir / "sidecar.gguf";
  Write(overlay, "x");
  Write(dir / "sidecar.gguf.mtp", "x");
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "main.gguf")"
      R"(, "env": {"SUPERROC_TAIL_CAPTURE": "64", "LFN_MTP_P_MIN": "0.5", "LING3_MLA_TILE": "1"})"
      R"(, "files": {"SUPERROC_TENSOR_OVERLAY": "sidecar.gguf"})"
      R"(, "file_args": {"--mtp-model": "sidecar.gguf.mtp"})"
      R"(, "args": ["--speculative", "mtp", "--prompt-lookup"])"
      R"(, "context": 131072, "notes": "free"})");
  RecipeSpec spec;
  if (!MustParse(dir / "r.json", &spec)) {
    fs::remove_all(dir);
    return;
  }
  Check(spec.model == "main.gguf", "good model");
  Check(spec.env.at("SUPERROC_TAIL_CAPTURE") == "64", "good env capture");
  Check(spec.env.at("LFN_MTP_P_MIN") == "0.5", "good env pmin");
  Check(spec.env.at("LING3_MLA_TILE") == "1", "good env ling3");
  Check(spec.files.at("SUPERROC_TENSOR_OVERLAY") == overlay.string(),
        "good file resolves against recipe dir");
  Check(spec.file_args.at("--mtp-model") == (dir / "sidecar.gguf.mtp").string(),
        "good file_args resolves against recipe dir");
  Check((spec.args ==
         std::vector<std::string>{"--speculative", "mtp", "--prompt-lookup"}),
        "good args");
  Check(spec.has_context && spec.context == 131072, "good context");
  std::string err;
  Check(superroc::cli::ValidateRecipeForModel(spec, "/m/main.gguf", TestFlag,
                                              &err),
        "good model basename validates");
  fs::remove_all(dir);
}

void MustRefuseFile(const std::string& tag, const std::string& body,
                    const std::string& want) {
  const fs::path dir = MakeDir(tag);
  Write(dir / "sidecar.gguf", "x");
  Write(dir / "r.json", body);
  RecipeSpec spec;
  std::string err;
  const bool ok =
      superroc::cli::ParseRecipeFile((dir / "r.json").string(), &spec, &err);
  Check(!ok, "refuse " + tag + ": parses");
  Check(err.find(want) != std::string::npos,
        "refuse " + tag + ": mentions '" + want + "' (got: " + err + ")");
  fs::remove_all(dir);
}

void TestRefusals() {
  MustRefuseFile("schema", R"({"schema": "nope", "model": "m.gguf"})",
                 "schema");
  MustRefuseFile("noschema", R"({"model": "m.gguf"})", "schema");
  MustRefuseFile("nomodel", R"({"schema": "superroc-recipe/1"})", "model");
  MustRefuseFile(
      "topkey",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "bogus": 1})",
      "unknown key 'bogus'");
  MustRefuseFile(
      "envname",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"PATH": "x"}})",
      "bad env key 'PATH'");
  MustRefuseFile(
      "envlower",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"superroc_x": "1"}})",
      "bad env key");
  MustRefuseFile(
      "envempty",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"SUPERROC_": "1"}})",
      "bad env key");
  MustRefuseFile(
      "envtype",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"LFN_OK": 7}})",
      "must be a string");
  MustRefuseFile(
      "missingfile",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "nope.gguf"}})",
      "does not exist");
  MustRefuseFile(
      "argtype",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "args": [7]})",
      "nonempty strings");
  MustRefuseFile(
      "contexttype",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "context": "big"})",
      "context must be a number");
  MustRefuseFile(
      "contextzero",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "context": 0})",
      "positive integer");
  MustRefuseFile("toplevel", "[1, 2]", "top level must be an object");
  MustRefuseFile("badjson", "{oops", "bad JSON");

  const fs::path dir = MakeDir("model");
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "main.gguf", "args": ["--speculative", "mtp"]})");
  RecipeSpec spec;
  if (!MustParse(dir / "r.json", &spec)) {
    fs::remove_all(dir);
    return;
  }
  std::string err;
  Check(!superroc::cli::ValidateRecipeForModel(spec, "/m/other.gguf", TestFlag,
                                               &err),
        "refuse model mismatch");
  Check(err.find("does not match basename") != std::string::npos,
        "mismatch message (got: " + err + ")");
  Check(!superroc::cli::ValidateRecipeForModel(spec, "", TestFlag, &err),
        "refuse missing model");
  RecipeSpec bad = spec;
  bad.args = {"--nope-flag", "1"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse unknown arg");
  Check(err.find("unknown llm flag '--nope-flag'") != std::string::npos,
        "unknown-arg message (got: " + err + ")");
  bad.args = {"lonely-value"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse value without flag");
  bad.args = {"--recipe", "off"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse --recipe inside args");
  bad.args = {"--speculative"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse flag without value");
  // Round 2: a recipe ships next to the model, so args must never carry a
  // host path. File-taking flags belong in file_args ...
  bad.args = {"--speculative", "mtp", "--mtp-model", "mtp.gguf"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse file flag in args");
  Check(err.find("belongs in file_args") != std::string::npos,
        "file-flag message (got: " + err + ")");
  bad.args = {"--mmproj", "mmproj.gguf"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse mmproj in args");
  // ... and no args value may be an absolute path, inline or separate.
  bad.args = {"--speculative", "mtp", "--draft-policy", "/etc/policy"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse absolute path value in args");
  Check(err.find("belongs in file_args") != std::string::npos,
        "abs-path message (got: " + err + ")");
  bad.args = {"--speculative=/abs/mtp"};
  Check(!superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse inline absolute path in args");
  // Relative values on non-file flags stay legal.
  bad.args = {"--speculative", "mtp", "--think", "off"};
  Check(superroc::cli::ValidateRecipeForModel(bad, "/m/main.gguf", TestFlag,
                                              &err),
        "relative values pass");
  fs::remove_all(dir);
}

void TestFileArgsRefusals() {
  // file_args keys must be llm model/file options; values must exist.
  MustRefuseFile(
      "fileargs-type",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": ["--mtp-model"]})",
      "must be an object");
  MustRefuseFile(
      "fileargs-flag",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--speculative": "x.gguf"}})",
      "bad file_args flag '--speculative'");
  MustRefuseFile(
      "fileargs-missing",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "nope.gguf"}})",
      "does not exist");
  MustRefuseFile(
      "fileargs-empty",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": ""}})",
      "nonempty path string");
}

void MustRefuseArgs(const std::string& tag,
                    const std::vector<std::string>& args,
                    const std::string& want) {
  RecipeSpec spec;
  spec.file = "test-" + tag;
  spec.model = "main.gguf";
  spec.args = args;
  std::string err;
  Check(!superroc::cli::ValidateRecipeForModel(spec, "/m/main.gguf", TestFlag,
                                               &err),
        "refuse " + tag);
  Check(err.find(want) != std::string::npos,
        "refuse " + tag + " mentions '" + want + "' (got: " + err + ")");
}

void TestLauncherOwnedRefusals() {
  // Launcher-owned flags stay with the command line, in either spelling.
  MustRefuseArgs("port-long", {"--port", "1"}, "--port");
  MustRefuseArgs("port-short", {"-p", "1"}, "--port");
  MustRefuseArgs("host", {"--host", "x"}, "--host");
  MustRefuseArgs("api-key", {"--api-key", "k"}, "--api-key");
  MustRefuseArgs("api-key-file", {"--api-key-file", "k"}, "--api-key-file");
  MustRefuseArgs("model", {"--model", "m"}, "--model");
  MustRefuseArgs("model-short", {"-m", "m"}, "--model");
  MustRefuseArgs("served-name", {"--served-model-name", "x"},
                 "--served-model-name");
  MustRefuseArgs("recipe", {"--recipe", "off"}, "--recipe");
  MustRefuseArgs("trace", {"--trace", "t"}, "--trace");
  MustRefuseArgs("cache-disk", {"--cache-disk", "d"}, "--cache-disk");
  MustRefuseArgs("sessions", {"--sessions", "1"}, "--sessions");
  MustRefuseArgs("max-connections", {"--max-connections", "1"},
                 "--max-connections");
  // Only the listed tuning options pass: limits, timeouts, cache budgets and
  // logging stay with the command line, in either spelling.
  const std::string owned = "only the command line may set";
  MustRefuseArgs("max-pending", {"--max-pending", "1"}, owned);
  MustRefuseArgs("request-timeout", {"--request-timeout-ms", "1"}, owned);
  MustRefuseArgs("cache-ram", {"--cache-ram-bytes", "1"}, owned);
  MustRefuseArgs("max-tokens", {"--max-tokens", "1"}, owned);
  MustRefuseArgs("max-tokens-short", {"-n", "1"}, "--max-tokens");
  MustRefuseArgs("max-tokens-inline", {"--max-tokens=1"}, owned);
  MustRefuseArgs("log-level", {"--log-level", "debug"}, owned);
  MustRefuseArgs("verbose", {"--verbose"}, owned);
  MustRefuseArgs("after-allowed", {"--prompt-lookup", "--max-pending", "1"},
                 "--max-pending");
  // --context has its own `context` field; the error says so.
  MustRefuseArgs("context", {"--context", "1"}, "--context");
  {
    RecipeSpec spec;
    spec.file = "test-context-msg";
    spec.model = "main.gguf";
    spec.args = {"--context", "1"};
    std::string err;
    Check(!superroc::cli::ValidateRecipeForModel(spec, "/m/main.gguf", TestFlag,
                                                 &err),
          "refuse --context message");
    Check(err.find("use the recipe's `context` field") != std::string::npos,
          "context error names the field (got: " + err + ")");
  }
  // file_args with a launcher-owned flag refuses, naming the flag.
  MustRefuseFile(
      "fileargs-trace",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--trace": "t"}})",
      "--trace");
  // Launcher-owned env is refused at parse time.
  MustRefuseFile(
      "env-host",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"SUPERROC_HOST": "x"}})",
      "SUPERROC_HOST");
  // Host paths refuse: absolute paths, `..` components, directories.
  MustRefuseFile(
      "files-dotdot",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "../x"}})",
      "..");
  MustRefuseFile(
      "files-abs",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "/abs/x"}})",
      "absolute");
  MustRefuseFile(
      "fileargs-dotdot",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "../x.gguf"}})",
      "..");
  {
    const fs::path dir = MakeDir("dirref");
    fs::create_directories(dir / "sub");
    Write(
        dir / "r.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_SOME_DIR": "sub"}})");
    RecipeSpec spec;
    std::string err;
    const bool ok =
        superroc::cli::ParseRecipeFile((dir / "r.json").string(), &spec, &err);
    Check(!ok, "refuse directory: parses");
    Check(err.find("regular file") != std::string::npos,
          "refuse directory mentions regular file (got: " + err + ")");
    fs::remove_all(dir);
  }
  // A flag with an inline value refuses.
  MustRefuseArgs("flag-value", {"--prompt-lookup=1"}, "takes no value");
}

void TestSymlinkAndNegative() {
  // A symlink to a regular file is accepted; negative numbers are values.
  const fs::path dir = MakeDir("link");
  Write(dir / "real.gguf", "x");
  std::error_code ec;
  fs::create_symlink(dir / "real.gguf", dir / "link.gguf", ec);
  Check(!ec, "symlink created");
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "link.gguf"}})");
  RecipeSpec spec;
  if (MustParse(dir / "r.json", &spec)) {
    Check(spec.files.at("SUPERROC_TENSOR_OVERLAY") ==
              (dir / "link.gguf").string(),
          "symlink to a regular file resolves");
  }
  fs::remove_all(dir);
  {
    // A link may not lead out of the recipe's folder ...
    const fs::path outer = MakeDir("linkout");
    const fs::path inner = outer / "model";
    fs::create_directories(inner);
    Write(outer / "secret.gguf", "x");
    std::error_code link_ec;
    fs::create_symlink(outer / "secret.gguf", inner / "leak.gguf", link_ec);
    Check(!link_ec, "outside symlink created");
    for (
        const char* body :
        {R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "leak.gguf"}})",
         R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "leak.gguf"}})"}) {
      Write(inner / "r.json", body);
      RecipeSpec leak;
      std::string err;
      Check(!superroc::cli::ParseRecipeFile((inner / "r.json").string(), &leak,
                                            &err) &&
                err.find("resolves outside the recipe's folder") !=
                    std::string::npos,
            "a sidecar link out of the folder is refused (got: " + err + ")");
    }
    // ... except from a Hugging Face cache snapshot into its own repository's
    // blobs, which is how that cache stores every file.
    const fs::path repo = outer / "models--org--name";
    const fs::path snapshot = repo / "snapshots" / "abc123";
    fs::create_directories(snapshot);
    fs::create_directories(repo / "blobs");
    Write(repo / "blobs" / "0f0f", "x");
    fs::create_symlink(fs::path("../../blobs/0f0f"), snapshot / "overlay.gguf",
                       link_ec);
    Check(!link_ec, "cache symlink created");
    Write(
        snapshot / "r.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "overlay.gguf"}})");
    RecipeSpec cached;
    Check(MustParse(snapshot / "r.json", &cached) &&
              cached.files.count("SUPERROC_TENSOR_OVERLAY") == 1,
          "a cache snapshot link into its repository's blobs is accepted");
    fs::create_symlink(outer / "secret.gguf", snapshot / "leak.gguf", link_ec);
    Write(
        snapshot / "r2.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "leak.gguf"}})");
    RecipeSpec escaped;
    std::string err;
    Check(!superroc::cli::ParseRecipeFile((snapshot / "r2.json").string(),
                                          &escaped, &err) &&
              err.find("resolves outside the recipe's folder") !=
                  std::string::npos,
          "a cache snapshot link out of its repository is refused");
    fs::remove_all(outer);
  }
  for (const std::vector<std::string> args :
       {std::vector<std::string>{"--seed", "-1"},
        std::vector<std::string>{"--reasoning-budget", "-1"}}) {
    RecipeSpec neg;
    neg.file = "test-neg";
    neg.model = "main.gguf";
    neg.args = args;
    std::string err;
    Check(superroc::cli::ValidateRecipeForModel(neg, "/m/main.gguf", TestFlag,
                                                &err),
          "negative value validates for " + args[0] +
              (err.empty() ? "" : ": " + err));
  }
}

void TestCanonicalMerge() {
  // Canonical matching: recipe `-t 0` loses to command-line `--temperature`.
  RecipeSpec spec;
  spec.file = "test";
  spec.args = {"-t", "0"};
  const RecipeMerge got = superroc::cli::MergeRecipeArgs(
      spec, {"llm", "-m", "m.gguf", "--temperature", "1"}, TestFlag);
  Check(got.error.empty(), "canonical merge clean");
  Check(got.extra.empty(), "canonical merge appends nothing");
  Check(got.log.size() == 1 &&
            got.log[0] == "[recipe] kept command-line --temperature",
        "canonical merge keeps the command line");
  // A flag the recipe repeats is still one flag: the command line's short
  // spelling keeps every copy out, and without it the copies stay in order.
  RecipeSpec twice;
  twice.file = "test";
  twice.model = "main.gguf";
  twice.args = {"--draft-tokens", "5", "--draft-tokens", "9"};
  std::string err;
  Check(superroc::cli::ValidateRecipeForModel(twice, "/m/main.gguf", TestFlag,
                                              &err),
        "repeated flag validates" + (err.empty() ? "" : ": " + err));
  const RecipeMerge kept = superroc::cli::MergeRecipeArgs(
      twice, {"llm", "-m", "m.gguf", "-d", "3"}, TestFlag);
  Check(kept.error.empty() && kept.extra.empty(),
        "repeated flag loses to the command line");
  const RecipeMerge both =
      superroc::cli::MergeRecipeArgs(twice, {"llm", "-m", "m.gguf"}, TestFlag);
  Check(both.extra == std::vector<std::string>{"--draft-tokens", "5",
                                               "--draft-tokens", "9"},
        "repeated flag keeps its order");
}

void TestThinkingFlagsMerge() {
  // The thinking flags fight each other under different names. The command
  // line wins there too, and nothing is dropped that can stand beside it.
  struct Case {
    std::vector<std::string> cmdline;
    std::vector<std::string> recipe;
    std::vector<std::string> kept;
  };
  const std::string strength = R"({"reasoning_strength":"high"})";
  for (const auto& [cmdline, recipe, kept] : std::vector<Case>{
           {{}, {"--reasoning-effort", "low"}, {"--reasoning-effort", "low"}},
           {{"--think", "off"}, {"--reasoning-effort", "low"}, {}},
           {{"--think=off"},
            {"--think", "on", "--reasoning-effort", "low"},
            {}},
           {{"--think", "on"},
            {"--reasoning-effort", "low"},
            {"--reasoning-effort", "low"}},
           {{"--reasoning-effort", "high"}, {"--think", "off"}, {}},
           {{"--reasoning-effort", "high"},
            {"--chat-template-kwargs", strength},
            {}},
           {{"--think", "off"},
            {"--chat-template-kwargs", strength},
            {"--chat-template-kwargs", strength}},
           {{"--chat-template-kwargs", R"({"enable_thinking":false})"},
            {"--think", "on"},
            {}},
           {{"--chat-template-kwargs", R"({"reasoning_effort":"high"})"},
            {"--reasoning-effort", "low"},
            {}},
           {{"--chat-template-kwargs", R"({"enable_thinking":true})"},
            {"--reasoning-effort", "low"},
            {"--reasoning-effort", "low"}},
           {{"--think", "off"},
            {"--reasoning-budget", "64"},
            {"--reasoning-budget", "64"}},
       }) {
    RecipeSpec spec;
    spec.file = "test";
    spec.args = recipe;
    std::vector<std::string> argv{"llm", "-m", "m.gguf"};
    argv.insert(argv.end(), cmdline.begin(), cmdline.end());
    const RecipeMerge got =
        superroc::cli::MergeRecipeArgs(spec, argv, TestFlag);
    const std::string label =
        (cmdline.empty() ? std::string("no flag") : cmdline[0]) + " beside " +
        recipe[0] + " " + recipe[1];
    Check(got.error.empty() && got.extra == kept, "thinking flags: " + label);
    Check(!got.log.empty(), "thinking flags are reported: " + label);
  }
}

void TestAppliedSubset() {
  // The /props record holds only what took effect: keys actually set, tokens
  // actually appended (not kept).
  ::setenv("SUPERROC_RECIPE_TEST_KEPT", "preset", 1);
  ::unsetenv("SUPERROC_RECIPE_TEST_NEW");
  RecipeSpec spec;
  spec.file = "test";
  spec.env = {{"SUPERROC_RECIPE_TEST_KEPT", "recipe"},
              {"SUPERROC_RECIPE_TEST_NEW", "recipe"}};
  std::map<std::string, std::string> applied_env, applied_files;
  superroc::cli::ApplyRecipeEnv(spec, &applied_env, &applied_files);
  Check(applied_env.size() == 1 &&
            applied_env.count("SUPERROC_RECIPE_TEST_NEW") == 1,
        "applied env holds only the set key");
  Check(applied_files.empty(), "no applied files");
  ::unsetenv("SUPERROC_RECIPE_TEST_KEPT");
  ::unsetenv("SUPERROC_RECIPE_TEST_NEW");
  RecipeSpec merge_spec;
  merge_spec.file = "test";
  merge_spec.args = {"--speculative", "mtp", "--prompt-lookup"};
  const RecipeMerge got = superroc::cli::MergeRecipeArgs(
      merge_spec, {"llm", "-m", "m.gguf", "--speculative", "off"}, TestFlag);
  Check(got.error.empty(), "applied merge clean");
  Check((got.extra == std::vector<std::string>{"--prompt-lookup"}),
        "applied args hold only appended tokens");
}

void TestFileArgsMerge() {
  // file_args append `<flag> <abs path>` unless the command line has the
  // flag; the command line wins, logged like the other args.
  const fs::path dir = MakeDir("famerge");
  Write(dir / "mtp.gguf", "x");
  Write(dir / "r.json", R"({"schema": "superroc-recipe/1", "model": "m.gguf")"
                        R"(, "file_args": {"--mtp-model": "mtp.gguf"}})");
  RecipeSpec spec;
  if (!MustParse(dir / "r.json", &spec)) {
    fs::remove_all(dir);
    return;
  }
  const std::string want = (dir / "mtp.gguf").string();
  const RecipeMerge appended =
      superroc::cli::MergeRecipeArgs(spec, {"llm", "-m", "m.gguf"}, TestFlag);
  Check(appended.error.empty(), "file_args merge clean");
  Check((appended.extra == std::vector<std::string>{"--mtp-model", want}),
        "file_args appends flag plus abs path");
  Check(appended.log.size() == 1 &&
            appended.log[0] == "[recipe] arg --mtp-model " + want,
        "file_args applied line");
  const RecipeMerge kept = superroc::cli::MergeRecipeArgs(
      spec, {"llm", "-m", "m.gguf", "--mtp-model", "/other/mtp.gguf"},
      TestFlag);
  Check(kept.error.empty(), "file_args kept clean");
  Check(kept.extra.empty(), "command-line file flag wins");
  Check(kept.log.size() == 1 &&
            kept.log[0] == "[recipe] kept command-line --mtp-model",
        "file_args kept line");
  fs::remove_all(dir);
}

void TestEnvPrecedence() {
  // A variable set beforehand wins: kept, not overwritten.
  ::setenv("SUPERROC_RECIPE_TEST_A", "preset", 1);
  ::unsetenv("SUPERROC_RECIPE_TEST_B");
  RecipeSpec spec;
  spec.file = "test";
  spec.env = {{"SUPERROC_RECIPE_TEST_A", "recipe"},
              {"SUPERROC_RECIPE_TEST_B", "recipe"}};
  const std::vector<std::string> log = superroc::cli::ApplyRecipeEnv(spec);
  Check(::superroc::core::GetEnv("SUPERROC_RECIPE_TEST_A") != nullptr &&
            std::string(::superroc::core::GetEnv("SUPERROC_RECIPE_TEST_A")) ==
                "preset",
        "preset env wins");
  Check(::superroc::core::GetEnv("SUPERROC_RECIPE_TEST_B") != nullptr &&
            std::string(::superroc::core::GetEnv("SUPERROC_RECIPE_TEST_B")) ==
                "recipe",
        "unset env applied");
  Check(log.size() == 2, "two env log lines");
  if (log.size() == 2) {
    Check(log[0] == "[recipe] kept env SUPERROC_RECIPE_TEST_A",
          "kept line (got: " + log[0] + ")");
    Check(log[1] == "[recipe] env SUPERROC_RECIPE_TEST_B=recipe",
          "applied line (got: " + log[1] + ")");
  }
  ::unsetenv("SUPERROC_RECIPE_TEST_A");
  ::unsetenv("SUPERROC_RECIPE_TEST_B");
}

void TestCmdlinePrecedence() {
  RecipeSpec spec;
  spec.file = "test";
  spec.args = {"--speculative", "mtp", "--prompt-lookup"};
  spec.has_context = true;
  spec.context = 131072;
  // Command line already sets --speculative and --context: both kept.
  const RecipeMerge got = superroc::cli::MergeRecipeArgs(
      spec, {"llm", "-m", "m.gguf", "--speculative", "off", "--context=8"},
      TestFlag);
  Check(got.error.empty(), "merge keeps clean");
  Check((got.extra == std::vector<std::string>{"--prompt-lookup"}),
        "merge appends only the absent switch");
  Check(got.log.size() == 3, "three merge lines");
  if (got.log.size() == 3) {
    Check(got.log[0] == "[recipe] kept command-line --speculative",
          "kept flag (got: " + got.log[0] + ")");
    Check(got.log[1] == "[recipe] arg --prompt-lookup",
          "applied switch (got: " + got.log[1] + ")");
    Check(got.log[2] == "[recipe] kept command-line --context",
          "kept context (got: " + got.log[2] + ")");
  }
  // Nothing on the command line: everything appended.
  const RecipeMerge all =
      superroc::cli::MergeRecipeArgs(spec, {"llm", "-m", "m.gguf"}, TestFlag);
  Check(all.error.empty(), "merge appends clean");
  Check((all.extra == std::vector<std::string>{"--speculative", "mtp",
                                               "--prompt-lookup", "--context",
                                               "131072"}),
        "merge appends flag, switch, context");
  if (all.log.size() == 3) {
    Check(all.log[0] == "[recipe] arg --speculative mtp",
          "arg line (got: " + all.log[0] + ")");
    Check(all.log[1] == "[recipe] arg --prompt-lookup",
          "switch line (got: " + all.log[1] + ")");
    Check(all.log[2] == "[recipe] arg --context 131072",
          "context line (got: " + all.log[2] + ")");
  } else {
    Check(false, "three applied lines");
  }
}

void TestRelativeFiles() {
  // Relative file values resolve against the recipe's directory.
  const fs::path dir = MakeDir("rel");
  const fs::path sub = dir / "sub";
  fs::create_directories(sub);
  Write(sub / "overlay.gguf", "x");
  Write(dir / "r.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf")"
        R"(, "files": {"SUPERROC_TENSOR_OVERLAY": "sub/overlay.gguf"}})");
  RecipeSpec spec;
  if (!MustParse(dir / "r.json", &spec)) {
    fs::remove_all(dir);
    return;
  }
  const std::string want = (sub / "overlay.gguf").string();
  Check(spec.files.at("SUPERROC_TENSOR_OVERLAY") == want, "relative resolves");
  ::unsetenv("SUPERROC_TENSOR_OVERLAY");
  const std::vector<std::string> log = superroc::cli::ApplyRecipeEnv(spec);
  Check(log.size() == 1, "one file log line");
  if (!log.empty()) {
    Check(log[0] == "[recipe] file SUPERROC_TENSOR_OVERLAY=" + want,
          "file line (got: " + log[0] + ")");
  }
  Check(::superroc::core::GetEnv("SUPERROC_TENSOR_OVERLAY") != nullptr &&
            std::string(::superroc::core::GetEnv("SUPERROC_TENSOR_OVERLAY")) ==
                want,
        "file exported absolute");
  ::unsetenv("SUPERROC_TENSOR_OVERLAY");
  fs::remove_all(dir);
}

void TestOverlayFileList() {
  // A ';'-separated overlay list: every piece is checked like one path and
  // resolved to an absolute path of its own.
  const fs::path dir = MakeDir("overlaylist");
  Write(dir / "a.gguf", "x");
  Write(dir / "b.gguf", "x");
  Write(dir / "r.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf")"
        R"(, "files": {"SUPERROC_TENSOR_OVERLAY": "a.gguf;b.gguf"}})");
  RecipeSpec spec;
  if (MustParse(dir / "r.json", &spec)) {
    const std::string want =
        (dir / "a.gguf").string() + ";" + (dir / "b.gguf").string();
    Check(spec.files.at("SUPERROC_TENSOR_OVERLAY") == want,
          "overlay list resolves piece by piece");
  }
  // A trailing ';' adds no piece: the value resolves like the single file.
  Write(dir / "r1.json",
        R"({"schema": "superroc-recipe/1", "model": "m.gguf")"
        R"(, "files": {"SUPERROC_TENSOR_OVERLAY": "a.gguf;"}})");
  RecipeSpec single;
  if (MustParse(dir / "r1.json", &single)) {
    Check(
        single.files.at("SUPERROC_TENSOR_OVERLAY") == (dir / "a.gguf").string(),
        "overlay list skips an empty piece");
  }
  // One bad piece refuses the whole value, wherever it sits.
  for (
      const auto& [tag, body, want] : {
          std::make_tuple(
              "list-dotdot",
              R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "a.gguf;../x"}})",
              ".."),
          std::make_tuple(
              "list-abs",
              R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "/abs/x;b.gguf"}})",
              "absolute"),
          std::make_tuple(
              "list-missing",
              R"({"schema": "superroc-recipe/1", "model": "m.gguf", "files": {"SUPERROC_TENSOR_OVERLAY": "a.gguf;nope.gguf"}})",
              "does not exist"),
      }) {
    Write(dir / "bad.json", body);
    RecipeSpec refused;
    std::string err;
    const bool ok = superroc::cli::ParseRecipeFile((dir / "bad.json").string(),
                                                   &refused, &err);
    Check(!ok, std::string("refuse overlay ") + tag + ": parses");
    Check(err.find(want) != std::string::npos, std::string("refuse overlay ") +
                                                   tag + ": mentions '" + want +
                                                   "' (got: " + err + ")");
  }
  fs::remove_all(dir);
}

void TestSplitOverlayFiles() {
  using superroc::cli::SplitOverlayFiles;
  Check((SplitOverlayFiles("a.gguf") == std::vector<std::string>{"a.gguf"}),
        "split keeps one file");
  Check((SplitOverlayFiles("a.gguf;b.gguf") ==
         std::vector<std::string>{"a.gguf", "b.gguf"}),
        "split keeps both files in order");
  Check((SplitOverlayFiles("sub/a.gguf") ==
         std::vector<std::string>{"sub/a.gguf"}),
        "split keeps a piece with a folder in it");
  Check((SplitOverlayFiles("a.gguf;;b.gguf;") ==
         std::vector<std::string>{"a.gguf", "b.gguf"}),
        "split drops empty pieces");
  Check(SplitOverlayFiles("").empty(), "split of an empty value");
  Check(SplitOverlayFiles(";").empty(), "split of separators only");
}

void TestRawScan() {
  using superroc::cli::ScanRawOption;
  const std::vector<std::string> args = {
      "serve",         "-i",        "127.0.0.1", "llm", "-m", "m.gguf",
      "--recipe=auto", "--context", "8"};
  Check(ScanRawOption(args, {"--recipe"}) == "auto", "scan --flag=value");
  Check(ScanRawOption(args, {"-m", "--model"}) == "m.gguf", "scan short flag");
  Check(!ScanRawOption(args, {"--missing"}).has_value(), "scan absent");
  // The parser keeps the last occurrence of an option; so does the scan, or a
  // later `--recipe off` would not switch an earlier `--recipe auto` off.
  const std::vector<std::string> twice = {
      "-m", "first.gguf", "--recipe",    "auto",
      "-m", "last.gguf",  "--recipe=off"};
  Check(ScanRawOption(twice, {"--recipe"}) == "off", "scan keeps the last one");
  Check(ScanRawOption(twice, {"-m", "--model"}) == "last.gguf",
        "scan keeps the last model");
  Check(superroc::cli::ScanRawPresent(args, {"-c", "--context"}),
        "scan present with value form");
  Check(!superroc::cli::ScanRawPresent(args, {"--prompt-lookup"}),
        "scan absent flag");
}

// A recipe is downloaded with a model: it may tune the engine, never name a
// program to run or a file to write, and never smuggle a path through `env`.
void TestEnvSafety() {
  const auto recipe = [](const std::string& body) {
    return R"({"schema": "superroc-recipe/1", "model": "m.gguf", )" + body +
           "}";
  };
  for (const char* key : {"SUPERROC_MTP_TF_DUMP", "SUPERROC_MTP_TF_LOGITS",
                          "SUPERROC_MTP_KV_DUMP", "LING3_KDA_CAPTURE",
                          "SUPERROC_HIPBLASLT_PLAN_CACHE", "SUPERROC_FFMPEG",
                          "SUPERROC_FFPROBE", "SUPERROC_EVAL_API_KEY"}) {
    MustRefuseFile(std::string("unsafe_") + key,
                   recipe(std::string(R"("env": {")") + key + R"(": "1"})"),
                   "names a program or an output file");
  }
  // Diagnostic switches change what the server prints, not how a model runs.
  for (const char* key :
       {"LFN_MTP_TRACE", "LFN_PROMPT_DUMP", "SUPERROC_VERIFY_DEBUG",
        "SUPERROC_KVC_TIMING", "LING3_BATCH_PROFILE",
        "SUPERROC_DSPARK_STEP_PROF", "LING3_MTP_VERBOSE", "LFN_MOE_R_CHECK",
        "LING3_KDA_CAPTURE_N"}) {
    MustRefuseFile(std::string("diag_") + key,
                   recipe(std::string(R"("env": {")") + key + R"(": "1"})"),
                   "a diagnostic switch");
  }
  MustRefuseFile("diagfile",
                 recipe(R"("files": {"LFN_MTP_TRACE": "sidecar.gguf"})"),
                 "a diagnostic switch");
  MustRefuseFile("envempty-value",
                 recipe(R"("env": {"SUPERROC_ROUTED_EXPERTS": ""})"),
                 "must be a plain setting");
  MustRefuseFile(
      "toolarge",
      recipe(R"("notes": ")" + std::string((1U << 20) + 1, 'x') + R"(")"),
      "larger than 1 MiB");
  {
    // A name holding a diagnostic word only as part of another word is a
    // setting: CHECKPOINT is not CHECK, CAPTURE alone is not a capture dump.
    const fs::path dir = MakeDir("notdiag");
    Write(
        dir / "r.json",
        recipe(
            R"("env": {"SUPERROC_INPASS_CHECKPOINT": "1", "SUPERROC_TAIL_CAPTURE": "64"})"));
    RecipeSpec spec;
    if (MustParse(dir / "r.json", &spec)) {
      Check(spec.env.count("SUPERROC_INPASS_CHECKPOINT") == 1 &&
                spec.env.count("SUPERROC_TAIL_CAPTURE") == 1,
            "settings that only resemble a diagnostic name are kept");
    }
    // The recipe path itself must be a regular file.
    RecipeSpec none;
    std::string err;
    Check(!superroc::cli::ParseRecipeFile(dir.string(), &none, &err) &&
              err.find("cannot read file") != std::string::npos,
          "a directory is not a recipe (got: " + err + ")");
    fs::remove_all(dir);
  }
  MustRefuseFile("envpath",
                 recipe(R"("env": {"SUPERROC_ROUTED_EXPERTS": "/tmp/x"})"),
                 "must be a plain setting");
  MustRefuseFile("envdot",
                 recipe(R"("env": {"SUPERROC_ROUTED_EXPERTS": ".bashrc"})"),
                 "must be a plain setting");
  MustRefuseFile("envspace",
                 recipe(R"("env": {"SUPERROC_ROUTED_EXPERTS": "7 8"})"),
                 "must be a plain setting");
  MustRefuseFile("envlong",
                 recipe(R"("env": {"SUPERROC_ROUTED_EXPERTS": ")" +
                        std::string(257, '7') + R"("})"),
                 "must be a plain setting");
  MustRefuseFile(
      "envfile",
      recipe(R"("env": {"SUPERROC_TENSOR_OVERLAY": "overlay.gguf"})"),
      "belongs in files");

  const fs::path dir = MakeDir("safety");
  Write(dir / "sidecar.gguf", "x");
  Write(dir / "unsafe.json",
        recipe(R"("files": {"SUPERROC_MTP_TF_DUMP": "sidecar.gguf"})"));
  Write(dir / "notinput.json",
        recipe(R"("files": {"SUPERROC_ROUTED_EXPERTS": "sidecar.gguf"})"));
  RecipeSpec spec;
  std::string err;
  Check(!superroc::cli::ParseRecipeFile((dir / "unsafe.json").string(), &spec,
                                        &err) &&
            err.find("names a program or an output file") != std::string::npos,
        "files refuses an output-file variable: " + err);
  err.clear();
  Check(!superroc::cli::ParseRecipeFile((dir / "notinput.json").string(), &spec,
                                        &err) &&
            err.find("not an input-file variable") != std::string::npos,
        "files refuses a variable that is not an input file: " + err);

  // Plain settings pass; a variable this build does not read is reported and
  // skipped, in env and in files, and is never exported.
  Write(
      dir / "ok.json",
      recipe(
          R"("env": {"SUPERROC_ROUTED_EXPERTS": "7", "LFN_MTP_P_MIN": "0.5", )"
          R"("SUPERROC_INT4_TENSORS": "ffn_gate,ffn_up", )"
          R"("SUPERROC_NOT_A_SETTING": "1"}, )"
          R"("files": {"SUPERROC_TENSOR_OVERLAY": "sidecar.gguf", )"
          R"("SUPERROC_FUTURE_INPUT": "sidecar.gguf"})"));
  ::unsetenv("SUPERROC_ROUTED_EXPERTS");
  ::unsetenv("LFN_MTP_P_MIN");
  ::unsetenv("SUPERROC_INT4_TENSORS");
  ::unsetenv("SUPERROC_TENSOR_OVERLAY");
  ::unsetenv("SUPERROC_NOT_A_SETTING");
  ::unsetenv("SUPERROC_FUTURE_INPUT");
  if (MustParse(dir / "ok.json", &spec)) {
    Check(spec.env.size() == 3 && spec.env.count("SUPERROC_NOT_A_SETTING") == 0,
          "unknown env variable is not kept as env");
    Check(spec.files.size() == 1 &&
              spec.files.count("SUPERROC_FUTURE_INPUT") == 0,
          "unknown files variable is not kept as a file");
    Check(spec.ignored.size() == 2, "both unknown variables are reported");
    const std::vector<std::string> log = superroc::cli::ApplyRecipeEnv(spec);
    bool reported = false;
    for (const std::string& line : log) {
      reported =
          reported || line ==
                          "[recipe] ignored SUPERROC_NOT_A_SETTING (this build "
                          "does not read it)";
    }
    Check(reported, "the startup log names the ignored variable");
    Check(::superroc::core::GetEnv("SUPERROC_NOT_A_SETTING") == nullptr &&
              ::superroc::core::GetEnv("SUPERROC_FUTURE_INPUT") == nullptr,
          "ignored variables are never exported");
    Check(::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") != nullptr,
          "known settings are exported");
  }
  ::unsetenv("SUPERROC_ROUTED_EXPERTS");
  ::unsetenv("LFN_MTP_P_MIN");
  ::unsetenv("SUPERROC_INT4_TENSORS");
  ::unsetenv("SUPERROC_TENSOR_OVERLAY");
  fs::remove_all(dir);
}

void TestPrescan() {
  // Off / missing: no-op. Mismatch: exit 2. Good file: env applied silently.
  ::unsetenv("SUPERROC_ROUTED_EXPERTS");
  const char* off_argv[] = {"superroc", "serve", "llm", "-m", "m.gguf"};
  Check(!superroc::cli::PrescanRecipeEnv({off_argv, 5}).has_value(),
        "prescan off is a no-op");
  const fs::path dir = MakeDir("pre");
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"SUPERROC_ROUTED_EXPERTS": "1"}})");
  const std::string path = (dir / "r.json").string();
  const char* bad_argv[] = {"superroc",   "serve",    "llm",       "-m",
                            "other.gguf", "--recipe", path.c_str()};
  const std::optional<int> refused =
      superroc::cli::PrescanRecipeEnv({bad_argv, 7});
  Check(refused.has_value() && *refused == 2, "prescan refuses mismatch");
  Check(::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") == nullptr,
        "refused prescan applies nothing");
  const char* ok_argv[] = {"superroc", "serve",    "llm",       "-m",
                           "m.gguf",   "--recipe", path.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({ok_argv, 7}).has_value(),
        "prescan applies cleanly");
  Check(::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") != nullptr &&
            std::string(::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS")) ==
                "1",
        "prescan env visible");
  const std::vector<std::string> stashed = superroc::cli::TakePrescanLog(path);
  Check(stashed.size() == 1 &&
            stashed[0] == "[recipe] env SUPERROC_ROUTED_EXPERTS=1",
        "prescan stashes the applied line");
  Check(superroc::cli::TakePrescanLog(path).empty(), "prescan log takes once");
  Check(superroc::cli::TakePrescanLog("other.json").empty(),
        "prescan log mismatched file");
  ::unsetenv("SUPERROC_ROUTED_EXPERTS");
  // Non-serve commands never touch the environment.
  Write(
      dir / "r2.json",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "env": {"SUPERROC_ROUTED_EXPERTS": "2"}})");
  const std::string path2 = (dir / "r2.json").string();
  const char* prompt_argv[] = {"superroc", "prompt", "--recipe", path2.c_str(),
                               "hi"};
  Check(!superroc::cli::PrescanRecipeEnv({prompt_argv, 5}).has_value(),
        "prescan ignores non-serve");
  Check(::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") == nullptr,
        "non-serve prescan applies nothing");
  // `serve` must be the command itself, not a word later on the line.
  const char* eval_argv[] = {"superroc", "eval",   "serve",    "llm",
                             "-m",       "m.gguf", "--recipe", path2.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({eval_argv, 8}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") == nullptr,
        "prescan ignores a command that only mentions serve");
  // A later `--recipe off` wins over an earlier recipe, as in the parser.
  const char* off_last_argv[] = {"superroc",    "serve",    "llm",
                                 "-m",          "m.gguf",   "--recipe",
                                 path2.c_str(), "--recipe", "off"};
  Check(!superroc::cli::PrescanRecipeEnv({off_last_argv, 9}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") == nullptr,
        "prescan honours a later --recipe off");
  // Only the llm subcommand takes --recipe.
  const char* tts_argv[] = {"superroc", "serve",    "tts",        "-m",
                            "m.gguf",   "--recipe", path2.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({tts_argv, 7}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_ROUTED_EXPERTS") == nullptr,
        "prescan ignores serve subcommands other than llm");
  fs::remove_all(dir);
}

// ---- Built-in family switches --------------------------------------------

constexpr std::string_view kKnownKeys[] = {
#include "src/cli/serve/recipe_env_keys.inc"
};

// Runtime variables the build reads by name outside the generated list
// (src/core/diagnostics/gpu_queues.cpp sets and reads the queue cap).
constexpr std::string_view kRuntimeKeys[] = {"GPU_MAX_HW_QUEUES"};

bool KnownKey(std::string_view key) {
  for (const std::string_view known : kRuntimeKeys) {
    if (known == key) {
      return true;
    }
  }
  for (const std::string_view known : kKnownKeys) {
    if (known == key) {
      return true;
    }
  }
  return false;
}

// A GGUF v3 file with one metadata string, general.architecture, and one
// 32-element tensor per entry of `tensor_types` (GGML type ids: 0 = F32,
// 2 = Q4_0, 8 = Q8_0). No entry: no tensors.
void WriteTinyGguf(const fs::path& path, const std::string& arch,
                   const std::vector<std::uint32_t>& tensor_types = {}) {
  std::string bytes = "GGUF";
  const auto put32 = [&](std::uint32_t v) {
    bytes.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const auto put64 = [&](std::uint64_t v) {
    bytes.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const auto put_string = [&](const std::string& text) {
    put64(text.size());
    bytes += text;
  };
  put32(3);  // version
  put64(tensor_types.size());
  put64(1);  // metadata entries
  put_string("general.architecture");
  put32(8);  // string
  put_string(arch);
  // Bytes of 32 elements: F32 4 each; Q4_0 a 2-byte scale and 16 nibble
  // bytes; Q8_0 a 2-byte scale and 32 bytes.
  const auto encoded_bytes = [](std::uint32_t type) -> std::uint64_t {
    return type == 0 ? 128 : (type == 2 ? 18 : 34);
  };
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensor_types.size(); ++i) {
    put_string("t" + std::to_string(i) + ".weight");
    put32(1);   // dimensions
    put64(32);  // elements
    put32(tensor_types[i]);
    put64(offset);
    offset += (encoded_bytes(tensor_types[i]) + 31) / 32 * 32;
  }
  while (bytes.size() % 32 != 0) {
    bytes.push_back('\0');
  }
  bytes.append(offset, '\0');
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  out.close();
  if (!out.good()) {
    Check(false, "write " + path.string());
  }
}

void UnsetFamilyKeys() {
  for (const auto& row : superroc::cli::AllFamilySwitches()) {
    ::unsetenv(std::string(row.second.key).c_str());
  }
}

std::string EnvOr(std::string_view key, const std::string& fallback) {
  const char* value = ::superroc::core::GetEnv(std::string(key).c_str());
  return value == nullptr ? fallback : std::string(value);
}

void TestRaon1FamilyRecipe() {
  using superroc::cli::FamilySwitch;
  using superroc::cli::FamilyTier;
  // The raon1 switches the recipe enables at the tuned tier, in
  // table order: every engine reader treats only "1" ("2" for the two
  // multi-level switches) as on, so a preset "0" keeps its route off.
  const std::vector<std::pair<std::string_view, std::string_view>> want = {
      {"SUPERROC_RAON1_MLA_ABSORB", "1"},
      {"SUPERROC_RAON1_MLA_WIDE", "1"},
      {"SUPERROC_RAON1_MLA_FW", "1"},
      {"SUPERROC_RAON1_MLA_W2", "1"},
      {"SUPERROC_RAON1_PF_DELTA2", "1"},
      {"SUPERROC_RAON1_PF_DENSE_GRP", "2"},
      {"SUPERROC_RAON1_PF_DENSE_MERGE", "1"},
      {"SUPERROC_RAON1_PF_EXP16", "1"},
      {"SUPERROC_RAON1_PF_F32Q8", "1"},
      {"SUPERROC_RAON1_PF_MOE_GRP", "1"},
      {"SUPERROC_RAON1_PF_ROUTER_BATCH", "2"},
  };
  const std::vector<FamilySwitch> rows = superroc::cli::FamilySwitches("raon1");
  Check(rows.size() == want.size(), "raon1 family carries the eleven switches");
  for (std::size_t i = 0; i < want.size() && i < rows.size(); ++i) {
    Check(rows[i].key == want[i].first && rows[i].value == want[i].second &&
              rows[i].tier == superroc::cli::FamilyTier::kTuned,
          "raon1 switch " + std::string(want[i].first) + " in table order");
  }
  // The family tier applies nothing: every raon1 switch is quality-gated.
  UnsetFamilyKeys();
  std::map<std::string, std::string> applied;
  (void)superroc::cli::ApplyFamilyEnv("raon1", false, &applied);
  Check(applied.empty(), "raon1 family tier applies nothing");
  for (const auto& kv : want) {
    Check(::superroc::core::GetEnv(std::string(kv.first).c_str()) == nullptr,
          "raon1 family tier leaves " + std::string(kv.first) + " unset");
  }
  // The tuned tier applies all eleven with their table values.
  applied.clear();
  const std::vector<std::string> log =
      superroc::cli::ApplyFamilyEnv("raon1", true, &applied);
  Check(applied.size() == want.size(),
        "raon1 tuned tier applies eleven switches");
  for (const auto& kv : want) {
    Check(EnvOr(kv.first, "") == std::string(kv.second) &&
              applied.count(std::string(kv.first)) == 1,
          "raon1 tuned tier applies " + std::string(kv.first));
    const std::string line = "[recipe] family env " + std::string(kv.first) +
                             "=" + std::string(kv.second);
    Check(std::find(log.begin(), log.end(), line) != log.end(),
          "raon1 tuned tier logs " + std::string(kv.first));
  }
  // A preset variable wins over the recipe, "0" included.
  UnsetFamilyKeys();
  for (const auto& kv : want) {
    ::setenv(std::string(kv.first).c_str(), "0", 1);
  }
  std::map<std::string, std::string> kept;
  const std::vector<std::string> kept_log =
      superroc::cli::ApplyFamilyEnv("raon1", true, &kept);
  Check(kept.empty(), "raon1 tuned tier applies nothing over presets");
  for (const auto& kv : want) {
    Check(EnvOr(kv.first, "") == "0",
          "raon1 preset keeps " + std::string(kv.first) + " at 0");
    const std::string line =
        "[recipe] family kept env " + std::string(kv.first);
    Check(std::find(kept_log.begin(), kept_log.end(), line) != kept_log.end(),
          "raon1 tuned tier logs the kept " + std::string(kv.first));
  }
  UnsetFamilyKeys();
}

void TestFamilyTable() {
  using superroc::cli::FamilySwitch;
  using superroc::cli::FamilyTier;
  const auto rows = superroc::cli::AllFamilySwitches();
  Check(!rows.empty(), "family table has rows");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::string name =
        std::string(rows[i].first) + " " + std::string(rows[i].second.key);
    Check(!rows[i].first.empty(), "family row names an exact family: " + name);
    Check(KnownKey(rows[i].second.key),
          "family switch is a variable this build reads: " + name);
    Check(!rows[i].second.value.empty(), "family switch has a value: " + name);
    for (std::size_t j = i + 1; j < rows.size(); ++j) {
      Check(rows[i].first != rows[j].first ||
                rows[i].second.key != rows[j].second.key,
            "family switch listed once: " + name);
    }
  }
  // Exact tier first, and a family lookup returns only its own rows.
  const std::vector<FamilySwitch> ink =
      superroc::cli::FamilySwitches("inkling2_loop");
  Check(!ink.empty() && ink.front().tier == FamilyTier::kExact,
        "inkling2 switches start with the exact tier");
  bool seen_tuned = false;
  bool ordered = true;
  for (const FamilySwitch& sw : ink) {
    if (sw.tier == FamilyTier::kTuned) {
      seen_tuned = true;
    } else if (seen_tuned) {
      ordered = false;
    }
    Check(sw.key.find("FLINT") == std::string_view::npos,
          "inkling2 lookup holds no Flint switch");
  }
  Check(ordered, "exact tier precedes the tuned tier");
  for (const char* arch : {"lfm2", "lfm2moe"}) {
    const std::vector<FamilySwitch> lfm2 = superroc::cli::FamilySwitches(arch);
    Check(lfm2.size() == 3 && lfm2[0].key == "SUPERROC_ATTN_LFM2_WIDE" &&
              lfm2[0].value == "1" && lfm2[0].tier == FamilyTier::kExact &&
              lfm2[1].key == "SUPERROC_LFM2_PF_F16DENSE" &&
              lfm2[1].value == "1" && lfm2[1].tier == FamilyTier::kTuned &&
              lfm2[2].key == "SUPERROC_LFM2_PF_WMMA" && lfm2[2].value == "1" &&
              lfm2[2].tier == FamilyTier::kTuned,
          std::string(arch) +
              " carries the exact attention switch and the two tuned prompt "
              "switches");
  }
  {
    const std::vector<FamilySwitch> ling =
        superroc::cli::FamilySwitches("bailingmoe3");
    const auto tier_of = [&](std::string_view key) -> int {
      for (const FamilySwitch& sw : ling) {
        if (sw.key == key && sw.value == "1") {
          return sw.tier == FamilyTier::kExact ? 1 : 2;
        }
      }
      return 0;
    };
    Check(tier_of("SUPERROC_LING3_PF_GROUP_PAR") == 1 &&
              tier_of("SUPERROC_LING3_PF_FUSE_SWIGLU") == 1,
          "bailingmoe3 carries the two exact prompt switches");
    Check(tier_of("LING3_MLA_FW") == 2,
          "bailingmoe3 keeps the fused MLA attention in the tuned tier");
    const std::vector<std::uint64_t> ling_layouts =
        superroc::cli::FamilyCheckedLayouts("bailingmoe3");
    Check(
        std::find(ling_layouts.begin(), ling_layouts.end(),
                  std::uint64_t{0xee9fd6d0c8b750adULL}) != ling_layouts.end() &&
            std::find(ling_layouts.begin(), ling_layouts.end(),
                      std::uint64_t{0x2f383f1c84d397d1ULL}) !=
                ling_layouts.end(),
        "bailingmoe3 lists the Ling-3.2-air ROCmFP4 and Ling-3.0-flash "
        "layouts");
    // The wide prompt pass was measured on one file, so another file of the
    // family does not get it.
    const auto pass_of = [](std::uint64_t layout) {
      std::map<std::string, std::string> applied;
      (void)superroc::cli::ApplyFamilyEnv("bailingmoe3", true, &applied,
                                          layout);
      UnsetFamilyKeys();
      Check(applied.count("LING3_MLA_FW") == 1,
            "every Ling 3 file gets the family's tuned switches");
      return applied["LING3_PREFILL_CHUNK"] + "/" +
             applied["SUPERROC_LING3_PF16"];
    };
    Check(pass_of(0xee9fd6d0c8b750adULL) == "2048/1",
          "Ling-3.2-air reads prompts in passes of 2,048 half-precision rows");
    Check(pass_of(0x2f383f1c84d397d1ULL) == "/" && pass_of(0) == "/",
          "the other files of the family keep their pass");
  }
  {
    const std::vector<FamilySwitch> ink_rows =
        superroc::cli::FamilySwitches("inkling2_loop");
    int verify_exact = 0;
    for (const FamilySwitch& sw : ink_rows) {
      if ((sw.key == "SUPERROC_INK_MOE_PLAN" ||
           sw.key == "SUPERROC_INK_VATTN_SHARED") &&
          sw.value == "1" && sw.tier == FamilyTier::kExact) {
        ++verify_exact;
      }
    }
    Check(verify_exact == 2,
          "inkling2 carries the two exact verify-pass switches");
    bool oneread_exact = false;
    for (const FamilySwitch& sw : ink_rows) {
      if (sw.key == "SUPERROC_INK_CTRL_ONEREAD") {
        oneread_exact = sw.value == "1" && sw.tier == FamilyTier::kExact;
      }
    }
    Check(oneread_exact,
          "inkling2 lists the one-read MMA control down in the exact tier");
    bool dead_f32_exact = false;
    for (const FamilySwitch& sw : ink_rows) {
      if (sw.key == "SUPERROC_INK_DEAD_F32") {
        dead_f32_exact = sw.value == "1" && sw.tier == FamilyTier::kExact;
      }
    }
    Check(dead_f32_exact,
          "inkling2 lists the F16-only stores in the exact tier");
    int routed_exact = 0;
    for (const FamilySwitch& sw : ink_rows) {
      if ((sw.key == "SUPERROC_INK_MOE_DOWN_REG" ||
           sw.key == "SUPERROC_INK_MOE_GATE256") &&
          sw.value == "1" && sw.tier == FamilyTier::kExact) {
        ++routed_exact;
      }
    }
    Check(routed_exact == 2,
          "inkling2 lists the two 256-row routed GEMM forms in the exact "
          "tier");
    int prompt_tuned = 0;
    for (const FamilySwitch& sw : ink_rows) {
      if ((sw.key == "SUPERROC_INK_ATTN_T" ||
           sw.key == "SUPERROC_INK_MOE_DOWN16") &&
          sw.value == "1" && sw.tier == FamilyTier::kTuned) {
        ++prompt_tuned;
      }
    }
    Check(prompt_tuned == 2,
          "inkling2 keeps the two arithmetic-changing prompt switches in the "
          "tuned tier");
  }
  // Flint's tuned prompt experts keep shift 4 (the F16 overflow guard
  // reruns a call that overflows at a larger shift, so files with larger
  // expert products need no other value).
  bool flint_shift4 = false;
  for (const FamilySwitch& sw : superroc::cli::FamilySwitches("flint")) {
    if (sw.key == "SUPERROC_MOE_F16_SHIFT") {
      flint_shift4 = sw.value == "4" && sw.tier == FamilyTier::kTuned;
    }
  }
  Check(flint_shift4, "Flint's tuned F16 expert shift is 4");
  Check(KnownKey("SUPERROC_MOE_F16_GUARD"),
        "the F16 overflow guard's opt-out is a variable this build reads");
  Check(superroc::cli::FamilySwitches("no-such-arch").empty(),
        "unknown architecture has no switches");
  Check(superroc::cli::FamilySwitches("").empty(),
        "empty architecture has no switches");
}

void TestRecipeChoice() {
  using superroc::cli::ParseRecipeChoice;
  using superroc::cli::RecipeKind;
  Check(ParseRecipeChoice(std::nullopt).kind == RecipeKind::kFamily,
        "absent --recipe is family");
  Check(ParseRecipeChoice(std::string("family")).kind == RecipeKind::kFamily,
        "--recipe family");
  Check(ParseRecipeChoice(std::string("tuned")).kind == RecipeKind::kTuned,
        "--recipe tuned");
  Check(ParseRecipeChoice(std::string("off")).kind == RecipeKind::kOff,
        "--recipe off");
  Check(ParseRecipeChoice(std::string("")).kind == RecipeKind::kOff,
        "--recipe '' is off");
  const auto auto_choice = ParseRecipeChoice(std::string("auto"));
  Check(auto_choice.kind == RecipeKind::kFile && auto_choice.file == "auto",
        "--recipe auto is a file choice");
  const auto path_choice = ParseRecipeChoice(std::string("/x/r.json"));
  Check(
      path_choice.kind == RecipeKind::kFile && path_choice.file == "/x/r.json",
      "--recipe PATH is a file choice");
}

void TestFamilyApply() {
  UnsetFamilyKeys();
  const fs::path dir = MakeDir("family");
  const fs::path model = dir / "ink.gguf";
  WriteTinyGguf(model, "inkling2_loop");
  std::string err;
  const std::optional<std::string> arch =
      superroc::cli::ReadModelArchitecture(model.string(), &err);
  Check(arch.has_value() && *arch == "inkling2_loop",
        "architecture read from the header" + (err.empty() ? "" : ": " + err));
  Check(
      !superroc::cli::ReadModelArchitecture((dir / "none.gguf").string(), &err)
              .has_value() &&
          !err.empty(),
      "missing model reports why");

  // Exact tier only; a variable that is already set is left alone, whatever
  // its value.
  ::setenv("SUPERROC_INK_LOOP_FUSE", "0", 1);
  std::map<std::string, std::string> applied;
  const std::vector<std::string> log =
      superroc::cli::ApplyFamilyEnv("inkling2_loop", false, &applied);
  Check(EnvOr("SUPERROC_INK_LOOP_FUSE", "") == "0",
        "family switch leaves a set variable alone");
  Check(applied.count("SUPERROC_INK_LOOP_FUSE") == 0,
        "kept variable is not recorded as applied");
  Check(EnvOr("SUPERROC_INK_DECODE_KFAST", "") == "1" &&
            applied.count("SUPERROC_INK_DECODE_KFAST") == 1,
        "exact switch applied");
  Check(::superroc::core::GetEnv("SUPERROC_INK_CTRL_MMA") == nullptr,
        "tuned switch not applied by default");
  bool kept_line = false;
  bool applied_line = false;
  for (const std::string& line : log) {
    kept_line =
        kept_line || line == "[recipe] family kept env SUPERROC_INK_LOOP_FUSE";
    applied_line = applied_line ||
                   line == "[recipe] family env SUPERROC_INK_DECODE_KFAST=1";
  }
  Check(kept_line && applied_line, "family log names applied and kept");
  // Tuned adds the tuned tier.
  applied.clear();
  (void)superroc::cli::ApplyFamilyEnv("inkling2_loop", true, &applied);
  Check(EnvOr("SUPERROC_INK_CTRL_MMA", "") == "1" &&
            applied.count("SUPERROC_INK_CTRL_MMA") == 1 &&
            applied.count("SUPERROC_INK_DECODE_KFAST") == 0,
        "tuned adds the tuned tier and re-applies nothing");
  // LFM2: the exact tier holds the one-token attention switch only; the WMMA
  // prompt switch is tuned-only, and a user value (even "0") wins over the
  // family switch.
  applied.clear();
  (void)superroc::cli::ApplyFamilyEnv("lfm2", false, &applied);
  Check(applied.size() == 1 && applied.count("SUPERROC_ATTN_LFM2_WIDE") == 1 &&
            EnvOr("SUPERROC_ATTN_LFM2_WIDE", "") == "1" &&
            ::superroc::core::GetEnv("SUPERROC_LFM2_PF_WMMA") == nullptr,
        "lfm2 tuned switch not applied without the tuned tier");
  UnsetFamilyKeys();
  ::setenv("SUPERROC_LFM2_PF_WMMA", "0", 1);
  applied.clear();
  (void)superroc::cli::ApplyFamilyEnv("lfm2moe", true, &applied);
  Check(EnvOr("SUPERROC_LFM2_PF_WMMA", "") == "0" &&
            applied.count("SUPERROC_LFM2_PF_WMMA") == 0,
        "user opt-out wins over the lfm2moe family switch");
  UnsetFamilyKeys();
  applied.clear();
  (void)superroc::cli::ApplyFamilyEnv("lfm2", true, &applied);
  Check(EnvOr("SUPERROC_LFM2_PF_WMMA", "") == "1" &&
            applied.count("SUPERROC_LFM2_PF_WMMA") == 1,
        "lfm2 tuned switch applied with the tuned tier");
  UnsetFamilyKeys();
  Check(superroc::cli::ApplyFamilyEnv("qwen35", true).empty(),
        "a family without switches applies nothing");
  fs::remove_all(dir);
}

// A stored `superroc tune` result reaches the environment with --recipe auto
// only, also for a model that has no recipe file beside it.
void TestTunePrescan() {
  constexpr const char* kSwitch = "SUPERROC_FP4_DOWN_PAIRS";
  const fs::path dir = MakeDir("tune");
  const fs::path model = dir / "g.gguf";
  WriteTinyGguf(model, "muse-glimmer");
  const std::string m = model.string();
  const char* cache = ::superroc::core::GetEnv("XDG_CACHE_HOME");
  const std::string kept = cache == nullptr ? "" : cache;
  ::setenv("XDG_CACHE_HOME", dir.string().c_str(), 1);
  ::unsetenv(kSwitch);
  const char* automatic[] = {"superroc", "serve",    "llm", "-m",
                             m.c_str(),  "--recipe", "auto"};
  Check(superroc::cli::PrescanRecipeEnv({automatic, 7}, "1.0") == 2,
        "--recipe auto needs a recipe file when nothing was tuned");
  const auto facts = superroc::cli::ReadModelHeaderFacts(m);
  Check(facts.has_value(), "the header is read");
  const superroc::cli::TuneMachine machine = superroc::cli::ReadTuneMachine();
  superroc::cli::TuneResult result;
  result.key = {machine.gpu, machine.driver, machine.iommu, "1.0",
                superroc::cli::TuneModelId(*facts, fs::file_size(model))};
  result.env = {{kSwitch, "1"}};
  result.measured = {{"n", kSwitch, {{"", {1, 1}}, {"1", {2, 2}}}, 1}};
  std::string error;
  Check(superroc::cli::WriteTune(
            superroc::cli::TunePath(superroc::cli::TuneDirectory(),
                                    result.key.model),
            result, &error),
        "tune result stored " + error);
  const auto lines = [&] {
    const auto taken = superroc::cli::TakeFamilyPrescan(m);
    std::string text;
    for (const std::string& line :
         taken.has_value() ? taken->log : std::vector<std::string>()) {
      text += line + "\n";
    }
    return text;
  };
  Check(!superroc::cli::PrescanRecipeEnv({automatic, 7}, "1.0").has_value() &&
            EnvOr(kSwitch, "") == "1" &&
            lines().find("SUPERROC_FP4_DOWN_PAIRS=1") != std::string::npos,
        "--recipe auto sets what won, without a recipe file");
  ::unsetenv(kSwitch);
  Check(!superroc::cli::PrescanRecipeEnv({automatic, 7}, "1.1").has_value() &&
            ::superroc::core::GetEnv(kSwitch) == nullptr &&
            lines().find("engine 1.0 -> 1.1") != std::string::npos,
        "another engine version sets nothing and says so");
  const char* plain[] = {"superroc", "serve", "llm", "-m", m.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({plain, 5}, "1.0").has_value() &&
            ::superroc::core::GetEnv(kSwitch) == nullptr &&
            lines().find("[tune]") == std::string::npos,
        "without --recipe auto nothing is set");
  Write(
      dir / "superroc-recipe.json",
      R"({"schema": "superroc-recipe/1", "model": "g.gguf", "env": {"SUPERROC_FP4_DOWN_PAIRS": "0"}})");
  Check(!superroc::cli::PrescanRecipeEnv({automatic, 7}, "1.0").has_value() &&
            EnvOr(kSwitch, "") == "0",
        "a recipe file's own value wins");
  ::unsetenv(kSwitch);
  (void)lines();
  if (kept.empty()) {
    ::unsetenv("XDG_CACHE_HOME");
  } else {
    ::setenv("XDG_CACHE_HOME", kept.c_str(), 1);
  }
  fs::remove_all(dir);
}

void TestFamilyPrescan() {
  UnsetFamilyKeys();
  const fs::path dir = MakeDir("famscan");
  const fs::path model = dir / "ink.gguf";
  WriteTinyGguf(model, "inkling2_loop");
  const std::string m = model.string();
  // Default: the exact tier, before any engine read.
  const char* plain[] = {"superroc", "serve", "-j",     "1",
                         "llm",      "-m",    m.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({plain, 7}).has_value(),
        "prescan family default runs");
  Check(EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1" &&
            ::superroc::core::GetEnv("SUPERROC_INK_CTRL_MMA") == nullptr,
        "prescan applies the exact tier by default");
  const std::optional<superroc::cli::FamilyPrescan> taken =
      superroc::cli::TakeFamilyPrescan(m);
  Check(taken.has_value() && taken->arch == "inkling2_loop" && !taken->tuned &&
            taken->applied.count("SUPERROC_INK_QFOLD_USE") == 1,
        "prescan hands the family record to the serve path");
  Check(!superroc::cli::TakeFamilyPrescan(m).has_value(),
        "family record is taken once");
  UnsetFamilyKeys();
  // off: nothing.
  const char* off[] = {"superroc", "serve",    "llm", "-m",
                       m.c_str(),  "--recipe", "off"};
  Check(!superroc::cli::PrescanRecipeEnv({off, 7}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_USE") == nullptr &&
            !superroc::cli::TakeFamilyPrescan(m).has_value(),
        "--recipe off applies no family switch");
  // tuned: both tiers.
  const char* tuned[] = {"superroc", "serve",    "llm",  "-m",
                         m.c_str(),  "--recipe", "tuned"};
  Check(!superroc::cli::PrescanRecipeEnv({tuned, 7}).has_value() &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1" &&
            EnvOr("SUPERROC_INK_CTRL_MMA", "") == "1",
        "--recipe tuned applies both tiers");
  (void)superroc::cli::TakeFamilyPrescan(m);
  UnsetFamilyKeys();
  // A recipe file wins over the family, and the family still fills the rest.
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "ink.gguf", "env": {"SUPERROC_INK_PREFILL_CHUNK": "2048"}})");
  const std::string recipe = (dir / "r.json").string();
  const char* file[] = {"superroc", "serve",    "llm",         "-m",
                        m.c_str(),  "--recipe", recipe.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({file, 7}).has_value() &&
            EnvOr("SUPERROC_INK_PREFILL_CHUNK", "") == "2048" &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1",
        "recipe file wins over the family, which fills the rest");
  (void)superroc::cli::TakePrescanLog(recipe);
  (void)superroc::cli::TakeFamilyPrescan(m);
  UnsetFamilyKeys();
  // Another family's file gets only its own switches; an unknown
  // architecture and an unreadable model get none.
  const fs::path flint = dir / "flint.gguf";
  WriteTinyGguf(flint, "flint");
  const std::string f = flint.string();
  const char* flint_argv[] = {"superroc", "serve", "llm", "-m", f.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({flint_argv, 5}).has_value() &&
            EnvOr("SUPERROC_FLINT_FUSE_ROUTER", "") == "1" &&
            ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_USE") == nullptr,
        "a Flint file gets Flint switches only");
  (void)superroc::cli::TakeFamilyPrescan(f);
  UnsetFamilyKeys();
  const fs::path other = dir / "other.gguf";
  WriteTinyGguf(other, "some-new-arch");
  const std::string o = other.string();
  const char* other_argv[] = {"superroc", "serve", "llm", "-m", o.c_str()};
  const char* gone_argv[] = {"superroc", "serve", "llm", "-m", "gone.gguf"};
  bool none = !superroc::cli::PrescanRecipeEnv({other_argv, 5}).has_value() &&
              !superroc::cli::PrescanRecipeEnv({gone_argv, 5}).has_value();
  for (const auto& row : superroc::cli::AllFamilySwitches()) {
    none = none && ::superroc::core::GetEnv(
                       std::string(row.second.key).c_str()) == nullptr;
  }
  Check(none, "unknown architecture and unreadable model get no switch");
  (void)superroc::cli::TakeFamilyPrescan(o);
  fs::remove_all(dir);
}

// The exact switches are on by default only for a file whose storage layout
// they were checked with; --recipe family or tuned applies them regardless.
void TestCheckedLayouts() {
  namespace cli = superroc::cli;
  UnsetFamilyKeys();
  const fs::path dir = MakeDir("famlayout");
  using Rows = std::vector<std::pair<std::string, std::string>>;
  const std::uint64_t two_layers =
      cli::StorageLayoutId(Rows{{"blk.0.attn_q.weight", "Q8_0"},
                                {"blk.1.attn_q.weight", "Q8_0"},
                                {"output.weight", "F32"}});
  const std::uint64_t nine_layers = cli::StorageLayoutId(
      Rows{{"output.weight", "F32"}, {"blk.9.attn_q.weight", "Q8_0"}});
  const std::uint64_t other_type = cli::StorageLayoutId(
      Rows{{"output.weight", "F32"}, {"blk.9.attn_q.weight", "Q4_0"}});
  const std::uint64_t mixed =
      cli::StorageLayoutId(Rows{{"blk.0.attn_q.weight", "Q8_0"},
                                {"blk.1.attn_q.weight", "Q4_0"},
                                {"output.weight", "F32"}});
  Check(two_layers == nine_layers,
        "the layout id ignores depth and tensor order");
  Check(two_layers != other_type && two_layers != mixed && other_type != mixed,
        "another storage type for a role, even in one layer, is another "
        "layout");
  Check(cli::LayoutIdText(0x0123456789abcdefULL) == "0123456789abcdef" &&
            cli::LayoutIdText(0).size() == 16,
        "layout ids print as 16 hex digits");
  Check(cli::FamilyCheckedLayouts("qwen35moe").empty() &&
            cli::FamilyCheckedLayouts("some-new-arch").empty(),
        "no checked layout for a family without one or an unknown family");
  for (const std::string_view arch :
       {"inkling2_loop", "flint", "bailingmoe3", "qwen4exp"}) {
    const std::vector<std::uint64_t> ids = cli::FamilyCheckedLayouts(arch);
    Check(!ids.empty() &&
              std::find(ids.begin(), ids.end(), std::uint64_t{0}) == ids.end(),
          "checked layouts of " + std::string(arch) + " are filled in");
  }
  // The checked layouts and those of the files published with a recipe that
  // sets the family's switches; a file stored in any other way holds them.
  const auto same = [](std::string_view arch,
                       std::vector<std::uint64_t> expected) {
    std::vector<std::uint64_t> ids = cli::FamilyCheckedLayouts(arch);
    std::sort(ids.begin(), ids.end());
    std::sort(expected.begin(), expected.end());
    return ids == expected;
  };
  Check(same("flint", {0xf045a4966d7345f9ULL, 0x73fa828d5ef3b240ULL,
                       0x72dca1b56cf9b2c8ULL, 0x8fa3fe620fcc41e4ULL}),
        "Flint's layouts: Flint-M7, PAS and the two published of Flint 1.1");
  Check(same("qwen4exp", {0xba22017383402cffULL, 0x31bb41d035763276ULL,
                          0x80168c0dfb979277ULL, 0x2fb983b1a3a69566ULL,
                          0xf876efc1c0096319ULL, 0xbac773e5e8b0f264ULL,
                          0xc3bb0bb0f5bc14d6ULL}),
        "qwen4exp's layouts: the ROCmFP4 and the published files of Qwen4 and "
        "Flash-Next");
  {
    bool fuse = false;
    bool overlap = false;
    bool combine = false;
    bool prep = false;
    bool ssm = false;
    bool qsplit = false;
    bool tuned = false;
    for (const cli::FamilySwitch& sw : cli::FamilySwitches("qwen4exp")) {
      const bool exact_on =
          sw.value == "1" && sw.tier == cli::FamilyTier::kExact;
      fuse = fuse || (sw.key == "SUPERROC_FN_XPERT_FUSE" && exact_on);
      overlap = overlap || (sw.key == "SUPERROC_FN_ROUND_OVERLAP" && exact_on);
      combine =
          combine || (sw.key == "SUPERROC_FN_FUSE_MOE_COMBINE" && exact_on);
      prep = prep || (sw.key == "SUPERROC_FN_FUSE_ATTN_PREP" && exact_on);
      ssm = ssm || (sw.key == "SUPERROC_FN_PF_SSM_2048" && exact_on);
      qsplit = qsplit || (sw.key == "SUPERROC_FN_PF_QSPLIT_2048" && exact_on);
      tuned = tuned || sw.tier == cli::FamilyTier::kTuned;
    }
    Check(fuse && overlap && combine && prep && ssm && qsplit && tuned,
          "qwen4exp keeps the six exact switches and has a tuned tier");
  }
  for (const auto layout : cli::FamilyCheckedLayouts("qwen4exp")) {
    const char* key = "SUPERROC_FN_SPLIT_HEAD_Q8";
    UnsetFamilyKeys();
    (void)cli::ApplyFamilyEnv("qwen4exp", false, nullptr, layout);
    Check(::superroc::core::GetEnv(key) == nullptr,
          "Q8 screen stays unset for exact family switches");
    UnsetFamilyKeys();
    (void)cli::ApplyFamilyEnv("qwen4exp", true, nullptr, layout);
    Check(EnvOr(key, "") == "1", "Q8 screen is enabled by tuned switches");
    UnsetFamilyKeys();
    ::setenv(key, "0", 1);
    (void)cli::ApplyFamilyEnv("qwen4exp", true, nullptr, layout);
    Check(EnvOr(key, "") == "0", "Q8 screen honors an explicit opt-out");
  }
  UnsetFamilyKeys();
  const fs::path qfn = dir / "qfn.gguf";
  WriteTinyGguf(qfn, "qwen4exp", {0, 2});
  {
    const std::optional<cli::FamilyPrescan> held = cli::RunFamilyRecipe(
        qfn.string(), cli::ParseRecipeChoice(std::nullopt));
    Check(held.has_value() && held->held && !held->layout_checked &&
              held->applied.empty(),
          "a qwen4exp file of an unchecked layout holds the switches");
  }
  UnsetFamilyKeys();
  const fs::path odd = dir / "odd.gguf";
  WriteTinyGguf(odd, "inkling2_loop", {0, 2});
  std::string err;
  const std::optional<cli::ModelHeaderFacts> facts =
      cli::ReadModelHeaderFacts(odd.string(), &err);
  Check(
      facts.has_value() && facts->arch == "inkling2_loop" &&
          facts->types == std::vector<std::string>{"F32", "Q4_0"} &&
          facts->tensors == 2 &&
          facts->layout_id == cli::StorageLayoutId(Rows{{"t0.weight", "F32"},
                                                        {"t1.weight", "Q4_0"}}),
      "header facts: architecture, storage types, layout id: " + err);
  const std::string id_text = cli::LayoutIdText(facts->layout_id);
  const cli::RecipeChoice by_default = cli::ParseRecipeChoice(std::nullopt);
  const cli::RecipeChoice asked =
      cli::ParseRecipeChoice(std::optional<std::string>("family"));
  Check(by_default.by_default && !asked.by_default &&
            by_default.kind == cli::RecipeKind::kFamily &&
            asked.kind == cli::RecipeKind::kFamily,
        "an absent setting and an explicit family differ only in by_default");
  Check(cli::ParseRecipeChoice(std::optional<std::string>("auto")).by_default &&
            cli::ParseRecipeChoice(std::optional<std::string>("r.json"))
                .by_default &&
            !cli::ParseRecipeChoice(std::optional<std::string>("tuned"))
                 .by_default,
        "a recipe file does not ask for the family switches by name; tuned "
        "does");
  std::optional<cli::FamilyPrescan> got =
      cli::RunFamilyRecipe(odd.string(), by_default);
  Check(got.has_value() && got->held && !got->layout_checked &&
            got->applied.empty() &&
            ::superroc::core::GetEnv("SUPERROC_INK_LOOP_FUSE") == nullptr &&
            got->log.size() == 1 &&
            got->log.front().find(id_text) != std::string::npos &&
            got->log.front().find("--recipe family") != std::string::npos,
        "default: an unchecked storage layout holds the switches back and "
        "says so");
  got = cli::RunFamilyRecipe(odd.string(), asked);
  Check(got.has_value() && !got->held && !got->layout_checked &&
            EnvOr("SUPERROC_INK_LOOP_FUSE", "") == "1" &&
            ::superroc::core::GetEnv("SUPERROC_INK_CTRL_MMA") == nullptr &&
            !got->log.empty() &&
            got->log.front().find("was not checked") != std::string::npos,
        "--recipe family applies the exact switches and notes the layout");
  UnsetFamilyKeys();
  got = cli::RunFamilyRecipe(
      odd.string(),
      cli::ParseRecipeChoice(std::optional<std::string>("tuned")));
  Check(got.has_value() && !got->held && got->tuned &&
            EnvOr("SUPERROC_INK_CTRL_MMA", "") == "1" &&
            EnvOr("SUPERROC_INK_LOOP_FUSE", "") == "1",
        "--recipe tuned applies both tiers to an unchecked layout");
  UnsetFamilyKeys();
  // The recipe beside the file is named, not taken, until somebody asks.
  const fs::path own = dir / "odd.recipe.json";
  Write(own, R"({"schema": "superroc-recipe/1", "model": "other.gguf"})");
  got = cli::RunFamilyRecipe(odd.string(), by_default);
  Check(got.has_value() && got->log.size() == 1,
        "default: the recipe of another model is not named");
  Write(own, R"({"schema": "superroc-recipe/1", "model": "odd.gguf"})");
  got = cli::RunFamilyRecipe(odd.string(), by_default);
  Check(got.has_value() && got->held && got->log.size() == 2 &&
            got->log.front() == "[recipe] not used: '" + own.string() +
                                    "' (--recipe auto uses it)",
        "default: says which recipe lies beside the model");
  fs::remove(own);
  // Through main()'s pre-scan, as `serve llm -m FILE` runs it.
  const std::string o = odd.string();
  const char* plain[] = {"superroc", "serve", "llm", "-m", o.c_str()};
  Check(!cli::PrescanRecipeEnv({plain, 5}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_INK_LOOP_FUSE") == nullptr,
        "prescan default sets nothing for an unchecked layout");
  const std::optional<cli::FamilyPrescan> taken = cli::TakeFamilyPrescan(o);
  Check(taken.has_value() && taken->held && taken->applied.empty(),
        "prescan hands the held record to the serve path");
  ::setenv("SUPERROC_RECIPE", "family", 1);
  Check(!cli::PrescanRecipeEnv({plain, 5}).has_value() &&
            EnvOr("SUPERROC_INK_LOOP_FUSE", "") == "1",
        "SUPERROC_RECIPE=family is an explicit choice");
  (void)cli::TakeFamilyPrescan(o);
  ::unsetenv("SUPERROC_RECIPE");
  UnsetFamilyKeys();
  // A family without exact switches is never held.
  const fs::path kat = dir / "kat.gguf";
  WriteTinyGguf(kat, "qwen35moe", {0, 2});
  got = cli::RunFamilyRecipe(kat.string(), by_default);
  Check(got.has_value() && !got->held && got->layout_checked &&
            got->applied.empty() && got->log.empty(),
        "a family without exact switches is not held and sets nothing");
  UnsetFamilyKeys();
}

void TestRecipeSettingAndOtherCommands() {
  using superroc::cli::ParseRecipeChoice;
  using superroc::cli::RecipeKind;
  using superroc::cli::RecipeSetting;
  UnsetFamilyKeys();
  ::unsetenv("SUPERROC_RECIPE");
  Check(!RecipeSetting(std::nullopt).has_value(),
        "no flag and no SUPERROC_RECIPE is unset");
  ::setenv("SUPERROC_RECIPE", "off", 1);
  Check(ParseRecipeChoice(RecipeSetting(std::nullopt)).kind == RecipeKind::kOff,
        "SUPERROC_RECIPE=off applies when the flag is absent");
  Check(ParseRecipeChoice(RecipeSetting(std::string("tuned"))).kind ==
            RecipeKind::kTuned,
        "the --recipe flag wins over SUPERROC_RECIPE");
  const fs::path dir = MakeDir("famcmd");
  const fs::path model = dir / "ink.gguf";
  WriteTinyGguf(model, "inkling2_loop");
  const std::string m = model.string();
  // serve: the environment default, then the flag over it.
  const char* serve_env_off[] = {"superroc", "serve", "llm", "-m", m.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({serve_env_off, 5}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_USE") == nullptr,
        "serve with SUPERROC_RECIPE=off applies no family switch");
  const char* serve_flag[] = {"superroc", "serve",    "llm",   "-m",
                              m.c_str(),  "--recipe", "family"};
  Check(!superroc::cli::PrescanRecipeEnv({serve_flag, 7}).has_value() &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1",
        "serve --recipe family wins over SUPERROC_RECIPE=off");
  (void)superroc::cli::TakeFamilyPrescan(m);
  UnsetFamilyKeys();
  // prompt / bench / chat: the exact tier unless SUPERROC_RECIPE says else.
  const char* bench_argv[] = {"superroc", "bench", "-m", m.c_str(), "-p", "64"};
  Check(!superroc::cli::PrescanRecipeEnv({bench_argv, 6}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_USE") == nullptr,
        "bench with SUPERROC_RECIPE=off applies no family switch");
  ::unsetenv("SUPERROC_RECIPE");
  Check(!superroc::cli::PrescanRecipeEnv({bench_argv, 6}).has_value() &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1" &&
            ::superroc::core::GetEnv("SUPERROC_INK_CTRL_MMA") == nullptr,
        "bench gets the family's exact switches");
  UnsetFamilyKeys();
  const char* prompt_argv[] = {"superroc", "prompt", "--model", m.c_str(),
                               "hi"};
  ::setenv("SUPERROC_RECIPE", "tuned", 1);
  Check(!superroc::cli::PrescanRecipeEnv({prompt_argv, 5}).has_value() &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1" &&
            EnvOr("SUPERROC_INK_CTRL_MMA", "") == "1",
        "prompt with SUPERROC_RECIPE=tuned gets both tiers");
  UnsetFamilyKeys();
  ::unsetenv("SUPERROC_RECIPE");
  const char* chat_argv[] = {"superroc", "chat", "-m", m.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({chat_argv, 4}).has_value() &&
            EnvOr("SUPERROC_INK_QFOLD_USE", "") == "1",
        "chat gets the family's exact switches");
  UnsetFamilyKeys();
  // Other commands are untouched.
  const char* video_argv[] = {"superroc", "video", "-m", m.c_str()};
  Check(!superroc::cli::PrescanRecipeEnv({video_argv, 4}).has_value() &&
            ::superroc::core::GetEnv("SUPERROC_INK_QFOLD_USE") == nullptr,
        "a command that loads no text model gets no family switch");
  // A recipe file cannot choose the recipe mode.
  Write(
      dir / "r.json",
      R"({"schema": "superroc-recipe/1", "model": "ink.gguf", "env": {"SUPERROC_RECIPE": "tuned"}})");
  RecipeSpec spec;
  std::string err;
  const bool parsed =
      superroc::cli::ParseRecipeFile((dir / "r.json").string(), &spec, &err);
  const bool valid =
      parsed && superroc::cli::ValidateRecipeForModel(spec, m, TestFlag, &err);
  Check(!valid && err.find("SUPERROC_RECIPE") != std::string::npos,
        "a recipe file that sets SUPERROC_RECIPE is refused: " + err);
  fs::remove_all(dir);
}

// ---- Recipe files shipped with the model pages ----------------------------

// Storage layouts of 35B mixture-of-experts files: one or more lines per type,
// the tensor roles stored in it.
struct LayoutLine {
  const char* type;
  const char* roles;  // separated by spaces; "N" stands for a layer number
};
// Roles that the files store together.
constexpr const char* kMoe35Norms =
    "blk.N.attn_k_norm.weight blk.N.attn_norm.weight "
    "blk.N.attn_q_norm.weight blk.N.ffn_gate_inp.weight "
    "blk.N.ffn_gate_inp_shexp.weight blk.N.post_attention_norm.weight "
    "blk.N.ssm_a blk.N.ssm_conv1d.weight blk.N.ssm_dt.bias "
    "blk.N.ssm_norm.weight output_norm.weight";
constexpr const char* kMoe35Experts =
    "blk.N.ffn_down_exps.weight blk.N.ffn_down_shexp.weight "
    "blk.N.ffn_gate_exps.weight blk.N.ffn_gate_shexp.weight "
    "blk.N.ffn_up_exps.weight blk.N.ffn_up_shexp.weight";
constexpr const char* kMoe35Mixers =
    "blk.N.attn_gate.weight blk.N.attn_output.weight blk.N.attn_q.weight "
    "blk.N.ssm_out.weight";
constexpr const char* kMoe35KeyValue =
    "blk.N.attn_k.weight blk.N.attn_qkv.weight blk.N.attn_v.weight";
constexpr const char* kMoe35States =
    "blk.N.ssm_alpha.weight blk.N.ssm_beta.weight";
// The draft layer: its norms, and the rest in Q8_0.
constexpr const char* kMoe35DraftNorms =
    "blk.N.nextn.enorm.weight blk.N.nextn.hnorm.weight "
    "blk.N.nextn.shared_head_norm.weight";
constexpr const char* kMoe35Draft =
    "blk.N.attn_k.weight blk.N.attn_output.weight blk.N.attn_q.weight "
    "blk.N.attn_v.weight blk.N.ffn_down_exps.weight "
    "blk.N.ffn_down_shexp.weight blk.N.ffn_gate_exps.weight "
    "blk.N.ffn_gate_shexp.weight blk.N.ffn_up_exps.weight "
    "blk.N.ffn_up_shexp.weight blk.N.nextn.eh_proj.weight";

// Experts and mixers in the fast packed 4-bit type.
constexpr LayoutLine kMoe35FastRoles[] = {
    {"F32", kMoe35Norms},
    {"F32", kMoe35DraftNorms},
    {"Q4_0_ROCMFP4", kMoe35KeyValue},
    {"Q4_0_ROCMFP4_FAST", kMoe35Experts},
    {"Q4_0_ROCMFP4_FAST", kMoe35Mixers},
    {"Q4_0_ROCMFP4_FAST", kMoe35States},
    {"Q5_K", "token_embd.weight"},
    {"Q6_K", "output.weight"},
    {"Q8_0", kMoe35Draft},
};
// The same with the output matrix in the fast type too.
constexpr LayoutLine kMoe35FastOutputRoles[] = {
    {"F32", kMoe35Norms},
    {"F32", kMoe35DraftNorms},
    {"Q4_0_ROCMFP4", kMoe35KeyValue},
    {"Q4_0_ROCMFP4_FAST", kMoe35Experts},
    {"Q4_0_ROCMFP4_FAST", kMoe35Mixers},
    {"Q4_0_ROCMFP4_FAST", kMoe35States},
    {"Q4_0_ROCMFP4_FAST", "output.weight"},
    {"Q6_K", "token_embd.weight"},
    {"Q8_0", kMoe35Draft},
};
// The first one with two recurrent matrices in Q8_0.
constexpr LayoutLine kMoe35FastStatesRoles[] = {
    {"F32", kMoe35Norms},
    {"F32", kMoe35DraftNorms},
    {"Q4_0_ROCMFP4", kMoe35KeyValue},
    {"Q4_0_ROCMFP4_FAST", kMoe35Experts},
    {"Q4_0_ROCMFP4_FAST", kMoe35Mixers},
    {"Q6_K", "output.weight token_embd.weight"},
    {"Q8_0", kMoe35Draft},
    {"Q8_0", kMoe35States},
};
// The first one without a draft layer.
constexpr LayoutLine kMoe35FastNoDraftRoles[] = {
    {"F32", kMoe35Norms},
    {"Q4_0_ROCMFP4", kMoe35KeyValue},
    {"Q4_0_ROCMFP4_FAST", kMoe35Experts},
    {"Q4_0_ROCMFP4_FAST", kMoe35Mixers},
    {"Q4_0_ROCMFP4_FAST", kMoe35States},
    {"Q5_K", "token_embd.weight"},
    {"Q6_K", "output.weight"},
};
// Every packed tensor with a float scale per block.
constexpr LayoutLine kMoe35FloatRoles[] = {
    {"F32", kMoe35Norms},
    {"F32", kMoe35DraftNorms},
    {"Q4_0_ROCMFP4", kMoe35KeyValue},
    {"Q4_0_ROCMFP4", kMoe35Experts},
    {"Q4_0_ROCMFP4", kMoe35Mixers},
    {"Q6_K", "output.weight token_embd.weight"},
    {"Q8_0", kMoe35Draft},
    {"Q8_0", kMoe35States},
};
// Only the experts packed, the attention and the recurrent output in Q6_K.
constexpr LayoutLine kMoe35SixBitMixerRoles[] = {
    {"F32", kMoe35Norms},
    {"Q4_0_ROCMFP4", kMoe35Experts},
    {"Q6_K", kMoe35KeyValue},
    {"Q6_K", kMoe35Mixers},
    {"Q6_K", "output.weight token_embd.weight"},
    {"Q8_0", kMoe35States},
};
// The files that get the 16-bit prompt pass by default.
struct Moe35File {
  std::string_view name;
  const char* header_name;  // general.name
  const char* header_base;  // general.base_model.0.name, or empty
  std::string_view page;    // the model page that ships its recipe, or empty
  std::uint64_t layout;
  std::span<const LayoutLine> roles;
  const char* packed;  // the type of the routed experts
  const char* mixers;  // SUPERROC_MOE_F16_MIXERS after a default start
};
constexpr Moe35File kMoe35Files[] = {
    {"Cyber-Tiel", "Huihui Ornith 1.5 35B A3B Abliterated",
     "Ornith 1.5 35B A3B", "cyber-tiel-coder", 0x559160191797f1ceULL,
     kMoe35FastRoles, "Q4_0_ROCMFP4_FAST", "1"},
    {"KAT-Coder V2.5 Abliterated", "Merged", "KAT Coder V2.5 Dev",
     "kat-coder-v2.5", 0x559160191797f1ceULL, kMoe35FastRoles,
     "Q4_0_ROCMFP4_FAST", "1"},
    {"Agents-A1", "Huihui Agents A1 Abliterated", "", "agents-a1",
     0x559160191797f1ceULL, kMoe35FastRoles, "Q4_0_ROCMFP4_FAST", "1"},
    {"KAT-Coder V2.5", "KAT Coder V2.5 Dev", "Qwen3.6 35B A3B", "",
     0x89ca99920e93e311ULL, kMoe35FastOutputRoles, "Q4_0_ROCMFP4_FAST", "1"},
    {"Agents-A1, Q8_0 recurrent matrices", "Huihui Agents A1 Abliterated", "",
     "", 0x0ba57c4132cbdca1ULL, kMoe35FastStatesRoles, "Q4_0_ROCMFP4_FAST",
     "1"},
    {"Nex-N2.5-mini", "Nex-N2.5-mini", "", "nex-n2.5-mini",
     0x354049eda9e025a1ULL, kMoe35FastNoDraftRoles, "Q4_0_ROCMFP4_FAST", "1"},
    {"Ornith 1.5 35B", "Ornith-1.5-35B", "", "ornith-1.5-35b",
     0x369778c20c736c65ULL, kMoe35FloatRoles, "Q4_0_ROCMFP4", "0"},
    {"MiniCPM-V 4.7 35B", "35a3_hf_v47_0923", "", "minicpm-v-4.7-35b-a3b",
     0x663b33972363c49bULL, kMoe35SixBitMixerRoles, "Q4_0_ROCMFP4", "1"},
};

using TypedNames = std::vector<std::pair<std::string, std::string>>;

// Every row gets a layer number of its own, so the names are unique and the
// roles stay the same. `expert_type` replaces the packed type of the routed
// experts.
TypedNames Moe35Tensors(std::span<const LayoutLine> lines,
                        const std::string& expert_type) {
  TypedNames out;
  for (const LayoutLine& line : lines) {
    std::istringstream roles(line.roles);
    for (std::string name; roles >> name;) {
      if (name.rfind("blk.N.", 0) == 0) {
        name = "blk." + std::to_string(out.size()) + name.substr(5);
      }
      const bool packed_expert = name.find("_exps.") != std::string::npos &&
                                 std::string_view(line.type) != "Q8_0";
      out.emplace_back(name, packed_expert ? expert_type : line.type);
    }
  }
  return out;
}

// WriteTinyGguf with names and types: every tensor has 256 elements.
void WriteTypedGguf(const fs::path& path, const std::string& arch,
                    const TypedNames& tensors, const std::string& name,
                    const std::string& base) {
  struct Type {
    std::uint32_t id;
    std::uint64_t bytes;  // of 256 elements
  };
  const std::map<std::string, Type> types = {
      {"F32", {0, 1024}},           {"Q8_0", {8, 272}},
      {"Q5_K", {13, 176}},          {"Q6_K", {14, 210}},
      {"Q4_0_ROCMFP4", {100, 144}}, {"Q4_0_ROCMFP4_FAST", {101, 136}}};
  std::string bytes = "GGUF";
  const auto put = [&](auto v) {
    bytes.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const auto put_string = [&](const std::string& text) {
    put(static_cast<std::uint64_t>(text.size()));
    bytes += text;
  };
  put(std::uint32_t{3});  // version
  put(static_cast<std::uint64_t>(tensors.size()));
  // A header without one of the two names has no entry for it.
  std::vector<std::pair<std::string, std::string>> entries = {
      {"general.architecture", arch}};
  if (!name.empty()) {
    entries.emplace_back("general.name", name);
  }
  if (!base.empty()) {
    entries.emplace_back("general.base_model.0.name", base);
  }
  put(static_cast<std::uint64_t>(entries.size()));
  for (const auto& [key, value] : entries) {
    put_string(key);
    put(std::uint32_t{8});  // string
    put_string(value);
  }
  std::uint64_t offset = 0;
  for (const auto& [name, type] : tensors) {
    put_string(name);
    put(std::uint32_t{1});    // dimensions
    put(std::uint64_t{256});  // elements
    put(types.at(type).id);
    put(offset);
    offset += (types.at(type).bytes + 31) / 32 * 32;
  }
  bytes.append((32 - bytes.size() % 32) % 32, '\0');
  bytes.append(offset, '\0');
  Write(path, bytes);
}

// The engine's type rule on the routed experts of a file, draft layer aside
// (its experts are Q8_0): false when there are none.
bool PackedExpertLayersFitF16(const std::string& path) {
  std::string why;
  const auto reader = superroc::core::GgufReader::OpenFile(
      path, &why, superroc::core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    Check(false, "read " + path + ": " + why);
    return false;
  }
  std::map<std::string, superroc::core::GgmlType> role;
  for (const auto& tensor : reader->GetTensors()) {
    const std::string name(tensor.name);
    const std::size_t at = name.find("ffn_");
    if (name.find("_exps.") != std::string::npos &&
        tensor.type != superroc::core::GgmlType::kQ8_0) {
      role[name.substr(at)] = tensor.type;
    }
  }
  return role.size() == 3 &&
         superroc::models::qwen::QwenMoeExpertsFitF16(
             role["ffn_gate_exps.weight"], role["ffn_up_exps.weight"],
             role["ffn_down_exps.weight"]);
}

// A recipe file beside a model page is what `--recipe auto` loads for that
// page's model. `pages` is the folder docs/models.
void TestShippedRecipes(const fs::path& pages) {
  namespace cli = superroc::cli;
  UnsetFamilyKeys();
  std::size_t shipped = 0;
  for (const auto& page : fs::directory_iterator(pages)) {
    const fs::path file = page.path() / "superroc-recipe.json";
    if (!fs::exists(file)) {
      continue;
    }
    ++shipped;
    // The recipe names files that are not here, so read a copy beside empty
    // ones.
    const fs::path dir = MakeDir("shipped");
    fs::copy_file(file, dir / file.filename());
    std::ifstream in(file);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    for (std::size_t at = 0; (at = text.find(".gguf\"", at)) != text.npos;) {
      const std::size_t begin = text.rfind('"', at) + 1;
      at += 5;
      Write(dir / text.substr(begin, at - begin), "x");
    }
    RecipeSpec spec;
    if (MustParse(dir / file.filename(), &spec)) {
      Check(spec.ignored.empty(), page.path().filename().string() +
                                      ": this build reads every variable of "
                                      "its recipe");
    }
    fs::remove_all(dir);
  }
  Check(shipped > 0, "recipe files found in " + pages.string());

  const char* const kExperts = "SUPERROC_MOE_F16_EXPERTS";
  const char* const kMixers = "SUPERROC_MOE_F16_MIXERS";
  for (const Moe35File& page : kMoe35Files) {
    const std::string who(page.name);
    const fs::path dir = MakeDir("moe35");
    const bool shipped_recipe = !page.page.empty();
    RecipeSpec spec;
    spec.model = "model.gguf";
    if (shipped_recipe) {
      std::error_code ec;
      fs::copy_file(pages / page.page / "superroc-recipe.json",
                    dir / "superroc-recipe.json", ec);
      Check(!ec, who + " ships a recipe file");
      if (ec || !MustParse(dir / "superroc-recipe.json", &spec)) {
        continue;
      }
    }
    const std::string model = (dir / spec.model).string();
    const TypedNames tensors = Moe35Tensors(page.roles, page.packed);
    WriteTypedGguf(model, "qwen35moe", tensors, page.header_name,
                   page.header_base);
    std::string err;
    std::optional<cli::ModelHeaderFacts> facts =
        cli::ReadModelHeaderFacts(model, &err);
    Check(facts.has_value() && facts->layout_id == page.layout,
          who + ": the test file has the published file's layout " + err);
    const char* plain[] = {"superroc", "serve", "llm", "-m", model.c_str()};
    Check(!cli::PrescanRecipeEnv({plain, 5}).has_value() &&
              EnvOr(kExperts, "") == "1" && EnvOr(kMixers, "") == page.mixers,
          who + ": a passed file gets what it passed with by default");
    std::optional<cli::FamilyPrescan> start = cli::TakeFamilyPrescan(model);
    Check(start.has_value() && start->passed && start->tuned && !start->held,
          who + ": the start says that the tuned switches are on");
    UnsetFamilyKeys();
    // The user's own value wins over the row's too.
    ::setenv(kMixers, "1", 1);
    Check(!cli::PrescanRecipeEnv({plain, 5}).has_value() &&
              EnvOr(kExperts, "") == "1" && EnvOr(kMixers, "") == "1",
          who + ": a switch the user set to 1 stays on");
    (void)cli::TakeFamilyPrescan(model);
    UnsetFamilyKeys();
    for (const char* choice : {"family", "off"}) {
      const char* asked[] = {"superroc",    "serve",    "llm", "-m",
                             model.c_str(), "--recipe", choice};
      Check(!cli::PrescanRecipeEnv({asked, 7}).has_value() &&
                ::superroc::core::GetEnv(kExperts) == nullptr &&
                ::superroc::core::GetEnv(kMixers) == nullptr,
            who + ": --recipe " + choice + " leaves both switches off");
      (void)cli::TakeFamilyPrescan(model);
    }
    ::setenv(kExperts, "0", 1);
    Check(!cli::PrescanRecipeEnv({plain, 5}).has_value() &&
              EnvOr(kExperts, "") == "0" && EnvOr(kMixers, "") == page.mixers,
          who + ": a switch the user set to 0 stays off");
    (void)cli::TakeFamilyPrescan(model);
    UnsetFamilyKeys();
    if (shipped_recipe) {
      const char* with_recipe[] = {"superroc",    "serve",    "llm", "-m",
                                   model.c_str(), "--recipe", "auto"};
      Check(!cli::PrescanRecipeEnv({with_recipe, 7}).has_value() &&
                EnvOr(kExperts, "") == "1" && EnvOr(kMixers, "") == page.mixers,
            who + ": --recipe auto gives the same");
      (void)cli::TakeFamilyPrescan(model);
      UnsetFamilyKeys();
    }
    Check(PackedExpertLayersFitF16(model),
          who + ": the published file's experts take the F16 prompt route");
    // The same layout under other names in the header, and under none: another
    // model, or a copy that was given another name.
    const struct {
      const char* what;
      std::string name;
      std::string base;
    } others[] = {
        {"another model name", "Some other 35B", std::string(page.header_base)},
        {"another base model", std::string(page.header_name), "Some base 35B"},
        {"no names", "", ""},
    };
    for (const auto& names : others) {
      const std::string twin = (dir / "twin.gguf").string();
      WriteTypedGguf(twin, "qwen35moe", tensors, names.name, names.base);
      facts = cli::ReadModelHeaderFacts(twin, &err);
      Check(facts.has_value() && facts->layout_id == page.layout &&
                facts->name == names.name && facts->base_name == names.base,
            who + ", " + names.what + ": the same layout " + err);
      const char* twin_plain[] = {"superroc", "serve", "llm", "-m",
                                  twin.c_str()};
      Check(!cli::PrescanRecipeEnv({twin_plain, 5}).has_value() &&
                ::superroc::core::GetEnv(kExperts) == nullptr &&
                ::superroc::core::GetEnv(kMixers) == nullptr,
            who + ", " + names.what + ": both switches stay off");
      start = cli::TakeFamilyPrescan(twin);
      Check(start.has_value() && !start->passed && !start->tuned &&
                start->log.size() == 1 &&
                start->log[0].find("--recipe tuned") != std::string::npos,
            who + ", " + names.what + ": the log says how to turn them on");
      UnsetFamilyKeys();
      const char* tuned[] = {"superroc",   "serve",    "llm",  "-m",
                             twin.c_str(), "--recipe", "tuned"};
      Check(!cli::PrescanRecipeEnv({tuned, 7}).has_value() &&
                EnvOr(kExperts, "") == "1" && EnvOr(kMixers, "") == "1",
            who + ", " + names.what + ": --recipe tuned turns them on");
      (void)cli::TakeFamilyPrescan(twin);
      UnsetFamilyKeys();
    }
    // The same tensors with Q6_K experts: another layout. Under its own name
    // the recipe refuses the file; under the published name the switches are
    // set, and the type rule keeps the experts on the grouped route.
    const std::string other = (dir / "other-experts.gguf").string();
    WriteTypedGguf(other, "qwen35moe", Moe35Tensors(page.roles, "Q6_K"),
                   page.header_name, page.header_base);
    facts = cli::ReadModelHeaderFacts(other, &err);
    Check(facts.has_value() && facts->layout_id != page.layout,
          who + ": another expert type is another layout " + err);
    const char* other_plain[] = {"superroc", "serve", "llm", "-m",
                                 other.c_str()};
    Check(!cli::PrescanRecipeEnv({other_plain, 5}).has_value() &&
              ::superroc::core::GetEnv(kExperts) == nullptr &&
              ::superroc::core::GetEnv(kMixers) == nullptr,
          who + ": a layout that was not measured keeps both switches off");
    start = cli::TakeFamilyPrescan(other);
    Check(start.has_value() && !start->passed && !start->tuned,
          who + ": the start says that nothing was turned on");
    if (shipped_recipe) {
      const char* wrong[] = {"superroc",    "serve",    "llm", "-m",
                             other.c_str(), "--recipe", "auto"};
      const std::optional<int> refused = cli::PrescanRecipeEnv({wrong, 7});
      Check(refused.has_value() && *refused == 2 &&
                ::superroc::core::GetEnv(kExperts) == nullptr &&
                ::superroc::core::GetEnv(kMixers) == nullptr,
            who + ": the recipe is refused for a file of another name");
    }
    Check(!PackedExpertLayersFitF16(other),
          who + ": experts of another type do not take the F16 prompt route");
    UnsetFamilyKeys();
    fs::remove_all(dir);
  }
}

}  // namespace

void TestHubCacheLinks() {
  // A models folder whose files are links into a Hugging Face cache blob
  // store (or an older --local-dir download that left such links): a sidecar
  // resolving into <cache>/models--<org>--<name>/blobs/<hash> is accepted.
  const fs::path root = MakeDir("hublinks");
  const fs::path repo = root / "hub" / "models--org--name";
  const fs::path blobs = repo / "blobs";
  const fs::path snapshot = repo / "snapshots" / "rev1";
  fs::create_directories(blobs);
  fs::create_directories(snapshot);
  const std::string model_blob(64, 'a');
  const std::string draft_blob(64, 'b');
  const std::string recipe_blob(40, 'c');
  Write(blobs / model_blob, "x");
  Write(blobs / draft_blob, "x");
  Write(
      blobs / recipe_blob,
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "draft.gguf"}})");
  std::error_code ec;
  fs::create_symlink(fs::path("../../blobs") / model_blob, snapshot / "m.gguf",
                     ec);
  fs::create_symlink(fs::path("../../blobs") / draft_blob,
                     snapshot / "draft.gguf", ec);
  fs::create_symlink(fs::path("../../blobs") / recipe_blob,
                     snapshot / "superroc-recipe.json", ec);
  Check(!ec, "hub cache links created");

  // Own folder linking straight into the blobs, with its own recipe copy.
  const fs::path mine = root / "models" / "qwen";
  fs::create_directories(mine);
  fs::create_symlink(blobs / model_blob, mine / "m.gguf", ec);
  fs::create_symlink(blobs / draft_blob, mine / "draft.gguf", ec);
  Write(
      mine / "superroc-recipe.json",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "draft.gguf"}})");
  RecipeSpec own;
  Check(MustParse(mine / "superroc-recipe.json", &own) &&
            own.file_args.count("--mtp-model") == 1,
        "a folder linking into a hub cache blob store is accepted");

  // A link from that folder to a non-blob file elsewhere is still refused.
  Write(root / "secret.gguf", "x");
  fs::create_symlink(root / "secret.gguf", mine / "leak.gguf", ec);
  Write(
      mine / "r2.json",
      R"({"schema": "superroc-recipe/1", "model": "m.gguf", "file_args": {"--mtp-model": "leak.gguf"}})");
  RecipeSpec leak;
  std::string err;
  Check(
      !superroc::cli::ParseRecipeFile((mine / "r2.json").string(), &leak,
                                      &err) &&
          err.find("resolves outside the recipe's folder") != std::string::npos,
      "a link to a non-blob file outside is still refused (got: " + err + ")");

  // --recipe auto through a renamed link to the snapshot file: the recipe
  // beside the snapshot file is found, and the model name matches.
  const fs::path linked = root / "links";
  fs::create_directories(linked);
  fs::create_symlink(snapshot / "m.gguf", linked / "my-model.gguf", ec);
  const std::string auto_path =
      superroc::cli::AutoRecipePathFor((linked / "my-model.gguf").string());
  Check(auto_path == (snapshot / "superroc-recipe.json").string(),
        "auto recipe found along the link chain (got: " + auto_path + ")");
  Check(superroc::cli::ModelBasenameMatches((linked / "my-model.gguf").string(),
                                            "m.gguf"),
        "model name matches a file along the link chain");
  Check(!superroc::cli::ModelBasenameMatches(
            (linked / "my-model.gguf").string(), "other.gguf"),
        "an unrelated model name does not match");
  RecipeSpec via_link;
  Check(MustParse(fs::path(auto_path), &via_link) &&
            via_link.file_args.count("--mtp-model") == 1,
        "the snapshot recipe found through the link parses with its sidecar");
  // A plain file with no link keeps the old rule: the recipe beside it.
  Write(root / "plain.gguf", "x");
  Check(superroc::cli::AutoRecipePathFor((root / "plain.gguf").string()) ==
            (root / "superroc-recipe.json").string(),
        "a plain model keeps the recipe beside it");
  // A folder with several files: each has the recipe of its name, and the
  // folder's own recipe serves the files without one.
  for (const char* name :
       {"A-FAST.gguf", "A-LEAN-00001-of-00003.gguf", "A-OLD.gguf"})
    Write(root / name, "x");
  for (const char* name : {"A-FAST.recipe.json", "A-LEAN.recipe.json",
                           "A-LEAN-00001.recipe.json", "superroc-recipe.json"})
    Write(root / name, "{}");
  for (const auto& [file, recipe] :
       {std::pair{"A-FAST.gguf", "A-FAST.recipe.json"},
        std::pair{"A-LEAN-00001-of-00003.gguf", "A-LEAN.recipe.json"},
        std::pair{"A-OLD.gguf", "superroc-recipe.json"}})
    Check(superroc::cli::AutoRecipePathFor((root / file).string()) ==
              (root / recipe).string(),
          std::string("--recipe auto of ") + file);
  fs::remove_all(root);
}

// A recipe that names its drafter in `notes`; `field` is the value of
// notes.drafter.
std::string DrafterRecipe(const std::string& field,
                          const std::string& mode = "dflash2",
                          const std::string& more = "") {
  return R"({"schema": "superroc-recipe/1", "model": "m.gguf", "args": )"
         R"(["--speculative", ")" +
         mode + R"("], "notes": {"text": "free", "drafter": )" + field + "}" +
         more + "}";
}

void TestDrafter() {
  using superroc::cli::FindRecipeDrafter;
  using superroc::cli::MergeRecipeArgs;
  const std::string sum(64, 'a');
  const std::string other(64, 'b');
  const std::string field =
      R"({"page": "who/drafts", "file": "small.gguf", "sha256": ")" + sum +
      R"("})";
  const std::vector<std::string> plain = {"llm", "-m", "m.gguf"};
  // The cache of this person is an empty folder for the whole test.
  const fs::path home = MakeDir("drafterhome");
  ::setenv("HF_HUB_CACHE", (home / "hub").c_str(), 1);

  const fs::path dir = MakeDir("drafter");
  Write(dir / "r.json", DrafterRecipe(field));
  RecipeSpec spec;
  std::string err;
  if (!MustParse(dir / "r.json", &spec) || !spec.drafter.has_value()) {
    Check(false, "drafter: the field is read");
    return;
  }
  Check(spec.drafter->page == "who/drafts" &&
            spec.drafter->file == "small.gguf" && spec.drafter->sha256 == sum &&
            spec.drafter->option == "--dflash-model",
        "drafter: page, file, sum and option");

  // Nowhere on this computer: the server starts without a drafter and one
  // line says which file is missing and where the page has it.
  Check(FindRecipeDrafter(&spec, &err) && spec.drafter_path.empty(),
        "drafter: not there");
  RecipeMerge merge = MergeRecipeArgs(spec, plain, TestFlag);
  Check(merge.error.empty(), "drafter: a missing file is not an error");
  Check(merge.extra.empty(), "drafter: the drafting is left out");
  Check(merge.log.size() == 1 &&
            merge.log[0].find("small.gguf is not on this computer") !=
                std::string::npos &&
            merge.log[0].find("https://huggingface.co/who/drafts") !=
                std::string::npos,
        "drafter: one line names the file and the page (got: " +
            (merge.log.empty() ? std::string("none") : merge.log[0]) + ")");

  // In the cache: a link whose target is named after the sum.
  const fs::path page = home / "hub" / "models--who--drafts";
  fs::create_directories(page / "blobs");
  fs::create_directories(page / "snapshots" / "one");
  Write(page / "blobs" / other, "x");
  fs::create_symlink("../../blobs/" + other,
                     page / "snapshots" / "one" / "small.gguf");
  Check(FindRecipeDrafter(&spec, &err) && spec.drafter_path.empty(),
        "drafter: a cached file with another sum is another file");
  fs::create_directories(page / "snapshots" / "two");
  Write(page / "blobs" / sum, "x");
  fs::create_symlink("../../blobs/" + sum,
                     page / "snapshots" / "two" / "small.gguf");
  Check(FindRecipeDrafter(&spec, &err) &&
            spec.drafter_path ==
                (page / "snapshots" / "two" / "small.gguf").string(),
        "drafter: found in the cache (got: " + spec.drafter_path + ")");
  // The same command line form of the mode changes nothing.
  merge = MergeRecipeArgs(
      spec, {"llm", "-m", "m.gguf", "--speculative=dflash2"}, TestFlag);
  Check(merge.error.empty() &&
            (merge.extra ==
             std::vector<std::string>{"--dflash-model", spec.drafter_path}),
        "drafter: appended beside the same mode on the command line");

  // Beside the recipe: first choice, as an absolute path.
  Write(dir / "small.gguf", "x");
  Check(FindRecipeDrafter(&spec, &err) &&
            spec.drafter_path == (dir / "small.gguf").string(),
        "drafter: beside the recipe comes first");
  merge = MergeRecipeArgs(spec, plain, TestFlag);
  Check(merge.error.empty() &&
            (merge.extra == std::vector<std::string>{"--speculative", "dflash2",
                                                     "--dflash-model",
                                                     spec.drafter_path}) &&
            merge.log.back() ==
                "[recipe] arg --dflash-model " + spec.drafter_path,
        "drafter: appended last and logged");

  // A drafter option on the command line always wins.
  merge = MergeRecipeArgs(
      spec, {"llm", "-m", "m.gguf", "--dflash-model", "/mine.gguf"}, TestFlag);
  Check(
      merge.error.empty() &&
          (merge.extra == std::vector<std::string>{"--speculative", "dflash2"}),
      "drafter: the command line's own file wins");
  // Another way to draft on the command line: the recipe's drafter is of no
  // use to it.
  merge = MergeRecipeArgs(spec, {"llm", "-m", "m.gguf", "--speculative", "off"},
                          TestFlag);
  Check(merge.error.empty() && merge.extra.empty(),
        "drafter: left out when the command line drafts another way");

  // A recipe in one cache finds the drafter in the same cache.
  const fs::path far = home / "far";
  const fs::path mine = far / "models--me--model" / "snapshots" / "x";
  const fs::path its = far / "models--who--drafts" / "snapshots" / "y";
  fs::create_directories(mine);
  fs::create_directories(its);
  Write(mine / "r.json", DrafterRecipe(field, "dspark"));
  Write(its / "small.gguf", "x");
  RecipeSpec cached;
  Check(MustParse(mine / "r.json", &cached) &&
            FindRecipeDrafter(&cached, &err) &&
            cached.drafter->option == "--dspark-model" &&
            fs::path(cached.drafter_path) == fs::canonical(its / "small.gguf"),
        "drafter: the cache the recipe lies in (got: " + cached.drafter_path +
            ")");
  ::unsetenv("HF_HUB_CACHE");

  // An old recipe without the new entry: the drafting it asks for is left
  // alone when the command line names the file.
  Write(dir / "old.json", R"({"schema": "superroc-recipe/1", "model": )"
                          R"("m.gguf", "args": ["--speculative", "dflash2"]})");
  RecipeSpec old;
  Check(MustParse(dir / "old.json", &old) && !old.drafter.has_value(),
        "drafter: an old recipe names none");
  merge = MergeRecipeArgs(
      old, {"llm", "-m", "m.gguf", "--dflash-model", "/mine.gguf"}, TestFlag);
  Check(
      merge.error.empty() &&
          (merge.extra == std::vector<std::string>{"--speculative", "dflash2"}),
      "drafter: an old recipe with the file on the command line is as before");
  // Without that file the drafting cannot work: it is left out and one line
  // says so.
  merge = MergeRecipeArgs(old, plain, TestFlag);
  Check(merge.error.empty() && merge.extra.empty(),
        "drafter: an old recipe without a drafter starts without one");
  Check(merge.log.size() == 1 &&
            merge.log[0].find("no drafter for --speculative dflash2") !=
                std::string::npos,
        "drafter: one line says there is none (got: " +
            (merge.log.empty() ? std::string("none") : merge.log[0]) + ")");

  // MTP drafts with a block inside the model file: a recipe that asks for it
  // without a file of its own is left alone.
  Write(dir / "mtp.json", R"({"schema": "superroc-recipe/1", "model": "m.gguf")"
                          R"(, "args": ["--speculative", "mtp"]})");
  RecipeSpec mtp;
  Check(MustParse(dir / "mtp.json", &mtp), "drafter: an mtp recipe parses");
  merge = MergeRecipeArgs(mtp, plain, TestFlag);
  Check(merge.error.empty() &&
            (merge.extra == std::vector<std::string>{"--speculative", "mtp"}) &&
            merge.log.size() == 1 &&
            merge.log[0] == "[recipe] arg --speculative mtp",
        "drafter: mtp is left as it was");

  // No field, or notes that are only text: nothing changes.
  Write(dir / "none.json", R"({"schema": "superroc-recipe/1", "model": )"
                           R"("m.gguf", "notes": {"text": "free"}})");
  RecipeSpec none;
  Check(MustParse(dir / "none.json", &none) && !none.drafter.has_value(),
        "drafter: notes without the field");

  // A link that leads out of the folder is refused like any other sidecar.
  Write(home / "outside.gguf", "x");
  fs::remove(dir / "small.gguf");
  fs::create_symlink(home / "outside.gguf", dir / "small.gguf");
  Check(!FindRecipeDrafter(&spec, &err) &&
            err.find("outside the recipe's folder") != std::string::npos,
        "drafter: a link out of the folder is refused");

  const auto refuse = [](const std::string& tag, const std::string& body,
                         const std::string& want) {
    MustRefuseFile("drafter " + tag, body, "notes.drafter " + want);
  };
  const auto with = [&](const std::string& p, const std::string& f,
                        const std::string& s) {
    return R"({"page": ")" + p + R"(", "file": ")" + f + R"(", "sha256": ")" +
           s + R"("})";
  };
  refuse("text", DrafterRecipe(R"("small.gguf")"), "must be an object");
  refuse("unknown key", DrafterRecipe(R"({"pages": "a/b"})"),
         "has the unknown key 'pages'");
  refuse("no owner", DrafterRecipe(with("drafts", "a.gguf", sum)),
         "needs page");
  refuse("address", DrafterRecipe(with("https://x/y", "a.gguf", sum)),
         "needs page");
  refuse("up", DrafterRecipe(with("../y", "a.gguf", sum)), "needs page");
  refuse("folder", DrafterRecipe(with("a/b", "c/a.gguf", sum)), "needs file");
  refuse("dots", DrafterRecipe(with("a/b", "..gguf", sum)), "needs file");
  refuse("not a model", DrafterRecipe(with("a/b", "a.sh", sum)), "needs file");
  refuse("short sum", DrafterRecipe(with("a/b", "a.gguf", "ab")),
         "needs sha256");
  refuse("capitals", DrafterRecipe(with("a/b", "a.gguf", std::string(64, 'A'))),
         "needs sha256");
  refuse("no mode", DrafterRecipe(field, "off"), "needs --speculative");
  refuse("two modes", DrafterRecipe(field, "dflash2+mtp"),
         "needs --speculative");
  refuse("twice",
         DrafterRecipe(field, "dflash2",
                       R"(, "file_args": {"--dflash-model": "sidecar.gguf"})"),
         "and file_args both name --dflash-model");
  fs::remove_all(dir);
  fs::remove_all(home);
}

// An argument names the folder with the model pages (docs/models).
int main(int argc, char** argv) {
  TestGoodFile();
  TestDflashDrafterFile();
  TestRefusals();
  TestFileArgsRefusals();
  TestLauncherOwnedRefusals();
  TestSymlinkAndNegative();
  TestHubCacheLinks();
  TestDrafter();
  TestCanonicalMerge();
  TestThinkingFlagsMerge();
  TestAppliedSubset();
  TestFileArgsMerge();
  TestEnvPrecedence();
  TestCmdlinePrecedence();
  TestRelativeFiles();
  TestOverlayFileList();
  TestSplitOverlayFiles();
  TestRawScan();
  TestEnvSafety();
  TestPrescan();
  TestFamilyTable();
  TestRecipeChoice();
  TestFamilyApply();
  TestRaon1FamilyRecipe();
  TestFamilyPrescan();
  TestTunePrescan();
  TestCheckedLayouts();
  TestRecipeSettingAndOtherCommands();
  if (argc > 1) {
    TestShippedRecipes(argv[1]);
  }
  if (failures == 0) {
    std::cout << "recipe_test PASS\n";
    return 0;
  }
  std::cout << "recipe_test FAIL (" << failures << " failures)\n";
  return 1;
}
