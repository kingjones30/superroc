#include "src/cli/logits/logits.hpp"

#include "src/cli/arg_parser.hpp"
#include "src/cli/logits/ids.hpp"
#include "src/cli/logits/rows.hpp"
#include "src/cli/logits/write.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/core/gguf_reader.hpp"

#ifdef ENGINE_ENABLE_HIP
#include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef ENGINE_ENABLE_HIP
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

#ifndef SUPERROC_RELEASE_VERSION
#define SUPERROC_RELEASE_VERSION "development"
#endif
#ifndef SUPERROC_REVISION
#define SUPERROC_REVISION "unknown"
#endif

namespace superroc::cli {
namespace {

#ifdef ENGINE_ENABLE_HIP
char** Environ() {
#ifdef __APPLE__
  return *_NSGetEnviron();
#else
  return environ;
#endif
}
#endif

std::size_t HeaderVocab(const core::GgufReader& reader) {
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  std::size_t vocab = tokens.size();
  if (auto unpadded =
          reader.GetMetadataUint32("inkling2_loop.vocab_size_unpadded")) {
    if (*unpadded != 0 && *unpadded < vocab) {
      vocab = *unpadded;
    }
  }
  if (auto unpadded = reader.GetMetadataUint32("vocab_size_unpadded")) {
    if (*unpadded != 0 && (vocab == 0 || *unpadded < vocab)) {
      vocab = *unpadded;
    }
  }
  return vocab;
}

#ifdef ENGINE_ENABLE_HIP
void DisableDrafting() {
  for (const char* key : {"SUPERROC_FN_SPLIT_HEAD", "SUPERROC_MTP_SPLIT_HEAD",
                          "SUPERROC_SPEC_CTRL"}) {
    (void)setenv(key, "0", 1);
  }
}

std::vector<std::pair<std::string, std::string>> SuperrocEnv() {
  std::vector<std::pair<std::string, std::string>> out;
  for (char** e = Environ(); e != nullptr && *e != nullptr; ++e) {
    const std::string_view entry(*e);
    if (!entry.starts_with("SUPERROC_")) {
      continue;
    }
    const auto eq = entry.find('=');
    if (eq == std::string_view::npos) {
      continue;
    }
    out.emplace_back(std::string(entry.substr(0, eq)),
                     std::string(entry.substr(eq + 1)));
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string DeviceName() {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
    return prop.name;
  }
  return {};
}
#endif

void PrintHelp() {
  ArgParser parser("superroc logits",
                   "Write every logit row of every text for quality tests.");
  std::string model;
  std::string ids;
  std::string out;
  std::string path = "prompt";
  std::string recipe = "tuned";
  std::uint32_t context = 0;
  bool all_rows = false;
  parser.AddOption("-m", "--model", "MODEL.gguf", "Model file", "Model",
                   &model);
  parser.AddOption("", "--ids", "FILE", "Token ids, or - for standard input",
                   "Input", &ids);
  parser.AddOption("", "--out", "DIR", "Output directory", "Output", &out);
  parser.AddOption("", "--path", "prompt|reply",
                   "prompt pass (default) or reply steps", "Run", &path);
  parser.AddOption("", "--recipe", "tuned|exact|off",
                   "Family switches (default tuned)", "Run", &recipe);
  parser.AddOption("", "--context", "N", "Context length", "Run", &context);
  parser.AddFlag("", "--all-rows", "Write a row for every id", "Run",
                 &all_rows);
  parser.PrintHelp();
}

}  // namespace

int RunLogits(std::span<const char* const> args) {
  ArgParser parser("superroc logits",
                   "Write every logit row of every text for quality tests.");
  std::string model;
  std::string ids_path;
  std::string out_dir;
  std::string path = "prompt";
  std::string recipe = "tuned";
  std::uint32_t context = 0;
  bool all_rows = false;
  parser.AddOption("-m", "--model", "MODEL.gguf", "Model file", "Model",
                   &model);
  parser.AddOption("", "--ids", "FILE", "Token ids, or - for standard input",
                   "Input", &ids_path);
  parser.AddOption("", "--out", "DIR", "Output directory", "Output", &out_dir);
  parser.AddOption("", "--path", "prompt|reply",
                   "prompt pass (default) or reply steps", "Run", &path);
  parser.AddOption("", "--recipe", "tuned|exact|off",
                   "Family switches (default tuned)", "Run", &recipe);
  parser.AddOption("", "--context", "N", "Context length", "Run", &context);
  parser.AddFlag("", "--all-rows", "Write a row for every id", "Run",
                 &all_rows);

  std::string parse_error;
  if (!parser.Parse(args, &parse_error)) {
    std::cerr << parse_error << "\n";
    return 2;
  }
  if (parser.IsHelpRequested()) {
    PrintHelp();
    return 0;
  }
  if (model.empty() || ids_path.empty() || out_dir.empty()) {
    std::cerr << "logits needs --model, --ids and --out\n";
    return 2;
  }
  if (path != "prompt" && path != "reply") {
    std::cerr << "--path must be prompt or reply\n";
    return 2;
  }
  if (recipe != "tuned" && recipe != "exact" && recipe != "off") {
    std::cerr << "--recipe must be tuned, exact or off\n";
    return 2;
  }

  std::string header_error;
  auto reader = core::GgufReader::OpenFile(
      model, &header_error, core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    std::cerr << (header_error.empty() ? "cannot read model" : header_error)
              << "\n";
    return 2;
  }
  const std::string arch(
      reader->GetMetadataString("general.architecture").value_or(""));
  const std::size_t vocab = HeaderVocab(*reader);
  reader.reset();
  if (arch.empty() || vocab == 0) {
    std::cerr << "model header has no architecture or vocabulary\n";
    return 2;
  }

  std::ifstream ids_file;
  std::istream* ids_in = &std::cin;
  if (ids_path != "-") {
    ids_file.open(ids_path);
    if (!ids_file) {
      std::cerr << "cannot open " << ids_path << "\n";
      return 2;
    }
    ids_in = &ids_file;
  }
  std::vector<logits::Text> texts;
  std::string ids_error;
  if (!logits::ParseIds(*ids_in, vocab, &texts, &ids_error)) {
    std::cerr << ids_error << "\n";
    return 2;
  }

  std::size_t longest = 1;
  for (const logits::Text& text : texts) {
    const std::size_t feed = logits::RowsFor(text.ids.size(), all_rows);
    longest = std::max(longest, std::max(feed, text.ids.size()));
  }
  if (context == 0) {
    context = static_cast<std::uint32_t>(longest);
  }
  for (const logits::Text& text : texts) {
    const std::size_t feed = logits::RowsFor(text.ids.size(), all_rows);
    if (feed > context) {
      std::cerr << "text " << text.w << " is longer than --context\n";
      return 2;
    }
  }

  if (arch != "qwen4exp" && arch != "muse-glimmer" && arch != "flint" &&
      arch != "inkling2_loop" && arch != "qwen35" && arch != "qwen35moe" &&
      arch != "nemochonk" && arch != "lfm2" && arch != "gemma4") {
    std::cerr << "logits does not support '" << arch
              << "'; supported: qwen4exp, muse-glimmer, flint, inkling2_loop, "
                 "qwen35, qwen35moe, nemochonk, lfm2, gemma4\n";
    return 2;
  }

#ifndef ENGINE_ENABLE_HIP
  std::cerr << "needs a GPU build\n";
  return 2;
#else
  if (recipe != "off") {
    std::string facts_error;
    const auto facts = ReadModelHeaderFacts(model, &facts_error);
    if (!facts.has_value()) {
      std::cerr << facts_error << "\n";
      return 2;
    }
    (void)ApplyFamilyEnv(facts->arch, recipe == "tuned", nullptr,
                         facts->layout_id);
  }
  DisableDrafting();

  std::string dir_error;
  const int prepared = logits::PrepareOutDir(out_dir, texts, &dir_error);
  if (prepared != 0) {
    std::cerr << dir_error << "\n";
    return prepared;
  }
  const std::uint64_t needed = logits::BytesNeeded(texts, vocab, all_rows);
  const int space = logits::CheckFreeSpace(out_dir, needed, &dir_error);
  if (space != 0) {
    std::cerr << dir_error << "\n";
    return space;
  }

  std::string open_error;
  auto source = OpenRowSource(model, arch, context, &open_error);
  if (!source) {
    std::cerr << (open_error.empty() ? "cannot load model" : open_error)
              << "\n";
    return open_error.find("not supported") != std::string::npos ? 2 : 1;
  }
  if (source->vocab() > vocab) {
    const auto actual = logits::BytesNeeded(texts, source->vocab(), all_rows);
    const int resized = logits::CheckFreeSpace(out_dir, actual, &dir_error);
    if (resized != 0) {
      std::cerr << dir_error << "\n";
      return resized;
    }
  }

  logits::ManifestInfo info;
  info.version = SUPERROC_RELEASE_VERSION;
  info.commit = SUPERROC_REVISION;
  info.model = model;
  std::error_code size_ec;
  info.file_size = std::filesystem::file_size(model, size_ec);
  info.architecture = arch;
  info.vocabulary = source->vocab();
  info.path = path;
  info.recipe = recipe;
  if (const char* overlay = std::getenv("SUPERROC_TENSOR_OVERLAY")) {
    info.overlay = overlay;
  }
  info.env = SuperrocEnv();
  info.device = DeviceName();

  std::string write_error;
  const int wrote = logits::WriteLogits(out_dir, texts, all_rows, source.get(),
                                        info, std::cerr, &write_error);
  if (wrote != 0) {
    std::cerr << write_error << "\n";
  }
  return wrote;
#endif
}

}  // namespace superroc::cli
