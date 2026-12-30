#include "src/core/amd/target.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/banner.hpp"
#include "src/cli/bench/bench.hpp"
#include "src/cli/device_gate.hpp"
#include "src/cli/diagnose/diagnose.h"
#include "src/cli/eval/eval.hpp"
#include "src/cli/fetch/fetch.hpp"
#include "src/cli/fetch/fetch_plan.hpp"
#include "src/cli/gpu_runtime.hpp"
#include "src/cli/logits/logits.hpp"
#include "src/cli/prompt/prompt.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/cli/serve/serve.hpp"
#include "src/cli/transcribe/transcribe.hpp"
#include "src/cli/tune/tune.hpp"
#include "src/cli/video/video.hpp"
#include "src/core/driver_memory.hpp"
#include "src/core/gpu_runtime_environment.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/stop_behind_pass.hpp"
#endif

#ifndef SUPERROC_RELEASE_VERSION
#define SUPERROC_RELEASE_VERSION "development"
#endif
#ifndef SUPERROC_REVISION
#define SUPERROC_REVISION "unknown"
#endif

constexpr std::string_view kSuperROCReleaseVersion = SUPERROC_RELEASE_VERSION;
constexpr std::string_view kSuperROCRevision = SUPERROC_REVISION;

namespace superroc::cli {
int QualityCapture(std::span<const char* const>);
}

namespace {

// Super Roc: name help output after the invoked binary basename.
std::string_view Basename(std::string_view path) {
  const std::string_view::size_type slash = path.find_last_of('/');
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

// The program a stored tune result belongs to.
std::string EngineVersion() {
  return std::string(kSuperROCReleaseVersion) + " (" +
         std::string(kSuperROCRevision) + ")";
}

void print_version() {
  // Super Roc: product identity; internal names stay superroc.
  std::cout << "Super Roc " << kSuperROCReleaseVersion << " ("
            << kSuperROCRevision
            << ") - engine lineage: upstream v0.19.0 (MIT)\n";
}

// Ctrl-C and SIGTERM end these commands behind the running pass of the GPU.
void StopBehindGpuWork() {
#if defined(ENGINE_ENABLE_HIP)
  superroc::core::StopBehindRunningPass([] { (void)hipDeviceSynchronize(); });
#endif
}

void print_help(std::string_view program_name) {
  std::cout
      << "Usage: " << program_name
      << " <COMMAND> [OPTIONS]\n\n"
      // Super Roc: product identity.
      << "Super Roc - fast LLM inference for AMD (" SUPERROC_COMPILED_TARGET
         "): "
         "ROCmFP4 quants, MTP/DSpark drafting, prompt cache.\n\n"
      << "Commands:\n"
      << "  serve          Start the OpenAI-compatible HTTP server\n"
      << "  prompt         Execute one prompt request and exit\n"
      << "  chat           Start an interactive terminal conversation\n"
      << "  fetch          Download a Loom page for local use\n"
      << "  quality-capture  Capture Qwen4 probabilities for v2 scoring\n"
      << "  logits         Write every logit row of every text\n"
      << "  bench          Benchmark prompt processing and token generation\n"
      << "  eval           Evaluate an OpenAI-compatible text server\n"
      << "  video          Generate MiniMax H3 text-to-video\n"
      << "  transcribe     Transcribe WAV audio with Qwen3-ASR-1.7B\n"
      << "  diagnose       Inspect system hardware, memory, and drivers\n"
      << "  recipe         Print a model's family and built-in switches\n"
      << "  tune           Find the fastest prompt kernels for this machine\n"
      << "  help           Print help for a specific command\n\n"
      << "Run '" << program_name << " help <COMMAND>' or '" << program_name
      << " <COMMAND> --help' for details on a command\n\n"
      << "Options:\n"
      << "  -h, --help     Print help\n"
      << "  -v, --version  Print version\n";
}

bool IsLoomPage(const std::string& value) {
  return value.size() > 5 && value.compare(0, 5, "loom:") == 0;
}

// `-m loom:OWNER/PAGE[#PRESET]` names a page `superroc fetch` put on disk:
// rewrite it to the loom-gguf: spec of that folder, or say the one command
// that fetches it. Returns the process exit code; 0 leaves every model spec
// ready for the command line.
int ResolveLoomModels(std::vector<std::string>* words) {
  if (words->size() < 2 || (*words)[1] == "fetch")
    return 0;
  // recipe and bench also take the model as a bare argument, as they take
  // `loom-gguf:PACKAGE` there.
  const bool positional_model =
      (*words)[1] == "recipe" || (*words)[1] == "bench";
  constexpr std::string_view kInline = "--model=";
  // The loom-gguf spec of a fetched page, or the fetch command to run.
  const auto rewrite = [](const std::string& value,
                          std::string* rewritten) -> int {
    superroc::cli::fetch::PageSpec spec;
    std::string err;
    if (!superroc::cli::fetch::ParseModelSpec(value, &spec, &err)) {
      std::cerr << "Error: " << err << "\n";
      return 2;
    }
    const std::filesystem::path dir = superroc::cli::fetch::PageDir(spec);
    if (!std::filesystem::is_regular_file(dir / "model.json")) {
      std::cerr << "Error: loom:" << spec.id()
                << " is not fetched yet. Fetch it with:\n  "
                << spec.fetch_command() << "\n";
      return 2;
    }
    const std::string preset =
        spec.has_preset ? spec.preset
                        : superroc::cli::fetch::ReadFetchedPreset(dir);
    *rewritten = "loom-gguf:" + dir.string();
    if (!preset.empty())
      *rewritten += "#" + preset;
    return 0;
  };
  std::vector<std::string> out;
  out.reserve(words->size());
  for (std::size_t i = 0; i < words->size(); ++i) {
    const std::string& word = (*words)[i];
    const bool split = word == "-m" || word == "--model";
    const bool inline_form = !split && word.starts_with(kInline);
    if (!split && !inline_form) {
      if (positional_model && i > 0 && IsLoomPage(word)) {
        std::string rewritten;
        if (const int failed = rewrite(word, &rewritten); failed != 0)
          return failed;
        out.push_back(std::move(rewritten));
        continue;
      }
      out.push_back(word);
      continue;
    }
    if (split && i + 1 >= words->size()) {
      out.push_back(word);
      continue;
    }
    const std::string value =
        split ? (*words)[i + 1] : word.substr(kInline.size());
    if (!IsLoomPage(value)) {
      out.push_back(word);
      continue;
    }
    std::string rewritten;
    if (const int failed = rewrite(value, &rewritten); failed != 0)
      return failed;
    out.emplace_back("--model");
    out.push_back(std::move(rewritten));
    if (split)
      ++i;
  }
  *words = std::move(out);
  return 0;
}

int run(std::span<const char* const> args) {
  if (args.empty()) {
    std::cerr << "Error: missing command or option\n";
    print_help("superroc");  // Super Roc: no argv[0] when argc==0; default to
                             // product name.
    return 2;
  }

  // Super Roc: basename so the binary and its previous-name link each name
  // themselves.
  const std::string_view program_name = Basename(args[0]);
  const auto options = args.subspan(1);

  if (options.empty()) {
    print_help(program_name);
    return 0;
  }

  const std::string_view first_arg = options[0];
  if (first_arg == "--version" || first_arg == "-v") {
    print_version();
    return 0;
  }

  if (first_arg == "--help" || first_arg == "-h") {
    print_help(program_name);
    return 0;
  }

  if (first_arg == "help") {
    if (options.size() <= 1) {
      print_help(program_name);
      return 0;
    }
    const std::string_view sub = options[1];
    const std::array<const char*, 1> help_flag = {"--help"};
    if (sub == "fetch") {
      return superroc::cli::RunFetch(help_flag);
    }
    if (sub == "serve") {
      if (options.size() > 2) {
        const std::array<const char*, 2> serve_help_flags = {options[2],
                                                             "--help"};
        return superroc::cli::RunServe(serve_help_flags);
      }
      return superroc::cli::RunServe(help_flag);
    }
    if (sub == "prompt") {
      return superroc::cli::RunPrompt(help_flag);
    }
    if (sub == "bench") {
      return superroc::cli::RunBench(help_flag);
    }
    if (sub == "logits") {
      const std::array<const char*, 1> logits_help = {"--help"};
      return superroc::cli::RunLogits(logits_help);
    }
    if (sub == "eval") {
      return superroc::cli::RunEval(help_flag);
    }
    if (sub == "video") {
      return superroc::cli::RunVideo(help_flag);
    }
    if (sub == "transcribe") {
      return superroc::cli::RunTranscribe(help_flag);
    }
    if (sub == "chat") {
      return superroc::cli::RunChat(help_flag);
    }
    if (sub == "probe") {
      return superroc::cli::RunProbe(help_flag);
    }
    if (sub == "diagnose") {
      return superroc::cli::RunDiagnose(help_flag);
    }
    if (sub == "recipe") {
      return superroc::cli::RunRecipe(help_flag);
    }
    if (sub == "tune") {
      return superroc::cli::RunTune(help_flag, EngineVersion());
    }
    std::cerr << "Error: unknown help topic '" << sub << "'\n";
    print_help(program_name);
    return 2;
  }

#if defined(ENGINE_ENABLE_HIP)
  if (superroc::cli::NeedsMatchingDevice(options)) {
    // Refuse only a card that is there and does not match. Without a visible
    // device the command itself reports what it could not do.
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess &&
        !superroc::amd::Matches(prop.gcnArchName)) {
      std::cerr << "Super Roc built for " SUPERROC_COMPILED_TARGET
                << ", HIP device 0 reports " << prop.gcnArchName
                << ". Select the matching build or set HIP_VISIBLE_DEVICES.\n";
      return 2;
    }
    if (superroc::amd::kPreview) {
      std::cerr << "Experimental AMD build " SUPERROC_COMPILED_TARGET
                << ". Validate results on this device before use.\n";
    }
  }
#endif
  superroc::cli::PrintStartupBanner(kSuperROCReleaseVersion, options);

  if (first_arg == "fetch") {
    return superroc::cli::RunFetch(options.subspan(1));
  }

  if (first_arg == "probe") {
    return superroc::cli::RunProbe(options.subspan(1));
  }

  if (first_arg == "diagnose") {
    return superroc::cli::RunDiagnose(options);
  }

  if (first_arg == "quality-capture") {
    StopBehindGpuWork();
    return superroc::cli::QualityCapture(options.subspan(1));
  }

  if (first_arg == "logits") {
    StopBehindGpuWork();
    return superroc::cli::RunLogits(options.subspan(1));
  }

  if (first_arg == "bench") {
    StopBehindGpuWork();
    return superroc::cli::RunBench(options.subspan(1),
                                   superroc::cli::LoadServedBenchModel);
  }

  if (first_arg == "eval") {
    return superroc::cli::RunEval(options.subspan(1));
  }

  if (first_arg == "prompt") {
    StopBehindGpuWork();
    return superroc::cli::RunPrompt(options.subspan(1));
  }

  if (first_arg == "video") {
    return superroc::cli::RunVideo(options.subspan(1));
  }

  if (first_arg == "transcribe") {
    return superroc::cli::RunTranscribe(options.subspan(1));
  }

  if (first_arg == "chat") {
    StopBehindGpuWork();
    return superroc::cli::RunChat(options.subspan(1));
  }

  if (first_arg == "serve") {
    return superroc::cli::RunServe(options.subspan(1));
  }

  if (first_arg == "recipe") {
    return superroc::cli::RunRecipe(options.subspan(1));
  }

  if (first_arg == "tune") {
    return superroc::cli::RunTune(options.subspan(1), EngineVersion());
  }

  std::cerr << "Error: unknown command '" << first_arg << "'\n";
  print_help(program_name);
  return 2;
}

void ApplyHipSpinFlag() {
  const char* e = std::getenv("SUPERROC_HIP_SPIN");
  if (e == nullptr || e[0] != '1' || e[1] != '\0')
    return;
#if !defined(ENGINE_ENABLE_HIP)
  // A CPU-only build has no HIP runtime to configure.
  std::fprintf(stderr, "SUPERROC_HIP_SPIN ignored: built without HIP\n");
#else
  const hipError_t st = hipSetDeviceFlags(hipDeviceScheduleSpin);
  if (st == hipSuccess) {
    std::fprintf(stderr, "SUPERROC_HIP_SPIN hipDeviceScheduleSpin\n");
  } else {
    std::fprintf(stderr, "SUPERROC_HIP_SPIN hipSetDeviceFlags failed\n");
  }
#endif
}

}  // namespace

int main(int argc, char* argv[]) {
  // HIP or HRX, before the first GPU call. With HRX the program starts once
  // more, and this returns in the second start.
  std::vector<std::string> kept;
  if (const int failed = superroc::cli::ApplyGpuRuntime(
          {argv, static_cast<std::size_t>(argc)}, &kept);
      failed != 0)
    return failed;
  // `-m loom:OWNER/PAGE[#PRESET]` resolves before the recipe pre-scan, which
  // reads the model's switches from the fetched package.
  if (const int failed = ResolveLoomModels(&kept); failed != 0)
    return failed;
  std::vector<const char*> words;
  for (const std::string& word : kept)
    words.push_back(word.c_str());
  const std::span<const char* const> args(words);
  // Before anything can start the GPU runtime: it reads these once.
  if constexpr (superroc::amd::kIntegrated)
    superroc::core::ApplyGpuRuntimeDefaults();
  // Recipe pre-scan: apply the recipe's env/files before the first
  // SUPERROC_/LFN_ read. RunServe consults SUPERROC_HOST/PORT defaults and
  // several engine readers cache env in function-local statics on first call,
  // all before the llm options are parsed; the serve path re-validates, logs,
  // and merges the flags afterwards.
  if (const std::optional<int> early =
          superroc::cli::PrescanRecipeEnv(args, EngineVersion())) {
    return *early;
  }
  // Only on request: where the IOMMU is on, models with a DFlash2 drafter write
  // 5 to 7 percent slower with it. The recipe can name an overlay, so this
  // comes after it.
  if constexpr (superroc::amd::kIntegrated) {
    const char* const areas = std::getenv("SUPERROC_QUEUE_SAVE_AREAS");
    if (areas != nullptr && std::string_view(areas) == "driver" &&
        superroc::core::FitsDriverMemory(superroc::core::ModelFileBytes(args),
                                         superroc::core::DriverMemoryLimit()))
      superroc::core::TakeQueueSaveAreasFromDriver();
  }
  // After the runtime defaults and the recipe env: hipSetDeviceFlags starts the
  // HIP runtime.
  ApplyHipSpinFlag();
  return run(args);
}
