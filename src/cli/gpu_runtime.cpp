#include "src/cli/gpu_runtime.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <system_error>

namespace superroc::cli {

namespace {

constexpr std::string_view kOption = "--runtime";
constexpr const char* kChoice = "SUPERROC_RUNTIME";
constexpr const char* kLibrary = "SUPERROC_HRX_LIBRARY";
constexpr const char* kLoaded = "SUPERROC_HRX_LOADED";

std::string Env(const char* name) {
  const char* const text = std::getenv(name);
  return text == nullptr ? std::string() : std::string(text);
}

bool SameFile(const std::string& a, const std::string& b) {
  std::error_code error;
  return std::filesystem::equivalent(a, b, error) && !error;
}

/// The file whose HIP calls the program reaches, empty without one.
std::string AnsweringLibrary() {
  void* const call = dlsym(RTLD_DEFAULT, "hipGetDeviceCount");
  Dl_info info{};
  if (call == nullptr || dladdr(call, &info) == 0 || info.dli_fname == nullptr)
    return {};
  return info.dli_fname;
}

}  // namespace

GpuRuntimePlan PlanGpuRuntime(std::span<const char* const> args,
                              const GpuRuntimeEnv& env,
                              const std::string& beside) {
  GpuRuntimePlan plan;
  std::string choice = env.choice;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (i > 0 && arg == kOption) {
      if (i + 1 == args.size()) {
        plan.error = "--runtime needs hip or hrx";
        return plan;
      }
      choice = args[++i];
    } else if (i > 0 && arg.starts_with(kOption) &&
               arg.substr(kOption.size()).starts_with('=')) {
      choice = arg.substr(kOption.size() + 1);
    } else {
      plan.args.emplace_back(arg);
    }
  }
  if (choice.empty() || choice == "hip")
    return plan;
  if (choice != "hrx") {
    plan.error = "unknown GPU runtime '" + choice + "': use hip or hrx";
    return plan;
  }
  const std::string library = env.library.empty() ? beside : env.library;
  if (!env.loaded.empty()) {
    plan.check = true;
    plan.library = env.loaded;
  } else {
    plan.preload = library;
  }
  return plan;
}

int ApplyGpuRuntime(std::span<const char* const> given,
                    std::vector<std::string>* args) {
  std::error_code error;
  const std::filesystem::path program =
      std::filesystem::read_symlink("/proc/self/exe", error);
  const std::string beside =
      (program.parent_path().parent_path() / "lib/hrx/libamdhip64.so.7")
          .string();
  const GpuRuntimePlan plan = PlanGpuRuntime(
      given, {Env(kChoice), Env(kLibrary), Env(kLoaded)}, beside);
  if (!plan.error.empty()) {
    std::fprintf(stderr, "superroc: %s\n", plan.error.c_str());
    return 2;
  }
  *args = plan.args;
  if (plan.check) {
    // A library that cannot be loaded is only a warning of the linker, and the
    // program would go on with HIP without a word.
    const std::string answering = AnsweringLibrary();
    if (!SameFile(answering, plan.library)) {
      std::fprintf(stderr,
                   "superroc: the HRX library did not load: %s\n"
                   "superroc: the GPU calls would go to %s\n",
                   plan.library.c_str(),
                   answering.empty() ? "nothing" : answering.c_str());
      return 1;
    }
    std::fprintf(stderr, "[runtime] hrx library=%s\n", plan.library.c_str());
    return 0;
  }
  if (plan.preload.empty())
    return 0;
  if (!std::filesystem::is_regular_file(plan.preload, error)) {
    std::fprintf(stderr,
                 "superroc: no HRX library at %s\n"
                 "superroc: build it with tools/hrx/build.sh, or name one in "
                 "SUPERROC_HRX_LIBRARY (docs/HRX.md)\n",
                 plan.preload.c_str());
    return 1;
  }
  const std::string old = Env("LD_PRELOAD");
  const std::string preload =
      old.empty() ? plan.preload : plan.preload + ":" + old;
  setenv("LD_PRELOAD", preload.c_str(), 1);
  setenv(kChoice, "hrx", 1);
  setenv(kLoaded, plan.preload.c_str(), 1);
  std::vector<char*> argv;
  for (std::string& arg : *args)
    argv.push_back(arg.data());
  argv.push_back(nullptr);
  execv("/proc/self/exe", argv.data());
  std::fprintf(stderr, "superroc: the start with HRX failed: %s\n",
               std::strerror(errno));
  return 1;
}

}  // namespace superroc::cli
