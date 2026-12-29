#pragma once

#include <span>
#include <string>
#include <vector>

namespace superroc::cli {

/// The library that answers the program's GPU calls.
///
/// The program is written against AMD's HIP. HRX, AMD's newer runtime, ships a
/// library with the same calls that talks to the kernel driver itself. The
/// dynamic linker binds these calls before main() runs, so choosing HRX starts
/// the program once more with that library in front.
struct GpuRuntimePlan {
  /// Set when the request cannot be carried out; nothing else counts then.
  std::string error;
  /// The command line without the runtime option.
  std::vector<std::string> args;
  /// The HRX library to put in front, empty to go on with what is loaded.
  std::string preload;
  /// True in the second start: `library` must answer the GPU calls now.
  bool check = false;
  std::string library;
};

/// What the environment says about the runtime. Empty = not set.
struct GpuRuntimeEnv {
  std::string choice;   ///< SUPERROC_RUNTIME: hip or hrx
  std::string library;  ///< SUPERROC_HRX_LIBRARY: a file to use instead
  std::string loaded;   ///< SUPERROC_HRX_LOADED: set for the second start
};

/// Reads `--runtime hip|hrx` (also `--runtime=...`) from anywhere in `args`,
/// else the environment. `beside` is where a release keeps its HRX library.
GpuRuntimePlan PlanGpuRuntime(std::span<const char* const> args,
                              const GpuRuntimeEnv& env,
                              const std::string& beside);

/// Applies the plan. Starts the program again when HRX was asked for and is not
/// loaded yet, so it returns only when the right library answers. `args`
/// receives the command line without the option. Returns 0, or the exit code of
/// a request that could not be carried out.
int ApplyGpuRuntime(std::span<const char* const> given,
                    std::vector<std::string>* args);

}  // namespace superroc::cli
