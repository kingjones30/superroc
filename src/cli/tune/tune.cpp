#include "src/cli/tune/tune.hpp"

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <system_error>
#include <thread>

#include "src/cli/arg_parser.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/core/diagnostics/gpu_queues.h"
#include "src/core/env.hpp"
#include "src/core/json.hpp"

namespace superroc::cli {
namespace {

// The text every process reads: one untimed read, then the timed ones.
constexpr int kPromptTokens = 4096;
constexpr int kReads = 3;

// Mean load of the GPU over a second in percent, negative when the kernel does
// not say. This process has not started the GPU runtime, so all of it is work
// of others.
double GpuLoad(const std::filesystem::path& device) {
  double sum = 0;
  constexpr int kSamples = 20;
  for (int i = 0; i < kSamples; ++i) {
    std::ifstream file(device / "gpu_busy_percent");
    double percent = 0;
    if (!(file >> percent)) {
      return -1;
    }
    sum += percent;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return sum / kSamples;
}

// Empty when no other program works on the GPU, else what to tell the user.
// The kernel's figure lags behind the end of our own process, so a busy GPU
// gets a few seconds to come to rest.
std::string OtherWork(const std::filesystem::path& device) {
  double load = 0;
  for (int i = 0; i < 5; ++i) {
    load = GpuLoad(device);
    if (load < 0) {
      const auto census = diagnostics::QueryQueueCensus();
      return census.processes == 0 ? std::string()
                                   : "another program holds the GPU, and this "
                                     "kernel does not say "
                                     "whether it works";
    }
    if (load < 5) {
      return {};
    }
  }
  return "another program uses the GPU (" +
         std::to_string(static_cast<int>(load)) + " % busy)";
}

// Runs this program's `bench` once with the given switches and returns the
// timed reads. On a failure it prints the last lines of the output.
std::vector<double> BenchOnce(const std::string& model,
                              const std::map<std::string, std::string>& env) {
  std::array<int, 2> pipe{};
  if (::pipe(pipe.data()) != 0) {
    std::cerr << "Error: no pipe for the measurement\n";
    return {};
  }
  const std::string tokens = std::to_string(kPromptTokens);
  const std::string reads = std::to_string(kReads);
  const std::array<const char*, 10> argv = {
      "superroc",     "bench", "-m",          model.c_str(), "-p",
      tokens.c_str(), "-r",    reads.c_str(), "--json",      nullptr};
  std::cout.flush();
  [[maybe_unused]] const pid_t self = ::getpid();
  const pid_t child = ::fork();
  if (child == 0) {
#if defined(__linux__)
    // Ends with this process, also when that is killed, before this line too.
    (void)::prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (::getppid() != self) {
      ::_exit(127);
    }
#endif
    for (const auto& [name, value] : env) {
      ::setenv(name.c_str(), value.c_str(), 1);
    }
    const int in = ::open("/dev/null", O_RDONLY);
    (void)::dup2(in, 0);
    (void)::dup2(pipe[1], 1);
    (void)::dup2(pipe[1], 2);
    ::close(pipe[0]);
    ::close(pipe[1]);
    ::execv("/proc/self/exe", const_cast<char* const*>(argv.data()));
    ::_exit(127);
  }
  ::close(pipe[1]);
  std::string output;
  std::array<char, 4096> chunk{};
  for (ssize_t n = 0;
       child > 0 && (n = ::read(pipe[0], chunk.data(), chunk.size())) != 0;) {
    if (n > 0) {
      output.append(chunk.data(), static_cast<std::size_t>(n));
    } else if (errno != EINTR) {
      break;
    }
  }
  ::close(pipe[0]);
  int status = -1;
  while (child > 0 && ::waitpid(child, &status, 0) < 0 && errno == EINTR) {
  }
  std::vector<double> out;
  if (child > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    const std::size_t at = output.rfind("{\"test\":");
    if (at != std::string::npos) {
      try {
        const json::Value line = json::parse(
            std::string_view(output).substr(at, output.find('\n', at) - at));
        if (const json::Value* values = line.find("tok_s")) {
          for (const json::Value& v : values->items()) {
            out.push_back(v.as_double());
          }
        }
      } catch (const std::exception&) {
        out.clear();
      }
    }
  }
  if (out.empty()) {
    const std::size_t keep = output.size() > 2000 ? output.size() - 2000 : 0;
    std::cerr << output.substr(keep) << "\nError: a measurement failed\n";
  }
  return out;
}

std::string UtcNow() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  (void)::gmtime_r(&now, &utc);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return text;
}

void Print(const TuneResult& result) {
  std::printf("GPU %s, driver %s, IOMMU %s, engine %s\n",
              result.key.gpu.c_str(), result.key.driver.c_str(),
              result.key.iommu.c_str(), result.key.engine.c_str());
  std::printf("Measured %s, prompts of %d tokens\n", result.time.c_str(),
              kPromptTokens);
  for (const TuneMeasurement& row : result.measured) {
    const TuneVerdict verdict = JudgeTune(row.arms);
    std::printf("%s (%s)\n", row.name.c_str(), row.env.c_str());
    for (std::size_t i = 0; i < row.arms.size(); ++i) {
      double low = 0;
      double high = 0;
      for (const double v : row.arms[i].tok_s) {
        low = low == 0 || v < low ? v : low;
        high = v > high ? v : high;
      }
      std::printf("  %-8s %8.1f to %.1f tok/s",
                  i == 0 ? "default" : row.arms[i].value.c_str(), low, high);
      if (i == 0) {
        std::printf("   spread %.2f %%", verdict.spread * 100);
      } else {
        std::printf("   %+.2f %%", verdict.gains[i] * 100);
      }
      std::printf("%s\n", i == row.winner ? "   <- used" : "");
    }
  }
  for (const std::string& name : result.left_out) {
    std::printf("%s: not measured, --minutes was too short\n", name.c_str());
  }
  std::fflush(stdout);
}

}  // namespace

int RunTune(std::span<const char* const> args,
            std::string_view engine_version) {
  std::string model;
  double minutes = 10;
  bool show = false;
  bool forget = false;
  ArgParser parser(
      "superroc tune",
      "Measure which forms of the prompt kernels are the fastest on this "
      "machine (all of them give the same results) and keep the answer for "
      "`superroc serve llm --recipe auto`.");
  parser.AddOption("-m", "--model", "PATH", "Path to the GGUF model file",
                   "Model", &model);
  parser.AddOption("", "--minutes", "N",
                   "Begin no further choice that would end later than this "
                   "(default: 10)",
                   "Measurement", &minutes);
  parser.AddFlag("", "--show", "Print the stored result, measure nothing",
                 "Stored result", &show);
  parser.AddFlag("", "--forget", "Delete the stored result, measure nothing",
                 "Stored result", &forget);
  parser.SetPositionalHandler([&](std::string_view arg, std::string*) {
    model = std::string(arg);
    return true;
  });
  std::string error;
  if (!parser.Parse(args, &error)) {
    std::cerr << "Error: " << error << "\n";
    return 2;
  }
  if (parser.IsHelpRequested()) {
    parser.PrintHelp();
    return 0;
  }
  if (model.empty() || (show && forget) || !(minutes > 0)) {
    std::cerr << (model.empty() ? "Error: superroc tune needs a model file\n"
                  : show && forget
                      ? "Error: --show and --forget do not go together\n"
                      : "Error: --minutes must be more than 0\n");
    return 2;
  }
  const auto facts = ReadModelHeaderFacts(model, &error);
  std::error_code code;
  const auto bytes = std::filesystem::file_size(model, code);
  if (!facts.has_value() || code) {
    std::cerr << "Error: " << (error.empty() ? "cannot read the model" : error)
              << "\n";
    return 2;
  }
  const std::string id = TuneModelId(*facts, bytes);
  const std::string path = TunePath(TuneDirectory(), id);
  if (path.empty()) {
    std::cerr
        << "Error: neither XDG_CACHE_HOME nor HOME is set, so there is no "
           "folder for the result\n";
    return 2;
  }
  if (forget) {
    const bool removed = std::filesystem::remove(path, code);
    if (code) {
      std::cerr << "Error: cannot delete '" << path << "'\n";
      return 1;
    }
    std::cout << (removed ? "Deleted " + path
                          : "Nothing was stored for this "
                            "model")
              << "\n";
    return 0;
  }
  const TuneMachine machine = ReadTuneMachine();
  const TuneKey key{machine.gpu, machine.driver, machine.iommu,
                    std::string(engine_version), id};
  if (show) {
    if (!std::filesystem::exists(path, code)) {
      std::cout << "Nothing is stored for this model\n";
      return 1;
    }
    const auto stored = ReadTune(path, &error);
    if (!stored.has_value()) {
      std::cerr << "Error: '" << path << "': " << error << "\n";
      return 1;
    }
    Print(*stored);
    const std::string changed = TuneKeyDifference(stored->key, key);
    std::cout << path << "\n"
              << (changed.empty() ? ""
                                  : "Not used any more: " + changed + "\n");
    return 0;
  }
  if (machine.gpu.empty()) {
    std::cerr << "Error: no GPU this build runs on\n";
    return 1;
  }
  // The measurement runs with what `--recipe auto` would set, and a switch
  // that is set by hand or by the model's recipe is not a choice any more.
  const std::string recipe = AutoRecipePathFor(model);
  if (std::filesystem::exists(recipe, code)) {
    RecipeSpec spec;
    if (!ParseRecipeFile(recipe, &spec, &error)) {
      std::cerr << "Error: " << error << "\n";
      return 2;
    }
    if (ModelBasenameMatches(model, spec.model)) {
      (void)ApplyRecipeEnv(spec);
    }
  }
  std::vector<TuneChoice> choices = TuneChoicesFor(*facts, machine.iommu);
  std::erase_if(choices, [](const TuneChoice& choice) {
    const bool set = ::superroc::core::GetEnv(choice.env) != nullptr;
    if (set) {
      std::cout << choice.env << " is set already, left as it is\n";
    }
    return set;
  });
  if (choices.empty()) {
    std::cout << "There is nothing to choose for this model (" << facts->arch
              << ")\n";
    return 0;
  }
  const auto start = std::chrono::steady_clock::now();
  const auto clock = [&start] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
  };
  std::string stopped;
  auto result = SweepTune(
      choices, minutes * 60,
      [&](const std::map<std::string, std::string>& env) {
        stopped = OtherWork(machine.device);
        if (!stopped.empty()) {
          return std::vector<double>();
        }
        std::string label;
        for (const auto& [name, value] : env) {
          label += " " + name + "=" + value;
        }
        std::cout << (label.empty() ? " default" : label) << ":" << std::flush;
        const std::vector<double> reads = BenchOnce(model, env);
        for (const double v : reads) {
          std::printf(" %.1f", v);
        }
        std::printf("%s\n", reads.empty() ? "" : " tok/s");
        std::fflush(stdout);
        return reads;
      },
      clock);
  if (!result.has_value()) {
    if (!stopped.empty()) {
      std::cerr << "Error: " << stopped
                << ". Nothing was stored; stop it and run this again.\n";
    }
    return 1;
  }
  result->key = key;
  result->time = UtcNow();
  if (!WriteTune(path, *result, &error)) {
    std::cerr << "Error: " << error << "\n";
    return 1;
  }
  Print(*result);
  std::cout << "Stored in " << path << "\n"
            << "`superroc serve llm --recipe auto --model " << model
            << "` uses it.\n";
  return 0;
}

}  // namespace superroc::cli
