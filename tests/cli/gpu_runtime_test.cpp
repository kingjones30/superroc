#include "src/cli/gpu_runtime.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (ok)
    return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++failures;
}

superroc::cli::GpuRuntimePlan Plan(
    std::initializer_list<const char*> words,
    const superroc::cli::GpuRuntimeEnv& env = {}) {
  const std::vector<const char*> args(words);
  return superroc::cli::PlanGpuRuntime(args, env, "/opt/sr/lib/hrx/lib.so");
}

}  // namespace

int main() {
  using Words = std::vector<std::string>;
  auto plan = Plan({"superroc", "serve", "llm", "-m", "a.gguf"});
  Check(plan.error.empty() && plan.preload.empty() && !plan.check,
        "without a word about it, HIP stays");
  Check(plan.args == Words{"superroc", "serve", "llm", "-m", "a.gguf"},
        "the command line is kept");

  plan = Plan({"superroc", "serve", "--runtime", "hrx", "llm"});
  Check(plan.preload == "/opt/sr/lib/hrx/lib.so", "hrx puts its library first");
  Check(plan.args == Words{"superroc", "serve", "llm"},
        "the option and its value leave the command line");

  plan = Plan({"superroc", "--runtime=hrx", "serve"});
  Check(!plan.preload.empty() && plan.args == Words{"superroc", "serve"},
        "the form with = works");

  plan = Plan({"superroc", "serve"}, {.choice = "hrx", .library = "/x/y.so"});
  Check(plan.preload == "/x/y.so", "a named library wins over the bundled one");

  plan = Plan({"superroc", "--runtime", "hip", "serve"}, {.choice = "hrx"});
  Check(plan.preload.empty() && plan.error.empty(),
        "the option wins over the environment");

  plan = Plan({"superroc", "serve"}, {.choice = "hrx", .loaded = "/x/y.so"});
  Check(plan.preload.empty() && plan.check && plan.library == "/x/y.so",
        "the second start checks and does not start again");

  Check(!Plan({"superroc", "serve", "--runtime"}).error.empty(),
        "an option without a value is refused");
  Check(!Plan({"superroc", "--runtime", "cuda"}).error.empty(),
        "an unknown runtime is refused");
  Check(Plan({"--runtime", "serve"}).args == Words{"--runtime", "serve"},
        "the program's own name is never read as the option");

  if (failures == 0)
    std::puts("gpu_runtime_test: ok");
  return failures == 0 ? 0 : 1;
}
