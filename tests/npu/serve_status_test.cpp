#include "src/npu/serve_status.hpp"

#include <cstdlib>
#include <string_view>
#include <thread>
#include <vector>

#include "src/npu/npu_request.hpp"
using namespace superroc::npu;
static void Check(bool v) {
  if (!v)
    std::abort();
}
int main() {
  for (const auto& f : superroc::core::kModelFamilies) {
    const auto r = RouteFor(f.arch);
    const bool has = f.arch == "qwen" || f.arch == "muse-glimmer" ||
                     f.arch == "llama" || f.arch == "lfm2" ||
                     f.arch == "nemochonk";
    Check((r != Route::Unavailable) == has);
  }
  Check(RouteFor("qwen35") == Route::Dense);
  Check(RouteFor("qwen4exp") == Route::Unavailable);
  Check(RouteFor("nemochonk") == Route::Keys);
  Check(RouteFor("unknown") == Route::Unavailable);
  for (auto mode : {"off", "on", "auto", "", "typo"}) {
    setenv("SUPERROC_NPU", mode, 1);
    Check(Requested() ==
          (std::string_view(mode) == "on" || std::string_view(mode) == "auto"));
  }
  // A family without an offered path needs its own switch beside --npu.
  setenv("SUPERROC_NPU", "on", 1);
  Check(!UnofferedPathRequested("SUPERROC_GEMMA_NPU"));
  setenv("SUPERROC_GEMMA_NPU", "0", 1);
  Check(!UnofferedPathRequested("SUPERROC_GEMMA_NPU"));
  setenv("SUPERROC_GEMMA_NPU", "1", 1);
  Check(UnofferedPathRequested("SUPERROC_GEMMA_NPU"));
  unsetenv("SUPERROC_GEMMA_NPU");
  unsetenv("SUPERROC_NPU");
  Check(!Requested());
  Check(CacheSettings().empty());
  setenv("SUPERROC_NPU", "auto", 1);
  setenv("SUPERROC_NPU_FFN_SLICES", "13", 1);
  auto before = CacheSettings();
  setenv("SUPERROC_NPU_FFN_SLICES", "17", 1);
  Check(!before.empty() && before != CacheSettings());
  unsetenv("SUPERROC_NPU");
  unsetenv("SUPERROC_NPU_FFN_SLICES");
  ServeStatus s;
  Check(s.State() == std::string_view("gpu_only"));
  {
    RuntimeObservation mock;
    mock.Attach(false, s);
    mock.Completed();
    Check(s.State() == std::string_view("simulation") && !s.completed_waits);
    RuntimeObservation real;
    real.Attach(true, s);
    Check(s.State() == std::string_view("device_open"));
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i)
      workers.emplace_back([&] {
        RuntimeObservation x;
        x.Attach(true, s);
        for (int j = 0; j < 1000; ++j)
          x.Completed();
      });
    for (auto& w : workers)
      w.join();
    Check(s.devices == 1 && s.completed_waits == 8000);
    Check(s.State() == std::string_view("device_observed"));
    real.Failed();
  }
  Check(!s.devices && !s.simulators);
  Check(s.State() == std::string_view("quarantined"));
}
