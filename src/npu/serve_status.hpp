#pragma once
#include <atomic>
#include <cstddef>
#include <string>
#include <string_view>

#include "src/core/env.hpp"
#include "src/core/model_family.hpp"

namespace superroc::npu {
// The native text server serves one target per process. Report process-wide
// observations only. A policy request alone is never proof of NPU work.
inline bool Requested() noexcept {
  const char* v = core::GetEnv("SUPERROC_NPU");
  return v && (std::string_view(v) == "auto" || std::string_view(v) == "on");
}

enum class Route { Unavailable, Dense, Level, Llama, LfmDense, Keys };
constexpr Route RouteFor(std::string_view arch) noexcept {
  auto* f = core::FindModelFamily(arch);
  if (!f)
    return Route::Unavailable;
  switch (f->id) {
    case core::ModelFamilyId::kQwen35:
      return Route::Dense;
    case core::ModelFamilyId::kMuseGlimmer:
      return Route::Level;
    case core::ModelFamilyId::kLfm2:
      return Route::LfmDense;
    case core::ModelFamilyId::kLlama:
      return Route::Llama;
    case core::ModelFamilyId::kNemoChonk:
      return Route::Keys;
    default:
      return Route::Unavailable;
  }
}

// Distinguish requested numerical recipes without storing paths in the cache.
// The caller hashes this string. Default GPU-only keys remain byte identical.
inline std::string CacheSettings() {
  if (!Requested())
    return {};
  std::string settings;
  for (auto key :
       {"SUPERROC_NPU", "SUPERROC_NPU_FFN_SLICES", "SUPERROC_NPU_KEEP_FREE_GIB",
        "SUPERROC_NPU_DIR", "SUPERROC_NPU_PLUGIN", "SUPERROC_INT4_TENSORS",
        "SUPERROC_INT4_WEIGHTS", "SUPERROC_INT4_DOWN_WEIGHTS",
        "SUPERROC_INT4_DOWN_ROT", "SUPERROC_PROMPT_PAIR",
        "SUPERROC_NEMO_NPU_SHARED", "SUPERROC_FN_NPU_GATE",
        "SUPERROC_GEMMA_NPU"}) {
    const auto* value = core::GetEnv(key);
    settings += key;
    if (value) {
      settings += '=';
      settings += value;
    }
    settings += '\0';
  }
  return settings;
}

struct ServeStatus {
  std::atomic<std::size_t> devices{0}, simulators{0}, completed_waits{0};
  std::atomic<bool> failed{false};
  std::atomic<Route> route{Route::Unavailable};

  const char* State() const noexcept {
    if (failed.load())
      return "quarantined";
    if (devices.load())
      return completed_waits.load() ? "device_observed" : "device_open";
    if (simulators.load())
      return "simulation";
    return "gpu_only";
  }

  const char* Reason() const noexcept {
    if (failed.load())
      return "runtime_failure";
    if (devices.load())
      return "eligible_prompts_only";
    if (simulators.load())
      return "test_backend";
    if (route.load() == Route::Unavailable)
      return "no_prefill_adapter";
    return "unavailable_or_pending";
  }
};
inline ServeStatus& ProcessStatus() {
  static ServeStatus status;
  return status;
}

// Owned by the runtime, including cleanup on a failed model load.
class RuntimeObservation {
public:
  RuntimeObservation() = default;
  RuntimeObservation(const RuntimeObservation&) = delete;
  RuntimeObservation& operator=(const RuntimeObservation&) = delete;
  void Attach(bool device, ServeStatus& stats = ProcessStatus()) noexcept {
    if (stats_)
      return;
    stats_ = &stats;
    device_ = device;
    (device ? stats_->devices : stats_->simulators).fetch_add(1);
  }
  void Completed() noexcept {
    if (stats_ && device_)
      stats_->completed_waits.fetch_add(1, std::memory_order_relaxed);
  }
  void Failed() noexcept {
    if (stats_)
      stats_->failed.store(true);
  }
  ~RuntimeObservation() {
    if (stats_)
      (device_ ? stats_->devices : stats_->simulators).fetch_sub(1);
  }

private:
  ServeStatus* stats_ = nullptr;
  bool device_ = false;
};
}  // namespace superroc::npu
