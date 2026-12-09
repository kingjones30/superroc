// gemma4_engine.hpp — the gemma4 GPU engine: weights on the device, one
// session's state in the CONTRACT layout, the decode step.
//
// The engine owns its loader and its state (like the raon1 engine) instead of
// the Qwen executor's arena: gemma4 has two head widths, K/V rings on sliding
// blocks and V-hat planes on full blocks, which the arena's single geometry
// does not hold. It calls the shared GEMV / norm / embedding kernels of
// src/models/qwen/hip and the gemma4 operators in this folder.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ENGINE_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/models/gemma4/config.hpp"

namespace superroc::models::gemma4::gpu {

struct EngineOptions {
  /// Positions one session can hold; the full-block planes are sized for it
  /// at session creation, which fails closed when it does not fit.
  std::uint32_t max_context{8192};
};

/// Called with (block, name, host data, width, rows) after each traced
/// operator when a trace is set (debug and gate use only: every call copies
/// the operator's output to the host and synchronizes). Names are the
/// CONTRACT section 6 trace names.
using EngineTrace = std::function<void(std::int32_t, const char*, const float*,
                                       std::size_t, std::size_t)>;

class Engine {
public:
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  /// Opens the GGUF, binds every tensor (G1 binder), uploads the weights
  /// (Q8_0_ROCMFPX repacked to Q8_0), warms the FP4 GEMV slots for the
  /// largest reduction width (8192) and allocates the session state.
  [[nodiscard]] static std::unique_ptr<Engine> Load(
      const std::string& path, const EngineOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] const Config& config() const noexcept;
  /// Device bytes of the uploaded weights.
  [[nodiscard]] std::size_t WeightBytes() const noexcept;
  /// Device bytes of the session state (rings, planes, scratch).
  [[nodiscard]] std::size_t StateBytes() const noexcept;

  // State entry points (CONTRACT section 3).
  void Reset() noexcept;
  [[nodiscard]] std::uint32_t Position() const noexcept;
  /// Rolls back r committed positions (r <= 2048).
  [[nodiscard]] bool Rollback(std::uint32_t r) noexcept;
  /// The state at the current token boundary (CONTRACT section 3): header,
  /// then per sliding block the K and V rows of positions max(0, P - window
  /// + 1) .. P - 1 in position order, then per full block V-hat rows 0 ..
  /// P - 1. F16 as stored.
  [[nodiscard]] bool SaveSnapshot(std::vector<std::uint8_t>& out,
                                  std::string* error_msg = nullptr) const;
  /// Restores a snapshot of the same layout and window; refuses one whose
  /// position does not fit this session.
  [[nodiscard]] bool RestoreSnapshot(const std::vector<std::uint8_t>& in,
                                     std::string* error_msg = nullptr);

  /// One token at Position(); writes the vocabulary's softcapped logits to
  /// `logits` (host) when it is non-null, then commits the position.
  [[nodiscard]] bool DecodeStep(std::int32_t token, float* logits,
                                std::string* error_msg = nullptr);

  /// Runs block `block` alone for one row at position `pos` from the given
  /// input row (host, hidden floats), writing the ring/plane row of `pos`
  /// (the per-block gate: CPU inputs, GPU block). Does not move Position().
  /// Writes block `block`'s K/V history for positions 0 .. rows - 1 from
  /// f32 rows [rows][kv heads][head dim] (CPU reference layout) as F16 into
  /// the ring / plane (full blocks: `v` is V-hat, `k` is ignored). The
  /// per-block gate feeds the CPU history so a GPU block is compared on
  /// exactly the CPU's inputs.
  [[nodiscard]] bool LoadKvHistory(std::uint32_t block, std::uint32_t rows,
                                   const float* k, const float* v,
                                   std::string* error_msg = nullptr);

  [[nodiscard]] bool RunBlock(std::uint32_t block, std::uint32_t pos,
                              const float* input_row, float* output_row,
                              std::string* error_msg = nullptr);

  void SetTrace(EngineTrace trace);

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ENGINE_HPP_
