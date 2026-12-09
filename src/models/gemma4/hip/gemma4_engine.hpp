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

/// A deliberate defect, for calibrating the per-block gate only (CONTRACT
/// 9.1): each one is a bug the gate must catch. Never set outside a test.
enum class EngineInject : std::uint8_t {
  kNone = 0,
  kExpertScaleTwice,         ///< routing weight x per-expert scale twice
  kVNormSkipped,             ///< sliding V stored without its RMS norm
  kRopeFactorsIgnored,       ///< block 5 rotates with every factor 1.0
  kWindowOffByOne,           ///< sliding attention over window + 1 keys
  kLayerOutputScaleMissing,  ///< block output not multiplied by its scale
  kFfnNormSwapped,           ///< dense FFN input normed with pre_ffw_norm_2
  kExpertWeightSwap,         ///< swap the two highest routed weights
  kExpertEighthWrong,        ///< experts stage: rank-8 expert's weights
                             ///< taken from the next expert id
  kExpertOneIdWrong,         ///< experts stage: one expert id (the first
                             ///< row's top id) computed with the next id's
                             ///< weights, only on the rows routed to it
};

struct EngineOptions {
  /// Positions one session can hold; the full-block planes are sized for it
  /// at session creation, which fails closed when it does not fit.
  std::uint32_t max_context{8192};
  /// Gate calibration only.
  EngineInject inject{EngineInject::kNone};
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

  /// Greedy decoding of `count` tokens from `token` at Position(): each step
  /// takes its input token from the device and leaves the argmax there for
  /// the next (one host synchronisation at the end). out[i] = the token
  /// chosen after step i. Commits `count` positions.
  [[nodiscard]] bool Generate(std::int32_t token, std::uint32_t count,
                              std::int32_t* out,
                              std::string* error_msg = nullptr);
  /// The N-row verify entry (speculative decoding; CONTRACT 6): tokens[0..n)
  /// at Position() .. Position()+n-1, each row exactly one decode step (the
  /// same kernels and order as DecodeStep, so every row's logits are
  /// bit-identical to the single step's). argmax[i] = the greedy token after
  /// row i; logits (host, n x vocab) when non-null. Commits n positions: the
  /// caller rolls back the rejected rows (Rollback). n <= 16.
  [[nodiscard]] bool Verify(const std::int32_t* tokens, std::uint32_t n,
                            std::int32_t* argmax, float* logits,
                            std::string* error_msg = nullptr);
  /// Device pointer to the pre-output-norm hidden row (block 29's output) of
  /// verify row `row` of the last Verify, or null; valid until the next
  /// DecodeStep / Generate / Verify / Rollback.
  [[nodiscard]] const float* VerifyHidden(std::uint32_t row) const noexcept;

  /// Copies the final-norm hidden row of the last DecodeStep (the head's
  /// input, hidden floats) to `host`. Analysis use (head design).
  [[nodiscard]] bool CopyFinalNormRow(float* host,
                                      std::string* error_msg = nullptr) const;

  /// Benchmarks only: moves Position() without computing the history (the
  /// state rows keep whatever they hold); decode cost depends on the key
  /// count, not on the values.
  void SetPositionForBench(std::uint32_t position) noexcept;

  /// The prompt pass (PHASE2-SPEC 3.5): `count` tokens from Position() in
  /// chunks of up to 2048 rows (int8 WMMA GEMMs, the prompt attention and
  /// feed-forward kernels); writes the last row's softcapped logits to
  /// `logits` (host) when non-null and commits the positions. The position
  /// does not move on failure of the first chunk; a later chunk's failure
  /// leaves the earlier chunks committed.
  [[nodiscard]] bool Prefill(const std::int32_t* tokens, std::size_t count,
                             float* logits, std::string* error_msg = nullptr);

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

  /// Stage isolation (the per-block gate): the attention of block `block`
  /// for one row at `pos` from the given normed, roped query row (host,
  /// heads x head dim) over the stored history (LoadKvHistory), into
  /// `out_row` (host, same width). Writes no state.
  [[nodiscard]] bool RunAttention(std::uint32_t block, std::uint32_t pos,
                                  const float* q_row, float* out_row,
                                  std::string* error_msg = nullptr);
  /// Stage isolation: block `block`'s routing of one row of router logits
  /// (host, expert count) into ids and weights (host, experts used).
  [[nodiscard]] bool RunRoute(std::uint32_t block, const float* logits_row,
                              std::int32_t* ids, float* weights,
                              std::string* error_msg = nullptr);
  /// Stage isolation: block `block`'s routed experts of one row of the
  /// expert input (host, hidden) with the given ids and weights (host,
  /// experts used) into `out_row` (host, hidden). Writes no state.
  [[nodiscard]] bool RunExperts(std::uint32_t block, const float* moe_in_row,
                                const std::int32_t* ids, const float* weights,
                                float* out_row,
                                std::string* error_msg = nullptr);

  void SetTrace(EngineTrace trace);

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ENGINE_HPP_
