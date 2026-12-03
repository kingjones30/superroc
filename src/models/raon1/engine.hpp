// engine.hpp — the public Raon-1 mini execution interface, the same shape the
// ling3 engine exposes (load from a GGUF artifact, create a session, feed one
// token at a time, read the logits) so serve / bench / chat code stays
// family-agnostic.
//
// The ROCm backend keeps every weight resident on the device: Q8_0 tensors
// (and, on the Q4_K_M artifact, Q4_K / Q6_K / Q5_0 tensors) upload in their
// packed form and are decoded inside the GEMVs; F32 tensors as-is; the BF16
// tensors (the hyper-connection selectors, the RDA f_a/f_b/beta/rda
// projections and, on the Q8_0 artifact, the MLA wk_b / wv_b) are converted
// to F32 at load. That conversion is lossless: every BF16 value is exactly
// representable in F32. On the Q4_K_M artifact the MLA wk_b / wv_b (Q8_0 /
// Q6_K) are dequantized to F32 at load with the core decoders, because the
// ling3 absorbed-attention kernel reads F32.
//
// Two execution paths share the weights and the per-sequence state:
//   * the decode step (Step / Session::Evaluate): one token through the
//     GEMVs, the token-sequential delta scan and the serial MLA attention;
//   * the batched prompt pass (Model::Prefill): a chunk of tokens through
//     the batched projections (the qwen W8A8 GEMM on quantized weights, a
//     tiled F32 GEMM on the BF16-born ones), ling3's prefill conv / gate /
//     scan and token-parallel attention, the hyper-connections per token and
//     the MoE grouped by expert. SUPERROC_RAON_BATCHED_PREFILL=0 turns it off.
//
// The persistent per-sequence state: per RDA block the ling3 KdaState (conv
// history + delta-rule S, n_head 40) and per MLA block an F32 latent cache row
// of kv_lora_rank + rotary_dim values (the reference's F16 rows are quantised
// on the GPU side only for comparison; see reference.cpp). The 4-stream
// residual is an activation, not state.

#ifndef SUPERROC_MODELS_RAON1_ENGINE_HPP_
#define SUPERROC_MODELS_RAON1_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/session_mode.hpp"
#include "src/models/raon1/config.hpp"

namespace superroc::models::raon1 {

class Model;

/// Which execution path a Model uses.
enum class BackendKind {
  /// The scalar float32 oracle in reference.cpp. Construct it directly
  /// (ReferenceModel) when a comparison is needed; the engine's CPU backend is
  /// not wired here, so Load refuses it rather than pretending.
  kCpuReference,
  /// The ROCm path: device weights and the reused kernels.
  kRocm,
};

struct ModelOptions {
  /// Zero selects the artifact's own `context_length`. A session's own
  /// max_context bounds its state allocation.
  std::uint32_t max_context{0};
  BackendKind backend{BackendKind::kRocm};
};

/// Called once per traced tensor with (block, name, host data, count). The
/// names and the emission order are reference.cpp's own, so a GPU trace can be
/// diffed op by op against the CPU oracle. Empty by default.
using Trace =
    std::function<void(std::uint32_t, const char*, const float*, std::size_t)>;

/// True unless SUPERROC_RAON_BATCHED_PREFILL=0: Session::EvaluateBatch and
/// Session::Sync run their tokens through the batched prompt pass. With 0 they
/// take the token-by-token decode step.
bool BatchedPrefillEnabled();

/// The chunk length of the batched prompt pass: the default unless
/// SUPERROC_RAON1_PF_CHUNK asks for a larger one. The serve snapshot boundary
/// is rounded down to a multiple of this so a restored state continues with
/// exactly a cold run's chunk sequence.
[[nodiscard]] std::uint32_t PrefillChunkTokens();

/// One conversation's state: the recurrent state, the MLA caches and the
/// position counter. Prefill and decode share it.
class Session final : public std::enable_shared_from_this<Session> {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session equal to `prompt`: keeps the longest common prefix with
  /// the tokens already held and reprocesses the rest (through the batched
  /// prompt pass when it is enabled).
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  /// Runs one token at the current position and leaves its logits behind.
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Runs `tokens` from the current position and leaves the last token's
  /// logits: the batched prompt pass in chunks when it is enabled, else a
  /// loop of Evaluate.
  [[nodiscard]] bool EvaluateBatch(std::span<const std::int32_t> tokens,
                                   std::string* error_msg = nullptr);
  /// The batched prompt pass with the logits of every position:
  /// `all_logits` must hold tokens.size() * vocab_size floats and receives
  /// row t's logits at t * vocab_size. Falls back to a loop of Evaluate when
  /// the batched pass is off, so the two paths score the same windows.
  [[nodiscard]] bool EvaluateBatchAll(std::span<const std::int32_t> tokens,
                                      std::span<float> all_logits,
                                      std::string* error_msg = nullptr);
  /// Greedy argmax of the current logits without advancing. Ties keep the
  /// lower token id.
  [[nodiscard]] std::int32_t Argmax() const noexcept;

  [[nodiscard]] std::span<const float> Logits() const noexcept {
    return logits_;
  }
  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  [[nodiscard]] const std::vector<std::int32_t>& Tokens() const noexcept {
    return tokens_;
  }
  void Reset();
  /// True while Sync is replaying a prompt.
  [[nodiscard]] bool in_prefill() const noexcept { return in_prefill_; }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// Serve snapshot seams: the payload size at the current position, a save
  /// of the device state plus the held tokens and logits, and a restore that
  /// returns the session to the saved position with the saved tokens/logits.
  [[nodiscard]] std::size_t SnapshotBytes() const noexcept;
  [[nodiscard]] bool SaveSnapshot(std::vector<std::uint8_t>& out,
                                  std::string* error_msg) const;
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> bytes,
                                     std::string* error_msg);

private:
  friend class Model;
  Session(std::shared_ptr<Model> model, std::uint32_t max_context);
  [[nodiscard]] bool StepToken(std::int32_t token, std::string* error_msg);
  [[nodiscard]] bool RunBatch(std::span<const std::int32_t> tokens,
                              std::span<float> all_logits,
                              std::string* error_msg);

  std::shared_ptr<Model> model_;
  std::uint32_t max_context_{0};
  std::uint32_t position_{0};
  std::vector<std::int32_t> tokens_;
  std::vector<float> logits_;
  bool in_prefill_{false};
  /// Opaque backend state owned by the model, which knows how to free it.
  void* state_{nullptr};
};

/// One resident model, any number of sessions.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::shared_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] BackendKind backend() const noexcept {
    return options_.backend;
  }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  [[nodiscard]] std::string ModelName() const;

  /// Runs one token for `state` and writes the logits.
  [[nodiscard]] bool Step(std::int32_t token, void* state,
                          std::span<float> logits, std::string* error_msg);
  /// The batched prompt pass: `tokens` from the state's current position, in
  /// chunks, leaving the last token's logits in `logits`. When `all_logits`
  /// is not empty it must hold tokens.size() * vocab_size floats and gets
  /// every position's logits. `prompt_pass` is true for prompt tokens (the
  /// prompt-only switches apply) and false for verify and commit chunks.
  [[nodiscard]] bool Prefill(std::span<const std::int32_t> tokens, void* state,
                             std::span<float> logits,
                             std::span<float> all_logits,
                             std::string* error_msg, bool prompt_pass);
  /// Allocates the backend state for one sequence of at most `max_context`
  /// positions.
  [[nodiscard]] void* NewState(std::uint32_t max_context,
                               std::string* error_msg) const;
  void DestroyState(void* state) const noexcept;
  void ResetState(void* state) const;

  /// Speculative-target seams. `SetHiddenCapture` records the 4-stream
  /// residual leaving each block of `layer_ids` — that layer's output, the
  /// same tensor the loader's stored tap id names (GGUF layer-input N
  /// normalizes to N - 1) — for every token the next Step / Prefill call
  /// processes (a Prefill keeps the rows of all its chunks, row-major).
  /// `GetHiddenCapture` returns them as
  /// [row][tap][hc * hidden] with the taps in `layer_ids` order, and reports
  /// that row width. `SaveState` / `RestoreState` copy the recurrent state
  /// (every RDA block's conv history and delta S) and the position; the MLA
  /// latent rows past the restored position stay stale, which the causal
  /// attention never reads.
  void SetHiddenCapture(void* state, std::span<const std::uint32_t> layer_ids,
                        bool enabled) const;
  [[nodiscard]] std::span<const float> GetHiddenCapture(
      void* state, std::uint32_t* row_width) const noexcept;
  [[nodiscard]] bool SaveState(void* state,
                               std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreState(void* state,
                                  std::string* error_msg = nullptr) const;

  /// Host-side snapshot of one sequence for the serve continuation cache: a
  /// 64-byte header, the held tokens, the last row's logits, every RDA
  /// block's conv history and delta S, and the MLA latent rows [0, position).
  /// Restoring writes all of them back, so a restored state continues with
  /// exactly a cold run's chunk sequence when the snapshot position is a
  /// multiple of PrefillChunkTokens().
  [[nodiscard]] std::size_t SnapshotBytesAt(
      std::uint32_t position) const noexcept;
  [[nodiscard]] bool SaveSnapshot(void* state,
                                  std::span<const std::int32_t> tokens,
                                  std::span<const float> logits,
                                  std::vector<std::uint8_t>& out,
                                  std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(void* state,
                                     std::span<const std::uint8_t> bytes,
                                     std::vector<std::int32_t>& tokens,
                                     std::vector<float>& logits,
                                     std::string* error_msg = nullptr) const;

  /// Trace the next Step's operators (the reference's names). Device buffers
  /// are copied to the host before the callback runs. The batched prompt pass
  /// does not trace.
  void SetTrace(Trace trace);

private:
  Model() = default;
  [[nodiscard]] bool Init(const std::string& model_path,
                          const ModelOptions& options, std::string* error_msg);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  ModelOptions options_;
  std::uint32_t max_context_{0};
};

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_ENGINE_HPP_
