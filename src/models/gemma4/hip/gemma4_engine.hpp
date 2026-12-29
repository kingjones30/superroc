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

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/models/gemma4/config.hpp"

namespace superroc::models::gemma4::gpu {

struct MtpTargetView;
class MtpGpu;

/// Totals of one GenerateDrafted call: verify rounds, tokens the drafter
/// proposed, and proposals the target's own argmax confirmed.
struct DraftStats {
  std::uint64_t cycles{0};
  std::uint64_t drafted{0};
  std::uint64_t accepted{0};
};

/// Cost of the last Verify call (analysis use; filled only while stats are
/// enabled with SetVerifyStats, or under GEMMA4_VERIFY_TIMES=1). Times are
/// hipEvent spans on the engine stream; a negative time was not measured
/// (the per-row path measures only the total). Byte counts follow the
/// launch structure: shared = the Q/K/V/O projections, the dense gate/up/
/// down and the router matrix of every block, each read once per batched
/// pass (n times on the per-row path; the router matrix is launched per
/// row and counted once); head = the tied embedding matrix; experts =
/// distinct routed experts (summed over blocks and 8-row chunks) times the
/// bytes of one expert; kv = the stored K/V rows the rows' attention
/// reads (sliding: K and V over the window; full: the V-hat plane).
struct VerifyStats {
  std::uint32_t rows{0};
  float total_ms{-1.0F};
  float shared_ms{-1.0F};
  float experts_ms{-1.0F};
  float head_ms{-1.0F};
  float kv_ms{-1.0F};
  std::uint64_t shared_bytes{0};
  std::uint64_t experts_bytes{0};
  std::uint64_t head_bytes{0};
  std::uint64_t kv_bytes{0};
  std::uint32_t distinct_experts{0};
};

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
  /// Runs one short prompt pass at the end of Load (see Load) so the
  /// first-pass setup is paid there and the caller's first prompt is warm;
  /// the session is left at position 0. Off only for measuring that cost.
  bool warm_up{true};
};

/// Called with (block, name, host data, width, rows) after each traced
/// operator when a trace is set (debug and gate use only: every call copies
/// the operator's output to the host and synchronizes). Names are the
/// CONTRACT section 6 trace names.
using EngineTrace = std::function<void(std::int32_t, const char*, const float*,
                                       std::size_t, std::size_t)>;

/// One saved conversation: the CONTRACT header and geometry on the host,
/// the ring and plane rows on the device. Move-only; the destructor frees
/// the device rows and logs nothing.
class StateCopy {
public:
  StateCopy() = default;
  ~StateCopy();
  StateCopy(const StateCopy&) = delete;
  StateCopy& operator=(const StateCopy&) = delete;
  StateCopy(StateCopy&& other) noexcept;
  StateCopy& operator=(StateCopy&& other) noexcept;

  /// Header and geometry: exactly the bytes in front of the rows today.
  std::vector<std::uint8_t> head;
  // Optional immutable full-attention prefix. rows then holds the rings
  // and only the suffix of each full plane. row_bytes stays logical.
  struct Prefix;
  std::shared_ptr<const Prefix> prefix;
  void* rows{nullptr};
  std::size_t row_bytes{0};
  /// Device this copy was allocated on; -1 when it holds no rows.
  int device{-1};

  [[nodiscard]] std::size_t size() const noexcept {
    return head.size() + row_bytes;
  }
  /// Bytes of the shared immutable prefix, 0 without one. row_bytes stays
  /// the logical size, so this never exceeds size().
  [[nodiscard]] std::size_t SharedBytes() const noexcept;
  /// The same bytes in the same order as the vector form: head, then rows.
  [[nodiscard]] bool CopyTo(std::span<std::uint8_t> out,
                            std::string* error = nullptr) const;
  [[nodiscard]] static bool FromBytes(std::span<const std::uint8_t> in,
                                      std::size_t head_bytes, StateCopy* out,
                                      std::string* error = nullptr);
};

class Engine {
public:
  /// Rows one Verify commits.
  static constexpr std::uint32_t kVerifyRows = 48;
  /// Of those, the most that run as decode steps do, each row with the bits of
  /// its own step. A drafted cycle verifies depth + 1 rows, so a drafter chain
  /// holds at most kStepRows - 1 proposals. A longer check, for copied text,
  /// runs as a prompt pass does.
  static constexpr std::uint32_t kStepRows = 16;

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  /// Opens the GGUF, binds every tensor (G1 binder), uploads the weights
  /// (Q8_0_ROCMFPX repacked to Q8_0), warms the FP4 GEMV slots for the
  /// largest reduction width (8192), allocates the session state, and (with
  /// options.warm_up) runs one prompt pass of up to 128 tokens, then resets:
  /// the lazy prompt scratch and the prompt-only code objects are paid here and
  /// the session is returned at position 0.
  [[nodiscard]] static std::unique_ptr<Engine> Load(
      const std::string& path, const EngineOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] const Config& config() const noexcept;
  /// Device bytes of the uploaded weights.
  [[nodiscard]] std::size_t WeightBytes() const noexcept;
  /// Device bytes of the session state (rings, planes, scratch).
  [[nodiscard]] std::size_t StateBytes() const noexcept;
  /// Device bytes one session state takes for `max_context` positions when
  /// `Load` builds it with that context: the full-block planes, the sliding
  /// rings, the attention scratch and the prompt scratch, plus the fixed
  /// vectors. Pure in the context, for the serve fit before the load.
  [[nodiscard]] static std::size_t StateBytesForContext(
      const Config& config, std::uint32_t max_context);
  /// The session's work stream. The serve runner submits the drafter's
  /// chains on it, the same stream Engine::GenerateDrafted uses, so a
  /// drafted cycle and a bench cycle are ordered identically.
  [[nodiscard]] hipStream_t Stream() const noexcept;
  /// The prompt prefill numerics routes this process runs (the
  /// SUPERROC_G4_F16_PROMPT / SUPERROC_G4_F16_KERNEL / SUPERROC_G4_DOWN_ORDER
  /// switches, read once at first use):
  /// "prompt=<0|1|2|3> kernel=<dense|split|split2> down_order=<0x..>". The
  /// continuation snapshots hold rows those routes wrote, so a cache names
  /// this and refuses to restore into a server running other routes.
  [[nodiscard]] static std::string PromptRouteIdentity();
  /// Which part of the prompt pass runs on half-precision activations and what
  /// that takes, for the load log. Known after the first prompt pass, which the
  /// warm-up of Load does.
  [[nodiscard]] std::string PromptRouteReport() const;

  // State entry points (CONTRACT section 3).
  void Reset() noexcept;
  [[nodiscard]] std::uint32_t Position() const noexcept;
  /// Rows of one pass of Prefill: 4096 on a routed model, 2048 on a dense one
  /// (SUPERROC_G4_PASS_ROWS).
  [[nodiscard]] std::uint32_t PassRows() const noexcept;
  /// Asked between the layers of a prompt pass: once it is true, Prefill
  /// returns false. The rows of that pass are lost and the position is the one
  /// before it, so the caller resets or restores the engine.
  void SetCancellationCheck(std::function<bool()> check);
  /// Rolls back r committed positions (r <= 2048).
  [[nodiscard]] bool Rollback(std::uint32_t r) noexcept;
  /// The state at the current token boundary (CONTRACT section 3): header
  /// (magic, layout version, P, ring rows, window, block count, the
  /// sliding/full pattern and the per-layer KV heads and head dims), then
  /// per sliding block the K and V rows of positions max(0, P - window
  /// + 1) floored to a multiple of 16 .. P - 1 in position order (the
  /// 16-aligned first key tile a later prefill reads from the restored
  /// ring; layout version 3), then per full block V-hat rows 0 ..
  /// P - 1. F16 as stored.
  [[nodiscard]] bool SaveSnapshot(std::vector<std::uint8_t>& out,
                                  std::string* error_msg = nullptr) const;
  [[nodiscard]] bool SaveSnapshot(StateCopy& out,
                                  std::string* error_msg = nullptr) const;
  /// Whether a prompt chunk of the rows [begin, end) leaves behind it what a
  /// snapshot at position `p` needs: the output row before `p`, and the rows
  /// of p's window in the rings.
  [[nodiscard]] bool PromptChunkHolds(std::uint32_t begin, std::uint32_t end,
                                      std::uint32_t p) const noexcept;
  /// The state as it was at position `p` inside the last prompt chunk, as
  /// SaveSnapshot writes it, and the logits after the token before `p`. The
  /// position stays where it is. Refused where PromptChunkHolds says no and
  /// once any other pass has run.
  [[nodiscard]] bool SaveSnapshotBehind(std::uint32_t p,
                                        std::vector<std::uint8_t>& out,
                                        std::span<float> logits,
                                        std::string* error_msg = nullptr);
  [[nodiscard]] bool SaveSnapshotBehind(std::uint32_t p, StateCopy& out,
                                        std::span<float> logits,
                                        std::string* error_msg = nullptr);
  /// The logits after row `row` of the last prompt pass (0 is its first
  /// token), as Prefill computes them for its last row. Refused once any other
  /// pass has run.
  [[nodiscard]] bool PromptRowLogits(std::uint32_t row, std::span<float> logits,
                                     std::string* error_msg = nullptr);
  /// Restores a snapshot written by the same model geometry; refuses one
  /// whose position does not fit this session or whose header geometry
  /// (ring rows, window, block count, block pattern, per-layer KV heads
  /// and head dims) differs, including older layout versions.
  [[nodiscard]] bool RestoreSnapshot(const std::vector<std::uint8_t>& in,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] bool RestoreSnapshot(const StateCopy& in,
                                     std::string* error_msg = nullptr);
  /// Tests only: fills both planes of every sliding block's ring with the
  /// half pattern 0x7e7e (a NaN) so that a read of a row RestoreSnapshot
  /// does not upload surfaces as a NaN in the outputs instead of stale or
  /// uninitialized memory. Synchronous; the next Prefill, DecodeStep or
  /// RestoreSnapshot overwrites the rows it uses.
  void PoisonRingForTest();

  /// One token at Position(); writes the vocabulary's softcapped logits to
  /// `logits` (host) when it is non-null, then commits the position.
  ///
  /// With `kept` and a `slack` (SamplerState::PartialLogitSlack) the step goes
  /// through the two-stage head, if there is one: a complete `kept` replaces
  /// `logits`, which StepLogits still gives. An incomplete one means that
  /// `logits` was written as ever.
  [[nodiscard]] bool DecodeStep(std::int32_t token, float* logits,
                                std::string* error_msg = nullptr,
                                std::optional<float> slack = std::nullopt,
                                sampling::PartialLogitRow* kept = nullptr);
  /// The whole row of the last DecodeStep, computed from its head row.
  [[nodiscard]] bool StepLogits(float* host,
                                std::string* error_msg = nullptr) const;
  /// The engine has a two-stage head (on; SUPERROC_G4_SPLIT_HEAD=0 leaves the
  /// whole one).
  [[nodiscard]] bool HasTwoStageHead() const noexcept;

  /// Greedy decoding of `count` tokens from `token` at Position(): each step
  /// takes its input token from the device and leaves the argmax there for
  /// the next (one host synchronisation at the end). out[i] = the token
  /// chosen after step i. Commits `count` positions.
  [[nodiscard]] bool Generate(std::int32_t token, std::uint32_t count,
                              std::int32_t* out,
                              std::string* error_msg = nullptr);
  /// The N-row verify entry (speculative decoding; CONTRACT 6): tokens[0..n)
  /// at Position() .. Position()+n-1, each row with exactly a decode step's
  /// arithmetic (multi-row kernels documented bit-identical per row, so
  /// every row's logits are bit-identical to the single step's). argmax[i]
  /// = the greedy token after
  /// row i; logits (host, n x vocab) when non-null. Commits n positions: the
  /// caller rolls back the rejected rows (Rollback). n <= kVerifyRows; past
  /// kStepRows the rows run as a prompt pass does and agree with a decode
  /// step's within the rounding of its half-precision products.
  ///
  /// With a `slack` and no `logits` the pass goes through the two-stage head,
  /// if there is one: argmax is the same, and `kept`, if any, gets each row's
  /// tokens near its best one (incomplete rows where that head decided
  /// nothing).
  [[nodiscard]] bool Verify(
      const std::int32_t* tokens, std::uint32_t n, std::int32_t* argmax,
      float* logits, std::string* error_msg = nullptr,
      std::optional<float> slack = std::nullopt,
      std::vector<sampling::PartialLogitRow>* kept = nullptr);
  /// Copies the logits [vocab] of verify row `row` of the last Verify to the
  /// host, for a caller that gave it no logits buffer and needs one row after
  /// all; behind the two-stage head it computes them first. Valid as long as
  /// VerifyHidden's rows are.
  [[nodiscard]] bool CopyVerifyLogits(std::uint32_t row, float* host,
                                      std::string* error_msg = nullptr) const;
  /// Device pointer to the pre-output-norm hidden row (block 29's output) of
  /// verify row `row` of the last Verify, or null; valid until the next
  /// DecodeStep / Generate / Verify / Rollback. Reset, RestoreSnapshot and
  /// a failed Verify clear the rows, so they never describe another
  /// session's tokens.
  [[nodiscard]] const float* VerifyHidden(std::uint32_t row) const noexcept;
  /// The same for the prompt's last row while the session stands right behind
  /// the last Prefill: the row its first token is drawn from. Null after any
  /// step, Verify, Rollback, Reset or RestoreSnapshot.
  [[nodiscard]] const float* PromptHidden() const noexcept;

  /// DFlash2 tap capture: arms the capture of the block-output rows of
  /// `layers` (the residual stream the shared-target drafter reads) in the
  /// prefill and verify passes. Buffers hold one prefill chunk and one
  /// verify batch, [row][tap][hidden] F32 device. The verify taps are valid
  /// until the next prefill/verify pass; the prompt taps until the next
  /// prefill chunk. Reset and a failed pass clear the counts.
  [[nodiscard]] bool EnableTapCapture(std::span<const std::uint32_t> layers,
                                      std::string* error_msg = nullptr);
  void DisableTapCapture() noexcept;
  /// Verify row `row`'s taps ([tap][hidden]) of the last Verify, device
  /// memory; null when capture is off or the row is out of range.
  [[nodiscard]] const float* VerifyTapsRow(std::uint32_t row) const noexcept;
  /// Captured taps ([row][tap][hidden]) of the last prefill chunk, from row
  /// `first_row` on, as many as `out` holds; false when capture is off or the
  /// chunk has fewer rows.
  [[nodiscard]] bool CopyPromptTaps(std::size_t first_row, std::span<float> out,
                                    std::string* error_msg = nullptr) const;
  /// Prompt rows captured in the last prefill chunk (0 outside a capture).
  [[nodiscard]] std::uint32_t PromptTapRows() const noexcept;
  /// The armed tap layers (block indices), empty when capture is off.
  [[nodiscard]] const std::vector<std::uint32_t>& TapLayers() const noexcept;
  /// Turns Verify cost collection on or off (off at load). While on, each
  /// Verify records per-class hipEvents and copies the routed ids to the
  /// host; the numbers land in LastVerifyStats. Analysis use: leave it off
  /// in timed generation.
  void SetVerifyStats(bool on);
  /// Copies the last collected VerifyStats to `out`; false when no Verify
  /// has run with stats on (or the last one failed).
  [[nodiscard]] bool LastVerifyStats(VerifyStats* out) const;

  /// The live target views a drafter reads (gemma4_mtp.hpp): the last
  /// sliding block's ring (block 28), the last full block's V-hat plane and
  /// k_norm (block 29), and token_embd with its stored type, in the layout
  /// the drafter's own test builds by hand. The pointers are the session's
  /// own state and stay valid while the engine lives; their contents are
  /// the state at the current Position().
  [[nodiscard]] bool DrafterView(MtpTargetView* out) const;

  /// Greedy decoding of `count` tokens from `token` at Position() with the
  /// drafter proposing `depth` tokens per cycle (depth <= 15): each cycle
  /// drafts from (the last sampled token, the pre-output-norm hidden row
  /// of the last committed row) at Position(), verifies the sampled token
  /// plus the drafts in one Verify, keeps the longest prefix the target's
  /// argmax confirms plus that row's own argmax, and rolls the rest back.
  /// The first row runs without a draft, which is what produces the first
  /// hidden row. out and the committed positions are exactly Generate's:
  /// the drafter changes only how many target rows confirm each token.
  /// `stats`, when non-null, is zeroed first. On failure the cycles
  /// completed so far stay committed and written.
  [[nodiscard]] bool GenerateDrafted(MtpGpu& drafter, std::int32_t token,
                                     std::uint32_t count, std::uint32_t depth,
                                     std::int32_t* out, DraftStats* stats,
                                     std::string* error_msg = nullptr);

  /// Copies the final-norm hidden row of the last DecodeStep (the head's
  /// input, hidden floats) to `host`. Analysis use (head design).
  [[nodiscard]] bool CopyFinalNormRow(float* host,
                                      std::string* error_msg = nullptr) const;

  /// Benchmarks only: moves Position() without computing the history (the
  /// state rows keep whatever they hold); decode cost depends on the key
  /// count, not on the values.
  void SetPositionForBench(std::uint32_t position) noexcept;

  /// The prompt pass (PHASE2-SPEC 3.5): `count` tokens from Position() in
  /// chunks of up to PassRows() rows (int8 WMMA GEMMs, the prompt attention and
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
