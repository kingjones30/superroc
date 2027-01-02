#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/core/hip/direct_program.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/session_mode.hpp"
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/vision/device_input.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/gate_npu.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/route_plan.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/split_head.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"

namespace superroc::models::qwen38_flash_next::rocm {

class Executor;

/// A generation pass recorded once and replayed: HIP's graph and, when every
/// node of it could be translated, the same launches for our own queue.
struct RecordedPass {
  hipGraphExec_t exec{nullptr};
  std::unique_ptr<superroc::hip::DirectProgram> direct;

  RecordedPass() = default;
  RecordedPass(RecordedPass&& other) noexcept
      : exec(std::exchange(other.exec, nullptr)),
        direct(std::move(other.direct)) {}
  RecordedPass& operator=(RecordedPass&&) = delete;
  ~RecordedPass() {
    direct.reset();
    if (exec != nullptr)
      (void)hipGraphExecDestroy(exec);
  }
};
class SnapshotAllocator;
struct ArgmaxCandidate;
struct SnapshotHeader;
struct SnapshotRegistry;
struct SnapshotLineage;
struct PrefillCheckpoint;

struct SnapshotBlock;
struct SnapshotChunk;

/// Mutable checkpoint state is copied immediately; committed rows borrow
/// append-only device storage until a rewind needs their shared device copy.
/// Byte readers assemble the payload under the same lock used by writers.
class SnapshotState {
public:
  void Materialize() const;
  [[nodiscard]] std::uint64_t DeviceBytes() const;

private:
  friend class Executor;
  friend class Session;
  friend struct SnapshotRegistry;
  struct Saved {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::shared_ptr<const SnapshotChunk> chunk;
  };
  struct Region {
    void* device;
    std::uint8_t* host;
    std::uint64_t bytes;
    std::uint64_t live_bytes;
    std::uint64_t pending_bytes;
    std::uint64_t row_bytes;
    bool draft;
    bool pooled;
    std::vector<Saved> saved;
  };
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks,
                bool detach = true) const;
  /// Materialize with the registry mutex already held.
  void MaterializeLocked() const;
  std::shared_ptr<SnapshotRegistry> registry_;
  std::shared_ptr<const SnapshotLineage> lineage_;
  std::shared_ptr<void> storage_;
  mutable std::vector<Region> regions_;
  std::uint8_t* payload_ = nullptr;
  mutable std::shared_ptr<void> mutable_storage_;
  std::uint8_t* mutable_device_ = nullptr;
  std::uint64_t mutable_offset_ = 0;
  std::uint64_t mutable_bytes_ = 0;
  // The other small non-row regions (indexer ring, draft state, kept rows),
  // also frozen on the device until a byte reader needs them. Copying them
  // into untouched pageable payload pages cost several ms per capture.
  struct Extra {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint8_t* device;
  };
  mutable std::vector<Extra> extras_;
  mutable std::shared_ptr<void> extra_storage_;
  std::uint64_t extra_bytes_ = 0;
};

/// Per-sequence state on the device: recurrent SSM state, KV and indexer
/// caches, PLE conv history, plus the host-side n-gram window. A
/// speculative forward additionally keeps per-token snapshots of every
/// recurrent buffer so the batch can be cut back to its accepted prefix.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool mtp_enabled() const noexcept { return mtp_enabled_; }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  /// Drops every token; the next Forward starts at position 0. Cache slot
  /// reassignment may retain bounded MTP scratch and its recorded graphs.
  void Reset(bool reuse_mtp = false);
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool CheckCancellation(std::string* error) const;
  [[nodiscard]] bool Cancelled() const noexcept { return cancelled_; }
  [[nodiscard]] std::uint64_t MutationEpoch() const noexcept {
    return mutation_epoch_;
  }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// PLE rows this session has gathered, including prefetches, since creation.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept {
    return ngram_counters_.Load();
  }
  [[nodiscard]] bool OwnsSnapshot(
      const SnapshotState& snapshot) const noexcept {
    return snapshots_ == snapshot.registry_;
  }
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt,
                       std::shared_ptr<qwen::vision::Encoder> encoder,
                       hipStream_t stream);
  void RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                           hipStream_t stream);
  [[nodiscard]] const qwen::vision::RopeLayout& VisionLayout() const noexcept {
    return vision_input_.layout();
  }

private:
  friend class Executor;
  friend struct PrefillCheckpoint;
  friend class superroc::models::qwen38_flash_next::ContinuationAdapter;
  Session() = default;

  struct LinearState {
    float* conv_state{nullptr};  ///< [kernel-1][channels]
    float* state{nullptr};       ///< [v_heads][d][d]
    /// [v_heads][d][d]: a speculative batch writes its final state here and
    /// leaves `state` unchanged; full acceptance swaps the two. Lives in the
    /// first rollback row; null without one.
    float* state_next{nullptr};
    RollbackRows conv_snapshots;   ///< [max_spec-1][kernel-1][channels]
    RollbackRows state_snapshots;  ///< [max_spec-1] GdnRollbackRowFloats
    /// The rows that `state` and `conv_state` lack, of a session that keeps
    /// them (Executor::KeepsRowLog), and where in GPU memory that stands; null
    /// otherwise, and the rollback rows above do the work.
    float* log_inputs{nullptr};
    float* log_learned{nullptr};
    const superroc::hip::RecurrentPlace* place{nullptr};
  };
  struct AttentionState {
    const qwen::vision::DeviceRope* rope{nullptr};
    __half* k_cache{nullptr};  ///< [max_context][kv_heads*d]
    __half* v_cache{nullptr};  ///< [max_context][kv_heads*d]
    float* index_k{nullptr};   ///< [index_capacity_][indexer_dim] raw ring
    __half* block_k{nullptr};  ///< [max_context/ratio][indexer_dim]
    /// Bounded selection (SUPERROC_FN_SELECT_BOUND): int8 copies of block_k
    /// and per block {scale, error norm, key norm}; derived data, set only
    /// while the session runs the prefilter, rebuilt from block_k when it
    /// starts and after any restore.
    std::int8_t* block_k8{nullptr};
    float* block_meta{nullptr};
  };
  /// Per-launch values the kernels read from device memory, so a captured
  /// graph replays at any position.
  struct Control {
    std::uint32_t position;      ///< first position of the trunk batch
    std::uint32_t blocks;        ///< indexer blocks pooled so far
    std::uint32_t mtp_position;  ///< first position of the draft batch
    std::int32_t hidden_row;     ///< kept trunk row the draft reads, or -1
    std::uint32_t mtp_blocks;    ///< complete predictor indexer blocks
    superroc::hip::RecurrentPlace recurrent;  ///< of this batch
  };
  struct MtpState {
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};
    __half* block_k{nullptr};
    std::int8_t* block_k8{nullptr};
    float* block_meta{nullptr};
    std::uint32_t blocks{0};
    float* h{nullptr};  ///< [hc_dim] wide residual handed to the next draft
    float* target_hidden{nullptr};  ///< last max_speculative trunk rows
    std::uint32_t position{0};
    bool residual_valid{false};
    /// The request's draft table (draft_vocab.hpp): kMtpDraftExtraRows
    /// output() rows and their token IDs, -1 for an empty slot.
    std::uint8_t* draft_rows{nullptr};
    std::int32_t* draft_ids{nullptr};
  };

  mutable bool cancelled_{false};
  std::uint64_t mutation_epoch_{0};
  const Executor* owner_{nullptr};
  qwen::vision::DeviceInput vision_input_;
  std::uint32_t max_context_{0};
  bool mtp_enabled_{false};
  std::uint32_t index_capacity_{0};  ///< power-of-two raw indexer ring rows
  std::uint32_t position_{0};
  ContinuationHooks* continuation_hooks_{nullptr};
  std::vector<LinearState> linear_;
  std::vector<AttentionState> attention_;
  float* ple_history_{nullptr};  ///< [PleConvHistory()][hc_dim]
  RollbackRows ple_snapshots_;   ///< [max_spec-1][PleConvHistory()][hc_dim]
  NgramHistory ngram_;
  std::vector<NgramHistory> ngram_snapshots_;
  // Prefetches count against the const session that will consume them.
  mutable NgramCounters ngram_counters_;
  std::uint32_t spec_base_{0};    ///< position before the speculative batch
  std::uint32_t spec_tokens_{0};  ///< tokens of the pending speculative batch
  /// Where the recurrent states stand while rows are only in their logs.
  mutable std::optional<superroc::hip::RecurrentPlace> behind_;
  /// The Q8 input rows of this session's last two-stage head pass: passes of
  /// other sessions leave them in place for RecomputeSplitHead.
  std::uint8_t* split_input_{nullptr};
  std::uint32_t split_rows_{0};
  MtpState mtp_;
  Control* control_{nullptr};
  std::uint32_t blocks_{0};  ///< host shadow of Control::blocks
  /// The int8 block copies no longer match block_k (a restore wrote it);
  /// the next Run rebuilds them.
  bool shadow_stale_{false};
  /// Depth-gated paths this session runs (Executor::UpdateDepthGate): the
  /// bounded selection prefilter and the drafter selection reuse.
  bool select_bound_{false};
  bool mtp_reuse_{false};
  /// SUPERROC_FN_MTP_REUSE_SELECT: this session's last drafter selection row
  /// (allocated when reuse starts) and the drafter position it selected for;
  /// kNoMtpMask when the row holds no selection a chain step may reuse.
  static constexpr std::uint32_t kNoMtpMask = 0xFFFFFFFFU;
  std::uint32_t* mtp_mask_{nullptr};
  std::uint32_t mtp_mask_at_{kNoMtpMask};
  /// Storage of the int8 block copies, allocated when the prefilter first
  /// starts: one {copy, meta} pair per layer, then one for the drafter.
  std::vector<std::pair<std::int8_t*, float*>> shadow_storage_;
  /// Captured decode graphs by batch shape, and the shapes that ran eagerly
  /// once (the GEMM tier's arena must be grown before capture).
  std::unordered_map<std::uint64_t, RecordedPass> graphs_;
  std::unordered_set<std::uint64_t> warmed_;
  std::vector<void*> allocations_;
  std::size_t allocated_bytes_{0};
  std::size_t rollback_bytes_{0};
  std::function<bool()> is_cancelled_;
  std::vector<float*> rollback_allocations_;
  std::uint32_t rollback_depth_{0};
  /// The rows of them that ReserveRollback took: a reset keeps these.
  std::uint32_t rollback_reserved_{0};
  /// Every linear layer's `state` is its rollback-row buffer and
  /// `state_next` its own allocation (an odd number of swaps). Captured
  /// graphs key on it: they bake in both addresses.
  bool state_swapped_{false};
  void TrimRollback(std::uint32_t depth) noexcept;
  mutable std::shared_ptr<SnapshotRegistry> snapshots_;
  mutable std::shared_ptr<const SnapshotLineage> snapshot_lineage_;
  mutable std::uint32_t snapshot_position_{0};
  mutable std::uint32_t snapshot_mtp_position_{0};
  void PreserveSnapshots(std::uint32_t position,
                         std::uint32_t mtp_position) const;
};

/// A frozen mutable frontier with append-only caches owned by its live session.
/// It is consumed before another forward can reuse the checkpoint arena.
struct PrefillCheckpoint {
  ~PrefillCheckpoint();
  std::unique_ptr<Session> state;
  Session* source = nullptr;
  std::uint32_t tokens = 0;
  std::uint32_t hidden_rows = 0;
  std::vector<float> logits;
};

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = 8;
// Graph-key bit of a session whose linear layers read their swapped state
// buffers (Session::state_swapped_).
inline constexpr std::uint64_t kStateSwappedKey = std::uint64_t{1} << 38;
// Widest late in-pass checkpoint (SUPERROC_TAIL_CAPTURE dual capture): the
// earlier P view's boundary may trail the pass end by up to this many rows;
// its boundary logits and kept hidden rows stay in the widened final-layer
// scratch rows.
constexpr std::uint32_t kPairTailRows = 256;
// Grid in-pass checkpoints (SUPERROC_CACHE_INPASS_GRID): the planner's grid
// rows one pass may keep beside the pair, anywhere inside it. A grid row is
// a whole 128-row tile from the pass start, so every tiled launch covers the
// same rows as a pass ending there. The pass must be wide enough for the
// tiled prompt kernels.
constexpr std::uint32_t kMaxGridViews = 4;
constexpr std::uint32_t kGridViewRows = 128;
constexpr std::uint32_t kMinGridPassRows = 1024;

/// Runs the trunk graph on the GPU for one session at a time. Buffers are
/// sized once for `max_batch` tokens; longer prompts are fed in chunks.
class Executor {
public:
  struct Options {
    std::uint32_t max_batch{1};
    /// Rows of logits (and hidden states) a Forward call may return.
    std::uint32_t max_logit_rows{1};
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    std::uint32_t max_speculative{1};
    /// Context of the session that optional copies must leave room for.
    std::uint32_t max_context{0};
  };

  ~Executor();
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, NgramTable* ngram, Options options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool EnsureRollback(Session& session, std::uint32_t depth,
                                    std::string* error_msg) const;
  /// Takes the rows for `depth` drafts now and keeps them over resets; what
  /// does not fit is asked for by the first draft that needs it.
  void ReserveRollback(Session& session, std::uint32_t depth) const;
  /// How many of `rows` rows a checked pass of this session can take: all, or
  /// where no memory is left for the ones to take back, those it has.
  [[nodiscard]] std::size_t RowsWithRollback(Session& session,
                                             std::size_t rows) const;
  [[nodiscard]] std::size_t SessionBytes(
      core::SessionMode mode, std::uint32_t max_context,
      std::uint32_t rollback_depth) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// Whether a check pass of several requests reads each routed expert once for
  /// all its rows (SUPERROC_FN_BATCH_ONCE), so rows cost least in whole tiles.
  [[nodiscard]] bool BatchReadsExpertsOnce() const;

  enum class ForwardMode { kDecode, kVerify, kPrefill };
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakePrefillCheckpoint(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::string* error_msg,
      std::uint32_t max_tail = kVecBatch) const;
  /// A grid in-pass view: like the checkpoint above, at any row of the pass
  /// that is a multiple of kGridViewRows. `index` (below kMaxGridViews) names
  /// its storage. Needs a drafting session: only its passes keep the final
  /// residual of every row.
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakeGridCheckpoint(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::uint32_t index, std::string* error_msg) const;

  /// Appends `tokens` (at most max_batch) to the session and returns the
  /// logits of the last `n_logits` tokens in `logits` (n_logits * vocab
  /// floats, host memory). A null `logits` keeps the rows on the GPU for
  /// verification. The final wide residual of those tokens stays on
  /// the device for MtpForward. kVerify permits Rollback (at most
  /// max_speculative rows). kPrefill uses consistent prompt arithmetic at
  /// every chunk width. A kPrefill call may name the `next` chunk of the same
  /// prompt: once its own n-gram rows have arrived it starts reading the
  /// next chunk's, so that read overlaps this chunk's layers. The rows are
  /// used only if the next batch has exactly those tokens.
  [[nodiscard]] bool Forward(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t n_logits, float* logits, ForwardMode mode,
      std::string* error_msg, PrefillCheckpoint* checkpoint = nullptr,
      PrefillCheckpoint* checkpoint2 = nullptr,
      std::span<const std::int32_t> next = {},
      const std::function<void()>* logits_ready = nullptr,
      std::span<PrefillCheckpoint* const> grid = {}) const;

  /// Configure the ordered, zero-based completed trunk layers from the
  /// bridge. An executor can repeat the same setup, never replace it while
  /// decode graphs hold pointers into the capture buffer.
  [[nodiscard]] bool SetDFlashLayers(std::span<const std::uint32_t> layers,
                                     std::string* error_msg) const;
  // Set by the single executor owner before each target pass. The graph
  // key distinguishes capture on and off for single-session forwards.
  void CaptureDFlash(bool on) const noexcept {
    dflash_capture_ = on && dflash_features_ != nullptr;
  }
  /// Read only committed rows of the last Forward or the chain most
  /// recently selected by SelectBatchLogits. Rollback preserves the taps.
  /// Layout is contiguous [rows][configured layers][hidden_size].
  [[nodiscard]] bool ReadDFlashRows(std::uint32_t rows,
                                    std::span<const float>* features,
                                    std::string* error_msg) const;

  struct PromptItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    float* logits;  ///< host storage, one vocabulary row per session
    std::function<void()> logits_ready{};
  };
  /// Cold text prompts only. A failed dispatch invalidates all submitted
  /// sessions. On success discard cancelled slots, including their logits.
  [[nodiscard]] bool CanForwardPromptBatch(
      std::span<const PromptItem> items) const;
  [[nodiscard]] bool ForwardPromptBatch(std::span<const PromptItem> items,
                                        std::string* error_msg) const;

  struct BatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    bool speculative;
    bool capture_dflash{false};
    const sampling::SamplerState* sampler{nullptr};
  };
  /// Packs independent decode chains for shared projections. Every chain
  /// keeps its own recurrent/KV state and the decode arithmetic (<=8 rows).
  /// Logit rows remain in batch order until SelectBatchLogits is called.
  [[nodiscard]] bool ForwardBatch(std::span<const BatchItem> items,
                                  std::string* error_msg) const;
  [[nodiscard]] bool SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                       float* logits,
                                       std::string* error_msg) const;
  [[nodiscard]] bool ReadVerificationRows(std::uint32_t row,
                                          std::span<float> logits,
                                          std::string* error_msg) const;
  /// Ends the next pass of `session` in the two-stage head (split_head.hpp),
  /// a pass of at most kVecBatch logit rows that downloads none: its rows hold
  /// the tokens whose logits come within `slack` of the top. With `top` above
  /// 0 tokens below the `top` best logits may be missing
  /// (SamplerState::PartialLogitTop). False when this model runs without that
  /// head.
  bool RequestSplitHead(const Session& session, float slack,
                        std::size_t top = 0) const noexcept;
  /// The tokens logit row `row` of the pass just finished kept.
  void ReadSplitHead(std::uint32_t row, sampling::PartialLogitRow* out) const;
  /// Computes the complete rows of `session`'s last two-stage pass with the
  /// full head into the verification rows and, with `host`, copies row `row`
  /// there. Waits for the stream.
  [[nodiscard]] bool RecomputeSplitHead(const Session& session,
                                        std::uint32_t row, float* host,
                                        std::string* error_msg) const;
  /// Device bytes the two-stage head holds beside the weights.
  [[nodiscard]] std::size_t SplitHeadBytes() const noexcept {
    return split_.bytes;
  }
  /// Passes that ended in that head so far; empty without it.
  [[nodiscard]] std::optional<std::uint64_t> SplitHeadPasses() const noexcept {
    return split_.copy != nullptr ? std::optional(split_stats_.passes)
                                  : std::nullopt;
  }
  /// Counts a row whose kept tokens did not decide the next token.
  void CountSplitHeadMiss() const noexcept { ++split_stats_.undecided; }

  /// Writes the rows that only the logs have into the recurrent states, before
  /// anything outside of a batch reads them. A thread that copies a resting
  /// session, while another thread may run the batches of its peers, gives a
  /// stream of its own; the states are ready on return.
  bool SettleRecurrence(const Session& session, std::string* error_msg,
                        hipStream_t stream = nullptr) const;
  /// Keeps the first `keep` (1..n) tokens of the last speculative batch and
  /// discards the rest. If `logits` is supplied, copies the kept frontier
  /// into it using the same synchronization as rollback. With `defer`,
  /// `logits` must be pinned host memory: the row is copied straight into it
  /// and nothing waits; the caller synchronizes stream() before reading it.
  [[nodiscard]] bool Rollback(Session& session, std::uint32_t keep,
                              std::string* error_msg, float* logits = nullptr,
                              bool defer = false) const;

  /// Runs the draft block over `tokens` (at most max_batch) at the session's
  /// MTP position. The hidden input of token i is the trunk residual of row
  /// `hidden_row + i` of the last Forward batch, or, with hidden_row < 0
  /// (single token), the draft block's own residual from the previous call.
  /// Only requested outputs are computed. Production requests a greedy
  /// token or compact candidate logits. Catch-up skips the output head
  /// when only the draft state is needed.
  struct MtpOutput {
    std::int32_t* token{nullptr};
    MtpCandidateLogits* candidates{nullptr};
    MtpTrace* trace{nullptr};  ///< final-row diagnostic; disables graph capture
    /// Prefill needs only persistent KV. A subsequent full forward with
    /// known trunk hidden rows is required before heads/recursive proposals.
    bool kv_only{false};
    /// Draft through the small head (the output() prefix plus the
    /// session's draft table) when the model has one.
    bool draft_subset{false};
    bool gate_only{false};  ///< Only the top ten greedy gate scores are read.
    unsigned mode64{0};     ///< Single greedy Qwen4 MTP proposals only.
  };
  struct MtpHeadItem {
    Session* session;
    MtpOutput output;
  };
  struct MtpBatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::int32_t hidden_row;
  };
  /// Copies output() rows `ids` into the session's draft table from slot
  /// `first` on. Enqueued on stream(); never during graph capture.
  [[nodiscard]] bool AppendDraftRows(Session& session, std::uint32_t first,
                                     std::span<const std::int32_t> ids,
                                     std::string* error_msg) const;
  /// Empties the session's draft table from slot `first` on.
  [[nodiscard]] bool ClearDraftRows(Session& session, std::uint32_t first,
                                    std::string* error_msg) const;
  /// Runs independent short predictor chains with shared projections and
  /// private attention caches, positions and carried hidden states.
  [[nodiscard]] bool MtpForwardBatch(std::span<const MtpBatchItem> items,
                                     std::string* error_msg,
                                     bool cache_only = false) const;
  /// Projects each session's carried draft hidden state with shared weights.
  [[nodiscard]] bool MtpHeads(std::span<const MtpHeadItem> items,
                              std::string* error_msg) const;
  /// SUPERROC_FN_ROUND_OVERLAP=1: starts the n-gram table read of the
  /// last token of a verify chain that is still being drafted, so its rows
  /// sit in the table's row cache when the verify gathers them. Only the
  /// time the rows arrive changes; the rows and every value are the same.
  /// Best effort: nothing starts while another gather is out.
  void WarmVerifyRow(const Session& session,
                     std::span<const std::int32_t> chain) const;
  [[nodiscard]] bool MtpForward(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::int32_t hidden_row, MtpOutput output,
                                std::string* error_msg,
                                const float* hidden_source = nullptr) const;
  /// Leading kept trunk rows, for independent predictor qualification.
  [[nodiscard]] bool CopyTrunkHidden(const Session& session,
                                     std::span<float> hidden,
                                     std::string* error_msg) const;

  /// Greedy verification keeps full logit rows on the GPU, including penalties.
  /// One more prediction than drafts also takes the (penalized) argmax of the
  /// last verified row, the frontier of a fully accepted batch.
  [[nodiscard]] bool GreedyMtpPredictions(
      std::span<ArgmaxCandidate> predictions,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;

  /// A session's complete context as one host byte payload: recurrent and
  /// PLE state, KV and indexer caches up to the position, and the draft
  /// block's caches plus the `hidden_rows` most recent kept trunk rows.
  /// The payload restores into any session of this executor whose context
  /// holds the position; the pending speculative batch must be empty.
  struct SnapshotInfo {
    std::uint32_t position{0};
    std::uint32_t hidden_rows{0};
  };
  [[nodiscard]] std::uint64_t SnapshotBytes(const Session& session,
                                            std::uint32_t hidden_rows) const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      const Session& session, std::uint32_t position) const;
  [[nodiscard]] bool SaveSnapshot(
      const Session& session, std::uint32_t hidden_rows,
      std::span<std::uint8_t> payload, std::string* error_msg,
      std::shared_ptr<SnapshotState>* deferred = nullptr,
      std::shared_ptr<void> storage = {}) const;
  /// Reuse at most the rollback rows needed by the restored operation;
  /// restoration never grows scratch. Callers derive this bound from the
  /// restored policy (or the concrete verifier width in a diagnostic).
  [[nodiscard]] bool RestoreSnapshot(
      Session& session, std::span<const std::uint8_t> payload,
      SnapshotInfo* info, std::string* error_msg, std::uint32_t next_drafts = 0,
      const SnapshotState* deferred = nullptr) const;

  /// Rewinds the draft block's own context.
  void MtpRewind(Session& session, std::uint32_t position) const {
    if (session.continuation_hooks_ && position < session.mtp_.position)
      session.continuation_hooks_->BeforeWrite(
          true, position, session.mtp_.position,
          std::min(session.mtp_.blocks, position / config().compress_ratio),
          session.mtp_.blocks);
    if (session.mtp_.position != position)
      session.mtp_.residual_valid = false;
    session.mtp_.position = position;
    session.mtp_.blocks =
        std::min(session.mtp_.blocks, position / config().compress_ratio);
  }
  [[nodiscard]] std::uint32_t MtpPosition(
      const Session& session) const noexcept {
    return session.mtp_.position;
  }

  [[nodiscard]] const Config& config() const noexcept {
    return model_->config();
  }
  [[nodiscard]] std::uint32_t max_batch() const noexcept {
    return options_.max_batch;
  }
  [[nodiscard]] std::uint32_t max_speculative() const noexcept {
    return options_.max_speculative;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return model_->has_mtp(); }

private:
  Executor() = default;

  /// Visits every device region of a snapshot in payload order with
  /// (device pointer or null when sizing, payload offset, bytes, name).
  /// Returns the payload size, or 0 once a visit failed.
  template<typename Visit>
  static std::uint64_t WalkSnapshot(const SnapshotHeader& h,
                                    const Session* session, Visit&& visit);

  /// An activation batch quantized once for the decode GEMVs; `data` is
  /// null when the batch is wide enough for the tiled path.
  struct Q8Input {
    const float* x;
    const void* data;
    std::uint32_t n;
    std::uint32_t k;
    const std::int8_t* fp4_q{nullptr};  ///< this activation for FP4 weights
    const float* fp4_d{nullptr};
  };
  bool Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                Q8Input* q, std::string* error_msg) const;
  /// One quantisation for projections that are all FP4; valid until the next
  /// FP4 quantisation.
  bool QuantizeFp4(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                   Q8Input* q, std::string* error_msg) const;
  /// Q8_1 rows of a small-batch input that its producer kernel already
  /// wrote (byte-identical to Quantize's), or null.
  const void* ReadyQ8(const float* x, std::uint32_t n_tokens,
                      std::uint32_t k) const;
  /// Whether s_.mixed_fp4_q/d already hold x in the FP4 GEMV's Q8_1 form
  /// (written by the mix epilogue under SUPERROC_FN_MIX_FP4Q8).
  bool ReadyFp4Mixed(const float* x, std::uint32_t n_tokens,
                     std::uint32_t k) const;
  /// Forgets the producer-written Q8_1 rows (their sources are rewritten).
  void DropReadyQ8() const;
  bool Dense(const DeviceTensor& w, const Q8Input& q, float* out,
             std::string* error_msg) const;
  /// `position`: the first row's place in its text, see BlasLt::Gemm.
  bool Dense(const DeviceTensor& w, const float* x, float* out,
             std::uint32_t n_tokens, std::string* error_msg,
             std::int64_t position = -1) const;
  /// out = (up . x) * silu(gate . x); s_.shexp_gate is scratch.
  /// With `down` (the projection that consumes the result), a wide batch
  /// leaves only that projection's staged input form (F16 rows in
  /// s_.x_half or the tiled Q8 layout in s_.x_q8t, registered in the input
  /// cache); `out` then holds the gate projection, not the result.
  bool GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                  const float* x, float* out, std::uint32_t n_tokens,
                  const DeviceTensor* down, std::string* error_msg) const;
  /// The 4-bit prefill route (SUPERROC_INT4_WEIGHTS, narrowed by
  /// SUPERROC_INT4_TENSORS; off unless a route file is given). True when
  /// this projection of this batch runs on the route.
  struct Int4State;
  bool FnInt4Applies(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// The routed form of Dense: F16 rows packed once per input, then the
  /// int4 WMMA GEMM. Only called when FnInt4Applies holds.
  bool FnInt4Dense(const DeviceTensor& w, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg) const;
  /// The routed form of the shared expert's gate+up pair: SwiGLU rows in
  /// s_.shexp_half with shexp_half_ready_ set. False with *handled false
  /// leaves GatedDense on its stock path.
  bool FnInt4Gated(const DeviceTensor& up, const DeviceTensor& gate,
                   const float* x, std::uint32_t n_tokens,
                   std::string* error_msg, bool* handled) const;
  /// Builds the route state from the environment at Create; a null result
  /// with true means no route file was given (a canonical server leaves
  /// the route off too).
  static bool BuildInt4(const DeviceModel& model, std::uint32_t max_batch,
                        hipStream_t stream, std::unique_ptr<Int4State>* out,
                        std::string* error_msg);
  /// Reuse or populate the 16-bit activation staging buffer. `pitched`: the
  /// reader takes rows half_pitch_ elements apart; others get packed rows.
  void PrepareHalfInput(const float* x, std::uint32_t rows, std::uint32_t cols,
                        bool pitched = false, bool bf16 = false) const;
  /// Row pitch of a pass's hidden-wide F16 rows. Rows of 2048 or 2560 halves
  /// are 4 or 5 KiB apart when packed, and a pass then reads all of them
  /// through the same few memory channels at a time.
  [[nodiscard]] std::uint32_t HalfPitch(std::uint32_t rows,
                                        std::uint32_t cols) const;
  /// Whether the routed experts of layer l read F16 rows with that pitch in a
  /// pass of n_tokens rows: on the 128-token gate/up tiles, not on narrow ones.
  [[nodiscard]] bool ExpertsTakePitch(const DeviceLayer& l,
                                      std::uint32_t n_tokens) const;
  /// Row pitch of a pass's F16 norm rows, which the mixer gathers by column.
  [[nodiscard]] std::uint32_t NormPitch(std::uint32_t rows) const;
  /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
  bool DenseF16Route(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// True when a wide projection reads its input through the F16 rows in
  /// s_.x_half alone, so the mix need not write F32 or tiled Q8 copies.
  bool ReadsHalfRows(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// True when a wide FP4 layer's mixer reads the mix only as F16 rows.
  bool Fp4MixHalfOnly(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// True when a wide FP4 layer's FFN reads the mix only as F16 rows.
  bool Fp4FfnHalfOnly(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// True when a shared expert's FP4 down projection takes the F16 kernel.
  bool Fp4SharedDownF16(const DeviceTensor& down, std::uint32_t n_tokens) const;
  void RoutedHints(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Reads the routing of the current batch back and derives the tile
  /// hints for its expert GEMMs (tiled batches only).
  bool RouteHints(const DeviceLayer& l, std::uint32_t n_tokens, bool fp4_mapped,
                  std::string* error_msg, bool kq_down,
                  std::uint32_t device_tiles) const;
  /// Routed gate/up projections followed by SwiGLU.
  bool GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    std::string* error_msg) const;
  bool Experts(const DeviceTensor& w, const float* x, const std::int32_t* ids,
               float* out, std::uint32_t n_rows, std::uint32_t n_used,
               std::uint32_t n_tokens, std::string* error_msg) const;
  [[nodiscard]] bool HasIq4xsExperts() const;
  /// `same_rows`: the call right before this one had the same x and ids, so
  /// its row map and narrowed rows are still in the scratch (gate, then up).
  bool ExpertsIq4xs(const DeviceTensor& w, const float* x,
                    const std::int32_t* ids, float* out, std::uint32_t n_rows,
                    std::uint32_t n_used, std::uint32_t n_tokens,
                    std::string* error_msg, bool same_rows = false) const;
  /// `normed` says the previous Combine already produced m's grouped norm
  /// of res (F32 in s_.xn, or F16 plus tiled Q8 on the wide route).
  /// `half_only` leaves only the F16 copy of `mixed`; `no_f32` keeps its
  /// F16 and tiled Q8 copies but skips the F32 rows nothing reads.
  /// `packed_half` leaves the F16 rows without a pitch, for readers that take
  /// none.
  bool HcMix(const DeviceMixer& m, const float* res, bool normed, float* mixed,
             float* inject, std::uint32_t n_tokens, std::string* error_msg,
             bool half_only = false, bool no_f32 = false,
             bool packed_half = false) const;
  /// Share mixer projections across decode requests without selecting the
  /// prefill arithmetic. Injection rows are compact across the whole batch.
  bool HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                  float* mixed, float* inject, std::uint32_t rows,
                  std::string* error) const;
  void CombineBatch(float* res, const float* gamma, std::uint32_t rows) const;
  /// Residual update by the block output plus the grouped norm for the next
  /// mixer (`gamma`); wide batches write it as F16 and tiled Q8. With that
  /// mixer's F32 `inject_w`, the fused MoE combine also leaves its inject
  /// partials in s_.inject (inject_fused_).
  void Combine(float* res, const float* gamma, std::uint32_t n_tokens,
               const float* inject_w = nullptr,
               const DeviceMixer* next63 = nullptr) const;
  /// The BF16 row of `res` when the combine over it keeps the residual in
  /// BF16 (narrowing the pass's rows first if they are F32); null when the
  /// F32 rows are to be used.
  void* Res16(const float* res, std::uint32_t n_tokens) const;
  /// `inv_rms` row for `res` (4 floats per token); null when the buffer is off.
  float* InvRmsAt(const float* res) const;
  /// Rewrites block_out and shexp_out as F32 rows where this pass left them
  /// as F16 (half_block_, half_shexp_), for a reader of F32 rows.
  bool SettleHalfRows(std::uint32_t n_tokens) const;
  /// Widens the BF16 residual back into the F32 rows if it is current.
  void SettleRes16() const;
  /// Hashes the batch's n-gram rows and starts reading them from disk, so
  /// the read overlaps the layers before the PLE one.
  bool PleFetch(Session& s, std::span<const std::int32_t> tokens,
                bool speculative, std::string* error_msg) const;
  bool WaitPle(std::string* error_msg) const;
  /// Starts reading `next`'s rows into the prefetch buffer. Best effort: a
  /// prefetch that cannot start is skipped.
  void PrefetchPle(const Session& s, std::span<const std::int32_t> next) const;
  /// Waits for a prefetch in flight before another read; its rows stay
  /// claimable.
  void FinishPrefetch() const;
  /// Waits for a WarmVerifyRow read before any other table read starts.
  void FinishWarm() const;
  mutable bool warm_pending_{false};
  mutable std::vector<std::uint32_t> warm_rows_;
  mutable std::vector<float> warm_emb_;
  bool Ple(const DeviceLayer& l, Session& s, std::uint32_t n_tokens, float* res,
           bool speculative, std::string* error_msg,
           bool embeddings_ready = false,
           PrefillCheckpoint* checkpoint = nullptr,
           PrefillCheckpoint* checkpoint2 = nullptr,
           std::span<PrefillCheckpoint* const> grid = {}) const;
  /// Whether sessions keep the recurrent state behind a log of rows
  /// (superroc::hip::RecurrentRows) instead of copies to roll back to.
  bool KeepsRowLog() const noexcept;
  /// Floats of one layer's two logs.
  std::size_t RowLogFloats() const noexcept;
  /// Whether a batch leaves its rows in the log. Every other batch writes the
  /// states.
  static bool LogsRows(const Session::LinearState& s,
                       std::uint32_t n_tokens) noexcept;
  /// Before a batch of `n_tokens` at the session's position: the place its
  /// launches start from, or up-to-date states for a batch that writes them.
  bool BeginRecurrence(Session& session, std::uint32_t n_tokens,
                       superroc::hip::RecurrentPlace* place,
                       std::string* error_msg) const;
  bool LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                       const float* x, float* out, std::uint32_t n_tokens,
                       bool speculative, std::string* error_msg,
                       bool projections_ready = false,
                       bool project_output = true,
                       GdnCheckpoint checkpoint = {},
                       GdnCheckpoint checkpoint2 = {},
                       std::span<const GdnCheckpoint> grid = {}) const;
  /// `pos`/`first_block` are device values; `start_pos` and `pool_grid`
  /// are their host-side counterparts for the eager-only decisions.
  bool Attention(const DeviceLayer& l, Session::AttentionState& s,
                 const float* x, float* out, std::uint32_t n_tokens,
                 const std::uint32_t* pos, const std::uint32_t* first_block,
                 std::uint32_t start_pos, std::uint32_t pool_grid,
                 std::uint32_t max_context, bool sparse, std::string* error_msg,
                 bool last_only = false, bool projections_ready = false,
                 bool project_output = true,
                 std::uint32_t checkpoint_tokens = 0,
                 std::uint32_t checkpoint_tokens2 = 0,
                 std::span<const std::uint32_t> grid_tokens = {}) const;
  mutable bool in_draft_head_ = false;
  [[nodiscard]] std::uint32_t ActiveExperts() const {
    // The trunk may route fewer experts than the file; the draft head keeps
    // the file's count.
    return in_draft_head_ ? config().num_experts_file
                          : config().num_experts_used;
  }
  bool Moe(const DeviceLayer& l, const float* x, float* out,
           std::uint32_t n_tokens, std::string* error_msg,
           bool last_only = false, bool shared_prompt = false) const;
  /// The Q8_1 rows of x if the router and the shared expert of layer l can run
  /// as one launch (2048-wide profile, SUPERROC_Q4_SHARED20=0 turns it off).
  const void* Shared20(const DeviceLayer& l, const float* x,
                       std::uint32_t n_tokens, bool last_only) const;
  /// Whether MoeExperts takes the routed F16 WMMA route, whose epilogue the
  /// following combine absorbs (see Moe).
  bool WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const;
  bool Q8ExpertTiles(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// Runs routed experts after the router and shared expert are ready.
  bool MoeExperts(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, std::string* error_msg,
                  const void* shared50 = nullptr,
                  std::uint32_t device_tiles = 0) const;
  bool MoeBatch(const DeviceLayer& l, const float* x, float* out,
                std::uint32_t rows, std::string* error) const;
  /// Whether a draft of `session` requesting the small head gets it.
  bool UseDraftSubset(const Session& session, bool requested) const noexcept {
    return requested && !model_->draft_output().empty() &&
           session.mtp_.draft_rows != nullptr;
  }
  /// The session's draft table as a weight of kMtpDraftExtraRows rows.
  DeviceTensor DraftTable(const Session& session) const noexcept;
  /// Small-head draft logits: prefix rows, then the table rows with empty
  /// slots at -infinity.
  bool DraftLogits(const Session& session, const float* x, float* logits,
                   std::string* error_msg, std::uint32_t rows64) const;
  /// Selects the greedy token or compact candidates from MTP draft logits.
  /// With `draft`, the logits come from that session's small head and the
  /// returned IDs are remapped to token IDs.
  bool MtpHead(const DeviceMixer& head, const float* res, bool token,
               bool candidates, const Session* draft, std::string* error_msg,
               bool gate_only = false, std::uint32_t rows64 = 0) const;
  /// Enqueues one trunk batch (control and token upload through logits).
  bool ForwardBody(Session& session, std::uint32_t n, std::uint32_t n_logits,
                   bool download_logits, bool speculative, bool sparse,
                   std::uint32_t start_pos, std::uint32_t pool_grid,
                   std::uint32_t first_layer, std::uint32_t end_layer,
                   std::string* error_msg,
                   PrefillCheckpoint* checkpoint = nullptr,
                   PrefillCheckpoint* checkpoint2 = nullptr,
                   bool embeddings_ready = false,
                   std::span<PrefillCheckpoint* const> grid = {},
                   bool split_head = false) const;
  bool MtpBody(Session& session, std::uint32_t n, std::uint32_t pos, bool token,
               bool candidates, std::string* error_msg, std::uint32_t pool_grid,
               const float* hidden_source, MtpTrace* trace, bool kv_only,
               bool draft_subset, bool gate_only, std::uint32_t rows64) const;
  /// Runs `body` eagerly, or as the session's captured graph for `key`
  /// when `graph` is set. A prefix may leave its work queued so the host
  /// can wait for disk reads while the GPU computes it.
  bool Run(Session& session, std::uint64_t key, bool graph,
           const std::function<bool()>& body, std::string* error_msg,
           bool synchronize = true) const;

  const DeviceModel* model_{nullptr};
  NgramTable* ngram_{nullptr};
  Options options_;
  [[nodiscard]] std::shared_ptr<SnapshotAllocator> GetSnapshotAllocator() const;
  mutable std::once_flag snapshot_allocator_once_;
  mutable std::shared_ptr<SnapshotAllocator> snapshot_allocator_;
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakeCheckpointView(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::shared_ptr<void>& arena) const;
  // The stable view, the late point's view, then the grid views.
  mutable std::array<std::shared_ptr<void>, 2 + kMaxGridViews>
      checkpoint_storage_;
  hipStream_t stream_{nullptr};
  /// The direct program queued last and not yet waited for (Run).
  mutable superroc::hip::DirectProgram* direct_running_{nullptr};
  mutable std::mutex settle_mutex_;  ///< one copy at a time settles a session
  /// Waits for that program: HIP work must not start before it has ended.
  bool SettleDirect(std::string* error_msg) const;
  hipEvent_t counts_ready_{nullptr};
  // Private graph-capture branch. The two events express stream dependencies
  // only, and all work joins stream_ before the next consumer.
  hipStream_t branch47_{nullptr};
  hipEvent_t ready47_{nullptr}, done47_{nullptr};
  unsigned mode47_{0};
  mutable unsigned capture47_{0};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<BlasLt> blaslt_;

  // Scratch, sized for max_batch tokens. Names follow reference.cpp.
  struct Scratch {
    std::int32_t* tokens;
    void* x_half;          ///< activations narrowed to the weight's 16-bit type
    void* x_q8[2];         ///< Q8_1 activations of a decode batch, alternating
    std::int8_t* fp4_x_q;  ///< an FFN input's FP4 activations, kept across the
                           ///< shared expert
    float* fp4_x_d;
    std::int8_t* mixed_fp4_q;  ///< mixed in the FP4 GEMV's Q8_1 form, by the
                               ///< mix epilogue (SUPERROC_FN_MIX_FP4Q8)
    float* mixed_fp4_d;
    std::int8_t* gdn_fp4_q;  ///< gdn_out likewise, by the GDN epilogue
                             ///< (SUPERROC_FN_GDN_FP4Q8)
    float* gdn_fp4_d;
    /// Q8_1 rows of a decode batch written by the kernel that produces
    /// them: xn by HcCombine, lo by SiluScale, mixed by the mix epilogue.
    void* xn_q8_1;
    void* lo_q8_1;
    unsigned* hc50{
        nullptr};  ///< Per-executor completion words for ten Q8 blocks.
    unsigned* down_arrivals{nullptr};  ///< 8 last-finisher counters.
    void* mixed_q8_1;
    void* gdn_q8_1;  ///< by the GDN epilogue (ssm_out's input)
    void* ctx_q8_1;  ///< by the attention output gate (attn_out's input)
    void* x_q8t;     ///< tiled Q8 activations of a wide batch (W8A8 route)
    // FLASHNEXT: S8 -- superroc_fp4's own 576-byte Q8_1 tile layout (NOT
    // x_q8t's).
    void* fp4_q8_act;  ///< dense FP4 prefill activations
    void* fp4_q8_e;    ///< routed gate/up activations (group tile order)
    void* fp4_q8_h;    ///< routed SwiGLU rows for the down projection
    float* res;
    /// res in BF16 on the wide prompt pass (SUPERROC_FN_PF_RES_BF16;
    /// null otherwise). Indexed from the pass's first row: RowScratch does
    /// not move it.
    void* res16;
    /// One F32 inverse RMS per token and stream (max_batch * 4). Null unless
    /// the BF16 residual and the inverse-RMS switch are both on. Not moved
    /// by a row view: callers add the residual's row.
    float* inv_rms{nullptr};
    float* xn;
    __half* xn_half;  ///< xn as F16 on the F16 mixer input route
    void* xn_q8t;     ///< xn as tiled Q8 for the W8A8 mixer down projection
    float* lo;
    float* hc_gate;
    float* mixed;
    float* inject;
    float* block_out;
    float* hc_defer_w;  ///< [t][4] stream weights of a deferred combine
    // linear attention
    float* qkv;
    float* z;
    float* qkvz;  ///< [t][qkv | z] from the stacked projection
    float* alpha_beta;
    float* conv_scratch;
    float* qn;
    float* kn;
    float* gdn_raw;
    float* gdn_out;
    unsigned* gdn_arrivals{nullptr};  ///< 32 last-finisher counters.
    // attention
    float* qg;  ///< [t][q|gate (; k ; v)]
    float* q;
    float* attn_gate;
    float* k;
    float* v;
    float* iq;
    float* ik;
    std::uint32_t* mask;
    float* scores;
    float* ctx;
    float* attn_partials;  ///< split-key partials of a narrow batch
    /// iq, ik and mask of a narrow batch (NarrowSelect); null: those above
    float* narrow_iq{nullptr};
    float* narrow_ik{nullptr};
    std::uint32_t* narrow_mask{nullptr};
    std::uint32_t* attn_lists;   ///< [row][selection budget] compacted blocks
    std::uint32_t* attn_counts;  ///< selected blocks per narrow-batch row
    // ple
    float* ple_emb;
    float* ple_key;
    std::uint16_t* ple_key_rows;  ///< padded copy of the BF16 key weights
    float* ple_value;
    float* ple_query;
    float* ple_gated;
    float* ple_norm;
    float* ple_conv;
    float* ple_history_scratch;
    // moe
    float* router;
    std::int32_t* ids;
    std::uint32_t* expert_counts;
    // Routed WMMA route: 16-row padded bucket bounds, scatter cursors, the
    // compact row -> (token, slot) maps and the tiled Q8 gathered rows.
    std::int32_t* routed_bounds;
    std::int32_t* routed_cursors;
    std::int32_t* rows_token;
    std::int32_t* rows_slot;
    std::int32_t* routed_tiles;  ///< (expert | tile << 16) per launched tile
    // FLASHNEXT: S8 -- the grouped FP4 routed-expert prefill
    // (superroc_fp4_moe_group_batch -> superroc_fp4_{wmma_,}gemm_grp ->
    // slot_gather_sum). Slot maps, the 16-token tile prefix and the identity
    // row map the float grouped GEMM needs. Sized in Create; never grown
    // mid-capture.
    std::int32_t* fp4_slot_tok;     ///< slot j -> token
    std::int32_t* fp4_token_slots;  ///< token*t_used+s -> slot, for the gather
    std::int32_t* fp4_slot_dest;    ///< slot j -> (tile << 4) | lane
    std::int32_t* fp4_ident;        ///< identity row map (float grouped GEMM)
    std::int32_t* fp4_grp_e;
    std::int32_t* fp4_grp_off;
    std::int32_t* fp4_grp_cnt;
    std::int32_t* fp4_grp_zp;
    float* fp4_slot_w;  ///< slot j -> router weight
    float* weights;
    float* gate_e;
    float* up_e;
    float* down_e;
    float* shexp_gate;
    float* shexp_up;
    std::int8_t* shexp_fp4_q;  ///< shexp_up in the FP4 GEMV's Q8_1 form
    float* shexp_fp4_d;
    float* shexp_out;
    /// Shared-expert SwiGLU rows narrowed for the F16 down projection, so
    /// s_.x_half keeps the routed experts' token rows.
    __half* shexp_half;
    std::int32_t* iq4xs_tiles{nullptr};
    std::int32_t* iq4xs_bounds{nullptr};
    std::int32_t* iq4xs_rows_in{nullptr};
    std::int32_t* iq4xs_rows_out{nullptr};
    __half* iq4xs_x_half{nullptr};
    __half* iq4xs_out_half{nullptr};
    // head and hidden rows kept for the draft block
    float* logits;
    // mtp
    float* mtp_h;
    float* mtp_embd;
    float* mtp_eproj;
    float* mtp_res;
    ArgmaxCandidate* mtp_argmax;
    std::int32_t* mtp_token;
    std::uint32_t* mtp_ids;
    std::uint32_t* mtp_scratch_ids;
    float* mtp_scores;
    // compact draft head (compact_head.hpp); null unless it is loaded
    float* compact_z;
    std::int8_t* compact_zq;
    float* compact_zd;
    std::int8_t* compact_xq;
    float* compact_xd;
    float* compact_scores;
    std::int32_t* compact_ids;
  };
  mutable Scratch s_{};
  /// Rows the compact draft head scores exactly (0: compact head not loaded).
  std::uint32_t compact_count_{0};
  // The drafter ranks its word list on the first N columns of every row,
  // then computes the best SUPERROC_FN_COMPACT_K rows exactly; the first
  // 4096 rows and the words of the request are always exact.
  unsigned draft_rank_columns_{0};
  // FLASHNEXT: S7 -- device all-ones router weights so the MoE epilogue can
  // fold the superroc_fp4 expert path's already-weighted expert sum with
  // used=1. Sized for max_batch (S8 prefill folds a whole chunk through it).
  mutable float* moe_ones_ = nullptr;
  // SUPERROC_FN_XPERT_FUSE scratch: x and SwiGLU output in Q8_1 for up to
  // kVecBatch rows, and the route's status word (mapped host memory).
  mutable std::int8_t* xp_xq_ = nullptr;
  mutable float* xp_xd_ = nullptr;
  mutable std::int8_t* xp_hq_ = nullptr;
  mutable float* xp_hd_ = nullptr;
  mutable int* xp_rc_host_ = nullptr;
  bool XpertBuffers(std::string* error_msg) const;
  mutable std::uint32_t moe_ones_cap_ = 0;
  // FLASHNEXT: bounds for the grouped FP4 prefill buffers, and the
  // event that orders superroc_fp4's NULL-stream entry points against stream_.
  std::uint32_t fp4_group_cap_{256};
  std::uint32_t fp4_tiles_cap_{0};
  hipEvent_t fp4_order_{nullptr};
  // FLASHNEXT: LFN_DECODE_PROFILE=1 records HIP events around each
  // decode stage and counts kernel launches. The flag also runs that token
  // eagerly so the events are not graph nodes. Unset, decode stays captured
  // and these fields are unused.
  bool decode_prof_{false};
  // Two-stage output head (split_head.hpp): the copy built at load, a pass's
  // scratch, and what it keeps on the device and for the host.
  SplitHeadMemory split_;  ///< null pointers: the full head serves
  SplitHeadTop* split_top_host_{nullptr};
  /// The device's slack and draw_top, in this order.
  struct SplitReach {
    float slack;
    std::int32_t top;
  };
  static_assert(sizeof(SplitReach) == 8);
  static_assert(offsetof(SplitReach, top) == 4);
  SplitReach* split_reach_host_{nullptr};  ///< pinned, read by graph replays
  bool split_raise_{false};                ///< SUPERROC_FN_SPLIT_HEAD_TOPK
  mutable bool split_request_{false};
  mutable bool draft_estimate_now_{false};   ///< this drafter pass uses it
  mutable bool draft_estimate_used_{false};  ///< the last draft read did
  struct SplitStats {
    std::uint64_t passes{0};     ///< passes that ended in the two-stage head
    std::uint64_t rows{0};       ///< logit rows of those passes
    std::uint64_t computed{0};   ///< vocabulary rows their second stage read
    std::uint64_t open{0};       ///< passes that kept nothing
    std::uint64_t undecided{0};  ///< rows whose kept tokens left it open
    std::uint64_t complete{0};   ///< full-head passes run for them
  };
  mutable SplitStats split_stats_;
  bool PrepareSplitHead(std::string* error_msg);
  void LogSplitHead() const;
  static constexpr int kProfLayers = 64;
  static constexpr int kProfMarks = 8;
  hipEvent_t prof_ev_[kProfLayers][kProfMarks]{};
  hipEvent_t prof_embed_[2]{};
  hipEvent_t prof_head_[2]{};
  bool prof_ready_{false};
  mutable int prof_il_{-1};
  mutable int prof_fp4_pending_{0};
  mutable int prof_seen_{0};
  mutable int prof_n_{0};
  mutable int prof_launches_{0};
  mutable int prof_fp4_launches_{0};
  mutable double prof_lin_{0};
  mutable double prof_attn_{0};
  mutable double prof_route_{0};
  mutable double prof_exp_{0};
  mutable double prof_shared_{0};
  mutable double prof_mix_{0};
  mutable double prof_head_ms_{0};
  mutable double prof_embed_ms_{0};
  mutable double prof_wall_{0};
  mutable double prof_gap_{0};
  mutable std::uint64_t prof_pos_sum_{0};
  mutable std::uint64_t prof_prev_end_ns_{0};
  mutable std::uint64_t prof_wall_pending_{0};
  mutable std::uint64_t prof_gap_pending_{0};
  mutable bool prof_bytes_ready_{false};
  mutable double prof_b_lin_{0};
  mutable double prof_b_attn_{0};
  mutable double prof_b_route_{0};
  mutable double prof_b_exp_{0};
  mutable double prof_b_shared_{0};
  mutable double prof_b_mix_{0};
  mutable double prof_b_head_{0};
  /// The sidecar's draft head, read per draft step (0 without one).
  mutable double prof_b_draft_head_{0};
  mutable double prof_b_embed_{0};
  mutable double prof_b_gdn_{0};
  mutable double prof_kv_per_pos_{0};
  void ProfMark(int layer, int mark) const;
  void ProfEmbed(int which) const;
  void ProfHead(int which) const;
  void ProfAccumulate(std::uint32_t pos) const;
  void ProfEnsureBytes() const;
  /// Wide-batch FP4 dense projection on the superroc_fp4 W8A8 WMMA route
  /// (fallback: the float SmallGemm leg).
  bool Fp4DensePrefill(const DeviceTensor& w, const float* x, float* out,
                       std::uint32_t n_tokens, std::string* error_msg) const;
  /// Wide-batch FP4 dense projection on the F16 WMMA kernel. Falls
  /// back to Fp4DensePrefill where the F16 route cannot run or loses.
  bool Fp4DenseF16Prefill(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t n_tokens, std::string* error_msg) const;
  /// Dense projection in ROCmFP5 blocks: the vector kernel for replies, the
  /// matrix kernel on halves for prompts.
  bool Fp5Dense(const DeviceTensor& w, const float* x, float* out,
                std::uint32_t n_tokens, std::string* error_msg) const;
  /// Wide-batch FP4 routed experts: device grouping + grouped GEMM + the
  /// deterministic slot gather, then the usual MoE epilogue.
  bool Fp4MoePrefill(const DeviceLayer& l, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg) const;
  /// Ensures `moe_ones_` holds at least `n` ones.
  bool Fp4Ones(std::uint32_t n, std::string* error_msg) const;
  /// Drains stream_, runs `body` (which launches on the NULL stream), then
  /// makes stream_ wait for it. The superroc_fp4 grouped/WMMA entry points have
  /// no stream parameter; this keeps them ordered with the executor's work
  /// without a device-wide sync.
  bool Fp4NullStream(const std::function<bool()>& body,
                     std::string* error_msg) const;
  [[nodiscard]] Scratch RowScratch(const Scratch& base,
                                   std::uint32_t offset) const;
  void UseScratch(const Scratch& scratch) const;
  bool DenseBatch(const DeviceTensor& w, const float* x, float* out,
                  std::uint32_t rows, std::string* error_msg) const;
  bool GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                       const float* x, float* out, std::uint32_t rows,
                       std::string* error) const;
  bool QuantizeBatch(const float* x, std::uint32_t rows, std::uint32_t cols,
                     std::string* error) const;
  /// Nine to 64 rows against one weight (up * silu(gate) with a gate) in one
  /// launch (SUPERROC_FN_BATCH_ONCE). *done stays false for other shapes.
  bool DenseOnce(const DeviceTensor& w, const DeviceTensor* gate,
                 const float* x, float* out, std::uint32_t rows, bool* done,
                 std::string* error) const;
  /// Whether one expert plan can serve more than eight rows of this layer.
  [[nodiscard]] bool PlansExperts(const DeviceLayer& l) const;
  /// Quantized rows for DenseOnce in x_q8t, valid until its next use: Q8_1
  /// blocks, or the FP4 kernels' bytes and scales.
  bool QuantizeRows(const float* x, std::uint32_t rows, std::uint32_t cols,
                    std::string* error) const;
  bool QuantizeOnce(const float* x, std::uint32_t rows, std::uint32_t cols,
                    const std::int8_t** xq, const float** xd,
                    std::string* error) const;
  bool AllocateBatch(std::string* error_msg) const;
  /// One request's attention input in a batched pass. A null state marks a
  /// request that has none.
  struct BatchAttentionRequest {
    const Session::AttentionState* state{nullptr};
    std::uint32_t max_context{0};
    std::uint32_t first{0}, rows{0};
    std::uint32_t position{0};
    std::uint32_t blocks{0}, pool{0};
    bool sparse{false};
  };
  struct BatchAttentionShape {
    std::uint32_t rows{0};
    std::uint32_t live_blocks{0};
    std::uint32_t pool_blocks{0};
  };
  /// Fills one layer's descriptors at `slot` of the host table and the sizes
  /// its launches need. False when a request needs the one-request path.
  bool PlanBatchAttention(std::uint32_t slot,
                          std::span<const BatchAttentionRequest> requests,
                          BatchAttentionShape* shape) const;
  /// Table slots [first, first + count) from host to device memory, and the
  /// batch-sized selection and attention scratch.
  bool UploadBatchAttention(std::uint32_t first, std::uint32_t count,
                            std::string* error) const;
  /// False when the memory is not there: the pass then runs the attention of
  /// each request by itself.
  bool AllocateBatchAttention() const;
  /// Device bytes AllocateBatchAttention still has to take.
  [[nodiscard]] std::size_t BatchAttentionBytes() const;
  /// Attention of one layer for the packed rows of every active request, from
  /// the ready projections in s_ to the gated context rows in s_.ctx.
  bool RunBatchAttention(const DeviceLayer& l, std::uint32_t slot,
                         const BatchAttentionShape& shape, std::uint32_t count,
                         std::uint32_t active, std::string* error) const;
  /// Zero context rows for the requests whose bit of `active` is clear.
  template<class Items>
  bool ClearInactiveContext(const Items& items,
                            std::span<const std::uint32_t> offsets,
                            std::uint32_t active, std::string* error) const;
  /// Shared transient storage, grown only for penalty-aware verification.
  mutable sampling::TokenPenalty* verification_penalties_{nullptr};
  mutable std::size_t verification_penalty_capacity_{0};
  /// Allocated only when concurrent decoding is first requested.
  mutable float* batch_logits_{nullptr};
  // Indexed by the completed block, with the tap count
  // as a sentinel. These addresses and indices stay fixed across graph replay.
  mutable std::vector<std::uint32_t> dflash_slots_;
  mutable std::uint32_t dflash_taps_{0};
  mutable bool dflash_capture_{false};
  mutable bool dflash_mixed_{false};
  mutable float* dflash_features_{nullptr};
  mutable std::uint32_t dflash_rows_{0};
  // Batch taps have a separate lifetime from single-row graph replay.
  // Only valid chain starts carry lengths, to guard against spanning peers.
  mutable float* batch_dflash_{nullptr};
  mutable const float* selected_dflash_{nullptr};
  mutable std::array<std::uint8_t, 64> batch_dflash_lengths_{};
  mutable bool batch_dflash_valid_{false};
  mutable Session::Control* batch_controls_{nullptr};
  // Host predictions become visible only after the completed target pass.
  // A nonzero length marks an exact packed chain start, never a peer suffix.
  mutable ArgmaxCandidate* batch_verify_host_{nullptr};
  mutable bool batch_verify_penalized_{false};
  mutable std::array<std::uint8_t, 64> batch_verify_lengths_{};
  mutable MtpCandidateLogits* batch_candidates_host_{nullptr};
  // Mapped descriptors, one slice per layer: GPU reads cannot race the host
  // preparing the next layer. ForwardBatch drains before reusing this table.
  mutable GdnBatchItem* batch_gdn_host_{nullptr};
  mutable GdnBatchItem* batch_gdn_{nullptr};
  // Batched attention: eight descriptors per trunk layer and eight for the
  // draft block, and scratch for the rows of eight requests.
  mutable AttentionBatchItem* batch_attention_host_{nullptr};
  mutable AttentionBatchItem* batch_attention_{nullptr};
  mutable float* batch_attention_partials_{nullptr};
  mutable std::uint32_t* batch_attention_lists_{nullptr};
  mutable std::uint32_t* batch_attention_counts_{nullptr};
  mutable std::uint32_t batch_rows_{0};
  mutable const float* selected_logits_{nullptr};
  [[nodiscard]] const float* VerificationLogits() const {
    return selected_logits_ != nullptr ? selected_logits_ : s_.logits;
  }
  std::uint32_t mask_words_{0};
  /// Bounded score scratch, shared by sequential selector chunks.
  std::size_t select_score_floats_{0};
  /// SUPERROC_FN_SELECT_BOUND scratch, allocated when a session first runs
  /// the prefilter: four rows of lower-bound histograms (kept zero between
  /// selections), thresholds, candidate counts, F16 upper bounds and
  /// candidate lists, rows of mask_words_ * 32 blocks.
  mutable std::uint32_t* bound_hist_{nullptr};
  mutable float* bound_tau_{nullptr};
  /// Candidates per row, kept zero.
  mutable std::uint32_t* bound_counts_{nullptr};
  /// 4 rows of int8 query copies (packed).
  mutable int* bound_q8_{nullptr};
  /// 4 rows x 4 heads {scale, |q|, |q-q8|}.
  mutable float* bound_qmeta_{nullptr};
  mutable __half* bound_upper_{nullptr};  ///< 4 rows of F16 upper bounds
  mutable uint2* bound_list_{nullptr};    ///< 4 rows of (score bits, block)
  /// Switches the session's depth-gated paths on or off from its stored
  /// context (kDepthGateTokens), dropping its graphs when that changes, and
  /// rebuilds stale int8 block copies (before any capture or replay).
  bool UpdateDepthGate(Session& session, std::string* error_msg) const;
  /// Allocates the session's int8 block copies and the shared prefilter
  /// scratch; false when the device has no room for them.
  bool AllocateSelectBound(Session& session) const;
  /// A prefilter allocation failed once: the default selector stays on.
  mutable bool bound_unavailable_{false};
  /// SUPERROC_FN_MTP_REUSE_SELECT: the drafting session's selection row
  /// (Session::mtp_mask_), whether the current Attention call is the
  /// drafter's, and whether it reuses that row.
  mutable std::uint32_t* mtp_mask_{nullptr};
  mutable bool mtp_attention_{false};
  mutable bool mtp_reuse_now_{false};
  /// Draft-head hidden norm groups (hc_count per stream, or 1 pooled) and
  /// whether a drafter pass ending at `end` attends sparsely: the single and
  /// batched drafter paths share both choices.
  [[nodiscard]] std::uint32_t MtpHnormGroups() const;
  [[nodiscard]] bool MtpSparse(std::uint32_t end) const;
  /// Whether a drafter pass of `session` with these rows reuses its kept
  /// selection row, and whether it writes that row.
  [[nodiscard]] bool MtpReuseNow(const Session& session,
                                 std::int32_t hidden_row, std::uint32_t n,
                                 bool sparse) const;
  [[nodiscard]] bool MtpWritesMask(const Session& session, bool sparse,
                                   bool cache_only) const;
  std::vector<void*> allocations_;
  /// Coherent pinned storage, read directly by the GPU through s_.ple_emb.
  /// Reused only after the preceding forward has drained its stream.
  mutable hip::HostAllocations host_allocations_;
  float* host_emb_{nullptr};
  mutable std::vector<std::uint32_t> host_rows_;
  mutable std::vector<NgramGatherOwner> ngram_owners_;
  mutable bool ple_pending_{false};
  /// The rows a prefill chunk reads are a pure function of its tokens and
  /// the n-gram history before them, so prefetched rows are claimed only by
  /// a batch with that history whose tokens extend, or are extended by, the
  /// prefetched ones, whichever session it belongs to. A claim copies them
  /// into host_emb_, whose stable address is retained by captured graphs.
  struct PlePrefetch {
    bool pending{false};  ///< read in flight
    bool ready{false};    ///< rows complete in `rows`
    /// Leading batch tokens whose rows WaitPle collects from `rows`.
    std::size_t claimed{0};
    /// The batch extends past `tokens`; the table reads its remaining rows.
    bool tail{false};
    NgramHistory before;
    NgramHistory after;
    std::vector<std::int32_t> tokens;
    std::vector<float> rows;
  };
  mutable PlePrefetch prefetch_;
  mutable std::span<const std::int32_t> prefetch_next_;
  // Pinned host staging the launched (or captured) work reads and writes.
  Session::Control* control_host_{nullptr};
  std::int32_t* tokens_host_{nullptr};
  std::uint32_t* counts_host_{nullptr};
  std::int32_t* tiles_host_{nullptr};         ///< routed tile map staging
  mutable std::uint32_t routed_max_rows_{0};  ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};   ///< routed_tile_rows_ tiles
  mutable std::uint32_t routed_64_tiles_{0};  ///< wide batches' down tiles
  mutable std::uint32_t routed_pair_offset_{0};
  mutable std::uint32_t routed_pair_tiles_{0};
  /// K-quant down experts of a wide batch: experts of up to 64 rows on
  /// the register-weight kernel (one 64-token tile each), the others on
  /// 128-token tiles (SUPERROC_FN_KQ_DOWN_REG).
  mutable std::uint32_t routed_kqd_light_offset_{0};
  mutable std::uint32_t routed_kqd_light_tiles_{0};
  mutable std::uint32_t routed_kqd_heavy_offset_{0};
  mutable std::uint32_t routed_kqd_heavy_tiles_{0};
  bool pitched_half_{false};  ///< See HalfPitch.
  mutable bool routed_kqd_split_{false};
  /// The gate/up pair of such a layer: tiles of more than 64 rows, then the
  /// last tile of every bucket that ends in 1..64 rows, on 64-token tiles.
  mutable std::uint32_t routed_kqp_wide_offset_{0};
  mutable std::uint32_t routed_kqp_wide_tiles_{0};
  mutable std::uint32_t routed_kqp_tail_offset_{0};
  mutable std::uint32_t routed_kqp_tail_tiles_{0};
  /// Block lists of a wide FP4 layer, full and short tiles interleaved.
  mutable bool routed_mixed_{false};
  mutable std::uint32_t routed_pair_blocks_{0};
  mutable std::uint32_t routed_pair_tail_{0};
  mutable std::uint32_t mapped_pair_rows_{128};
  mutable std::uint32_t routed_down_blocks_{0};
  mutable std::uint32_t down_wide81_{0}, gate_wide81_{0};
  mutable std::uint32_t gate_small98_{0}, down_small98_{0};
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
  mutable RoutePlan route_plan_{};
  mutable RoutePlan route_plan_low_{};
  mutable RoutePlan route_plan_high_{};
  std::uint32_t tiles_cap_{0};
  mutable std::vector<std::uint32_t> counts_level_;
  float* logits_host_{nullptr};
  std::int32_t* mtp_token_host_{nullptr};
  MtpCandidateLogits* mtp_candidates_host_{nullptr};
  mutable std::vector<std::int32_t> iq4xs_ids_host_;
  mutable std::vector<std::int32_t> iq4xs_tiles_host_;
  mutable std::vector<std::int32_t> iq4xs_bounds_host_;
  mutable std::vector<std::int32_t> iq4xs_rows_in_host_;
  mutable std::vector<std::int32_t> iq4xs_rows_out_host_;
  bool needs_host_step_{false};
  mutable std::uint32_t iq4xs_slots_cap_{0};
  mutable std::uint32_t iq4xs_map_tiles_{0};     ///< tiles in the row map
  mutable std::uint32_t iq4xs_map_max_rows_{0};  ///< largest expert in it
  /// The model geometry allows the wide mixer route (see Combine).
  bool wide_mixer_{false};
  /// The mixer down projections are FP4 FAST beside Q8_0 up projections:
  /// decode reads them with the dedicated kernel over the staged Q8_1 rows.
  bool fp4_hc_down_vec_{false};
  /// Set by Moe when its epilogue is left for the combine that follows.
  mutable bool moe_pending_{false};
  mutable bool moe_striped_{false};
  /// Set by the decode FP4 MoeExperts when its epilogue is left for the
  /// combine that follows (SUPERROC_FN_FUSE_MOE_COMBINE).
  mutable bool moe_fuse_pending_{false};
  /// Set by the decode MoeExperts when its eight-slot epilogue is left
  /// for the combine that follows (SUPERROC_Q4_FUSE_DECODE).
  mutable bool moe8_fuse_pending_{false};
  /// Whether the caller behind MoeExperts runs Combine next (the batched
  /// route runs CombineBatch instead, so it clears this around its calls).
  mutable bool moe_fuse_allowed_{true};
  /// Set before an attention-side combine whose FFN combine fuses the MoE
  /// epilogue: that combine may then leave its residual update to the next
  /// one (res_deferred_), which reads s_.block_out and s_.hc_defer_w.
  mutable bool defer_residual_{false};
  mutable bool res_deferred_{false};
  /// The BF16 residual of one wide prompt pass (SUPERROC_FN_PF_RES_BF16):
  /// on while ForwardBody runs one, with the F32 rows it mirrors (from
  /// res16_base_, res16_rows_ rows). `res16_live_` says s_.res16 holds the
  /// current residual and the F32 rows are stale.
  mutable bool res16_on_{false};
  mutable bool res16_live_{false};
  mutable float* res16_base_{nullptr};
  mutable std::uint32_t res16_rows_{0};
  /// The last fast combine skipped F16 norm rows and wrote s_.inv_rms for
  /// the fused mixer that follows. `block` is set when that update was
  /// deferred.
  mutable bool inv_rms_ready_{false};
  // Whether this layer's two combines can read F16 rows, and which of
  // block_out and shexp_out hold them now.
  mutable bool half_rows_ok_{false};
  mutable bool half_block_{false};
  mutable bool half_shexp_{false};
  mutable bool inv_rms_half_{false};
  mutable float* inv_rms_ptr_{nullptr};
  mutable const void* inv_rms_res_{nullptr};
  mutable const float* inv_rms_gamma_{nullptr};
  mutable const float* inv_rms_block_{nullptr};
  mutable const float* inv_rms_w_{nullptr};
  /// Set by GatedDense when s_.shexp_half holds the SwiGLU rows its F16
  /// down projection reads.
  mutable bool shexp_half_ready_{false};
  mutable const float* fp4_x_ready_{nullptr};
  // The gates of the linear-attention layers, when the NPU computes them.
  std::unique_ptr<GateNpu> gate_npu_;
  // What s_.x_q8t / s_.x_half currently hold (input pointer, rows, cols,
  // and the half type), so a projection over the same rows skips its
  // activation pass. Cleared whenever the source buffer is rewritten.
  mutable const float* q8t_src_{nullptr};
  mutable std::uint32_t q8t_rows_{0};
  mutable std::size_t q8t_cols_{0};
  mutable const float* half_src_{nullptr};
  mutable std::uint32_t half_rows_{0};
  mutable std::size_t half_cols_{0};
  mutable std::uint32_t half_pitch_{0};
  /// Rows a mixer left in s_.x_half alone: their F32 buffer holds old values.
  mutable const float* half_alone_{nullptr};
  mutable std::uint32_t norm_pitch_ = 0;  // xn_half of the last combine
  mutable bool half_bf16_{false};
  /// Set by a combine that wrote s_.xn_half / s_.xn_q8t instead of s_.xn.
  mutable bool xn_half_{false};
  // Only the immediately following HC down may consume pack63.
  mutable const DeviceMixer* packed63_{nullptr};
  mutable std::uint32_t packed_rows63_{0};
  /// Partial sums per inject logit the last HcMix left in s_.inject.
  mutable std::uint32_t inject_parts_{1};
  /// Inject weights whose partials the last combine already wrote to
  /// s_.inject, so the following HcMix skips its inject pass.
  mutable const float* inject_fused_{nullptr};
  mutable unsigned q8_slot_{0};
  /// Producer-written Q8_1 rows (see ReadyQ8): source, rows and width.
  struct ReadyRows {
    const float* src{nullptr};
    const void* data{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
  };
  mutable ReadyRows xn_q8_ready_;
  mutable ReadyRows mixed_q8_ready_;
  /// The mix rows s_.mixed_fp4_q/d currently quantize (source and rows),
  /// or null. Width is always the hidden size.
  mutable const float* mixed_fp4_src_{nullptr};
  mutable std::uint32_t mixed_fp4_n_{0};
  /// The shared-expert SwiGLU rows s_.shexp_fp4_q/d currently quantize
  /// (source and rows), or null (SUPERROC_FN_Q8FOLD).
  mutable const float* shexp_fp4_src_{nullptr};
  mutable std::uint32_t shexp_fp4_n_{0};
  /// The 4-bit prefill route state; null unless a route file was given.
  std::unique_ptr<Int4State> int4_;
};

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
