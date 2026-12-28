#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/host_memory.hpp"
#include "src/core/sampling.hpp"
#include "src/core/session_mode.hpp"
#include "src/core/speculative/spec_controller.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen/vision/encoder.hpp"
#include "src/models/qwen/vision/prompt.hpp"
#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/draft_switch.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/mtp_defaults.hpp"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include "src/models/qwen38_flash_next/mtp_speed.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/prefix_price.hpp"
#include "src/models/qwen38_flash_next/prompt_lookup.hpp"
#include "src/models/qwen38_flash_next/timed_router.hpp"
#include "src/models/qwen38_flash_next/tool_route.hpp"

namespace superroc::hip {
class QwenDFlashGpuModel;
}

namespace superroc::core {
class GgufReader;
}

namespace superroc::models::qwen38_flash_next {

struct ModelWeights;
struct MtpWeights;
struct MtpCandidateLogits;
class ContinuationAdapter;
class ContinuationHooks;
/// DFlash2 drafter bridge (dflash_bridge.hpp, included by engine.cpp only).
/// One instance per speculative Session when SUPERROC_FN_DFLASH_MODEL is set;
/// it owns all DFlash state. Sessions only track its target position.
class DFlashBridge;

/// Page-locked host floats: the device copies a frontier logit row straight
/// into them without a staging copy or a wait.
struct PinnedFloatAllocator {
  using value_type = float;
  template<class U>
  struct rebind {
    using other = PinnedFloatAllocator;
  };
  PinnedFloatAllocator() = default;
  [[nodiscard]] float* allocate(std::size_t n);
  void deallocate(float* p, std::size_t n) noexcept;
  friend bool operator==(const PinnedFloatAllocator&,
                         const PinnedFloatAllocator&) noexcept {
    return true;
  }
};
namespace rocm {
class DeviceModel;
class Executor;
class Session;
class SnapshotState;
struct PrefillCheckpoint;
}  // namespace rocm

struct ModelOptions {
  std::uint32_t max_context = 4096;
  /// Optional MTP draft sidecar (`mtp-...-shared-*.gguf`). Empty leaves
  /// speculative decoding off.
  std::string mtp_model_path;
  /// Maximum proposals per cycle; acceptance history selects the length.
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  std::string vision_model_path;
  /// Fixed serving capacity used by the calibrated MTP cost model. Keeping
  /// it independent of scheduler timing preserves seeded request replay.
  std::uint32_t decode_concurrency = 1;
  /// Logit rows one prompt pass may return (Session::PrefillLogits); 0 keeps
  /// the serving default. Qualification tools only (qfn_ppl prefill mode).
  std::uint32_t max_logit_rows = 0;
};

class Session;
class SessionSnapshot;

/// SuperROC-owned API over the ROCm runtime: one resident model, any number of
/// sessions with shared projection batches and independent context state.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t PrefillCapacity() const noexcept;
  [[nodiscard]] std::uint32_t PrefillThroughCapacity() const noexcept;
  /// Keeps the n-gram table in host memory or reads it per prompt
  /// (SUPERROC_FN_PLE_RESIDENT, see engine.cpp).
  [[nodiscard]] bool PlaceNgramTable(std::string* error_msg);
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] bool HasMtp() const noexcept;
  /// SUPERROC_FN_DFLASH_MODEL named a DFlash2 sidecar and Load set the
  /// executor taps. Speculative sessions then require a bridge (CreateSession
  /// fails without one); unset keeps ordinary MTP-only runs unchanged.
  [[nodiscard]] bool HasDFlash() const noexcept;
  /// Tokens that a loaded drafter may propose in one round at most. Copies
  /// from the prompt can be longer.
  [[nodiscard]] std::uint32_t LongestDraft() const noexcept;
  [[nodiscard]] std::uint32_t DecodeConcurrency() const noexcept {
    return options_.decode_concurrency;
  }
  /// Passes that ended in the two-stage output head so far; empty when this
  /// model runs without that head.
  [[nodiscard]] std::optional<std::uint64_t> SplitHeadPasses() const noexcept;
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const core::GgufReader& reader() const noexcept {
    return *reader_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Worst-case private device state, including the configured rollback cap.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t context) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  [[nodiscard]] const std::shared_ptr<qwen::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::shared_ptr<core::GgufReader> mtp_reader_;
  /// After reader_, whose descriptors it uses.
  std::unique_ptr<core::GuestFilePages> file_pages_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<MtpWeights> mtp_weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<NgramTable> ngram_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  std::shared_ptr<qwen::vision::Encoder> vision_;
  MtpBatchController batch_policy_;
  /// MTP drafts may use the small head (draft_vocab.hpp).
  bool draft_subset_{false};
  /// SUPERROC_FN_COPY_VERIFY_ROWS row cap; zero when the switch is unset.
  std::uint32_t copy_verify_rows_{0};
  /// SUPERROC_FN_COPY_VERIFY_ADAPT: let each session grow its copy width.
  bool copy_verify_adapt_{false};
  /// Select greedy copy length by the estimated cost per accepted token.
  bool copy_cost_{false};
  /// SUPERROC_FN_COPY_TRACE: one stderr summary line per request at its end.
  bool copy_trace_{false};
  /// Special tokens at the start of every session's draft table.
  std::uint32_t draft_specials_{0};
  /// SUPERROC_FN_DFLASH_MODEL: DFlash2 sidecar path; empty disables the
  /// hybrid. `dflash_layers_` holds the probe bridge's tap layers, already
  /// installed on the executor; every session bridge must report the same.
  std::string dflash_model_path_;
  std::shared_ptr<const ::superroc::hip::QwenDFlashGpuModel> dflash_weights_;
  unsigned dflash_peers_{1};
  bool dflash_coalesce_{false};
  bool dflash_inject_{false};
  bool dflash_protect_{false};
  std::vector<std::uint32_t> dflash_layers_;
  /// SUPERROC_FN_DFLASH_TIMED=1: choose MTP vs DFlash2 per request by timed
  /// DecodeStep cycles (timed_router.hpp). Only set with the hybrid above;
  /// unset keeps the emitted-per-round trial policy byte-for-byte.
  bool dflash_timed_{false};
  bool keep_file_cached_{false};  ///< SUPERROC_LOAD_CACHE
  /// SUPERROC_FN_DFLASH_SWITCH=1: either drafter can propose any round, by
  /// measured time per token (draft_switch.hpp).
  bool dflash_switch_{false};
  unsigned prefix_price_{};
  unsigned q4_dfa70_{};
  unsigned price75_{};
  unsigned speed99_{};
  unsigned bias84_{};
  unsigned mtp_reference_{};
  /// Prefix and special tokens: always in the small head.
  [[nodiscard]] bool InDraftSubset(std::int32_t token) const;

  friend class Session;
  friend class ContinuationAdapter;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep
/// runs a draft-verify cycle. The logits of the last token are kept.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: keeps the longest common
  /// prefix with the current tokens, reprocesses the rest. `next` may name
  /// the tokens the following Sync will append, so their n-gram rows can be
  /// read during this one; it never changes the result.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr,
                          std::span<const std::int32_t> next = {});
  struct PrefillRequest {
    Session* session;
    std::span<const std::int32_t> prompt;
    const std::function<void()>* logits_ready = nullptr;
  };
  /// Independent, cold text prompts. False with an empty error permits a
  /// scalar retry. A dispatch error invalidates the entire submitted group.
  /// On success a cancelled peer is invalid and must be discarded.
  [[nodiscard]] static bool SyncBatch(std::span<const PrefillRequest> requests,
                                      std::string* error_msg);

  /// Prefills through a stable text boundary in the same forward, returning
  /// a checkpoint of that boundary while the live session reaches prompt.
  [[nodiscard]] bool SyncThrough(std::span<const std::int32_t> prompt,
                                 std::uint32_t boundary,
                                 std::unique_ptr<SessionSnapshot>* checkpoint,
                                 std::string* error_msg = nullptr,
                                 double* capture_ms = nullptr);
  /// Prefills through a stable text boundary S while freezing the earlier
  /// boundary P in the same pass (dual in-pass capture;
  /// P takes the widened kPairTailRows tail). Returns both checkpoints:
  /// checkpoint_first is P, checkpoint is S. P must extend the frontier and
  /// precede S by at least one row; the pair is refused when either boundary
  /// cannot be captured in-pass and the whole sync fails.
  [[nodiscard]] bool SyncThroughPair(
      std::span<const std::int32_t> prompt, std::uint32_t boundary_first,
      std::uint32_t boundary,
      std::unique_ptr<SessionSnapshot>* checkpoint_first,
      std::unique_ptr<SessionSnapshot>* checkpoint,
      std::string* error_msg = nullptr, double* capture_ms = nullptr);
  /// Freezes `boundary` (P) inside its pass while the pass continues to the
  /// prompt end: the pair path with only P. The executor freezes a view
  /// beside every earlier view, so this pass also makes a scratch view at
  /// its end that is dropped before it is published. Refused when P equals
  /// its pass end (a pass end is today's split capture, not an in-pass view);
  /// the whole sync fails on refusal.
  [[nodiscard]] bool SyncThroughBoundary(
      std::span<const std::int32_t> prompt, std::uint32_t boundary,
      std::unique_ptr<SessionSnapshot>* checkpoint,
      std::string* error_msg = nullptr, double* capture_ms = nullptr);
  /// Qualification tools only: appends `tokens` (at most one prompt pass)
  /// with the prompt arithmetic and copies the logits of its last `n_logits`
  /// tokens into `logits` (n_logits rows of the vocabulary). Needs
  /// ModelOptions::max_logit_rows >= n_logits and no MTP sidecar.
  [[nodiscard]] bool PrefillLogits(std::span<const std::int32_t> tokens,
                                   std::uint32_t n_logits,
                                   std::span<float> logits,
                                   std::string* error_msg = nullptr);
  /// Appends `token`. With `slack` (SamplerState::PartialLogitSlack of the
  /// sampler that takes the next token) the step may end in the two-stage head.
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr,
                              std::optional<float> slack = {});
  /// Draws the token after the last one, as `sampler.Sample(Logits())` does.
  /// False when the session or the device has no logits.
  [[nodiscard]] bool SampleNext(sampling::SamplerState& sampler,
                                std::int32_t* token) {
    return valid_ && SampleFrontier(sampler, token);
  }
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    /// Target-model logprobs parallel to `tokens`, filled only when the
    /// request armed logprobs; empty otherwise.
    std::vector<sampling::CapturedTokenLogprobs> logprobs;
    bool stop{false};
  };
  /// Evaluates `token`, which `sampler` has accepted, in one pass with the
  /// text its grammar fixes after it. `result` holds the tokens confirmed
  /// after `token`, at most `max_tokens`: each is what `sampler` draws from its
  /// own row, as if it had been decoded alone. A different draw stays pending
  /// in `sampler`. For sessions without a drafter; Evaluate, which takes
  /// `slack`, when there is nothing to confirm.
  [[nodiscard]] bool EvaluateThroughGrammar(std::int32_t token,
                                            std::size_t max_tokens,
                                            sampling::SamplerState& sampler,
                                            DecodeResult* result,
                                            std::string* error_msg = nullptr,
                                            std::optional<float> slack = {});
  /// Greedy decoding verifies deterministic drafts. Sampled decoding draws
  /// compact MTP proposals and uses target/draft rejection with a residual
  /// correction. Prompt lookup appends copied tokens to the chain as
  /// point-mass proposals. History contains only committed tokens; stochastic
  /// RNG consumption includes proposal and verification draws. A
  /// one-token budget or a model without MTP uses ordinary decoding.
  /// Benchmarks may continue past EOS by setting stop_at_eos to false.
  /// A greedy step prices its drafts as one of `occupancy` decoding requests,
  /// as DecodeBatch does for an unplanned cohort of that width.
  /// `ends_request` says that `max_tokens` is all that is left of the
  /// request. A drafted step that emits that many tokens then leaves the last
  /// one out of the session, as a reply decoded one token at a time does, and
  /// the next Sync finds the same stored prefix either way.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true,
                                std::uint32_t occupancy = 1,
                                bool ends_request = false);
  struct BatchOutcome {
    bool completed{false};
    std::string error{};
  };
  struct DecodeRequest {
    Session* session;
    std::size_t max_tokens;
    sampling::SamplerState* sampler;
    DecodeResult* result;
    bool stop_at_eos{true};
    BatchOutcome* outcome{nullptr};
    /// See DecodeStep.
    bool ends_request{false};
  };
  /// A false return may include completed peers. Inspect each outcome; only
  /// sessions whose persistent state was partly mutated become invalid.
  [[nodiscard]] static bool DecodeBatch(std::span<const DecodeRequest> requests,
                                        std::string* error_msg = nullptr);
  struct AdvanceRequest {
    Session* session;
    std::int32_t token;
    BatchOutcome* outcome{nullptr};
  };
  [[nodiscard]] static bool EvaluateBatch(
      std::span<const AdvanceRequest> requests,
      std::string* error_msg = nullptr);
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  /// Runs inside the next Sync when its final logits are readable, before the
  /// draft catch-up and any checkpoint of that step. Logits() is valid during
  /// the call; the session must not be used otherwise.
  void SetLogitsHook(const std::function<void()>* hook) noexcept {
    logits_hook_ = hook;
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  /// Cancellation is checked at model, layer and snapshot-copy boundaries.
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  void SetPreferMtp(bool worker, std::size_t budget);
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt);
  /// A new request reusing cached context starts its own acceptance history.
  void ResetDraftPolicy();

  struct SpeculativeStats {
    std::uint64_t cycles{0};
    std::uint64_t drafted{0};
    std::uint64_t accepted{0};
    /// Cycles whose draft scored the small head (draft_vocab.hpp).
    std::uint64_t small_head_cycles{0};
    /// Of drafted/accepted: proposals copied by prompt lookup.
    std::uint64_t lookup{0};
    std::uint64_t lookup_accepted{0};
    /// Of cycles/drafted/accepted: cycles drafted by DFlash2. DFlash cycles
    /// never count as MTP or lookup for policy purposes (see FinishDecode).
    std::uint64_t dflash_cycles{0};
    std::uint64_t dflash_drafted{0};
    std::uint64_t dflash_accepted{0};
    /// Of drafted/accepted: text fixed by a schema or a tool grammar.
    std::uint64_t grammar{0};
    std::uint64_t grammar_accepted{0};
  };
  [[nodiscard]] const SpeculativeStats& Statistics() const noexcept {
    return stats_;
  }
  /// PLE rows gathered by this execution slot since creation; zero without
  /// a PLE table.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept;

  /// Grid in-pass checkpoints of one prompt pass (SUPERROC_CACHE_INPASS_GRID;
  /// the executor's limits): how many rows it may freeze, the tile a row must
  /// end on counted from the pass start, and the narrowest such pass.
  static constexpr std::uint32_t kMaxGridViews = 4;
  static constexpr std::uint32_t kGridViewRows = 128;
  static constexpr std::uint32_t kMinGridPassRows = 1024;

  /// Compatibility version; bump on payload or inference arithmetic changes.
  static constexpr std::uint32_t kSnapshotPayloadVersion = 18;
  /// Bytes a snapshot of the current context occupies.
  [[nodiscard]] std::uint64_t SnapshotBytes() const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      std::uint32_t position) const;
  /// Captures the whole context and speculative length controller. Mutable
  /// state is copied immediately; append-only cache rows borrow this session
  /// until a rewind, reset, destruction, fork or byte reader needs them.
  enum class SnapshotMode { kBorrowed, kMaterialized };
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr,
      SnapshotMode mode = SnapshotMode::kBorrowed) const;
  [[nodiscard]] bool OwnsSnapshot(
      const SessionSnapshot& snapshot) const noexcept;
  /// Replaces this session's context with a snapshot of the same model.
  /// Image snapshots require matching consumed images via ConfigureVision;
  /// the attached prompt may append future images. Pixels are not serialized.
  /// Text snapshots clear images; reattach the request after restoring.
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                                     std::string* error_msg = nullptr);

private:
  friend class Model;
  friend class ContinuationAdapter;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);
  void ResetImpl(bool reuse_mtp);

  using PrefillCapture = std::function<void(const rocm::PrefillCheckpoint&)>;
  /// Dual in-pass capture: invoked once per frozen view
  /// in ascending boundary order, with that view's boundary.
  using PrefillCapturePair =
      std::function<void(const rocm::PrefillCheckpoint&, std::uint32_t)>;
  bool SyncThroughComponents(std::span<const std::int32_t>, std::uint32_t,
                             const PrefillCapture&, std::string*);
  /// Component view of SyncThroughBoundary: the consumer runs once for the
  /// P view, synchronously while it is readable.
  bool SyncThroughComponentsBoundary(std::span<const std::int32_t>,
                                     std::uint32_t boundary,
                                     const PrefillCapturePair&, std::string*);
  bool SyncThroughComponentsPair(std::span<const std::int32_t>,
                                 std::uint32_t boundary_first,
                                 std::uint32_t boundary,
                                 const PrefillCapturePair&, std::string*);
  /// Grid in-pass capture: one pass also freezes up to
  /// rocm::kMaxGridViews earlier `grid` rows, ascending and anywhere inside
  /// it. `boundary_first` (P) and `boundary` (S) keep the pair's rules; zero
  /// leaves either out. The consumer runs once per view, ascending. `next`
  /// names the tokens of the following pass, as in Sync.
  bool SyncThroughComponentsGrid(std::span<const std::int32_t>,
                                 std::span<const std::uint32_t> grid,
                                 std::uint32_t boundary_first,
                                 std::uint32_t boundary,
                                 const PrefillCapturePair&,
                                 std::span<const std::int32_t> next,
                                 std::string*);

  bool Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
            bool prefill = false, std::uint32_t boundary = 0,
            std::unique_ptr<SessionSnapshot>* checkpoint = nullptr,
            double* capture_ms = nullptr,
            std::span<const std::int32_t> after = {},
            const PrefillCapture& capture = {}, std::uint32_t boundary2 = 0,
            const PrefillCapturePair& capture_pair = {},
            std::unique_ptr<SessionSnapshot>* checkpoint2 = nullptr,
            std::span<const std::uint32_t> grid = {});
  bool SyncImpl(std::span<const std::int32_t> prompt, std::string* error_msg,
                std::uint32_t boundary,
                std::unique_ptr<SessionSnapshot>* checkpoint,
                double* capture_ms = nullptr,
                std::span<const std::int32_t> next = {},
                const PrefillCapture& capture = {}, std::uint32_t boundary2 = 0,
                const PrefillCapturePair& capture_pair = {},
                std::unique_ptr<SessionSnapshot>* checkpoint2 = nullptr,
                std::span<const std::uint32_t> grid = {});
  std::unique_ptr<SessionSnapshot> SaveSnapshotImpl(
      const rocm::Session& state, std::span<const std::int32_t> tokens,
      std::span<const float> logits, std::uint32_t hidden_rows,
      std::string* error_msg, SnapshotMode mode) const;
  bool RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                           const rocm::SnapshotState* deferred,
                           std::string* error_msg);
  /// Trunk rows the draft block may still read: [hidden_base_, size).
  [[nodiscard]] std::uint32_t KeptHiddenRows() const noexcept;
  /// `best`: a proposal also names the drafter's best token. A sampled one is
  /// drawn from `candidates` and can do without.
  bool DraftCatchUp(std::int32_t next_token, bool propose,
                    std::string* error_msg,
                    MtpCandidateLogits* candidates = nullptr,
                    bool draft_subset = false, bool gate_only = false,
                    bool kv_only = false, unsigned mode64 = 0,
                    bool best = true);
  bool DraftReplay(std::int32_t next_token, std::vector<std::int32_t>* replay,
                   std::int32_t* hidden_row, std::string* error_msg) const;
  static bool DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                bool cache_only = false);
  template<class Request>
  static bool RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg);
  static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg);
  static bool EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg);
  struct PendingDecode;
  bool PrepareDecode(const DecodeRequest& request, PendingDecode* pending,
                     std::string* error_msg, bool defer_head = false,
                     std::optional<std::uint32_t> batch_drafts = {},
                     std::uint32_t occupancy = 1);
  static void AppendDraft(PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  bool AppendLookup(PendingDecode& pending, bool stop_at_eos,
                    std::size_t minimum = 1);
  /// Ends the chain with the text the request's schema or tool grammar fixes
  /// after the drafts, up to `cap` rows. A greedy draft the grammar refuses is
  /// cut first; a sampled one stays, since its rejection shapes the next draw.
  void AppendGrammar(PendingDecode& pending,
                     const sampling::SamplerState& sampler, std::size_t cap);
  bool FinishDecode(const DecodeRequest& request, const PendingDecode& pending,
                    std::string* error_msg);
  /// Starts a request's copy policy over: flushes a previous request's trace,
  /// then resets the adaptive width, its run counter and the trace counters.
  /// Calls that land in the same request's prefill (Sync, then a divergence
  /// Reset) do not flush again: only a request that did decode work and has
  /// not reported yet is flushed.
  void BeginCopyRequest();
  /// Prints this request's SUPERROC_FN_COPY_TRACE line and clears the
  /// counters. `force` marks a request that ended inside DecodeStep (stop or
  /// filled budget); otherwise the request is flushed at the next request's
  /// start, which catches one-token/plain-path ends with no in-step signal.
  void EmitCopyTrace(bool force);
  void ResetCopyTrace();
  void RecordCopyWidth(std::uint32_t width);
  [[nodiscard]] std::uint32_t CurrentCopyWidth() const noexcept;

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  std::vector<std::int32_t> tokens_;
  std::vector<float, PinnedFloatAllocator> logits_;
  /// A greedy step's frontier row is still being copied into logits_.
  mutable bool logits_pending_{false};
  /// The frontier came from a two-stage head pass: logits_ is stale and
  /// frontier_row_ holds the tokens that pass kept. WaitLogits computes the
  /// complete row (row `logits_partial_row_` of the pass) for its readers
  /// while the session is still at `logits_partial_size_` committed tokens.
  mutable bool logits_partial_{false};
  /// The thread that ran the pass, and with it every other pass now.
  std::thread::id logits_partial_thread_;
  std::uint32_t logits_partial_row_{0};
  std::size_t logits_partial_size_{0};
  sampling::PartialLogitRow frontier_row_;
  std::optional<float> evaluate_slack_;  ///< of the Evaluate now running
  /// Waits for that copy; false when the device reports an error.
  bool WaitLogits() const noexcept;
  /// WaitLogits for a snapshot, which another thread may take while this
  /// session rests. False as well when that thread finds a partial row:
  /// completing it runs the full head on the executor's one stream and shared
  /// rows, where a pass of another session may be under way. Logits() on the
  /// thread that runs the passes completes the row before such a copy.
  bool WaitLogitsForCopy(std::string* error_msg) const;
  /// The next token from the frontier: from the kept tokens when they decide
  /// it, else from the complete row. False when the device reports an error.
  bool SampleFrontier(sampling::SamplerState& sampler, std::int32_t* token);
  /// Leaves row `row` of the last pass as the frontier at `size` tokens.
  void KeepSplitRow(std::uint32_t row, std::size_t size);
  /// The device argmax of that row: the next greedy anchor while the session
  /// is unchanged (same mutation epoch and token count), else -1.
  std::int32_t frontier_token_{-1};
  std::uint64_t frontier_epoch_{0};
  std::size_t frontier_size_{0};
  std::int32_t draft_token_{0};
  std::vector<float> verify_logits_;
  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept
  MtpLengthController draft_length_;
  MtpAdaptivePolicy adaptive_policy_;
  Q4Chain66 chain66_policy_;
  MtpLocalPrice local_price_;
  MtpSpeedPolicy speed_policy_;  // Ephemeral, never serialized.
  /// SUPERROC_SPEC_CTRL=1: draft length by expected tokens minus the long-run
  /// rate times the measured cost (single request, greedy). Ephemeral.
  std::unique_ptr<::superroc::speculative::SpecController> spec_ctrl_;
  /// SUPERROC_SPEC_CTRL: 0 = not decided yet, 1 = on, -1 = off for this
  /// model (no cost prior for its routed expert count).
  int spec_ctrl_state_{0};
  /// SUPERROC_FN_COPY_VERIFY_ADAPT: the copy-verify width this request may use
  /// (rows; anchor + proposals), its ceiling, and whether adapting.
  std::uint32_t copy_verify_rows_{8};
  std::uint32_t copy_verify_max_{8};
  bool copy_verify_adapt_{false};
  /// SUPERROC_FN_COPY_VERIFY_ADAPT: accepted copy tokens since the current
  /// copy run began (a run starts at a fresh match).
  std::uint64_t copy_run_accepted_{0};
  // Only observed copy positions count. A rejected suffix is never scored.
  std::uint32_t copy_hits_{0};
  std::uint32_t copy_misses_{0};
  /// SUPERROC_FN_COPY_TRACE: one line per request at its end.
  bool copy_trace_{false};
  bool copy_trace_open_{false};     ///< a request's trace window is open
  bool copy_trace_emitted_{false};  ///< its line is already printed
  bool copy_trace_stepped_{false};  ///< it did decode work (MTP or plain)
  std::uint64_t copy_trace_rounds_{0};
  std::uint64_t copy_trace_proposed_{0};
  std::uint64_t copy_trace_accepted_{0};
  std::uint64_t copy_trace_runs_{0};
  std::uint64_t copy_trace_switch_up_{0};    ///< NARROW -> WIDE switches
  std::uint64_t copy_trace_switch_down_{0};  ///< WIDE -> NARROW switches
  std::vector<std::pair<std::uint32_t, std::uint32_t>> copy_trace_hist_;
  /// Index of tokens_ for prompt lookup (single-session MTP drafts).
  PromptLookup lookup_;
  /// DFlash2 hybrid state; null bridge means the ordinary MTP path.
  /// `dflash_pos_` is the next target position the bridge expects: propose
  /// and append require it to equal the committed length, with `dflash_hash_`
  /// over that token prefix. Routing trial: the first 8 DFlash rounds must
  /// emit at least 2.5 tokens each or the session latches to MTP.
  std::unique_ptr<DFlashBridge> dflash_;
  std::uint32_t dflash_pos_{0};
  ToolRoute tool_route_;
  bool prefer_mtp_{false};
  bool dflash_sync_{false};
  std::uint64_t dflash_hash_{14695981039346656037ULL};
  std::uint32_t dflash_prompt_{std::numeric_limits<std::uint32_t>::max()};
  bool dflash_trial_done_{false};
  bool dflash_slow_{false};
  std::uint64_t dflash_rounds_{0};
  std::uint64_t dflash_emitted_{0};
  std::uint64_t dflash_mtp_rounds_{0};
  /// Timed routing trial for the current request; idle unless the model set
  /// dflash_timed_. Reset with every request (BeginCopyRequest) and context
  /// (DFlashResetState). `timed_append_ns_` is the last FinishDecode bridge
  /// append time, subtracted from MTP samples so keeping the bridge aligned
  /// during its trial is not charged to MTP.
  TimedRouter timed_router_;
  /// Round-by-round drafter choice (SUPERROC_FN_DFLASH_SWITCH).
  DraftSwitch draft_switch_;
  DraftWindow draft_window_{};
  Q4Price75 q4_price_{};
  bool timed_final_logged_{false};
  std::int64_t timed_append_ns_{0};
  SpeculativeStats stats_;
  std::shared_ptr<const qwen::vision::Prompt> image_prompt_;
  [[nodiscard]] std::span<const std::uint8_t> ImageIdentity(
      std::size_t token_count) const;
  bool valid_{true};
  const std::function<void()>* logits_hook_{nullptr};
  ContinuationHooks* continuation_hooks_{nullptr};
  /// This request's draft vocabulary; the device table follows it.
  MtpDraftVocab draft_vocab_;
  bool draft_vocab_stale_{false};
  unsigned draft_vocab_mode64_{0};
  std::vector<std::int32_t> draft_added_;
  /// After the token history is replaced: the table restarts from it.
  void ForgetDraftVocab() noexcept { draft_vocab_stale_ = true; }
  /// Brings the draft table up to the committed tokens.
  bool SyncDraftVocab(std::string* error_msg, unsigned mode64);
  [[nodiscard]] bool MtpEnabled() const noexcept;
  /// Opens this session's DFlash bridge when the model opted in. A
  /// speculative session fails creation without one; other sessions (and
  /// ordinary MTP-only models) keep a null bridge and the old path.
  bool InitDFlash(std::string* error_msg);
  /// Appends the target feature rows of the just-committed tokens `ids` at
  /// target `position`. Called only from Feed right after its Forward and
  /// from FinishDecode after commit; a no-op without a bridge or once out
  /// of sync. Runtime failures desync and log, never fail generation.
  void DFlashAppendCommitted(std::uint32_t position,
                             std::span<const std::int32_t> ids,
                             std::span<const float>* staged = nullptr);
  /// Marks the bridge unusable until Reset (batch, restore, long context or
  /// a bridge/tap error) and logs the MTP fallback once per transition.
  void DFlashDesync(const char* reason);
  /// Bridge Reset plus position, prefix hash and routing trial back to an
  /// empty, in-sync context. Counters restart; callers log first if needed.
  void DFlashResetState();
  /// One FN_DFLASH_SESSION stderr line with the routing counts since the
  /// last reset; `when` names the flush point (end, reset, restore).
  void DFlashLogCounts(const char* when) const;
  /// Whether tokens_[0, upto) still hash to the appended prefix. Catches
  /// in-place context rewrites that bypass Feed/FinishDecode.
  [[nodiscard]] bool DFlashPrefixIntact(std::uint32_t upto) const;
  /// Timed routing is live for this session (opt-in plus a bridge).
  [[nodiscard]] bool TimedEnabled() const noexcept;
  /// Clears the timed trial for a fresh request or context.
  void TimedResetState() noexcept;
  /// One machine-parseable FN_TIMED line with both aggregates, the choice
  /// and its reason; a no-op without samples or after the final line.
  void TimedLogFinal(const char* when);
};

/// Immutable session checkpoint. Committed cache rows may still reside in
/// the source session. The complete byte form restores in memory and on disk.
class SessionSnapshot final {
public:
  ~SessionSnapshot();
  SessionSnapshot(const SessionSnapshot&) = delete;
  SessionSnapshot& operator=(const SessionSnapshot&) = delete;
  SessionSnapshot(SessionSnapshot&&) = delete;
  SessionSnapshot& operator=(SessionSnapshot&&) = delete;

  /// Complete payload size, including borrowed rows, for cache admission.
  [[nodiscard]] std::uint64_t SizeBytes() const noexcept { return size_; }
  /// Frozen device storage, counting each shared backing block once.
  /// Borrowed live rows and allocator reservations are excluded.
  [[nodiscard]] std::uint64_t DeviceBytes() const;
  /// Materializes borrowed rows; may throw on a failed device transfer.
  [[nodiscard]] std::span<const std::uint8_t> bytes() const;
  [[nodiscard]] bool CopyTo(std::span<std::uint8_t> destination) const noexcept;

private:
  explicit SessionSnapshot(std::uint64_t size);

  std::shared_ptr<std::uint8_t[]> data_;
  std::uint64_t size_{0};
  std::shared_ptr<rocm::SnapshotState> deferred_;

  friend class Session;
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
