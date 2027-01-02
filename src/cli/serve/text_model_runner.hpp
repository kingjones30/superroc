#ifndef SUPERROC_SERVER_TEXT_MODEL_RUNNER_HPP_
#define SUPERROC_SERVER_TEXT_MODEL_RUNNER_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/ledger.hpp"
#include "src/cli/serve/continuation_cache.hpp"
#include "src/cli/serve/reply_spans.hpp"
#include "src/cli/serve/snapshot_budget.hpp"
#include "src/cli/serve/text_call_watch.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_publication_wait.hpp"
#include "src/core/host_memory.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text/content_spans.hpp"

namespace superroc::server {

struct ComponentCacheResources;

using TextRunnerToken = ContinuationToken;

/// Immutable model-owned input which travels with one scheduled request.
/// Cache identity supplements token IDs for inputs such as image embeddings.
struct TextPromptContext {
  virtual ~TextPromptContext() = default;
  std::shared_ptr<ReplyRows> reply_rows;
  /// A short text-only worker hint, never an image or cache prefix.
  [[nodiscard]] virtual bool PlainWorker() const noexcept { return false; }
  std::vector<std::uint8_t> cache_identity;
  std::vector<ContinuationInputPrefix> cache_prefixes;
  [[nodiscard]] std::span<const std::uint8_t> CacheIdentity(
      std::size_t token_count) const {
    return PrefixInputIdentity(cache_identity, cache_prefixes, token_count);
  }
};

struct TextPreparedPrompt {
  std::vector<TextRunnerToken> tokens;
  std::shared_ptr<const TextPromptContext> context;
  /// Snapshot before mutable assistant framing. Zero uses the complete prompt.
  std::size_t cache_prefix_tokens{0};
};

struct TextRunnerRamCacheOptions {
  static constexpr std::size_t kAutomaticMaxBytes = std::size_t{32} << 30;
  static constexpr std::size_t kMaxEntries = 128;
  static constexpr std::size_t kAutomaticFloorBytes =
      std::numeric_limits<std::size_t>::max();
  /// Zero selects min(model snapshot budget, 32 GiB), after session allocation.
  /// Explicit limits may exceed that budget up to the model's ceiling, which
  /// keeps kHostSnapshotHeadroomBytes of host RAM free. The floor binds live
  /// on top of either choice.
  std::size_t capacity_bytes{0};
  /// Host RAM the cache always leaves free. kAutomaticFloorBytes selects
  /// DefaultSnapshotFloorBytes; 0 disables the floor (static cap only).
  std::size_t floor_bytes{kAutomaticFloorBytes};
};

struct TextRunnerDiskCacheOptions {
  static constexpr std::size_t kDefaultCapacityBytes =
      std::size_t{8} * 1024U * 1024U * 1024U;
  std::filesystem::path directory;
  std::size_t capacity_bytes{kDefaultCapacityBytes};
  /// Zero selects 1/8 of available host RAM, capped at capacity_bytes.
  std::size_t staging_capacity_bytes{0};
  /// Shared prefixes shorter than this are cheaper to prefill than to restore.
  std::size_t shared_prefix_min_tokens{128};
  /// Bound on shared-prefix snapshots written while prefilling one request.
  std::size_t shared_prefix_max_boundaries{4};
  /// Minimum token advance before a checkpoint is worth persisting.
  ///
  /// Continuations advance by a few hundred tokens per turn, so persisting
  /// every turn rewrites a largely identical snapshot. The tokens between two
  /// checkpoints are cheaper to re-prefill than that write. Zero disables the
  /// gate.
  std::size_t min_checkpoint_step_tokens{2048};
  /// The directory was chosen by the --cache-disk default ("auto"), so a
  /// runner without persistence (or a cache directory owned by another
  /// server) warns and continues in RAM instead of failing the load.
  bool automatic{false};
  /// Set when nobody chose capacity_bytes: the pool then sizes the tier from
  /// the loaded model (SizeCacheDisk), up to this many bytes.
  std::optional<std::uint64_t> automatic_room_bytes{};
};

using core::CgroupAvailableBytes;
using core::HostAvailableBytes;
using core::MeminfoAvailableBytes;
using core::MeminfoTotalBytes;
/// The files that tell how much host memory is free. Tests name their own.
struct HostMemoryFiles {
  std::filesystem::path meminfo{"/proc/meminfo"};
  std::filesystem::path cgroup_root{"/sys/fs/cgroup"};
  std::filesystem::path cgroup_membership{"/proc/self/cgroup"};
};
/// Default host floor: a sixth of the machine's memory, 20 GiB at most. Nullopt
/// when unreadable.
[[nodiscard]] std::optional<std::size_t> DefaultSnapshotFloorBytes(
    const HostMemoryFiles& files = {});
/// Resolves a floor option: 0 is off (nullopt), automatic is the default,
/// explicit values pass through. Above-MemTotal values are refused by the pool.
[[nodiscard]] std::optional<std::size_t> ResolveSnapshotFloorBytes(
    std::size_t floor_option, const HostMemoryFiles& files = {});
/// The same with the floor of the container: copies on the heap count against
/// the control group, and the automatic floor leaves a sixth of what the group
/// may use free there, as it does on the machine.
[[nodiscard]] std::optional<SnapshotFloor> ResolveSnapshotFloor(
    std::size_t floor_option, bool heap_copies,
    const HostMemoryFiles& files = {});
/// Free host memory: MemAvailable - CmaFree, and for copies on the heap also
/// what the control group still allows (see SnapshotFloor::heap_copies).
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<FreeHostMemory> SnapshotAvailableBytes(
    bool heap_copies, const HostMemoryFiles& files = {});
/// Bytes that saved conversations may take on top of the `retained` ones they
/// hold, with the memory that is free now; negative when they have to give some
/// back. Nullopt when meminfo is unreadable: callers keep main's behaviour. The
/// one room function for load and live use.
[[nodiscard]] std::optional<std::int64_t> SnapshotRoomBytes(
    SnapshotFloor floor, std::size_t retained = 0,
    const HostMemoryFiles& files = {});
/// Most an explicit --cache-ram-bytes may claim: SnapshotAvailableBytes minus
/// kHostSnapshotHeadroomBytes.
[[nodiscard]] std::size_t SystemSnapshotCeilingBytes(
    bool heap_copies = false, const HostMemoryFiles& files = {});
/// Automatic snapshot budget: half the host RAM available after loading
/// (excluding free CMA pages), after cgroup limits. Disk staging only.
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Most an explicit --cache-ram-bytes may claim: available host RAM minus
/// kHostSnapshotHeadroomBytes. Fallback when system memory is unreadable.
[[nodiscard]] std::size_t HostSnapshotCeilingBytes();

enum class TextExecutionPlanKind : std::uint8_t {
  kSerial,
  kBatched,
};

struct TextExecutionPlan {
  TextExecutionPlanKind kind{TextExecutionPlanKind::kSerial};
  std::size_t physical_width{1};

  bool operator==(const TextExecutionPlan&) const = default;
};

struct TextRunnerCapabilities {
  bool incremental_prefill{false};
  /// The runner's prefill numerics depend on chunk boundaries (e.g. a vendor
  /// BLAS whose reduction order is batch-shape-dependent), so a prompt's
  /// chunk schedule must be a function of its own prompt and position only:
  /// the scheduler never subdivides its steps for other sessions or active
  /// decoders. Default false: every other family keeps bounded prefill.
  bool deterministic_prefill_cuts{false};
  /// Tokens of one prompt step while another session may arrive: a request
  /// that comes in during a step waits for its end. Pick the shortest step
  /// that keeps a lone long prompt within a hundredth of its full speed. Zero
  /// leaves the step to the runner.
  std::size_t shared_prefill_step{0};
  bool snapshot{false};
  bool fork{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  /// Drafts come from the request's own text alone (prompt lookup): there is no
  /// drafter model whose silence would mean anything.
  bool drafts_only_from_text{false};
  bool batched_multi_token_decode{false};
  /// Zero means no physical-width limit.
  std::size_t batched_multi_token_decode_max_width{0};
  bool prefix_reuse{true};
  bool in_pass_checkpoint{false};
  /// The in-pass copy may go to the disk store too. False: with a disk store
  /// the prompt is cut at the stable boundary.
  bool in_pass_checkpoint_disk{false};
  /// The planner's grid checkpoints ride inside prompt passes: the runner's
  /// profile default (mtp_defaults.hpp) with the SUPERROC_CACHE_INPASS_GRID
  /// override applied. A runner without component cache says here that it
  /// keeps every saved row inside a pass, grid, shared and stable alike
  /// (PrefillThroughGrid). False keeps every grid point a pass end.
  bool in_pass_grid{false};
  /// Prompt copies are standalone allocations, on the device or in host
  /// memory: evicting one returns its memory to the box, so the host-memory
  /// floor may govern retention.
  /// Runners whose copies share session rows leave this false and keep
  /// main's static budget whatever --cache-floor-bytes says.
  bool snapshot_device_copies{false};
  /// Prompt copies live in the memory of a dedicated card: host memory neither
  /// limits them nor comes back when one is evicted. The resource claim alone
  /// bounds them.
  bool snapshot_local_vram{false};
  /// A completed prefill step leaves a consistent state, so a cancelled
  /// request can keep it as a live prefix for a superseding request.
  bool partial_prefill_retention{false};
  /// Fewest rows a prompt pass may hold for its result to be independent of
  /// where the passes before it ended, given that every such end is a
  /// multiple of 64 rows. Zero: the state is the same wherever a prompt is
  /// cut. With the canonical cache (SUPERROC_CANONICAL_CACHE) the pool cuts
  /// and checkpoints such a runner's prompts only at those points. Read for
  /// component-cache runners only.
  std::size_t canonical_min_pass_rows{0};
  /// Prompt passes of fewer rows take other kernels, which round differently.
  /// The pool then lets the budget of a step stretch, by less than this many
  /// rows per cut, instead of leaving such a pass before the next cut or the
  /// prompt end: a prompt gets the same kernels alone and beside other
  /// requests. Zero: no such limit.
  std::size_t prompt_min_pass_rows{0};
};

/// Model-owned compatibility identity for restart-safe snapshots.
///
/// The bytes are canonical and opaque to serving code. They must cover every
/// model, tokenizer, template, layout, precision, context-policy, adapter,
/// and engine-build property that can change restored continuation
/// semantics: the identity names the build (version + source revision, the
/// same strings --version reports) whose engine computed the snapshot bytes.
struct TextRunnerPersistenceDescriptor {
  std::vector<std::uint8_t> compatibility_identity;
  std::uint32_t payload_version{0};

  bool operator==(const TextRunnerPersistenceDescriptor&) const = default;
};

/// The engine-build line every persistence identity ends with: the version
/// and source revision the binary reports in --version. Two builds that
/// retain the same state ABI can still compute different snapshot bytes, so
/// an entry another build wrote is retained for LRU eviction but never
/// restored.
[[nodiscard]] std::string EngineBuildIdentityLine();

/// Appends EngineBuildIdentityLine() to a persistence compatibility identity.
void AppendEngineBuildIdentity(std::vector<std::uint8_t>& identity);

struct TextRunnerDescriptor {
  std::string model_id;
  std::string state_abi;
  std::uint32_t max_context{0};
  TextRunnerCapabilities capabilities;
  std::optional<TextRunnerPersistenceDescriptor> persistence;
};

/// Optional byte claims made before state allocation.
///
/// A missing value is an explicit "not yet measurable" claim. When both the
/// aggregate state capacity and per-request state are known, the common pool
/// validates the requested concurrency before creating model-private state.
struct TextRunnerResourceClaim {
  std::optional<std::size_t> resident_weights_bytes;
  std::optional<std::size_t> state_capacity_bytes;
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
  /// Aggregate bytes currently available for immutable retained snapshots.
  ///
  /// The pool queries this again after creating all mutable request states.
  std::optional<std::size_t> retained_snapshot_capacity_bytes;
  /// Most an explicit RAM-cache limit may claim. Missing means the automatic
  /// retained_snapshot_capacity_bytes is also the ceiling.
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;
  /// Retained snapshots that the automatic memory floor leaves in place, for a
  /// runner that needs more or less than the default (SnapshotMinimumBytes).
  /// Zero is the default.
  std::size_t retained_snapshot_minimum_bytes{0};
  /// Retained snapshots are heap memory (SnapshotFloor::heap_copies).
  bool retained_snapshot_heap_copies{false};
  bool requires_device_runtime_lock{false};
};

/// The snapshot part of the claim for a runner whose saved conversations are
/// heap buffers of their own (snapshot_device_copies): free memory limits them,
/// and so does the memory limit of a container. `minimum_bytes` is what stays
/// when little of it is free, zero the default.
void ClaimHostSnapshots(TextRunnerResourceClaim& claim,
                        std::size_t minimum_bytes = 0,
                        const HostMemoryFiles& files = {});

/// The largest round context, up to `wanted`, whose claim for `sessions`
/// sessions fits into `capacity` bytes; 0 when 2,048 tokens do not fit. `claim`
/// is the bytes of one session at a context and must not shrink as the context
/// grows. `wanted` itself may fill the capacity; a smaller context leaves 1/16
/// of it free for buffers the claim does not name. Round means a multiple of an
/// eighth of the power of two below it (at least 1,024): saved conversations
/// belong to one context, so a restart with slightly different free memory has
/// to arrive at the same one.
[[nodiscard]] std::uint32_t LargestFittingContext(
    std::uint32_t wanted, std::size_t sessions, std::size_t capacity,
    const std::function<std::size_t(std::uint32_t)>& claim);

/// GPU memory that saved prompt copies may take, at least 1. `free_bytes` is
/// free now, `limit_bytes` (0: none) the most that sessions and copies may use
/// together, `session_bytes` what all sessions claim. On a dedicated card there
/// is no other memory to fall back on, so half stays free for later buffers and
/// for other programs.
[[nodiscard]] std::size_t PromptCopyBudgetBytes(std::size_t free_bytes,
                                                std::size_t limit_bytes,
                                                std::size_t session_bytes,
                                                bool dedicated_card);

/// The tokens one prompt pass reads and the context it leaves room for.
struct SessionFit {
  std::uint32_t context{0};
  std::uint32_t prompt_batch{0};
};

/// The widest of `passes` (widest first) that serves the whole `wanted`
/// context; when none does, the one with the longest context. A narrower pass
/// reads long prompts more slowly, so it has to bring a quarter more context
/// than the wider one. `context` is the largest context at a pass, with some
/// memory to spare; `tight`, when given, the same with none. The narrowest pass
/// serves a `wanted` that fits only `tight`.
[[nodiscard]] SessionFit FitSession(
    std::uint32_t wanted, std::span<const std::uint32_t> passes,
    const std::function<std::uint32_t(std::uint32_t)>& context,
    const std::function<std::uint32_t(std::uint32_t)>& tight = {});

/// Bytes of the session memory the other programs keep on a shared-memory
/// machine when the user gave no --context.
constexpr std::size_t kAutomaticContextOthersBytes = 4ULL << 30;

/// Bytes an automatic (no --context) session fit may spend: the free memory
/// minus room for the other programs of a shared-memory machine, at most
/// `limit_bytes` (the user's limit for sessions, 0 is none), minus the family's
/// own shared working bytes. Saturates at zero.
[[nodiscard]] std::size_t AutomaticContextFreeBytes(
    std::size_t free_bytes, std::size_t limit_bytes, bool shared_memory,
    std::size_t shared_working_bytes);

/// The context to serve `sessions` sessions with (`claim` is one session's
/// bytes at a context): `wanted` itself when the user asked for it
/// (`automatic` false); otherwise the largest round context whose sessions
/// fit into the bytes above, or 0 when not even 2,048 tokens fit.
[[nodiscard]] std::uint32_t FitAutomaticContext(
    std::uint32_t wanted, std::size_t sessions, std::size_t free_bytes,
    std::size_t limit_bytes, bool shared_memory,
    std::size_t shared_working_bytes,
    const std::function<std::size_t(std::uint32_t)>& claim, bool automatic);

/// GPU memory that stays free beside a second session nobody asked for.
constexpr std::size_t kSecondSessionSpareBytes = 16ULL << 30;

/// The sessions of a server that was not told how many. A second one lets a
/// short question in while a long reply is written. Two where the whole
/// `context` fits twice and the bytes above stay free, else one.
[[nodiscard]] std::size_t AutomaticSessions(
    std::uint32_t context, std::size_t free_bytes, std::size_t limit_bytes,
    bool shared_memory, std::size_t shared_working_bytes,
    const std::function<std::size_t(std::uint32_t)>& claim);

/// GPU memory in words: "3.1 GiB of 15.9 GiB is free".
[[nodiscard]] std::string MemoryShare(std::size_t free_bytes,
                                      std::size_t total_bytes);

struct TextRunnerMeasuredResources {
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
};

/// Rows of the next prompt pass: what is left before the next cut, at most the
/// step's budget and the widest pass. A prompt a little longer than the widest
/// pass must not end in a pass of fewer than `min_rows` rows (see
/// prompt_min_pass_rows) that the same prompt does not have when it is read in
/// smaller steps, so the wide pass then ends that much earlier. `longest`, when
/// larger than `widest`, is what a pass may take that ends the prompt.
[[nodiscard]] constexpr std::size_t PromptPassRows(
    std::size_t remaining, std::size_t budget, std::size_t widest,
    std::size_t min_rows, std::size_t longest = 0) noexcept {
  if (remaining <= longest && remaining <= budget)
    return remaining;
  const std::size_t rows = std::min({remaining, budget, widest});
  if (rows == widest && rows < remaining && remaining - rows < min_rows &&
      widest >= 2 * min_rows)
    return remaining - min_rows;
  return rows;
}

/// Whether the last pass of a prompt, from `position` on, can keep a copy of
/// the state inside itself. A session with a drafter continues from the token
/// and the rows that the passes before it left. A plain session needs only its
/// state, also behind a step that ended in the middle of the prompt: refused
/// there, the prompt would be cut at the copy beside other requests and not
/// when it is read alone.
[[nodiscard]] constexpr bool CanCheckpointInsidePass(
    std::size_t position, bool with_drafter, bool drafter_ready) noexcept {
  return position == 0 || !with_drafter || drafter_ready;
}

struct TextPrefillStep {
  std::size_t consumed_tokens{0};
  bool decode_ready{false};
  double checkpoint_ms{0};
};

/// Hashed n-gram embedding rows a request gathered. Each row was copied from
/// a duplicate in the same gather, served by the row cache or read from disk.
struct TextRunnerNgramRows {
  std::uint64_t rows{0};
  std::uint64_t dedup_rows{0};
  std::uint64_t cache_hits{0};
  std::uint64_t disk_reads{0};
};

struct TextDecodeSelection {
  bool stop{false};
  TextRunnerToken token{0};
  std::string piece;
  /// Target-model logprobs for this token, present only when the request
  /// asked for logprobs and the runner captured them at emission.
  std::optional<sampling::CapturedTokenLogprobs> logprobs = std::nullopt;
};

struct TextDecodeStep {
  std::vector<TextDecodeSelection> selections;
  /// Number of speculative verification rounds actually executed.
  std::size_t draft_rounds{0};
  std::size_t draft_tokens{0};
  std::size_t draft_accepted_tokens{0};
  /// Of draft_tokens: proposals copied from the context (prompt lookup).
  std::size_t lookup_tokens{0};
  std::size_t lookup_accepted_tokens{0};
  /// Of draft_tokens: text a schema or a tool grammar fixes.
  std::size_t grammar_tokens{0};
  std::size_t grammar_accepted_tokens{0};
  bool stop{false};
  /// Execution actually used for this request, including model-owned subgroup
  /// dispatch. A runner's advertised maximum is not evidence of batching.
  TextExecutionPlan execution_plan{};
  std::exception_ptr failure{};
};

/// Fills the step's draft counters from one verification round. Copied drafts
/// count as drafts and as prompt lookup, and the text a grammar added after
/// them as drafts and as grammar text.
template<typename Round>
void CountDraftRound(TextDecodeStep& step, const Round& round) {
  step.draft_rounds = round.draft_count > 0 ? 1 : 0;
  step.draft_tokens = round.draft_count;
  step.draft_accepted_tokens = round.accepted_count;
  step.grammar_tokens = round.grammar_count;
  step.grammar_accepted_tokens = round.grammar_accepted_count;
  step.lookup_tokens =
      round.copied ? round.draft_count - round.grammar_count : 0;
  step.lookup_accepted_tokens =
      round.copied ? round.accepted_count - round.grammar_accepted_count : 0;
}

/// Model-private state driven only through TextModelRunner work units.
class TextRunnerState : public ContinuationState {
public:
  using CancellationCheck = std::function<bool()>;

  void SetStopAtEos(bool value) noexcept { stop_at_eos_ = value; }
  [[nodiscard]] bool stop_at_eos() const noexcept { return stop_at_eos_; }

  /// This request's total templated prompt length, set before any prompt
  /// pass (a passless request keeps the previous value, which is the same
  /// prompt's). The runner hands each prefill pass a prompt truncated at
  /// the next checkpoint, so the request total cannot be read from a pass.
  /// A state with a request-dependent drafting policy (the two-drafter
  /// pair) overrides this to fix its choice before the runner plans the
  /// pass, so reservations and the pass itself see the same choice.
  virtual void SetRequestPromptTokens(std::size_t tokens) noexcept {
    request_prompt_tokens_ = tokens;
  }
  [[nodiscard]] std::size_t request_prompt_tokens() const noexcept {
    return request_prompt_tokens_;
  }

  /// Prompt tokens past the next Prefill's frontier, up to the frontier
  /// planned after it. A runner may read their inputs ahead during that call
  /// but never consumes them. Empty outside a prefill step.
  void SetPrefillLookahead(std::span<const TextRunnerToken> tokens) noexcept {
    prefill_lookahead_ = tokens;
  }
  [[nodiscard]] std::span<const TextRunnerToken> prefill_lookahead()
      const noexcept {
    return prefill_lookahead_;
  }

  /// Set for a Prefill step that may end the prompt: a runner calls it when
  /// the prompt's final logits are readable, before that step's remaining work
  /// (draft catch-up, in-pass checkpoint). Null outside such a step.
  void SetPromptLogitsHook(const std::function<void()>* hook) noexcept {
    prompt_logits_hook_ = hook;
  }
  [[nodiscard]] const std::function<void()>* prompt_logits_hook()
      const noexcept {
    return prompt_logits_hook_;
  }

  /// Installs a request-scoped cancellation check for model calls that can
  /// yield internally. Implementations that only yield between work units may
  /// keep the default no-op behavior.
  virtual void SetCancellationCheck(const CancellationCheck&) {}

  /// Actual request-owned allocations when the provider can measure them.
  [[nodiscard]] virtual TextRunnerMeasuredResources MeasuredResources()
      const noexcept {
    return {};
  }

private:
  bool stop_at_eos_{true};
  std::size_t request_prompt_tokens_{0};
  std::span<const TextRunnerToken> prefill_lookahead_;
  const std::function<void()>* prompt_logits_hook_{nullptr};
};

/// Immutable model-owned continuation payload.
///
/// Common serving code may account for the payload but must not inspect or
/// reinterpret its bytes.
class TextRunnerSnapshot : public ContinuationSnapshot {
public:
  TextRunnerSnapshot() = default;
  ~TextRunnerSnapshot() override = default;

  TextRunnerSnapshot(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot& operator=(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot(TextRunnerSnapshot&&) = delete;
  TextRunnerSnapshot& operator=(TextRunnerSnapshot&&) = delete;
};

struct TextRunnerAdvance {
  std::reference_wrapper<TextRunnerState> state;
  TextRunnerToken token{0};
  std::exception_ptr* failure{nullptr};
};

struct TextRunnerColdInput {
  std::reference_wrapper<TextRunnerState> state;
  std::span<const TextRunnerToken> prompt;
  const std::function<void()>* logits_ready = nullptr;
};

struct TextRunnerDecode {
  std::reference_wrapper<TextRunnerState> state;
  std::size_t max_tokens{0};
  std::reference_wrapper<sampling::SamplerState> sampler;
  /// The request goes on after a step that emits `max_tokens`: the scheduler
  /// cut this step short of what is left of the request.
  bool capped{false};
};

/// Coarse text-model adapter used by cache, scheduling, and HTTP layers.
///
/// Prefill and Advance are the only model execution work units. SelectNext
/// exposes the already-computed frontier token separately so streaming does
/// not wait for the following decode forward pass.
class TextModelRunner {
public:
  TextModelRunner() = default;
  virtual ~TextModelRunner() = default;

  TextModelRunner(const TextModelRunner&) = delete;
  TextModelRunner& operator=(const TextModelRunner&) = delete;
  TextModelRunner(TextModelRunner&&) = delete;
  TextModelRunner& operator=(TextModelRunner&&) = delete;

  [[nodiscard]] virtual TextRunnerDescriptor Descriptor() const = 0;
  [[nodiscard]] virtual TextRunnerResourceClaim ResourceClaim() const = 0;
  [[nodiscard]] virtual std::vector<TextExecutionPlan> SupportedPlans()
      const = 0;

  /// Prepared before serving and shared by all constrained requests.
  /// A null vocabulary means the runner does not support structured output.
  [[nodiscard]] virtual std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const {
    return nullptr;
  }
  [[nodiscard]] virtual sampling::JsonConstraint::ToolFormat ToolFormat()
      const {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }
  /// Reuse a compiled grammar bound to this runner's vocabulary.
  [[nodiscard]] std::shared_ptr<const sampling::TokenConstraint> BindConstraint(
      std::shared_ptr<const sampling::JsonConstraint> grammar) const;
  /// Builds the vocabulary BindConstraint uses now rather than in the first
  /// constrained request; later calls reuse it. Returns its token count.
  /// Returns zero when the runner has no structured output. Build failures
  /// propagate to the caller.
  std::size_t PrepareConstraintVocabulary() const;

  /// How the model writes a thought, as llama.cpp's chat format for the model
  /// defines it: `forced_end` is emitted once a budget is spent and any of
  /// `ends` closes the thought early. The first of them is its natural end,
  /// the others open a tool call.
  struct ReasoningTags {
    /// One control token, or a header of several tokens where the model opens
    /// its thought itself.
    std::string_view start;
    std::string_view forced_end;
    std::vector<std::string_view> ends;
    /// The model opens its thought itself. The prompt does not, except on turns
    /// where the template leaves one open.
    bool model_opens{false};
    /// A thought counts only as the first thing of a reply; later tags are
    /// text. See sampling::ReasoningOpening.
    bool leading_only{false};
    /// `start` begins with a control token that opens nothing else.
    bool opener_is_tag{true};
    /// Where it is a header of words instead: the control token that every
    /// message begins with. The last token of `start` ends every header, and
    /// the thought's end every message.
    std::string_view message_start;
    /// Words in front of the forced end of a thought that a limit or the loop
    /// guard cuts, for a model that would go on thinking in its answer.
    std::string_view close_message;
  };
  /// Every runner names its own (reasoning_tags.hpp has them all). There is no
  /// default: a family that took over another's tags would count its whole
  /// reply as thought and find no stop sequence in the answer.
  [[nodiscard]] virtual ReasoningTags ReasoningBudgetTags() const = 0;
  /// The tags of a thought that may quote its own end; nothing for a family
  /// that writes the forced end where a quoted one could stand as well.
  [[nodiscard]] std::shared_ptr<const sampling::ThoughtTags>
  QuotableThoughtTags() const;
  /// Zero when the vocabulary cannot be enumerated.
  [[nodiscard]] virtual std::uint32_t VocabularySize() const { return 0; }
  /// What a request changes in how its thought is closed.
  struct ReasoningClose {
    /// Words in front of the forced end, inside the limit. Empty for none.
    std::string_view message;
    /// The limit of the request, for a loop guard beside it: where it has no
    /// room for the words, the guard writes none either.
    std::optional<std::size_t> budget;
    /// The request offers tools, so a tool call ends the thought as well.
    bool tool_calls{true};
    /// The forced end of this request; empty for the family's own.
    std::string end;
    /// The offered tools. The name of one may begin with the word that makes a
    /// message header a thought's.
    std::span<const tokenization::ChatTool> tools;
  };
  /// The forced end of a request. A family overrides this where the end also
  /// decides how the reply goes on. An end that leaves the next header to the
  /// model is safe: the sampler refuses the one of a further thought.
  [[nodiscard]] virtual std::string ReasoningForcedEnd(
      const ChatRequest& request) const {
    (void)request;
    return std::string(ReasoningBudgetTags().forced_end);
  }
  /// A budget for one reply, or null when the tags are not control tokens of
  /// this vocabulary. Reasoning the prompt opened is counted from there; where
  /// the model opens it, from behind the opener it writes.
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningBudget>
  BuildReasoningBudget(std::size_t tokens,
                       std::span<const TextRunnerToken> prompt,
                       const ReasoningClose& close) const;
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningBudget>
  BuildReasoningBudget(std::size_t tokens,
                       std::span<const TextRunnerToken> prompt) const {
    return BuildReasoningBudget(tokens, prompt, ReasoningClose{});
  }
  /// The row of the makers' table (src/core/maker_profile.hpp) that says how
  /// the model thinks.
  [[nodiscard]] virtual MakerModel Maker() const {
    return MakerModel::kUnspecified;
  }
  /// What the thinking settings of a request come to for this model.
  [[nodiscard]] AppliedThinking Thinking(const ChatRequest& request) const {
    return ApplyThinking(MakerProfileOf(Maker()), request.reasoning);
  }
  /// The prompt says that the model does not think: the maker has a way to say
  /// so, or SUPERROC_FORCE_THINK_OFF=1 closes the thought.
  [[nodiscard]] bool ThinkingTurnedOff(const ChatRequest& request) const {
    return Thinking(request).off;
  }
  /// Whether the grammar of a required format has a place for a thought in
  /// front of it.
  [[nodiscard]] virtual bool FormatHoldsThought() const { return true; }
  /// A model that always thinks does so before a required format too.
  [[nodiscard]] bool ThinksBeforeFormat() const {
    return FormatHoldsThought() && !CanTurnOff(MakerProfileOf(Maker()));
  }
  /// A required format begins the reply, so it has no thought: for a model that
  /// opens its thought itself and has an off, where nobody asked it to think.
  /// With tools beside the format a model may think about the choice.
  [[nodiscard]] bool FormatStartsReply(const ChatRequest& request) const;
  /// One rule for every family whose model opens its thought itself: the
  /// prompt can only ask it not to, so thinking off is a budget of nothing as
  /// well. The model may still write the opener, the thought is closed there,
  /// and no other can open. An opener of ordinary words is left to the prompt
  /// and the grammar: watching for one would slow down every reply.
  [[nodiscard]] virtual bool ThinkingOffNeedsBudget(
      const ChatRequest& request) const {
    const auto tags = ReasoningBudgetTags();
    return tags.model_opens && tags.opener_is_tag && ThinkingTurnedOff(request);
  }
  /// A loop guard for a request that may think, armed from
  /// `SUPERROC_REASONING_LOOP_GUARD` periods, from the rule of
  /// `SUPERROC_REASONING_ANSWER_WATCH`, or from both; what is not wanted stays
  /// zero. Null when the tags are not control tokens of this vocabulary. The
  /// guard scans only generated tokens; the prompt tells it whether the thought
  /// is open already.
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningLoopGuard>
  BuildReasoningLoopGuard(sampling::ReasoningLoopGuardPeriods periods,
                          std::span<const TextRunnerToken> prompt,
                          const ReasoningClose& close,
                          sampling::ReasoningAnswerRule answer = {}) const;
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningLoopGuard>
  BuildReasoningLoopGuard(sampling::ReasoningLoopGuardPeriods periods) const {
    return BuildReasoningLoopGuard(periods, {}, ReasoningClose{});
  }
  /// The tokens of `words` for the beginning of a thought that the end of
  /// `prompt` just opened. Empty where it did not, where a client wrote into
  /// the thought already, and where the words would use up `budget`. They end
  /// where one of the family's tags begins, so that they cannot close anything.
  [[nodiscard]] std::vector<TextRunnerToken> OpeningWords(
      std::string_view words, std::span<const TextRunnerToken> prompt,
      std::optional<std::size_t> budget) const;
  /// How the reply to `request` begins whatever the model reads, as text with
  /// the family's control tokens; empty where that is not settled. The prompt
  /// then ends with it, and the model writes the answer from its first token.
  [[nodiscard]] virtual std::string SettledOpening(
      const ChatRequest& /*request*/) const {
    return {};
  }
  /// The models whose prompt cannot end inside an assistant's text
  /// (ChatRequest::continue_final_message), named for the refusal. Empty where
  /// it can.
  [[nodiscard]] virtual std::string_view ContinueRefusedOn() const {
    return "models of this family";
  }
  /// A word ban for a request that may think, armed from
  /// `SUPERROC_REASONING_BAN`, or null when the variable is unset/empty, when
  /// no word matches any vocabulary token, or when the tags are not control
  /// tokens of this vocabulary. The word table is built once per process and
  /// logged at startup.
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningWordBan>
  BuildReasoningWordBan(std::span<const TextRunnerToken> prompt = {},
                        bool tool_calls = true) const;
  /// What a repetition penalty sees of `prompt`: all of it but the thought that
  /// the engine closed with words of its own (tokenization::kClosedThought).
  [[nodiscard]] std::vector<TextRunnerToken> PenaltyHistory(
      std::span<const TextRunnerToken> prompt) const;
  [[nodiscard]] virtual std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const = 0;
  /// The BOS id a RAW prompt (no chat template) has to start with, or nullopt
  /// when this model's tokenizer does not ask for one. Tokenize() stays
  /// flag-blind because control text and rendered chat go through it too;
  /// only TokenizeRawPrompt() consults this. nullopt is also right for the
  /// families whose tokenizer already adds the framing (llama SPM encodes
  /// add_special itself) or never reads the GGUF flag (ds4, ling3).
  [[nodiscard]] virtual std::optional<TextRunnerToken> RawPromptBos() const {
    return std::nullopt;
  }
  /// Tokenizes a RAW prompt the way /v1/completions and /completion must see
  /// it: Tokenize() plus the BOS the model's GGUF asks for, unless the
  /// encoding already starts with it (a prompt the client wrote with the BOS
  /// text must not get two). Token-array inputs are the client's choice and
  /// never reach here.
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeRawPrompt(
      std::string_view text) const;
  /// Tokenizes text that stands inside a reply: no start-of-text token in
  /// front, and a control token that it spells stays text.
  [[nodiscard]] virtual std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const = 0;
  /// Tokenizes control text such as `</think>` as the template renders it.
  [[nodiscard]] virtual std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const {
    return Tokenize(text);
  }
  [[nodiscard]] virtual std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const ChatRequest& request) const = 0;
  /// The text that opens a call of the declared tool `name` in the model's own
  /// form, up to its first argument. Empty for a family whose replies are not
  /// steered into a call (see TextCallWatch).
  [[nodiscard]] virtual std::string CallOpening(std::string_view name) const {
    (void)name;
    return {};
  }
  /// Takes the last `tokens` tokens of the reply back out of `state`, which
  /// holds exactly the published ones. False when the family cannot, or not so
  /// many: the state is then unchanged. A decode step may follow only after an
  /// Advance, which writes the state's next logits.
  [[nodiscard]] virtual bool TakeBack(TextRunnerState& state,
                                      std::size_t tokens) const {
    (void)state;
    (void)tokens;
    return false;
  }
  [[nodiscard]] virtual std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const {
    for (const auto& message : request.messages) {
      if (!message.images.empty()) {
        throw std::invalid_argument("model does not support image input");
      }
    }
    auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return TextPreparedPrompt{std::move(*tokens), {}};
  }
  /// Size a prompt without execution-context admission or inference. Not
  /// virtual: a text prompt is what RenderAndTokenize renders, whatever the
  /// family, and a count made any other way has been wrong before.
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const;
  /// The same for a request with pictures. Override it where PreparePrompt
  /// encodes them or refuses a prompt longer than the context.
  [[nodiscard]] virtual std::optional<std::size_t> CountImagePromptTokens(
      const ChatRequest& request) const;
  /// Installs this request's fixed sampling policy before its prompt runs.
  /// Runners with request-local speculative state use it to skip drafter
  /// upkeep a request can never consume. Called at the start of every prefill
  /// step; the default runner has no such state.
  virtual void SetPrefillSampling(TextRunnerState&,
                                  const sampling::SamplingConfig&) const {}
  /// Called before cache restoration, prefill or selection, including
  /// a complete prefix hit. Must replace, never inherit, the previous request.
  virtual void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext> context) const {
    if (context != nullptr) {
      throw std::invalid_argument("model does not support this prompt context");
    }
  }
  [[nodiscard]] virtual TextGenerationBackend::InitialOutputState
  InitialOutputState(const ChatRequest&) const {
    return TextGenerationBackend::InitialOutputState::kAuto;
  }
  /// Muse Glimmer channel parse (to=self / to=user / tool), not <think>.
  [[nodiscard]] virtual bool MuseChannelParse() const { return false; }
  /// Whether such a model also writes to `commentary`: words for the user in
  /// front of a call (Glimmer 1.5).
  [[nodiscard]] virtual bool CommentaryChannel() const { return false; }
  /// Whether the model's template has a place of its own for the schema of the
  /// answer. The runner then hands it over with the template's options, and it
  /// is not written as an instruction too.
  [[nodiscard]] virtual bool TemplateHoldsSchema() const { return false; }
  /// Gemma 4 thought channel parse (<|channel>thought ... <channel|>), not
  /// <think>.
  [[nodiscard]] virtual bool Gemma4ChannelParse() const { return false; }
  /// LFM2: LFM2.5 pythonic tool-call parse, not <tool_call> XML.
  [[nodiscard]] virtual bool Lfm2PythonicTools() const { return false; }
  /// Inkling 2: <|message_model|> block-stream parse, not <tool_call> XML.
  /// No runner overrides this yet: inkling2_loop still refuses to load.
  [[nodiscard]] virtual bool InklingBlockParse() const { return false; }
  /// Ling3: tools render in the model's own template and are parsed after
  /// generation, with no grammar (the runner has no constraint vocabulary).
  [[nodiscard]] virtual bool UnconstrainedNativeTools() const { return false; }
  /// How a call begins that the client requires, where no grammar makes the
  /// model write one: the control token that opens it, and the text behind
  /// that. With one tool on offer its name belongs to it.
  struct ForcedCall {
    std::string control;
    std::string text;
  };
  [[nodiscard]] virtual ForcedCall ForcedCallOpening(
      const ChatRequest& request) const {
    (void)request;
    return {};
  }
  [[nodiscard]] virtual std::string Decode(
      std::span<const TextRunnerToken> tokens) const = 0;

  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> CreateState()
      const = 0;

  [[nodiscard]] virtual bool UsesComponentCache() const { return false; }
  /// Inkling 2: skip the intermediate grid checkpoints a cold prefill plans
  ///. Each is a full prompt snapshot at an interior position, and an
  /// inkling snapshot carries a full-window F16 ring plus logits, so a long
  /// cold prompt retains several hundred megabytes of interior states the
  /// warm path never writes. The final prompt snapshot still publishes, so
  /// turn-2 and prefix reuse keep working; only the interior reuse points
  /// are gone. Default false: every other family keeps its checkpoints.
  [[nodiscard]] virtual bool SkipsIntermediatePromptCheckpoints() const {
    return false;
  }
  /// Spacing of the interior grid checkpoints a cold prefill plans. Each
  /// one ends a prompt pass, so a runner whose passes hold more rows than
  /// this would run shorter passes than it can. Default 2048 rows.
  [[nodiscard]] virtual std::size_t PromptCheckpointInterval() const {
    return 2048;
  }
  [[nodiscard]] virtual std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&, std::size_t) const;
  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot&) const;
  virtual void ReconcileComponentState(TextRunnerState&, std::size_t) const;

  /// Optional first-token preview without advancing model state. The caller
  /// supplies a copy of the sampler; normal decoding must reproduce the token.
  /// This lets serving publish a token before capturing its prompt snapshot.
  [[nodiscard]] virtual std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState&, sampling::SamplerState&) const {
    return std::nullopt;
  }
  /// Reconciles model-private metadata after an exact mutable or restored
  /// prefix is leased. The default runner state needs no additional work.
  virtual void PreparePrefixReuse(
      TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
    (void)state;
    (void)prefix;
  }
  /// Cumulative n-gram rows gathered through this state; models without an
  /// n-gram table report none.
  [[nodiscard]] virtual TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const {
    (void)state;
    return {};
  }
  /// Tells a request state that its next execution will use a multi-request
  /// batch. Runners with request-local speculative state may discard work that
  /// the batched path cannot consume.
  virtual void PrepareBatchExecution(TextRunnerState& state) const {
    (void)state;
  }
  /// Independent complete prompts only. False means no model state changed,
  /// permitting scalar fallback. Throw on any failure after mutation.
  [[nodiscard]] virtual bool TryPrefillCold(
      std::span<const TextRunnerColdInput>) const {
    return false;
  }
  /// Slow work the prompt pass from `offset` needs first, such as encoding a
  /// picture, in slices of a tenth of a second or so. True when it worked: the
  /// scheduler gives the other requests a turn and asks again. False when the
  /// pass can run. The state stays at `offset`.
  [[nodiscard]] virtual bool PreparePrefill(TextRunnerState&,
                                            std::size_t /*offset*/) const {
    return false;
  }
  /// Processes at most max_input_tokens, yielding after one model-owned
  /// chunk even when the scheduler grants the whole remaining prompt.
  [[nodiscard]] virtual TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const = 0;
  /// Returns a claim only when this chunk can capture the boundary and keep
  /// prefilling beyond it. Admission happens before allocating checkpoint
  /// state.
  [[nodiscard]] virtual std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t) const {
    return std::nullopt;
  }
  /// Component runners invoke the consumer synchronously while the coherent
  /// boundary is readable. It must drain captures before execution resumes;
  /// a consumer may return null to keep nothing. Native snapshot runners
  /// leave the consumer empty; a null `checkpoint` asks them to run the very
  /// same pass and keep nothing (a refused reservation drops the capture,
  /// never the pass shape).
  [[nodiscard]] virtual TextPrefillStep PrefillThrough(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t, std::unique_ptr<TextRunnerSnapshot>*,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& = {}) const {
    throw std::logic_error("runner does not support in-pass checkpoints");
  }
  /// Dual in-pass checkpoints: byte claim for capturing
  /// the earlier `boundary_first` (P) and the stable `boundary` (S) in one
  /// pass. Unsupported runners return nullopt and keep the single path.
  struct PrefillCheckpointPair {
    std::size_t bytes_first, bytes_second;
  };
  [[nodiscard]] virtual std::optional<PrefillCheckpointPair>
  PrefillCheckpointPairBytes(const TextRunnerState&,
                             std::span<const TextRunnerToken>, std::size_t,
                             std::size_t, std::size_t, std::size_t) const {
    return std::nullopt;
  }
  /// `capture` receives the boundary it must capture; the pair consumes it
  /// ascending (P, then S). Both snapshots must validate against their
  /// own reservations.
  [[nodiscard]] virtual TextPrefillStep PrefillThroughPair(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t, std::size_t,
      std::unique_ptr<TextRunnerSnapshot>*,
      std::unique_ptr<TextRunnerSnapshot>*,
      const std::function<std::unique_ptr<TextRunnerSnapshot>(std::size_t)>&)
      const {
    throw std::logic_error("runner does not support dual checkpoints");
  }
  /// Byte claim for freezing `boundary` (P) inside its pass, not in the
  /// text tail, while the pass runs on to the step end: one in-pass
  /// checkpoint with no S view beside it. Unsupported runners return
  /// nullopt and keep their split capture at the boundary.
  [[nodiscard]] virtual std::optional<std::size_t>
  PrefillCheckpointBoundaryBytes(const TextRunnerState&,
                                 std::span<const TextRunnerToken>, std::size_t,
                                 std::size_t, std::size_t) const {
    return std::nullopt;
  }
  /// Freezes `boundary` inside its pass and reaches the step end; the
  /// snapshot must validate against its reservation. The consumer is
  /// invoked synchronously while the frozen view is readable.
  [[nodiscard]] virtual TextPrefillStep PrefillThroughBoundary(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t, std::unique_ptr<TextRunnerSnapshot>*,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>&) const {
    throw std::logic_error("runner does not support boundary checkpoints");
  }
  /// Grid in-pass checkpoints. `rows` is the length of the step this budget
  /// gives when no planned cut ends it, `views` how many leading `points`
  /// (ascending, past `offset`) that pass can freeze strictly inside it. The
  /// points after them stay cuts. Unsupported runners claim nothing.
  struct PrefillGridClaim {
    std::size_t rows{0}, views{0};
  };
  [[nodiscard]] virtual PrefillGridClaim PrefillCheckpointGrid(
      const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::span<const std::size_t>) const {
    return {};
  }
  /// Runs one pass that freezes the claimed `grid` rows and, when nonzero,
  /// the pair's `boundary_first` (P) and `boundary` (S). `capture` is invoked
  /// synchronously once per frozen view, ascending, while it is readable; an
  /// exception it throws drops that copy, never the pass.
  /// A runner without component cache gets every row in `grid`. While its
  /// `capture` runs, the state is the one a pass that ended at that row would
  /// have left: CheckpointPosition, SnapshotPayloadBytes and the snapshot
  /// calls answer for that row. A row that the pass does not reach after all
  /// is left out.
  [[nodiscard]] virtual TextPrefillStep PrefillThroughGrid(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::span<const std::size_t>, std::size_t, std::size_t,
      const std::function<void(std::size_t)>&) const {
    throw std::logic_error("runner does not support grid checkpoints");
  }
  [[nodiscard]] virtual TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const = 0;
  virtual void Advance(TextRunnerState& state, TextRunnerToken token) const = 0;
  /// Advance over `token`, which `sampler` has accepted, and over the text its
  /// schema or tool grammar fixes after it as far as the model confirms that
  /// text. Returns the confirmed tokens after `token`, at most `max_tokens`,
  /// each drawn as SelectNext would have drawn it. `sampler` keeps the history
  /// it came with; its next draw continues from the last confirmed token. A
  /// runner that cannot verify several rows only advances.
  [[nodiscard]] virtual TextDecodeStep AdvanceThroughGrammar(
      TextRunnerState& state, TextRunnerToken token, std::size_t max_tokens,
      sampling::SamplerState& sampler) const;
  /// `max_tokens` is all that is left of the request: a step that emits that
  /// many is its last one.
  [[nodiscard]] virtual TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const;
  [[nodiscard]] virtual std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const;
  virtual void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const;
  [[nodiscard]] virtual std::size_t CheckpointPosition(
      const TextRunnerState& state) const = 0;
  /// Retain a safe executed frontier when cancellation interrupts publication
  /// of a completed speculative block. Called with cancellation checks cleared.
  virtual void PrepareCancellation(TextRunnerState&) const {}
  /// Called on the thread that runs the model, right before another thread
  /// copies `state` while this one serves other requests: finishes what the
  /// copy reads and only this thread may compute. The copy is skipped when it
  /// throws.
  virtual void PrepareBackgroundCopy(TextRunnerState&) const {}
  /// Called on the thread that runs the model while no request is there, after
  /// a turn: gets ready what the next one would wait for, such as memory for
  /// its saved states. Without `room` it gives such memory back. Does not wait
  /// for the driver, and gets nothing when `stop` says that a request came.
  virtual void PrepareNextTurn(bool /*room*/,
                               const std::function<bool()>& /*stop*/) const {}
  enum class DeviceProbeStatus { kUsable, kPending, kLost };
  /// Submit or poll one private device probe without waiting. Called only by
  /// the scheduler between work units. Pending work is reused, never queued
  /// again.
  [[nodiscard]] virtual DeviceProbeStatus PollDevice() const {
    return DeviceProbeStatus::kUsable;
  }
  /// Bounded check, run only after a failed work unit, that the execution
  /// device still accepts work. False means the context is permanently lost;
  /// a probe that is still pending at its bound reports true.
  [[nodiscard]] virtual bool DeviceUsable() const { return true; }

  /// Captures an immutable exact continuation at CheckpointPosition(state).
  ///
  /// The default implementations fail explicitly for runners that do not
  /// advertise the corresponding capabilities.
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const;
  /// Bytes one saved conversation of `tokens` tokens takes, at most the
  /// descriptor's context. Sizes the automatic disk tier, so it need not match
  /// a later capture to the byte. `state` is any state of this runner, or null
  /// when none exists yet (component-cache runners). Nullopt when the runner
  /// cannot tell.
  [[nodiscard]] virtual std::optional<std::size_t> SavedConversationBytes(
      std::size_t, const TextRunnerState*) const {
    return std::nullopt;
  }
  /// May run on a capture worker while this state is frozen. Must not mutate
  /// shared execution scratch; other sessions may execute concurrently.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const;
  [[nodiscard]] virtual std::optional<std::size_t> LightSnapshotBytes(
      const TextRunnerState&) const {
    return std::nullopt;
  }
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> LightSnapshot(
      const TextRunnerState&) const {
    throw std::logic_error("light snapshots are unavailable");
  }
  /// Complete state before returning so export cannot introduce device copies
  /// while the session resumes prefill. Defaults to the ordinary snapshot.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot>
  SnapshotForPersistence(const TextRunnerState& state) const;

  virtual void RestoreOrFork(TextRunnerState& state,
                             const TextRunnerSnapshot& snapshot) const;

  /// Returns the exact serialized bytes required by a persistent snapshot.
  ///
  /// Persistent serialization is separate from the in-memory snapshot layout:
  /// a provider may retain GPU-private state in RAM while exposing a compact,
  /// versioned disk representation.
  [[nodiscard]] virtual std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const;

  /// Serializes one immutable snapshot into exactly-sized common-store staging.
  ///
  /// Returns the number of initialized bytes. It must equal
  /// PersistentSnapshotPayloadBytes(snapshot).
  [[nodiscard]] virtual std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const;

  using SnapshotSink = std::function<void(std::span<const std::uint8_t>)>;
  /// Reads only immutable snapshot storage. May run on the persistence worker.
  /// Host-backed providers stream directly without another payload allocation.
  virtual void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                        const SnapshotSink& sink) const;

  /// Bytes of the persistent payload that stay as they are when the
  /// conversation grows and only get longer at their end, like one layer's
  /// rows in the order of their positions. The disk store writes such rows
  /// once for all copies that hold them. It compares the bytes, so a range
  /// that does change costs disk space and nothing else. In ascending order,
  /// without overlap; none by default.
  struct SnapshotRows {
    std::size_t offset{0};
    std::size_t bytes{0};
  };
  [[nodiscard]] virtual std::vector<SnapshotRows> PersistentSnapshotRows(
      const TextRunnerSnapshot&) const {
    return {};
  }

  /// Restores a version-compatible serialized payload into an existing state.
  virtual void RestorePersistentSnapshot(
      TextRunnerState& state, std::span<const std::uint8_t> payload) const;

private:
  mutable std::mutex constraint_mutex_;
  mutable std::shared_ptr<const sampling::ConstraintVocabulary>
      constraint_vocabulary_;
  mutable std::vector<std::shared_ptr<const sampling::TokenConstraint>>
      constraints_;
  /// A thought of this family in tokens, for one prompt.
  struct ThoughtTokens {
    std::vector<TextRunnerToken> forced;
    /// `forced` behind white space, where words stand in it.
    std::vector<TextRunnerToken> forced_spaced;
    /// Tokens of the forced end that are still thought: words and white space.
    /// They count inside the limit.
    std::size_t reserve{0};
    std::vector<TextRunnerToken> ends;
    /// What the prompt already holds of an open thought, white space alone
    /// not counted.
    std::vector<TextRunnerToken> prompt;
    /// The prompt ends in a thought that nothing closed.
    bool open{false};
    sampling::ReasoningOpening opening;
  };
  [[nodiscard]] std::optional<ThoughtTokens> ThoughtOf(
      std::span<const TextRunnerToken> prompt,
      const ReasoningClose& close) const;
  /// Requires constraint_mutex_.
  void BuildTokenTables() const;
  /// The text of every token, built once when the answer watch first needs it.
  /// Requires constraint_mutex_.
  [[nodiscard]] std::shared_ptr<const sampling::TokenTexts> SharedTokenTexts()
      const;
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningOpening::Header>
  HeaderOf(std::span<const TextRunnerToken> start, TextRunnerToken end) const;
  /// Indexed by token: its text ends inside a UTF-8 character.
  mutable std::shared_ptr<const std::vector<bool>> partial_utf8_;
  /// Indexed by token: white space only, and white space at the end.
  mutable std::shared_ptr<const std::vector<bool>> blank_;
  mutable std::shared_ptr<const std::vector<bool>> ends_blank_;
  /// Indexed by token: its text has no letter and no digit.
  mutable std::shared_ptr<const std::vector<bool>> marks_;
  mutable std::shared_ptr<const sampling::TokenTexts> token_texts_;
  mutable std::shared_ptr<const sampling::ThoughtTags> thought_tags_;
  mutable std::shared_ptr<const sampling::ReasoningOpening::Header> header_;
  mutable std::vector<bool> banned_words_;
  mutable std::array<std::shared_ptr<const sampling::ReasoningWordBan>, 4>
      word_bans_;
  mutable bool word_ban_built_{false};
};

/// Process-wide `SUPERROC_REASONING_LOOP_GUARD` periods, parsed once.
/// Nullopt when the variable is unset or empty (the guard is off). Throws
/// `std::runtime_error` on a malformed value; call once at server startup so
/// a bad value fails fast instead of failing the first reasoning request.
[[nodiscard]] std::optional<sampling::ReasoningLoopGuardPeriods>
SharedReasoningLoopGuardPeriods();

/// The same for the rule of `SUPERROC_REASONING_ANSWER_WATCH`.
[[nodiscard]] std::optional<sampling::ReasoningAnswerRule>
SharedReasoningAnswerRule();

/// Process-wide `SUPERROC_REASONING_BAN` words, split on commas once.
/// Empty when the variable is unset or empty (the ban is off).
[[nodiscard]] std::vector<std::string> SharedReasoningWordBanWords();

/// Arms everything that keeps a request's thought in bounds: thinking off, the
/// token budget, the operator's loop guard and word ban. `prompt` is the
/// rendered prompt, `initial` what the runner says about the start of the
/// reply; the request's grammar must be in `sampling` already.
void ArmReasoningControls(const TextModelRunner& runner,
                          const ChatRequest& request,
                          TextGenerationBackend::InitialOutputState initial,
                          std::span<const TextRunnerToken> prompt,
                          sampling::SamplingConfig* sampling);

/// Watches the reply to `request` for a tool call written as text, for a family
/// that can open a real one instead. Empty when the request declares no tools,
/// forbids or requires a call, or has a grammar, and unless SUPERROC_TEXT_CALLS
/// is 1.
[[nodiscard]] std::optional<TextCallWatch> WatchForTextCalls(
    const TextModelRunner& runner, const ChatRequest& request,
    const sampling::SamplingConfig& sampling,
    TextGenerationBackend::InitialOutputState initial);

/// Puts the operator's opening words (`--reasoning-open-message`) behind the
/// thought that the end of `prompt` opened, and returns them as the reader of
/// the reply has to see them: in front of it. They stand behind everything that
/// a cache keeps of the conversation. Nothing happens with thinking off, with a
/// budget of nothing or too small for them, beside pictures, and where a client
/// began the thought; a model that opens its thought itself is reported once.
/// Call this before `ArmReasoningControls`, which counts them inside a budget.
[[nodiscard]] std::string WriteOpeningWords(
    const TextModelRunner& runner, const ChatRequest& request,
    TextGenerationBackend::InitialOutputState initial,
    std::vector<TextRunnerToken>* prompt);

/// Puts the start of the call that the client requires at the end of `prompt`,
/// for a family whose calls no grammar constrains (`ForcedCallOpening`), and
/// returns it as the reader of the reply has to see it: in front of the reply.
/// Nothing happens where the reply begins with a thought.
[[nodiscard]] std::string WriteForcedCall(
    const TextModelRunner& runner, const ChatRequest& request,
    TextGenerationBackend::InitialOutputState initial,
    std::vector<TextRunnerToken>* prompt);

/// Where the reply to `request` begins. A continued message is an answer: its
/// thought is closed or was never opened, whatever the request says of
/// thinking.
[[nodiscard]] inline TextGenerationBackend::InitialOutputState OutputStateFor(
    const TextModelRunner& runner, const ChatRequest& request) {
  return request.continue_final_message
             ? TextGenerationBackend::InitialOutputState::kContent
             : runner.InitialOutputState(request);
}

/// Puts `SettledOpening` behind everything that a cache keeps of the prompt and
/// returns it for the reader of the reply. Not beside pictures. Call this
/// before `ArmReasoningControls`, which looks for thoughts in the prompt.
[[nodiscard]] std::string WriteSettledOpening(
    const TextModelRunner& runner, const ChatRequest& request,
    std::vector<TextRunnerToken>* prompt);

/// Bounded pool of opaque runner states with exact-prefix continuation reuse.
class TextRunnerPool {
public:
  using CancellationCheck = std::function<bool()>;

  class Request {
  public:
    struct CommitMetrics {
      std::optional<ComponentCacheMetrics> component_cache;
      std::size_t snapshot_bytes{0};
      double snapshot_ms{0.0};
      std::size_t disk_queued_bytes{0};
      double disk_enqueue_ms{0.0};
      /// Shared-prefix snapshots queued for persistence during prefill.
      std::size_t shared_prefix_snapshots{0};
      std::size_t shared_prefix_bytes{0};
      std::size_t shared_prefix_failures{0};
      double shared_prefix_ms{0.0};
      /// In-pass captures dropped because their reservation was refused;
      /// the pass still ran through the planned row.
      std::size_t dropped_in_pass_captures{0};
      /// The tokens of the state that stays live after this text request, for
      /// SaveFrontier. Empty when it cannot be copied.
      std::vector<TextRunnerToken> live_frontier;
    };

    Request();
    ~Request();

    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) noexcept;
    Request& operator=(Request&&) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] bool cache_hit() const noexcept;
    [[nodiscard]] ContinuationLookup cache_lookup() const noexcept;
    [[nodiscard]] std::size_t cached_prompt_tokens() const noexcept;
    [[nodiscard]] std::size_t cache_restore_bytes() const noexcept;
    [[nodiscard]] double cache_restore_ms() const noexcept;
    [[nodiscard]] bool cache_disk_hit() const noexcept;
    /// N-gram rows gathered since this request leased its state.
    [[nodiscard]] TextRunnerNgramRows ngram_rows() const;
    /// The reasoning loop guard fired on this request: the sampler started
    /// emitting its forced end sequence. False when the variable is unset.
    [[nodiscard]] bool loop_guard_fired() const noexcept;
    /// The repetition period that fired; valid only when `loop_guard_fired()`.
    [[nodiscard]] std::uint32_t loop_guard_period() const noexcept;
    /// The configured repeat count; valid only when `loop_guard_fired()`.
    [[nodiscard]] std::uint32_t loop_guard_repeats() const noexcept;
    /// Generated reasoning tokens accepted when the loop was found; valid
    /// only when `loop_guard_fired()`.
    [[nodiscard]] std::size_t loop_guard_reasoning_tokens() const noexcept;
    /// The answer watch ended the thought of this request; the tokens above
    /// count for it as well.
    [[nodiscard]] bool answer_watch_fired() const noexcept;
    [[nodiscard]] sampling::DeciderReport decider() const noexcept;
    /// A spent reasoning budget ended the thought of this request.
    [[nodiscard]] bool reasoning_budget_fired() const noexcept;
    [[nodiscard]] std::optional<ComponentCacheMetrics> component_cache_metrics()
        const;
    [[nodiscard]] std::size_t prompt_tokens() const noexcept;
    [[nodiscard]] bool prefill_complete() const noexcept;
    [[nodiscard]] std::span<const TextRunnerToken> prompt() const noexcept;
    /// Prompt tokens already in model state, restored or prefilled.
    [[nodiscard]] std::size_t prefill_position() const noexcept;
    [[nodiscard]] std::span<const std::uint8_t> input_identity(
        std::size_t token_count) const;

    /// Lets another request reuse this prompt's first common_tokens.
    ///
    /// Returns the position, at most common_tokens, where this request will
    /// publish a RAM checkpoint before prefilling past it, reusing a planned
    /// checkpoint within kSharedCheckpointSlack tokens. Zero when the runner
    /// cannot snapshot or this request is no longer before that position, and
    /// when the runner has deterministic prefill cuts and no planned
    /// checkpoint lies that close.
    /// Other requests depend on it, waiting now or arriving later, so it is
    /// retained with continuation priority rather than as an optional copy.
    [[nodiscard]] std::size_t ShareCheckpoint(std::size_t common_tokens);
    /// A planned checkpoint this close to the shared position is cheaper to
    /// use than capturing another one: followers prefill the gap themselves.
    static constexpr std::size_t kSharedCheckpointSlack = 64;
    /// A shared prefix must add at least this many tokens to what a request
    /// can already restore before it waits for a peer or captures an extra
    /// checkpoint for later requests. Shorter gaps cost less to prefill again.
    static constexpr std::size_t kSharedPrefixMinTokens = 512;

    struct StepAside {
      std::vector<TextRunnerToken> prompt;
      std::shared_ptr<const TextPromptContext> context;
      std::size_t position{0};
    };
    /// Parks a prefilling request at `position` so a short request can run.
    /// Allowed only when `prefill_offset == position`, not decode-ready, not
    /// stopped and no snapshot pending. Captures the RAM checkpoint at
    /// `position` with the same function `Prefill` uses for a shared
    /// checkpoint, joined synchronously, and releases the session as a
    /// cancelled request does without marking cancellation. Empty when
    /// nothing was captured; the request goes on unchanged then.
    [[nodiscard]] std::optional<StepAside> TakeAside(std::size_t position);

    void PrepareBatchExecution();
    /// TextModelRunner::PreparePrefill for the next prompt step.
    [[nodiscard]] bool PreparePrefill();
    [[nodiscard]] TextPrefillStep Prefill(std::size_t max_input_tokens);
    [[nodiscard]] TextDecodeSelection SelectNext();
    void Advance();
    /// Advance, and verify the text the request's grammar fixes next in the
    /// same pass. The step holds the tokens confirmed after the pending one.
    [[nodiscard]] TextDecodeStep AdvanceThroughGrammar(std::size_t max_tokens);
    [[nodiscard]] TextDecodeStep DecodeStep(std::size_t max_tokens);
    /// Replaces the last `taken_back` tokens of the reply by the opening of a
    /// call of the tool `name` in the model's own form, and returns its tokens.
    /// Empty when the family cannot or the opening is longer than `max_tokens`:
    /// nothing has changed then.
    [[nodiscard]] std::vector<TextDecodeSelection> OpenCall(
        std::size_t taken_back, std::string_view name, std::size_t max_tokens);
    /// Takes the tokens behind the first `sent` of the reply back, so that a
    /// reply that ends here is kept as the client got it. A state that cannot
    /// give them back is not kept at all.
    void TakeBackUnsent(std::size_t sent);

    /// Publishes a reusable continuation boundary.
    ///
    /// Snapshot-capable runners keep the immutable prompt frontier and the
    /// final live state. Mutable-state runners publish their reported
    /// checkpoint.
    CommitMetrics Commit();
    /// Release a cancelled request, retaining only completed model work and
    /// an already captured prompt snapshot. Does not advance or sample tokens.
    CommitMetrics Cancel() noexcept;
    [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken();
    /// Read a greedy target frontier after a completed shared admission
    /// step. Copy the sampler and leave the live decode cursor untouched.
    [[nodiscard]] std::optional<TextDecodeSelection> PreviewVerifiedNext();
    /// PreviewFirstToken from inside the prefill step that ends the prompt.
    [[nodiscard]] std::optional<TextDecodeSelection> PreviewPromptLogits();
    /// Called during Prefill when the prompt's final logits are readable, if
    /// the runner can say so. The hook may only preview and publish.
    void SetPromptLogitsHook(std::function<void()> hook);
    void CapturePromptSnapshot();
    /// Called on the copy's own thread when a copy made beside other work is
    /// done; SnapshotPending() is false from then on.
    void SetSnapshotHook(std::function<void()> hook);
    /// Starts capture and polls completion without blocking other sessions.
    [[nodiscard]] bool PreparePromptSnapshot();
    [[nodiscard]] bool SnapshotPending() const;
    void Invalidate() noexcept;

  private:
    friend class TextRunnerPool;
    struct Impl;

    explicit Request(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  TextRunnerPool(
      std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
      std::optional<TextRunnerDiskCacheOptions> disk_cache = std::nullopt,
      TextRunnerRamCacheOptions ram_cache = {});
  ~TextRunnerPool();

  TextRunnerPool(const TextRunnerPool&) = delete;
  TextRunnerPool& operator=(const TextRunnerPool&) = delete;
  TextRunnerPool(TextRunnerPool&&) = delete;
  TextRunnerPool& operator=(TextRunnerPool&&) = delete;

  [[nodiscard]] const TextModelRunner& runner() const noexcept;
  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] TextExecutionPlan SelectDecodePlan(
      std::size_t ready_requests) const;
  /// `remaining` holds what is left of each request where `max_tokens` cuts
  /// the step shorter; empty means that every budget is all that is left.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<Request*> requests, std::span<const std::size_t> max_tokens,
      const TextExecutionPlan& plan,
      std::span<const std::size_t> remaining = {});
  [[nodiscard]] bool TryPrefillCold(std::span<Request*> requests);
  std::vector<std::exception_ptr> AdvanceBatch(std::span<Request*> requests,
                                               const TextExecutionPlan& plan);
  [[nodiscard]] Request Acquire(
      std::vector<TextRunnerToken> prompt,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      std::shared_ptr<const TextPromptContext> context = {},
      bool reuse_prompt = true, std::size_t cache_prefix_tokens = 0,
      bool stop_at_eos = true);
  [[nodiscard]] Request Acquire(std::vector<TextRunnerToken> prompt,
                                const CancellationCheck& is_cancelled = {});
  /// Copies the live state that ends with `frontier`, as the next turn of its
  /// conversation has to before it reads on. For the time between two turns.
  /// False when that state is no longer live or the copy was refused.
  bool SaveFrontier(std::vector<TextRunnerToken> frontier);
  /// Lets the runner get ready for the next turn (TextModelRunner).
  void PrepareNextTurn(const std::function<bool()>& stop);
  /// Longest RAM-retained prefix of prompt that Acquire could reuse, without
  /// leasing a state. An upper bound: Acquire may still prefer a shorter one.
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const TextRunnerToken> prompt,
      const TextPromptContext* context) const;
  /// A disk job is still writing a prefix of prompt much deeper than any
  /// restorable checkpoint; admission may wait for it instead of prefilling.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const TextRunnerToken> prompt, const TextPromptContext* context,
      std::uint64_t checkpoint_id = 0) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Build output constraints and attach server-authored instructions as framing,
/// preserving client message content and the model's native prompt layout.
/// Throws `std::invalid_argument` when a logit bias names a token the model
/// does not have.
void CheckLogitBias(const TextModelRunner& runner,
                    const sampling::SamplingConfig& sampling);
[[nodiscard]] std::optional<ChatRequest> ConstrainChatRequest(
    const ChatRequest& request, const TextModelRunner& runner,
    sampling::SamplingConfig* sampling,
    std::optional<sampling::JsonConstraint::ToolFormat>* tool_format = nullptr);

/// How the reply to `request` marks thought and answer. `initial` is where the
/// prompt leaves off.
[[nodiscard]] ReplySpans ReplySpansFor(
    const TextModelRunner& runner, const ChatRequest& request,
    TextGenerationBackend::InitialOutputState initial);

/// LLAMA: render a llama chat prompt by concatenating message content
/// and framing_suffix (which carries structured-output instructions, as the
/// Qwen template does). Llama has no tool template, so a request carrying
/// tools is refused (nullopt) instead of silently dropped while the Qwen
/// tool grammar constrains sampling. When `spans` is non-null, each
/// message.content range (not framing_suffix) is recorded as a client-text
/// span for SR-03 control-token protection.
[[nodiscard]] std::optional<std::string> LlamaRenderPrompt(
    const ChatRequest& request, std::vector<core::TextSpan>* spans = nullptr);

/// SUPERROC_CANONICAL_CACHE=1: a finished or cancelled request leaves only
/// the state its prompt pass produced, so the next request reads the reply's
/// tokens as prompt (see TextRunnerPool::Request::Commit). Read once from the
/// environment.
[[nodiscard]] bool SuperrocCanonicalCache();

/// SUPERROC_CANONICAL_CACHE=1: a finished or cancelled request leaves only
/// the state its prompt pass produced, so the next request reads the reply's
/// tokens as prompt (see TextRunnerPool::Request::Commit). Read once from the
/// environment.
[[nodiscard]] bool SuperrocCanonicalCache();

/// LLAMA: llama pieces from TokenText join with a leading space that
/// Decode() strips, so streamed/final text built from pieces is not the
/// Decode() the incremental_text_is_exact flag claims. Report false for
/// llama so the scheduler recomputes Decode().
[[nodiscard]] inline bool RunnerIncrementalTextIsExact(bool is_llama) noexcept {
  return !is_llama;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_TEXT_MODEL_RUNNER_HPP_
