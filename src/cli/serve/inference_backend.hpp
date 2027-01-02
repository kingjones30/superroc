#ifndef SUPERROC_SERVER_INFERENCE_BACKEND_HPP_
#define SUPERROC_SERVER_INFERENCE_BACKEND_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace superroc::hip {
class QwenGpuModel;
}

namespace superroc::models::deepseek_v4_flash {
class Model;
}

namespace superroc::models::qwen38_flash_next {
class Model;
}

// Raon-1 mini (raon1): the engine has only a ROCm backend, so the loader is
// declared under the HIP guard below.
namespace superroc::models::raon1 {
class Model;
}

// Hy4 Flash (hy_v4_flash): ROCm only as well.
namespace superroc::models::hy4_flash {
class Hy4FlashModel;
class Hy4Drafter;
}  // namespace superroc::models::hy4_flash

// NemoChonk (nemochonk): the device-resident engine is built under the HIP
// guard, like Raon-1's.
namespace superroc::models::nemochonk {
class Model;
}

// Ling-3.0-flash (bailingmoe3). Deliberately NOT HIP-guarded: the CPU
// reference backend is a complete implementation, so `superroc serve` can serve
// Ling in a CPU-only build as well.
namespace superroc::models::ling3 {
class Model;
}  // namespace superroc::models::ling3

namespace superroc::models::ling3::vision {
class VisionTower;
}

namespace superroc::models::inkling2::vision {
class Encoder;
}

namespace superroc::tokenization {
class QwenTokenizer;
}

namespace superroc::server {
class Gemma4TextRunner;

enum class TextSpeculativeBackend : std::uint8_t {
  kDisabled,
  kDFlash,
  kDSpark,
  kMtp,            ///< Qwen MTP draft block
  kDFlash2Mtp,     ///< DFlash2 and the MTP head on one server, chooser per step
  kDFlash2DSpark,  ///< Inkling 2, choose once per request
};

struct TextSpeculativeConfig {
  TextSpeculativeBackend backend{TextSpeculativeBackend::kDisabled};
  std::string draft_model_path;
  /// MTP sidecar (optional in kDFlash2Mtp) or the required DSpark file
  /// for Inkling 2 in kDFlash2DSpark mode.
  std::string second_draft_model_path;
  std::uint32_t max_draft_tokens{7};
  /// The draft length was not given: the backend may use the default of the
  /// drafter it loads instead of max_draft_tokens.
  bool default_draft_tokens{false};
  /// The probability a draft needs to be verified, where the model family has a
  /// default of its own; the block kind's default otherwise.
  std::optional<float> draft_gate;
  std::uint32_t min_draft_tokens{1};
  speculative::DFlashDraftPolicy dflash_policy{
      speculative::DFlashDraftPolicy::kAdaptive};
  bool prompt_lookup{false};
  /// Neither --prompt-lookup nor --no-prompt-lookup was given: copies go with
  /// a draft model wherever the family checks both in one pass, and in some
  /// families also with a file that came without one.
  bool default_prompt_lookup{false};
  /// No speculative option was given. A dense Qwen file that carries its own
  /// MTP block then drafts with it; any other model stays without a drafter.
  bool automatic{false};
  /// Stop drafting once the committed target position reaches this bound;
  /// 0 = unlimited.
  std::uint32_t draft_max_context{0};
  /// Only kDFlash2DSpark sets a positive switch point.
  std::uint32_t dspark_threshold{0};
  /// SUPERROC_G4_DRAFT_AUTO=1 (gemma4, --speculative dflash2): load BOTH
  /// drafters (--dflash-model and --mtp-model, the latter in
  /// auto_mtp_model_path); every request starts on DFlash2 and switches to
  /// MTP for the rest of the request when the runner's draft_auto rule
  /// fires. Off by default.
  bool draft_auto{false};
  std::string auto_mtp_model_path;
};

struct TextDiskCacheConfig {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  /// Zero selects the automatic host RAM budget after session allocation.
  std::size_t staging_capacity_bytes{0};
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
  /// The pair's second (MTP) artifact; only the pair identity reads it.
  std::string second_draft_model_artifact_fingerprint;
  /// Ling-3: the vision sidecar loaded with --mmproj; only its identity reads
  /// it.
  std::string vision_artifact_fingerprint;
  /// The directory was chosen by the --cache-disk default ("auto"), so a
  /// family without a disk tier warns and continues in RAM instead of
  /// failing the load.
  bool automatic{false};
  /// See TextRunnerDiskCacheOptions::automatic_room_bytes.
  std::optional<std::uint64_t> automatic_room_bytes{};
};

/// Thread-safe HTTP inference facade over shared immutable GPU model resources
/// and a bounded pool of request-owned executor sessions.
class InferenceBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  using TextGenerationBackend::start_chat;

  InferenceBackend();
  ~InferenceBackend() override;

  InferenceBackend(const InferenceBackend&) = delete;
  InferenceBackend& operator=(const InferenceBackend&) = delete;
  InferenceBackend(InferenceBackend&&) = delete;
  InferenceBackend& operator=(InferenceBackend&&) = delete;

  /// Loads weights from a GGUF file. Returns false and sets *error on failure.
  /// `session_count` 0: two where the whole context fits twice with memory to
  /// spare and the family can, else one.
  bool load(const std::string& model_path, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            const std::string& vision_model_path = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const std::string& voice_dir = {});

#if defined(ENGINE_ENABLE_HIP)
  /// Installs a previously loaded model without duplicating mapped weights.
  bool load(
      std::shared_ptr<const hip::QwenGpuModel> model, std::string* error,
      std::uint32_t max_context = 0, std::size_t session_count = 1,
      TextPrefillPolicy prefill_policy = {},
      TextSchedulerPolicy scheduler_policy = {},
      TextSpeculativeConfig speculative_config = {},
      TextDiskCacheConfig disk_cache_config = {},
      TextRunnerRamCacheOptions ram_cache_config = {},
      std::shared_ptr<models::inkling2::vision::Encoder> inkling_vision = {});

  /// Installs a previously loaded DeepSeek model with request-owned sessions.
  bool load(std::shared_ptr<models::deepseek_v4_flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded Qwen3.8-Flash-Next model with
  /// request-owned sessions, the model's tokenizer, and host-memory
  /// continuation snapshots.
  bool load(std::shared_ptr<models::qwen38_flash_next::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded Raon-1 mini model with the shared Qwen
  /// tokenizer built from the same GGUF. Serial plan, live continuation reuse,
  /// no snapshots: DFlash is not wired into serve yet.
  bool load(std::shared_ptr<models::raon1::Model> model,
            std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Hy4 Flash model with the shared Qwen
  /// tokenizer built from the same GGUF. `drafter` is the DFly2.1 sidecar
  /// (--speculative dflash2 --dflash-model), null for plain serving.
  bool load(std::shared_ptr<models::hy4_flash::Hy4FlashModel> model,
            std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
            std::string model_name, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            std::shared_ptr<models::hy4_flash::Hy4Drafter> drafter = nullptr);
  /// Installs a previously loaded NemoChonk model with the shared Qwen
  /// tokenizer built from the same GGUF. Serial plan, live continuation reuse,
  /// no snapshots and no persistence: the family's device engine cannot
  /// serialize a session.
  bool load(std::shared_ptr<models::nemochonk::Model> model,
            std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs the Gemma 4 engine (its own GPU engine, not the Qwen loader)
  /// with the shared Qwen tokenizer built from the same GGUF. Serial plan,
  /// one session state built into the engine, live continuation reuse and
  /// RAM snapshots; no draft backend and no disk persistence.
  bool load(std::shared_ptr<server::Gemma4TextRunner> runner,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
#endif

  /// Installs a previously loaded Ling-3.0-flash (bailingmoe3) model with
  /// request-owned sessions and the model's own tokenizer and chat template.
  /// Serial plan only: Ling's KDA recurrence is token-sequential in the fork.
  bool load(
      std::shared_ptr<models::ling3::Model> model, std::string* error,
      std::uint32_t max_context = 0, std::size_t session_count = 1,
      TextPrefillPolicy prefill_policy = {},
      TextSchedulerPolicy scheduler_policy = {},
      TextSpeculativeConfig speculative_config = {},
      TextDiskCacheConfig disk_cache_config = {},
      TextRunnerRamCacheOptions ram_cache_config = {},
      std::shared_ptr<models::ling3::vision::VisionTower> vision_tower = {});

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const override;
  [[nodiscard]] std::shared_ptr<ScoredTexts> scored_texts() const override;
  [[nodiscard]] bool ready() const override;
  [[nodiscard]] bool device_lost() const override;
  [[nodiscard]] bool supports_images() const override;
  [[nodiscard]] std::vector<std::string> voices() const override;
  // Called after listen succeeds, before accepting any requests.
  void preload_voices();
  [[nodiscard]] bool supports_audio_input() const override;
  [[nodiscard]] bool joins_chat_parts() const override;
  [[nodiscard]] std::string model_path() const override;
  [[nodiscard]] std::string build_info() const override;
  [[nodiscard]] SamplingDefaults sampling_defaults() const override;
  [[nodiscard]] std::uint32_t max_context() const override;
  /// How many requests can be written at once.
  [[nodiscard]] std::size_t session_count() const;
  [[nodiscard]] std::vector<SessionState> session_states() const override;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override;
  [[nodiscard]] bool format_starts_reply(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::string> response_format_refusal(
      const ChatRequest& request) const override;
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override;
  [[nodiscard]] bool muse_channel_parse() const override;
  [[nodiscard]] bool lfm2_pythonic_tools() const override;
  [[nodiscard]] bool unconstrained_native_tools() const override;  // Ling3
  [[nodiscard]] bool inkling_block_parse() const override;         // Inkling 2
  [[nodiscard]] bool gemma4_channel_parse() const override;        // Gemma 4
  [[nodiscard]] bool nemochonk_parse() const override;             // NemoChonk
  [[nodiscard]] std::string speculative_status() const override;
  /// The draft length the loaded drafter uses when it chose it itself (a
  /// model file's own MTP block, or no --draft-tokens); zero otherwise.
  [[nodiscard]] std::uint32_t speculative_draft_limit() const;
  void set_model_id(const std::string& model_id);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  void set_reasoning_defaults(const ReasoningOptions& reasoning);

  /// Plain text completion (no chat framing).
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling,
                  const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true) override;

  /// Framed chat conversation; returns the assistant reply.
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) override;

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      bool stream_output = false) override;

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true) override;

  std::shared_ptr<GenerationRequest> start_tokens(
      std::vector<std::uint32_t> prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true) override;

  /// Runs one short greedy generation through the normal request path, so
  /// the first real request does not pay the first-use costs (kernel code,
  /// decode graphs, draft buffers, fresh scratch pages). It is a raw-text
  /// prompt that reuses nothing, leaves no state behind and is not a request
  /// in the metrics. Returns the tokens generated; zero when no text model
  /// that runs through the scheduler is loaded. `is_cancelled` is asked between
  /// two passes and ends it there.
  std::size_t warm_up(std::size_t max_tokens,
                      const CancellationCheck& is_cancelled = {});

  /// Reads long prompts and generates a token of each, through the same request
  /// path: wide prompt passes and a drafter's context conditioning have
  /// first-touch costs that the short warm-up does not reach. Like that one it
  /// reuses nothing, leaves no state behind and is not a request in the
  /// metrics. No `lengths`: those that the loaded family asks for. Returns the
  /// tokens read; zero when the family asks for none or no scheduler-backed
  /// model is loaded.
  std::size_t warm_up_long(std::vector<std::size_t> lengths,
                           const CancellationCheck& is_cancelled = {});

  /// Builds the process-wide word-ban token set once, so process start logs the
  /// per-word token counts before serving. No-op when the ban is unset.
  void WarmReasoningCaches();

  Result chat(const std::vector<tokenization::ChatMessage>& messages,
              std::size_t max_tokens, const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {});

  /// Token count of raw text (no generation).
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override;

  /// Prompt tokens of a chat request as generation would prepare them.
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override;

  [[nodiscard]] std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text, bool add_special) const override;
  [[nodiscard]] std::optional<std::string> detokenize(
      std::span<const std::uint32_t> tokens) const override;
  [[nodiscard]] std::optional<std::string> render_chat_prompt(
      const ChatRequest& request) const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_INFERENCE_BACKEND_HPP_
