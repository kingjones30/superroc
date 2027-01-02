#include "src/cli/serve/inference_backend.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/generated_history.hpp"
#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/glimmer_prompt.hpp"
#include "src/cli/serve/glimmer_thought_end.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/nanbeige_chat.hpp"
#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/shared_prefix.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/cli/serve/thought_log.hpp"
#include "src/core/amd/target.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/layer_placement.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/model_family.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/draft_capabilities.hpp"
#include "src/core/speculative/draft_route.hpp"
#include "src/core/unified_memory.hpp"
#include "src/models/flint/flint_chat.hpp"
#include "src/models/flint/flint_state.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/glimmer/glimmer_profile.hpp"
#include "src/models/glimmer/vision/prompt.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/inkling2/vision/encoder.hpp"
#include "src/models/inkling2/vision/image_rows.hpp"
#include "src/models/inkling2/vision/prompt.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"
#include "src/models/maker_model.hpp"
#include "src/models/minicpm5/minicpm5_chat.hpp"
#include "src/models/north/north_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/hip/qw_npu.hpp"
#include "src/models/qwen/vision/image_cache.hpp"
#include "src/npu/serve_status.hpp"

// Ling-3.0-flash (bailingmoe3). Outside the HIP guard on purpose: the package's
// CPU reference backend is a complete implementation, and the bailingmoe3
// branch below is reached in CPU-only builds too, so these types must be
// visible there.
#include "src/cli/serve/ling3_text_runner.hpp"
#include "src/models/ling3/engine.hpp"
#include "src/models/ling3/mtp_gpu.hpp"
#include "src/models/ling3/tokenizer.hpp"
#include "src/models/ling3/vision_tower.hpp"
#include "src/models/ling3/weights.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/core/canonical.hpp"
#include "src/core/env.hpp"
#include "src/core/hip/committed_backing.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"  // Slot sets.
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"    // codes.
#include "src/core/speculative/alternating_draft_backend.hpp"
#include "src/core/speculative/lookup_draft_backend.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/inkling2/dspark/dspark_backend.hpp"
#include "src/models/llama/spm_tokenizer.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/mtp/kat_mtp_pmin.hpp"  // KAT-MTP:
#include "src/models/qwen/hip/mtp/snapshot_guard.hpp"  // draft/target position check.
#include "src/models/qwen/moe/dispatch.hpp"            // KAT:
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "src/models/qwen/qwen_fp4_f16_gate.hpp"
#include "src/models/qwen/state.hpp"  // KAT:
// Raon-1 mini: the engine exists only in the ROCm build, so the runner and its
// loader are HIP-guarded like the other GPU-only families.
#include "src/cli/serve/gemma4_text_runner.hpp"
#include "src/cli/serve/hy4_text_runner.hpp"
#include "src/cli/serve/nemochonk_text_runner.hpp"
#include "src/cli/serve/raon1_text_runner.hpp"
#include "src/cli/serve/spoken_audio.hpp"
#include "src/models/gemma4/hip/gemma4_engine.hpp"
#include "src/models/hy4_flash/engine.hpp"
#include "src/models/minicpmo/media.hpp"
#include "src/models/minicpmo/prompt.hpp"
#include "src/models/minicpmo/voice.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/mtp_defaults.hpp"
#include "src/models/raon1/engine.hpp"
#endif

namespace superroc::server {

// A selected token ends the turn only when the request admits EOS and the token
// is one of the model's stop tokens. The engine stops there itself and the stop
// is reported by the engine, so this stays per-request state.
template<typename State, typename Tokens>
bool EndsTurn(const State& state, const Tokens& tokens, int token) {
  return state.stop_at_eos() && tokens.IsStopToken(token);
}

namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// Both paired routes use the same family gate. Individual loaders retain
// their existing artifact checks, automatic choices and refusal messages.
[[nodiscard]] bool ValidatePairedDraft(const TextSpeculativeConfig& config,
                                       std::string_view architecture,
                                       std::string* error) {
  using Backend = TextSpeculativeBackend;
  using Route = speculative::DraftRoute;
  if (config.backend != Backend::kDFlash2DSpark &&
      config.backend != Backend::kDFlash2Mtp)
    return true;
  const auto route = config.backend == Backend::kDFlash2DSpark
                         ? Route::kDFlash2DSpark
                         : Route::kDFlash2Mtp;
  const auto issue = speculative::ValidateDraftRoute(
      route, speculative::DraftCapabilitiesFor(architecture),
      config.dspark_threshold, config.prompt_lookup);
  if (issue.empty())
    return true;
  SetError(error, std::string(architecture) + ": " + std::string(issue));
  return false;
}

#if defined(ENGINE_ENABLE_HIP)
// The FP4 slot refusal counter in the server log, at load
// end and at shutdown. A refusal falls back to the eager kernels (a valid
// result from the same weights), so the counter is the operator's only sign
// that a set was under-provisioned or a registration dropped.
void LogFp4SlotRefusals(const char* phase) {
  std::fprintf(stderr, "SUPERROC_FP4_SLOTS phase=%s refusals=%lu\n", phase,
               superroc_fp4_slot_refuse_count());
}
#endif

#if defined(ENGINE_ENABLE_HIP)

/// The Gemma 4 MTP drafter with its shortlist head: a draft step scores the
/// common vocabulary rows and returns to the whole head while the text keeps
/// leaving them. Only the speed depends on it, the target verifies every
/// token. SUPERROC_G4_DRAFT_SHORTLIST=0 always scores the whole head.
std::unique_ptr<models::gemma4::gpu::MtpGpu> LoadGemma4Drafter(
    const std::string& path, std::uint32_t max_context, std::string* error) {
  auto drafter = models::gemma4::gpu::MtpGpu::Load(path, max_context, error);
  const char* env = core::GetEnv("SUPERROC_G4_DRAFT_SHORTLIST");
  const bool shortlist = env == nullptr || std::string_view(env) != "0";
  if (drafter != nullptr && shortlist &&
      !drafter->SetShortlist(
          models::gemma4::DraftHeadRows(drafter->config().vocab_size), error)) {
    return nullptr;
  }
  return drafter;
}

bool ValidNemoDraft(const TextSpeculativeConfig& config, std::string* error) {
  if (config.backend == TextSpeculativeBackend::kDisabled &&
      !config.prompt_lookup)
    return true;
  if (config.backend == TextSpeculativeBackend::kMtp &&
      config.draft_model_path.empty() &&
      config.second_draft_model_path.empty() && !config.prompt_lookup &&
      config.min_draft_tokens == 1 &&
      (config.default_draft_tokens ||
       (config.max_draft_tokens >= 1 && config.max_draft_tokens <= 7)))
    return true;
  if (error)
    *error = "nemochonk supports embedded MTP only, depth 1..7";
  return false;
}

// Target-only copied tokens verified one row at a time, on request. Without
// the switch, prompt lookup on Inkling 2 uses the multi-row verify pass.
[[nodiscard]] bool InklingSerialLookup(const TextSpeculativeConfig& config) {
  const char* enable = core::GetEnv("SUPERROC_INK_LOOKUP_SERIAL");
  return enable && std::string_view(enable) == "1" && config.prompt_lookup &&
         config.backend == TextSpeculativeBackend::kDisabled &&
         config.draft_model_path.empty() &&
         config.second_draft_model_path.empty();
}

// KAT-MTP: /health summary of the speculative draft configuration. The MTP
// draft head reports lossless sampled proposals, so sampled
// (temperature > 0), penalized and constrained requests keep drafting;
// /health states that instead of leaving it silent.
[[nodiscard]] std::string SpeculativeStatus(const TextSpeculativeConfig& config,
                                            bool moe_block) {
  if (config.backend == TextSpeculativeBackend::kMtp) {
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer),
                  "mtp depth=%u p_min=%.2f sampled_requests=draft",
                  config.max_draft_tokens,
                  static_cast<double>(config.draft_gate.value_or(
                      hip::MtpEffectivePMin(moe_block))));
    return buffer;
  }
  if (config.backend == TextSpeculativeBackend::kDFlash)
    return config.draft_max_context > 0
               ? "dflash2 draft_max_context=" +
                     std::to_string(config.draft_max_context)
               : "dflash2";
  if (config.backend == TextSpeculativeBackend::kDSpark)
    return "dspark";
  if (config.backend == TextSpeculativeBackend::kDFlash2DSpark)
    return "dflash2+dspark dspark_threshold=" +
           std::to_string(config.dspark_threshold);
  if (config.backend == TextSpeculativeBackend::kDFlash2Mtp)
    return "dflash2+mtp";
  return {};
}

struct QwenImageContext final : TextPromptContext {
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

// Inkling 2 vision: the prompt tokens live in
// TextPreparedPrompt; the context carries the encoded image rows and the slot
// map the prefill walk feeds through SetInklingPromptRows. Rows are host
// floats, slot-major in slot order, `hidden` floats per token. The cache
// identity is SHA-256 over a version literal, the tower width, and per image
// the slot placement plus the decoded RGB pixels; cache_prefixes holds one
// entry per slot start with the digest of the images strictly before it, so a
// different image stops reuse at its slot while the same image and text reuse
// fully. The text before the first image has no identity: a chat that gets its
// first image goes on from what it was without one.
struct InklingImageContext final : TextPromptContext {
  std::vector<float> rows;
  std::uint32_t hidden{0};
  struct Slot {
    std::uint32_t pos_begin{0};
    std::uint32_t n_tokens{0};
    std::uint32_t row_begin{0};
  };
  std::vector<Slot> slots;
};

// Identity version for InklingImageContext: bump when the tower, the
// preprocessor inputs, or the placement hashing changes.
inline constexpr std::string_view kInklingVisionIdentityVersion = "inkling2v2";

// The rows of the pictures read last, most recent first. A client sends every
// picture of a chat again with each message; the tower need not see it again.
// Not thread safe: the lock of the tower guards it.
class InklingRowsCache {
public:
  using Key = std::array<std::uint8_t, 32>;
  using Rows = std::shared_ptr<const models::inkling2::vision::Encoder::Output>;

  [[nodiscard]] Rows Find(const Key& key) {
    const auto found =
        std::ranges::find(entries_, key, &std::pair<Key, Rows>::first);
    if (found == entries_.end())
      return nullptr;
    entries_.splice(entries_.begin(), entries_, found);
    return found->second;
  }
  void Keep(const Key& key, Rows rows) {
    bytes_ += Bytes(rows);
    entries_.emplace_front(key, std::move(rows));
    while (bytes_ > kCapacityBytes && entries_.size() > 1) {
      bytes_ -= Bytes(entries_.back().second);
      entries_.pop_back();
    }
  }

private:
  // Some seven pictures of the largest size, or hundreds of small ones.
  static constexpr std::size_t kCapacityBytes = std::size_t{256} << 20;
  [[nodiscard]] static std::size_t Bytes(const Rows& rows) {
    return rows->data.size() * sizeof(float);
  }
  std::list<std::pair<Key, Rows>> entries_;
  std::size_t bytes_{0};
};

// Muse-Glimmer images: the rendered prompt with its placeholder runs and each
// image's preprocessed graph inputs. The rows are encoded lazily by the
// executor at the first prefill over the placeholders. Cache identity is
// SHA-256 over a version literal, the projector type, and per image the
// placeholder offset, the merged token count, the resized grid and the
// normalised pixels; cache_prefixes holds one entry per image start with the
// digest of the images strictly before it, so a different image stops reuse
// at its placeholders while the same image and text reuse fully. The text
// before the first image has no identity, as above.
struct GlimmerImageContext final : TextPromptContext {
  std::shared_ptr<const models::glimmer::vision::Prompt> prompt;
};

// Identity version for GlimmerImageContext: bump when the tower, the
// preprocessor inputs, or the identity hashing changes.
inline constexpr std::string_view kGlimmerVisionIdentityVersion = "glimmerv1";

tokenization::ChatTemplateOptions QwenChatOptions(const ChatRequest& request,
                                                  std::uint32_t max_context,
                                                  MakerModel maker) {
  auto options = tokenization::ResolveChatOptions(
      MakerProfileOf(maker), request.reasoning, request.add_vision_id);
  options.require_tool_call =
      request.tool_choice == ChatRequest::ToolChoice::kRequired;
  // The rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  options.max_image_tokens = max_context;
  options.tool_cycle_reminder = request.tool_cycle_reminder;
  options.continue_final_message = request.continue_final_message;
  if (options.continue_final_message)
    options.add_generation_prompt = false;
  if (request.response_format)
    options.json_schema_json = request.response_format->schema();
  return options;
}

std::size_t CountQwenImagePromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    MakerModel maker) {
  const auto options = QwenChatOptions(request, max_context, maker);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  // Reuse generation's CPU image preparation, including resize, token
  // expansion and projector validation. Counting does not encode images on
  // the GPU or admit the prompt to an execution context. Keep only the shared
  // layout's signed position limit so oversized prompts can still be sized.
  return models::qwen::vision::Prepare(
             tokenizer, request.messages, tools, options,
             encoder ? encoder->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max(),
             request.cache_prompt ? &image_cache : nullptr)
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    MakerModel maker,
    const std::shared_ptr<models::minicpmo::Media>& media = {}) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context, maker);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      media && has_images
          ? media->Prepare(tokenizer, request.messages, tools, options,
                           max_context, request.cache_prompt)
          : models::qwen::vision::Prepare(
                tokenizer, request.messages, tools, options,
                encoder && has_images ? encoder->identity()
                                      : std::string_view{},
                max_context, request.cache_prompt ? &image_cache : nullptr));
  if (has_images && !media && Logger::Enabled(LogLevel::kDebug)) {
    const auto stats = image_cache.GetStats();
    Logger::LogFormatted(LogLevel::kDebug, "vision",
                         "event=image_cache enabled=%d entries=%zu "
                         "pixel_bytes=%zu encoded_bytes=%zu "
                         "hits=%zu misses=%zu evictions=%zu",
                         static_cast<int>(request.cache_prompt), stats.entries,
                         stats.pixel_bytes, stats.encoded_bytes, stats.hits,
                         stats.misses, stats.evictions);
  }
  if (request.reply_rows) {
    auto bos = tokenizer.FindVocabToken("<|tts_bos|>");
    auto eos = tokenizer.FindVocabToken("<|tts_eos|>");
    if (!bos || !eos || prompt->images.empty())
      throw std::invalid_argument("The model lacks spoken prompt support.");
    // The first media block is the voice recording. Include its closing
    // marker and only the fixed style text that survived tokenization
    // unchanged (a trailing token may merge with the client's newline).
    const auto& recording = prompt->images.front().grid;
    std::size_t prefix = recording.offset + recording.width + 1;
    if (request.spoken && !request.spoken->read_aloud) {
      for (const auto id : tokenizer.Encode(models::minicpmo::kVoiceStyle)) {
        if (prefix >= prompt->tokens.size() || prompt->tokens[prefix] != id)
          break;
        ++prefix;
      }
    }
    prompt->stable_prefix_tokens = request.cache_prompt ? prefix : 0;
    request.reply_rows->end = *eos;
    prompt->tokens.push_back(*bos);
  }
  const auto cache_prefix = prompt->stable_prefix_tokens;
  if (prompt->images.empty())
    return {std::move(prompt->tokens), {}, cache_prefix};
  if (!encoder && !media)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  auto context = std::make_shared<QwenImageContext>();
  context->reply_rows = request.reply_rows;
  context->cache_identity = prompt->cache_identity;
  for (const auto& image : prompt->images) {
    const auto identity = prompt->IdentityForPrefix(image.grid.offset);
    context->cache_prefixes.push_back({image.grid.offset - (media ? 1U : 0U),
                                       {identity.begin(), identity.end()}});
  }
  context->prompt = prompt;
  return {prompt->tokens, std::move(context), cache_prefix};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

// Hash the sidecar and upload its weights while the model loads, before the
// runner claims state capacity and the RAM cache is sized. Otherwise the first
// image request hashes the whole sidecar in its queue time and uploads the
// weights in its prefill, after admission and the cache were sized without
// them.
void PrepareVision(
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder) {
  if (!encoder)
    return;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info("loader",
               "event=vision_prepared resident_bytes=" +
                   std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
                   std::to_string(Milliseconds(hashed - started).count()) +
                   " upload_ms=" +
                   std::to_string(Milliseconds(uploaded - hashed).count()) +
                   " device_heap_free_bytes=" + std::to_string(heap_free) +
                   " " + Logger::MemoryStatus());
}

// Same early upload for the Muse-Glimmer clip sidecar: the projector's
// dequantised weights must be counted before state capacity and the RAM cache
// are sized.
void PrepareVision(
    const std::shared_ptr<models::glimmer::vision::Encoder>& encoder) {
  if (!encoder)
    return;
  const auto started = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Glimmer vision sidecar: ") +
        e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info("loader",
               "event=vision_prepared projector=" +
                   std::string(encoder->IsGlimmer15() ? "muse-glimmer-1.5"
                                                      : "muse-glimmer") +
                   " resident_bytes=" +
                   std::to_string(encoder->ResidentBytes()) + " upload_ms=" +
                   std::to_string(Milliseconds(uploaded - started).count()) +
                   " device_heap_free_bytes=" + std::to_string(heap_free) +
                   " " + Logger::MemoryStatus());
}

constexpr std::string_view kDeepSeekStateAbi =
    "deepseek-v4-flash-" SUPERROC_COMPILED_TARGET "-state-v4";
constexpr std::array<std::uint8_t, 8> kQwenPersistentSnapshotMagic = {
    'G', 'Q', 'W', 'R', 'U', 'N', '0', '1'};
constexpr std::uint32_t kQwenPersistentPayloadVersion = 3;
constexpr std::size_t kQwenMaxResumeTokens = 9;
constexpr std::size_t kQwenPersistentSnapshotHeaderBytes = 112;
constexpr std::uint32_t kQwenPersistentSpeculativeFlag = 1U << 0U;
constexpr std::uint32_t kQwenPersistentPendingTokenFlag = 1U << 1U;

constexpr std::string_view QwenStateAbi(bool speculative,
                                        bool fp16_attention_kv,
                                        bool bf16_recurrent_state) noexcept {
  if (bf16_recurrent_state) {
    if (speculative) {
      return fp16_attention_kv ? "qwen-" SUPERROC_COMPILED_TARGET
                                 "-dflash-state-v4-fp16-kv-bf16-recurrent"
                               : "qwen-" SUPERROC_COMPILED_TARGET
                                 "-dflash-state-v4-fp32-kv-bf16-recurrent";
    }
    return fp16_attention_kv ? "qwen-" SUPERROC_COMPILED_TARGET
                               "-state-v3-fp16-kv-bf16-recurrent"
                             : "qwen-" SUPERROC_COMPILED_TARGET
                               "-state-v3-fp32-kv-bf16-recurrent";
  }
  if (speculative) {
    return fp16_attention_kv
               ? "qwen-" SUPERROC_COMPILED_TARGET "-dflash-state-v3-fp16-kv"
               : "qwen-" SUPERROC_COMPILED_TARGET "-dflash-state-v3-fp32-kv";
  }
  return fp16_attention_kv
             ? "qwen-" SUPERROC_COMPILED_TARGET "-state-v2-fp16-kv"
             : "qwen-" SUPERROC_COMPILED_TARGET "-state-v2-fp32-kv";
}

// Q8_0-block KV snapshots carry int8 + fp16 scales instead of f16 planes, so
// they need their own state ABI: an f16/fp32-named ABI must never describe an
// int8 cache entry.
constexpr std::string_view QwenStateAbi(bool speculative,
                                        hip::QwenKvCacheStorage kv_storage,
                                        bool bf16_recurrent_state) noexcept {
  if (kv_storage != hip::QwenKvCacheStorage::kInt8) {
    return QwenStateAbi(speculative,
                        kv_storage == hip::QwenKvCacheStorage::kFp16,
                        bf16_recurrent_state);
  }
  if (bf16_recurrent_state) {
    return speculative ? "qwen-" SUPERROC_COMPILED_TARGET
                         "-dflash-state-v3-int8-kv-bf16-recurrent"
                       : "qwen-" SUPERROC_COMPILED_TARGET
                         "-state-v2-int8-kv-bf16-recurrent";
  }
  return speculative ? "qwen-" SUPERROC_COMPILED_TARGET
                       "-dflash-state-v3-int8-kv"
                     : "qwen-" SUPERROC_COMPILED_TARGET "-state-v2-int8-kv";
}

// LFM2: a DSpark session carries draft state a plain session cannot
// resume, so its state ABI names the drafter exactly as QwenStateAbi does.
constexpr std::string_view Lfm2StateAbi(bool speculative,
                                        bool fp16_attention_kv) noexcept {
  if (speculative) {
    return fp16_attention_kv ? "lfm2-" SUPERROC_COMPILED_TARGET
                               "-dflash-state-v2-fp16-kv-conv"
                             : "lfm2-" SUPERROC_COMPILED_TARGET
                               "-dflash-state-v1-fp32-kv-conv";
  }
  return fp16_attention_kv
             ? "lfm2-" SUPERROC_COMPILED_TARGET "-state-v2-fp16-kv-conv"
             : "lfm2-" SUPERROC_COMPILED_TARGET "-state-v1-fp32-kv-conv";
}

constexpr std::string_view FlintStateAbi(bool glimmer_fp16_kv) noexcept {
  return glimmer_fp16_kv
             ? "flint-" SUPERROC_COMPILED_TARGET "-state-v1-fp32-kv-f16plane"
             : "flint-" SUPERROC_COMPILED_TARGET "-state-v1-fp32-kv";
}

// Compact ring KV state ABI: a sliding-window ring stores W rows in place,
// so its snapshots and disk cache files are not interchangeable with the
// older full-context layout.
constexpr std::string_view RingKvStateAbi(bool speculative) noexcept {
  return speculative ? "qwen-gfx1151-dflash-ring-state-v1-fp32-kv"
                     : "qwen-gfx1151-ring-state-v1-fp32-kv";
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) noexcept {
  return !config.directory.empty();
}

/// What the runner pool needs of the server's disk settings; nullopt without a
/// disk tier.
std::optional<TextRunnerDiskCacheOptions> RunnerDiskCache(
    TextDiskCacheConfig config) {
  if (!DiskCacheEnabled(config))
    return std::nullopt;
  return TextRunnerDiskCacheOptions{
      .directory = std::move(config.directory),
      .capacity_bytes = config.capacity_bytes,
      .staging_capacity_bytes = config.staging_capacity_bytes,
      .automatic = config.automatic,
      .automatic_room_bytes = config.automatic_room_bytes,
  };
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> DeepSeekCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view support_fingerprint,
    std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "DeepSeek disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=deepseek4\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=joyai-byte-bpe-v1\n"
           << "chat_template=" << models::deepseek_v4_flash::ChatTemplateId()
           << '\n'
           << "chat_template_reference_sha256="
           << models::deepseek_v4_flash::EncoderReferenceSha256() << '\n'
           << "state_abi=" << kDeepSeekStateAbi << '\n'
           << "payload_layout=ds4-rocm-v4-window128-continuation\n"
           // Cached frontiers also depend on the compiled numerical routes.
           << "numerics=ds4-scalar-verifier-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=deepseek4-compiled-v1\n"
           << "adapters=none\n";
  identity << "support_id=" << core::kGgufIdentityScheme << ':'
           << support_fingerprint << '\n'
           << "max_draft_tokens=" << max_draft_tokens << '\n'
           << "draft_policy=dspark-cost-v5-window128\n";
  // A cache written with the canonical cache holds other checkpoints, and
  // prompt rows from other kernel routes, than one written without it.
  if (::superroc::core::CanonicalCacheOn())
    identity << "prompt_cache=canonical-v1\n";
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

std::vector<std::uint8_t> QwenFlashNextCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view mtp_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::uint32_t decode_concurrency) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next disk cache requires an artifact fingerprint");
  }
  if (has_mtp && !IsSha256Hex(mtp_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact "
        "fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=qwen38-flash-next\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=qwen38-flash-next-rocm-session-v1\n"
           << "payload_layout=qfn-rocm-session-snapshot-v"
           << models::qwen38_flash_next::Session::kSnapshotPayloadVersion
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_mtp) {
    identity << "draft_backend=qfn-mtp-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << mtp_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_cost_concurrency=" << decode_concurrency << '\n';
  }
  // A cache written with the canonical cache holds other checkpoints, and
  // prompt rows from other kernel routes, than one written without it.
  if (::superroc::core::CanonicalCacheOn())
    identity << "prompt_cache=canonical-v1\n";
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

std::vector<std::uint8_t> QwenCompatibilityIdentity(
    std::string_view artifact_fingerprint,
    std::string_view draft_artifact_fingerprint, std::uint32_t max_context,
    const hip::QwenExecutionPolicy& execution_policy, bool speculative,
    const speculative::SpeculativeOptions& speculative_options, bool lfm2,
    bool flint, bool mtp, bool minicpm5 = false, bool north = false,
    bool pair = false, std::string_view second_draft_artifact_fingerprint = {},
    bool ring_kv = false, std::string_view moe_prompt_route = {}) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen disk cache requires an artifact fingerprint");
  }
  // Prompt lookup with no drafter has no draft artifact to name and no draft
  // state to persist.
  const bool lookup_only = speculative && !mtp && !pair &&
                           speculative_options.prompt_lookup &&
                           draft_artifact_fingerprint.empty();
  if (speculative && !lookup_only && !IsSha256Hex(draft_artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen DFlash disk cache requires a draft artifact fingerprint");
  }
  if (pair && !IsSha256Hex(second_draft_artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen pair disk cache requires both draft artifact fingerprints");
  }
  // LFM2: state ABI follows the KV storage, selected by the caller arch test.
  const std::string_view lfm2_state_abi =
      Lfm2StateAbi(speculative, execution_policy.UsesFp16AttentionKv());
  const std::string_view state_abi =
      ring_kv ? RingKvStateAbi(speculative)
      : flint ? FlintStateAbi(execution_policy.glimmer_fp16_kv)
      : lfm2  ? lfm2_state_abi
              : QwenStateAbi(speculative, execution_policy.kv_cache_storage,
                             execution_policy.UsesBf16RecurrentState());
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind="
           << (flint  ? std::string_view("flint")
               : lfm2 ? superroc::core::ModelFamilyArch(
                            superroc::core::ModelFamilyId::kLfm2Moe)
                      : std::string_view("qwen3.8"))
           << "\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template="
           << (north      ? "north-minicode-v1"
               : minicpm5 ? "minicpm5-chatml-think-v1"
               : flint    ? "flint-roles-v1"
               : lfm2     ? "lfm2-chatml-think-v1"
                          : "qwen38-reasoning-compiled-v3")
           << "\n"
           << "chat_template_reference_sha256="
           << (north      ? tokenization::kNorthChatTemplateSha256
               : minicpm5 ? tokenization::kMiniCpm5ChatTemplateSha256
               : flint    ? tokenization::kFlintChatTemplateSha256
               : lfm2
                   ? tokenization::QwenChatTemplate::Lfm2TemplateSha256()
                   : tokenization::QwenChatTemplate::OfficialTemplateSha256())
           << '\n'
           << "state_abi=" << state_abi << '\n'
           << "payload_layout="
           << (lfm2 ? "lfm2-" SUPERROC_COMPILED_TARGET "-live-prefix-v1"
                    : "qwen-" SUPERROC_COMPILED_TARGET "-live-prefix-v3")
           << "\n"
           // Older learned boundaries could keep logits from an earlier
           // prefix. Their payload has no readiness tag to distinguish them.
           << "checkpoint_frontier=complete-prefix-v1\n"
           << "numerics="
           << (lfm2 ? "lfm2-fp32-v1" : "qwen-bf16-fp32-prefill-v1") << "\n"
           << "rmsnorm=fused-square-sum-v1\n"
           << "prefill_attention=visible-causal-tail-v1\n"
           << "attention_split_min_context="
           << hip::detail::kSplitKDecodeAttentionMinContext << '\n'
           << "attention_split_count="
           << hip::detail::kSplitKDecodeAttentionMaxSplits << '\n'
           << "kv_storage="
           << (execution_policy.UsesInt8AttentionKv()   ? "int8"
               : execution_policy.UsesFp16AttentionKv() ? "fp16"
                                                        : "fp32")
           << '\n'
           << "recurrent_storage="
           << (execution_policy.UsesBf16RecurrentState() ? "bf16" : "fp32")
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=qwen-gguf-config-v1\n"
           << "adapters=none\n";
  if (speculative && pair) {
    // Per-request entries may hold a cold idle child, which per-step
    // cannot restore; the layouts do not mix.
    const char* pair_layout = speculative::PairChoiceIsPerRequest()
                                  ? "alternating-pair-v2"
                                  : "alternating-pair-v1";
    identity
        << "draft_backend=dflash2-mtp-" SUPERROC_COMPILED_TARGET "-v1\n"
        << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << draft_artifact_fingerprint << '\n'
        << "second_draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << second_draft_artifact_fingerprint << '\n'
        << "draft_state_layout=" << pair_layout << '\n'
        << "draft_policy="
        << speculative::DFlashDraftPolicyName(speculative_options.dflash_policy)
        << "-v3\n"
        << "draft_max_tokens=" << speculative_options.max_draft_tokens << '\n'
        << "draft_min_tokens=" << speculative_options.min_draft_tokens << '\n'
        << "draft_initial_tokens=" << speculative_options.initial_draft_tokens
        << '\n'
        << "draft_rolling_window=" << speculative_options.rolling_window << '\n'
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "draft_target_acceptance="
        << speculative_options.target_acceptance_rate << '\n'
        << "draft_adaptive="
        << (speculative_options.enable_adaptive_draft_length ? "true" : "false")
        << '\n'
        << "draft_batched_verification="
        << (speculative_options.use_batched_verification ? "true" : "false")
        << " prompt_lookup="
        << (speculative_options.prompt_lookup ? "true" : "false") << '\n'
        << "draft_target_verification=decode-equivalent-v1\n";
  }
  if (speculative && mtp && !pair) {
    identity << "draft_backend=mtp-" SUPERROC_COMPILED_TARGET "-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_artifact_fingerprint << '\n'
             << "draft_state_layout=mtp-kv-prefix-v1\n"
             << "draft_max_tokens=" << speculative_options.max_draft_tokens
             << '\n'
             << "draft_min_tokens=" << speculative_options.min_draft_tokens
             << '\n';
  }
  if (lookup_only) {
    identity << "draft_backend=prompt-lookup-v1\n"
             << "draft_state_layout=none\n";
  }
  if (speculative && !mtp && !pair && !lookup_only) {
    identity
        << "draft_backend=dflash2-" SUPERROC_COMPILED_TARGET "-v1\n"
        << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << draft_artifact_fingerprint << '\n'
        << "draft_state_layout=dflash-window-kv-and-frontier-v4\n"
        << "draft_policy="
        << speculative::DFlashDraftPolicyName(speculative_options.dflash_policy)
        << "-v3\n"
        << "draft_max_tokens=" << speculative_options.max_draft_tokens << '\n'
        << "draft_min_tokens=" << speculative_options.min_draft_tokens << '\n'
        << "draft_initial_tokens=" << speculative_options.initial_draft_tokens
        << '\n'
        << "draft_rolling_window=" << speculative_options.rolling_window << '\n'
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "draft_target_acceptance="
        << speculative_options.target_acceptance_rate << '\n'
        << "draft_adaptive="
        << (speculative_options.enable_adaptive_draft_length ? "true" : "false")
        << '\n'
        << "draft_batched_verification="
        << (speculative_options.use_batched_verification ? "true" : "false")
        << " prompt_lookup="
        << (speculative_options.prompt_lookup ? "true" : "false") << '\n'
        << "draft_target_verification=decode-equivalent-v1\n";
  }
  // The F16 prompt route leaves another state than the grouped one, so the two
  // do not continue each other's conversations.
  if (!moe_prompt_route.empty())
    identity << "moe_prompt=" << moe_prompt_route << '\n';
  // A cache written with the canonical cache holds other checkpoints, and
  // prompt rows from other kernel routes, than one written without it.
  if (::superroc::core::CanonicalCacheOn())
    identity << "prompt_cache=canonical-v1\n";
  if (const auto settings = ::superroc::npu::CacheSettings();
      !settings.empty()) {
    const auto* data = reinterpret_cast<const std::uint8_t*>(settings.data());
    identity << "npu_request_v1="
             << ::superroc::crypto::Sha256Hex({data, settings.size()}) << '\n';
  }
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("Qwen persistent snapshot header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
T GetLittleEndian(std::span<const std::uint8_t> source, std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("Qwen persistent snapshot header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

std::size_t CheckedPersistentAdd(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("Qwen persistent snapshot size overflows");
  }
  return left + right;
}

std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("Qwen persistent snapshot size overflows");
  }
  return static_cast<std::size_t>(value);
}

struct QwenRunnerStateHooks {
  virtual ~QwenRunnerStateHooks() = default;
  virtual void ArmTargetLogitsHook(const std::function<void()>* hook) = 0;
};

struct GpuMemory {
  std::size_t free_bytes{0};  // now, whatever the limit
  std::size_t total_bytes{0};
  std::size_t limit_bytes{0};  // SUPERROC_SESSION_MEMORY_MIB; 0 is none

  /// The limit is what decides, not the memory that is free.
  [[nodiscard]] bool Limited() const noexcept {
    return limit_bytes != 0 && limit_bytes < free_bytes;
  }
  [[nodiscard]] std::size_t UsableBytes() const noexcept {
    return Limited() ? limit_bytes : free_bytes;
  }
};

/// The address of the current device, as sysfs names it. Empty when unknown.
std::string CurrentPciAddress() {
  int device = -1;
  char bus[64] = {};
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetPCIBusId(bus, sizeof(bus), device) != hipSuccess)
    return {};
  return bus;
}

/// The GPU memory that is free now, and the most the sessions and their saved
/// prompt copies may use of it with SUPERROC_SESSION_MEMORY_MIB (a card shared
/// with other programs). Nothing when it cannot be read.
std::optional<GpuMemory> SessionGpuMemory() {
  GpuMemory memory;
  if (hipMemGetInfo(&memory.free_bytes, &memory.total_bytes) != hipSuccess)
    return std::nullopt;
  // The driver does not see what other programs take of a shared memory.
  if (!hip::RequiresLocalVram())
    memory.free_bytes = static_cast<std::size_t>(
        core::SharedMemoryFreeBytes(memory.free_bytes, CurrentPciAddress())
            .value_or(memory.free_bytes));
  if (const char* limit = core::GetEnv("SUPERROC_SESSION_MEMORY_MIB");
      limit != nullptr && *limit != '\0') {
    const auto mib = std::strtoull(limit, nullptr, 10);
    memory.limit_bytes = static_cast<std::size_t>(
        std::min<unsigned long long>(mib, memory.total_bytes >> 20) << 20);
  }
  return memory;
}

/// SUPERROC_PROMPT_BATCH: tokens one prompt pass reads at most (512, 1024, 2048
/// or 4096, the default). Any other value keeps the default.
std::uint32_t PromptBatchFromEnvironment() {
  constexpr auto kWidest = hip::QwenExecutionPolicy::kPromptBatch;
  const char* value = core::GetEnv("SUPERROC_PROMPT_BATCH");
  if (value == nullptr || *value == '\0')
    return kWidest;
  const auto asked = std::strtoull(value, nullptr, 10);
  if (asked >= hip::QwenExecutionPolicy::kMinPromptBatch && asked <= kWidest &&
      std::has_single_bit(asked))
    return static_cast<std::uint32_t>(asked);
  Logger::Warn("loader",
               "event=env_ignored name=SUPERROC_PROMPT_BATCH detail=use 512, "
               "1024, 2048 or 4096");
  return kWidest;
}

std::string LoadMemoryStatus() {
  auto status = Logger::MemoryStatus();
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
    status += " gpu_free_mib=" + std::to_string(free_bytes >> 20) +
              " gpu_total_mib=" + std::to_string(total_bytes >> 20);
  return status;
}

class QwenTextRunnerState final : public TextRunnerState,
                                  public QwenRunnerStateHooks {
public:
  QwenTextRunnerState(
      std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
      std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model,
      std::shared_ptr<const hip::QwenMtpGpuModel> mtp_model,
      speculative::SpeculativeOptions speculative_options,
      hip::QwenExecutionPolicy execution_policy,
      std::shared_ptr<const hip::InkDsparkGpuModel> ink_dspark_model = nullptr)
      : model_(std::move(model)) {
    resume_tokens_.reserve(kQwenMaxResumeTokens);
    rollback_tokens_.reserve(kQwenMaxResumeTokens);
    std::string error;
    executor_ = hip::QwenGpuExecutor::Create(model_, &error, max_context,
                                             execution_policy);
    if (executor_ == nullptr) {
      throw std::runtime_error("Failed to create GPU session: " + error);
    }
    const auto wrap_lookup =
        [&](std::unique_ptr<speculative::IDraftBackend> inner)
        -> std::unique_ptr<speculative::IDraftBackend> {
      if (!speculative_options.prompt_lookup)
        return inner;
      // The llama family has another tokenizer and copies plain text only.
      auto numbered =
          model_->GetConfig().llama
              ? nullptr
              : speculative::MakeNumberedSource(model_->GetTokenizer());
      return std::make_unique<speculative::LookupDraftBackend>(
          std::move(inner), std::move(numbered));
    };
    if (dflash_model != nullptr && mtp_model != nullptr &&
        ink_dspark_model == nullptr) {
      // The pair: both drafters in one session, the chooser picks the
      // proposer per step. Both concrete pointers stay members so the
      // cancel, snapshot-position and memory paths run per child.
      auto dflash_backend = hip::QwenDFlashGpuDraftBackend::Create(
          std::move(dflash_model),
          hip::QwenDFlashGpuDraftConfig{
              .max_context = max_context,
              .max_draft_tokens = speculative_options.max_draft_tokens,
              .policy = speculative_options.dflash_policy,
          },
          &error);
      if (dflash_backend == nullptr) {
        throw std::runtime_error("Failed to create DFlash session: " + error);
      }
      auto mtp_backend = hip::QwenMtpGpuDraftBackend::Create(
          std::move(mtp_model),
          hip::QwenMtpGpuDraftConfig{
              .max_context = max_context,
              .max_draft_tokens =
                  speculative_options.second_max_draft_tokens != 0
                      ? speculative_options.second_max_draft_tokens
                      : speculative_options.max_draft_tokens,
              .vision_input = &executor_->VisionInput(),
          },
          &error);
      if (mtp_backend == nullptr) {
        throw std::runtime_error("Failed to create MTP session: " + error);
      }
      if (superroc_fp4_slot_stream_alias(mtp_backend->DraftStream(),
                                         executor_->ArenaStream()) < 0) {
        throw std::runtime_error("Failed to alias MTP draft stream");
      }
      draft_backend_ = dflash_backend.get();
      mtp_backend_ = mtp_backend.get();
      const auto& target_config = model_->GetConfig();
      auto pair = std::make_unique<speculative::AlternatingDraftBackend>(
          std::move(dflash_backend), std::move(mtp_backend),
          target_config.num_layers > 0 ? target_config.num_layers - 1 : 0,
          target_config.hidden_size);
      if (pair->TargetHiddenLayerIds().size() > 6) {
        throw std::invalid_argument(
            "dflash2+mtp needs more target hidden-layer taps than the "
            "capture supports");
      }
      pair_backend_ = pair.get();
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, wrap_lookup(std::move(pair)), speculative_options);
    } else if (ink_dspark_model != nullptr &&
               (mtp_model != nullptr ||
                (dflash_model != nullptr &&
                 speculative_options.dspark_threshold == 0))) {
      throw std::invalid_argument(
          "Qwen sessions accept one speculative draft backend");
    } else if (dflash_model != nullptr) {
      auto draft_backend = hip::QwenDFlashGpuDraftBackend::Create(
          std::move(dflash_model),
          hip::QwenDFlashGpuDraftConfig{
              .max_context = max_context,
              .max_draft_tokens = speculative_options.max_draft_tokens,
              .policy = speculative_options.dflash_policy,
          },
          &error);
      if (draft_backend == nullptr) {
        throw std::runtime_error("Failed to create DFlash session: " + error);
      }
      draft_backend_ = draft_backend.get();
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, wrap_lookup(std::move(draft_backend)),
          speculative_options);
    } else if (mtp_model != nullptr) {
      auto draft_backend = hip::QwenMtpGpuDraftBackend::Create(
          std::move(mtp_model),
          hip::QwenMtpGpuDraftConfig{
              .max_context = max_context,
              .max_draft_tokens = speculative_options.max_draft_tokens,
              // The MTP draft consumes the target's vision embeddings, exactly
              // as superroc prompt does (prompt.cpp:758). Without this an image
              // prompt would draft against a null vision input.
              .vision_input = &executor_->VisionInput(),
          },
          &error);
      if (draft_backend == nullptr) {
        throw std::runtime_error("Failed to create MTP session: " + error);
      }
      // The drafter's stream uses this session's slot
      // set (the host alternates the two streams, so they never collide).
      // The MTP dtor removes the alias.
      if (superroc_fp4_slot_stream_alias(draft_backend->DraftStream(),
                                         executor_->ArenaStream()) < 0) {
        throw std::runtime_error("Failed to alias MTP draft stream");
      }
      mtp_backend_ = draft_backend.get();
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, wrap_lookup(std::move(draft_backend)),
          speculative_options);
    }
    if (ink_dspark_model != nullptr) {
      auto draft_backend = hip::InkDsparkGpuDraftBackend::Create(
          std::move(ink_dspark_model),
          hip::InkDsparkGpuDraftConfig{
              .max_context = max_context,
              .max_draft_tokens = speculative_options.max_draft_tokens,
          },
          &error);
      if (draft_backend == nullptr) {
        throw std::runtime_error("Failed to create Ink DSpark session: " +
                                 error);
      }
      ink_backend_ = draft_backend.get();
      // SUPERROC_DRAFT_CONTEXT_LIMIT is read by the DFlash loader only.
      // A limit on short-route drafts must not silence the long route.
      auto ink_options = speculative_options;
      if (verifier_ != nullptr)
        ink_options.draft_context_limit = 0;
      auto ink_verifier = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, wrap_lookup(std::move(draft_backend)), ink_options);
      if (verifier_ != nullptr) {
        // Keep both drafters resident. Only the active verifier primes the
        // target, so the two sets of hidden-layer taps never have to coexist.
        dspark_threshold_ = speculative_options.dspark_threshold;
        alternate_verifier_ = std::move(ink_verifier);
      } else {
        verifier_ = std::move(ink_verifier);
      }
    } else if (verifier_ == nullptr && speculative_options.prompt_lookup) {
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, wrap_lookup(nullptr), speculative_options);
    }
    // Muse Glimmer: a turn that ends right behind its first thought goes on
    // to the answer or the call the model writes after it.
    const char* thought_eot = core::GetEnv("SUPERROC_GLIMMER_THOUGHT_EOT");
    if (model_->GetConfig().attention_only &&
        (thought_eot == nullptr || std::strcmp(thought_eot, "0") != 0)) {
      thought_end_ = GlimmerThoughtMarks(model_->GetTokenizer());
    }
  }

  ~QwenTextRunnerState() {
    // Inkling 2 vision rows: the request owns its rows; the device
    // copy dies with the session. hipFree cannot throw here.
    if (inkling_image_rows_ != nullptr) {
      (void)hipFree(inkling_image_rows_);
      inkling_image_rows_ = nullptr;
    }
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    executor_->SetCancellationCheck(check);
  }

  void KeepReplyRows(std::shared_ptr<ReplyRows> rows) {
    if (rows) {
      if (verifier_)
        parked_verifier_ = std::move(verifier_);
      executor_->SetPromptHiddenCapture(false);
    } else if (parked_verifier_) {
      verifier_ = std::move(parked_verifier_);
    }
    reply_rows_ = std::move(rows);
  }

  bool EndsReply(TextRunnerToken token) const {
    return reply_rows_ && reply_rows_->end == token;
  }

  void CaptureReply(TextRunnerToken token) {
    if (reply_rows_)
      reply_rows_->push(token, executor_->CopyLastNormalizedHidden());
  }

  void Invalidate() noexcept override {
    KeepReplyRows({});
    if (verifier_ != nullptr) {
      verifier_->Reset();
    }
    // No prefix is retained for routed sessions. Reset the outgoing head
    // before allowing the next request to choose a different verifier.
    ink_route_latched_ = false;
    executor_->Reset();
    sequence_.clear();
    plain_reply_.clear();
    position_ = 0;
    frontier_.reset();
    frontier_row_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
    rollback_tokens_.clear();
    rollback_row_.clear();
    hip_check::ForgetHandledError();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    try {
      auto usage = executor_->GetMemoryUsage();
      // The claim counts the NPU's copy among the weights.
      usage.request_state_bytes -= executor_->NpuWeightCopyBytes();
      if (draft_backend_ != nullptr) {
        const auto draft = draft_backend_->GetMemoryUsage();
        usage.request_state_bytes += draft.request_state_bytes;
        usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      }
      if (mtp_backend_ != nullptr) {
        const auto draft = mtp_backend_->GetMemoryUsage();
        usage.request_state_bytes += draft.request_state_bytes;
        usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      }
      return {
          .per_request_state_bytes = usage.request_state_bytes,
          .temporary_scratch_bytes = usage.temporary_scratch_bytes,
      };
    } catch (...) {
      return {};
    }
  }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }

  /// Takes the memory that prompts and drafts ask for beside the arena while
  /// the model loads. `checkpoint`: prompts are read through a saved row, and
  /// the state at that row needs buffers of its own. False: the memory is full;
  /// the first request that needs the rest asks again.
  [[nodiscard]] bool ReserveRequestMemory(bool checkpoint) {
    const bool drafts =
        verifier_ == nullptr ||
        executor_->ReserveDraftMemory(verifier_->PromptHiddenLayers());
    // With recurrent layers and no drafter the log stays out until a grammar
    // needs it: every single step would write it too.
    const bool check =
        (verifier_ == nullptr && executor_->GetConfig().SsmLayerCount() != 0) ||
        executor_->ReserveCheckMemory();
    return (!checkpoint || executor_->ReservePromptCheckpoint()) && drafts &&
           check;
  }

  /// Installs this request's sampler policy before any prompt pass. A request
  /// that can receive no draft tokens (sampled on a greedy-only drafter)
  /// leaves the drafter cold instead of priming it over the prompt.
  void SetRequestSampling(const sampling::SamplingConfig& sampling) {
    if (verifier_ != nullptr)
      verifier_->SetRequestSampling(sampling);
  }

  /// The prompt's first token can be published when the target's logits are
  /// readable: the drafter's prompt pass that follows does not change it.
  struct TargetLogitsHook {
    QwenRunnerStateHooks& state;
    TargetLogitsHook(QwenRunnerStateHooks& s, const std::function<void()>* hook)
        : state(s) {
      state.ArmTargetLogitsHook(hook);
    }
    ~TargetLogitsHook() { state.ArmTargetLogitsHook(nullptr); }
  };

  void ArmTargetLogitsHook(const std::function<void()>* hook) override {
    if (hook == nullptr || !*hook) {
      verifier_->SetTargetLogitsHook({});
      return;
    }
    verifier_->SetTargetLogitsHook([this, hook](tokenization::TokenId first) {
      frontier_ = first;
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_row_.Assign(logits);
      (*hook)();
    });
  }

  void SetRequestPromptTokens(std::size_t tokens) noexcept override {
    TextRunnerState::SetRequestPromptTokens(tokens);
    if (alternate_verifier_ != nullptr && !ink_route_latched_) {
      // The runner supplies the full templated length before setting the
      // sampler. It repeats this call on every chunk of the same prompt.
      const auto route = speculative::SelectDraftRoute(
          speculative::DraftRoute::kDFlash2DSpark, tokens, dspark_threshold_);
      const bool dspark = route == speculative::DraftRoute::kDSpark;
      if (dspark != dspark_active_) {
        verifier_.swap(alternate_verifier_);
        dspark_active_ = dspark;
      }
      ink_route_latched_ = true;
      const auto name = speculative::DraftRouteName(route);
      std::fprintf(stderr,
                   "SUPERROC_INK_ROUTE route=%.*s prompt_tokens=%zu "
                   "dspark_threshold=%u\n",
                   static_cast<int>(name.size()), name.data(), tokens,
                   dspark_threshold_);
    }
    // The pair fixes this request's drafter here, before the runner plans
    // the pass: the in-pass checkpoint reservation reads the pair's
    // snapshot size, which depends on the latch, and it must equal what
    // the pass itself builds. So the prefix counts here too: a drafter that
    // did not follow it cannot take the request. Each pass re-derives the
    // latch with its own prefix position before it reads the capture set.
    if (pair_backend_ != nullptr) {
      pair_backend_->SetRequestPromptTokens(
          static_cast<std::uint32_t>(tokens),
          static_cast<std::uint32_t>(position_));
    }
  }

  void PrimeSpeculative(std::span<const TextRunnerToken> prompt,
                        bool decode_ready, std::uint32_t total_prompt_tokens,
                        const std::function<void()>* logits_hook = nullptr) {
    if (verifier_ == nullptr) {
      throw std::logic_error("Qwen state has no speculative verifier");
    }
    // The pair fixes this request's drafter from the request's full token
    // count (the runner hands this pass a prompt truncated at the next
    // checkpoint) before the verifier reads the capture set.
    if (pair_backend_ != nullptr) {
      pair_backend_->SetRequestPromptTokens(
          static_cast<std::uint32_t>(request_prompt_tokens()), 0U);
    }
    // Cleared first: the hook leaves the first token pending during the pass.
    resume_tokens_.clear();
    const TargetLogitsHook armed{*this, decode_ready ? logits_hook : nullptr};
    const InklingRowsGuard image_rows{*executor_,
                                      ArmInklingPromptRows(prompt.size(), 0)};
    frontier_ = verifier_->Prime(prompt, decode_ready, total_prompt_tokens);
    frontier_row_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_row_.Assign(logits);
    }
    sequence_.assign(prompt.begin(), prompt.end());
    position_ = prompt.size();
    frontier_published_ = false;
    rollback_position_.reset();
  }

  /// Bytes a snapshot of this session takes at `position`; `fresh` when its
  /// prompt starts from an empty state. Nullopt when the drafter cannot tell.
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position, bool fresh) const {
    std::size_t bytes = executor_->SnapshotPayloadBytes(position) +
                        model_->GetConfig().vocab_size * sizeof(float);
    if (verifier_ != nullptr) {
      const auto verifier = verifier_->SnapshotPayloadBytesAt(position, fresh);
      if (!verifier.has_value()) {
        return std::nullopt;
      }
      bytes += *verifier;
    }
    return bytes;
  }

  /// Bytes of the snapshot PrefillThroughCheckpoint will build at `boundary`,
  /// when this state can hold its cache boundary inside one prompt pass.
  [[nodiscard]] std::optional<std::size_t> PromptCheckpointBytes(
      std::uint32_t boundary) const {
    if (!executor_->CanCheckpointPromptInPass()) {
      return std::nullopt;
    }
    // A session with a drafter whose state was restored without its frontier
    // token (a disk checkpoint), or whose verifier history was not rebuilt,
    // cannot run the rest of the prompt as one pass. The caller then stops at
    // the boundary as usual.
    if (!CanCheckpointInsidePass(
            position_, verifier_ != nullptr,
            frontier_.has_value() && sequence_.size() == position_)) {
      return std::nullopt;
    }
    return SnapshotPayloadBytesAt(boundary, position_ == 0);
  }

  static void WarnPromptCheckpoint(std::size_t boundary,
                                   std::string_view what) {
    Logger::Warn("cache", "event=snapshot_capture_error tokens=" +
                              std::to_string(boundary) +
                              " what=" + std::string(what));
  }

  /// Runs the rest of the prompt as one pass. The first token goes out from
  /// the hook; the boundary's state is captured after it. A copy that fails
  /// leaves `target` or `verifier` empty.
  void PrefillThroughCheckpoint(
      std::span<const TextRunnerToken> tokens, std::uint32_t boundary,
      std::uint32_t total_prompt_tokens,
      const std::function<void()>* logits_hook,
      std::unique_ptr<hip::QwenGpuSnapshot>* target,
      std::optional<TextRunnerToken>* boundary_frontier,
      std::vector<float>* boundary_logits,
      std::unique_ptr<speculative::SpeculativeVerifierSnapshot>* verifier) {
    const auto position = static_cast<std::uint32_t>(position_);
    if (!CanCheckpointInsidePass(
            position_, verifier_ != nullptr,
            frontier_.has_value() && sequence_.size() == position_)) {
      throw std::logic_error("Qwen prompt checkpoint has no retained prefix");
    }
    if (pair_backend_ != nullptr) {
      pair_backend_->SetRequestPromptTokens(
          static_cast<std::uint32_t>(request_prompt_tokens()), position);
    }
    // Any token still pending goes through this pass with the rest. The hook
    // below may leave the first token of this request pending.
    resume_tokens_.clear();
    executor_->ArmPromptCheckpoint(boundary);
    struct Disarm {
      hip::QwenGpuExecutor& executor;
      ~Disarm() { executor.DisarmPromptCheckpoint(); }
    } disarm{*executor_};
    // A null `target` keeps nothing: the pass and the armed row are the
    // same, only the copies are skipped. One that fails is skipped as well:
    // the first token is out, and the reply does not need the copy.
    const auto save_target = [&]() -> tokenization::TokenId {
      if (target != nullptr) {
        try {
          *target = executor_->SavePromptCheckpoint();
          *boundary_frontier = executor_->PromptCheckpointFrontier();
          *boundary_logits = executor_->TakePromptCheckpointLogits();
        } catch (const std::exception& error) {
          target->reset();
          WarnPromptCheckpoint(boundary, error.what());
        }
      }
      return executor_->PromptCheckpointFrontier();
    };
    if (verifier_ != nullptr) {
      const TargetLogitsHook armed{*this, logits_hook};
      const InklingRowsGuard image_rows{
          *executor_, ArmInklingPromptRows(tokens.size(), position)};
      frontier_ =
          verifier_->PromptThrough(tokens, position, boundary,
                                   total_prompt_tokens, save_target, verifier);
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_row_.Assign(logits);
      if (position == 0) {
        sequence_.assign(tokens.begin(), tokens.end());
      } else {
        sequence_.insert(sequence_.end(), tokens.begin(), tokens.end());
      }
    } else {
      // Inkling 2 vision: same image-aware walk as Prefill; the armed
      // checkpoint fires inside the batched pass at its position.
      frontier_ = HasInklingImages()
                      ? ForwardInklingPrompt(tokens, position, true)
                      : executor_->ForwardPromptBatch(tokens, position, true);
      const auto logits = executor_->CopyLastLogits();
      frontier_row_.Assign(logits);
      if (logits_hook != nullptr && *logits_hook) {
        (*logits_hook)();
      }
      (void)save_target();
    }
    position_ += tokens.size();
    frontier_published_ = false;
    rollback_position_.reset();
  }

  /// Whether a prompt pass from the retained position to `end` can stop at
  /// `row` on the way (PrefillStandingAt).
  [[nodiscard]] bool CanStandAt(std::uint32_t row, std::uint32_t end) const {
    return CanCheckpointInsidePass(
               position_, verifier_ != nullptr,
               frontier_.has_value() && sequence_.size() == position_) &&
           executor_->PromptPassHolds(static_cast<std::uint32_t>(position_),
                                      end, row);
  }

  /// Makes room to keep the state as of `rows` through the next pass; false
  /// when there is no memory for it.
  [[nodiscard]] bool ArmPromptRows(std::span<const std::uint32_t> rows) {
    return executor_->ArmPromptRows(rows);
  }

  /// One prompt pass over `tokens`. When it is done, and its first token out,
  /// the session goes to each of `rows` in turn, as if the prompt ended there,
  /// and calls `stand`: Snapshot saves it for that row. Then it stands at the
  /// end of the pass. No row costs a pass of its own.
  void PrefillStandingAt(std::span<const TextRunnerToken> tokens,
                         bool decode_ready, std::uint32_t total_prompt_tokens,
                         const std::function<void()>* logits_hook,
                         std::span<const std::uint32_t> rows,
                         const std::function<void(std::size_t)>& stand) {
    struct Disarm {
      hip::QwenGpuExecutor& executor;
      ~Disarm() { executor.DropPromptRows(); }
    } disarm{*executor_};
    const auto position = static_cast<std::uint32_t>(position_);
    const auto end = position + static_cast<std::uint32_t>(tokens.size());
    if (!std::ranges::all_of(
            rows, [&](std::uint32_t row) { return CanStandAt(row, end); })) {
      throw std::logic_error("this session cannot stop at a row of the pass");
    }
    if (pair_backend_ != nullptr) {
      pair_backend_->SetRequestPromptTokens(
          static_cast<std::uint32_t>(request_prompt_tokens()), position);
    }
    // Any token still pending goes through this pass with the rest. The hook
    // below may leave the first token of this request pending.
    resume_tokens_.clear();
    std::vector<float> end_logits;
    const auto last_logits = [&] {
      const auto logits = executor_->CopyLastLogits();
      return std::vector<float>(logits.begin(), logits.end());
    };
    const auto frontier = [&](std::uint32_t row) -> tokenization::TokenId {
      if (decode_ready && end_logits.empty())
        end_logits = last_logits();
      executor_->StandAtPromptRow(position, row);
      frontier_row_ = {.logits = last_logits(), .head_input = {}};
      sampling::SamplerState greedy;
      return greedy.Sample(frontier_row_.logits);
    };
    const auto stand_at = [&](std::uint32_t row) {
      auto pending = std::exchange(resume_tokens_, {});
      position_ = row;
      stand(row);
      resume_tokens_ = std::move(pending);
    };
    std::optional<TextRunnerToken> next;
    if (verifier_ != nullptr) {
      const TargetLogitsHook armed{*this, decode_ready ? logits_hook : nullptr};
      next = verifier_->PromptStandingAt(
          tokens, position, decode_ready, total_prompt_tokens, rows,
          [&](std::uint32_t row) {
            frontier_ = frontier(row);
            return *frontier_;
          },
          stand_at);
    } else {
      frontier_ = executor_->ForwardPromptBatch(tokens, position, decode_ready);
      next = frontier_;
      if (decode_ready) {
        end_logits = last_logits();
        frontier_row_.Assign(end_logits);
        if (logits_hook != nullptr && *logits_hook)
          (*logits_hook)();
      }
      for (const std::uint32_t row : rows) {
        frontier_ = frontier(row);
        stand_at(row);
      }
    }
    if (decode_ready && end_logits.empty())
      end_logits = last_logits();
    if (!rows.empty())
      executor_->LeavePromptRows(tokens.size());
    frontier_ = next;
    frontier_row_ = {.logits = std::move(end_logits), .head_input = {}};
    if (verifier_ != nullptr) {
      if (position == 0)
        sequence_.clear();
      sequence_.insert(sequence_.end(), tokens.begin(), tokens.end());
    }
    position_ = end;
    frontier_published_ = false;
    rollback_position_.reset();
  }

  void PreparePrefixReuse(std::span<const TextRunnerToken> prefix) {
    if (position_ != prefix.size() || !frontier_.has_value()) {
      throw std::logic_error(
          "Qwen retained prefix does not match its target state");
    }
    if (verifier_ != nullptr) {
      verifier_->BeginRequest();
      sequence_.assign(prefix.begin(), prefix.end());
      // Verification's frontier may be a sampled draw. A new request must
      // select from its distribution again, including when it switches to
      // greedy sampling or omits the previously published pending token.
      if (!resume_tokens_.empty() && !frontier_row_.empty()) {
        sampling::SamplerState greedy;
        frontier_ = greedy.Sample(frontier_row_.Logits(*executor_));
      }
    }
    // A prompt that came whole from the cache has no prompt pass.
    StartPlainReply(prefix);
    frontier_published_ = false;
    rollback_position_.reset();
  }

  bool ResumeGeneratedToken(TextRunnerToken token, bool decode_ready) {
    if (resume_tokens_.empty())
      return false;
    if (resume_tokens_.front() != token) {
      resume_tokens_.clear();
      return false;
    }
    resume_tokens_.erase(resume_tokens_.begin());
    // This token was already published by the previous request. Consume it
    // with decode arithmetic, exactly as AR did, before chunking the new
    // prompt suffix. Including it in a prefill chunk changes recurrent state.
    const auto position = static_cast<std::uint32_t>(position_);
    // A resumed generated token is still prompt work: a request that can
    // receive no draft tokens skips its drafter append here too.
    frontier_ =
        verifier_ != nullptr
            ? verifier_->AdvanceCommittedToken(
                  token, position, !verifier_->PrefillDraftUpkeepAllowed())
            : executor_->ForwardToken(token, position);
    if (verifier_ != nullptr)
      sequence_.push_back(token);
    ++position_;
    frontier_row_.clear();
    if (decode_ready) {
      const auto logits = executor_->CopyLastLogits();
      frontier_row_.Assign(logits);
    }
    return true;
  }

  void ExtendSpeculative(std::span<const TextRunnerToken> suffix,
                         bool decode_ready, std::uint32_t total_prompt_tokens,
                         const std::function<void()>* logits_hook = nullptr) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative prefix is not initialized");
    }
    const TargetLogitsHook armed{*this, decode_ready ? logits_hook : nullptr};
    if (sequence_.size() != position_) {
      throw std::logic_error(
          "Qwen speculative sequence does not match retained position");
    }
    const InklingRowsGuard image_rows{
        *executor_, ArmInklingPromptRows(
                        suffix.size(), static_cast<std::uint32_t>(position_))};
    if (pair_backend_ != nullptr) {
      pair_backend_->SetRequestPromptTokens(
          static_cast<std::uint32_t>(request_prompt_tokens()),
          static_cast<std::uint32_t>(position_));
    }
    frontier_ =
        verifier_->ExtendPrompt(suffix, static_cast<std::uint32_t>(position_),
                                decode_ready, total_prompt_tokens);
    sequence_.insert(sequence_.end(), suffix.begin(), suffix.end());
    position_ += suffix.size();
    frontier_row_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_row_.Assign(logits);
    }
    frontier_published_ = false;
  }

  [[nodiscard]] TextRunnerToken SelectFrontier(
      sampling::SamplerState& sampler) const {
    if (!frontier_.has_value()) {
      throw std::logic_error("Qwen state has no next-token frontier");
    }
    // A draw this row already gave (AdvanceThroughGrammar) is the selection.
    if (sampler.pending_sample())
      return sampler.Sample(CopyFrontierLogits());
    // A fired loop guard forces its end sequence even though the config still
    // reports the raw-argmax path; CanSelectArgmax already admits only the
    // forced token, and the cached-logits path below defers to the sampler.
    // A banned frontier diverts the same way: one lookup on the raw argmax,
    // then a masked host selection from this row (no device resample, which
    // would draw the banned token again).
    if ((sampler.CanUseUnmodifiedArgmax() &&
         !sampler.ForcedToken().has_value() && !sampler.IsBanned(*frontier_)) ||
        (verifier_ == nullptr && sampler.CanSelectArgmax(*frontier_))) {
      return *frontier_;
    }
    if (sampler.IsBanned(*frontier_)) {
      if (frontier_row_.empty()) {
        return sampler.Sample(executor_->CopyLastLogits());
      }
      return sampler.Sample(
          std::span<const float>(frontier_row_.Logits(*executor_)));
    }
    if (frontier_row_.empty()) {
      return executor_->SampleLastLogits(sampler);
    }
    return executor_->SampleCachedLogits(frontier_row_.Logits(*executor_),
                                         sampler);
  }

  /// The plain path keeps its own short history for the thought rule: the
  /// last prompt tokens, then each token the reply publishes.
  void StartPlainReply(std::span<const TextRunnerToken> prompt) {
    if (!thought_end_.has_value() || verifier_ != nullptr) {
      plain_reply_.clear();
      return;
    }
    const std::size_t keep = std::min<std::size_t>(prompt.size(), 24);
    plain_reply_.assign(prompt.end() - keep, prompt.end());
  }

  /// Records a token the plain path publishes.
  void NotePlainToken(TextRunnerToken token) {
    if (!thought_end_.has_value() || verifier_ != nullptr)
      return;
    plain_reply_.push_back(token);
  }

  /// A turn that ends right behind its first thought goes on: the reply
  /// writes its answer or its call after the thought. The token becomes the
  /// end of a message, and everything that holds the token holds the new
  /// one.
  [[nodiscard]] TextRunnerToken GoOn(
      TextRunnerToken token, const sampling::SamplerState& sampler) const {
    if (!thought_end_.has_value() || !stop_at_eos())
      return token;
    // A grammar or a schema writes the reply itself: the model does not
    // choose where its turn ends.
    if (sampler.config().constraint != nullptr)
      return token;
    const std::span<const TextRunnerToken> history =
        verifier_ != nullptr ? std::span<const TextRunnerToken>(sequence_)
                             : std::span<const TextRunnerToken>(plain_reply_);
    return GoOnAfterThought(*thought_end_, token, history,
                            [this](TextRunnerToken mark) {
                              return model_->GetTokenizer().DecodeToken(mark);
                            });
  }

  [[nodiscard]] bool PrepareSpeculativeDecode(std::size_t max_tokens,
                                              sampling::SamplerState& sampler,
                                              TextDecodeStep& result) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative state has no frontier");
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen speculative decode budget must be at least one token");
    }
    resume_tokens_.clear();
    if (!frontier_published_) {
      if (!sampler.CanUseUnmodifiedArgmax() ||
          sampler.ForcedToken().has_value() || sampler.IsBanned(*frontier_))
        frontier_ = SelectFrontier(sampler);
      // The frontier drew from these logits (prefill-final or the verified
      // next row); report them when the request armed logprobs.
      std::optional<sampling::CapturedTokenLogprobs> frontier_logprobs;
      if (sampler.logprobs_enabled()) {
        const auto top_n = sampler.logprobs_top_n();
        const auto row = CopyFrontierLogits();
        if (!row.empty()) {
          frontier_logprobs = sampler.CaptureLogprobs(
              row, static_cast<sampling::TokenId>(*frontier_), top_n);
        }
      }
      // A turn that ends right behind the first thought goes on: the reply
      // writes its answer or its call after the thought.
      const TextRunnerToken chosen = GoOn(*frontier_, sampler);
      if (chosen != *frontier_) {
        frontier_ = chosen;
        // The entry quotes the token the model wrote; it takes the new one.
        if (frontier_logprobs.has_value())
          frontier_logprobs->token = chosen;
      }
      if (!AppendSpeculativeSelection(*frontier_, sampler, result,
                                      std::move(frontier_logprobs)))
        return false;
      frontier_published_ = true;
    }
    return result.selections.size() < max_tokens;
  }

  [[nodiscard]] speculative::SpeculativeVerifier::StepRequest
  VerificationRequest(std::size_t remaining, sampling::SamplerState& sampler) {
    rollback_position_ = position_;
    rollback_tokens_.assign(1, *frontier_);
    rollback_row_ = std::exchange(frontier_row_, {});
    // Verification keeps its own EOS handling: the tokenizer stop set already
    // covers EOS, so a sentinel id here would change nothing. An ignore-EOS
    // request instead publishes the stop token in AppendSpeculativeSelection
    // and continues, at the cost of a window clipped on every EOS crossing.
    const auto eos_id = model_->GetConfig().llama
                            ? static_cast<tokenization::TokenId>(
                                  model_->GetLlamaTokenizer() != nullptr
                                      ? model_->GetLlamaTokenizer()->Eos()
                                      : 0)
                            : model_->GetTokenizer().GetEosTokenId();
    return {*verifier_,
            sequence_,
            static_cast<std::uint32_t>(position_),
            *frontier_,
            eos_id,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                remaining, std::numeric_limits<std::uint32_t>::max())),
            sampler,
            sampler.logprobs_enabled(),
            sampler.logprobs_top_n()};
  }

  void FinishSpeculativeDecode(
      speculative::SpeculativeVerifier::StepResult verification,
      sampling::SamplerState& sampler, TextDecodeStep& result) {
    CountDraftRound(result, verification);
    result.execution_plan = {
        .kind = verification.physical_width > 1
                    ? TextExecutionPlanKind::kBatched
                    : TextExecutionPlanKind::kSerial,
        .physical_width = verification.physical_width,
    };
    std::size_t emitted_index = 0;
    for (TextRunnerToken token : verification.emitted_tokens) {
      // A turn that ends right behind the first thought goes on: the reply
      // writes its answer or its call after the thought.
      const TextRunnerToken chosen = GoOn(token, sampler);
      const bool changed = chosen != token;
      token = chosen;
      if (changed && emitted_index + 1 == verification.emitted_tokens.size()) {
        // The frontier is the last emitted token: it takes the new one.
        verification.next_token = token;
      }
      // Each prediction consumes one input, including a terminal prediction.
      // EOS itself remains the unconsumed frontier and is not published.
      ++position_;
      std::optional<sampling::CapturedTokenLogprobs> emitted_logprobs;
      if (emitted_index < verification.emitted_target_logprobs.size()) {
        emitted_logprobs = verification.emitted_target_logprobs[emitted_index];
        emitted_logprobs->token = token;
        if (changed) {
          // The text belongs to the token the model wrote: it takes the
          // piece of the new one.
          emitted_logprobs->text.clear();
        }
      }
      if (!AppendSpeculativeSelection(token, sampler, result,
                                      std::move(emitted_logprobs)))
        break;
      rollback_tokens_.push_back(token);
      ++emitted_index;
    }
    frontier_ = verification.next_token;
    frontier_row_ = {
        .logits = std::move(verification.next_token_logits),
        .head_input = std::move(verification.next_token_head_input)};
    frontier_published_ = !result.stop;
    set_pending_token(frontier_published_ ? frontier_ : std::nullopt);
    if (verification.draft_count == 0)
      rollback_position_.reset();
  }

  void PrepareCancellation() {
    if (!rollback_position_)
      return;
    if (rollback_tokens_.empty() || rollback_row_.empty())
      throw std::logic_error(
          "Qwen cancelled verification has no exact frontier");
    // Verification already saved the target state. Its target features are
    // still pending in the draft, so rewinding needs no new per-step copy.
    // Ink DSpark: cancel is a full drafter Reset, no truncate.
    // The pair discards on its active children: in per-step mode (or
    // unlatched) that is both, exactly as before; a latched request discards
    // only the child that drafted it — DFlash2 drops its pending rows (its
    // injected length is still the rollback position), MTP rewinds.
    if (draft_backend_ != nullptr && mtp_backend_ != nullptr) {
      const bool discard_dflash =
          pair_backend_ == nullptr || pair_backend_->ChildActiveThisRequest(0);
      const bool discard_mtp =
          pair_backend_ == nullptr || pair_backend_->ChildActiveThisRequest(1);
      if (discard_dflash) {
        draft_backend_->DiscardPendingTargetContext(
            static_cast<std::uint32_t>(*rollback_position_));
      }
      if (discard_mtp) {
        mtp_backend_->DiscardPendingTargetContext(
            static_cast<std::uint32_t>(*rollback_position_));
      }
    } else if (mtp_backend_ != nullptr) {
      mtp_backend_->DiscardPendingTargetContext(
          static_cast<std::uint32_t>(*rollback_position_));
    } else if (ink_backend_ != nullptr &&
               (alternate_verifier_ == nullptr || dspark_active_)) {
      ink_backend_->DiscardPendingTargetContext(
          static_cast<std::uint32_t>(*rollback_position_));
    } else if (draft_backend_ != nullptr) {
      draft_backend_->DiscardPendingTargetContext(
          static_cast<std::uint32_t>(*rollback_position_));
    }
    executor_->RestoreState();
    executor_->AbandonVerification(
        static_cast<std::uint32_t>(*rollback_position_));
    executor_->ClipSnapshotLineage(
        static_cast<std::uint32_t>(*rollback_position_));
    position_ = *rollback_position_;
    sequence_.resize(position_);
    frontier_row_ = std::exchange(rollback_row_, {});
    sampling::SamplerState greedy;
    frontier_ = greedy.Sample(frontier_row_.Logits(*executor_));
    frontier_published_ = false;
    // A check of sixteen rows publishes more tokens than are worth single
    // steps. The next request reads the others with its prompt.
    if (rollback_tokens_.size() > kQwenMaxResumeTokens)
      rollback_tokens_.resize(kQwenMaxResumeTokens);
    resume_tokens_ = std::move(rollback_tokens_);
    rollback_position_.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      std::size_t max_tokens, sampling::SamplerState& sampler) {
    TextDecodeStep result;
    sampling::SamplerState working_sampler = sampler;
    if (PrepareSpeculativeDecode(max_tokens, working_sampler, result)) {
      const auto request = VerificationRequest(
          max_tokens - result.selections.size(), working_sampler);
      auto verification = verifier_->VerifyStep(
          sequence_, request.position, request.current_token, request.eos_id,
          request.max_emitted_tokens, working_sampler);
      FinishSpeculativeDecode(std::move(verification), working_sampler, result);
    }
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  [[nodiscard]] hip::QwenGpuExecutor& executor() const { return *executor_; }

  // Inkling 2 vision: the request's encoded image rows and slot map.
  // SetPromptContext installs them (or clears them for a text request) before
  // prefill; the prefill walk sets all rows at once through
  // SetInklingPromptRows and otherwise runs the unchanged prompt path.
  void SetInklingImageRows(const InklingImageContext* context) {
    if (context == nullptr || context->slots.empty()) {
      inkling_image_slots_.clear();
      executor_->SetInklingImagePositions({});
      return;
    }
    if (context->hidden == 0 || context->rows.empty()) {
      throw std::invalid_argument("inkling2 image rows are empty");
    }
    const std::size_t bytes = context->rows.size() * sizeof(float);
    if (bytes > inkling_image_capacity_) {
      if (inkling_image_rows_ != nullptr) {
        HIP_CHECK(hipFree(inkling_image_rows_));
        inkling_image_rows_ = nullptr;
        inkling_image_capacity_ = 0;
      }
      HIP_CHECK(hipMalloc(&inkling_image_rows_, bytes));
      inkling_image_capacity_ = bytes;
    }
    HIP_CHECK(hipMemcpyAsync(inkling_image_rows_, context->rows.data(), bytes,
                             hipMemcpyHostToDevice, executor_->ArenaStream()));
    inkling_image_hidden_ = context->hidden;
    inkling_image_slots_.clear();
    for (const auto& slot : context->slots) {
      inkling_image_slots_.push_back(
          {slot.pos_begin, slot.n_tokens, slot.row_begin});
    }
    // The executor refuses a prompt pass over one of these positions that
    // was not handed its row.
    executor_->SetInklingImagePositions(
        models::inkling2::vision::ImagePositions(inkling_image_slots_));
  }

  [[nodiscard]] bool HasInklingImages() const noexcept {
    return !inkling_image_slots_.empty();
  }

  // Prompt walk with image rows: set all image rows of this span once,
  // then one ForwardPromptBatch for the whole span (V9: positions absolute,
  // ascending; the prefill consumes the pair and clears it). Cached-prefix
  // resumes start above baked rows: skipped rows are a prefix of the
  // slot-major buffer, so the device pointer advances past them by the first
  // overlapping slot's own row_begin. The armed prompt checkpoint fires
  // inside the batched pass at its position.
  tokenization::TokenId ForwardInklingPrompt(
      std::span<const TextRunnerToken> tokens, std::uint32_t start_pos,
      bool compute_logits) {
    const InklingRowsGuard image_rows{
        *executor_, ArmInklingPromptRows(tokens.size(), start_pos)};
    return executor_->ForwardPromptBatch(tokens, start_pos, compute_logits);
  }

  /// Hands the request's image rows that fall inside
  /// `[start_pos, start_pos + count)` to the executor for its next prompt
  /// pass. Returns false, and sets nothing, when no image row is in the span.
  /// Every path that runs a prompt pass over image positions calls this
  /// first, the speculative verifier's passes included: a pass that runs
  /// without it reads the placeholder tokens instead of the image.
  bool ArmInklingPromptRows(std::size_t count, std::uint32_t start_pos) {
    if (count == 0 || inkling_image_slots_.empty()) {
      return false;
    }
    models::inkling2::vision::ImageRowSpan span =
        models::inkling2::vision::ImageRowsInSpan(inkling_image_slots_,
                                                  start_pos, count);
    if (span.positions.empty()) {
      return false;
    }
    const float* base = static_cast<const float*>(inkling_image_rows_);
    executor_->SetInklingPromptRows(
        base + span.row_offset * inkling_image_hidden_,
        std::move(span.positions));
    return true;
  }

  /// Clears image rows a prompt pass did not consume (it threw before its
  /// prefill), so they cannot reach a later pass over other positions.
  struct InklingRowsGuard {
    hip::QwenGpuExecutor& executor;
    bool armed;
    ~InklingRowsGuard() {
      if (armed) {
        executor.SetInklingPromptRows(nullptr, {});
      }
    }
  };

  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept {
    // Attention rows at and past a lower position will be written again.
    if (position < position_)
      executor_->ClipSnapshotLineage(static_cast<std::uint32_t>(position));
    position_ = position;
  }
  [[nodiscard]] const std::optional<TextRunnerToken>& frontier()
      const noexcept {
    return frontier_;
  }
  void set_frontier(TextRunnerToken frontier) noexcept {
    frontier_ = frontier;
    frontier_row_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
  }
  /// The frontier is this row of a verified chunk, which the next forward
  /// replaces: keep its logits with it.
  void KeepVerifiedLogits(std::size_t row) {
    const auto logits = executor_->CopyVerificationLogits(row);
    frontier_row_.Assign(logits);
  }
  [[nodiscard]] std::vector<float> CopyFrontierLogits() const {
    if (!frontier_row_.empty()) {
      return frontier_row_.Logits(*executor_);
    }
    const auto logits = executor_->CopyLastLogits();
    return {logits.begin(), logits.end()};
  }
  void RestoreFrontierLogits(std::vector<float> logits) {
    frontier_row_ = {.logits = std::move(logits), .head_input = {}};
  }
  [[nodiscard]] const std::vector<TextRunnerToken>& pending_tokens()
      const noexcept {
    return resume_tokens_;
  }
  void set_pending_token(std::optional<TextRunnerToken> token) {
    resume_tokens_.clear();
    if (token)
      resume_tokens_.push_back(*token);
  }
  void RestorePendingTokens(std::span<const TextRunnerToken> tokens) {
    resume_tokens_.assign(tokens.begin(), tokens.end());
    rollback_position_.reset();
  }
  [[nodiscard]] std::unique_ptr<speculative::SpeculativeVerifierSnapshot>
  SaveVerifierSnapshot() const {
    return verifier_ != nullptr ? verifier_->Snapshot() : nullptr;
  }

  using InklingImageSlot = models::inkling2::vision::ImageSlot;
  // Inkling 2 vision rows for the current request: device copy of the
  // context's host rows plus the slot map. Empty when the request has no
  // images (or is not inkling2); SetPromptContext refreshes both per request.
  void* inkling_image_rows_{nullptr};
  std::size_t inkling_image_capacity_{0};
  std::uint32_t inkling_image_hidden_{0};
  std::vector<InklingImageSlot> inkling_image_slots_;
  // Refuse an MTP capture unless the draft prefix covers exactly the
  // target's committed context. A lagging draft would restore at the wrong
  // position and every later Propose would throw (an HTTP 500 in serve),
  // so the capture is refused here and the cache path records a skip.
  void CheckMtpDraftPosition() const {
    if (mtp_backend_ == nullptr) {
      return;
    }
    // The pair's per-request mode runs one drafter per request; an idle MTP
    // child legitimately sits below the target position.
    if (pair_backend_ != nullptr && !pair_backend_->ChildActiveThisRequest(1)) {
      return;
    }
    hip::CheckMtpSnapshotPosition(mtp_backend_->DraftPosition(), position_);
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const {
    return WithRunnerBytes(executor_->SnapshotPayloadBytes(position_));
  }
  [[nodiscard]] std::optional<std::size_t> LightSnapshotBytes() const {
    const auto bytes = executor_->LightSnapshotPayloadBytes(position_);
    if (!bytes)
      return std::nullopt;
    return WithRunnerBytes(*bytes);
  }
  [[nodiscard]] std::size_t WithRunnerBytes(std::size_t bytes) const {
    const auto checked_add = [&bytes](std::size_t value) {
      if (value > std::numeric_limits<std::size_t>::max() - bytes) {
        throw std::overflow_error("Qwen snapshot size overflows");
      }
      bytes += value;
    };
    const std::size_t logits_count = frontier_row_.logits.empty()
                                         ? model_->GetConfig().vocab_size
                                         : frontier_row_.logits.size();
    if (logits_count >
        std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      throw std::overflow_error("Qwen snapshot size overflows");
    }
    checked_add(logits_count * sizeof(float));
    checked_add(resume_tokens_.size() * sizeof(TextRunnerToken));
    const auto& layout = executor_->VisionLayout();
    const auto records =
        layout.IsCanvas()
            ? std::min<std::size_t>(layout.images.size(), position_)
            : static_cast<std::size_t>(std::ranges::count_if(
                  layout.images, [this](const auto& image) {
                    return image.offset < position_;
                  }));
    checked_add(records * sizeof(models::qwen::vision::ImageGrid));
    if (verifier_ != nullptr) {
      checked_add(verifier_->SnapshotPayloadBytes());
    }
    return bytes;
  }
  void RestoreVerifierSnapshot(
      const speculative::SpeculativeVerifierSnapshot& snapshot) {
    if (verifier_ == nullptr) {
      throw std::invalid_argument(
          "cannot restore speculative state into a plain Qwen session");
    }
    verifier_->RestoreSnapshot(snapshot);
  }
  void RestoreVerifierPersistentSnapshot(
      std::span<const std::uint8_t> payload) {
    if (verifier_ == nullptr) {
      throw std::invalid_argument(
          "cannot restore speculative persistent state into a plain Qwen "
          "session");
    }
    verifier_->RestorePersistentSnapshot(payload);
  }

private:
  /// The four control tokens of a Muse Glimmer reply, when the tokenizer
  /// spells each of them as one token of its own.
  [[nodiscard]] static std::optional<GlimmerThoughtEnd> GlimmerThoughtMarks(
      const tokenization::QwenTokenizer& tokenizer) {
    const auto one = [&tokenizer](std::string_view text, TextRunnerToken& out) {
      tokenization::TokenizerOptions options;
      options.add_bos = false;
      options.parse_special_tokens = true;
      const auto ids = tokenizer.Encode(text, options);
      if (ids.size() != 1)
        return false;
      out = static_cast<TextRunnerToken>(ids.front());
      return true;
    };
    GlimmerThoughtEnd marks;
    if (!one("<|start|>", marks.start) || !one("<|message|>", marks.message) ||
        !one("<|eom|>", marks.eom) || !one("<|eot|>", marks.eot))
      return std::nullopt;
    return marks;
  }

  bool AppendSpeculativeSelection(
      TextRunnerToken token, sampling::SamplerState& sampler,
      TextDecodeStep& result,
      std::optional<sampling::CapturedTokenLogprobs> logprobs = {}) {
    const bool stop =
        model_->GetConfig().llama
            ? (stop_at_eos() && model_->GetLlamaTokenizer() != nullptr &&
               model_->GetLlamaTokenizer()->IsStop(
                   static_cast<std::int32_t>(token)))
            : (stop_at_eos() && model_->GetTokenizer().IsStopToken(token));
    if (stop) {
      result.stop = true;
      return false;
    }
    std::string piece;
    if (model_->GetConfig().llama) {
      const auto* tok = model_->GetLlamaTokenizer();
      piece = tok != nullptr ? tok->TokenText(static_cast<std::int32_t>(token))
                             : std::string{};
    } else {
      piece = std::string(model_->GetTokenizer().DecodeToken(token));
    }
    if (logprobs.has_value() && logprobs->text.empty()) {
      logprobs->text = piece;
    }
    result.selections.push_back({
        .stop = false,
        .token = token,
        .piece = std::move(piece),
        .logprobs = std::move(logprobs),
    });
    sequence_.push_back(token);
    set_pending_token(token);
    sampler.Accept(token);
    return true;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::unique_ptr<hip::QwenGpuExecutor> executor_;
  std::shared_ptr<ReplyRows> reply_rows_;
  std::unique_ptr<speculative::SpeculativeVerifier> parked_verifier_;
  std::unique_ptr<speculative::SpeculativeVerifier> verifier_;
  std::unique_ptr<speculative::SpeculativeVerifier> alternate_verifier_;
  std::uint32_t dspark_threshold_{0};
  bool dspark_active_{false};
  bool ink_route_latched_{false};
  // Owned by the verifiers. These handles stay valid across route changes.
  hip::QwenDFlashGpuDraftBackend* draft_backend_{nullptr};
  hip::QwenMtpGpuDraftBackend* mtp_backend_{nullptr};
  hip::InkDsparkGpuDraftBackend* ink_backend_{nullptr};
  // The pair wrapper inside the verifier (lookup wraps it), for the
  // per-request-mode seams: cancellation and the MTP position check.
  speculative::AlternatingDraftBackend* pair_backend_{nullptr};
  std::vector<TextRunnerToken> sequence_;
  /// The control tokens of a Muse Glimmer reply, when a turn that ends
  /// behind its first thought goes on.
  std::optional<GlimmerThoughtEnd> thought_end_;
  /// The plain path history for the thought rule, without a drafter.
  std::vector<TextRunnerToken> plain_reply_;
  std::size_t position_{0};
  std::optional<TextRunnerToken> frontier_;
  /// One target row: its logits or, until somebody reads them, what the
  /// output head read for it.
  struct RetainedRow {
    std::vector<float> logits;
    std::vector<float> head_input;
    [[nodiscard]] bool empty() const noexcept {
      return logits.empty() && head_input.empty();
    }
    void clear() noexcept {
      logits.clear();
      head_input.clear();
    }
    void Assign(std::span<const float> row) {
      logits.assign(row.begin(), row.end());
      head_input.clear();
    }
    const std::vector<float>& Logits(const hip::QwenGpuExecutor& executor) {
      if (logits.empty() && !head_input.empty())
        Assign(executor.LogitsFromHeadInput(head_input));
      return logits;
    }
  };
  mutable RetainedRow frontier_row_;
  bool frontier_published_{false};
  std::vector<TextRunnerToken> resume_tokens_;
  std::optional<std::size_t> rollback_position_;
  std::vector<TextRunnerToken> rollback_tokens_;
  RetainedRow rollback_row_;
};

class QwenTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  QwenTextRunnerSnapshot(
      std::shared_ptr<const hip::QwenGpuModel> model,
      std::unique_ptr<hip::QwenGpuSnapshot> snapshot, std::size_t position,
      std::optional<TextRunnerToken> frontier,
      std::vector<float> frontier_logits,
      std::vector<TextRunnerToken> pending_tokens,
      std::unique_ptr<speculative::SpeculativeVerifierSnapshot>
          verifier_snapshot)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position),
        frontier(frontier),
        frontier_logits(std::move(frontier_logits)),
        pending_tokens(std::move(pending_tokens)),
        verifier_snapshot(std::move(verifier_snapshot)) {}

  [[nodiscard]] bool BoundToState() const noexcept override {
    return snapshot && snapshot->Resident();
  }

  /// A state that still holds this snapshot's attention rows restores it
  /// without copying them (on unless SUPERROC_CACHE_RESTORE_SKIP=0).
  [[nodiscard]] bool PrefersState(
      const ContinuationState& state) const noexcept override;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return (snapshot != nullptr ? snapshot->PayloadBytes() : 0) +
           frontier_logits.size() * sizeof(float) +
           pending_tokens.size() * sizeof(TextRunnerToken) +
           (verifier_snapshot != nullptr ? verifier_snapshot->PayloadBytes()
                                         : 0);
  }

  void AppendSharedPieces(std::vector<SharedPiece>& pieces) const override {
    if (snapshot == nullptr)
      return;
    std::vector<std::pair<const void*, std::size_t>> segments;
    snapshot->AppendKvSegments(segments);
    for (const auto& segment : segments)
      pieces.push_back({segment.first, segment.second});
  }

  std::shared_ptr<const hip::QwenGpuModel> model;
  std::unique_ptr<hip::QwenGpuSnapshot> snapshot;
  std::size_t position;
  std::optional<TextRunnerToken> frontier;
  std::vector<float> frontier_logits;
  std::vector<TextRunnerToken> pending_tokens;
  std::unique_ptr<speculative::SpeculativeVerifierSnapshot> verifier_snapshot;
};

QwenTextRunnerState& RequireQwenState(TextRunnerState& state) {
  auto* qwen = dynamic_cast<QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

const QwenTextRunnerState& RequireQwenState(const TextRunnerState& state) {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

bool QwenTextRunnerSnapshot::PrefersState(
    const ContinuationState& state) const noexcept {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  return qwen != nullptr && snapshot != nullptr &&
         qwen->executor().HoldsSnapshotRows(*snapshot);
}

// Owns a four-byte device buffer and a private stream from load, so probing
// a lost context needs no allocation. HIP context loss is sticky: after a GPU
// reset even this memset fails with a hard error. Only such an error marks the
// device lost; a memset still pending at the deadline may be queued behind
// long kernels on the shared hardware queues, so it counts as usable.
class HipTextModelRunner : public TextModelRunner {
public:
  HipTextModelRunner() {
    HIP_CHECK(hipStreamCreateWithFlags(&probe_stream_, hipStreamNonBlocking));
    if (const auto error = hipMalloc(&probe_buffer_, sizeof(std::uint32_t));
        error != hipSuccess) {
      hip::LogCleanupError(hipStreamDestroy(probe_stream_));
      throw std::runtime_error(std::string("device probe allocation: ") +
                               hipGetErrorString(error));
    }
  }
  ~HipTextModelRunner() override {
    ::superroc::core::hip::StateMemory::Shared().Settle();
    hip::LogCleanupError(hipFree(probe_buffer_));
    hip::LogCleanupError(hipStreamDestroy(probe_stream_));
  }
  HipTextModelRunner(const HipTextModelRunner&) = delete;
  HipTextModelRunner& operator=(const HipTextModelRunner&) = delete;
  HipTextModelRunner(HipTextModelRunner&&) = delete;
  HipTextModelRunner& operator=(HipTextModelRunner&&) = delete;

  void PrepareNextTurn(bool room,
                       const std::function<bool()>& stop) const override {
    ::superroc::core::hip::StateMemory::Shared().RefillLater(room, stop);
  }

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    if (!probe_pending_) {
      // Clear the failed work unit's thread-local error before probing.
      (void)hipGetLastError();
      if (hipMemsetAsync(probe_buffer_, 0, sizeof(std::uint32_t),
                         probe_stream_) != hipSuccess ||
          hipGetLastError() != hipSuccess)
        return DeviceProbeStatus::kLost;
      probe_pending_ = true;
    }
    const auto status = hipStreamQuery(probe_stream_);
    if (status == hipErrorNotReady)
      return DeviceProbeStatus::kPending;
    probe_pending_ = false;
    return status == hipSuccess ? DeviceProbeStatus::kUsable
                                : DeviceProbeStatus::kLost;
  }

  [[nodiscard]] bool DeviceUsable() const override {
    constexpr auto kTimeout = std::chrono::seconds(5);
    const auto deadline = Clock::now() + kTimeout;
    for (;;) {
      const auto status = PollDevice();
      if (status == DeviceProbeStatus::kUsable)
        return true;
      if (status == DeviceProbeStatus::kLost)
        return false;
      if (Clock::now() >= deadline) {
        Logger::Warn("scheduler", "event=device_probe_timeout timeout_s=" +
                                      std::to_string(kTimeout.count()));
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

private:
  hipStream_t probe_stream_{};
  void* probe_buffer_{};
  mutable bool probe_pending_{false};
};

/// While this lives, the passes of the sessions added compute only what their
/// samplers need of a target row (see QwenGpuExecutor::SetHeadSlack).
class HeadSlackScope {
public:
  HeadSlackScope() = default;
  HeadSlackScope(const HeadSlackScope&) = delete;
  HeadSlackScope& operator=(const HeadSlackScope&) = delete;
  ~HeadSlackScope() {
    for (auto* executor : executors_)
      executor->SetHeadSlack(std::nullopt);
  }
  void Add(hip::QwenGpuExecutor& executor,
           const sampling::SamplerState& sampler) {
    if (!executor.HasTwoStageHead())
      return;
    executors_.push_back(&executor);
    // A draw under a word ban reads the whole row.
    const bool whole =
        sampler.config().uses_random_sampling() && sampler.ReasoningBanActive();
    executor.SetHeadSlack(whole ? std::nullopt : sampler.PartialLogitSlack());
  }

private:
  std::vector<hip::QwenGpuExecutor*> executors_;
};

class QwenTextRunner final : public HipTextModelRunner {
public:
  // Inkling 2: the grid follows the prompt-pass width, so a pass of
  // SUPERROC_INK_PREFILL_CHUNK rows is not cut at every 2048 rows. A cut
  // point never changes a value (each pass continues the same state).
  // Muse-glimmer with the F16 prompt route: SUPERROC_GLIMMER_PROMPT_ROWS
  // widens the pass (4096 = the widest pass the arena plans). Only honoured
  // while the F16 route is on — the Glimmer family profile's default
  // (src/models/glimmer/glimmer_profile.hpp), whose reader this mirrors; the
  // switches are read once in glimmer_prefill.hip, so both need a restart.
  // Two pieces of a prompt that run as a pair, or a whole run of the NPU, are
  // not cut apart for a checkpoint.
  [[nodiscard]] std::size_t PromptCheckpointInterval() const override {
    if (model_->GetConfig().attention_only) {
      static const bool f16 = superroc::models::glimmer::ResolveProfileBool(
          "SUPERROC_GLIMMER_F16_PREFILL",
          superroc::models::glimmer::kGlimmerFamilyProfile.f16_prefill);
      static const std::size_t rows = [] {
        const char* e = std::getenv("SUPERROC_GLIMMER_PROMPT_ROWS");
        const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 2048;
        return v == 4096 ? std::size_t{4096} : std::size_t{2048};
      }();
      if (f16 && rows != 2048) {
        return rows;
      }
    }
    const std::size_t base =
        model_->GetConfig().inkling2
            ? models::inkling2::Inkling2PrefillChunk()
            : HipTextModelRunner::PromptCheckpointInterval();
    return std::max<std::size_t>(
        {base, hip::QwenNpuPromptRows(),
         hip::QwenPromptPairRows(model_->GetConfig(),
                                 hip::QwenNpuPromptRows() != 0)});
  }
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    // North Mini Code teaches a JSON array in an action block; it is
    // parsed after generation (UnconstrainedNativeTools below).
    if (model_->GetConfig().cohere2moe) {
      return sampling::JsonConstraint::ToolFormat::kCohere2Moe;
    }
    // MiniCPM5 teaches <function name="NAME"><param name="P">VALUE</param>.
    // Flint's template teaches <tool_call>NAME<arg_key>K</arg_key>...
    if (model_->GetConfig().minicpm5) {
      return sampling::JsonConstraint::ToolFormat::kMiniCpm5;
    }
    return model_->GetConfig().flint
               ? sampling::JsonConstraint::ToolFormat::kFlint
               : sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenTextRunner(
      std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
      std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model = nullptr,
      std::shared_ptr<const hip::QwenMtpGpuModel> mtp_model = nullptr,
      speculative::SpeculativeOptions speculative_options = {},
      std::string artifact_fingerprint = {},
      std::string draft_artifact_fingerprint = {},
      std::shared_ptr<models::inkling2::vision::Encoder> inkling_vision =
          nullptr,
      std::shared_ptr<const hip::InkDsparkGpuModel> ink_dspark_model = nullptr,
      bool pair_mode = false, std::string second_draft_artifact = {},
      std::uint32_t prompt_batch = hip::QwenExecutionPolicy::kPromptBatch)
      : model_(std::move(model)),
        dflash_model_(std::move(dflash_model)),
        mtp_model_(std::move(mtp_model)),
        ink_dspark_model_(std::move(ink_dspark_model)),
        max_context_(max_context),
        speculative_options_(speculative_options),
        execution_policy_(hip::QwenExecutionPolicy::Production()),
        pair_mode_(pair_mode),
        second_draft_artifact_(std::move(second_draft_artifact)),
        inkling_vision_(std::move(inkling_vision)) {
    execution_policy_.prompt_batch = prompt_batch;
    execution_policy_.shared_prompt_bytes = SharedMemory(prompt_batch);
    // model_ is declared after glimmer_vision_, so the shared_ptr copy has
    // to wait for the init list: the base's members are up here, model_ is
    // not constructed until every member above ran.
    glimmer_vision_ = model_->GlimmerVisionEncoder();
    const bool ink_dual = speculative_options_.dspark_threshold != 0;
    if (ink_dual && (!model_->GetConfig().inkling2 || pair_mode_ ||
                     dflash_model_ == nullptr || ink_dspark_model_ == nullptr ||
                     mtp_model_ != nullptr)) {
      throw std::invalid_argument(
          "DFlash2+DSpark requires an Inkling 2 target and both drafters");
    }
    if (!pair_mode_ && !ink_dual &&
        (dflash_model_ != nullptr) + (mtp_model_ != nullptr) +
                (ink_dspark_model_ != nullptr) >
            1) {
      throw std::invalid_argument(
          "Qwen runner accepts one speculative draft backend");
    }
    if (pair_mode_ && (dflash_model_ == nullptr || mtp_model_ == nullptr ||
                       ink_dspark_model_ != nullptr)) {
      throw std::invalid_argument(
          "Qwen pair mode requires exactly the DFlash2 and MTP drafters");
    }
    // Glimmer, Flint and llama: fp32 KV with the fp16 plane; LFM2: its own
    // token-major KV (SUPERROC_LFM2_KV=fp32 for the reference). The same
    // decision `superroc bench` makes.
    hip::ApplyFamilyExecutionPolicy(model_->GetConfig(), execution_policy_);
    if (superroc::core::IsLfm2Family(model_->GetConfig().architecture)) {
      lfm2_variant_ =
          tokenization::Lfm2TemplateVariantForGguf(model_->GetReader());
      if (const auto note = hip::Lfm2F16DenseNote(model_->GetWeights());
          !note.empty())
        std::cerr << note << "\n";
    }
    // NANBEIGE CHAT: the GGUF carries its own ChatML-plus-reasoning template.
    // A base llama GGUF has no such template and keeps the plain
    // concatenation path.
    nanbeige_chat_ =
        model_->GetConfig().llama && IsNanbeigeChat(model_->GetReader());
    maker_ = models::IdentifyMakerModel(model_->GetReader());
    // The executor's Create applies the same upgrade centrally; the runner
    // resolves it here too so its disk identity and state ABI describe the
    // cache the executor actually allocates. One runner owns one session's
    // policy, so the single-session gate matches Create.
    if (execution_policy_.kv_cache_storage == hip::QwenKvCacheStorage::kFp16 &&
        !model_->GetConfig().llama && !model_->GetConfig().flint &&
        !superroc::core::IsLfm2Family(model_->GetConfig().architecture) &&
        !model_->GetConfig().attention_only) {
      execution_policy_.kv_cache_storage =
          hip::ResolveKv8CacheStorage(model_->GetConfig(), /*session_count=*/1);
    }
    if (!ink_dual && !artifact_fingerprint.empty()) {
      // Persistent snapshots cover DFlash and MTP sessions: the identity
      // encodes the draft artifact, and each draft backend persists its draft
      // KV prefix next to the target state, so a file written without a
      // drafter never restores into a drafter session and vice versa. The
      // Ink DSpark backend persists an empty payload (restore is a cold
      // drafter) under the same identity rule.
      const bool speculative =
          dflash_model_ != nullptr || mtp_model_ != nullptr ||
          ink_dspark_model_ != nullptr || speculative_options_.prompt_lookup;
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenCompatibilityIdentity(
              artifact_fingerprint, draft_artifact_fingerprint, max_context_,
              execution_policy_, speculative, speculative_options_,
              superroc::core::IsLfm2Family(model_->GetConfig().architecture),
              model_->GetConfig().flint, mtp_model_ != nullptr,
              model_->GetConfig().minicpm5, model_->GetConfig().cohere2moe,
              pair_mode_, second_draft_artifact_,
              model_->GetConfig().attention_only,
              hip::MoeF16PromptRoute(model_->GetWeights())),
          .payload_version = kQwenPersistentPayloadVersion,
      };
    }
  }

  [[nodiscard]] std::size_t InkRowThreshold() const noexcept {
    if (!model_->GetConfig().inkling2 || !dflash_model_ || ink_dspark_model_ ||
        !models::inkling2::Inkling2BatchSessionsEnabled())
      return 9;
    for (auto key : {"SUPERROC_INK_ATTN_FUSE", "SUPERROC_INK_DATTN_V2"}) {
      const char* flag = core::GetEnv(key);
      if (flag && *flag == '0')
        return 9;
    }
    if (const char* v = core::GetEnv("SUPERROC_INK_ROWS_MULTI"); v && *v) {
      char* end = nullptr;
      const long mask = std::strtol(v, &end, 0);
      if (*end || mask < 0 || mask > 2047 || (mask & 96) != 96)
        return 9;
    }
    static const char* limit = core::GetEnv("SUPERROC_INK_AUTO_ROWS");
    return limit && *limit >= '2' && *limit <= '8' && !limit[1] ? *limit - '0'
                                                                : 9;
  }

  [[nodiscard]] bool SpeculationEnabled() const noexcept {
    return dflash_model_ != nullptr || mtp_model_ != nullptr ||
           ink_dspark_model_ != nullptr || speculative_options_.prompt_lookup;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative_enabled = SpeculationEnabled();
    // Draft snapshots do not currently tag their active backend. A new
    // request must prime from zero even if its text shares a cached prefix.
    const bool reusable = speculative_options_.dspark_threshold == 0;
    return {
        .model_id = model_->GetConfig().model_name,
        .state_abi =
            model_->GetConfig().attention_only
                ? std::string(RingKvStateAbi(speculative_enabled))
            : model_->GetConfig().flint
                ? std::string(FlintStateAbi(execution_policy_.glimmer_fp16_kv))
            : superroc::core::IsLfm2Family(model_->GetConfig().architecture)
                ? std::string(
                      Lfm2StateAbi(speculative_enabled,
                                   execution_policy_.UsesFp16AttentionKv()))
                : std::string(QwenStateAbi(
                      speculative_enabled, execution_policy_.kv_cache_storage,
                      execution_policy_.UsesBf16RecurrentState())),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                // Flint's dense-down vendor BLAS is batch-shape
                // dependent, so concurrent sessions diverged when the
                // scheduler sliced their chunks (512-token bounded steps
                // while a peer captured or decoded). Flint keeps its own
                // checkpoint schedule alone and with others present.
                .deterministic_prefill_cuts = model_->GetConfig().flint,
                .snapshot = reusable,
                .fork = reusable,
                .final_token_advance_required = !speculative_enabled,
                // LLAMA: TokenText pieces are not Decode()-exact.
                .incremental_text_is_exact =
                    RunnerIncrementalTextIsExact(model_->GetConfig().llama),
                .multi_token_decode = speculative_enabled,
                .drafts_only_from_text = dflash_model_ == nullptr &&
                                         mtp_model_ == nullptr &&
                                         ink_dspark_model_ == nullptr,
                // LFM2 and Inkling 2 verify per session: the batched
                // verifier kernels assume the Qwen DeltaNet stack (see
                // ForwardVerificationChunk).
                .batched_multi_token_decode =
                    speculative_enabled &&
                    !superroc::core::IsLfm2Family(
                        model_->GetConfig().architecture) &&
                    (!model_->GetConfig().inkling2 || InkRowThreshold() <= 8) &&
                    MaximumDecodeBatchWidth() > 1,
                .batched_multi_token_decode_max_width =
                    speculative_enabled &&
                            !superroc::core::IsLfm2Family(
                                model_->GetConfig().architecture) &&
                            (!model_->GetConfig().inkling2 ||
                             InkRowThreshold() <= 8)
                        ? MaximumDecodeBatchWidth()
                        : 0,
                .prefix_reuse = reusable,
                .in_pass_checkpoint = reusable,
                // The copy is a whole snapshot of its own, as one between two
                // passes is. The canonical mode fixes the passes by other
                // rules (docs/KV-CACHE.md).
                .in_pass_checkpoint_disk =
                    reusable && !::superroc::core::CanonicalCacheOn(),
                .in_pass_grid = reusable && CopiesInsidePasses(),
                // Each prompt copy is a real device copy (27B, KAT, Ornith
                // MoE and their MTP / DFlash2 drafters): the host floor
                // governs this runner. DeepSeek and Flash-Next share
                // session rows, so they leave the capability false.
                .snapshot_device_copies = reusable,
                .snapshot_local_vram = reusable && hip::RequiresLocalVram(),
                .prompt_min_pass_rows =
                    hip::MoeF16PromptMinRows(model_->GetWeights()),
            },
        .persistence = persistence_,
    };
  }

  /// What one session allocates at `context` with prompt passes of
  /// `prompt_batch` tokens, drafter included.
  [[nodiscard]] hip::QwenGpuMemoryUsage SessionMemory(
      std::uint32_t context, std::uint32_t prompt_batch) const {
    auto policy = execution_policy_;
    policy.prompt_batch = prompt_batch;
    auto usage = hip::QwenGpuExecutor::EstimateMemoryUsage(model_->GetConfig(),
                                                           context, policy);
    if (dflash_model_ != nullptr) {
      const auto draft = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *dflash_model_, context, MaximumDecodeBatchWidth());
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
    }
    if (mtp_model_ != nullptr) {
      const auto draft =
          hip::QwenMtpGpuExecutor::EstimateMemoryUsage(*mtp_model_, context);
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
    }
    if (model_->MediaEncoders())
      usage.temporary_scratch_bytes +=
          model_->MediaEncoders()->ScratchBytes(context);
    usage.temporary_scratch_bytes += hip::QwenGpuArena::EstimateLaterBytes(
        model_->GetConfig(), context, policy,
        SpeculationEnabled() || sampling::GrammarDraftEnabled(),
        speculative_options_.dspark_threshold == 0);
    usage.temporary_scratch_bytes += hip::QwenGpuExecutor::PromptHiddenBytes(
        model_->GetConfig(), context, policy, PromptHiddenLayers());
    return usage;
  }

  /// How many layers of a prompt's rows the drafters read, at most.
  [[nodiscard]] std::size_t PromptHiddenLayers() const {
    std::size_t layers = 0;
    if (dflash_model_ != nullptr)
      layers += dflash_model_->GetDFlashConfig().target_layer_ids.size();
    if (mtp_model_ != nullptr)
      ++layers;
    return layers;
  }

  /// Whether a prompt pass over packed 4-bit experts takes the F16 route.
  [[nodiscard]] bool PromptExpertsOnF16(const auto& layer) const {
    const auto& config = model_->GetConfig();
    if (!models::qwen::QwenMoeShapeFitsF16(
            static_cast<int>(config.hidden_size),
            static_cast<int>(config.expert_feed_forward_length),
            static_cast<int>(config.expert_count),
            static_cast<int>(config.expert_used_count)))
      return false;
    return config.lfm2
               ? hip::Lfm2PromptExpertsOnF16(model_->GetWeights())
               : MoeF16ExpertsOn() &&
                     models::qwen::QwenMoeExpertsFitF16(
                         layer.ffn_gate_exps.type, layer.ffn_up_exps.type,
                         layer.ffn_down_exps.type);
  }

  /// What all sessions share beside the weights: the workspace
  /// of an Inkling 2 pass, or the scratch of a prompt pass over experts: the
  /// larger of the grouped route's and, where it can run, the F16 route's with
  /// the shared expert beside it.
  [[nodiscard]] std::size_t SharedMemory(std::uint32_t prompt_batch) const {
    const auto& config = model_->GetConfig();
    if (config.inkling2) {
      return models::inkling2::PromptWorkspaceBytes(
          config, models::inkling2::Inkling2PrefillChunk());
    }
    const auto* layer = models::FirstExpertLayer(model_->GetWeights().layers);
    if (layer == nullptr)
      return 0;
    if (!hip::IsRocmFp4(layer->ffn_gate_exps.type)) {
      // Flint's own pass over stock experts gathers its rows per expert.
      return config.flint && !config.minicpm5
                 ? hip::QwenExecutionPolicy::LongestPass(prompt_batch) *
                       (std::size_t{2} * config.hidden_size +
                        std::size_t{2} * config.expert_used_count) *
                       sizeof(float)
                 : 0;
    }
    const int tokens =
        static_cast<int>(hip::QwenExecutionPolicy::LongestPass(prompt_batch));
    const int used = static_cast<int>(config.expert_used_count);
    const int experts = static_cast<int>(config.expert_count);
    const int hidden = static_cast<int>(config.hidden_size);
    const int ff = static_cast<int>(config.expert_feed_forward_length);
    const int shared_ff =
        static_cast<int>(config.expert_shared_feed_forward_length);
    const std::size_t grouped =
        KatMoeGroupedScratchBytes(tokens, used, experts, hidden, ff, shared_ff);
    if (!PromptExpertsOnF16(*layer))
      return grouped;
    return std::max(
        grouped,
        QwenMoeRoutedF16ScratchBytes(tokens, used, experts, hidden, ff) +
            KatMoeGroupedScratchBytes(tokens, 1, 1, hidden, shared_ff,
                                      shared_ff));
  }

  /// Takes the experts' part of SharedMemory now, so that no request has to ask
  /// for it when the GPU's memory is full. What does not fit is asked for by
  /// the first pass that needs it, as before. Inkling 2 and the pass over stock
  /// experts keep their own way.
  void ReserveSharedMemory() const {
    const auto& config = model_->GetConfig();
    const auto* layer = models::FirstExpertLayer(model_->GetWeights().layers);
    if (config.inkling2 || layer == nullptr ||
        !hip::IsRocmFp4(layer->ffn_gate_exps.type))
      return;
    const int tokens = static_cast<int>(
        hip::QwenExecutionPolicy::LongestPass(execution_policy_.prompt_batch));
    const int used = static_cast<int>(config.expert_used_count);
    const int experts = static_cast<int>(config.expert_count);
    const int hidden = static_cast<int>(config.hidden_size);
    const int ff = static_cast<int>(config.expert_feed_forward_length);
    const int shared_ff =
        static_cast<int>(config.expert_shared_feed_forward_length);
    bool fits =
        PromptExpertsOnF16(*layer)
            ? ReserveQwenMoeRoutedF16Scratch(tokens, used, experts, hidden, ff)
            : ReserveKatMoeGroupedScratch(tokens, used, experts, hidden, ff);
    if (fits && shared_ff > 0)
      fits = ReserveKatMoeGroupedScratch(tokens, 1, 1, hidden, shared_ff);
    if (!fits)
      Logger::Warn(
          "loader",
          "event=prompt_scratch_not_reserved bytes=" +
              std::to_string(SharedMemory(execution_policy_.prompt_batch)) +
              " detail=the GPU memory is full; a long prompt can "
              "fail until some of it is free");
  }

  /// The largest context `sessions` sessions have GPU memory for now, up to
  /// this runner's own, and the prompt pass to serve it with; this runner's own
  /// when the memory cannot be read. Leaves room for what the estimate does not
  /// name: tile slots, small buffers, and the code and graphs of the warm-up
  /// (about 95 MiB on the smallest models). A context the user asked for (not
  /// `automatic`) that fits only without that room is served with the narrowest
  /// pass.
  /// `released` is GPU memory that is still in use now and free by then.
  [[nodiscard]] SessionFit FittingSession(std::size_t sessions, bool automatic,
                                          std::size_t released = 0) const {
    auto memory = SessionGpuMemory();
    const auto widest = execution_policy_.prompt_batch;
    if (!memory)
      return {.context = max_context_, .prompt_batch = widest};
    memory->free_bytes += released;
    constexpr std::size_t kSpare = 64ULL << 20;
    const auto largest = [&](std::uint32_t pass, std::size_t spare) {
      const auto claim = [&](std::uint32_t context) {
        const auto usage = SessionMemory(context, pass);
        return usage.request_state_bytes + usage.temporary_scratch_bytes;
      };
      // The other programs of the machine live in the same memory and may
      // grow; a context the user asked for may take that room, so only the
      // automatic fit keeps it.
      if (!automatic) {
        const std::size_t taken = spare + SharedMemory(pass);
        return LargestFittingContext(
            max_context_, sessions,
            memory->UsableBytes() > taken ? memory->UsableBytes() - taken : 0,
            claim);
      }
      return FitAutomaticContext(max_context_, sessions, memory->free_bytes,
                                 memory->limit_bytes, !hip::RequiresLocalVram(),
                                 spare + SharedMemory(pass), claim, automatic);
    };
    std::vector<std::uint32_t> passes{widest};
    // Inkling 2 keeps its own pass, whatever is asked for here.
    while (!model_->GetConfig().inkling2 &&
           passes.back() / 2 >= hip::QwenExecutionPolicy::kMinPromptBatch)
      passes.push_back(passes.back() / 2);
    const auto roomy = [&](std::uint32_t pass) {
      return largest(pass, kSpare * (1 + sessions));
    };
    const auto tight = [&](std::uint32_t pass) { return largest(pass, 0); };
    return automatic ? FitSession(max_context_, passes, roomy)
                     : FitSession(max_context_, passes, roomy, tight);
  }

  /// The sessions of a server that was not told how many.
  [[nodiscard]] std::size_t AutomaticSessionCount() const {
    const auto memory = SessionGpuMemory();
    if (!memory)
      return 1;
    const auto pass = execution_policy_.prompt_batch;
    return AutomaticSessions(max_context_, memory->free_bytes,
                             memory->limit_bytes, !hip::RequiresLocalVram(),
                             SharedMemory(pass), [&](std::uint32_t context) {
                               const auto usage = SessionMemory(context, pass);
                               return usage.request_state_bytes +
                                      usage.temporary_scratch_bytes;
                             });
  }

  /// How many sessions the server creates, for the limit they share with the
  /// saved prompt copies.
  void SetSessionCount(std::size_t sessions) noexcept {
    session_count_ = sessions;
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const auto usage =
        SessionMemory(max_context_, execution_policy_.prompt_batch);
    std::size_t resident_weights = model_->GetResidentBytes();
    // The NPU's copy of the weights, at most: the executor takes its own
    // share when it is made, and GetMemoryUsage reports it exactly from then
    // on. Nothing is claimed for a model an NPU cannot take.
    resident_weights += hip::QwenNpuWeightCopyCeilingBytes(
        model_->GetWeights(), execution_policy_.prompt_batch);
    resident_weights +=
        hip::GlimmerNpuWeightCopyCeilingBytes(model_->GetWeights());
    if (dflash_model_ != nullptr)
      resident_weights += dflash_model_->GetPackedWeightBytes();
    if (mtp_model_ != nullptr)
      resident_weights += mtp_model_->GetPackedWeightBytes();
    std::optional<std::size_t> capacity;
    std::optional<std::size_t> copies;  // GPU memory for saved prompt copies
    if (const auto memory = SessionGpuMemory()) {
      capacity = memory->UsableBytes();
      const std::size_t shared = SharedMemory(execution_policy_.prompt_batch);
      const std::size_t held =
          KatMoeGroupedScratchHeldBytes() + QwenMoeRoutedF16ScratchHeldBytes();
      const std::size_t pending = shared > held ? shared - held : 0;
      copies = PromptCopyBudgetBytes(
          memory->free_bytes > pending ? memory->free_bytes - pending : 0,
          memory->limit_bytes,
          session_count_ *
                  (usage.request_state_bytes + usage.temporary_scratch_bytes) +
              shared,
          hip::RequiresLocalVram());
    }
    // Snapshot buffers are device allocations, but on a unified-memory APU
    // they are carved from the same RAM as every host allocation, and HIP's
    // free figure does not see host pressure. The static cap is fixed; the
    // host floor binds live on top of it.
    std::size_t snapshot_capacity =
        TextRunnerRamCacheOptions::kAutomaticMaxBytes;
    std::size_t snapshot_ceiling = SystemSnapshotCeilingBytes();
    if (copies.has_value()) {
      snapshot_capacity = std::min(snapshot_capacity, *copies);
      snapshot_ceiling = hip::RequiresLocalVram()
                             ? *copies
                             : std::min(snapshot_ceiling, *copies);
    }
    return {
        .resident_weights_bytes = resident_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = usage.request_state_bytes,
        .temporary_scratch_bytes = usage.temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Only families with a real cross-session batched decode path may
    // advertise one. Everything else (Inkling 2, LFM2, Flint, Llama, and
    // Glimmer's attention-only path without its switch) decodes through its
    // own single-session kernels: advertising a batched width made -j >= 2
    // route those sessions into the Qwen-only ForwardTokenBatch, which
    // page-faults the GPU. Without a batched plan the scheduler runs
    // StepDecodeBatch's serial loop per session. See
    // ModelConfig::HasBatchedDecodePath.
    // Report actual session widths, including C6. Speculation reserves up to
    // eight token rows per session in the coordinator's existing scratch.
    // Inkling 2 has its own cross-session rows batch, advertised only when its
    // switch (SUPERROC_INK_BATCH_SESSIONS=1) is on; the serial guard stays the
    // default. See ExecuteInkling2DecodeRowsMulti.
    const bool inkling2_batch =
        model_->GetConfig().inkling2 &&
        models::inkling2::Inkling2BatchSessionsEnabled();
    // The inkling2 cross-session rows batch is a single-token decode
    // step. With a speculative backend loaded the scheduler takes the
    // multi-token verify step instead, and the only multi-session verifier is
    // the Qwen DeltaNet stack (ForwardVerificationBatch), which has no
    // inkling2 branch; advertising a batched width there fails every request
    // at its first decode step. Keep that case serial: the per-session
    // speculative path is exact, just not batched.
    if (inkling2_batch && SpeculationEnabled() && InkRowThreshold() > 8) {
      static const bool guarded_logged = [] {
        Logger::Info(
            "serve",
            "event=inkling2_batch_guard inkling2 BATCH_SESSIONS=1 with a "
            "speculative backend loaded: not advertising a batched decode "
            "width (no inkling2 multi-session speculative verifier); sessions "
            "decode serially");
        return true;
      }();
      (void)guarded_logged;
    }
    const bool inkling2_batch_advertise =
        inkling2_batch && (!SpeculationEnabled() || InkRowThreshold() <= 8);
    // Flint has its own cross-session rows batch (ExecuteFlintDecodeRowsMulti),
    // advertised only when SUPERROC_FLINT_BATCH_SESSIONS=1 is on. As with
    // Inkling 2, a speculative backend or a prompt-lookup drafter means the
    // scheduler takes the multi-token verify step, which has no flint
    // multi-session form, so keep those sessions serial and say why once.
    const bool flint_batch =
        model_->GetConfig().flint && models::flint::FlintBatchSessionsEnabled();
    if (flint_batch && SpeculationEnabled()) {
      static const bool flint_guarded_logged = [] {
        Logger::Info(
            "serve",
            "event=flint_batch_guard flint BATCH_SESSIONS=1 with a "
            "speculative backend or prompt lookup loaded: not advertising a "
            "batched decode width (no flint multi-session speculative "
            "verifier); sessions decode serially");
        return true;
      }();
      (void)flint_guarded_logged;
    }
    const bool flint_batch_advertise = flint_batch && !SpeculationEnabled();
    // Glimmer has its own cross-session rows pass
    // (ForwardGlimmerVerificationBatch), advertised only when
    // SUPERROC_GLIMMER_BATCH_SESSIONS=1 is on. Unlike Inkling 2 and Flint
    // it stays advertised with a speculative backend: the same rows pass
    // is the multi-session verifier, reached through DecodeBatch, while
    // AdvanceBatch covers the non-speculative step.
    const bool glimmer_batch_advertise =
        model_->GetConfig().attention_only &&
        models::glimmer::GlimmerBatchSessionsEnabled();
    if (model_->GetConfig().HasBatchedDecodePath() ||
        inkling2_batch_advertise || flint_batch_advertise ||
        glimmer_batch_advertise) {
      for (std::size_t width = 2; width <= MaximumDecodeBatchWidth(); ++width) {
        plans.push_back({
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = width,
        });
      }
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    if (model_->GetConfig().llama) {
      const auto* tok = model_->GetLlamaTokenizer();
      const std::uint32_t n = tok != nullptr ? tok->Size() : 0;
      return std::make_shared<const sampling::ConstraintVocabulary>(
          n, [tok](std::uint32_t id) {
            return sampling::ConstraintVocabulary::Piece{
                tok != nullptr ? tok->TokenText(static_cast<std::int32_t>(id))
                               : std::string{},
                tok != nullptr && tok->IsStop(static_cast<std::int32_t>(id))};
          });
    }
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->GetTokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->GetTokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    if (model_->GetConfig().llama) {
      const auto* tok = model_->GetLlamaTokenizer();
      return tok != nullptr ? tok->Size() : 0;
    }
    return static_cast<std::uint32_t>(model_->GetTokenizer().GetVocabSize());
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return QwenChassisReasoningTags(model_->GetConfig(), lfm2_variant_,
                                    nanbeige_chat_);
  }
  [[nodiscard]] std::string ReasoningForcedEnd(
      const ChatRequest& request) const override {
    return MuseChannelParse() && !request.tools.empty() &&
                   request.tool_choice != ChatRequest::ToolChoice::kNone
               ? GlimmerForcedEndWithTools()
               : TextModelRunner::ReasoningForcedEnd(request);
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return TokenizeWithFraming(text, true);
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return TokenizeWithFraming(text, false, false);
  }
  // A tag stands in the middle of a reply: no start-of-text token in front.
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return TokenizeWithFraming(text, false);
  }

  // LLAMA: SpmTokenizer::Encode(add_special) already prepends the BOS its
  // GGUF asks for, so Tokenize is complete here and RawPromptBos stays
  // nullopt. Every other family encodes flag-blind and reports the GGUF BOS.
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override {
    if (model_->GetConfig().llama) {
      return std::nullopt;
    }
    return model_->GetTokenizer().RawPromptBos();
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    // GLIMMER: pinned Onyx ATEM template, including tool definitions and
    // tool-role / assistant tool-call history inside GlimmerRender.
    if (model_->GetConfig().attention_only) {
      // C++20 span has no range constructor. Build it from pointer and size.
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      // 1.5 files carry their own pinned template and renderer; 1.0 files
      // keep GlimmerRender.
      if (tokenization::HasGlimmer15Template(model_->GetReader())) {
        // The official 1.5 template re-renders a replayed assistant turn
        // without reasoning_content as a bare to=user body, so a client that
        // drops it breaks the serving cache's generated frontier at the
        // first assistant-turn token. The renderer is pinned to the template
        // (the goldens), so the fix is engine-side: restore the reasoning
        // this server generated into the echo. A non-matching echo restores
        // nothing and renders exactly as before.
        std::vector<tokenization::ChatMessage> restored_messages;
        if (auto restored = RestoreGeneratedReasoning(request.messages,
                                                      request.client_id)) {
          restored_messages = std::move(*restored);
        }
        const auto messages =
            restored_messages.empty()
                ? std::span<const tokenization::ChatMessage>(
                      request.messages.data(), request.messages.size())
                : std::span<const tokenization::ChatMessage>(
                      restored_messages.data(), restored_messages.size());
        return tokenization::Glimmer15RenderAndTokenize(
            model_->GetTokenizer(), messages, tools,
            QwenChatOptions(request, max_context_, Maker()));
      }
      return tokenization::GlimmerRenderAndTokenize(
          model_->GetTokenizer(), messages, tools,
          QwenChatOptions(request, max_context_, Maker()));
    }
    // LFM2: pinned lfm2moe template, same span/tool_choice handling.
    if (superroc::core::IsLfm2Family(model_->GetConfig().architecture)) {
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      if (lfm2_variant_ == nullptr)
        return std::nullopt;
      const auto options = QwenChatOptions(request, max_context_, Maker());
      return tokenization::Lfm2RenderAndTokenize(model_->GetTokenizer(),
                                                 messages, tools, options,
                                                 nullptr, *lfm2_variant_);
    }
    if (model_->GetConfig().cohere2moe) {
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      return tokenization::NorthRenderAndTokenize(
          model_->GetTokenizer(), messages, tools,
          QwenChatOptions(request, max_context_, Maker()));
    }
    if (model_->GetConfig().minicpm5) {
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      return tokenization::MiniCpm5RenderAndTokenize(
          model_->GetTokenizer(), messages, tools,
          QwenChatOptions(request, max_context_, Maker()));
    }
    if (model_->GetConfig().flint) {
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      const auto options = QwenChatOptions(request, max_context_, Maker());
      return tokenization::FlintRenderAndTokenize(model_->GetTokenizer(),
                                                  messages, tools, options);
    }
    if (model_->GetConfig().llama) {
      // LLAMA: content plus framing_suffix (structured-output
      // instructions); tool requests are refused, not silently dropped.
      if (nanbeige_chat_) {
        const auto messages = std::span<const tokenization::ChatMessage>(
            request.messages.data(), request.messages.size());
        const auto tools =
            request.tool_choice == ChatRequest::ToolChoice::kNone
                ? std::span<const tokenization::ChatTool>{}
                : std::span<const tokenization::ChatTool>(request.tools.data(),
                                                          request.tools.size());
        std::string error;
        const auto rendered = NanbeigeRender(
            messages, tools, QwenChatOptions(request, max_context_, Maker()),
            &error);
        if (!rendered.has_value()) {
          return std::nullopt;
        }
        return Tokenize(*rendered);
      }
      // SR-03: client content overlapping a control spelling is encoded with
      // special parsing off; otherwise the render encodes exactly as before.
      std::vector<core::TextSpan> spans;
      const auto rendered = LlamaRenderPrompt(request, &spans);
      if (!rendered.has_value()) {
        return std::nullopt;
      }
      const auto* tok = model_->GetLlamaTokenizer();
      if (tok == nullptr) {
        return std::vector<TextRunnerToken>{};
      }
      const auto spellings = tok->SpecialSpellings();
      return core::EncodeWithContentSpans<TextRunnerToken>(
          *rendered, spans, spellings,
          [&](std::size_t offset, std::string_view piece, bool parse_special) {
            models::llama::SpmTokenizer::EncodeOptions options;
            // BOS once, at the very start only.
            options.add_special = (offset == 0);
            options.parse_special = parse_special;
            const auto ids = tok->Encode(piece, options);
            std::vector<TextRunnerToken> out;
            out.reserve(ids.size());
            for (const std::int32_t id : ids) {
              out.push_back(static_cast<TextRunnerToken>(id));
            }
            return out;
          });
    }
    // Inkling 2: pinned Inkling2Render — tools, the
    // "Thinking effort level" line (from reasoning_strength) and tool
    // results are all rendered there; tool_choice kNone drops the tools.
    if (model_->GetConfig().inkling2) {
      const auto messages = std::span<const tokenization::ChatMessage>(
          request.messages.data(), request.messages.size());
      const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                             ? std::span<const tokenization::ChatTool>{}
                             : std::span<const tokenization::ChatTool>(
                                   request.tools.data(), request.tools.size());
      auto options = QwenChatOptions(request, max_context_, Maker());
      return tokenization::Inkling2RenderAndTokenize(model_->GetTokenizer(),
                                                     messages, tools, options);
    }
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->GetTokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_, Maker()));
  }

  // Inkling 2 vision: render the image slots, encode each image once
  // with the model's mmproj, and pack the rows plus the cache identity into
  // an InklingImageContext. Slot order is message order, and within a
  // message byte-offset order (equal offsets keep input order) — the same
  // order vision::Place assigns markers to slots. Throws fail-closed like
  // the Qwen vision prompt (bad bytes, oversize images, row/slot mismatch,
  // or images without --mmproj).
  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareInklingVisionPrompt(
      const ChatRequest& request) const {
    if (inkling_vision_ == nullptr) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj sidecar");
    }
    const auto messages = std::span<const tokenization::ChatMessage>(
        request.messages.data(), request.messages.size());
    const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                           ? std::span<const tokenization::ChatTool>{}
                           : std::span<const tokenization::ChatTool>(
                                 request.tools.data(), request.tools.size());
    std::vector<models::inkling2::vision::Placement> slots;
    std::string render_error;
    auto options = QwenChatOptions(request, max_context_, Maker());
    auto tokens = tokenization::Inkling2RenderAndTokenize(
        model_->GetTokenizer(), messages, tools, options, &render_error,
        &slots);
    if (!tokens.has_value()) {
      // The client's pictures, not the server: too many for the context, or
      // one that cannot be read.
      if (render_error == tokenization::kTooManyImageTokens)
        throw std::length_error(render_error);
      throw std::invalid_argument(render_error.empty()
                                      ? "inkling2 vision prompt render failed"
                                      : render_error);
    }
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> ordered;
    for (const auto& message : request.messages) {
      std::vector<std::size_t> index(message.images.size());
      for (std::size_t i = 0; i < index.size(); ++i) {
        index[i] = i;
      }
      std::stable_sort(
          index.begin(), index.end(), [&](std::size_t a, std::size_t b) {
            if (message.images[a].offset != message.images[b].offset) {
              return message.images[a].offset < message.images[b].offset;
            }
            return a < b;
          });
      for (const std::size_t i : index) {
        ordered.push_back(message.images[i].bytes);
      }
    }
    if (ordered.size() != slots.size()) {
      throw std::logic_error("inkling2 image slot count does not match");
    }
    const auto hidden =
        static_cast<std::uint32_t>(inkling_vision_->OutputWidth());
    if (hidden != model_->GetConfig().hidden_size) {
      throw std::invalid_argument("mmproj projector width does not match");
    }
    const auto hash_u32 = [](crypto::Sha256Hasher& hash, std::uint32_t value) {
      const std::array<std::uint8_t, 4> bytes{
          static_cast<std::uint8_t>(value),
          static_cast<std::uint8_t>(value >> 8),
          static_cast<std::uint8_t>(value >> 16),
          static_cast<std::uint8_t>(value >> 24)};
      hash.Update(bytes);
    };
    auto context = std::make_shared<InklingImageContext>();
    context->hidden = hidden;
    crypto::Sha256Hasher identity;
    identity.Update({reinterpret_cast<const std::uint8_t*>(
                         kInklingVisionIdentityVersion.data()),
                     kInklingVisionIdentityVersion.size()});
    hash_u32(identity, hidden);
    std::vector<core::Image> pixels;
    pixels.reserve(ordered.size());
    std::vector<InklingRowsCache::Key> keys;
    keys.reserve(ordered.size());
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      // Identity of the images strictly before this slot: a different image
      // stops cache reuse at its slot; shared text before it still reuses.
      context->cache_prefixes.push_back(
          {static_cast<std::size_t>(slots[i].pos_begin), {}});
      if (i != 0) {
        const auto prefix = identity.Digest();
        context->cache_prefixes.back().identity.assign(prefix.begin(),
                                                       prefix.end());
      }
      if (ordered[i] == nullptr || ordered[i]->empty()) {
        throw std::invalid_argument("inkling2 image has no bytes");
      }
      core::Image image = core::DecodeImage(*ordered[i]);
      hash_u32(identity, slots[i].pos_begin);
      hash_u32(identity, slots[i].n_tokens);
      crypto::Sha256Hasher picture;
      hash_u32(picture, image.width);
      hash_u32(picture, image.height);
      picture.Update(image.pixels);
      keys.push_back(picture.Finish());
      identity.Update(keys.back());
      pixels.push_back(std::move(image));
    }
    {
      const auto digest = identity.Finish();
      context->cache_identity.assign(digest.begin(), digest.end());
    }
    {
      // The tower reuses scratch across Encode calls; one request's images
      // encode back to back under the runner lock.
      std::lock_guard<std::mutex> lock(inkling_vision_mutex_);
      std::uint32_t row_begin = 0;
      for (std::size_t i = 0; i < pixels.size(); ++i) {
        auto known = inkling_rows_.Find(keys[i]);
        if (known == nullptr) {
          std::string error;
          auto encoded = inkling_vision_->Encode(pixels[i], &error);
          if (encoded.n_tokens <= 0 || encoded.data.empty()) {
            throw std::runtime_error(
                error.empty() ? "inkling2 vision encode produced no rows"
                              : error);
          }
          known =
              std::make_shared<const models::inkling2::vision::Encoder::Output>(
                  std::move(encoded));
          if (request.cache_prompt)
            inkling_rows_.Keep(keys[i], known);
        }
        const auto& encoded = *known;
        if (encoded.width != static_cast<int>(hidden) ||
            encoded.n_tokens != static_cast<int>(slots[i].n_tokens)) {
          throw std::runtime_error(
              "inkling2 vision rows do not match the image slots");
        }
        context->slots.push_back(
            {slots[i].pos_begin, slots[i].n_tokens, row_begin});
        row_begin += slots[i].n_tokens;
        context->rows.insert(context->rows.end(), encoded.data.begin(),
                             encoded.data.end());
      }
    }
    TextPreparedPrompt prepared{std::move(*tokens), std::move(context), 0};
    // Stable frontier like the text path: the template appends messages only.
    auto continuation = request;
    continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
    if (const auto continued = RenderAndTokenize(continuation)) {
      prepared.cache_prefix_tokens = static_cast<std::size_t>(
          std::mismatch(prepared.tokens.begin(), prepared.tokens.end(),
                        continued->begin(), continued->end())
              .first -
          prepared.tokens.begin());
    }
    return prepared;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareToSharedPrefix(
      const ChatRequest& request) const {
    return server::PrepareToSharedPrefix(
        request,
        [this](const ChatRequest& chat) { return RenderAndTokenize(chat); });
  }

  // Muse-Glimmer: the pinned template lays out the prompt and each image
  // part's marker expands in place to one token per merged vision row.
  // Text-only requests take the same RenderAndTokenize path as before.
  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareGlimmerPrompt(
      const ChatRequest& request) const {
    if (glimmer_vision_ == nullptr) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj clip sidecar");
    }
    std::vector<tokenization::ChatMessage> restored_messages;
    if (tokenization::HasGlimmer15Template(model_->GetReader())) {
      // Same reasoning restore as RenderAndTokenize: a replayed assistant
      // turn without reasoning_content must keep the serving cache's
      // generated frontier.
      if (auto restored =
              RestoreGeneratedReasoning(request.messages, request.client_id)) {
        restored_messages = std::move(*restored);
      }
    }
    const auto messages =
        restored_messages.empty()
            ? std::span<const tokenization::ChatMessage>(
                  request.messages.data(), request.messages.size())
            : std::span<const tokenization::ChatMessage>(
                  restored_messages.data(), restored_messages.size());
    const auto tools = request.tool_choice == ChatRequest::ToolChoice::kNone
                           ? std::span<const tokenization::ChatTool>{}
                           : std::span<const tokenization::ChatTool>(
                                 request.tools.data(), request.tools.size());
    std::string error;
    auto prompt = models::glimmer::vision::Prepare(
        model_->GetTokenizer(),
        tokenization::HasGlimmer15Template(model_->GetReader())
            ? models::glimmer::vision::Renderer::kGlimmer15
            : models::glimmer::vision::Renderer::kGlimmer10,
        messages, tools, QwenChatOptions(request, max_context_, Maker()),
        &error);
    if (!prompt.has_value()) {
      Logger::LogFormatted(LogLevel::kDebug, "serve",
                           "event=glimmer_prompt_rejected error=%s",
                           error.c_str());
      throw std::invalid_argument(
          error.empty() ? "glimmer vision prompt render failed" : error);
    }
    if (prompt->images.empty())
      return GlimmerPreparedPrompt(model_->GetTokenizer(), request,
                                   ThinkingTurnedOff(request),
                                   std::move(prompt->tokens));
    // Image parts in marker order, as vision::Prepare preprocessed them.
    std::vector<const tokenization::ChatMessage::ImagePart*> ordered;
    for (const tokenization::ChatMessage& message : messages) {
      std::vector<const tokenization::ChatMessage::ImagePart*> parts;
      for (const auto& image : message.images)
        parts.push_back(&image);
      std::stable_sort(parts.begin(), parts.end(),
                       [](const auto* left, const auto* right) {
                         return left->offset < right->offset;
                       });
      ordered.insert(ordered.end(), parts.begin(), parts.end());
    }
    if (ordered.size() != prompt->images.size()) {
      throw std::logic_error("glimmer image parts and placeholders disagree");
    }
    const auto hash_u32 = [](crypto::Sha256Hasher& hash, std::uint32_t value) {
      const std::array<std::uint8_t, 4> bytes{
          static_cast<std::uint8_t>(value),
          static_cast<std::uint8_t>(value >> 8),
          static_cast<std::uint8_t>(value >> 16),
          static_cast<std::uint8_t>(value >> 24)};
      hash.Update(bytes);
    };
    auto context = std::make_shared<GlimmerImageContext>();
    crypto::Sha256Hasher identity;
    identity.Update({reinterpret_cast<const std::uint8_t*>(
                         kGlimmerVisionIdentityVersion.data()),
                     kGlimmerVisionIdentityVersion.size()});
    hash_u32(identity,
             static_cast<std::uint32_t>(glimmer_vision_->IsGlimmer15()));
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      context->cache_prefixes.push_back(
          {static_cast<std::size_t>(prompt->images[i].offset), {}});
      if (i != 0) {
        const auto prefix = identity.Digest();
        context->cache_prefixes.back().identity.assign(prefix.begin(),
                                                       prefix.end());
      }
      const auto* prepared = prompt->images[i].prepared.get();
      hash_u32(identity, prompt->images[i].offset);
      hash_u32(identity, prepared->output_tokens());
      hash_u32(identity, prepared->width);
      hash_u32(identity, prepared->height);
      identity.Update(
          {reinterpret_cast<const std::uint8_t*>(prepared->pixels.data()),
           prepared->pixels.size() * sizeof(float)});
    }
    {
      const auto digest = identity.Finish();
      context->cache_identity.assign(digest.begin(), digest.end());
    }
    context->prompt = std::make_shared<const models::glimmer::vision::Prompt>(
        std::move(*prompt));
    return GlimmerPreparedPrompt(model_->GetTokenizer(), request,
                                 ThinkingTurnedOff(request),
                                 context->prompt->tokens, context);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    // The Qwen vision prompt renders ChatML. Glimmer chat has to use
    // GlimmerRender or the model never opens to=self / ATEM turns.
    if (model_->GetConfig().attention_only) {
      const bool has_images = std::ranges::any_of(
          request.messages, [](const auto& m) { return !m.images.empty(); });
      if (has_images) {
        return PrepareGlimmerPrompt(request);
      }
      auto tokens = RenderAndTokenize(request);
      if (!tokens.has_value()) {
        return std::nullopt;
      }
      return GlimmerPreparedPrompt(model_->GetTokenizer(), request,
                                   ThinkingTurnedOff(request),
                                   std::move(*tokens));
    }
    // LFM2: snapshot before the generation framing, the Flint / DeepSeek
    // stable-frontier rule. The LFM2.5 generation prompt opens <think> (or
    // writes <think></think>) after "assistant\n"; a client that resends the
    // assistant turn without its reasoning diverges there, so a snapshot at
    // the prompt end never matched the next turn and reuse fell back to the
    // last 2048-row grid point (4096 of 4818 tokens).
    if (superroc::core::IsLfm2Family(model_->GetConfig().architecture)) {
      return PrepareToSharedPrefix(request);
    }
    if (model_->GetConfig().llama) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens.has_value()) {
        return std::nullopt;
      }
      return TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    // Inkling 2: tokens-only like LFM2/Glimmer when the request has no
    // images: with images the vision path below renders the slots,
    // encodes each image once, and returns a context the prefill walk feeds.
    if (model_->GetConfig().inkling2) {
      const bool has_images = std::ranges::any_of(
          request.messages, [](const auto& m) { return !m.images.empty(); });
      if (has_images) {
        return PrepareInklingVisionPrompt(request);
      }
      auto tokens = RenderAndTokenize(request);
      if (!tokens.has_value()) {
        return std::nullopt;
      }
      TextPreparedPrompt prepared{std::move(*tokens), {}, 0};
      // Stable frontier like Flint: Inkling2Render appends messages only
      // (the official template never opens an assistant turn), so the
      // mismatch against a continued render is the reusable prefix. The
      // template and the tokenizer settle that without a second render and
      // tokenise of the whole prompt; a tokenizer that cannot falls back
      // to rendering the continuation. This only gates reuse; capture
      // itself is shared machinery.
      if (const auto frontier = tokenization::Inkling2StableFrontier(
              model_->GetTokenizer(), prepared.tokens)) {
        prepared.cache_prefix_tokens = *frontier;
      } else {
        auto continuation = request;
        continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
        if (const auto continued = RenderAndTokenize(continuation)) {
          prepared.cache_prefix_tokens = static_cast<std::size_t>(
              std::mismatch(prepared.tokens.begin(), prepared.tokens.end(),
                            continued->begin(), continued->end())
                  .first -
              prepared.tokens.begin());
        }
      }
      return prepared;
    }
    if (model_->GetConfig().cohere2moe) {
      // The generation suffix (the chatbot turn and its thinking tag) is
      // outside the stable conversation.
      return PrepareToSharedPrefix(request);
    }
    if (model_->GetConfig().minicpm5) {
      // The generation suffix (<|im_start|>assistant and its think tag) is
      // outside the stable conversation.
      return PrepareToSharedPrefix(request);
    }
    if (model_->GetConfig().flint) {
      // Flint: snapshot before the generation framing (<|assistant|>), the
      // DeepSeek runner's stable-frontier rule. An agent that resends the
      // assistant turn without its reasoning diverges exactly there.
      return PrepareToSharedPrefix(request);
    }
    return PrepareQwenPrompt(request, model_->GetTokenizer(),
                             model_->VisionEncoder(), max_context_,
                             image_cache_, Maker(), model_->MediaEncoders());
  }

  [[nodiscard]] std::optional<std::size_t> CountImagePromptTokens(
      const ChatRequest& request) const override {
    if (model_->MediaEncoders()) {
      const auto tools =
          request.tool_choice == ChatRequest::ToolChoice::kNone
              ? std::span<const tokenization::ChatTool>{}
              : std::span<const tokenization::ChatTool>{request.tools};
      return model_->MediaEncoders()
          ->Prepare(model_->GetTokenizer(), request.messages, tools,
                    QwenChatOptions(request, max_context_, Maker()),
                    std::numeric_limits<std::int32_t>::max(), false)
          .tokens.size();
    }
    if (model_->GetConfig().inkling2) {
      // The rendered prompt already holds the places of the pictures, and
      // PreparePrompt would encode them.
      const auto tokens = RenderAndTokenize(request);
      if (!tokens.has_value()) {
        return std::nullopt;
      }
      return tokens->size();
    }
    if (model_->GetConfig().attention_only) {
      return TextModelRunner::CountImagePromptTokens(request);
    }
    return CountQwenImagePromptTokens(request, model_->GetTokenizer(),
                                      model_->VisionEncoder(), max_context_,
                                      image_cache_, Maker());
  }

  void SetPrefillSampling(
      TextRunnerState& state,
      const sampling::SamplingConfig& sampling) const override {
    RequireQwenState(state).SetRequestSampling(sampling);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    // Inkling 2 vision: the context carries encoded rows, not a Qwen
    // DeviceInput — install them on the session (or clear a previous
    // request's rows) and skip the Qwen vision path, which stays empty for
    // inkling (its vision-input throw needs vision_input_.Bytes() == 0).
    const auto* ink =
        (context != nullptr)
            ? dynamic_cast<const InklingImageContext*>(context.get())
            : nullptr;
    RequireQwenState(state).KeepReplyRows(context ? context->reply_rows
                                                  : nullptr);
    RequireQwenState(state).SetInklingImageRows(ink);
    if (ink != nullptr) {
      return;
    }
    // Muse-Glimmer images: the executor encodes the placeholders lazily.
    if (model_->GetConfig().attention_only) {
      const auto* image =
          (context != nullptr)
              ? dynamic_cast<const GlimmerImageContext*>(context.get())
              : nullptr;
      if (context != nullptr && image == nullptr) {
        throw std::invalid_argument("invalid Glimmer prompt context");
      }
      RequireQwenState(state).executor().ConfigureGlimmerVision(
          image ? image->prompt : nullptr, model_->GlimmerVisionEncoder());
      return;
    }
    RequireQwenState(state).executor().ConfigureVision(QwenPrompt(context),
                                                       model_->VisionEncoder());
  }

  [[nodiscard]] MakerModel Maker() const override { return maker_; }

  [[nodiscard]] std::string SettledOpening(
      const ChatRequest& request) const override {
    // With tools the template ends the prompt with a closed thought of its own,
    // and a grammar decides how a reply begins.
    if (!model_->GetConfig().inkling2 || !request.tools.empty() ||
        request.response_format || !ThinkingTurnedOff(request))
      return {};
    return std::string(tokenization::kInkling2AnswerOpening);
  }

  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    const auto& config = model_->GetConfig();
    if (config.attention_only)
      return "Muse Glimmer models";
    if (config.inkling2)
      return "Inkling 2 models";
    if (config.cohere2moe)
      return "North models";
    if (config.flint)
      return "Flint models";
    if (config.llama && !nanbeige_chat_)
      return "Llama models";
    return {};
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    if (model_->GetConfig().llama) {
      if (nanbeige_chat_) {
        return QwenChatOptions(request, max_context_, Maker()).enable_thinking
                   ? TextGenerationBackend::InitialOutputState::kReasoning
                   : TextGenerationBackend::InitialOutputState::kContent;
      }
      return TextGenerationBackend::InitialOutputState::kContent;
    }
    // Inkling 2: the block tags carry the channel, exactly as parsed —
    // no <think> prefill is ever wanted, so this is content like LLAMA.
    if (model_->GetConfig().inkling2) {
      return TextGenerationBackend::InitialOutputState::kContent;
    }
    if (model_->GetConfig().cohere2moe) {
      // Thinking on prefills the thinking block, so text before its close
      // is reasoning_content. Thinking off already closed that block.
      return QwenChatOptions(request, max_context_, Maker()).enable_thinking
                 ? TextGenerationBackend::InitialOutputState::kReasoning
                 : TextGenerationBackend::InitialOutputState::kContent;
    }
    if (model_->GetConfig().minicpm5) {
      // Thinking on prefills <think>, so text before </think> is
      // reasoning_content. Thinking off already closed that block.
      return QwenChatOptions(request, max_context_, Maker()).enable_thinking
                 ? TextGenerationBackend::InitialOutputState::kReasoning
                 : TextGenerationBackend::InitialOutputState::kContent;
    }
    if (model_->GetConfig().flint)
      return QwenChatOptions(request, max_context_, Maker()).open_thinking
                 ? TextGenerationBackend::InitialOutputState::kReasoning
                 : TextGenerationBackend::InitialOutputState::kAuto;
    // Muse-Glimmer: thinking on opens the to=self reasoning channel; thinking
    // off opens the to=user answer header, so output starts as content.
    if (model_->GetConfig().attention_only)
      return QwenChatOptions(request, max_context_, Maker()).enable_thinking
                 ? TextGenerationBackend::InitialOutputState::kReasoning
                 : TextGenerationBackend::InitialOutputState::kContent;
    // Thinking on means the first Glimmer channel is reasoning. The
    // OpenAI layer splits to=self / to=user; it does not look for <think>.
    // LFM2: a required tool call prefills past </think>, so parsing starts
    // in content even when thinking is on.
    if (model_->GetConfig().lfm2 &&
        request.tool_choice == ChatRequest::ToolChoice::kRequired) {
      return TextGenerationBackend::InitialOutputState::kContent;
    }
    if (lfm2_variant_ != nullptr)
      return Lfm2InitialOutputState(
          *lfm2_variant_,
          QwenChatOptions(request, max_context_, Maker()).enable_thinking);
    return QwenChatOptions(request, max_context_, Maker()).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] bool MuseChannelParse() const override {
    return model_->GetConfig().attention_only;
  }
  [[nodiscard]] bool CommentaryChannel() const override {
    return MuseChannelParse() &&
           tokenization::HasGlimmer15Template(model_->GetReader());
  }

  [[nodiscard]] bool TemplateHoldsSchema() const override {
    return CommentaryChannel();
  }

  // LFM2: LFM2.5 pythonic tool calls
  // (<|tool_call_start|>[f(a='x')]<|tool_call_end|>).
  [[nodiscard]] bool Lfm2PythonicTools() const override {
    return model_->GetConfig().lfm2;
  }

  // Inkling 2: the <|message_model|> block stream parses
  // after generation. Arch-gating is exact here: the flag follows the
  // loaded model's family.
  [[nodiscard]] bool InklingBlockParse() const override {
    return model_->GetConfig().inkling2;
  }

  // North Mini Code: the action-block JSON has no constraint grammar;
  // calls are parsed after generation.
  // Muse-Glimmer: ATEM calls, parsed after generation (no Qwen grammar).
  [[nodiscard]] bool UnconstrainedNativeTools() const override {
    return model_->GetConfig().cohere2moe || model_->GetConfig().attention_only;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    if (model_->GetConfig().llama) {
      const auto* tok = model_->GetLlamaTokenizer();
      if (tok == nullptr) {
        return {};
      }
      std::vector<std::int32_t> ids;
      ids.reserve(tokens.size());
      for (const auto id : tokens) {
        ids.push_back(static_cast<std::int32_t>(id));
      }
      return tok->Decode(ids);
    }
    return model_->GetTokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    auto state = std::make_unique<QwenTextRunnerState>(
        model_, max_context_, dflash_model_, mtp_model_, speculative_options_,
        execution_policy_, ink_dspark_model_);
    const auto& config = model_->GetConfig();
    // The other families keep that state in buffers of the arena.
    if (!state->ReserveRequestMemory(
            (config.inkling2 || config.lfm2) &&
            Descriptor().capabilities.in_pass_checkpoint))
      Logger::Warn("loader",
                   "event=request_memory_not_reserved detail=the memory is "
                   "full; a long prompt can fail until some of it is free");
    return state;
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& qwen = RequireQwenState(state);
    qwen.PreparePrefixReuse(prefix);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qwen = RequireQwenState(state);
    if (offset != qwen.position()) {
      throw std::logic_error(
          "Qwen prefill offset does not match retained state");
    }
    // Every prompt pass writes rows from `offset` on.
    qwen.executor().ClipSnapshotLineage(static_cast<std::uint32_t>(offset));
    if (offset >= prompt.size()) {
      throw std::logic_error("Qwen prefill has no remaining input");
    }
    max_input_tokens = PassRows(qwen, prompt.size() - offset, max_input_tokens);
    // A pending token that ends the prompt takes its own step. With more prompt
    // behind it, it goes in their chunk: a step of its own would read every
    // weight once more for one token, on each turn of an agent.
    // With the canonical cache every prompt token goes through the prompt
    // path: a token consumed with decode arithmetic leaves another state than
    // the same token read in a request that holds the whole history.
    if (max_input_tokens != 0 && offset != 0) {
      if (offset + 1 == prompt.size() &&
          !::superroc::core::CanonicalCacheOn()) {
        if (qwen.ResumeGeneratedToken(prompt[offset], true)) {
          return {.consumed_tokens = 1, .decode_ready = true};
        }
      } else {
        qwen.set_pending_token(std::nullopt);
      }
    }
    if (qwen.speculative()) {
      if (offset == 0) {
        const auto consumed = std::min(max_input_tokens, prompt.size());
        if (consumed == 0) {
          throw std::logic_error(
              "Qwen prefill requires a nonzero token budget");
        }
        // The whole prompt is in scope here; its final length lets the
        // drafter skip rows that can never enter its attention window.
        qwen.PrimeSpeculative(prompt.first(consumed), consumed == prompt.size(),
                              static_cast<std::uint32_t>(prompt.size()),
                              state.prompt_logits_hook());
        return {.consumed_tokens = consumed,
                .decode_ready = consumed == prompt.size()};
      }
      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      if (consumed == 0) {
        throw std::logic_error(
            "Qwen DFlash retained prefix has no suffix to prefill");
      }
      qwen.ExtendSpeculative(prompt.subspan(offset, consumed),
                             offset + consumed == prompt.size(),
                             static_cast<std::uint32_t>(prompt.size()),
                             state.prompt_logits_hook());
      return {
          .consumed_tokens = consumed,
          .decode_ready = offset + consumed == prompt.size(),
      };
    }

    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const bool decode_ready = offset + consumed == prompt.size();
    // Inkling 2 vision: image rows ride one batched pass (V9); the
    // text-only path below is unchanged.
    const auto frontier =
        qwen.HasInklingImages()
            ? qwen.ForwardInklingPrompt(prompt.subspan(offset, consumed),
                                        static_cast<std::uint32_t>(offset),
                                        decode_ready)
            : qwen.executor().ForwardPromptBatch(
                  prompt.subspan(offset, consumed),
                  static_cast<std::uint32_t>(offset), decode_ready);
    qwen.set_position(offset + consumed);
    if (decode_ready) {
      qwen.set_frontier(frontier);
      qwen.StartPlainReply(prompt);
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = decode_ready,
    };
  }

  [[nodiscard]] std::size_t PassRows(const QwenTextRunnerState& qwen,
                                     std::size_t remaining,
                                     std::size_t budget) const {
    return PromptPassRows(remaining, budget,
                          qwen.executor().GetPromptPassRows(),
                          hip::MoeF16PromptMinRows(model_->GetWeights()),
                          qwen.executor().GetMaxPromptBatch());
  }

  /// SUPERROC_INPASS_CHECKPOINT=0 ends a prompt pass at every saved row.
  [[nodiscard]] static bool CopiesInsidePasses() {
    static const bool enabled = [] {
      const char* e = ::superroc::core::GetEnv("SUPERROC_INPASS_CHECKPOINT");
      return e == nullptr || e[0] != '0';
    }();
    return enabled;
  }

  [[nodiscard]] PrefillGridClaim PrefillCheckpointGrid(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> points) const override {
    const auto& qwen = RequireQwenState(state);
    if (!CopiesInsidePasses() || offset != qwen.position() ||
        offset >= prompt.size())
      return {};
    PrefillGridClaim claim{.rows =
                               PassRows(qwen, prompt.size() - offset, budget)};
    const auto end = static_cast<std::uint32_t>(offset + claim.rows);
    while (
        claim.views < points.size() &&
        qwen.CanStandAt(static_cast<std::uint32_t>(points[claim.views]), end))
      ++claim.views;
    return claim;
  }

  [[nodiscard]] TextPrefillStep PrefillThroughGrid(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::span<const std::size_t> grid,
      std::size_t boundary_first, std::size_t boundary,
      const std::function<void(std::size_t)>& capture) const override {
    auto& qwen = RequireQwenState(state);
    if (offset != qwen.position() || boundary_first != 0 || boundary != 0)
      throw std::logic_error("invalid Qwen in-pass checkpoint request");
    qwen.executor().ClipSnapshotLineage(static_cast<std::uint32_t>(offset));
    const std::size_t consumed = PassRows(qwen, prompt.size() - offset, budget);
    const bool decode_ready = offset + consumed == prompt.size();
    std::vector<std::uint32_t> rows(grid.begin(), grid.end());
    std::erase_if(rows, [&](auto row) { return row >= offset + consumed; });
    if (!rows.empty() && !qwen.ArmPromptRows(rows)) {
      // The pass ends at the first row instead, which is then saved as a cut;
      // the rows behind it stay planned.
      QwenTextRunnerState::WarnPromptCheckpoint(
          rows.front(), "no memory to keep the state inside the pass");
      return Prefill(state, prompt, offset, rows.front() - offset);
    }
    qwen.PrefillStandingAt(prompt.subspan(offset, consumed), decode_ready,
                           static_cast<std::uint32_t>(prompt.size()),
                           state.prompt_logits_hook(), rows, capture);
    if (decode_ready)
      qwen.StartPlainReply(prompt);
    return {.consumed_tokens = consumed, .decode_ready = decode_ready};
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qwen = RequireQwenState(state);
    const std::size_t consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, qwen.executor().GetMaxPromptBatch()});
    if (!CopiesInsidePasses() || offset != qwen.position() ||
        offset + consumed != prompt.size() || boundary <= offset ||
        boundary >= prompt.size()) {
      return std::nullopt;
    }
    return qwen.PromptCheckpointBytes(static_cast<std::uint32_t>(boundary));
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>&)
      const override {
    auto& qwen = RequireQwenState(state);
    if (offset != qwen.position()) {
      throw std::logic_error("invalid Qwen in-pass checkpoint request");
    }
    qwen.executor().ClipSnapshotLineage(static_cast<std::uint32_t>(offset));
    const std::size_t consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, qwen.executor().GetMaxPromptBatch()});
    if (!qwen.executor().ReservePromptCheckpoint()) {
      QwenTextRunnerState::WarnPromptCheckpoint(
          boundary, "no memory to keep the state inside the pass");
      return Prefill(state, prompt, offset, budget);
    }
    std::unique_ptr<hip::QwenGpuSnapshot> target;
    std::optional<TextRunnerToken> frontier;
    std::vector<float> logits;
    std::unique_ptr<speculative::SpeculativeVerifierSnapshot> verifier;
    // A null checkpoint runs the very same pass (same armed row, same
    // drafter feed split) and keeps no copy.
    qwen.PrefillThroughCheckpoint(
        prompt.subspan(offset, consumed), static_cast<std::uint32_t>(boundary),
        static_cast<std::uint32_t>(prompt.size()), state.prompt_logits_hook(),
        checkpoint != nullptr ? &target : nullptr, &frontier, &logits,
        checkpoint != nullptr ? &verifier : nullptr);
    if (target != nullptr && qwen.speculative() && verifier == nullptr) {
      QwenTextRunnerState::WarnPromptCheckpoint(
          boundary, "the drafter's state could not be copied");
      target.reset();
    }
    // Without its copy the pool gives the room for it back.
    if (target != nullptr)
      *checkpoint = std::make_unique<QwenTextRunnerSnapshot>(
          model_, std::move(target), boundary, frontier, std::move(logits),
          std::vector<TextRunnerToken>{}, std::move(verifier));
    if (offset + consumed == prompt.size())
      qwen.StartPlainReply(prompt);
    return {
        .consumed_tokens = consumed,
        .decode_ready = offset + consumed == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    // A turn that ends right behind the first thought goes on: the reply
    // writes its answer or its call after the thought.
    const TextRunnerToken selected = qwen.SelectFrontier(sampler);
    const TextRunnerToken token = qwen.GoOn(selected, sampler);
    const bool stop =
        model_->GetConfig().llama
            ? (qwen.stop_at_eos() && model_->GetLlamaTokenizer() != nullptr &&
               model_->GetLlamaTokenizer()->IsStop(
                   static_cast<std::int32_t>(token)))
            : EndsTurn(qwen, model_->GetTokenizer(), token);
    if (stop || qwen.EndsReply(token)) {
      return {
          .stop = true,
          .token = 0,
          .piece = {},
      };
    }
    return Selection(qwen, token, sampler);
  }

  /// A drawn token as the frontier's selection.
  [[nodiscard]] TextDecodeSelection Selection(
      QwenTextRunnerState& qwen, TextRunnerToken token,
      const sampling::SamplerState& sampler) const {
    // Keep the selected token separate from the argmax frontier: sampled
    // cancellation and prompt snapshot restore must not replace that argmax.
    qwen.set_pending_token(token);
    std::string piece;
    if (model_->GetConfig().llama) {
      const auto* tok = model_->GetLlamaTokenizer();
      piece = tok != nullptr ? tok->TokenText(static_cast<std::int32_t>(token))
                             : std::string{};
    } else {
      piece = std::string(model_->GetTokenizer().DecodeToken(token));
    }
    // The frontier drew from this row (prefill-final, a verified next row,
    // or the device's last row); report it when the request armed logprobs.
    std::optional<sampling::CapturedTokenLogprobs> logprobs;
    if (sampler.logprobs_enabled()) {
      const auto top_n = sampler.logprobs_top_n();
      const auto row = qwen.CopyFrontierLogits();
      if (!row.empty()) {
        logprobs = sampler.CaptureLogprobs(
            row, static_cast<sampling::TokenId>(token), top_n);
        if (!piece.empty())
          logprobs->text = piece;
      }
    }
    return {
        .stop = false,
        .token = token,
        .piece = std::move(piece),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& qwen = RequireQwenState(state);
    if (qwen.speculative()) {
      throw std::logic_error(
          "Qwen DFlash decoding requires a multi-token decode step");
    }
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen decode state has no retained frontier");
    }
    const auto frontier = qwen.executor().ForwardToken(
        token, static_cast<std::uint32_t>(qwen.position()));
    qwen.set_position(qwen.position() + 1);
    qwen.set_frontier(frontier);
    // The first-token preview selects the same token Selection selects
    // next: noting here keeps each published token once.
    qwen.NotePlainToken(token);
    qwen.CaptureReply(token);
  }

  [[nodiscard]] TextDecodeStep AdvanceThroughGrammar(
      TextRunnerState& state, TextRunnerToken token, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    auto& executor = qwen.executor();
    std::vector<TextRunnerToken> ahead;
    if (!qwen.speculative() && qwen.frontier().has_value() &&
        executor.VerifiesRowsInOnePass()) {
      ahead = sampler
                  .GrammarDraft(
                      {}, std::min<std::size_t>(
                              max_tokens, executor.MaxVerificationRows() - 1))
                  .tokens;
    }
    if (ahead.empty()) {
      return TextModelRunner::AdvanceThroughGrammar(state, token, max_tokens,
                                                    sampler);
    }
    const auto position = static_cast<std::uint32_t>(qwen.position());
    std::vector<TextRunnerToken> rows{token};
    rows.insert(rows.end(), ahead.begin(), ahead.end());
    executor.SaveState(position);
    const auto predictions = executor.ForwardVerificationChunk(rows, position);
    if (predictions.size() != rows.size())
      throw std::runtime_error("Qwen verified an incomplete chunk");
    TextDecodeStep step;
    // The pool accepts the returned tokens once, as after a drafted step.
    sampling::SamplerState working_sampler = sampler;
    std::size_t kept = 0;
    for (;; ++kept) {
      qwen.set_frontier(predictions[kept]);
      if (kept == ahead.size())
        break;
      if (working_sampler.logprobs_enabled() ||
          !working_sampler.CanSelectArgmax(predictions[kept]))
        qwen.KeepVerifiedLogits(kept);
      // Draw from this row as SelectNext would. A draw other than the
      // expected token is the next selection.
      const auto drawn = qwen.SelectFrontier(working_sampler);
      if (drawn != ahead[kept]) {
        working_sampler.DeferSample(drawn);
        break;
      }
      step.selections.push_back(Selection(qwen, drawn, working_sampler));
      working_sampler.Accept(drawn);
    }
    sampler.CopyDrawStateFrom(working_sampler);
    qwen.KeepVerifiedLogits(kept);
    executor.FinishVerification();
    if (kept < ahead.size()) {
      executor.RestoreState();
      executor.CommitVerificationChunk(std::span(rows).first(kept + 1),
                                       position);
    }
    qwen.set_position(position + kept + 1);
    qwen.set_pending_token(std::nullopt);
    step.draft_rounds = 1;
    step.draft_tokens = step.grammar_tokens = ahead.size();
    step.draft_accepted_tokens = step.grammar_accepted_tokens = kept;
    return step;
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    HeadSlackScope slack;
    slack.Add(qwen.executor(), sampler);
    if (!qwen.speculative()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return qwen.DecodeSpeculative(max_tokens, sampler);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    HeadSlackScope slack;
    for (const auto& decode : decodes) {
      slack.Add(RequireQwenState(decode.state.get()).executor(),
                decode.sampler.get());
    }
    if (!SpeculationEnabled() || decodes.size() < 2 ||
        decodes.size() > MaximumDecodeBatchWidth()) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    const bool ink = model_->GetConfig().inkling2;
    const auto raw = [](const auto& s) {
      return s.config().temperature == 0.0F && !s.logprobs_enabled() &&
             !s.config().shapes_rows();
    };
    if (ink && (decodes.size() < InkRowThreshold() ||
                !std::ranges::all_of(decodes, [&](const auto& d) {
                  const auto& state = RequireQwenState(d.state.get());
                  // The cross-session kernel reads FP16 attention. Return to
                  // the single-session path before the first potentially
                  // quantized row.
                  return !state.HasInklingImages() &&
                         (!models::inkling2::Inkling2Kv8FullEnabled() ||
                          state.position() < 1024) &&
                         raw(d.sampler.get());
                }))) {
      std::vector<TextDecodeStep> serial;
      for (const auto& d : decodes)
        serial.push_back(
            DecodeStep(d.state.get(), d.max_tokens, d.sampler.get()));
      return serial;
    }
    // Glimmer batched serving picks its draft depth per round from the
    // active session count (family profile table): cap the round's
    // emitted budget at depth + 1, which the verifier turns into at
    // most that many draft tokens. Other families keep the scheduler's
    // budget; one session never reaches this path.
    const std::size_t emitted_cap =
        model_->GetConfig().attention_only &&
                models::glimmer::GlimmerBatchSessionsEnabled()
            ? models::glimmer::GlimmerDraftDepthForSessions(decodes.size()) + 1
            : std::numeric_limits<std::size_t>::max();
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<QwenTextRunnerState*> states;
    std::vector<sampling::SamplerState> samplers;
    std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
    std::vector<std::size_t> indices;
    states.reserve(decodes.size());
    samplers.reserve(decodes.size());
    requests.reserve(decodes.size());
    indices.reserve(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      auto& state = RequireQwenState(decode.state.get());
      states.push_back(&state);
      auto& sampler = samplers.emplace_back(decode.sampler.get());
      if (state.PrepareSpeculativeDecode(decode.max_tokens, sampler,
                                         steps[index])) {
        requests.push_back(state.VerificationRequest(
            std::min(decode.max_tokens - steps[index].selections.size(),
                     emitted_cap),
            sampler));
        indices.push_back(index);
      }
    }
    std::vector<speculative::SpeculativeVerifier::StepResult> verified;
    if (ink && requests.size() >= InkRowThreshold() &&
        std::ranges::all_of(requests,
                            [&](const auto& r) { return raw(r.sampler); })) {
      std::vector<hip::QwenGpuBatchItem> items;
      for (std::size_t i = 0; i < requests.size(); ++i)
        items.push_back({.executor = &states[indices[i]]->executor(),
                         .token_id = requests[i].current_token,
                         .position = requests[i].position});
      const auto next =
          hip::QwenGpuExecutor::ForwardInkling2DecodeRowsBatch(items);
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& e = *items[i].executor;
        auto& r = requests[i];
        const auto logits = e.CopyLastLogits();
        auto selected = next.at(i);
        if (!r.sampler.CanSelectArgmax(selected) ||
            r.sampler.IsBanned(selected))
          selected = r.sampler.Sample(logits);
        verified.push_back(r.verifier.AcceptInklingRow(
            r.current_token, selected, r.position,
            e.GetVerificationHiddenStates(), logits, items.size()));
      }
    } else {
      verified = speculative::SpeculativeVerifier::VerifyBatch(requests);
    }
    for (std::size_t item = 0; item < indices.size(); ++item) {
      const std::size_t index = indices[item];
      states[index]->FinishSpeculativeDecode(std::move(verified[item]),
                                             samplers[index], steps[index]);
    }
    for (std::size_t index = 0; index < decodes.size(); ++index)
      decodes[index].sampler.get().SetRngState(samplers[index].rng_state());
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (SpeculationEnabled()) {
      throw std::logic_error(
          "Qwen speculative sessions do not support batch advance");
    }
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "Qwen batched decode requires two to eight sessions");
    }

    std::vector<hip::QwenGpuBatchItem> items;
    std::vector<QwenTextRunnerState*> states;
    items.reserve(advances.size());
    states.reserve(advances.size());
    for (const auto& advance : advances) {
      auto& qwen = RequireQwenState(advance.state.get());
      if (!qwen.frontier().has_value()) {
        throw std::logic_error("Qwen batched state has no retained frontier");
      }
      states.push_back(&qwen);
      items.push_back({
          .executor = &qwen.executor(),
          .token_id = advance.token,
          .position = static_cast<std::uint32_t>(qwen.position()),
      });
    }

    // Inkling 2 and (switch on) Flint route through their own cross-session
    // rows passes; every other family keeps the Qwen batched decoder.
    const auto frontiers =
        model_->GetConfig().inkling2
            ? hip::QwenGpuExecutor::ForwardInkling2DecodeRowsBatch(items)
        : (model_->GetConfig().flint &&
           models::flint::FlintBatchSessionsEnabled())
            ? hip::QwenGpuExecutor::ForwardFlintDecodeRowsBatch(items)
            : hip::QwenGpuExecutor::ForwardTokenBatch(items);
    if (frontiers.size() != states.size()) {
      throw std::runtime_error(
          "Qwen batched decode returned an invalid frontier count");
    }
    for (std::size_t index = 0; index < states.size(); ++index) {
      states[index]->set_position(states[index]->position() + 1);
      states[index]->set_frontier(frontiers[index]);
      states[index]->NotePlainToken(advances[index].token);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).position();
  }
  void PrepareCancellation(TextRunnerState& state) const override {
    RequireQwenState(state).PrepareCancellation();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).SnapshotPayloadBytes();
  }
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState* state) const override {
    if (state == nullptr) {
      return std::nullopt;
    }
    return RequireQwenState(*state).SnapshotPayloadBytesAt(
        static_cast<std::uint32_t>(tokens), /*fresh=*/true);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state, false);
  }

  [[nodiscard]] std::optional<std::size_t> LightSnapshotBytes(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).LightSnapshotBytes();
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> LightSnapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state, true);
  }

private:
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state, bool resident) const {
    const auto& qwen = RequireQwenState(state);
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen state has no exact frontier to snapshot");
    }
    // MTP sessions snapshot like DFlash ones: the target executor plus the
    // draft backend's own KV prefix, restored exactly (the MTP draft persists
    // its draft KV prefix, so disk admission accepts it like DFlash).
    // Refuse the capture when the draft prefix does not cover exactly
    // the target's committed context (the cache path records a skip).
    qwen.CheckMtpDraftPosition();
    return std::make_unique<QwenTextRunnerSnapshot>(
        model_,
        qwen.executor().SaveSnapshot(
            static_cast<std::uint32_t>(qwen.position()), resident),
        qwen.position(), qwen.frontier(), qwen.CopyFrontierLogits(),
        qwen.pending_tokens(), qwen.SaveVerifierSnapshot());
  }

public:
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    if (qwen_snapshot == nullptr ||
        qwen_snapshot->model.get() != model_.get() ||
        qwen_snapshot->snapshot == nullptr ||
        !qwen_snapshot->frontier.has_value()) {
      throw std::invalid_argument(
          "Qwen snapshot does not belong to this model");
    }
    auto& restored = RequireQwenState(state);
    if (restored.speculative() !=
        (qwen_snapshot->verifier_snapshot != nullptr)) {
      throw std::invalid_argument(
          "Qwen snapshot speculative mode does not match the destination");
    }
    restored.executor().RestoreSnapshot(*qwen_snapshot->snapshot);
    restored.set_position(qwen_snapshot->position);
    restored.set_frontier(*qwen_snapshot->frontier);
    restored.RestoreFrontierLogits(qwen_snapshot->frontier_logits);
    restored.RestorePendingTokens(qwen_snapshot->pending_tokens);
    if (qwen_snapshot->verifier_snapshot != nullptr) {
      restored.RestoreVerifierSnapshot(*qwen_snapshot->verifier_snapshot);
    }
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    if (snapshot.BoundToState())
      throw std::logic_error("cannot persist a resident Qwen snapshot");
    const bool speculative = SpeculationEnabled();
    if (qwen_snapshot == nullptr ||
        qwen_snapshot->model.get() != model_.get() ||
        qwen_snapshot->snapshot == nullptr ||
        !qwen_snapshot->frontier.has_value() ||
        (qwen_snapshot->verifier_snapshot != nullptr) != speculative ||
        qwen_snapshot->position != qwen_snapshot->snapshot->ValidContext() ||
        qwen_snapshot->pending_tokens.size() > kQwenMaxResumeTokens ||
        qwen_snapshot->frontier_logits.size() !=
            model_->GetConfig().vocab_size) {
      throw std::invalid_argument(
          "Qwen persistent snapshot does not belong to this runner");
    }
    const std::size_t logits_bytes = CheckedPersistentAdd(
        0, qwen_snapshot->frontier_logits.size() * sizeof(float));
    const std::size_t verifier_payload_bytes =
        qwen_snapshot->verifier_snapshot != nullptr
            ? qwen_snapshot->verifier_snapshot->PersistentPayloadBytes()
            : 0;
    return CheckedPersistentAdd(
        CheckedPersistentAdd(
            CheckedPersistentAdd(
                kQwenPersistentSnapshotHeaderBytes,
                qwen_snapshot->snapshot->CompactPayloadBytes()),
            logits_bytes),
        verifier_payload_bytes);
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    const std::size_t expected_bytes = PersistentSnapshotPayloadBytes(snapshot);
    if (qwen_snapshot == nullptr || destination.size() != expected_bytes) {
      throw std::invalid_argument(
          "Qwen persistent snapshot destination size is invalid");
    }
    const std::size_t gpu_payload_bytes =
        qwen_snapshot->snapshot->CompactPayloadBytes();
    const std::size_t logits_bytes =
        qwen_snapshot->frontier_logits.size() * sizeof(float);
    const std::size_t verifier_payload_bytes =
        qwen_snapshot->verifier_snapshot != nullptr
            ? qwen_snapshot->verifier_snapshot->PersistentPayloadBytes()
            : 0;
    // Preserve zeroed reserved fields and unused pending-token slots without
    // clearing the large payload that the serializers below overwrite.
    std::fill_n(destination.begin(), kQwenPersistentSnapshotHeaderBytes,
                std::uint8_t{0});
    std::copy(kQwenPersistentSnapshotMagic.begin(),
              kQwenPersistentSnapshotMagic.end(), destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8,
                                   kQwenPersistentPayloadVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kQwenPersistentSnapshotHeaderBytes));
    PutLittleEndian<std::uint64_t>(
        destination, 16, static_cast<std::uint64_t>(qwen_snapshot->position));
    PutLittleEndian<std::uint32_t>(destination, 24, *qwen_snapshot->frontier);
    PutLittleEndian<std::uint32_t>(destination, 28,
                                   (qwen_snapshot->verifier_snapshot != nullptr
                                        ? kQwenPersistentSpeculativeFlag
                                        : 0U) |
                                       (!qwen_snapshot->pending_tokens.empty()
                                            ? kQwenPersistentPendingTokenFlag
                                            : 0U));
    PutLittleEndian<std::uint64_t>(
        destination, 32,
        static_cast<std::uint64_t>(qwen_snapshot->frontier_logits.size()));
    PutLittleEndian<std::uint64_t>(
        destination, 40, static_cast<std::uint64_t>(gpu_payload_bytes));
    PutLittleEndian<std::uint64_t>(destination, 48,
                                   static_cast<std::uint64_t>(expected_bytes));
    PutLittleEndian<std::uint64_t>(
        destination, 56, static_cast<std::uint64_t>(verifier_payload_bytes));
    PutLittleEndian<std::uint32_t>(
        destination, 64,
        static_cast<std::uint32_t>(qwen_snapshot->pending_tokens.size()));
    for (std::size_t i = 0; i < qwen_snapshot->pending_tokens.size(); ++i)
      PutLittleEndian<std::uint32_t>(destination,
                                     72 + i * sizeof(std::uint32_t),
                                     qwen_snapshot->pending_tokens[i]);
    const std::size_t gpu_offset = kQwenPersistentSnapshotHeaderBytes;
    const std::size_t logits_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t verifier_offset =
        CheckedPersistentAdd(logits_offset, logits_bytes);
    const std::size_t written = qwen_snapshot->snapshot->SerializeCompact(
        destination.subspan(gpu_offset, gpu_payload_bytes));
    if (written != gpu_payload_bytes) {
      throw std::runtime_error(
          "Qwen compact snapshot serializer returned the wrong byte count");
    }
    std::memcpy(destination.data() + logits_offset,
                qwen_snapshot->frontier_logits.data(), logits_bytes);
    if (qwen_snapshot->verifier_snapshot != nullptr) {
      const std::size_t verifier_written =
          qwen_snapshot->verifier_snapshot->SerializePersistent(
              destination.subspan(verifier_offset, verifier_payload_bytes));
      if (verifier_written != verifier_payload_bytes) {
        throw std::runtime_error(
            "Qwen verifier serializer returned the wrong byte count");
      }
    }
    return destination.size();
  }

  [[nodiscard]] std::vector<SnapshotRows> PersistentSnapshotRows(
      const TextRunnerSnapshot& snapshot) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    std::vector<SnapshotRows> out;
    for (const auto& [offset, bytes] :
         dynamic_cast<const QwenTextRunnerSnapshot&>(snapshot)
             .snapshot->CompactGrowingRows())
      out.push_back({.offset = kQwenPersistentSnapshotHeaderBytes + offset,
                     .bytes = bytes});
    return out;
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireQwenState(state);
    if (payload.size() < kQwenPersistentSnapshotHeaderBytes ||
        !std::equal(kQwenPersistentSnapshotMagic.begin(),
                    kQwenPersistentSnapshotMagic.end(), payload.begin()) ||
        GetLittleEndian<std::uint32_t>(payload, 8) !=
            kQwenPersistentPayloadVersion ||
        GetLittleEndian<std::uint32_t>(payload, 12) !=
            kQwenPersistentSnapshotHeaderBytes) {
      throw std::invalid_argument("Qwen persistent snapshot header is invalid");
    }
    const std::size_t position =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 16));
    const TextRunnerToken frontier =
        GetLittleEndian<std::uint32_t>(payload, 24);
    const std::uint32_t flags = GetLittleEndian<std::uint32_t>(payload, 28);
    const std::size_t logits_count =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
    const std::size_t gpu_payload_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
    const std::size_t total_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48));
    const std::size_t verifier_payload_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 56));
    const bool speculative = (flags & kQwenPersistentSpeculativeFlag) != 0;
    const bool has_pending_token =
        (flags & kQwenPersistentPendingTokenFlag) != 0;
    const std::uint32_t pending_count =
        GetLittleEndian<std::uint32_t>(payload, 64);
    if (position == 0 || position > max_context_ ||
        position > std::numeric_limits<std::uint32_t>::max() ||
        (flags & ~(kQwenPersistentSpeculativeFlag |
                   kQwenPersistentPendingTokenFlag)) != 0 ||
        has_pending_token != (pending_count != 0) ||
        pending_count > kQwenMaxResumeTokens ||
        GetLittleEndian<std::uint32_t>(payload, 68) != 0 ||
        GetLittleEndian<std::uint32_t>(payload, 108) != 0 ||
        speculative != restored.speculative() ||
        frontier >= model_->GetConfig().vocab_size ||
        logits_count != model_->GetConfig().vocab_size ||
        logits_count >
            std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        gpu_payload_bytes == 0 ||
        speculative != (verifier_payload_bytes != 0) ||
        total_bytes != payload.size()) {
      throw std::invalid_argument(
          "Qwen persistent snapshot metadata is invalid");
    }
    std::vector<TextRunnerToken> pending_tokens;
    for (std::size_t i = 0; i < kQwenMaxResumeTokens; ++i) {
      const auto token = GetLittleEndian<std::uint32_t>(
          payload, 72 + i * sizeof(std::uint32_t));
      if (i < pending_count) {
        if (token >= model_->GetConfig().vocab_size)
          throw std::invalid_argument("Qwen snapshot pending token is invalid");
        pending_tokens.push_back(token);
      } else if (token != 0) {
        throw std::invalid_argument(
            "Qwen snapshot has nonzero reserved tokens");
      }
    }
    const std::size_t logits_bytes = logits_count * sizeof(float);
    const std::size_t gpu_offset = kQwenPersistentSnapshotHeaderBytes;
    const std::size_t logits_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t verifier_offset =
        CheckedPersistentAdd(logits_offset, logits_bytes);
    if (CheckedPersistentAdd(verifier_offset, verifier_payload_bytes) !=
        payload.size()) {
      throw std::invalid_argument(
          "Qwen persistent snapshot payload size is invalid");
    }

    std::vector<float> frontier_logits(logits_count);
    std::memcpy(frontier_logits.data(), payload.data() + logits_offset,
                logits_bytes);
    restored.executor().RestoreCompactSnapshot(
        payload.subspan(gpu_offset, gpu_payload_bytes),
        static_cast<std::uint32_t>(position));
    if (speculative) {
      restored.RestoreVerifierPersistentSnapshot(
          payload.subspan(verifier_offset, verifier_payload_bytes));
    }
    restored.set_position(position);
    restored.set_frontier(frontier);
    restored.RestoreFrontierLogits(std::move(frontier_logits));
    restored.RestorePendingTokens(pending_tokens);
  }

private:
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeWithFraming(
      std::string_view text, bool framing, bool special = true) const {
    if (!model_->GetConfig().llama)
      return model_->GetTokenizer().Encode(text,
                                           {.parse_special_tokens = special});
    const auto* tok = model_->GetLlamaTokenizer();
    if (tok == nullptr)
      return {};
    models::llama::SpmTokenizer::EncodeOptions options;
    options.add_special = framing;
    options.parse_special = special;
    const auto ids = tok->Encode(text, options);
    return {ids.begin(), ids.end()};
  }

  [[nodiscard]] std::size_t MaximumDecodeBatchWidth() const noexcept {
    if (model_->GetConfig().llama) {
      return 1;
    }
    if (model_->GetConfig().flint) {
      // Flint's cross-session rows batch (SUPERROC_FLINT_BATCH_SESSIONS=1);
      // its serial guard stays the default.
      if (!models::flint::FlintBatchSessionsEnabled()) {
        return 1;
      }
      return std::clamp<std::size_t>(max_context_, 1, 8);
    }
    const std::size_t rows_per_session = SpeculationEnabled() ? 8 : 1;
    return std::clamp<std::size_t>(max_context_ / rows_per_session, 1, 8);
  }

  mutable models::qwen::vision::ImageCache image_cache_;
  // Inkling 2 vision tower: opened from --mmproj when the loaded model
  // is inkling2_loop; null otherwise. Encode calls serialize on
  // inkling_vision_mutex_ (the tower reuses scratch across Encode calls).
  std::shared_ptr<models::inkling2::vision::Encoder> inkling_vision_;
  mutable std::mutex inkling_vision_mutex_;
  mutable InklingRowsCache inkling_rows_;
  // Muse-Glimmer vision tower: the loaded model's projector (opened from
  // --mmproj); null without one. The executor encodes on its own stream.
  std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision_;
  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model_;
  std::shared_ptr<const hip::QwenMtpGpuModel> mtp_model_;
  std::shared_ptr<const hip::InkDsparkGpuModel> ink_dspark_model_;
  bool nanbeige_chat_{false};
  MakerModel maker_{MakerModel::kUnspecified};
  std::size_t session_count_{1};
  /// The LFM2 chat template of the file; null for every other family.
  const tokenization::Lfm2TemplateVariant* lfm2_variant_{nullptr};
  std::uint32_t max_context_;
  speculative::SpeculativeOptions speculative_options_;
  hip::QwenExecutionPolicy execution_policy_;
  bool pair_mode_{false};
  std::string second_draft_artifact_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

std::vector<TextRunnerToken> DeepSeekRunnerTokens(std::span<const int> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const int token : tokens) {
    if (token < 0) {
      throw std::invalid_argument("DeepSeek token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(token));
  }
  return converted;
}

std::vector<int> DeepSeekEngineTokens(std::span<const TextRunnerToken> tokens) {
  std::vector<int> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    converted.push_back(static_cast<int>(token));
  }
  return converted;
}

std::string_view ChatRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return "system";
    case tokenization::ChatRole::kDeveloper:
      return "developer";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
    case tokenization::ChatRole::kUser:
      return "user";
  }
  return "user";
}

class DeepSeekTextRunnerState final : public TextRunnerState {
public:
  DeepSeekTextRunnerState(
      const std::shared_ptr<models::deepseek_v4_flash::Model>& model,
      std::uint32_t max_context, bool use_dspark) {
    std::string error;
    session_ = model->CreateSession(
        use_dspark ? superroc::core::SessionMode::kSpeculative
                   : superroc::core::SessionMode::kAutoregressive,
        max_context, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create DeepSeek session: " + error);
    }
  }

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    session_->SetCancellationCheck(is_cancelled);
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    session_->Invalidate();
    position_ = 0;
    hip_check::ForgetHandledError();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    const std::uint64_t bytes = session_->PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      return {};
    }
    return {
        .per_request_state_bytes = static_cast<std::size_t>(bytes),
        .temporary_scratch_bytes = std::nullopt,
    };
  }

  [[nodiscard]] models::deepseek_v4_flash::Session& session() const {
    return *session_;
  }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<models::deepseek_v4_flash::Session> session_;
  std::size_t position_{0};
};

class DeepSeekTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  DeepSeekTextRunnerSnapshot(
      std::shared_ptr<models::deepseek_v4_flash::Model> model,
      std::unique_ptr<models::deepseek_v4_flash::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    if (snapshot == nullptr ||
        snapshot->SizeBytes() > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
      return 0;
    }
    return static_cast<std::size_t>(snapshot->SizeBytes());
  }

  std::shared_ptr<models::deepseek_v4_flash::Model> model;
  std::unique_ptr<models::deepseek_v4_flash::SessionSnapshot> snapshot;
  std::size_t position;
};

DeepSeekTextRunnerState& RequireDeepSeekState(TextRunnerState& state) {
  auto* deepseek = dynamic_cast<DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

const DeepSeekTextRunnerState& RequireDeepSeekState(
    const TextRunnerState& state) {
  const auto* deepseek = dynamic_cast<const DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

class DeepSeekTextRunner final : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kDeepSeek;
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return DeepSeekReasoningTags();
  }
  DeepSeekTextRunner(std::shared_ptr<models::deepseek_v4_flash::Model> model,
                     std::uint32_t max_context, bool use_dspark,
                     std::uint32_t max_draft_tokens,
                     std::string artifact_fingerprint = {},
                     std::string support_fingerprint = {})
      : model_(std::move(model)),
        max_context_(max_context),
        use_dspark_(use_dspark),
        max_draft_tokens_(std::max(max_draft_tokens, 1u)) {
    if (!artifact_fingerprint.empty()) {
      if (use_dspark_ && !IsSha256Hex(support_fingerprint)) {
        throw std::invalid_argument(
            "DSpark disk cache requires a support SHA-256 fingerprint");
      }
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = DeepSeekCompatibilityIdentity(
              artifact_fingerprint,
              use_dspark_ ? support_fingerprint : std::string{}, max_context_,
              max_draft_tokens_),
          .payload_version = DS4_SESSION_PAYLOAD_VERSION,
      };
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool dspark = use_dspark_;
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kDeepSeekStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = dspark,
                .batched_multi_token_decode = dspark,
                .batched_multi_token_decode_max_width = 8u,
                .prefix_reuse = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes =
            TextRunnerRamCacheOptions::kAutomaticMaxBytes,
        .retained_snapshot_ceiling_bytes = SystemSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->DecodeToken(static_cast<int>(id)),
              model_->IsStopToken(static_cast<int>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->VocabSize());
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text));
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text));
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text, true));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<models::deepseek_v4_flash::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      models::deepseek_v4_flash::ChatMessage converted{
          .role = std::string(ChatRoleName(message.role)),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
          .tool_calls = {},
          .tool_call_id = message.tool_call_id,
      };
      converted.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        models::deepseek_v4_flash::ChatMessage::ToolCall converted_call{
            .name = call.name,
            .arguments = {},
            .id = call.id,
        };
        converted_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          converted_call.arguments.push_back({
              .name = argument.name,
              .value = argument.value,
              .is_string = argument.is_string,
          });
        }
        converted.tool_calls.push_back(std::move(converted_call));
      }
      messages.push_back(std::move(converted));
    }

    std::vector<models::deepseek_v4_flash::ChatTool> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      tools.reserve(request.tools.size());
      for (const auto& tool : request.tools) {
        tools.push_back({
            .name = tool.name,
            .description = tool.description,
            .parameters_json = tool.parameters_json,
            .definition_json =
                tool.definition_json.empty()
                    ? std::string{}
                    : json::parse(tool.definition_json)["function"].dump(),
        });
      }
    }
    auto options = models::deepseek_v4_flash::ResolveDeepSeekChatOptions(
        request.reasoning);
    options.tools_present =
        !request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone;
    options.require_tool_call =
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    auto tokens =
        DeepSeekRunnerTokens(model_->EncodeChat(messages, tools, options));
    if (tokens.empty()) {
      return std::nullopt;
    }
    return tokens;
  }

  [[nodiscard]] MakerModel Maker() const override {
    return MakerModel::kDeepSeekV4Flash;
  }

  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return "DeepSeek V4 models";
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return models::deepseek_v4_flash::ResolveDeepSeekChatOptions(
               request.reasoning)
                   .enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (prepared) {
      // DeepSeek joins adjacent user/tool messages into one user block.
      // A new user turn after a discarded assistant can therefore also change
      // the final BPE token before the generation suffix (e.g. ">\n\n").
      // Find the exact stable frontier using the renderer/tokenizer instead
      // of assuming the suffix alone is the only changed part of the prompt.
      auto continuation = request;
      continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
      const auto continued = RenderAndTokenize(continuation);
      if (continued) {
        prepared->cache_prefix_tokens = static_cast<std::size_t>(
            std::mismatch(prepared->tokens.begin(), prepared->tokens.end(),
                          continued->begin(), continued->end())
                .first -
            prepared->tokens.begin());
      }
    }
    return prepared;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      text += model_->DecodeToken(static_cast<int>(token));
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<DeepSeekTextRunnerState>(model_, max_context_,
                                                     use_dspark_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() != prefix.size()) {
      throw std::logic_error(
          "DeepSeek reused prefix does not match checkpoint");
    }
    deepseek.session().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (offset != deepseek.position()) {
      throw std::logic_error(
          "DeepSeek prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("DeepSeek prefill has no remaining input");
    }

    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                               deepseek.session().PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = DeepSeekEngineTokens(prompt.first(next_position));
    std::string error;
    if (!deepseek.session().Sync(prefix, &error)) {
      throw std::runtime_error("DeepSeek prefill failed: " + error);
    }
    deepseek.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.stop = true, .piece = {}};
    // A sampled DSpark cycle may have drawn the next token already.
    int token = deepseek.session().TakePendingDsparkToken();
    const bool pending_dspark = token >= 0;
    std::optional<sampling::CapturedTokenLogprobs> logprobs;
    if (token < 0) {
      std::string error;
      const auto logits = deepseek.session().CopyLogits(&error);
      if (logits.empty()) {
        throw std::runtime_error("DeepSeek token selection failed: " + error);
      }
      token = static_cast<int>(sampler.Sample(logits));
      if (sampler.logprobs_enabled()) {
        const auto top_n = sampler.logprobs_top_n();
        logprobs = sampler.CaptureLogprobs(
            logits, static_cast<sampling::TokenId>(token), top_n);
      }
    }
    if (deepseek.stop_at_eos() && model_->IsStopToken(token)) {
      return {
          .stop = true,
          .token = 0,
          .piece = {},
      };
    }
    if (logprobs.has_value()) {
      logprobs->text = model_->DecodeToken(token);
    } else if (pending_dspark && sampler.logprobs_enabled()) {
      // The sampled DSpark cycle drew this token without the sampler, so
      // there is no distribution to quote: report a placeholder, only when
      // armed, so streaming and non-streaming stay parallel.
      const std::string piece = model_->DecodeToken(token);
      logprobs = sampling::CapturedTokenLogprobs{
          .token = static_cast<sampling::TokenId>(token),
          .logprob = std::numeric_limits<double>::quiet_NaN(),
          .text = piece};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->DecodeToken(token),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    auto& deepseek = RequireDeepSeekState(state);
    std::string error;
    if (!deepseek.session().Evaluate(static_cast<int>(token), &error)) {
      throw std::runtime_error("DeepSeek decode failed: " + error);
    }
    deepseek.set_position(deepseek.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return TextDecodeSelection{.stop = true, .piece = {}};
    std::string error;
    const auto logits = deepseek.session().CopyLogits(&error);
    if (logits.empty())
      throw std::runtime_error("DeepSeek token preview failed: " + error);
    const auto token = sampler.Sample(logits);
    std::optional<sampling::CapturedTokenLogprobs> logprobs;
    if (sampler.logprobs_enabled()) {
      const auto top_n = sampler.logprobs_top_n();
      logprobs = sampler.CaptureLogprobs(logits, token, top_n);
      logprobs->text = model_->DecodeToken(static_cast<int>(token));
    }
    return TextDecodeSelection{
        .stop = deepseek.stop_at_eos() &&
                model_->IsStopToken(static_cast<int>(token)),
        .token = token,
        .piece = model_->DecodeToken(static_cast<int>(token)),
        .logprobs = std::move(logprobs),
    };
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_dspark_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "DeepSeek DSpark decode budget must be at least one token");
    }

    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.selections = {}, .stop = true};
    const auto stats_before = deepseek.session().DsparkStatistics();
    std::optional<models::deepseek_v4_flash::DsparkSamplerBridge> bridge;
    // Accepting the anchor or a draft can force the next token. The bridge
    // checks each candidate against the sampler state for that row.
    if (!sampler.CanUseUnmodifiedArgmax() || sampler.LoopGuardCanForce() ||
        sampler.ForcedToken().has_value() || sampler.ReasoningBanActive()) {
      bridge.emplace(sampler);
    }
    std::vector<int> emitted;
    std::string error;
    if (!deepseek.session().DsparkStep(
            max_tokens, max_draft_tokens_, &emitted, &error,
            bridge ? bridge->hook() : nullptr, deepseek.stop_at_eos())) {
      throw std::runtime_error("DeepSeek DSpark decode failed: " + error);
    }
    if (emitted.empty()) {
      throw std::runtime_error("DeepSeek DSpark decode produced no tokens");
    }
    if (bridge) {
      sampler.SetRngState(bridge->rng_state());
    }

    TextDecodeStep step;
    deepseek.set_position(deepseek.session().Position());
    step.selections.reserve(emitted.size());
    for (const int token : emitted) {
      if (deepseek.stop_at_eos() && model_->IsStopToken(token)) {
        step.stop = true;
        break;
      }
      const std::string piece = model_->DecodeToken(token);
      std::optional<sampling::CapturedTokenLogprobs> block_logprobs;
      if (sampler.logprobs_enabled()) {
        // A sampled DSpark cycle drew these tokens without the sampler, so
        // there is no distribution to quote: report a placeholder per token,
        // only when armed, so streaming and non-streaming stay parallel.
        block_logprobs = sampling::CapturedTokenLogprobs{
            .token = static_cast<sampling::TokenId>(token),
            .logprob = std::numeric_limits<double>::quiet_NaN(),
            .text = piece};
      }
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = piece,
          .logprobs = std::move(block_logprobs),
      });
    }
    const auto stats_after = deepseek.session().DsparkStatistics();
    step.draft_rounds = stats_after.steps - stats_before.steps;
    step.draft_tokens =
        stats_after.support_drafted - stats_before.support_drafted;
    step.draft_accepted_tokens =
        stats_after.support_accepted - stats_before.support_accepted;
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (!use_dspark_ || decodes.size() < 2 || decodes.size() > 8) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    if (std::any_of(decodes.begin(), decodes.end(), [&](const auto& item) {
          return RequireDeepSeekState(item.state.get()).position() >=
                 max_context_;
        })) {
      std::vector<TextRunnerDecode> active;
      std::vector<std::size_t> active_indices;
      std::vector<TextDecodeStep> steps(decodes.size());
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        if (RequireDeepSeekState(decodes[i].state.get()).position() >=
            max_context_) {
          steps[i].stop = true;
        } else {
          active.push_back(decodes[i]);
          active_indices.push_back(i);
        }
      }
      if (!active.empty()) {
        auto active_steps = DecodeBatch(active);
        for (std::size_t i = 0; i < active.size(); ++i)
          steps[active_indices[i]] = std::move(active_steps[i]);
      }
      return steps;
    }
    // Greedy and sampled requests share one DSpark cohort; the runtime keeps
    // the greedy verifier for items without a sampler.
    std::array<models::deepseek_v4_flash::SessionDsparkBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::array<models::deepseek_v4_flash::Session::DsparkStats, 8>
        stats_before{};
    std::array<std::vector<int>, 8> emitted{};
    std::array<std::optional<models::deepseek_v4_flash::DsparkSamplerBridge>, 8>
        bridges{};
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      auto& deepseek = RequireDeepSeekState(decodes[index].state.get());
      states[index] = &deepseek;
      stats_before[index] = deepseek.session().DsparkStatistics();
      auto& sampler = decodes[index].sampler.get();
      if (!sampler.CanUseUnmodifiedArgmax() || sampler.LoopGuardCanForce() ||
          sampler.ForcedToken().has_value() || sampler.ReasoningBanActive()) {
        bridges[index].emplace(sampler);
      }
      items[index] = {
          .session = &deepseek.session(),
          .max_tokens = decodes[index].max_tokens,
          .max_draft_tokens = max_draft_tokens_,
          .emitted = &emitted[index],
          .sampler = bridges[index] ? bridges[index]->hook() : nullptr,
          .stop_at_eos = states[index]->stop_at_eos(),
      };
    }

    std::string error;
    bool interrupted = false;
    if (!model_->DsparkStepBatch(
            std::span<const models::deepseek_v4_flash::SessionDsparkBatchItem>(
                items.data(), decodes.size()),
            &error, &interrupted)) {
      // Cancellation is rejected before sampling or device-state mutation.
      // Isolate the cancelled row rather than failing every client in its
      // batch. Ordinary cycles retain the shared physical batch.
      if (interrupted)
        return TextModelRunner::DecodeBatch(decodes);
      throw std::runtime_error("DeepSeek DSpark batch decode failed: " + error);
    }

    std::vector<TextDecodeStep> steps(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      if (emitted[index].empty()) {
        throw std::runtime_error("DeepSeek DSpark batch produced no tokens");
      }
      if (bridges[index]) {
        decodes[index].sampler.get().SetRngState(bridges[index]->rng_state());
      }
      auto& step = steps[index];
      step.execution_plan = {
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = decodes.size(),
      };
      states[index]->set_position(states[index]->session().Position());
      step.selections.reserve(emitted[index].size());
      for (const int token : emitted[index]) {
        if (states[index]->stop_at_eos() && model_->IsStopToken(token)) {
          step.stop = true;
          break;
        }
        step.selections.push_back({
            .stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = model_->DecodeToken(token),
        });
      }
      const auto stats_after = states[index]->session().DsparkStatistics();
      step.draft_rounds = stats_after.steps - stats_before[index].steps;
      step.draft_tokens =
          stats_after.support_drafted - stats_before[index].support_drafted;
      step.draft_accepted_tokens =
          stats_after.support_accepted - stats_before[index].support_accepted;
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "DeepSeek batched decode requires two to eight sessions");
    }

    std::array<models::deepseek_v4_flash::SessionBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::size_t item_count = 0;
    for (const auto& advance : advances) {
      if (advance.token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      auto& deepseek = RequireDeepSeekState(advance.state.get());
      states[item_count] = &deepseek;
      items[item_count] = {
          .session = &deepseek.session(),
          .token = static_cast<int>(advance.token),
      };
      ++item_count;
    }

    std::string error;
    bool interrupted = false;
    if (!model_->EvaluateBatch(
            std::span<const models::deepseek_v4_flash::SessionBatchItem>(
                items.data(), item_count),
            &error, &interrupted)) {
      if (interrupted) {
        TextModelRunner::AdvanceBatch(advances);
        return;
      }
      throw std::runtime_error("DeepSeek batch decode failed: " + error);
    }
    for (std::size_t index = 0; index < item_count; ++index) {
      states[index]->set_position(states[index]->position() + 1);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireDeepSeekState(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& session = RequireDeepSeekState(state).session();
    if (use_dspark_ && session.DsparkStatistics().context_tokens !=
                           static_cast<uint32_t>(session.Position())) {
      throw std::runtime_error("DSpark prefix lacks complete support state");
    }
    const std::uint64_t bytes = session.PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("DeepSeek snapshot size is unavailable");
    }
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& deepseek = RequireDeepSeekState(state);
    std::string error;
    auto snapshot = deepseek.session().SaveSnapshot(&error);
    if (snapshot == nullptr) {
      throw std::runtime_error("DeepSeek snapshot failed: " + error);
    }
    return std::make_unique<DeepSeekTextRunnerSnapshot>(
        model_, std::move(snapshot), deepseek.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek snapshot does not belong to this model");
    }
    auto& restored = RequireDeepSeekState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*deepseek_snapshot->snapshot,
                                            &error)) {
      throw std::runtime_error("DeepSeek snapshot restore failed: " + error);
    }
    restored.set_position(deepseek_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot does not belong to this model");
    }
    return deepseek_snapshot->PayloadBytes();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr ||
        destination.size() != deepseek_snapshot->PayloadBytes() ||
        !deepseek_snapshot->snapshot->CopyTo(destination)) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot serialization failed");
    }
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    sink(dynamic_cast<const DeepSeekTextRunnerSnapshot&>(snapshot)
             .snapshot->bytes());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireDeepSeekState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      throw std::runtime_error("DeepSeek persistent snapshot restore failed: " +
                               error);
    }
    const int position = restored.session().Position();
    if (position <= 0 || static_cast<std::uint64_t>(position) > max_context_) {
      restored.session().Invalidate();
      throw std::runtime_error(
          "DeepSeek persistent snapshot restored an invalid position");
    }
    restored.set_position(static_cast<std::size_t>(position));
  }

private:
  std::shared_ptr<models::deepseek_v4_flash::Model> model_;
  std::uint32_t max_context_;
  bool use_dspark_;
  std::uint32_t max_draft_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

/// Derives the content identity that keys persistent continuations for one
/// GGUF artifact. Full digests are cached by the open file metadata.
bool FingerprintArtifact(std::string_view label, const core::GgufReader& reader,
                         std::string* fingerprint, std::string* error) {
  const auto start = std::chrono::steady_clock::now();
  Logger::Info("loader", "event=load_phase phase=artifact_identity model=" +
                             std::string(label));
  try {
    *fingerprint = core::GgufIdentityHex(reader);
  } catch (const std::exception& exception) {
    SetError(error, std::string("Failed to fingerprint ") + std::string(label) +
                        " GGUF: " + exception.what());
    return false;
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  std::ostringstream message;
  message << "Fingerprinted " << label << " artifact ("
          << core::kGgufIdentityScheme << ", " << reader.GetTensorCount()
          << " tensors) in " << std::fixed << std::setprecision(0) << elapsed_ms
          << " ms";
  Logger::Info("engine", message.str());
  if (elapsed_ms > 1000 && !core::GgufIdentityIsKept())
    Logger::Warn(
        "loader",
        "event=artifact_identity_not_kept model=" + std::string(label) +
            " every start reads the whole file again: no private "
            "folder under $XDG_CACHE_HOME/superroc or "
            "~/.cache/superroc");
  return true;
}

bool FingerprintArtifactFile(std::string_view label,
                             const std::filesystem::path& path,
                             std::string* fingerprint, std::string* error) {
  // Only draft files are fingerprinted here, and a draft is read as it is.
  std::string open_error;
  const auto reader = core::GgufReader::OpenFile(
      path, &open_error, core::GgufReader::FileRole::kSidecar);
  if (reader == nullptr) {
    SetError(error, std::string("Failed to open ") + std::string(label) +
                        " GGUF for fingerprinting: " + open_error);
    return false;
  }
  return FingerprintArtifact(label, *reader, fingerprint, error);
}

#endif

#if defined(ENGINE_ENABLE_HIP)
// Each Flash-Next request owns its recurrent/KV state and snapshots. Target
// projections share batches; sampling and rollback remain request-local.
constexpr std::string_view kQwenFlashNextStateAbi =
    "qwen38-flash-next-rocm-session-v1";

using QwenFlashNextModel = models::qwen38_flash_next::Model;
using QwenFlashNextSession = models::qwen38_flash_next::Session;

std::vector<std::int32_t> QwenFlashNextEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

/// Arms the session's logits hook for one Sync.
struct QwenFlashNextLogitsHook {
  QwenFlashNextSession& session;
  QwenFlashNextLogitsHook(QwenFlashNextSession& s,
                          const std::function<void()>* hook) noexcept
      : session(s) {
    session.SetLogitsHook(hook);
  }
  ~QwenFlashNextLogitsHook() { session.SetLogitsHook(nullptr); }
};

// This marker travels with the scheduled text request, including passless
// cache hits. Its empty identity leaves prompt reuse unchanged.
struct QwenDraftContext final : TextPromptContext {
  bool PlainWorker() const noexcept override {
    return worker && budget > 0 && budget <= 32;
  }
  bool worker{false};
  std::size_t budget{0};
};

class QwenFlashNextTextRunnerState final : public TextRunnerState {
public:
  QwenFlashNextTextRunnerState(QwenFlashNextSession& session,
                               cache::Adapter& adapter, cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    hip_check::ForgetHandledError();
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] QwenFlashNextSession& session() const { return *session_; }
  [[nodiscard]] models::qwen38_flash_next::ContinuationAdapter& adapter()
      const {
    return dynamic_cast<models::qwen38_flash_next::ContinuationAdapter&>(
        *adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  /// What the sampler of the last selected token asks of the next logit row.
  void set_slack(std::optional<float> slack) noexcept { slack_ = slack; }
  [[nodiscard]] std::optional<float> slack() const noexcept { return slack_; }

private:
  QwenFlashNextSession* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
  std::optional<float> slack_;
};

QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    TextRunnerState& state) {
  auto* qfn = dynamic_cast<QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

const QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    const TextRunnerState& state) {
  const auto* qfn = dynamic_cast<const QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

class QwenFlashNextTextRunner final : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenFlashNextTextRunner(std::shared_ptr<QwenFlashNextModel> model,
                          std::uint32_t max_context, bool use_mtp,
                          std::uint32_t max_draft_tokens,
                          std::string artifact_fingerprint = {},
                          std::string mtp_fingerprint = {})
      : model_(std::move(model)),
        max_context_(max_context),
        use_mtp_(use_mtp),
        max_draft_tokens_(max_draft_tokens),
        maker_(models::IdentifyMakerModel(model_->reader())) {
    // The typed in-process API owns an immutable loaded model but need not
    // supply file fingerprints when disk caching is disabled. Its model
    // lifetime is an exact process-local identity; durable caches still
    // require the validated full artifact fingerprints below.
    if (!artifact_fingerprint.empty()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenFlashNextCompatibilityIdentity(
              artifact_fingerprint, use_mtp_ ? mtp_fingerprint : std::string{},
              use_mtp_, max_context_, max_draft_tokens_,
              model_->DecodeConcurrency()),
          .payload_version =
              models::qwen38_flash_next::Session::kSnapshotPayloadVersion,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      std::ostringstream identity;
      identity << "schema=superroc-process-text-continuation-v1\n"
               << "model_instance=" << model_.get() << '\n'
               << "context_tokens=" << max_context_ << '\n'
               << "mtp=" << use_mtp_ << '\n'
               << "draft_max_tokens=" << max_draft_tokens_ << '\n'
               << "draft_cost_concurrency=" << model_->DecodeConcurrency()
               << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState*) const override {
    return models::qwen38_flash_next::ContinuationAdapter::CheckpointBytes(
        *model_,
        use_mtp_ ? core::SessionMode::kSpeculative
                 : core::SessionMode::kAutoregressive,
        max_context_, static_cast<std::uint32_t>(tokens));
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    struct Backing {
      hip::TransferPool streams{64};
      std::unique_ptr<hip::CommittedBackingPool> pool;
      std::map<std::uint32_t, std::size_t> component_classes;
    };
    auto result = std::make_unique<ComponentCacheResources>();
    auto adapter =
        std::make_unique<models::qwen38_flash_next::ContinuationAdapter>(
            model_,
            use_mtp_ ? core::SessionMode::kSpeculative
                     : core::SessionMode::kAutoregressive,
            max_context_, component_identity_);
    (void)ram;  // Backing sizing follows actual slot allocation below.
    result->adapter = std::move(adapter);
    auto backing = std::make_shared<Backing>();
    result->transfer_batch_size = 16;
    const auto rounded = [](std::size_t bytes) {
      return (bytes + 4095) / 4096 * 4096;
    };
    for (const auto& d : result->adapter->Components()) {
      const auto bytes = rounded(d.kind == cache::ComponentKind::kPrivateState
                                     ? d.state_bytes
                                     : d.row_bytes * d.rows_per_chunk);
      backing->component_classes.emplace(d.id.value, bytes);
    }
    // The remainder belongs to index, histories, disk catalog and queue
    // metadata. The pools charge their own per-block allocator headroom.
    result->commit_backing = [backing, &ledger,
                              adapter =
                                  result->adapter.get()](std::size_t budget) {
      const auto plan =
          static_cast<models::qwen38_flash_next::ContinuationAdapter*>(adapter)
              ->BackingPlan(budget);
      if (plan.empty())
        throw ComponentBackingTooSmall();
      if (plan.size() != 1)
        throw std::logic_error("unexpected component backing plan");
      const auto& allocation = plan.front();
      // Pages commit as captures need them. A payload cannot span segments,
      // so segments of about 128 MiB bound registration pauses and stranded
      // edge space, fitting at least two of the largest payloads. Prefill
      // chunks prepare backing before GPU work, after any fallback capture.
      // Growth stops when the host keeps less than its reserve.
      std::size_t largest = 0;
      for (const auto& [id, bytes] : backing->component_classes)
        largest = std::max(largest, bytes);
      const auto block = allocation.block_bytes;
      const auto target =
          std::max<std::size_t>(std::size_t{128} << 20, 2 * largest) / block;
      const auto parts =
          std::max<std::size_t>((allocation.blocks + target - 1) / target, 1);
      const auto segment = (allocation.blocks + parts - 1) / parts * block;
      struct Limited {
        std::mutex mutex;
        std::chrono::steady_clock::time_point refused;
        bool active{};
      };
      backing->pool = std::make_unique<hip::CommittedBackingPool>(
          ledger,
          hip::BackingPoolConfig{
              allocation.blocks * allocation.block_bytes +
                  allocation.metadata_bytes,
              allocation.block_bytes, allocation.metadata_bytes, segment,
              [limited = std::make_shared<Limited>()](std::size_t bytes) {
                const std::lock_guard lock(limited->mutex);
                const auto now = std::chrono::steady_clock::now();
                // Pressure retries ask once per capture; recheck at most
                // once a second while the host is short.
                if (limited->active &&
                    now - limited->refused < std::chrono::seconds(1))
                  return false;
                const auto ceiling = HostSnapshotCeilingBytes();
                // Pinned host pages come out of the same device heap that
                // session and scratch allocations draw on; keep its dispatch
                // reserve so they do not fall back to managed memory.
                std::size_t heap_free = 0, heap_total = 0;
                const bool heap_fits =
                    hipMemGetInfo(&heap_free, &heap_total) == hipSuccess &&
                    hip::HeapFitsAboveReserve(heap_free, bytes);
                if (ceiling >= bytes && heap_fits) {
                  limited->active = false;
                  return true;
                }
                if (!limited->active)
                  Logger::Warn(
                      "cache",
                      "schema=component-cache-v1 "
                      "event=backing_limited reason=" +
                          std::string(heap_fits ? "host_reserve "
                                                : "device_heap_reserve ") +
                          "segment_bytes=" + std::to_string(bytes) +
                          " host_headroom_bytes=" + std::to_string(ceiling) +
                          " device_heap_free_bytes=" +
                          std::to_string(heap_free));
                limited->active = true;
                limited->refused = now;
                return false;
              }});
      // Prepare a bounded reserve before readiness. The first shared-prefix
      // capture needs more than one segment; preparing 2 GiB avoids moving
      // registration onto that request's capture or decode path.
      backing->pool->GrowAhead(2ULL << 30);
      backing->pool->WaitForGrowth();
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=backing_prepared committed_bytes=" +
              std::to_string(backing->pool->CommittedBytes()) +
              " long_term_pinned_bytes=" +
              std::to_string(backing->pool->LongTermPinnedBytes()));
    };
    result->prepare_prefill = [backing](std::size_t tokens) {
      // Prepare after any fallback capture, alongside actual prefill work.
      // Short turns need a smaller reserve for private states and row tails.
      backing->pool->GrowAhead((tokens >= 512 ? 2ULL : 1ULL) << 30);
    };
    result->can_capture = [backing](auto payloads) {
      return backing->pool->CanFit(payloads);
    };
    result->payload_capacity = [backing]() -> std::size_t {
      return backing->pool ? backing->pool->CapacityBytes() : 0;
    };
    result->owner = backing;
    result->stream = [backing]() -> std::unique_ptr<cache::Stream> {
      return backing->streams.TryAcquire();
    };
    result->allocate = [backing](const cache::PayloadRequest& request) {
      // Bound the logical capture, then assign whole shared backing pages.
      const auto capacity =
          backing->component_classes.at(request.component.value);
      if (request.bytes > capacity)
        throw std::logic_error("component capture exceeds its backing class");
      const auto category =
          request.category == cache::ResourceCategory::kBackingAssigned
              ? cache::ResourceCategory::kBackingAssigned
              : request.category;
      const auto segments = backing->pool->PageCommitAllocations();
      const auto started = std::chrono::steady_clock::now();
      auto block = backing->pool->TryAcquire(category, request.bytes);
      if (backing->pool->PageCommitAllocations() != segments)
        Logger::Info(
            "cache",
            "schema=component-cache-v1 event=backing_grown committed_bytes=" +
                std::to_string(backing->pool->CommittedBytes()) + " segments=" +
                std::to_string(backing->pool->PageCommitAllocations()) +
                " long_term_pinned_bytes=" +
                std::to_string(backing->pool->LongTermPinnedBytes()) +
                " acquire_ms=" +
                std::to_string(std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - started)
                                   .count()));
      if (!block)
        throw cache::ResourceExhausted();
      // Do not start registration between a capture's allocations and copies.
      // Each prefill chunk prepares its own reserve before GPU work.
      auto owner = std::make_shared<hip::BackingBlock>(std::move(*block));
      return ComponentCaptureBuffer{
          owner->Bytes(),
          [owner] {
            owner->Convert();
            return std::move(*owner).TakePayload();
          },
          backing->pool.get(),
          [owner, request](cache::SlotLease& lease, auto source) {
            return cache::Payload::Borrowed(std::move(*owner).Borrow(
                lease, request.component, request.first, request.end,
                request.bytes, source));
          }};
    };
    result->staging = [](std::size_t bytes) {
      auto allocation = std::make_shared<hip::HostAllocations>();
      void* data = nullptr;
      const auto status =
          allocation->Allocate(&data, bytes, hipHostMallocCoherent);
      if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
      auto owner = std::shared_ptr<void>(std::move(allocation), data);
      std::memset(data, 0, bytes);
      return cache::StagingAllocation{
          std::move(owner), {static_cast<std::uint8_t*>(data), bytes}};
    };
    result->copy_observed_rows = [](auto source, auto destination,
                                    cache::Stream& stream) {
      return dynamic_cast<hip::TransferStream&>(stream).Copy(
          destination.data(), source.data(), destination.size(),
          hip::CopyDirection::kDeviceToHost, destination.size());
    };
    return result;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flash =
        dynamic_cast<models::qwen38_flash_next::ContinuationAdapter&>(adapter);
    return std::make_unique<QwenFlashNextTextRunnerState>(
        flash.GetSession(slot), adapter, slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireQwenFlashNextState(state).set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kQwenFlashNextStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = use_mtp_,
                .batched_multi_token_decode_max_width = use_mtp_ ? 8u : 0u,
                .prefix_reuse = true,
                .in_pass_checkpoint = true,
                .in_pass_grid =
                    use_mtp_ &&
                    models::qwen38_flash_next::CacheInPassGridEnabled(
                        model_->config().hidden_size),
                .partial_prefill_retention = true,
                // Measured with qwen38_flash_next_split_probe: the session
                // state is the same bits for every split whose cuts fall on
                // multiples of 4 rows (the sparse attention's key blocks)
                // and whose passes hold 16 rows or more (below that the
                // projections take other kernels).
                .canonical_min_pass_rows = 16,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity = free_bytes > deferred ? free_bytes - deferred : 0;
    }
    // Admission charges complete snapshot payloads. Flash-Next can retain
    // mutable state and protected K/V rows in private device storage.
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(
            use_mtp_ ? superroc::core::SessionMode::kSpeculative
                     : superroc::core::SessionMode::kAutoregressive,
            max_context_),
        // Runtime scratch is shared and already allocated at model load;
        // reserve its remaining lazy buffers once from aggregate capacity.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes =
            TextRunnerRamCacheOptions::kAutomaticMaxBytes,
        .retained_snapshot_ceiling_bytes = SystemSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->tokenizer().GetVocabSize());
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return QwenReasoningTags();
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text, {.parse_special_tokens = false});
  }

  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override {
    return model_->tokenizer().RawPromptBos();
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->tokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_, Maker()));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared =
        PrepareQwenPrompt(request, model_->tokenizer(), model_->VisionEncoder(),
                          max_context_, image_cache_, Maker());
    if (!prepared.context &&
        (request.subagent ||
         (request.output_budget && request.output_budget < 64))) {
      auto hint = std::make_shared<QwenDraftContext>();
      hint->worker = request.subagent;
      hint->budget = request.output_budget;
      prepared.context = std::move(hint);
    }
    return prepared;
  }

  [[nodiscard]] std::optional<std::size_t> CountImagePromptTokens(
      const ChatRequest& request) const override {
    return CountQwenImagePromptTokens(request, model_->tokenizer(),
                                      model_->VisionEncoder(), max_context_,
                                      image_cache_, Maker());
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto* hint = dynamic_cast<const QwenDraftContext*>(context.get());
    auto& session = RequireQwenFlashNextState(state).session();
    session.ConfigureVision(hint ? nullptr : QwenPrompt(context));
    // Always overwrite the previous lease's preference, also after restore.
    session.SetPreferMtp(hint && hint->worker, hint ? hint->budget : 0);
  }

  [[nodiscard]] MakerModel Maker() const override { return maker_; }

  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return {};
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_, Maker()).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "Flash-Next execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() != prefix.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next reused prefix does not match checkpoint");
    }
    qfn.session().ResetDraftPolicy();
  }

  [[nodiscard]] bool TryPrefillCold(
      std::span<const TextRunnerColdInput> inputs) const override {
    const auto* tri = core::GetEnv("SUPERROC_TRI129");
    if (!use_mtp_ || (inputs.size() != 2 && !(inputs.size() == 3 && tri &&
                                              std::string_view(tri) == "1")))
      return false;
    std::vector<std::vector<std::int32_t>> tokens;
    std::vector<QwenFlashNextSession::PrefillRequest> batch;
    tokens.reserve(inputs.size());
    batch.reserve(inputs.size());
    for (const auto& input : inputs) {
      auto& qfn = RequireQwenFlashNextState(input.state.get());
      if (qfn.position() ||
          input.prompt.size() > model_->PrefillThroughCapacity())
        return false;
      tokens.push_back(QwenFlashNextEngineTokens(input.prompt));
      batch.push_back({&qfn.session(), tokens.back(), input.logits_ready});
    }
    std::string error;
    if (!QwenFlashNextSession::SyncBatch(batch, &error)) {
      if (error.empty())
        return false;
      throw std::runtime_error("shared prompt processing failed: " + error);
    }
    for (const auto& input : inputs)
      RequireQwenFlashNextState(input.state.get())
          .set_position(input.prompt.size());
    return true;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (offset != qfn.position()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill has no remaining input");
    }
    const std::size_t remaining = prompt.size() - offset;
    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, remaining,
                               remaining <= model_->PrefillThroughCapacity()
                                   ? model_->PrefillThroughCapacity()
                                   : model_->PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    // The next step most likely takes the same budget; its n-gram rows are
    // read during this one and used for the tokens it shares. A step ending
    // at a cache frontier continues into the pool's lookahead.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after = rest.size();
    const auto next = QwenFlashNextEngineTokens(rest.subspan(
        0, std::min<std::size_t>({max_input_tokens, after,
                                  after <= model_->PrefillThroughCapacity()
                                      ? model_->PrefillThroughCapacity()
                                      : model_->PrefillCapacity()})));
    std::string error;
    const QwenFlashNextLogitsHook logits_hook{
        qfn.session(),
        next_position == prompt.size() ? state.prompt_logits_hook() : nullptr};
    if (!qfn.session().Sync(prefix, &error, next)) {
      qfn.set_position(0);
      throw std::runtime_error("Qwen3.8-Flash-Next prefill failed: " + error);
    }
    qfn.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    if (boundary <= offset + 1 || boundary >= offset + consumed ||
        offset + consumed - boundary > 8)
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!checkpoint || !capture || offset != qfn.position())
      throw std::logic_error("invalid component in-pass checkpoint request");
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    double capture_ms = 0;
    const QwenFlashNextLogitsHook logits_hook{
        qfn.session(),
        next_position == prompt.size() ? state.prompt_logits_hook() : nullptr};
    try {
      qfn.adapter().PrefillThrough(
          qfn.slot(), prefix, static_cast<std::uint32_t>(boundary), [&] {
            const auto started = std::chrono::steady_clock::now();
            try {
              *checkpoint = capture();
            } catch (...) {
              // Optional retention may refuse; the complete live prefill is
              // valid.
              checkpoint->reset();
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // Dual in-pass checkpoints: the
  // stable S keeps the text-tail-8 rule; the earlier P must sit at least 64
  // rows into the pass, at least 64 rows below S, and within the widened
  // 256-row tail of the pass end.
  [[nodiscard]] std::optional<PrefillCheckpointPair> PrefillCheckpointPairBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary_first,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    if (boundary_first <= offset + 1 || boundary_first + 64 > boundary ||
        boundary >= offset + consumed || offset + consumed - boundary > 8 ||
        boundary_first < offset + 64 ||
        offset + consumed - boundary_first > 256)
      return std::nullopt;
    const auto bytes_first = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary_first));
    const auto bytes_second = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    if (!bytes_first || !bytes_second)
      return std::nullopt;
    return PrefillCheckpointPair{static_cast<std::size_t>(bytes_first),
                                 static_cast<std::size_t>(bytes_second)};
  }

  [[nodiscard]] TextPrefillStep PrefillThroughPair(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary_first,
      std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint_first,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>(std::size_t)>&
          capture) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!checkpoint_first || !checkpoint || !capture ||
        offset != qfn.position())
      throw std::logic_error("invalid dual in-pass checkpoint request");
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    double capture_ms = 0;
    const QwenFlashNextLogitsHook logits_hook{
        qfn.session(),
        next_position == prompt.size() ? state.prompt_logits_hook() : nullptr};
    try {
      qfn.adapter().PrefillThroughPair(
          qfn.slot(), prefix, static_cast<std::uint32_t>(boundary_first),
          static_cast<std::uint32_t>(boundary), [&](std::uint32_t at) {
            const auto started = std::chrono::steady_clock::now();
            try {
              if (at == boundary_first)
                *checkpoint_first = capture(at);
              else
                *checkpoint = capture(at);
            } catch (...) {
              // Optional retention may refuse; the complete live prefill
              // stays valid and only the affected snapshot is dropped.
              if (at == boundary_first)
                checkpoint_first->reset();
              else
                checkpoint->reset();
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // One in-pass checkpoint at a canonical boundary: P must take at least one
  // row of its own pass, sit inside the widened 256-row tail of the pass
  // end, and never be a chunk end of it (the engine refuses that: a pass
  // end is today's split capture, not an in-pass view).
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBoundaryBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    if (boundary <= offset || boundary >= offset + consumed ||
        offset + consumed - boundary > 256 ||
        (boundary - offset) % model_->PrefillCapacity() == 0)
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThroughBoundary(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!checkpoint || !capture || offset != qfn.position())
      throw std::logic_error("invalid component in-pass boundary request");
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    double capture_ms = 0;
    const QwenFlashNextLogitsHook logits_hook{
        qfn.session(),
        next_position == prompt.size() ? state.prompt_logits_hook() : nullptr};
    try {
      qfn.adapter().PrefillThroughBoundary(
          qfn.slot(), prefix, static_cast<std::uint32_t>(boundary),
          [&](std::uint32_t) {
            const auto started = std::chrono::steady_clock::now();
            try {
              *checkpoint = capture();
            } catch (...) {
              // Optional retention may refuse; the complete live prefill
              // stays valid and the snapshot is dropped.
              checkpoint->reset();
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // Grid in-pass checkpoints: each claimed row lies strictly inside the pass,
  // a whole number of 128-row tiles from its start, so the pass computes
  // every row as the passes ending at those rows did. The first row that
  // does not keeps its cut.
  [[nodiscard]] PrefillGridClaim PrefillCheckpointGrid(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> points) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    if (!use_mtp_ || offset >= prompt.size() || offset != qfn.position())
      return {};
    const std::size_t remaining = prompt.size() - offset;
    PrefillGridClaim claim{.rows = std::min<std::size_t>(
                               {budget, remaining,
                                remaining <= model_->PrefillThroughCapacity()
                                    ? model_->PrefillThroughCapacity()
                                    : model_->PrefillCapacity()})};
    if (claim.rows < QwenFlashNextSession::kMinGridPassRows)
      return {};
    for (const auto point : points) {
      if (claim.views == QwenFlashNextSession::kMaxGridViews ||
          point <= offset || point >= offset + claim.rows ||
          (point - offset) % QwenFlashNextSession::kGridViewRows != 0 ||
          !qfn.session().PrefillCheckpointBytes(
              static_cast<std::uint32_t>(point)))
        break;
      ++claim.views;
    }
    return claim;
  }

  [[nodiscard]] TextPrefillStep PrefillThroughGrid(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::span<const std::size_t> grid,
      std::size_t boundary_first, std::size_t boundary,
      const std::function<void(std::size_t)>& capture) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!capture || grid.empty() || offset != qfn.position())
      throw std::logic_error("invalid grid in-pass checkpoint request");
    const std::size_t remaining = prompt.size() - offset;
    const std::size_t consumed =
        std::min<std::size_t>({budget, remaining,
                               remaining <= model_->PrefillThroughCapacity()
                                   ? model_->PrefillThroughCapacity()
                                   : model_->PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    // As in Prefill: the next step's n-gram rows are read during this one.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const auto next =
        QwenFlashNextEngineTokens(rest.first(std::min<std::size_t>(
            rest.size(), rest.size() <= model_->PrefillThroughCapacity()
                             ? model_->PrefillThroughCapacity()
                             : model_->PrefillCapacity())));
    std::vector<std::uint32_t> rows(grid.size());
    std::ranges::transform(grid, rows.begin(), [](std::size_t row) {
      return static_cast<std::uint32_t>(row);
    });
    double capture_ms = 0;
    const QwenFlashNextLogitsHook logits_hook{
        qfn.session(),
        next_position == prompt.size() ? state.prompt_logits_hook() : nullptr};
    try {
      qfn.adapter().PrefillThroughGrid(
          qfn.slot(), prefix, rows, static_cast<std::uint32_t>(boundary_first),
          static_cast<std::uint32_t>(boundary), next, [&](std::uint32_t at) {
            const auto started = std::chrono::steady_clock::now();
            try {
              capture(at);
            } catch (...) {
              // Optional retention may refuse; the complete live prefill
              // stays valid and only that copy is dropped.
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // The engine stops before committing EOS when the request enables it.
  // Every returned token is committed work and is emitted exactly once.
  // Logprobs ride parallel to tokens; entries carry their top-N ids here
  // and the scheduler fills any missing surface text from the runner.
  void ResolveStepTokens(QwenFlashNextTextRunnerState&,
                         const QwenFlashNextSession::DecodeResult& decoded,
                         TextDecodeStep* step) const {
    step->stop = decoded.stop;
    step->selections.reserve(decoded.tokens.size());
    for (std::size_t i = 0; i < decoded.tokens.size(); ++i) {
      const std::int32_t token = decoded.tokens[i];
      TextDecodeSelection selection{
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
      };
      if (i < decoded.logprobs.size()) {
        auto logged = decoded.logprobs[i];
        logged.token = selection.token;
        logged.text = selection.piece;
        selection.logprobs = std::move(logged);
      }
      step->selections.push_back(std::move(selection));
    }
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    // Penalties and grammars may ask more of the next row than this: a row
    // that does not decide its token is computed again in full.
    qfn.set_slack(sampler.PartialLogitSlack());
    std::int32_t token = 0;
    if (!qfn.session().SampleNext(sampler, &token)) {
      throw std::runtime_error(
          "Qwen3.8-Flash-Next token selection has no logits");
    }
    std::optional<sampling::CapturedTokenLogprobs> logprobs;
    if (sampler.logprobs_enabled()) {
      const auto logits = qfn.session().Logits();
      const auto top_n = sampler.logprobs_top_n();
      logprobs = sampler.CaptureLogprobs(
          logits, static_cast<sampling::TokenId>(token), top_n);
      logprobs->text = model_->TokenText(token);
    }
    if (EndsTurn(qfn, *model_, token)) {
      return {.stop = true, .token = 0, .piece = {}};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->TokenText(token),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    std::string error;
    if (!qfn.session().Evaluate(static_cast<std::int32_t>(token), &error,
                                qfn.slack())) {
      throw std::runtime_error("Qwen3.8-Flash-Next decode failed: " + error);
    }
    qfn.set_position(qfn.position() + 1);
  }

  /// A step without drafts can leave the kept tokens of its last row alone,
  /// and a request that goes on from exactly there starts with a copy of it.
  void PrepareBackgroundCopy(TextRunnerState& state) const override {
    if (RequireQwenFlashNextState(state).session().Logits().empty())
      throw std::runtime_error("Qwen3.8-Flash-Next has no frontier to copy");
  }

  [[nodiscard]] TextDecodeStep AdvanceThroughGrammar(
      TextRunnerState& state, TextRunnerToken token, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (use_mtp_)
      return TextModelRunner::AdvanceThroughGrammar(state, token, max_tokens,
                                                    sampler);
    auto& qfn = RequireQwenFlashNextState(state);
    const auto before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    QwenFlashNextSession::DecodeResult confirmed;
    std::string error;
    if (!qfn.session().EvaluateThroughGrammar(
            static_cast<std::int32_t>(token), max_tokens, working_sampler,
            &confirmed, &error, qfn.slack())) {
      throw std::runtime_error("Qwen3.8-Flash-Next decode failed: " + error);
    }
    // The pool accepts the returned tokens once, as after a drafted step.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, confirmed, &step);
    qfn.set_position(qfn.session().Position());
    AddDraftStatistics(before, qfn.session().Statistics(), &step);
    return step;
  }

  static void AddDraftStatistics(
      const QwenFlashNextSession::SpeculativeStats& before,
      const QwenFlashNextSession::SpeculativeStats& after,
      TextDecodeStep* step) {
    step->draft_rounds = after.cycles - before.cycles;
    step->draft_tokens = after.drafted - before.drafted;
    step->draft_accepted_tokens = after.accepted - before.accepted;
    step->lookup_tokens = after.lookup - before.lookup;
    step->lookup_accepted_tokens =
        after.lookup_accepted - before.lookup_accepted;
    step->grammar_tokens = after.grammar - before.grammar;
    step->grammar_accepted_tokens =
        after.grammar_accepted - before.grammar_accepted;
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next MTP decode budget must be at least one token");
    }
    if (max_tokens == 1)
      return LastToken(state, sampler);
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto stats_before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    QwenFlashNextSession::DecodeResult decoded;
    std::string error;
    // Use the same request policy as SelectNext and the batched MTP path.
    // The engine stops before committing EOS or work beyond it, and caps a
    // step at the rows its verify serves.
    if (!qfn.session().DecodeStep(max_tokens, working_sampler, &decoded, &error,
                                  qfn.stop_at_eos(), 1,
                                  /*ends_request=*/true)) {
      throw std::runtime_error("Qwen3.8-Flash-Next MTP decode failed: " +
                               error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next batch retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, decoded, &step);
    qfn.set_position(qfn.session().Position());
    AddDraftStatistics(stats_before, qfn.session().Statistics(), &step);
    return step;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      return TextModelRunner::AdvanceBatch(advances);
    }
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(advances.size());
    std::vector<QwenFlashNextSession::AdvanceRequest> requests;
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Flash-Next token exceeds engine range");
      }
      requests.push_back(
          {&RequireQwenFlashNextState(advance.state.get()).session(),
           static_cast<std::int32_t>(advance.token),
           &outcomes[requests.size()]});
    }
    std::string error;
    (void)QwenFlashNextSession::EvaluateBatch(requests, &error);
    for (std::size_t i = 0; i < advances.size(); ++i) {
      const auto& advance = advances[i];
      if (!outcomes[i].completed) {
        auto failure = std::make_exception_ptr(std::runtime_error(
            "Flash-Next advance failed: " + outcomes[i].error));
        if (!advance.failure)
          std::rethrow_exception(failure);
        *advance.failure = failure;
        continue;
      }
      auto& state = RequireQwenFlashNextState(advance.state.get());
      state.set_position(state.session().Position());
    }
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || !use_mtp_) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    const auto count = decodes.size();
    std::vector<sampling::SamplerState> samplers;
    std::vector<QwenFlashNextSession::DecodeResult> results(count);
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(count);
    std::vector<QwenFlashNextSession::SpeculativeStats> before;
    std::vector<QwenFlashNextSession::DecodeRequest> requests;
    // A request with one token left needs no pass; the others keep their
    // place in the engine's batch here.
    std::vector<std::size_t> slots(count, count);
    samplers.reserve(count);
    before.reserve(count);
    requests.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const bool ends = !decodes[i].capped;
      if (ends && decodes[i].max_tokens == 1)
        continue;
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      auto& session = state.session();
      auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
      before.push_back(session.Statistics());
      slots[i] = requests.size();
      requests.push_back({&session, decodes[i].max_tokens, &sampler,
                          &results[i], state.stop_at_eos(), &outcomes[i],
                          ends});
    }
    std::string error;
    if (!requests.empty())
      (void)QwenFlashNextSession::DecodeBatch(requests, &error);
    const auto active_count = static_cast<std::size_t>(std::count_if(
        results.begin(), results.end(),
        [](const auto& result) { return !result.tokens.empty(); }));
    std::vector<TextDecodeStep> steps(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto slot = slots[i];
      if (slot == count) {
        try {
          steps[i] = LastToken(decodes[i].state.get(), decodes[i].sampler);
        } catch (...) {
          steps[i].failure = std::current_exception();
        }
        continue;
      }
      if (!outcomes[i].completed) {
        steps[i].failure = std::make_exception_ptr(
            std::runtime_error("Flash-Next MTP failed: " + outcomes[i].error));
        continue;
      }
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      decodes[i].sampler.get().CopyDrawStateFrom(samplers[slot]);
      state.set_position(state.session().Position());
      auto& step = steps[i];
      ResolveStepTokens(state, results[i], &step);
      if (active_count > 1 && !results[i].tokens.empty()) {
        step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = active_count};
      }
      // A request whose peers dropped out runs a single-session step,
      // which can use prompt lookup.
      AddDraftStatistics(before[slot], state.session().Statistics(), &step);
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenFlashNextState(state).position();
  }

  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override {
    const auto totals =
        RequireQwenFlashNextState(state).session().NgramRowTotals();
    return {totals.rows, totals.dedup_rows, totals.cache_hits,
            totals.disk_reads};
  }

private:
  /// The step of a request with one token left. The token is not stored: a
  /// reply without the drafter ends before it advances its last token, and
  /// the next turn has to find the same prefix either way.
  [[nodiscard]] TextDecodeStep LastToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const {
    TextDecodeStep step;
    auto selection = SelectNext(state, sampler);
    if (selection.stop)
      step.stop = true;
    else
      step.selections.push_back(std::move(selection));
    return step;
  }

  mutable models::qwen::vision::ImageCache image_cache_;
  std::shared_ptr<QwenFlashNextModel> model_;
  std::uint32_t max_context_;
  bool use_mtp_;
  std::uint32_t max_draft_tokens_;
  MakerModel maker_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  cache::Identity component_identity_;
};

// What a session's passes take beside its state, in the families whose estimate
// holds the state only (the most: Gemma 4 26B, 2.4 GiB).
constexpr std::size_t kPromptPassBytes = 3ULL << 30;

// Serves `fitting` instead of `max_context` when the automatic (no
// --context) fit shrank the context, with the same log line and error text
// as the Qwen families. The caller only fits automatic contexts, so an
// explicit --context arrives untouched. False when not even 2,048 tokens fit.
[[nodiscard]] bool ApplyFittingContext(std::string* error,
                                       std::uint32_t& max_context,
                                       std::uint32_t fitting,
                                       std::size_t session_count) {
  if (fitting >= max_context)
    return true;
  const auto memory = SessionGpuMemory().value_or(GpuMemory{});
  const auto share = memory.Limited()
                         ? "SUPERROC_SESSION_MEMORY_MIB allows " +
                               std::to_string(memory.limit_bytes >> 20) + " MiB"
                         : MemoryShare(memory.free_bytes, memory.total_bytes);
  const std::string advice =
      memory.Limited() ? "raise it" : "close other programs that use the GPU";
  const auto wanted =
      std::to_string(max_context) + " tokens" +
      (session_count == 1
           ? std::string()
           : " x " + std::to_string(session_count) + " sessions");
  if (fitting == 0) {
    SetError(error, "not enough GPU memory for a context of " + wanted + ": " +
                        share + ". Not even 2048 tokens fit; " + advice);
    return false;
  }
  Logger::Warn(
      "loader",
      "event=context_reduced context_tokens=" + std::to_string(fitting) +
          " model_context_tokens=" + std::to_string(max_context) +
          " sessions=" + std::to_string(session_count) +
          " detail=a context of " + wanted +
          " does not fit into the GPU memory (" + share + "); " + advice +
          " for more, or set --context");
  max_context = fitting;
  return true;
}
#endif

// With thinking off the reply of a Glimmer model is read as the answer from
// its first byte, unless it starts with a header. With tools the model writes
// that header, all but the part the prompt ends with: this is what goes back
// in front of the reply. Empty for every other request.
std::string GlimmerReplyPrefix(
    const TextModelRunner& runner, const ChatRequest& request,
    TextGenerationBackend::InitialOutputState initial) {
  if (initial != TextGenerationBackend::InitialOutputState::kContent ||
      !runner.MuseChannelParse() || request.tools.empty() ||
      request.tool_choice == ChatRequest::ToolChoice::kNone) {
    return {};
  }
  return std::string(tokenization::kGlimmerGenerationPrompt);
}

}  // namespace

struct InferenceBackend::Impl {
#if defined(ENGINE_ENABLE_HIP)
  struct State {
    // Metadata-only copies retain the cache. A fresh load always gets a new
    // one.
    std::shared_ptr<ScoredTexts> scores = std::make_shared<ScoredTexts>();
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::string model_id;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    std::size_t sessions{1};
    bool supports_images{false};
    bool supports_audio_input{false};
    std::shared_ptr<models::minicpmo::Media> media;
    std::shared_ptr<models::minicpmo::VoiceBank> bank;
    bool joins_chat_parts{false};
    // Lengths of the long warm-up prompts of families whose first long prompts
    // otherwise pay for kernel code and drafter state; empty without any.
    std::vector<std::size_t> long_warmup;
    ReasoningOptions reasoning_defaults;
    std::string speculative_status;
    std::uint32_t speculative_draft_limit{0};
    std::string model_path;
    std::string build_info;
  };

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        ReplySpans spans = {},
        std::optional<sampling::JsonConstraint::ToolFormat> tool_format = {},
        std::string text_prefix = {}, json::Value thought_controls = {})
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          text_prefix_(std::move(text_prefix)),
          spans_(std::move(spans)),
          tool_format_(tool_format),
          thought_controls_(std::move(thought_controls)) {}

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      TokenCallback forward = on_token;
      std::shared_ptr<bool> prefix_pending;
      if (!text_prefix_.empty() && on_token) {
        prefix_pending = std::make_shared<bool>(true);
        const std::string prefix = text_prefix_;
        forward = [prefix, prefix_pending, on_token](std::string_view piece) {
          if (*prefix_pending && !piece.empty()) {
            *prefix_pending = false;
            std::string first = prefix;
            first.append(piece);
            return on_token(first);
          }
          return on_token(piece);
        };
      }
      auto result = request_.Wait(forward, on_progress, on_start);
      if (!text_prefix_.empty()) {
        result.text.insert(0, text_prefix_);
      }
      if (spans_.may_think()) {
        const auto& runner = state_->scheduler->runner();
        result.reasoning_tokens = CountThinkingTokens(
            spans_, result.tokens,
            [&](const tokenization::TokenId& token) {
              return runner.Decode({&token, 1});
            },
            result.thought_end);
        if (ThoughtLog::Enabled())
          LogThought(result);
      }
      return result;
    }

    void SetTokenMetaCallback(const TokenMetaCallback& callback) override {
      request_.SetTokenMetaCallback(callback);
    }

    void SetDrainedCallback(const DrainedCallback& callback) override {
      request_.SetDrainedCallback(callback);
    }

    [[nodiscard]] bool reports_drained() const override { return true; }

    void Cancel() noexcept override { request_.Cancel(); }

    std::optional<sampling::JsonConstraint::ToolFormat> ToolFormat()
        const override {
      return tool_format_;
    }

  private:
    void LogThought(const Result& result) const {
      const auto split = SplitThoughts(spans_, result.text);
      if (split.thought.empty())
        return;
      ThoughtRecord record{
          .model = state_->model_id,
          .controls = thought_controls_,
          .prompt_tokens = result.prompt_tokens,
          .thought_tokens = result.reasoning_tokens,
          .reply_tokens = result.completion_tokens,
          .finish = FinishName(result),
          .ended_by = result.decider.choice_closed    ? "decider"
                      : result.answer_watch_fired     ? "answer_watch"
                      : result.loop_guard_fired       ? "loop_guard"
                      : result.reasoning_budget_fired ? "budget"
                                                      : "none",
          .thought_seconds = std::nullopt,
          .thought = split.thought,
          .after = split.after};
      // From the first token to the one behind the thought, or to the last.
      if (!result.token_ms.empty())
        record.thought_seconds =
            result.token_ms[std::min(result.reasoning_tokens,
                                     result.token_ms.size() - 1)] /
            1000.0;
      ThoughtLog::Write(record);
    }

    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    std::string text_prefix_;
    ReplySpans spans_;
    const std::optional<sampling::JsonConstraint::ToolFormat> tool_format_;
    json::Value thought_controls_;
  };

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      ReplySpans spans = {}, std::string text_prefix = {},
      json::Value thought_controls = {}) const {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    if (current->bank)
      current->bank->warmup->BeforeRequest();
    auto request = current->scheduler->Submit(
        std::move(prompt_tokens), max_tokens, sampling, is_cancelled,
        static_cast<bool>(on_token),
        TextRequestMetadata{
            .client_id = std::move(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(context),
            .cache_prompt = cache_prompt,
            .cache_prefix_tokens = cache_prefix_tokens,
            .stop_sequences = stop_sequences,
            .reply_spans = spans,
            .token_times = ThoughtLog::Enabled(),
        });
    ScheduledGenerationRequest generation(
        std::move(current), std::move(request), std::move(spans), {},
        std::move(text_prefix), std::move(thought_controls));
    return generation.Wait(on_token, {}, {});
  }

  mutable std::mutex state_mutex;
  sampling::FileSampling file_sampling;  // of the model loaded last
  std::shared_ptr<const State> state;
#endif
};

InferenceBackend::InferenceBackend() : impl_(std::make_unique<Impl>()) {}

InferenceBackend::~InferenceBackend() {
#if defined(ENGINE_ENABLE_HIP)
  LogFp4SlotRefusals("shutdown");
#endif
}

bool InferenceBackend::load(const std::string& model_path, std::string* error,
                            std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            const TextSpeculativeConfig& speculative_config,
                            const TextDiskCacheConfig& disk_cache_config,
                            const std::string& vision_option,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const std::string& voice_dir) {
  (void)voice_dir;
  // `--mmproj off`: no image file, also not the one a model finds by itself.
  const bool vision_off = vision_option == "off";
  const std::string vision_model_path =
      vision_off ? std::string{} : vision_option;
  // Ling-3.0-flash (bailingmoe3). Recognised before any architecture-specific
  // loader so a Ling artifact is never handed to the Qwen one, which would
  // reinterpret a ROCmFP4/KDA file as a Qwen file and fail deep in tensor
  // binding with a misleading message. Bound and validated here, in every
  // build configuration, so a bad artifact reports why rather than what broke
  // downstream.
  {
    std::string probe_error;
    auto probe = core::GgufReader::OpenFile(
        model_path, &probe_error, core::GgufReader::FileRole::kMetadata);
    if (probe && ::superroc::npu::Requested()) {
      const auto route = ::superroc::npu::RouteFor(
          probe->GetMetadataString("general.architecture").value_or(""));
      ::superroc::npu::ProcessStatus().route.store(route);
      if (route == ::superroc::npu::Route::Unavailable) {
        std::fprintf(stderr,
                     "superroc: npu prefill off: this model family "
                     "has no NPU prompt adapter, using GPU\n");
      }
    }
    if (probe != nullptr &&
        !ValidatePairedDraft(
            speculative_config,
            probe->GetMetadataString("general.architecture").value_or(""),
            error))
      return false;
    if (probe != nullptr &&
        superroc::core::IsModelFamily(
            probe->GetMetadataString("general.architecture").value_or(""),
            superroc::core::ModelFamilyId::kBailingMoe3)) {
      // The probe above reads metadata only (kMetadata): no tensor overlay,
      // no ROCmFPX repack. The Ling weights bind below reads tensor data
      // (ling3/weights.cpp ModelWeights::Bind), so re-open with the default
      // role here; everything downstream sees the same full reader as before.
      probe = core::GgufReader::OpenFile(model_path, &probe_error);
      if (probe == nullptr) {
        SetError(error, "Failed to open Ling artifact: " + probe_error);
        return false;
      }
      std::shared_ptr<models::ling3::vision::VisionTower> vision_tower;
      if (!vision_model_path.empty()) {
        // The sidecar itself decides whether this text artifact can take
        // --mmproj: a Ling text file (3.0-flash-VL, 3.2-air, ...) pairs with a
        // clip mmproj whose projector is the Ling 3 vision one and whose output
        // width is the text hidden size. Reading those two keys refuses a
        // text-only artifact or a foreign projector with a specific reason,
        // instead of keying vision on the "vl" substring of general.name.
        std::string mmproj_error;
        const auto mmproj =
            core::GgufReader::OpenFile(vision_model_path, &mmproj_error,
                                       core::GgufReader::FileRole::kMetadata);
        if (mmproj == nullptr) {
          SetError(error, "Failed to read Ling mmproj: " + mmproj_error);
          return false;
        }
        const std::string projector_type(
            mmproj->GetMetadataString("clip.projector_type").value_or(""));
        const std::uint64_t projection_dim =
            mmproj->GetMetadataUint64("clip.vision.projection_dim").value_or(0);
        const std::string text_arch(
            probe->GetMetadataString("general.architecture").value_or(""));
        const std::uint64_t text_hidden =
            probe->GetMetadataUint64(text_arch + ".embedding_length")
                .value_or(0);
        if (projector_type != "ling3vl") {
          SetError(error, "mmproj projector '" + projector_type +
                              "' is not the Ling 3 vision projector (ling3vl)");
          return false;
        }
        if (text_hidden == 0 || projection_dim != text_hidden) {
          SetError(error,
                   "mmproj projector width does not match this Ling file");
          return false;
        }
      }
      auto weights = models::ling3::ModelWeights::Bind(*probe, &probe_error);
      if (!weights.has_value()) {
        SetError(error, "Unsupported Ling-3.0-flash artifact: " + probe_error);
        return false;
      }
      // Ling 3 drafts with the MTP block of its own file. `--speculative mtp`
      // turns that on, like LING3_MTP=1 does, and `-d N` pins the draft
      // length, like LING3_MTP_NMAX=N; without the flag a set LING3_MTP
      // still decides. With neither, a text model stored like the file this
      // was measured on drafts as well. The variables are read once, further
      // down, when the model and its runner are built. The family has no
      // other drafter.
      auto draft_backend = speculative_config.backend;
      if (draft_backend == TextSpeculativeBackend::kDisabled &&
          speculative_config.automatic && vision_model_path.empty() &&
          std::getenv("LING3_MTP") == nullptr &&
          models::ling3::DraftsByDefault(*weights)) {
        draft_backend = TextSpeculativeBackend::kMtp;
        Logger::Info("loader",
                     "event=speculative_auto backend=mtp "
                     "reason=model_file_mtp_block");
      }
      if (draft_backend == TextSpeculativeBackend::kMtp) {
        if (!speculative_config.draft_model_path.empty()) {
          SetError(error,
                   "Ling 3 drafts with the MTP block inside the model file; "
                   "--mtp-model is not used");
          return false;
        }
        if (!probe->HasMtpTensors()) {
          SetError(error, "this Ling file carries no MTP block to draft with");
          return false;
        }
        (void)::setenv("LING3_MTP", "1", 1);
        // One drafted token per step is the fastest on every text measured.
        (void)::setenv("LING3_MTP_NMAX",
                       std::to_string(speculative_config.default_draft_tokens
                                          ? 1U
                                          : speculative_config.max_draft_tokens)
                           .c_str(),
                       0);
        // The check of a drafted token reads every weight once for both rows;
        // as two plain steps it costs more than the draft wins.
        for (const char* on :
             {"LING3_MTP_MULTI", "SUPERROC_LING3_VERIFY_MULTIROW",
              "SUPERROC_LING3_VERIFY_MT", "SUPERROC_LING3_MTP_SPLITK"}) {
          (void)::setenv(on, "1", 0);
        }
      } else if (draft_backend != TextSpeculativeBackend::kDisabled) {
        SetError(error,
                 "Ling 3 drafts only with its own MTP block: use "
                 "--speculative mtp");
        return false;
      }
      auto tokenizer =
          models::ling3::LingTokenizer::FromGguf(*probe, &probe_error);
      if (!tokenizer.has_value()) {
        SetError(error, "Unsupported Ling-3.0-flash tokenizer: " + probe_error);
        return false;
      }
      if (!vision_model_path.empty()) {
        for (const char* marker :
             {"<|image_pad|>", "<|vision_start|>", "<|vision_end|>"}) {
          if (tokenizer->Encode(marker, false, true).size() != 1) {
            SetError(error, "Ling-VL file has no vision placeholder tokens");
            return false;
          }
        }
        std::string vision_error;
        vision_tower = models::ling3::vision::VisionTower::Open(
            vision_model_path, &vision_error);
        if (!vision_tower) {
          SetError(error, "Ling-VL mmproj rejected: " + vision_error);
          return false;
        }
      }
      auto ling_model = models::ling3::Model::Load(
          model_path,
          models::ling3::ModelOptions{
              .max_context = max_context,
#if defined(ENGINE_ENABLE_HIP)
              // The ROCm executor is not written yet; rocm_backend.cpp refuses
              // with a message naming what is missing, so this is honest
              // rather than silently falling back.
              .backend = models::ling3::BackendKind::kRocm,
#else
              .backend = models::ling3::BackendKind::kCpuReference,
#endif
          },
          &probe_error);
      if (ling_model == nullptr) {
        SetError(error,
                 "Failed to create the Ling-3.0-flash model: " + probe_error);
        return false;
      }
      // This branch runs before the HIP-guarded section, so `reader` and
      // `resolved_disk_cache_config` are not in scope here: the probe is
      // `probe`, and the disk cache gets its fingerprints just below.
      if (vision_tower &&
          vision_tower->OutputWidth() !=
              static_cast<int>(ling_model->config().hidden_size)) {
        SetError(error, "mmproj projector width does not match this Ling file");
        return false;
      }
      TextDiskCacheConfig ling_disk_cache_config = disk_cache_config;
#if defined(ENGINE_ENABLE_HIP)
      // The disk tier keys a saved session on the exact files it came from.
      if (DiskCacheEnabled(ling_disk_cache_config) &&
          ling_disk_cache_config.model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "Ling-3", *probe,
              &ling_disk_cache_config.model_artifact_fingerprint, error)) {
        return false;
      }
      if (DiskCacheEnabled(ling_disk_cache_config) && vision_tower &&
          ling_disk_cache_config.vision_artifact_fingerprint.empty() &&
          !FingerprintArtifactFile(
              "Ling-3 mmproj", vision_model_path,
              &ling_disk_cache_config.vision_artifact_fingerprint, error)) {
        return false;
      }
#endif
      // The Ling engine runs its own MTP block (LING3_MTP, set above for
      // --speculative mtp); none of the server-side draft backends is used
      // for this family, so the runner is built with them off.
      TextSpeculativeConfig engine_drafts = speculative_config;
      engine_drafts.backend = TextSpeculativeBackend::kDisabled;
      return load(std::move(ling_model), error, max_context, session_count,
                  prefill_policy, scheduler_policy, engine_drafts,
                  std::move(ling_disk_cache_config), ram_cache_config,
                  std::move(vision_tower));
    }
  }

#if defined(ENGINE_ENABLE_HIP)
  TextDiskCacheConfig resolved_disk_cache_config = disk_cache_config;
  std::string load_error;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error);
  if (reader_owner == nullptr) {
    SetError(error, "Failed to open GGUF: " + load_error);
    return false;
  }
  const std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->file_sampling = sampling::ReadFileSampling(*reader);
  }
  if (hip::placement::Requested() &&
      !hip::placement::Supported(
          reader->GetMetadataString("general.architecture").value_or(""))) {
    if (!hip::placement::AutomaticOnly()) {
      SetError(error, "Weight placement requires a supported HIP text loader");
      return false;
    }
    std::cerr << "Automatic weight placement is not available for this "
                 "architecture. Loading all weights on the device.\n";
  }
  const bool native_context = max_context == 0;
  if (native_context) {
    const auto architecture =
        reader->GetMetadataString("general.architecture").value_or("");
    const auto native =
        reader->GetMetadataUint64(std::string(architecture) + ".context_length")
            .value_or(0);
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "GGUF has no valid native context length; specify --context");
      return false;
    }
    max_context = static_cast<std::uint32_t>(native);
  }

  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kDeepSeek4)) {
    if (!vision_model_path.empty()) {
      SetError(error, "DeepSeek does not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark) {
      SetError(error,
               "DeepSeek HTTP models support only DSpark speculative decoding");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "DeepSeek DSpark HTTP decoding requires --dspark-model");
      return false;
    }
    if (!models::deepseek_v4_flash::ValidateGgufTemplate(*reader,
                                                         &load_error)) {
      SetError(error, "Unsupported DeepSeek chat template: " + load_error);
      return false;
    }
    auto model = models::deepseek_v4_flash::Model::Load(
        model_path,
        models::deepseek_v4_flash::ModelOptions{
            .max_context = max_context,
            .dspark_model_path =
                speculative_config.backend == TextSpeculativeBackend::kDSpark
                    ? speculative_config.draft_model_path
                    : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create DeepSeek model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "DeepSeek", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "DSpark", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kQwen4Exp)) {
    const bool qwen4_pair =
        speculative_config.backend == TextSpeculativeBackend::kDFlash2Mtp;
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp &&
        !qwen4_pair) {
      SetError(error,
               "Qwen3.8-Flash-Next HTTP models support only MTP and "
               "DFlash2+MTP speculative decoding (--speculative mtp "
               "--mtp-model, or --speculative dflash2+mtp --dflash-model "
               "--mtp-model)");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
        speculative_config.draft_model_path.empty()) {
      SetError(error,
               "Qwen3.8-Flash-Next MTP HTTP decoding requires --mtp-model");
      return false;
    }
    if (qwen4_pair && (speculative_config.draft_model_path.empty() ||
                       speculative_config.second_draft_model_path.empty())) {
      SetError(error,
               "Qwen3.8-Flash-Next DFlash2+MTP HTTP decoding requires "
               "--dflash-model and --mtp-model");
      return false;
    }
    if ((speculative_config.backend == TextSpeculativeBackend::kMtp ||
         qwen4_pair) &&
        (speculative_config.max_draft_tokens == 0 ||
         speculative_config.min_draft_tokens != 1)) {
      SetError(error,
               "Flash-Next MTP requires a positive draft limit and "
               "--min-draft-tokens 1");
      return false;
    }
    if (qwen4_pair) {
      // The published DFlash2+MTP recipe through the environment; user-set
      // values win (setenv with overwrite 0).
      (void)::setenv("SUPERROC_FN_DFLASH_MODEL",
                     speculative_config.draft_model_path.c_str(), 0);
      (void)::setenv("SUPERROC_FN_DFLASH_TAP", "hc_mixed", 0);
      (void)::setenv("SUPERROC_FN_DFLASH_KV_ONLY", "1", 0);
      (void)::setenv("SUPERROC_FN_DFLASH_SHORT", "1", 0);
      (void)::setenv("SUPERROC_DFLASH_DRAFT_VOCAB", "49152", 0);
      (void)::setenv("SUPERROC_MTP_POLICY", "adaptive", 0);
      // Either drafter can propose any round; time per token decides.
      (void)::setenv("SUPERROC_FN_DFLASH_SWITCH", "1", 0);
      if (reader->GetMetadataUint64("qwen4exp.embedding_length") == 2048) {
        // Verify only the drafts whose expected gain pays for their row: the
        // block drafter always proposes seven, and without this every round
        // pays for eight rows. Chooses how many are checked, never a token.
        (void)::setenv("SUPERROC_Q4_DFA70", "2", 0);
        (void)::setenv("SUPERROC_Q4_PRICE75", "6", 0);
        (void)::setenv("SUPERROC_Q4_BIAS84", "2", 0);
      }
    }
    // The Qwen4 size (Flash-Next, 2560 wide, shares this loader) on a file
    // without a recipe, which would have set these as one measured whole.
    if (reader->GetMetadataUint64("qwen4exp.embedding_length") == 2048 &&
        (qwen4_pair || superroc::core::GetEnv("SUPERROC_Q4_HC71") == nullptr)) {
      // The exact fused kernels of the narrow pass, which give the same bits
      // for every storage type (greedy replies compared with plain decoding
      // on the stock UD-Q4_K_XL file).
      static constexpr std::pair<const char*, const char*> kQwen4Narrow[] = {
          {"SUPERROC_Q4_HEAD68", "3"},      {"SUPERROC_Q4_DECODE88", "1"},
          {"SUPERROC_Q4_HC71", "m2"},       {"SUPERROC_Q4_MIX62", "2"},
          {"SUPERROC_Q4_PACK63", "2"},      {"SUPERROC_Q4_PREP92", "4"},
          {"SUPERROC_Q4_VEC96", "2"},       {"SUPERROC_Q4_SHORT82", "1"},
          {"SUPERROC_Q4_GDN76", "1"},       {"SUPERROC_Q4_ATTN91", "1"},
          {"SUPERROC_Q4_REPLAY79", "1"},    {"SUPERROC_Q4_NARROW93", "2"},
          {"SUPERROC_Q4_NARROW_WIDE", "1"}, {"SUPERROC_MTP_POLICY", "adaptive"},
      };
      for (const auto& [name, value] : kQwen4Narrow) {
        (void)::setenv(name, value, 0);
      }
    }
    // The compiled Qwen3.8 chat template renders through the artifact's
    // own tokenizer (the same vocabulary and pre-tokenizer as Qwen3.8).
    if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*reader,
                                                              &load_error)) {
      SetError(error,
               "Unsupported Qwen3.8-Flash-Next chat template: " + load_error);
      return false;
    }
    // The model owns prefill geometry for both bulk and scheduled requests.
    // A DFlash2+MTP pair loads MTP from the second path; DFlash2 arrives
    // through SUPERROC_FN_DFLASH_MODEL set above.
    const std::string qwen4_mtp_path =
        speculative_config.backend == TextSpeculativeBackend::kMtp
            ? speculative_config.draft_model_path
        : qwen4_pair ? speculative_config.second_draft_model_path
                     : std::string{};
    auto model = models::qwen38_flash_next::Model::Load(
        model_path,
        models::qwen38_flash_next::ModelOptions{
            .max_context = max_context,
            .mtp_model_path = qwen4_mtp_path,
            .max_draft_tokens = speculative_config.max_draft_tokens,
            .vision_model_path = vision_option,
            .decode_concurrency = static_cast<std::uint32_t>(
                std::clamp<std::size_t>(session_count, 1, 8)),
        },
        &load_error);
    if (model == nullptr) {
      SetError(error,
               "Failed to create Qwen3.8-Flash-Next model: " + load_error);
      return false;
    }
    // RAM checkpoints cannot outlive this loaded model. Their process-local
    // identity is sufficient; hashing every shard here adds a complete model
    // read on each fresh container start even when disk caching is disabled.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Qwen3.8-Flash-Next", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kMtp &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "Qwen3.8-Flash-Next MTP", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) && qwen4_pair) {
      if (resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifactFile(
              "Qwen3.8-Flash-Next MTP",
              speculative_config.second_draft_model_path,
              &resolved_disk_cache_config.draft_model_artifact_fingerprint,
              error)) {
        return false;
      }
      if (resolved_disk_cache_config.second_draft_model_artifact_fingerprint
              .empty() &&
          !FingerprintArtifactFile(
              "Qwen3.8-Flash-Next DFlash", speculative_config.draft_model_path,
              &resolved_disk_cache_config
                   .second_draft_model_artifact_fingerprint,
              error)) {
        return false;
      }
    }
    return load(std::move(model), error, native_context ? 0 : max_context,
                session_count, prefill_policy, scheduler_policy,
                speculative_config, std::move(resolved_disk_cache_config),
                ram_cache_config);
  }
  // Raon-1 mini (raon1). Recognised before the registry gate so the artifact
  // is bound by its own loader instead of falling through into the Qwen one,
  // which would reinterpret the RDA/MLA file as a Qwen file. Bound and
  // validated here, in every HIP build, so a bad artifact reports why.
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kRaon1)) {
    if (!vision_model_path.empty()) {
      SetError(error, "raon1 does not support vision");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error, "raon1 has no speculative decoding yet");
      return false;
    }
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &load_error);
    if (tokenizer == nullptr) {
      SetError(error, "Unsupported raon1 tokenizer: " + load_error);
      return false;
    }
    auto model = models::raon1::Model::Load(
        model_path,
        models::raon1::ModelOptions{
            .max_context = max_context,
            .backend = models::raon1::BackendKind::kRocm,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create the raon1 model: " + load_error);
      return false;
    }
    // The disk tier keys a saved session on the exact file it came from.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "raon1", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    return load(std::move(model),
                std::shared_ptr<const tokenization::QwenTokenizer>(
                    std::move(tokenizer)),
                error, max_context, session_count, prefill_policy,
                scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  // Hy4 Flash (hy_v4_flash), before the registry gate like Raon-1.
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kHy4Flash)) {
    if (!vision_model_path.empty()) {
      SetError(error, "hy_v4_flash does not support vision yet");
      return false;
    }
    const bool hy4_dflash2 =
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    if (!hy4_dflash2 &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "hy_v4_flash supports only --speculative dflash2 with "
               "--dflash-model <Hy4.1-Flash-DFly2.1.gguf>; it has no MTP head");
      return false;
    }
    if (hy4_dflash2 && speculative_config.draft_model_path.empty()) {
      SetError(error,
               "hy_v4_flash DFlash2 drafting requires --dflash-model "
               "<Hy4.1-Flash-DFly2.1.gguf>");
      return false;
    }
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &load_error);
    if (tokenizer == nullptr) {
      SetError(error, "Unsupported hy_v4_flash tokenizer: " + load_error);
      return false;
    }
    auto model = models::hy4_flash::Hy4FlashModel::Load(
        model_path, {.max_context = max_context}, &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create the hy_v4_flash model: " + load_error);
      return false;
    }
    std::shared_ptr<models::hy4_flash::Hy4Drafter> hy4_drafter;
    if (hy4_dflash2) {
      std::string draft_error;
      hy4_drafter = models::hy4_flash::Hy4Drafter::Load(
          speculative_config.draft_model_path, model->DrafterTarget(),
          &draft_error);
      if (hy4_drafter == nullptr) {
        SetError(error,
                 "Failed to create the hy_v4_flash drafter: " + draft_error);
        return false;
      }
    }
    return load(
        std::move(model),
        std::shared_ptr<const tokenization::QwenTokenizer>(
            std::move(tokenizer)),
        std::string(
            reader->GetMetadataString("general.name").value_or("hy4-flash")),
        error, max_context, session_count, prefill_policy, scheduler_policy,
        speculative_config, std::move(resolved_disk_cache_config),
        ram_cache_config, std::move(hy4_drafter));
  }
  // NemoChonk (nemochonk). Recognised before the registry gate for the same
  // reason as Raon-1: the artifact is bound by its own loader instead of
  // falling through into the Qwen one. The family supports embedded MTP.
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kNemoChonk)) {
    if (!ValidNemoDraft(speculative_config, error))
      return false;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &load_error);
    if (tokenizer == nullptr) {
      SetError(error, "Unsupported nemochonk tokenizer: " + load_error);
      return false;
    }
    auto model = models::nemochonk::Model::Load(
        model_path,
        models::nemochonk::ModelOptions{.max_context = max_context,
                                        .vision_path = vision_model_path},
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create the nemochonk model: " + load_error);
      return false;
    }
    if (const auto& vision = model->vision(); vision != nullptr) {
      // Hashed here rather than in the first image request.
      const auto started = Clock::now();
      (void)vision->identity();
      using Milliseconds = std::chrono::duration<double, std::milli>;
      Logger::Info(
          "loader",
          "event=vision_prepared resident_bytes=" +
              std::to_string(vision->ResidentBytes()) + " identity_ms=" +
              std::to_string(Milliseconds(Clock::now() - started).count()) +
              " " + Logger::MemoryStatus());
    }
    // The disk tier keys a saved session on the exact file it came from.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "nemochonk", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    return load(std::move(model),
                std::shared_ptr<const tokenization::QwenTokenizer>(
                    std::move(tokenizer)),
                error, native_context ? 0 : max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  // The registry is the architecture gate. Unknown arches
  // fail closed instead of falling through into the Qwen loader; the
  // per-family refusals come from the table.
  {
    const auto arch =
        reader->GetMetadataString("general.architecture").value_or("");
    const superroc::core::ModelFamily* family =
        superroc::core::FindModelFamily(arch);
    if (family == nullptr) {
      SetError(error, "unsupported architecture: " + std::string(arch));
      return false;
    }
    if (!family->vision_refusal.empty() && !vision_model_path.empty()) {
      SetError(error, std::string(family->vision_refusal));
      return false;
    }
    if (!family->speculative_refusal.empty() &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error, std::string(family->speculative_refusal));
      return false;
    }
    // inkling2_loop serves through its own executor path (decode, batched
    // prompt pass, snapshots); the vision/speculative refusals above apply.
    // LFM2: DSpark drafting via dflash2 only. There is no MTP head (and
    // the DeepSeek DSpark enumerator is a different support model), so
    // every other backend refuses here with the arch in the message.
    if (superroc::core::IsLfm2Family(arch) &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error, std::string(arch) +
                          " supports only --speculative dflash2 with a DSpark "
                          "drafter (--dflash-model); it has no MTP head");
      return false;
    }
    // plain Llama, Flint and Muse Glimmer accept only DFlash2 drafting, for
    // the same reason as LFM2 (no MTP head in the target file).
    if ((superroc::core::IsModelFamily(arch,
                                       superroc::core::ModelFamilyId::kLlama) ||
         superroc::core::IsModelFamily(arch,
                                       superroc::core::ModelFamilyId::kFlint) ||
         superroc::core::IsModelFamily(
             arch, superroc::core::ModelFamilyId::kMuseGlimmer)) &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error, std::string(arch) +
                          " supports only --speculative dflash2 "
                          "(--dflash-model); it has no MTP head");
      return false;
    }
    // Inkling 2 accepts either individual sidecar or an explicit pair.
    if (superroc::core::IsModelFamily(
            arch, superroc::core::ModelFamilyId::kInkling2Loop) &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash2DSpark &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error, "inkling2_loop has no speculative decoding yet");
      return false;
    }
    // Gemma 4 accepts its MTP drafter via --speculative mtp (--mtp-model,
    // loaded with models::gemma4::gpu::MtpGpu) and a DFlash-2 drafter via
    // --speculative dflash2 (--dflash-model, the shared-target load that
    // binds the target's tied head and reads the engine's residual taps).
    // DSpark has no drafter for this family.
    if (superroc::core::IsModelFamily(arch,
                                      superroc::core::ModelFamilyId::kGemma4) &&
        speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error, std::string(arch) +
                          " supports only --speculative mtp (--mtp-model) or "
                          "--speculative dflash2 (--dflash-model)");
      return false;
    }
    // Prompt lookup on inkling2_loop: copied tokens verify in chunks of at
    // most 8 rows (the target's advertised row limit), which run the same
    // decode-rows pass as plain serving, and device tap rows forward
    // through the lookup wrapper to the neural drafter.
    // MiniCPM5 runs on the Flint chassis, whose multi-row verify pass has no
    // attention gate and still applies q/k norms and sinks. Refuse copied
    // tokens until that pass serves this family.
    if (superroc::core::IsModelFamily(
            arch, superroc::core::ModelFamilyId::kMiniCpm5Moe) &&
        speculative_config.prompt_lookup) {
      SetError(error, "minicpm5_moe does not support --prompt-lookup yet");
      return false;
    }
  }
  // Gemma 4 (dense): the package in src/models/gemma4 has its own GPU engine
  // (gemma4_engine.hpp), so the file must not fall through into the Qwen
  // loader below -- the Qwen weight binder reads a gemma4 file as a Qwen
  // hybrid and refuses at blk.0 ("Unexpected Qwen layer kind"). Load it
  // exactly as gemma4_gpu_test loads it: Engine::Load on the file plus the
  // shared Qwen tokenizer built from the same GGUF. The registry gate above
  // already refused vision and every speculative backend but MTP for this
  // family.
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kGemma4)) {
    // The engine owns the single session state (rings and V-hat planes are
    // built into the Engine), so the pool holds exactly one state.
    if (session_count == 0)
      session_count = 1;
    if (session_count != 1) {
      SetError(error,
               "gemma4 serves one session (its engine owns the single session "
               "state); use --sessions 1");
      return false;
    }
    // The disk tier serializes the engine snapshot bytes verbatim under a
    // versioned header; the identity needs the artifact fingerprints, as
    // every other family resolves them here.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Gemma 4", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kMtp &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "Gemma 4 MTP", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &load_error);
    if (tokenizer == nullptr) {
      SetError(error, "Unsupported gemma4 tokenizer: " + load_error);
      return false;
    }
    // Without --context serve the largest round context the session has
    // memory for, as the Qwen families do. The engine state is sized for it
    // at Engine::Load below, so the fit runs before the load.
    if (native_context) {
      if (const auto config = models::gemma4::Config::FromGguf(*reader)) {
        if (const auto memory = SessionGpuMemory()) {
          // One session: the engine owns the single session state. Nothing of
          // the model is loaded yet, so its weights and the drafter's still
          // have to come out of the free memory. A session limit of the user
          // is for the session alone.
          std::size_t to_load = 0;
          for (const auto& tensor : reader->GetTensors())
            to_load += tensor.size_bytes;
          const auto& draft = speculative_config.draft_model_path;
          std::error_code missing;
          if (!draft.empty() &&
              !std::filesystem::equivalent(draft, model_path, missing)) {
            const auto draft_bytes = std::filesystem::file_size(draft, missing);
            if (!missing)
              to_load += draft_bytes;
          }
          const std::size_t free_bytes =
              memory->free_bytes - std::min(memory->free_bytes, to_load);
          const std::uint32_t fitting = FitAutomaticContext(
              max_context, session_count, free_bytes, memory->limit_bytes,
              !hip::RequiresLocalVram(), kPromptPassBytes,
              [&](std::uint32_t context) {
                return models::gemma4::gpu::Engine::StateBytesForContext(
                    *config, context);
              },
              /*automatic=*/true);
          if (!ApplyFittingContext(error, max_context, fitting, session_count))
            return false;
        }
      }
    }
    // The MTP drafter (--speculative mtp --mtp-model FILE), loaded exactly
    // as gemma4_gpu_test loads it: models::gemma4::gpu::MtpGpu::Load on the
    // sidecar file. The DFlash2 drafter (--speculative dflash2
    // --dflash-model FILE) is the shared-target load: its weights bind the
    // target GGUF's token_embd (the tied head) and it drafts from the
    // engine's captured residual taps; the draft head scores the target's
    // own softcap so its distribution matches the head it was tied to.
    std::shared_ptr<models::gemma4::gpu::MtpGpu> drafter;
    std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash;
    if (speculative_config.backend == TextSpeculativeBackend::kMtp) {
      if (speculative_config.draft_model_path.empty()) {
        SetError(error, "gemma4 --speculative mtp needs --mtp-model FILE");
        return false;
      }
      auto loaded = LoadGemma4Drafter(speculative_config.draft_model_path,
                                      max_context, &load_error);
      if (loaded == nullptr) {
        SetError(error, "Failed to create the gemma4 drafter: " + load_error);
        return false;
      }
      drafter = std::move(loaded);
    } else if (speculative_config.backend == TextSpeculativeBackend::kDFlash) {
      if (speculative_config.draft_model_path.empty()) {
        SetError(error,
                 "gemma4 --speculative dflash2 needs --dflash-model FILE");
        return false;
      }
      if (DiskCacheEnabled(resolved_disk_cache_config) &&
          resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifactFile(
              "Gemma 4 DFlash", speculative_config.draft_model_path,
              &resolved_disk_cache_config.draft_model_artifact_fingerprint,
              error)) {
        return false;
      }
      std::string dflash_error;
      auto dflash_reader_owner = core::GgufReader::OpenFile(
          speculative_config.draft_model_path, &dflash_error,
          core::GgufReader::FileRole::kSidecar);
      if (dflash_reader_owner == nullptr) {
        SetError(error, "Failed to open the DFlash GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> dflash_reader(
          std::move(dflash_reader_owner));
      auto target_reader_owner = core::GgufReader::OpenFile(
          model_path, &dflash_error, core::GgufReader::FileRole::kModel);
      if (target_reader_owner == nullptr) {
        SetError(error, "Failed to reopen the model GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> target_reader(
          std::move(target_reader_owner));
      auto dflash_model = hip::QwenDFlashGpuModel::CreateWithSharedTarget(
          dflash_reader, target_reader, &dflash_error);
      if (dflash_model == nullptr) {
        SetError(error,
                 "Failed to create the gemma4 DFlash model: " + dflash_error);
        return false;
      }
      const Gemma4BlockDrafts block_drafts = ChooseGemma4BlockDrafts(
          speculative_config.dflash_policy, speculative_config.max_draft_tokens,
          dflash_model->GetDFlashConfig().block_size,
          models::gemma4::gpu::Engine::kStepRows);
      if (block_drafts.shortened && !speculative_config.default_draft_tokens) {
        Logger::Warn("loader",
                     "event=draft_limit_reduced draft_limit=" +
                         std::to_string(block_drafts.limit) + " asked_for=" +
                         std::to_string(speculative_config.max_draft_tokens) +
                         " detail=this drafter drafts at most this many tokens "
                         "per step");
      }
      hip::QwenDFlashGpuDraftConfig dflash_config;
      dflash_config.policy = block_drafts.policy;
      dflash_config.max_draft_tokens = block_drafts.limit;
      // Asked for: more drafts than the measured seven.
      dflash_config.flat_verify =
          block_drafts.limit >
          speculative::DFlashLengthController::kMeasuredDraftTokens;
      dflash_config.max_context = static_cast<std::uint32_t>(max_context);
      dflash_config.head_softcap =
          reader->GetMetadataFloat32("gemma4.final_logit_softcapping")
              .value_or(0.0F);
      dflash = hip::QwenDFlashGpuDraftBackend::Create(
          std::move(dflash_model), dflash_config, &dflash_error);
      if (dflash == nullptr) {
        SetError(error,
                 "Failed to create the gemma4 DFlash backend: " + dflash_error);
        return false;
      }
      // SUPERROC_G4_DRAFT_AUTO=1: both drafters. The MTP sidecar loads
      // exactly as --speculative mtp does; the runner starts every request
      // on DFlash2 and switches to MTP per its draft_auto rule.
      if (speculative_config.draft_auto) {
        if (speculative_config.auto_mtp_model_path.empty()) {
          SetError(error,
                   "gemma4 SUPERROC_G4_DRAFT_AUTO=1 needs both "
                   "--dflash-model and --mtp-model");
          return false;
        }
        auto loaded = models::gemma4::gpu::MtpGpu::Load(
            speculative_config.auto_mtp_model_path, max_context, &load_error);
        if (loaded == nullptr) {
          SetError(error, "Failed to create the gemma4 drafter: " + load_error);
          return false;
        }
        drafter = std::move(loaded);
      }
    }
    models::gemma4::gpu::EngineOptions engine_options;
    engine_options.max_context = max_context;
    auto engine = models::gemma4::gpu::Engine::Load(model_path, engine_options,
                                                    &load_error);
    if (engine == nullptr) {
      SetError(error, "Failed to create the gemma4 engine: " + load_error);
      return false;
    }
    Logger::Info("backend",
                 "event=gemma4_prompt_route " + engine->PromptRouteReport());
    std::string model_name = std::string(
        reader->GetMetadataString("general.name").value_or("gemma4"));
    // A draft step costs half a millisecond here and a verified row four on the
    // 26B: long chains pay as long as the drafter is sure of each token. A
    // length from the command line keeps the gate of a Qwen MTP block, which
    // suits a short chain. The DFlash2-to-MTP mode has its own setting: three
    // tokens, no gate and the whole head.
    const bool moe = engine->config().expert_count != 0;
    float draft_p_min = 0.0F;
    TextSpeculativeConfig draft_config = speculative_config;
    if (draft_config.backend == TextSpeculativeBackend::kMtp) {
      draft_p_min = hip::MtpEffectivePMin(moe);
      if (draft_config.default_draft_tokens) {
        draft_p_min = hip::MtpEffectivePMinOr(moe ? 0.70F : 0.65F);
        draft_config.max_draft_tokens =
            std::max(moe ? 5U : 7U, draft_config.min_draft_tokens);
      }
      draft_config.draft_gate = draft_p_min;
    }
    // A drafted reply also copies from its conversation where it repeats it.
    // Without a drafter that is up to --prompt-lookup: a reply that cannot
    // copy is then a little faster one token at a time.
    const bool copies =
        speculative_config.prompt_lookup ||
        (speculative_config.default_prompt_lookup &&
         speculative_config.backend != TextSpeculativeBackend::kDisabled &&
         speculative::CopiesBesideDrafter(
             superroc::core::ModelFamilyId::kGemma4));
    auto runner = std::make_shared<server::Gemma4TextRunner>(
        std::shared_ptr<models::gemma4::gpu::Engine>(std::move(engine)),
        std::move(drafter),
        static_cast<std::uint32_t>(draft_config.max_draft_tokens),
        std::shared_ptr<const tokenization::QwenTokenizer>(
            std::move(tokenizer)),
        std::move(model_name), max_context,
        resolved_disk_cache_config.model_artifact_fingerprint,
        resolved_disk_cache_config.draft_model_artifact_fingerprint,
        std::move(dflash), draft_p_min, copies);
    return load(std::move(runner), error, max_context, session_count,
                prefill_policy, scheduler_policy, std::move(draft_config),
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  // KAT: qwen35moe binds on the Qwen chassis. Refuse vision, the DeepSeek
  // DSpark enumerator, and a sidecar MTP draft. `--speculative dflash2` is
  // accepted only when the sidecar is the markov/DSpark kind.
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kQwen35Moe)) {
    // KAT: map the real enumerator by name. Do not cast the integer.
    models::qwen::KatSpecKind kat_spec = models::qwen::KatSpecKind::kOff;
    switch (speculative_config.backend) {
      case TextSpeculativeBackend::kDisabled:
        kat_spec = models::qwen::KatSpecKind::kOff;
        break;
      case TextSpeculativeBackend::kDFlash:
        kat_spec = models::qwen::KatSpecKind::kDFlash;
        break;
      case TextSpeculativeBackend::kDSpark:
        kat_spec = models::qwen::KatSpecKind::kDSpark;
        break;
      case TextSpeculativeBackend::kMtp:
        kat_spec = models::qwen::KatSpecKind::kMtp;
        break;
      default:
        SetError(error, "KAT qwen35moe refuses this speculative backend");
        return false;
    }
    bool dflash_markov_sidecar = false;
    if (kat_spec == models::qwen::KatSpecKind::kDFlash &&
        !speculative_config.draft_model_path.empty()) {
      std::string peek_error;
      auto peek = core::GgufReader::OpenFile(
          speculative_config.draft_model_path, &peek_error,
          core::GgufReader::FileRole::kSidecar);
      if (peek != nullptr) {
        dflash_markov_sidecar = models::qwen::DflashSidecarIsMarkovKind(
            peek->FindTensor("markov_w1.weight") != nullptr,
            peek->FindTensor("selector_predecessor.weight") != nullptr);
      }
    }
    const auto decision = models::qwen::ClassifyKatDispatch(
        superroc::core::ModelFamilyArch(
            superroc::core::ModelFamilyId::kQwen35Moe),
        kat_spec, speculative_config.draft_model_path.empty(),
        reader->HasVisionTensors(), dflash_markov_sidecar);
    if (decision == models::qwen::KatDispatch::kRefuseVision) {
      SetError(error, "KAT qwen35moe refuses a vision encoder");
      return false;
    }
    if (decision == models::qwen::KatDispatch::kRefuseDSpark) {
      SetError(error, "KAT qwen35moe refuses DSpark");
      return false;
    }
    if (decision == models::qwen::KatDispatch::kRefuseOther ||
        decision == models::qwen::KatDispatch::kNotKat) {
      SetError(error, "KAT qwen35moe refuses this speculative backend");
      return false;
    }
    // KAT S3: GPU expert decode is installed. Fall through into
    // QwenGpuModel::CreateFromGguf (same path as `superroc prompt`). MoE layers
    // have empty dense ffn projections; decode_step and prefill_chunk take
    // the expert path when is_moe, so the dense SwiGLU is not launched.
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  // Inkling 2 vision: the inkling2v tower opens from --mmproj. The
  // family table no longer refuses it (model_family.hpp); other families
  // still fall through to the Qwen tower or the refusal below.
  std::shared_ptr<models::inkling2::vision::Encoder> inkling_vision;
  // Muse-Glimmer vision: the clip projector sidecar, whose merger must be
  // the language hidden width (the sidecar's own checks refuse the rest).
  std::shared_ptr<models::glimmer::vision::Encoder> glimmer_vision;
  std::shared_ptr<models::minicpmo::Media> media;
  const auto load_arch =
      reader->GetMetadataString("general.architecture").value_or("");
  const bool load_inkling = superroc::core::IsModelFamily(
      load_arch, superroc::core::ModelFamilyId::kInkling2Loop);
  const bool load_glimmer = superroc::core::IsModelFamily(
      load_arch, superroc::core::ModelFamilyId::kMuseGlimmer);
  try {
    if (models::minicpmo::Recognizes(*reader)) {
      media =
          models::minicpmo::Media::Open(model_path, vision_option, voice_dir);
    } else if (load_glimmer && !vision_model_path.empty()) {
      const auto hidden = reader->GetMetadataUint64(std::string(load_arch) +
                                                    ".embedding_length");
      if (!hidden.has_value() || *hidden == 0) {
        throw std::invalid_argument(
            "muse-glimmer text file has no embedding width");
      }
      glimmer_vision = models::glimmer::vision::Encoder::Open(
          vision_model_path, static_cast<std::uint32_t>(*hidden));
    } else if (load_inkling && !vision_model_path.empty()) {
      std::string vision_error;
      inkling_vision = models::inkling2::vision::Encoder::Open(
          vision_model_path, &vision_error);
      if (inkling_vision == nullptr) {
        throw std::invalid_argument("inkling2 mmproj rejected: " +
                                    vision_error);
      }
    } else if (!vision_off &&
               reader->GetMetadataUint64("qwen35.embedding_length") == 5120) {
      vision = models::qwen::vision::Encoder::Open(model_path,
                                                   vision_model_path, 5120);
    } else if (const auto moe =
                   reader->GetMetadataUint64("qwen35moe.embedding_length");
               !vision_model_path.empty() && (moe == 2048 || moe == 3072)) {
      // Qwen3.5/3.6 MoE: same ViT; the merger is 2048 wide (35B-A3B) or 3072
      // wide (122B-A10B).
      vision = models::qwen::vision::Encoder::Open(
          model_path, vision_model_path, static_cast<std::uint32_t>(*moe));
    } else if (const auto dense =
                   reader->GetMetadataUint64("qwen35.embedding_length");
               !vision_model_path.empty() && dense == 4096) {
      // Qwen3.5 dense 9B (4096): same ViT, narrower merger. The smaller dense
      // sizes have a smaller ViT.
      vision = models::qwen::vision::Encoder::Open(
          model_path, vision_model_path, static_cast<std::uint32_t>(*dense));
    } else if (!vision_model_path.empty()) {
      throw std::invalid_argument(
          "image input supports Qwen3.8-27B, Flash-Next, Qwen3.5-9B and the "
          "Qwen3.5/3.6 MoE family");
    }
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  Logger::Info("loader",
               "event=load_phase phase=target_weights " + LoadMemoryStatus());
  auto model = hip::QwenGpuModel::CreateFromGguf(
      reader, &load_error, std::move(vision), std::move(glimmer_vision), 0,
      std::move(media));
  if (model == nullptr) {
    SetError(error, "Failed to create GPU model: " + load_error);
    return false;
  }
  if (model->GlimmerVisionEncoder() != nullptr &&
      !model->GetConfig().attention_only) {
    SetError(error, "muse-glimmer mmproj loaded for a non-glimmer model");
    return false;
  }
  // Inkling 2 vision: the tower width must match the text hidden size
  // (the e2e test checks the same); fail the load, not the first request.
  if (inkling_vision != nullptr && model->GetConfig().inkling2 &&
      inkling_vision->OutputWidth() !=
          static_cast<int>(model->GetConfig().hidden_size)) {
    SetError(error, "mmproj projector width does not match this model");
    return false;
  }
  if (inkling_vision != nullptr && !model->GetConfig().inkling2) {
    SetError(error, "inkling2 mmproj loaded for a non-inkling2 model");
    return false;
  }
  if (DiskCacheEnabled(resolved_disk_cache_config) &&
      resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Qwen", *reader,
          &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
    return false;
  }
  return load(std::move(model), error, native_context ? 0 : max_context,
              session_count, prefill_policy, scheduler_policy,
              speculative_config, std::move(resolved_disk_cache_config),
              ram_cache_config, std::move(inkling_vision));
#else
  (void)model_path;
  (void)max_context;
  (void)session_count;
  (void)prefill_policy;
  (void)scheduler_policy;
  (void)speculative_config;
  (void)disk_cache_config;
  (void)vision_model_path;
  (void)ram_cache_config;
  SetError(error, "HTTP inference requires the HIP backend");
  return false;
#endif
}

#if defined(ENGINE_ENABLE_HIP)
// Every serve load sizes the FP4 slot manager before its
// pool is built (Qwen: one set per session stream; Flash-Next: one shared
// executor stream; DeepSeek/Ling: no FP4 streams, the call only sizes the
// vectors). Configure() only pre-sizes and never fails, so a second
// backend (or a reload with another session count) grows the table instead
// of failing the load; every load-time attach still gets a warmed set.
bool ConfigureFp4SlotSets(std::size_t session_count, std::string* error) {
  (void)error;
  if (session_count < 1)
    session_count = 1;
  (void)superroc_fp4_slot_sets_configure(static_cast<int>(session_count));
  return true;
}

bool InferenceBackend::load(
    std::shared_ptr<const hip::QwenGpuModel> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::shared_ptr<models::inkling2::vision::Encoder> inkling_vision) {
  if (model == nullptr) {
    SetError(error, "Qwen GPU model must not be null");
    return false;
  }
  const bool native_context = max_context == 0;
  if (native_context)
    max_context = model->GetConfig().context_length;
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    SetError(error, "HTTP context exceeds the loaded Qwen model context");
    return false;
  }

  if (!ValidatePairedDraft(speculative_config, model->GetConfig().architecture,
                           error))
    return false;
  const TextSpeculativeConfig speculative_config_given = speculative_config;
  const bool ink_serial =
      model->GetConfig().inkling2 && InklingSerialLookup(speculative_config);
  const bool ink_dual =
      speculative_config.backend == TextSpeculativeBackend::kDFlash2DSpark;
  if (!ink_dual && speculative_config.dspark_threshold != 0) {
    SetError(error, "--dspark-threshold requires --speculative dflash2+dspark");
    return false;
  }
  if (ink_dual) {
    if (!model->GetConfig().inkling2) {
      SetError(error, "dflash2+dspark requires an Inkling 2 target");
      return false;
    }
    if (speculative_config.draft_model_path.empty() ||
        speculative_config.second_draft_model_path.empty() ||
        speculative_config.draft_model_path ==
            speculative_config.second_draft_model_path) {
      SetError(error, "dflash2+dspark requires two distinct sidecars");
      return false;
    }
    if (DiskCacheEnabled(disk_cache_config)) {
      if (!disk_cache_config.automatic) {
        SetError(error, "dflash2+dspark does not support --cache-disk");
        return false;
      }
      // The automatic tier is a default: this family has no disk tier, so
      // the server warns and stays in RAM instead of failing the load.
      Logger::Warn("cache",
                   "event=cache_disk_auto action=ram_only reason=no_disk_tier "
                   "family=" +
                       model->GetConfig().architecture);
      disk_cache_config = TextDiskCacheConfig{};
    }
  }

  // The kDSpark enumerator is the DeepSeek support model on every family
  // except inkling2_loop, whose own DSpark sidecar loads below.
  if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      !model->GetConfig().inkling2) {
    SetError(error, "DSpark HTTP decoding requires a DeepSeek model");
    return false;
  }
  if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      speculative_config.draft_model_path.empty()) {
    SetError(error, "Inkling DSpark HTTP decoding requires --dspark-model");
    return false;
  }
  // Set when the server, not the user, chose the drafter below. Such a drafter
  // gives way where the load would fail or lose context because of it.
  bool own_choice = false;
  // A mixture file that carries its own MTP block drafts with it when no
  // speculative option was given, if the whole block is stored in Q8_0;
  // with another block it needs --speculative mtp. --speculative off serves
  // without a drafter.
  if (!ink_serial && model->GetConfig().is_moe &&
      speculative_config.draft_model_path.empty() &&
      speculative_config.backend == TextSpeculativeBackend::kDisabled &&
      speculative_config.automatic && model->GetWeights().mtp.has_value() &&
      hip::MoeMtpDraftsByDefault(*model->GetWeights().mtp)) {
    own_choice = true;
    speculative_config.backend = TextSpeculativeBackend::kMtp;
    Logger::Info("loader",
                 "event=speculative_auto backend=mtp "
                 "reason=model_file_mtp_block draft_limit=" +
                     std::to_string(speculative_config.default_draft_tokens
                                        ? hip::MtpDraftTokensDefault(true)
                                        : speculative_config.max_draft_tokens));
  }
  // The same load without the drafter the server chose.
  auto load_without_drafter = [&, given = speculative_config_given,
                               disk = disk_cache_config](
                                  const std::string& reason) mutable {
    Logger::Warn("loader",
                 "event=speculative_auto_dropped backend=mtp detail=" + reason +
                     "; the model is served without its drafter "
                     "(--speculative mtp asks for it)");
    given.automatic = false;
    return load(model, error, native_context ? 0 : max_context, session_count,
                prefill_policy, scheduler_policy, given, std::move(disk),
                ram_cache_config, inkling_vision);
  };
  // KAT-MTP: a KAT qwen35moe carries its nextn block in the model file, so an
  // empty --mtp-model selects the embedded path instead of being refused.
  const bool embedded_mtp =
      speculative_config.backend == TextSpeculativeBackend::kMtp &&
      speculative_config.draft_model_path.empty() &&
      model->GetConfig().is_moe && model->GetWeights().mtp.has_value();
  // A dense file that carries its own MTP block is its own MTP file: it needs
  // no --mtp-model, and when no speculative option was given at all the
  // block is used. --speculative off keeps the model without a drafter.
  bool own_file_mtp = false;
  if (!ink_serial && !model->GetConfig().is_moe &&
      speculative_config.draft_model_path.empty() &&
      (speculative_config.backend == TextSpeculativeBackend::kMtp ||
       (speculative_config.backend == TextSpeculativeBackend::kDisabled &&
        speculative_config.automatic))) {
    std::string block_error;
    own_file_mtp = speculative::QwenMtpWeights::LoadFromGguf(
                       model->GetReader(), &block_error,
                       /*require_tied_embeddings=*/false)
                       .has_value();
    if (own_file_mtp &&
        speculative_config.backend == TextSpeculativeBackend::kDisabled) {
      own_choice = true;
      speculative_config.backend = TextSpeculativeBackend::kMtp;
      Logger::Info("loader",
                   "event=speculative_auto backend=mtp "
                   "reason=model_file_mtp_block draft_limit=" +
                       std::to_string(speculative_config.max_draft_tokens));
    }
  }
  if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
      speculative_config.draft_model_path.empty() && !embedded_mtp &&
      !own_file_mtp) {
    SetError(error, "Qwen MTP HTTP decoding requires --mtp-model");
    return false;
  }
  // The pair resolves its MTP source exactly like kMtp, but from the
  // second draft path.
  const bool pair_mode =
      speculative_config.backend == TextSpeculativeBackend::kDFlash2Mtp;
  const bool pair_embedded_mtp =
      pair_mode && speculative_config.second_draft_model_path.empty() &&
      model->GetConfig().is_moe && model->GetWeights().mtp.has_value();
  bool pair_own_file_mtp = false;
  if (pair_mode && !model->GetConfig().is_moe &&
      speculative_config.second_draft_model_path.empty()) {
    std::string block_error;
    pair_own_file_mtp = speculative::QwenMtpWeights::LoadFromGguf(
                            model->GetReader(), &block_error,
                            /*require_tied_embeddings=*/false)
                            .has_value();
  }
  if (pair_mode && speculative_config.second_draft_model_path.empty() &&
      !pair_embedded_mtp && !pair_own_file_mtp) {
    SetError(error, "Qwen dflash2+mtp HTTP decoding requires --mtp-model");
    return false;
  }
  if (pair_mode &&
      speculative_config.max_draft_tokens > hip::kQwenMaxDraftTokens) {
    SetError(error, "Qwen MTP drafts at most " +
                        std::to_string(hip::kQwenMaxDraftTokens) +
                        " tokens per step; lower --draft-tokens");
    return false;
  }
  if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
      speculative_config.default_draft_tokens) {
    speculative_config.max_draft_tokens =
        std::max(hip::MtpDraftTokensDefault(model->GetConfig().is_moe),
                 speculative_config.min_draft_tokens);
  }
  // Muse Glimmer 1.5's drafter works on blocks of 16 tokens. Where the drafter
  // or the target's weights do not allow that many, its session drafts fewer.
  if (speculative_config.backend == TextSpeculativeBackend::kDFlash &&
      speculative_config.default_draft_tokens &&
      model->GetConfig().attention_only)
    speculative_config.max_draft_tokens =
        speculative::DFlashLengthController::kMaxDraftTokens;
  // A longer draft would not fit one verification, and the request that first
  // drafted to the limit would fail instead of the load.
  if (own_choice &&
      speculative_config.max_draft_tokens > hip::kQwenMaxDraftTokens) {
    Logger::Warn("loader",
                 "event=draft_limit_reduced draft_limit=" +
                     std::to_string(hip::kQwenMaxDraftTokens) + " asked_for=" +
                     std::to_string(speculative_config.max_draft_tokens) +
                     " detail=the model's own drafter drafts at most this many "
                     "tokens per step");
    speculative_config.max_draft_tokens = hip::kQwenMaxDraftTokens;
    speculative_config.min_draft_tokens =
        std::min(speculative_config.min_draft_tokens, hip::kQwenMaxDraftTokens);
  }
  if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
      speculative_config.max_draft_tokens > hip::kQwenMaxDraftTokens) {
    SetError(error, "Qwen MTP drafts at most " +
                        std::to_string(hip::kQwenMaxDraftTokens) +
                        " tokens per step; lower --draft-tokens");
    return false;
  }
  const bool automatic_sessions = session_count == 0;
  if (automatic_sessions)
    session_count = 1;
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (!disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "Qwen persistent disk cache configuration is invalid");
    return false;
  }
  if (speculative_config.max_draft_tokens == 0 ||
      speculative_config.min_draft_tokens == 0 ||
      speculative_config.min_draft_tokens >
          speculative_config.max_draft_tokens) {
    SetError(error, "HTTP speculative draft limits are invalid");
    return false;
  }
  if ((speculative_config.backend == TextSpeculativeBackend::kDFlash ||
       pair_mode || ink_dual) &&
      speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DFlash2 requires --min-draft-tokens 1; bound blocks with "
             "--draft-tokens");
    return false;
  }

  try {
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model;
    std::shared_ptr<const hip::QwenMtpGpuModel> mtp_model;
    std::shared_ptr<const hip::InkDsparkGpuModel> ink_dspark_model;
    speculative::SpeculativeOptions speculative_options;
    if (speculative_config.default_prompt_lookup &&
        speculative_config.automatic &&
        speculative_config.backend == TextSpeculativeBackend::kDisabled &&
        speculative::CopiesAlone(model->GetConfig().architecture)) {
      Logger::Info("loader",
                   "event=prompt_lookup action=on reason=no_drafter "
                   "off=--no-prompt-lookup");
      speculative_config.prompt_lookup = true;
    }
    // A copy costs nothing until the text repeats, and the check pass is the
    // one a drafted block takes. The Inkling 2 pair keeps its own route.
    speculative_options.prompt_lookup =
        speculative_config.prompt_lookup ||
        (speculative_config.default_prompt_lookup && !ink_dual &&
         speculative_config.backend != TextSpeculativeBackend::kDisabled &&
         speculative::CopiesBesideDrafter(model->GetConfig().architecture));
    speculative_options.dspark_threshold = speculative_config.dspark_threshold;
    if (speculative_config.backend == TextSpeculativeBackend::kDFlash ||
        pair_mode || ink_dual) {
      if (speculative_config.draft_model_path.empty()) {
        SetError(error, "DFlash HTTP decoding requires --dflash-model");
        return false;
      }
      std::string dflash_error;
      auto dflash_reader_owner = core::GgufReader::OpenFile(
          speculative_config.draft_model_path, &dflash_error,
          core::GgufReader::FileRole::kSidecar);
      if (dflash_reader_owner == nullptr) {
        SetError(error, "Failed to open DFlash GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> dflash_reader(
          std::move(dflash_reader_owner));
      if (DiskCacheEnabled(disk_cache_config) &&
          disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "DFlash", *dflash_reader,
              &disk_cache_config.draft_model_artifact_fingerprint, error)) {
        return false;
      }
      if (DiskCacheEnabled(disk_cache_config) &&
          !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) {
        SetError(error,
                 "Qwen DFlash persistent disk cache configuration is "
                 "invalid");
        return false;
      }
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 LoadMemoryStatus());
      dflash_model = hip::QwenDFlashGpuModel::Create(std::move(dflash_reader),
                                                     model, &dflash_error);
      if (dflash_model == nullptr) {
        SetError(error, "Failed to create DFlash model: " + dflash_error);
        return false;
      }

      speculative_options.dflash_policy = speculative_config.dflash_policy;
      // SUPERROC_DRAFT_CONTEXT_LIMIT=N: no DFlash2 drafts from position N on
      // (the plain target step runs; the drafter keeps its context).
      if (const char* limit =
              ::superroc::core::GetEnv("SUPERROC_DRAFT_CONTEXT_LIMIT")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(limit, &end, 10);
        if (end != limit && *end == '\0' &&
            parsed <= std::numeric_limits<std::uint32_t>::max()) {
          speculative_options.draft_context_limit =
              static_cast<std::uint32_t>(parsed);
        }
      }
      speculative_options.max_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification = true;
      speculative_options.retain_frontier_logits = true;
      speculative_options.enable_adaptive_draft_length = false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kDSpark ||
        ink_dual) {
      std::string ink_error;
      const auto& ink_path = ink_dual
                                 ? speculative_config.second_draft_model_path
                                 : speculative_config.draft_model_path;
      auto ink_reader_owner = core::GgufReader::OpenFile(
          ink_path, &ink_error, core::GgufReader::FileRole::kSidecar);
      if (ink_reader_owner == nullptr) {
        SetError(error, "Failed to open Ink DSpark GGUF: " + ink_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> ink_reader(
          std::move(ink_reader_owner));
      if (DiskCacheEnabled(disk_cache_config) &&
          disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "InkDSpark", *ink_reader,
              &disk_cache_config.draft_model_artifact_fingerprint, error)) {
        return false;
      }
      if (DiskCacheEnabled(disk_cache_config) &&
          !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) {
        SetError(error,
                 "Ink DSpark persistent disk cache configuration is "
                 "invalid");
        return false;
      }
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 LoadMemoryStatus());
      ink_dspark_model = hip::InkDsparkGpuModel::Create(std::move(ink_reader),
                                                        model, &ink_error);
      if (ink_dspark_model == nullptr) {
        SetError(error, "Failed to create Ink DSpark model: " + ink_error);
        return false;
      }

      speculative_options.max_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification = true;
      speculative_options.retain_frontier_logits = true;
      // The DSpark block drafts a fixed width (the measured block), like
      // DFlash2; the verifier length stays pinned at --draft-tokens.
      speculative_options.enable_adaptive_draft_length = false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kMtp ||
        pair_mode) {
      std::string mtp_error;
      const bool use_embedded_mtp =
          pair_mode ? pair_embedded_mtp : embedded_mtp;
      const bool use_own_file_mtp =
          pair_mode ? pair_own_file_mtp : own_file_mtp;
      const std::string& mtp_model_path =
          pair_mode ? speculative_config.second_draft_model_path
                    : speculative_config.draft_model_path;
      std::string* mtp_fingerprint =
          pair_mode ? &disk_cache_config.second_draft_model_artifact_fingerprint
                    : &disk_cache_config.draft_model_artifact_fingerprint;
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 LoadMemoryStatus());
      if (use_embedded_mtp) {
        // KAT-MTP: alias the target's own nextn block. No sidecar reader.
        mtp_model = hip::QwenMtpGpuModel::CreateFromEmbedded(model, &mtp_error);
        if (DiskCacheEnabled(disk_cache_config) && mtp_fingerprint->empty()) {
          *mtp_fingerprint = disk_cache_config.model_artifact_fingerprint;
        }
      } else if (use_own_file_mtp) {
        // The block inside the model file, bound through the model's reader.
        mtp_model = hip::QwenMtpGpuModel::Create(model->ShareReader(), model,
                                                 &mtp_error);
        if (DiskCacheEnabled(disk_cache_config) && mtp_fingerprint->empty()) {
          *mtp_fingerprint = disk_cache_config.model_artifact_fingerprint;
        }
      } else {
        auto mtp_reader_owner = core::GgufReader::OpenFile(
            mtp_model_path, &mtp_error, core::GgufReader::FileRole::kSidecar);
        if (mtp_reader_owner == nullptr) {
          SetError(error, "Failed to open MTP GGUF: " + mtp_error);
          return false;
        }
        std::shared_ptr<const core::GgufReader> mtp_reader(
            std::move(mtp_reader_owner));
        if (DiskCacheEnabled(disk_cache_config) && mtp_fingerprint->empty() &&
            !FingerprintArtifact("MTP", *mtp_reader, mtp_fingerprint, error)) {
          return false;
        }
        // A MoE target binds the sidecar's own nextn block; a dense target
        // keeps the standalone-sidecar pack.
        mtp_model = model->GetConfig().is_moe
                        ? hip::QwenMtpGpuModel::CreateFromMoeSidecar(
                              std::move(mtp_reader), model, &mtp_error)
                        : hip::QwenMtpGpuModel::Create(std::move(mtp_reader),
                                                       model, &mtp_error);
      }
      if (mtp_model == nullptr) {
        if (own_choice)
          return load_without_drafter("the block cannot draft: " + mtp_error);
        SetError(error, "Failed to create Qwen MTP model: " + mtp_error);
        return false;
      }

      speculative_options.max_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification = true;
      speculative_options.retain_frontier_logits = true;
      // MTP drafts a chain, so the adaptive length controller is meaningful
      // here (this is what superroc prompt already selects for --speculative
      // mtp). DFlash2 diffuses a fixed block, so it pins the length instead.
      speculative_options.enable_adaptive_draft_length = true;
    }
    if (speculative_config.prompt_lookup &&
        speculative_config.backend == TextSpeculativeBackend::kDisabled) {
      speculative_options.max_draft_tokens = 1;
      speculative_options.min_draft_tokens = 1;
      speculative_options.initial_draft_tokens = 1;
      speculative_options.use_batched_verification = !ink_serial;
      speculative_options.strict_greedy_lookup = ink_serial;
      if (ink_serial)
        Logger::Info("loader",
                     "SUPERROC_INK_LOOKUP_SERIAL 1 "
                     "backend=lookup verification=serial");
      speculative_options.retain_frontier_logits = true;
      speculative_options.enable_adaptive_draft_length = false;
    }
    if (pair_mode) {
      // The pair pins the verifier length like DFlash2 (its block
      // drafter diffuses a fixed width; the adaptive controller would
      // shrink its proposals). The MTP child keeps its own cap instead:
      // the default for its kind when --draft-tokens was not given.
      speculative_options.enable_adaptive_draft_length = false;
      speculative_options.second_max_draft_tokens =
          speculative_config.max_draft_tokens;
      if (speculative_config.default_draft_tokens) {
        speculative_options.second_max_draft_tokens =
            std::max(hip::MtpDraftTokensDefault(model->GetConfig().is_moe),
                     speculative_config.min_draft_tokens);
      }
    }
    if (ink_dual) {
      Logger::Info("loader",
                   "event=inkling_drafters_loaded "
                   "short=dflash2 long=dspark threshold=" +
                       std::to_string(speculative_config.dspark_threshold));
    }
    // --draft-max-context applies to every drafter alike: past the bound the
    // session verifies plain single tokens.
    speculative_options.draft_max_context =
        speculative_config.draft_max_context;

    PrepareVision(model->VisionEncoder());
    PrepareVision(model->GlimmerVisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    new_state->speculative_status =
        ink_serial
            ? "lookup serial greedy"
            : SpeculativeStatus(speculative_config, model->GetConfig().is_moe);
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled)
      new_state->speculative_draft_limit = speculative_config.max_draft_tokens;
    const auto& encoders = model->MediaEncoders();
    new_state->media = encoders;
    if (encoders && !encoders->Voices().empty())
      new_state->bank = std::make_shared<models::minicpmo::VoiceBank>();
    new_state->joins_chat_parts = encoders != nullptr;
    new_state->supports_audio_input = encoders && encoders->HasAudio();
    new_state->supports_images = (encoders && encoders->HasVision()) ||
                                 model->VisionEncoder() != nullptr ||
                                 model->GlimmerVisionEncoder() != nullptr ||
                                 inkling_vision != nullptr;
    if (model->GetConfig().inkling2)
      new_state->long_warmup = {2048};
    // The DFlash2 drafter reads a prompt with library kernels that take 0.17 s
    // to load, which the first long prompt would wait for.
    else if (speculative_config.backend == TextSpeculativeBackend::kDFlash)
      new_state->long_warmup = {700};
    const auto make_runner = [&](std::uint32_t context,
                                 std::uint32_t prompt_batch) {
      return std::make_shared<QwenTextRunner>(
          model, context, dflash_model, mtp_model, speculative_options,
          disk_cache_config.model_artifact_fingerprint,
          disk_cache_config.draft_model_artifact_fingerprint, inkling_vision,
          ink_dspark_model, pair_mode,
          disk_cache_config.second_draft_model_artifact_fingerprint,
          prompt_batch);
    };
    const auto prompt_batch = PromptBatchFromEnvironment();
    auto runner = make_runner(max_context, prompt_batch);
    // Without --context a session gets the model's whole context, which a card
    // with little free memory cannot hold: read prompts in smaller passes, then
    // serve what fits instead of failing.
    const auto [fitting, fitting_batch] =
        runner->FittingSession(session_count, native_context);
    if (own_choice && fitting < max_context) {
      // The whole context comes before a drafter nobody asked for.
      const auto plain = std::make_shared<QwenTextRunner>(
          model, max_context, nullptr, nullptr,
          speculative::SpeculativeOptions{},
          disk_cache_config.model_artifact_fingerprint, std::string(),
          inkling_vision, nullptr, false, std::string(), prompt_batch);
      const auto without =
          plain
              ->FittingSession(session_count, native_context,
                               mtp_model->GetPackedWeightBytes())
              .context;
      if (without >= max_context || (fitting == 0 && without != 0)) {
        runner.reset();
        mtp_model.reset();
        return load_without_drafter(
            "with it a context of " + std::to_string(max_context) +
            " tokens does not fit into the GPU memory, without it " +
            (without >= max_context ? std::string("it does")
                                    : std::to_string(without) + " tokens fit"));
      }
    }
    if (fitting != 0 && fitting_batch != prompt_batch) {
      Logger::Info("loader", "event=prompt_pass_reduced tokens_per_pass=" +
                                 std::to_string(fitting_batch) +
                                 " default=" + std::to_string(prompt_batch) +
                                 " detail=long prompts are read in smaller "
                                 "steps to leave GPU memory for the context");
      runner = make_runner(max_context, fitting_batch);
    }
    if (fitting < max_context) {
      const auto memory = SessionGpuMemory().value_or(GpuMemory{});
      const auto share =
          memory.Limited()
              ? "SUPERROC_SESSION_MEMORY_MIB allows " +
                    std::to_string(memory.limit_bytes >> 20) + " MiB"
              : MemoryShare(memory.free_bytes, memory.total_bytes);
      const std::string advice = memory.Limited()
                                     ? "raise it"
                                     : "close other programs that use the GPU";
      const auto wanted =
          std::to_string(max_context) + " tokens" +
          (session_count == 1
               ? std::string()
               : " x " + std::to_string(session_count) + " sessions");
      if (fitting == 0 || !native_context) {
        SetError(error,
                 "not enough GPU memory for a context of " + wanted + ": " +
                     share + ". " +
                     (fitting == 0 ? "Not even 2048 tokens fit; " + advice
                                   : "--context " + std::to_string(fitting) +
                                         " fits; " + advice + " for more"));
        return false;
      }
      Logger::Warn(
          "loader",
          "event=context_reduced context_tokens=" + std::to_string(fitting) +
              " model_context_tokens=" + std::to_string(max_context) +
              " sessions=" + std::to_string(session_count) +
              " detail=a context of " + wanted +
              " does not fit into the GPU memory (" + share + "); " + advice +
              " for more, or set --context");
      max_context = fitting;
      runner = make_runner(max_context, fitting_batch);
    }
    if (automatic_sessions)
      session_count = runner->AutomaticSessionCount();
    runner->SetSessionCount(session_count);
    runner->ReserveSharedMemory();
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + LoadMemoryStatus());
    if (!ConfigureFp4SlotSets(session_count, error)) {
      return false;
    }
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::deepseek_v4_flash::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "DeepSeek model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  const bool use_dspark =
      speculative_config.backend == TextSpeculativeBackend::kDSpark;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      (!use_dspark || !model->HasDspark())) {
    SetError(error, "DeepSeek DSpark requires a loaded support model");
    return false;
  }
  if (session_count == 0)
    session_count = 1;
  if (max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded DeepSeek model context");
    return false;
  }
  if (use_dspark && (speculative_config.max_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens >
                         speculative_config.max_draft_tokens)) {
    SetError(error, "DeepSeek DSpark draft limits are invalid");
    return false;
  }
  if (use_dspark && speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DSpark uses model-owned adaptive drafting; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (use_dspark &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "DeepSeek persistent disk cache configuration is invalid");
    return false;
  }

  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    auto runner = std::make_shared<DeepSeekTextRunner>(
        std::move(model), max_context, use_dspark,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    if (!ConfigureFp4SlotSets(session_count, error)) {
      return false;
    }
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::qwen38_flash_next::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Qwen3.8-Flash-Next model must not be null");
    return false;
  }
  const bool automatic = max_context == 0;
  if (automatic)
    max_context = model->MaxContext();

  const bool automatic_sessions = session_count == 0;
  if (automatic_sessions)
    session_count = 1;
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(
        error,
        "HTTP context exceeds the loaded Qwen3.8-Flash-Next model context");
    return false;
  }
  const bool qwen4_pair_runner =
      speculative_config.backend == TextSpeculativeBackend::kDFlash2Mtp;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ((speculative_config.backend != TextSpeculativeBackend::kMtp &&
        !qwen4_pair_runner) ||
       !model->HasMtp())) {
    SetError(error,
             "Flash-Next MTP requires a model loaded with its draft sidecar");
    return false;
  }
  if ((speculative_config.backend == TextSpeculativeBackend::kMtp ||
       qwen4_pair_runner) &&
      (speculative_config.max_draft_tokens == 0 ||
       speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Qwen3.8-Flash-Next MTP drafts a fixed chain; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       ((speculative_config.backend == TextSpeculativeBackend::kMtp ||
         qwen4_pair_runner) &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Qwen3.8-Flash-Next persistent disk cache configuration is "
             "invalid");
    return false;
  }
  try {
    PrepareVision(model->VisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->VisionEncoder() != nullptr;
    // The drafter reads a prompt with library kernels that take 0.15 s to load,
    // which the first reply would wait for.
    new_state->long_warmup = {700};
    std::uint32_t serving_context = max_context;
    if (automatic) {
      if (const auto memory = SessionGpuMemory()) {
        // The sizes are the resident-table decision's (PlaceNgramTable plans
        // one speculative session of the whole context), so that decision
        // stands when the native context fits.
        const std::uint32_t fitting = FitAutomaticContext(
            max_context, session_count, memory->free_bytes, memory->limit_bytes,
            !hip::RequiresLocalVram(), model->DeferredScratchBytes(),
            [&](std::uint32_t context) {
              return model->SessionBytes(core::SessionMode::kSpeculative,
                                         context);
            },
            automatic);
        if (!ApplyFittingContext(error, serving_context, fitting,
                                 session_count))
          return false;
      }
    }
    if (automatic_sessions) {
      if (const auto memory = SessionGpuMemory())
        session_count = AutomaticSessions(
            serving_context, memory->free_bytes, memory->limit_bytes,
            !hip::RequiresLocalVram(), model->DeferredScratchBytes(),
            [&](std::uint32_t context) {
              return model->SessionBytes(core::SessionMode::kSpeculative,
                                         context);
            });
    }
    auto runner = std::make_shared<QwenFlashNextTextRunner>(
        std::move(model), serving_context,
        speculative_config.backend == TextSpeculativeBackend::kMtp ||
            qwen4_pair_runner,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = serving_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    if (!ConfigureFp4SlotSets(session_count, error)) {
      return false;
    }
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::raon1::Model> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::string* error, std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Raon-1 mini model must not be null");
    return false;
  }
  if (tokenizer == nullptr) {
    SetError(error, "Raon-1 mini tokenizer must not be null");
    return false;
  }
  if (session_count == 0)
    session_count = 1;
  if (max_context == 0) {
    max_context = model->MaxContext();
  }
  if (max_context < 2 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Raon-1 mini context");
    return false;
  }
  // The raon1 engine has no speculative target wired into serve yet, so any
  // drafting backend is refused rather than silently ignored.
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error, "raon1 has no speculative decoding yet");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    const bool disk = DiskCacheEnabled(disk_cache_config);
    auto runner = std::make_shared<Raon1TextRunner>(
        std::move(model), std::move(tokenizer), max_context,
        disk ? disk_cache_config.model_artifact_fingerprint : std::string{});
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::hy4_flash::Hy4FlashModel> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::string model_name, std::string* error, std::uint32_t max_context,
    std::size_t session_count, TextPrefillPolicy prefill_policy,
    TextSchedulerPolicy scheduler_policy,
    const TextSpeculativeConfig& speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::shared_ptr<models::hy4_flash::Hy4Drafter> drafter) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "hy_v4_flash model and tokenizer must not be null");
    return false;
  }
  // The weights fill most of a 128 GB computer. Without a number of its own the
  // server keeps one conversation, and one of at most 131,072 tokens.
  if (session_count == 0)
    session_count = 1;
  if (max_context == 0)
    max_context = std::min<std::uint32_t>(model->MaxContext(), 131072);
  if (max_context < 2 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded hy_v4_flash context");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    // A reply copies from its conversation where it repeats it, unless
    // --no-prompt-lookup was given: a step without a copy costs nothing extra.
    const bool copies = speculative_config.prompt_lookup ||
                        speculative_config.default_prompt_lookup;
    auto runner = std::make_shared<Hy4TextRunner>(
        std::move(model), std::move(tokenizer), std::move(model_name),
        max_context, copies, drafter, speculative_config.max_draft_tokens,
        speculative_config.draft_gate.value_or(0.45F));
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    new_state->speculative_status =
        SpeculativeStatus(speculative_config, /*moe_block=*/true);
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled)
      new_state->speculative_draft_limit = speculative_config.max_draft_tokens;
    // The expert kernels keep a work area for every conversation.
    if (!ConfigureFp4SlotSets(session_count, error)) {
      return false;
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count,
        RunnerDiskCache(std::move(disk_cache_config)), ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::nemochonk::Model> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::string* error, std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "nemochonk model must not be null");
    return false;
  }
  if (tokenizer == nullptr) {
    SetError(error, "nemochonk tokenizer must not be null");
    return false;
  }
  const bool automatic_sessions = session_count == 0;
  if (automatic_sessions)
    session_count = 1;
  const bool automatic = max_context == 0;
  if (automatic) {
    max_context = model->MaxContext();
  }
  if (max_context < 2 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded nemochonk context");
    return false;
  }
  if (!ValidNemoDraft(speculative_config, error))
    return false;
  const auto requested_depth =
      speculative_config.backend == TextSpeculativeBackend::kMtp
          ? (speculative_config.default_draft_tokens
                 ? 2u
                 : speculative_config.max_draft_tokens)
          : 0u;
  // A file without a trailing prediction block has drafting off: the loader
  // already logged the one line, so clamp silently here.
  const auto depth =
      model->config().nextn_predict_layers == 0 ? 0u : requested_depth;
  try {
    auto new_state = std::make_shared<Impl::State>();
    const bool disk = DiskCacheEnabled(disk_cache_config);
    std::uint32_t serving_context = max_context;
    if (automatic) {
      if (const auto memory = SessionGpuMemory()) {
        // The forward scratch grows with the first long prompt, after this fit.
        const std::uint32_t fitting = FitAutomaticContext(
            max_context, session_count, memory->free_bytes, memory->limit_bytes,
            !hip::RequiresLocalVram(), kPromptPassBytes,
            [&](std::uint32_t context) {
              return model->StateBytesForContext(context);
            },
            automatic);
        if (!ApplyFittingContext(error, serving_context, fitting,
                                 session_count))
          return false;
      }
    }
    if (automatic_sessions) {
      if (const auto memory = SessionGpuMemory())
        session_count =
            AutomaticSessions(serving_context, memory->free_bytes,
                              memory->limit_bytes, !hip::RequiresLocalVram(),
                              kPromptPassBytes, [&](std::uint32_t context) {
                                return model->StateBytesForContext(context);
                              });
    }
    auto runner = std::make_shared<NemochonkTextRunner>(
        std::move(model), std::move(tokenizer), serving_context,
        disk ? disk_cache_config.model_artifact_fingerprint : std::string{},
        depth, speculative_config.draft_max_context,
        speculative_config.prompt_lookup ||
            (speculative_config.default_prompt_lookup &&
             speculative::CopiesBesideDrafter(
                 superroc::core::ModelFamilyId::kNemoChonk)));
    new_state->supports_images = runner->model().vision() != nullptr;
    if (depth) {
      new_state->speculative_status =
          "mtp depth=" + std::to_string(depth) + " sampled_requests=plain";
    }
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = serving_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(std::shared_ptr<Gemma4TextRunner> runner,
                            std::string* error, std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            TextSpeculativeConfig speculative_config,
                            TextDiskCacheConfig disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config) {
  if (runner == nullptr) {
    SetError(error, "Gemma 4 runner must not be null");
    return false;
  }
  if (session_count == 0)
    session_count = 1;
  // The engine owns the single session state; the load path that builds the
  // runner already refuses a larger pool.
  if (session_count != 1) {
    SetError(error,
             "gemma4 serves one session (its engine owns the single session "
             "state); use --sessions 1");
    return false;
  }
  if (max_context == 0) {
    max_context = runner->engine().config().context_length;
  }
  if (max_context < 2 ||
      max_context > runner->engine().config().context_length) {
    SetError(error, "HTTP context exceeds the loaded Gemma 4 context");
    return false;
  }
  // Drafting is wired for MTP and DFlash2 (the runner's drafted decode
  // cycle); the path loader already refused every other backend for this
  // family.
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      speculative_config.backend != TextSpeculativeBackend::kMtp &&
      speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(error,
             "gemma4 supports only --speculative mtp (--mtp-model) or "
             "--speculative dflash2 (--dflash-model)");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (speculative_config.backend == TextSpeculativeBackend::kMtp &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "gemma4 persistent disk cache configuration is invalid");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    if (speculative_config.backend == TextSpeculativeBackend::kMtp ||
        speculative_config.backend == TextSpeculativeBackend::kDFlash) {
      new_state->speculative_status =
          SpeculativeStatus(speculative_config, runner->RoutesExperts());
      new_state->speculative_draft_limit = speculative_config.max_draft_tokens;
    }
    // The disk tier rides the runner's persistence descriptor (set from the
    // artifact fingerprints the path loader resolved): the pool refuses to
    // build a disk store without one.
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::ling3::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::shared_ptr<models::ling3::vision::VisionTower> vision_tower) {
  if (model == nullptr) {
    SetError(error, "Ling-3.0-flash model must not be null");
    return false;
  }
  if (session_count == 0)
    session_count = 1;
  if (max_context == 0) {
    max_context = model->MaxContext();
  }
  if (max_context < 2 || max_context > model->MaxContext()) {
    SetError(error,
             "HTTP context exceeds the loaded Ling-3.0-flash model context");
    return false;
  }
  // Ling drafts inside its engine (LING3_MTP; `--speculative mtp` sets it
  // in the path loader, which then passes the backends off). A server-side
  // draft backend asked for here is refused rather than silently ignored.
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error,
             "Ling 3 drafts inside its engine with the file's own MTP block; "
             "the server-side draft backends are not used for it");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Ling-3.0-flash persistent disk cache configuration is invalid");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) && vision_tower != nullptr &&
      !IsSha256Hex(disk_cache_config.vision_artifact_fingerprint)) {
    SetError(error,
             "Ling-3.0-flash persistent disk cache needs the mmproj "
             "fingerprint");
    return false;
  }
  // With drafting on, prefix reuse needs SUPERROC_LING3_MTP_CACHE=1 (the
  // recipe sets it); without it no prompt is ever restored, from RAM or disk.
  if (DiskCacheEnabled(disk_cache_config) &&
      models::ling3::mtp::SpeculativeEnabled() &&
      !models::ling3::mtp::MtpCacheEnabled()) {
    Logger::Warn(
        "cache",
        "event=disk_cache_inactive reason=ling3_mtp_without_mtp_cache");
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.supplied = {};
    // The Ling installer loads the tower but this flag is what the chat parser
    // consults before it accepts image parts; without it an image request is
    // refused as invalid_messages before the runner ever sees the tower.
    new_state->supports_images = vision_tower != nullptr;
    const bool disk = DiskCacheEnabled(disk_cache_config);
    auto runner = std::make_shared<Ling3TextRunner>(
        std::move(model), max_context,
        disk ? disk_cache_config.model_artifact_fingerprint : std::string{},
        std::move(vision_tower),
        disk ? disk_cache_config.vision_artifact_fingerprint : std::string{});
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_disk_cache = RunnerDiskCache(std::move(disk_cache_config));
    if (!ConfigureFp4SlotSets(session_count, error)) {
      return false;
    }
    new_state->sessions = session_count;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    LogFp4SlotRefusals("load_end");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

#else  // !defined(ENGINE_ENABLE_HIP)

/// CPU builds have no `Impl::State`, `state` or `state_mutex` -- the whole
/// scheduler state is HIP-only -- so the Ling installer cannot exist there.
/// The DECLARATION and the `bailingmoe3` call site are both unconditional, so
/// without this stub such a build failed to LINK with an undefined reference to
/// this function. Refusing with the real reason is the same contract every
/// other CPU-only path in this file already has.
bool InferenceBackend::load(
    std::shared_ptr<models::ling3::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::shared_ptr<models::ling3::vision::VisionTower> vision_tower) {
  (void)model;
  (void)vision_tower;
  (void)max_context;
  (void)session_count;
  (void)prefill_policy;
  (void)scheduler_policy;
  (void)speculative_config;
  (void)disk_cache_config;
  (void)ram_cache_config;
  SetError(
      error,
      "Ling-3.0-flash (bailingmoe3) needs the HIP backend; this superroc was "
      "built with ENGINE_ENABLE_HIP=OFF. Use superroc_ling3_ref for the CPU "
      "oracle, or rebuild with -DENGINE_ENABLE_HIP=ON.");
  return false;
}

#endif  // ENGINE_ENABLE_HIP

std::shared_ptr<ScoredTexts> InferenceBackend::scored_texts() const {
#if defined(ENGINE_ENABLE_HIP)
  if (const auto state = impl_->Snapshot())
    return state->scores;
#endif
  return TextGenerationBackend::scored_texts();
}

std::string InferenceBackend::model_id() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
#else
  return "unknown";
#endif
}

bool InferenceBackend::ready() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->Snapshot() != nullptr;
#else
  return false;
#endif
}

bool InferenceBackend::device_lost() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->device_lost();
#else
  return false;
#endif
}

bool InferenceBackend::supports_images() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_images;
#else
  return false;
#endif
}

void InferenceBackend::preload_voices() {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (!state || !state->bank || !state->media || state->bank->loading.valid())
    return;
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return;
  try {
    state->bank->loading = std::async(
        std::launch::async,
        [device, media = state->media,
         warmup = state->bank->warmup]() -> models::minicpmo::VoiceAssets {
          constexpr std::size_t reserve = std::size_t{6} << 30;
          try {
            if (hipSetDevice(device) != hipSuccess)
              return {};
            const auto before = SessionGpuMemory();
            if (!before || before->UsableBytes() < reserve ||
                before->UsableBytes() - reserve < media->VoiceBytes()) {
              Logger::Info("speech",
                           "event=voice_preload_skipped reason=memory");
              return {};
            }
            auto ready = models::minicpmo::VoiceBank::Load(
                media->VoiceDirectory(), media->Voices());
            long long warm_ms = 0;
            warmup->IfIdle([&] {
              const auto begin = Clock::now();
              ready.Warm();
              warm_ms = models::minicpmo::VoiceTiming::Ms(Clock::now() - begin);
            });
            const auto after = SessionGpuMemory();
            if (!after || after->UsableBytes() < reserve) {
              Logger::Info("speech",
                           "event=voice_preload_skipped reason=memory");
              return {};
            }
            Logger::Info("speech", "event=voice_preloaded free_bytes=" +
                                       std::to_string(after->free_bytes) +
                                       " warm_ms=" + std::to_string(warm_ms));
            return ready;
          } catch (const std::exception& error) {
            Logger::Warn("speech", "event=voice_preload_failed error=" +
                                       std::string(error.what()));
            return {};
          }
        });
  } catch (const std::exception& error) {
    Logger::Warn("speech", "event=voice_preload_failed error=" +
                               std::string(error.what()));
  }
#endif
}

std::vector<std::string> InferenceBackend::voices() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state && state->media)
    return state->media->Voices();
#endif
  return {};
}

bool InferenceBackend::supports_audio_input() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_audio_input;
#else
  return false;
#endif
}

bool InferenceBackend::joins_chat_parts() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->joins_chat_parts;
#else
  return false;
#endif
}

std::size_t InferenceBackend::session_count() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sessions : 0;
#else
  return 0;
#endif
}

std::uint32_t InferenceBackend::max_context() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
#else
  return 0;
#endif
}

std::string InferenceBackend::speculative_status() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->speculative_status : std::string{};
#else
  return {};
#endif
}

std::uint32_t InferenceBackend::speculative_draft_limit() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->speculative_draft_limit : 0;
#else
  return 0;
#endif
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->scheduler->SessionStates()
                          : std::vector<SessionState>{};
#else
  return {};
#endif
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {};
  auto defaults = state->sampling_defaults;
  defaults.model = state->scheduler->runner().Maker();
  return defaults;
#else
  return {};
#endif
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {};
  auto defaults = state->reasoning_defaults;
  defaults.maker = &MakerProfileOf(state->scheduler->runner().Maker());
  TakeStartLevel(&defaults);
  return defaults;
#else
  return {};
#endif
}

bool InferenceBackend::format_starts_reply(const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr &&
         state->scheduler->runner().FormatStartsReply(request);
#else
  (void)request;
  return false;
#endif
}

std::optional<std::string> InferenceBackend::response_format_refusal(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  if (const auto state = impl_->Snapshot(); state != nullptr) {
    auto sampling = sampling::SamplingConfig{};
    try {
      static_cast<void>(
          ConstrainChatRequest(request, state->scheduler->runner(), &sampling));
    } catch (const std::exception& error) {
      return error.what();
    }
  }
#else
  (void)request;
#endif
  return std::nullopt;
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? OutputStateFor(state->scheduler->runner(), request)
                          : InitialOutputState::kAuto;
#else
  (void)request;
  return InitialOutputState::kAuto;
#endif
}

bool InferenceBackend::muse_channel_parse() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->runner().MuseChannelParse();
#else
  return false;
#endif
}

bool InferenceBackend::lfm2_pythonic_tools() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->runner().Lfm2PythonicTools();
#else
  return false;
#endif
}

// Inkling 2: no runner serves inkling2_loop yet (the family refusal stays),
// so this is false until the Inkling runner overrides InklingBlockParse.
bool InferenceBackend::inkling_block_parse() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->runner().InklingBlockParse();
#else
  return false;
#endif
}

// Gemma 4: the runner overrides Gemma4ChannelParse when a gemma4 model is
// loaded.
bool InferenceBackend::gemma4_channel_parse() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->runner().Gemma4ChannelParse();
#else
  return false;
#endif
}

// NemoChonk: the runner is the only serve runner that wraps the family's
// device engine.
bool InferenceBackend::nemochonk_parse() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && dynamic_cast<const NemochonkTextRunner*>(
                                 &state->scheduler->runner()) != nullptr;
#else
  return false;
#endif
}

// Ling3
bool InferenceBackend::unconstrained_native_tools() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr &&
         state->scheduler->runner().UnconstrainedNativeTools();
#else
  return false;
#endif
}

std::string InferenceBackend::model_path() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
#else
  return {};
#endif
}

std::string InferenceBackend::build_info() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
#else
  return {};
#endif
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->state = std::move(updated);
#else
  (void)model_path;
  (void)build_info;
#endif
}

void InferenceBackend::set_model_id(const std::string& model_id) {
#if defined(ENGINE_ENABLE_HIP)
  if (model_id.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = model_id;
  impl_->state = std::move(updated);
#else
  (void)model_id;
#endif
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
#if defined(ENGINE_ENABLE_HIP)
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  updated->sampling_defaults.file = impl_->file_sampling;
  impl_->state = std::move(updated);
#else
  (void)max_tokens;
  (void)sampling_config;
  (void)supplied;
#endif
}

void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->state = std::move(updated);
#else
  (void)reasoning;
#endif
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  // Raw prompt, no chat template: the GGUF BOS the model asks for belongs
  // here, and usage.prompt_tokens counts it.
  CheckLogitBias(state->scheduler->runner(), sampling_config);
  auto prompt_tokens = state->scheduler->runner().TokenizeRawPrompt(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, 0, stop_sequences);
#else
  (void)cache_prompt;
  (void)client_id;
  (void)stop_sequences;
  (void)prompt;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  const auto initial =
      OutputStateFor(state->scheduler->runner(), effective_request);
  auto text_prefix = WriteOpeningWords(
      state->scheduler->runner(), effective_request, initial, &prompt->tokens);
  auto opening = effective_sampling.constraint
                     ? std::string()
                     : WriteSettledOpening(state->scheduler->runner(),
                                           effective_request, &prompt->tokens);
  ArmReasoningControls(state->scheduler->runner(), effective_request, initial,
                       prompt->tokens, &effective_sampling);
  auto thought_controls = ThoughtLog::Enabled()
                              ? ThoughtControls(effective_request.reasoning,
                                                effective_sampling, text_prefix)
                              : json::Value();
  if (text_prefix.empty())
    text_prefix = std::move(opening);
  if (text_prefix.empty())
    text_prefix = GlimmerReplyPrefix(state->scheduler->runner(),
                                     effective_request, initial);
  if (text_prefix.empty())
    text_prefix = WriteForcedCall(state->scheduler->runner(), effective_request,
                                  initial, &prompt->tokens);
  auto spans =
      ReplySpansFor(state->scheduler->runner(), effective_request, initial);
  spans.quotes = effective_sampling.thought_tags;
  return impl_->GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      prompt->cache_prefix_tokens, request.stop_sequences, std::move(spans),
      std::move(text_prefix), std::move(thought_controls));
#else
  (void)request;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt) {
#if defined(ENGINE_ENABLE_HIP)
  // Raw prompt, no chat template: the GGUF BOS the model asks for belongs
  // here, and usage.prompt_tokens counts it.
  if (const auto state = impl_->Snapshot(); state != nullptr)
    return start_tokens(state->scheduler->runner().TokenizeRawPrompt(prompt),
                        max_tokens, sampling_config, is_cancelled,
                        stream_output, ignore_eos, client_id, stop_sequences,
                        return_progress, cache_prompt);
#endif
  return TextGenerationBackend::start_complete(
      prompt, max_tokens, sampling_config, is_cancelled, stream_output,
      ignore_eos, client_id, stop_sequences, return_progress, cache_prompt);
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_tokens(std::vector<std::uint32_t> prompt,
                               std::size_t max_tokens,
                               const sampling::SamplingConfig& sampling_config,
                               const CancellationCheck& is_cancelled,
                               bool stream_output, bool ignore_eos,
                               std::string_view client_id,
                               const std::vector<std::string>& stop_sequences,
                               bool return_progress, bool cache_prompt) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  if (const auto state = impl_->Snapshot(); state != nullptr) {
    if (state->bank)
      state->bank->warmup->BeforeRequest();
    CheckLogitBias(state->scheduler->runner(), sampling_config);
    auto scheduled_request = state->scheduler->Submit(
        std::move(prompt), max_tokens, sampling_config, is_cancelled,
        stream_output,
        TextRequestMetadata{
            .client_id =
                client_id.empty() ? "anonymous" : std::string(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = {},
            .cache_prompt = cache_prompt,
            .cache_prefix_tokens = 0,
            .stop_at_eos = !ignore_eos,
            .stop_sequences = stop_sequences,
            .return_progress = return_progress,
        });
    return std::make_shared<Impl::ScheduledGenerationRequest>(
        state, std::move(scheduled_request));
  }
#endif
  return TextGenerationBackend::start_tokens(
      std::move(prompt), max_tokens, sampling_config, is_cancelled,
      stream_output, ignore_eos, client_id, stop_sequences, return_progress,
      cache_prompt);
}

void InferenceBackend::WarmReasoningCaches() {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr)
    return;
  // Builds (and logs) the process-wide word-ban token set once, before serving,
  // so process start carries the per-word counts. A no-op when it is unset.
  (void)state->scheduler->runner().BuildReasoningWordBan();
#endif
}

std::size_t InferenceBackend::warm_up(std::size_t max_tokens,
                                      const CancellationCheck& is_cancelled) {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr || max_tokens == 0) {
    return 0;
  }
  // Plain prose as a raw prompt: no chat template, so a chat request shares
  // none of its tokens and starts like any new conversation, and ordinary
  // text gives the drafter a mix of accepted and rejected rounds to run.
  auto prompt_tokens = state->scheduler->runner().TokenizeRawPrompt(
      "The following is a short note about the history of the bicycle.\n\n"
      "The bicycle");
  if (prompt_tokens.empty()) {
    return 0;
  }
  sampling::SamplingConfig greedy;
  greedy.temperature = 0.0F;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt_tokens), max_tokens, greedy, is_cancelled, false,
      TextRequestMetadata{
          .client_id = "warmup",
          .deadline = std::nullopt,
          .request_start = Clock::now(),
          .prompt_context = {},
          .cache_prompt = false,
          .cache_prefix_tokens = 0,
          .stop_at_eos = false,
          .stop_sequences = {},
          .return_progress = false,
          .warmup = true,
      });
  Impl::ScheduledGenerationRequest generation(state,
                                              std::move(scheduled_request));
  return generation.Wait({}, {}, {}).tokens.size();
#else
  (void)max_tokens;
  (void)is_cancelled;
  return 0;
#endif
}

std::size_t InferenceBackend::warm_up_long(
    std::vector<std::size_t> lengths, const CancellationCheck& is_cancelled) {
  std::size_t read = 0;
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return 0;
  }
  if (lengths.empty()) {
    lengths = state->long_warmup;
  }
  // Wide prompt passes and a drafter's context conditioning use kernels that a
  // short prompt never reaches, so the request must be long enough for them.
  // The same prose as the short warm-up, repeated at the token level to exactly
  // that length: ordinary text conditions the drafter the way a long user
  // prompt does, and the repeated ids keep the request deterministic.
  const auto paragraph = state->scheduler->runner().TokenizeRawPrompt(
      "The following is a short note about the history of the bicycle.\n\n"
      "The bicycle");
  if (paragraph.empty()) {
    return 0;
  }
  for (std::size_t length : lengths) {
    if (state->max_context != 0) {
      length = std::min<std::size_t>(length, state->max_context / 2);
    }
    std::vector<TextRunnerToken> prompt;
    prompt.reserve(length);
    while (prompt.size() < length) {
      const std::size_t take =
          std::min(paragraph.size(), length - prompt.size());
      prompt.insert(prompt.end(), paragraph.begin(), paragraph.begin() + take);
    }
    if (prompt.empty()) {
      continue;
    }
    sampling::SamplingConfig greedy;
    greedy.temperature = 0.0F;
    auto scheduled_request = state->scheduler->Submit(
        std::move(prompt), 1, greedy, is_cancelled, false,
        TextRequestMetadata{
            .client_id = "warmup",
            .deadline = std::nullopt,
            .request_start = Clock::now(),
            .prompt_context = {},
            .cache_prompt = false,
            .cache_prefix_tokens = 0,
            .stop_at_eos = false,
            .stop_sequences = {},
            .return_progress = false,
            .warmup = true,
        });
    // The completion path invalidates a warm-up's runner state (no checkpoint,
    // no cache entries, no metrics), so the first real request starts exactly
    // as it would on a process that already served one.
    Impl::ScheduledGenerationRequest generation(state,
                                                std::move(scheduled_request));
    if (!generation.Wait({}, {}, {}).tokens.empty()) {
      read += length;
    }
  }
#else
  (void)lengths;
  (void)is_cancelled;
#endif
  return read;
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  if (state->bank)
    state->bank->warmup->BeforeRequest();
  if (auto audio = request.spoken) {
    namespace mo = models::minicpmo;
    if (!state->bank || !state->media ||
        std::ranges::find(state->media->Voices(), audio->voice) ==
            state->media->Voices().end())
      throw std::invalid_argument("The requested voice is unavailable.");
    const auto dir = state->media->VoiceDirectory();
    auto spoken = request;
    spoken.reasoning = {};
    spoken.reasoning.enabled = false;
    spoken.continue_final_message = false;
    mo::AddVoicePrompt(
        spoken.messages,
        mo::ReadRecording(dir / "voices" / (audio->voice + ".wav")),
        audio->read_aloud);

    auto rows = std::make_shared<ReplyRows>();
    auto turn = std::make_shared<std::unique_ptr<mo::Voice>>();
    auto timing = std::make_shared<mo::VoiceTiming>();
    timing->start = request_start;
    rows->push = [audio, timing, bank = state->bank, dir, turn,
                  weak = std::weak_ptr(rows),
                  seed = static_cast<std::uint32_t>(sampling_config.seed)](
                     tokenization::TokenId token, std::span<const float> row) {
      if (!*turn) {
        const auto begin = Clock::now();
        timing->first_row = timing->Elapsed();
        auto sink = [audio](std::span<const float> pcm) { audio->Append(pcm); };
        *turn =
            std::make_unique<mo::Voice>(*bank, dir, audio->voice, seed, sink,
                                        weak.lock()->cancelled, *timing);
        timing->setup = Clock::now() - begin;
      }
      (*turn)->Push(token, row);
    };
    rows->finish = [turn, timing, audio] {
      if (*turn)
        (*turn)->Finish();
      const auto text = Clock::now() - timing->start - timing->setup -
                        timing->talker - timing->render;
      Logger::LogFormatted(
          LogLevel::kInfo, "speech",
          "event=spoken_answer voice=%s first_row_ms=%lld first_codes_ms=%lld "
          "first_sound_ms=%lld text_ms=%lld talker_ms=%lld render_ms=%lld "
          "codes=%zu sound_ms=%zu",
          audio->voice.c_str(), timing->first_row, timing->first_codes,
          timing->first_sound, timing->Ms(text), timing->Ms(timing->talker),
          timing->Ms(timing->render), timing->codes,
          timing->samples * 1000 / 24000);
    };
    spoken.reply_rows = rows;
    auto prompt = state->scheduler->runner().PreparePrompt(spoken);
    if (!prompt || !prompt->context || prompt->context->reply_rows != rows)
      throw std::invalid_argument("The model cannot prepare spoken replies.");
    TextRequestMetadata metadata;
    metadata.client_id = request.client_id;
    metadata.request_start = request_start;
    metadata.prompt_context = std::move(prompt->context);
    metadata.cache_prompt = spoken.cache_prompt;
    metadata.cache_prefix_tokens = prompt->cache_prefix_tokens;
    metadata.stop_sequences = request.stop_sequences;
    metadata.return_progress = request.return_progress;
    auto scheduled = state->scheduler->Submit(
        std::move(prompt->tokens), max_tokens, sampling_config, is_cancelled,
        stream_output, std::move(metadata));
    return std::make_shared<Impl::ScheduledGenerationRequest>(
        state, std::move(scheduled));
  }

  auto effective_sampling = sampling_config;
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling, &tool_format);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  const auto initial =
      OutputStateFor(state->scheduler->runner(), effective_request);
  auto text_prefix = WriteOpeningWords(
      state->scheduler->runner(), effective_request, initial, &prompt->tokens);
  auto opening = effective_sampling.constraint
                     ? std::string()
                     : WriteSettledOpening(state->scheduler->runner(),
                                           effective_request, &prompt->tokens);
  ArmReasoningControls(state->scheduler->runner(), effective_request, initial,
                       prompt->tokens, &effective_sampling);
  auto thought_controls = ThoughtLog::Enabled()
                              ? ThoughtControls(effective_request.reasoning,
                                                effective_sampling, text_prefix)
                              : json::Value();
  if (text_prefix.empty())
    text_prefix = std::move(opening);
  if (text_prefix.empty())
    text_prefix = GlimmerReplyPrefix(state->scheduler->runner(),
                                     effective_request, initial);
  if (text_prefix.empty())
    text_prefix = WriteForcedCall(state->scheduler->runner(), effective_request,
                                  initial, &prompt->tokens);
  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  auto spans =
      ReplySpansFor(state->scheduler->runner(), effective_request, initial);
  spans.quotes = effective_sampling.thought_tags;
  auto reply_end = request.reply_end ? request.reply_end(tool_format)
                                     : ChatRequest::ReplyEnd();
  // The client reads the part of the reply that the prompt opened, too.
  if (reply_end && !text_prefix.empty())
    reply_end(text_prefix);
  auto text_calls =
      text_prefix.empty()
          ? WatchForTextCalls(state->scheduler->runner(), effective_request,
                              effective_sampling, initial)
          : std::nullopt;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt->tokens), max_tokens, effective_sampling, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id,
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = std::move(prompt->context),
          .cache_prompt = request.cache_prompt,
          .cache_prefix_tokens = prompt->cache_prefix_tokens,
          .stop_sequences = request.stop_sequences,
          .reply_spans = spans,
          .reply_end = std::move(reply_end),
          .text_calls = std::move(text_calls),
          .return_progress = request.return_progress,
          .token_times = ThoughtLog::Enabled(),
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request), std::move(spans), tool_format,
      std::move(text_prefix), std::move(thought_controls));
#else
  return TextGenerationBackend::start_chat(request, max_tokens, sampling_config,
                                           is_cancelled, stream_output);
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return 0;
  }
  // Same tokens a raw generation would see, BOS included.
  return state->scheduler->runner().TokenizeRawPrompt(text).size();
#else
  (void)text;
  return 0;
#endif
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat(): constrained tool or format requests add
  // prompt text before the template is rendered.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text, bool add_special) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  const auto& runner = state->scheduler->runner();
  return add_special ? runner.TokenizeRawPrompt(text) : runner.Tokenize(text);
#else
  (void)text;
  (void)add_special;
  return std::nullopt;
#endif
}

std::optional<std::string> InferenceBackend::detokenize(
    std::span<const std::uint32_t> tokens) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  const auto& runner = state->scheduler->runner();
  // An id the vocabulary does not hold never reaches the tokenizer.
  const std::uint32_t vocabulary = runner.VocabularySize();
  if (vocabulary == 0) {
    return std::nullopt;
  }
  for (const std::uint32_t token : tokens) {
    if (token >= vocabulary) {
      return std::nullopt;
    }
  }
  return runner.Decode(tokens);
#else
  (void)tokens;
  return std::nullopt;
#endif
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat() and count_chat_tokens().
  auto sampling = sampling::SamplingConfig{};
  const auto& runner = state->scheduler->runner();
  auto constrained = ConstrainChatRequest(request, runner, &sampling);
  const auto tokens =
      runner.RenderAndTokenize(constrained ? *constrained : request);
  if (!tokens) {
    return std::nullopt;
  }
  return runner.Decode(*tokens);
#else
  (void)request;
  return std::nullopt;
#endif
}

}  // namespace superroc::server
