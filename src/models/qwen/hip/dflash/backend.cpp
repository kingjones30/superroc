#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/sampling.hpp"
#include "src/models/inkling2/dspark/dspark_value.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/dflash/draft_vocab_gate.hpp"
#include "src/models/qwen/hip/dflash/value_width.hpp"

namespace superroc::hip {
namespace {

[[nodiscard]] float DsparkEnvFloat(const char* name, float fallback) {
  const char* value = ::superroc::core::GetEnv(name);
  if (value == nullptr || value[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const float parsed = std::strtof(value, &end);
  if (end == value || !std::isfinite(parsed)) {
    return fallback;
  }
  return parsed;
}

[[nodiscard]] bool DsparkEnvOn(const char* name) {
  const char* value = ::superroc::core::GetEnv(name);
  return value != nullptr && value[0] != '\0' &&
         !(value[0] == '0' && value[1] == '\0');
}

struct DsparkInjectProf {
  bool on{false};
  bool inited{false};
  double ms{0};
  std::uint64_t n{0};

  void Ensure() {
    if (inited) {
      return;
    }
    inited = true;
    on = DsparkEnvOn("SUPERROC_DSPARK_STEP_PROF");
  }

  void Dump() const {
    if (!on || n == 0) {
      return;
    }
    std::fprintf(
        stderr, "[DsparkProf] inject_n=%llu inject_ms=%.1f inject_per=%.2f\n",
        static_cast<unsigned long long>(n), ms, ms / static_cast<double>(n));
    std::fflush(stderr);
  }

  void Add(double elapsed_ms) {
    if (!on) {
      return;
    }
    ms += elapsed_ms;
    ++n;
    std::fprintf(stderr, "[DsparkProfStep] inject_n=%llu inject_ms=%.3f\n",
                 static_cast<unsigned long long>(n), elapsed_ms);
    std::fflush(stderr);
    if ((n % 16U) == 0U) {
      Dump();
    }
  }
};

DsparkInjectProf g_inject_prof;

void DsparkInjectAtexit() {
  g_inject_prof.Dump();
}

constexpr std::array<std::uint8_t, 8> kDFlashDraftPersistentMagic = {
    'G', 'D', 'F', 'D', 'R', 'F', '0', '1'};
constexpr std::uint32_t kDFlashDraftPersistentVersion = 3;
constexpr std::size_t kDFlashDraftPersistentHeaderBytes = 80;
constexpr std::uint32_t kDFlashDraftPrimedFlag = 1U << 0U;

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("DFlash draft persistent header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
[[nodiscard]] T GetLittleEndian(std::span<const std::uint8_t> source,
                                std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("DFlash draft persistent header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

[[nodiscard]] std::size_t CheckedPersistentAdd(std::size_t left,
                                               std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("DFlash draft persistent size overflows");
  }
  return left + right;
}

[[nodiscard]] std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("DFlash draft persistent size overflows");
  }
  return static_cast<std::size_t>(value);
}

class QwenDFlashDraftSnapshot final
    : public speculative::IDraftBackendSnapshot {
public:
  QwenDFlashDraftSnapshot(std::unique_ptr<QwenDFlashGpuSnapshot> gpu_snapshot,
                          std::vector<float> pending_target_features,
                          std::size_t target_feature_width,
                          QwenDFlashGpuDraftConfig config,
                          float controller_state, std::uint32_t last_full_width,
                          bool primed, std::uint32_t draft_floor = 0)
      : gpu_snapshot(std::move(gpu_snapshot)),
        pending_target_features(std::move(pending_target_features)),
        target_feature_width(target_feature_width),
        config(config),
        controller_state(controller_state),
        last_full_width(last_full_width),
        primed(primed),
        draft_floor(draft_floor) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return (gpu_snapshot != nullptr ? gpu_snapshot->PayloadBytes() : 0) +
           pending_target_features.size() * sizeof(float) +
           sizeof(controller_state) + sizeof(last_full_width);
  }

  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    if (gpu_snapshot == nullptr ||
        pending_target_features.size() >
            std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) {
      throw std::invalid_argument(
          "DFlash draft snapshot persistent metadata is invalid");
    }
    return CheckedPersistentAdd(
        CheckedPersistentAdd(kDFlashDraftPersistentHeaderBytes,
                             gpu_snapshot->PersistentPayloadBytes()),
        pending_target_features.size() * sizeof(std::uint32_t));
  }

  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const override {
    const std::size_t expected_bytes = PersistentPayloadBytes();
    if (destination.size() != expected_bytes || target_feature_width == 0 ||
        target_feature_width > std::numeric_limits<std::uint32_t>::max() ||
        pending_target_features.size() % target_feature_width != 0) {
      throw std::invalid_argument(
          "DFlash draft persistent destination is invalid");
    }
    const std::size_t gpu_payload_bytes =
        gpu_snapshot->PersistentPayloadBytes();
    const std::size_t pending_bytes =
        pending_target_features.size() * sizeof(std::uint32_t);
    // The nested serializer and pending features overwrite the entire payload.
    std::fill_n(destination.begin(), kDFlashDraftPersistentHeaderBytes,
                std::uint8_t{0});
    std::copy(kDFlashDraftPersistentMagic.begin(),
              kDFlashDraftPersistentMagic.end(), destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8,
                                   kDFlashDraftPersistentVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kDFlashDraftPersistentHeaderBytes));
    PutLittleEndian<std::uint32_t>(destination, 16,
                                   primed ? kDFlashDraftPrimedFlag : 0U);
    PutLittleEndian<std::uint32_t>(
        destination, 20, static_cast<std::uint32_t>(target_feature_width));
    PutLittleEndian<std::uint64_t>(
        destination, 24,
        static_cast<std::uint64_t>(pending_target_features.size()));
    PutLittleEndian<std::uint64_t>(
        destination, 32, static_cast<std::uint64_t>(gpu_payload_bytes));
    PutLittleEndian<std::uint64_t>(destination, 40,
                                   static_cast<std::uint64_t>(expected_bytes));
    PutLittleEndian<std::uint32_t>(destination, 48,
                                   gpu_snapshot->ValidContext());
    PutLittleEndian<std::uint32_t>(destination, 52, config.max_context);
    PutLittleEndian<std::uint32_t>(
        destination, 56, std::bit_cast<std::uint32_t>(controller_state));
    PutLittleEndian<std::uint32_t>(destination, 60,
                                   static_cast<std::uint32_t>(config.policy));
    PutLittleEndian<std::uint32_t>(destination, 64, config.max_draft_tokens);
    PutLittleEndian<std::uint32_t>(destination, 68, last_full_width);

    const std::size_t gpu_offset = kDFlashDraftPersistentHeaderBytes;
    const std::size_t pending_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t written = gpu_snapshot->SerializePersistent(
        destination.subspan(gpu_offset, gpu_payload_bytes));
    if (written != gpu_payload_bytes) {
      throw std::runtime_error(
          "DFlash GPU persistent serializer returned the wrong byte count");
    }
    for (std::size_t index = 0; index < pending_target_features.size();
         ++index) {
      PutLittleEndian<std::uint32_t>(
          destination, pending_offset + index * sizeof(std::uint32_t),
          std::bit_cast<std::uint32_t>(pending_target_features[index]));
    }
    if (CheckedPersistentAdd(pending_offset, pending_bytes) !=
        destination.size()) {
      throw std::logic_error(
          "DFlash draft persistent serializer size mismatch");
    }
    return destination.size();
  }

  std::unique_ptr<QwenDFlashGpuSnapshot> gpu_snapshot;
  std::vector<float> pending_target_features;
  std::size_t target_feature_width{0};
  QwenDFlashGpuDraftConfig config;
  float controller_state{0.0F};
  std::uint32_t last_full_width{0};
  bool primed{false};
  std::uint32_t draft_floor{0};
};

}  // namespace

QwenDFlashGpuDraftBackend::QwenDFlashGpuDraftBackend(
    std::unique_ptr<QwenDFlashGpuExecutor> executor,
    QwenDFlashGpuDraftConfig config)
    : executor_(std::move(executor)),
      config_(config),
      controller_(
          config.policy, config.max_draft_tokens,
          // The tied output tensor distinguishes the qualified Q8 target
          // (Q8_0 head) from Q4 (Q6_K head) for verification cost selection.
          executor_->GetModel().GetWeights().output.type ==
              core::GgmlType::kQ8_0,
          config.flat_verify) {}

namespace {

/// Whether the target checks more rows without reading more weights: its
/// feed-forward layers are in our 4-bit format, or in ROCmFP5 with an output
/// layer that is read once as well. With an 8-bit or K-quant output layer the
/// second read of it eats what the longer drafts of a ROCmFP5 file win.
bool ChecksRowsInOneRead(const QwenDFlashGpuModel& model) {
  if (!model.HasTargetModel())
    return false;
  const auto& weights = model.GetTargetModel().GetWeights();
  if (weights.layers.empty())
    return false;
  const auto four_bits = [](core::GgmlType type) {
    return type == core::GgmlType::kQ4_0_ROCMFP4 ||
           type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
  };
  const auto ffn = weights.layers.front().ffn_gate.type;
  return four_bits(ffn) ||
         (IsDenseFp5(ffn) &&
          (IsDenseFp5(weights.output.type) || four_bits(weights.output.type)));
}

}  // namespace

std::unique_ptr<QwenDFlashGpuDraftBackend> QwenDFlashGpuDraftBackend::Create(
    std::shared_ptr<const QwenDFlashGpuModel> model,
    QwenDFlashGpuDraftConfig config, std::string* error_msg) {
  if (model == nullptr || config.max_draft_tokens == 0 ||
      model->GetDFlashConfig().block_size < 2) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GPU draft configuration is invalid";
    }
    return nullptr;
  }
  config.flat_verify = config.flat_verify || ChecksRowsInOneRead(*model);
  config.max_draft_tokens = std::min(
      {config.max_draft_tokens, model->GetDFlashConfig().block_size - 1U,
       config.flat_verify
           ? speculative::DFlashLengthController::kMaxDraftTokens
           : speculative::DFlashLengthController::kMeasuredDraftTokens});
  auto executor = QwenDFlashGpuExecutor::Create(std::move(model),
                                                config.max_context, error_msg);
  if (executor == nullptr) {
    return nullptr;
  }
  // Every creation path (the server builds the drafter through
  // here) configures the trimmed draft vocab once the executor exists. The
  // tail keeps the target tokenizer's special tokens (chat, think, tool
  // call).
  std::vector<std::uint32_t> special_ids;
  // A llama target has no Qwen tokenizer, and the trim was not measured on its
  // vocabulary, so it keeps the full draft vocab. The same holds for a
  // shared-target drafter, whose target exists only as a GGUF.
  const bool qwen_target =
      executor->GetModel().HasTargetModel() &&
      !executor->GetModel().GetTargetModel().GetConfig().llama;
  if (qwen_target) {
    const auto& target = executor->GetModel().GetTargetModel();
    const auto& special_tokens = target.GetTokenizer().SpecialTokens();
    special_ids.reserve(special_tokens.size());
    for (const auto& entry : special_tokens) {
      special_ids.push_back(static_cast<std::uint32_t>(entry.second));
    }
  }
  executor->ConfigureDraftVocab(special_ids);
  if (config.head_softcap > 0.0F) {
    executor->SetHeadSoftcap(config.head_softcap);
  }
  const bool inkling_target =
      executor->GetModel().HasTargetModel() &&
      executor->GetModel().GetTargetModel().GetConfig().inkling2;
  std::unique_ptr<QwenDFlashGpuDraftBackend> backend(
      new QwenDFlashGpuDraftBackend(std::move(executor), config));
  const bool flint_target =
      backend->executor_->GetModel().HasTargetModel() &&
      backend->executor_->GetModel().GetTargetModel().GetConfig().flint;
  if (flint_target) {
    // Draft width by expected value with Flint's verify cost per row count,
    // unless SUPERROC_FLINT_DFLASH_WIDTH=fixed keeps every drafted slot.
    const char* width = ::superroc::core::GetEnv("SUPERROC_FLINT_DFLASH_WIDTH");
    backend->width_value_ =
        width == nullptr || std::string_view(width) != "fixed";
    backend->flint_verify_costs_ = true;
    if (backend->width_value_) {
      backend->executor_->SetGreedySlotProbabilities(true);
    }
    // Context injection and drafter snapshots run without host waits;
    // SUPERROC_FLINT_DRAFT_ASYNC=0 keeps the waits.
    if (QwenDFlashGpuExecutor::UsesAsyncInjection(
            backend->executor_->GetModel())) {
      backend->executor_->EnableAsyncInjection();
    }
  }
  if (inkling_target) {
    // Sampled drafting stays on, as on every other target: the verifier
    // accepts each draft token with probability min(1, p_target/p_draft)
    // and resamples the residual, so the output distribution is unchanged.
    backend->device_target_hidden_ = true;
    backend->cold_append_ = true;
    // Draft width by price (DFlashPricedWidth) unless
    // SUPERROC_INK_DFLASH_WIDTH=fixed keeps every drafted slot; "table" is
    // the DSpark drafter's rule and prices, which several requests in one
    // pass still use.
    const char* width = ::superroc::core::GetEnv("SUPERROC_INK_DFLASH_WIDTH");
    backend->width_value_ =
        width == nullptr || std::string_view(width) != "fixed";
    backend->priced_width_ =
        backend->width_value_ &&
        (width == nullptr || std::string_view(width) != "table");
    backend->executor_->SetSampledSlotProbabilities(backend->priced_width_);
    if (backend->width_value_) {
      backend->executor_->SetGreedySlotProbabilities(true);
    }
    // Calibrated width: per-bin calibration with live
    // cycle costs. Env-gated, default off: the served path is unchanged
    // without it.
    const char* cal = ::superroc::core::GetEnv("SUPERROC_INK_DFLASH_WIDTH_CAL");
    backend->width_cal_ = cal != nullptr && std::string_view(cal) == "1";
    if (backend->width_cal_) {
      for (unsigned d = 0; d < 4; ++d) {
        backend->cal_plain_ms_[d] = kValueInitPlain[d];
        std::copy_n(kValueInitVerify[d], 9, backend->cal_verify_ms_[d]);
        std::copy_n(kValueInitDraft[d], 8, backend->cal_draft_ms_[d]);
      }
      backend->executor_->SetGreedySlotProbabilities(true);
    }
  }
  return backend;
}

std::unique_ptr<QwenDFlashGpuDraftBackend>
QwenDFlashGpuDraftBackend::CreateFromGguf(
    std::string_view dflash_model_path,
    std::shared_ptr<const QwenGpuModel> target_model,
    QwenDFlashGpuDraftConfig config, std::string* error_msg) {
  if (dflash_model_path.empty() || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GGUF path and target GPU model are required";
    }
    return nullptr;
  }
  auto reader_owner =
      core::GgufReader::OpenFile(std::string(dflash_model_path), error_msg,
                                 core::GgufReader::FileRole::kSidecar);
  if (reader_owner == nullptr) {
    return nullptr;
  }
  std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));
  auto model = QwenDFlashGpuModel::Create(std::move(reader),
                                          std::move(target_model), error_msg);
  if (model == nullptr) {
    return nullptr;
  }
  return Create(std::move(model), config, error_msg);
}

bool QwenDFlashGpuDraftBackend::PrimeTargetContext(
    const speculative::DraftTargetContext& context) {
  Reset();
  if (context.prompt_tokens.empty()) {
    return false;
  }

  const std::size_t num_tokens = context.prompt_tokens.size();
  const std::size_t enc_in_dim = executor_->GetTargetFeaturesSize();

  // A chunk whose every row is skipped advances the committed context without
  // features, so its context may carry none.
  const bool skip_all = context.skip_tokens == num_tokens;
  if (context.skip_tokens > num_tokens ||
      (!skip_all &&
       (context.hidden_size != enc_in_dim ||
        context.prompt_hidden_states.size() != num_tokens * enc_in_dim))) {
    return false;
  }

  try {
    // Leading rows the verifier knows can never enter the attention window
    // advance the committed context without paying the projection cost.
    if (context.skip_tokens > 0 &&
        !executor_->SkipTargetContext(0, context.skip_tokens)) {
      return false;
    }
    if (context.skip_tokens < num_tokens) {
      const std::size_t inject = num_tokens - context.skip_tokens;
      const auto ok = executor_->InjectTargetContext(
          context.prompt_hidden_states.subspan(
              static_cast<std::size_t>(context.skip_tokens) * enc_in_dim,
              inject * enc_in_dim),
          context.skip_tokens, static_cast<std::uint32_t>(inject));
      if (!ok) {
        return false;
      }
    }
    primed_ = true;
    return true;
  } catch (const std::exception&) {
    Reset();
    return false;
  }
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::Propose(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens) {
  return ProposeImpl(prompt_tokens, current_pos, max_tokens, 0.0F, nullptr);
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::ProposeSampled(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature <= 0.0F) {
    throw std::invalid_argument(
        "DFlash sampled proposal temperature must be finite and positive");
  }
  if (rng_state == nullptr) {
    throw std::invalid_argument("DFlash sampled proposal requires RNG state");
  }
  return ProposeImpl(prompt_tokens, current_pos, max_tokens, temperature,
                     rng_state);
}

std::vector<speculative::DraftProposal> QwenDFlashGpuDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  for (const auto& request : requests) {
    if (auto* backend =
            dynamic_cast<QwenDFlashGpuDraftBackend*>(request.backend)) {
      backend->shared_pass_ = requests.size() > 1;
    }
  }
  if (requests.size() < 2 || requests.size() > 8)
    return IDraftBackend::ProposeBatch(requests);
  std::array<QwenDFlashGpuDraftBackend*, 8> backends{};
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* backend =
        dynamic_cast<QwenDFlashGpuDraftBackend*>(requests[index].backend);
    // The Inkling rules (cold-append floor, value width) and the probability
    // gate of a greedy draft run per request.
    if (backend == nullptr ||
        &backend->executor_->GetModel() != &executor_->GetModel() ||
        backend->width_value_ || backend->draft_floor_ != 0 ||
        (requests[index].temperature == 0.0F &&
         executor_->GetModel().GetDFlashConfig().has_selector &&
         DsparkEnvFloat("SUPERROC_DFLASH_P_MIN", 0.0F) > 0.0F))
      return IDraftBackend::ProposeBatch(requests);
    backends[index] = backend;
  }
  // Validate every request before changing caches or drawing random values.
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto& backend = *backends[index];
    if (!backend.primed_ || request.tokens.empty() || request.position == 0 ||
        backend.proposal_active_ || !std::isfinite(request.temperature) ||
        request.temperature < 0.0F ||
        (request.temperature > 0.0F && request.rng_state == nullptr))
      throw std::invalid_argument(
          "DFlash2 proposal batch has an invalid request");
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (backends[previous] == backends[index])
        throw std::invalid_argument("DFlash2 proposal batch repeats a session");
    }
  }
  std::vector<QwenDFlashContextRequest> contexts;
  contexts.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& backend = *backends[index];
    if (backend.PendingFeatureCount(requests[index].position) > 0) {
      contexts.push_back({backend.executor_.get(),
                          backend.pending_target_features_,
                          backend.executor_->GetInjectedContextLength(),
                          {}});
    }
  }
  if (!contexts.empty()) {
    QwenDFlashGpuExecutor::InjectTargetContextBatch(contexts);
    for (auto* backend : std::span(backends).first(requests.size()))
      backend->pending_target_features_.clear();
  }
  std::vector<speculative::DraftProposal> proposals(requests.size());
  std::array<
      std::array<float, speculative::DFlashLengthController::kMaxDraftTokens>,
      8>
      uniforms{};
  std::vector<QwenDFlashBlockRequest> blocks;
  std::vector<std::size_t> indices;
  blocks.reserve(requests.size());
  indices.reserve(requests.size());
  // Sampled and mixed cohorts retain private block choices and RNG replay.
  const auto greedy_batch_size =
      std::ranges::all_of(
          requests,
          [](const auto& request) { return request.temperature == 0.0F; })
          ? requests.size()
          : 1U;
  std::array<const speculative::DFlashLengthController*, 8> controllers{};
  std::array<std::uint32_t, 8> budgets{}, positions{};
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto& backend = *backends[index];
    const auto budget =
        request.position < backend.config_.max_context
            ? backend.config_.max_context - request.position - 1U
            : 0U;
    controllers[index] = &backend.controller_;
    // Several requests share one verification: the measured widths.
    budgets[index] = std::min(
        {request.max_tokens, budget,
         requests.size() > 1
             ? speculative::DFlashLengthController::kMeasuredDraftTokens
             : speculative::DFlashLengthController::kMaxDraftTokens});
    positions[index] = request.position;
  }
  const auto shared_count =
      greedy_batch_size > 1
          ? speculative::DFlashLengthController::ChooseGreedyBatch(
                std::span(controllers).first(requests.size()),
                std::span(budgets).first(requests.size()),
                std::span(positions).first(requests.size()))
          : std::nullopt;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    auto& backend = *backends[index];
    proposals[index].start_pos = request.position;
    const auto count =
        shared_count ? *shared_count
                     : backend.controller_.Choose(
                           budgets[index], request.position, greedy_batch_size);
    if (count == 0)
      continue;
    backend.proposed_tokens_.clear();
    if (request.temperature > 0.0F) {
      for (std::uint32_t row = 0; row < count; ++row)
        uniforms[index][row] =
            static_cast<float>(sampling::Uniform(request.rng_state));
    }
    indices.push_back(index);
    // Opt-in draft-vocab fallback: greedy requests in this jointly planned
    // batch may use the trimmed head plus their rare-token table; the table
    // then decides from the request's own history. The fused batch forward
    // scores the full head and ignores the flag (a superset of the table);
    // the per-request fallback forward honors it.
    const bool draft_subset = backend.UseDraftSubset(
        request.tokens, request.position,
        DFlashDraftSubsetAllowed(request.temperature > 0.0F,
                                 shared_count.has_value()));
    blocks.push_back({backend.executor_.get(),
                      request.tokens.back(),
                      request.position,
                      count,
                      request.temperature,
                      std::span(uniforms[index]).first(count),
                      {},
                      draft_subset});
  }
  if (blocks.empty())
    return proposals;
  auto generated = QwenDFlashGpuExecutor::ForwardBlockBatch(blocks);
  for (std::size_t block = 0; block < generated.size(); ++block) {
    const auto index = indices[block];
    auto& backend = *backends[index];
    backend.proposed_tokens_ = generated[block].tokens;
    backend.proposal_active_ = !backend.proposed_tokens_.empty();
    proposals[index] = std::move(generated[block]);
  }
  return proposals;
}

bool QwenDFlashGpuDraftBackend::UseDraftSubset(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    bool allowed) {
  // SUPERROC_DRAFT_VOCAB_FALLBACK=1 only (read once, like the executor).
  // While off this returns before touching any table state, and the
  // executor ignores the result, so drafting is unchanged.
  static const bool enabled = DraftVocabFallbackEnvOn(
      ::superroc::core::GetEnv("SUPERROC_DRAFT_VOCAB_FALLBACK"));
  // Some native callers supply only the anchor; the table needs the history.
  if (!enabled || !allowed || !executor_->DraftTableReady() ||
      executor_->DraftHeadRows() == 0 ||
      tokens.size() != std::size_t{position} + 1)
    return false;
  const auto committed = tokens.first(position);
  if (draft_vocab_stale_ || draft_vocab_.scanned() > committed.size()) {
    executor_->ClearDraftRows(0);
    draft_vocab_ =
        models::qwen38_flash_next::MtpDraftVocab(kDFlashDraftTableRows);
    draft_vocab_stale_ = false;
  }
  // Common: already scored by the trim (prefix rows or the special tail).
  // Everything is a function of this request's own token history, so
  // batched, isolated and restored sessions draft the same way.
  const auto common = [&](std::int32_t token) {
    return DFlashDraftCommon(token, executor_->DraftHeadRows(),
                             executor_->DraftTailStart());
  };
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      std::span(reinterpret_cast<const std::int32_t*>(committed.data()),
                committed.size()),
      common, &draft_added_);
  executor_->AppendDraftRows(tabled, draft_added_);
  return draft_vocab_.Fits(static_cast<std::int32_t>(tokens.back()), common);
}

std::uint32_t QwenDFlashGpuDraftBackend::PendingFeatureCount(
    std::uint32_t current_pos) const {
  if (current_pos < executor_->GetInjectedContextLength()) {
    throw std::logic_error(
        "DFlash committed position precedes injected history");
  }
  // Inject newly committed target tokens into DFlash draft KV cache
  if (current_pos > executor_->GetInjectedContextLength()) {
    const std::uint32_t start_p = executor_->GetInjectedContextLength();
    const std::uint32_t count = current_pos - start_p;
    const std::size_t expected =
        static_cast<std::size_t>(count) * executor_->GetTargetFeaturesSize();
    if (pending_target_features_.size() != expected) {
      throw std::logic_error(
          "DFlash committed target feature history is incomplete");
    }
    return count;
  } else if (!pending_target_features_.empty()) {
    throw std::logic_error(
        "DFlash has target features without a matching committed position");
  }
  return 0;
}

void QwenDFlashGpuDraftBackend::InjectPendingFeatures(
    std::uint32_t current_pos) {
  const auto count = PendingFeatureCount(current_pos);
  if (count == 0)
    return;
  if (!executor_->InjectTargetContext(pending_target_features_,
                                      executor_->GetInjectedContextLength(),
                                      count)) {
    throw std::runtime_error(
        "DFlash committed target feature injection failed");
  }
  pending_target_features_.clear();
}

bool QwenDFlashGpuDraftBackend::SkipTargetContext(std::uint32_t position,
                                                  std::uint32_t num_tokens) {
  if (!primed_ || proposal_active_) {
    return false;
  }
  InjectPendingFeatures(position);
  return executor_->SkipTargetContext(position, num_tokens);
}

bool QwenDFlashGpuDraftBackend::AppendTargetContext(
    const speculative::DraftTargetContext& context, std::uint32_t position) {
  // A chunk whose every row is skipped advances the committed context without
  // features, so its context may carry none.
  if (cold_append_ && context.hidden_device != nullptr &&
      context.prompt_hidden_states.empty() && context.hidden_size != 0 &&
      context.skip_tokens < context.prompt_tokens.size()) {
    // Device tap rows (one verify pass, at most kMaxDeviceRows): bring them
    // to the host path once.
    if (context.hidden_size != executor_->GetTargetFeaturesSize() ||
        context.prompt_tokens.size() > kMaxDeviceRows) {
      return false;
    }
    device_rows_.resize(context.prompt_tokens.size() * context.hidden_size);
    HIP_CHECK(hipMemcpy(device_rows_.data(), context.hidden_device,
                        device_rows_.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    speculative::DraftTargetContext host = context;
    host.prompt_hidden_states = device_rows_;
    host.hidden_device = nullptr;
    return AppendTargetContext(host, position);
  }
  if (!primed_ && cold_append_ && !proposal_active_ && position > 0 &&
      pending_target_features_.empty()) {
    // The rows land at `position`; everything below it is unknown, and so are
    // the rows this chunk skips. Drafts wait until no window reads a hole.
    Reset();
    if (!executor_->SkipTargetContext(0, position)) {
      return false;
    }
    primed_ = true;
    const bool appended = AppendTargetContext(context, position);
    if (!appended) {
      Reset();
      return false;
    }
    draft_floor_ =
        position + context.skip_tokens + executor_->GetHistoryCapacity();
    return true;
  }
  const bool skip_all = context.skip_tokens == context.prompt_tokens.size();
  if (!primed_ || proposal_active_ ||
      context.skip_tokens > context.prompt_tokens.size() ||
      (!skip_all &&
       (context.hidden_size != executor_->GetTargetFeaturesSize() ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * context.hidden_size))) {
    return false;
  }
  if (context.verified_rows && context.skip_tokens == 0) {
    // As after a round of its own drafts: the next proposal injects them, and
    // DiscardPendingTargetContext can still drop them, with the rows the same
    // pass left before them.
    if (context.same_pass)
      (void)PendingFeatureCount(position);
    else
      InjectPendingFeatures(position);
    pending_target_features_.insert(pending_target_features_.end(),
                                    context.prompt_hidden_states.begin(),
                                    context.prompt_hidden_states.end());
    return true;
  }
  InjectPendingFeatures(position);
  // Leading rows below the caller's final window boundary never enter the
  // attention window; advance over them without the projection cost.
  if (context.skip_tokens > 0 &&
      !SkipTargetContext(position, context.skip_tokens)) {
    return false;
  }
  const std::size_t inject = context.prompt_tokens.size() - context.skip_tokens;
  if (inject == 0) {
    return true;
  }
  return executor_->InjectTargetContext(
      context.prompt_hidden_states.subspan(
          static_cast<std::size_t>(context.skip_tokens) * context.hidden_size,
          inject * context.hidden_size),
      position + context.skip_tokens, static_cast<std::uint32_t>(inject));
}

// Host-clock nanoseconds for the calibrated width cycle accounting.
[[nodiscard]] static std::uint64_t CalNowNs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::ProposeImpl(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state) {
  if (!primed_ || prompt_tokens.empty() || current_pos == 0) {
    throw std::logic_error("DFlash GPU draft backend is not primed");
  }
  if (proposal_active_) {
    throw std::logic_error("DFlash GPU proposal feedback is pending");
  }
  const bool shared_pass = std::exchange(shared_pass_, false);
  // Calibrated width): same eligibility as the value rule, plus
  // the env gate. WIDTH=fixed keeps every drafted slot, CAL included.
  const bool use_cal = width_cal_ && width_value_ && temperature == 0.0F &&
                       executor_->GetModel().GetDFlashConfig().has_selector &&
                       DsparkEnvFloat("SUPERROC_DSPARK_P_MIN", 0.0F) <= 0.0F;
  if (width_cal_) {
    static bool logged = false;
    if (!logged) {
      logged = true;
      std::fprintf(stderr, "[ink dflash] width_cal engaged\n");
    }
  }
  if (width_cal_ && cal_have_empty_) {
    const double plain_sample =
        static_cast<double>(CalNowNs() - cal_empty_ns_) / 1.0e6;
    if (plain_sample > 0.0 && plain_sample < 1000.0) {
      const unsigned pb = ValueBucketForDepth(cal_last_empty_depth_);
      double& avg = cal_plain_ms_[pb];
      avg += 0.1 * (plain_sample - avg);
    }
    cal_have_empty_ = false;
  }

  g_inject_prof.Ensure();
  if (g_inject_prof.on && g_inject_prof.n == 0) {
    std::atexit(DsparkInjectAtexit);
  }
  const auto inject_t0 = std::chrono::steady_clock::now();
  InjectPendingFeatures(current_pos);
  if (g_inject_prof.on) {
    g_inject_prof.Add(std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - inject_t0)
                          .count());
  }

  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  if (current_pos < draft_floor_) {
    if (use_cal) {
      CalMarkPlain(current_pos);
    }
    return proposal;
  }
  const std::uint32_t context_budget =
      current_pos < config_.max_context ? config_.max_context - current_pos - 1U
                                        : 0;
  const std::uint32_t count =
      controller_.Choose(std::min(max_tokens, context_budget), current_pos);
  if (count == 0) {
    if (use_cal) {
      CalMarkPlain(current_pos);
    }
    return proposal;
  }
  // Calibrated backoff: drafting that stopped paying stays off for a while
  // and probes again, without paying the draft cost meanwhile.
  if (use_cal && !(cal_gain_ > kValueThr || cal_since_ >= kValueProbe)) {
    CalMarkPlain(current_pos);
    speculative::DraftProposal skipped;
    skipped.start_pos = current_pos;
    return skipped;
  }

  proposed_tokens_.clear();

  std::vector<float> sample_uniforms;
  if (temperature > 0.0F) {
    sample_uniforms.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
      sample_uniforms.push_back(
          static_cast<float>(sampling::Uniform(rng_state)));
    }
    proposal.candidates_per_token =
        executor_->GetModel().GetDFlashConfig().selector_top_k;
  }
  const auto& df_cfg = executor_->GetModel().GetDFlashConfig();
  std::vector<float> confidences;
  const bool gate_confidence =
      !df_cfg.has_selector && df_cfg.has_confidence_head;
  // Drafters without a confidence head (the selector route) gate on their
  // greedy slots' top-1 vocabulary probability when SUPERROC_DFLASH_P_MIN is
  // set; the kernel writes that probability the scan already prices (greedy
  // only, so sampled drafting keeps its path probability and no gate).
  const float p_min = df_cfg.has_selector && temperature == 0.0F
                          ? DsparkEnvFloat("SUPERROC_DFLASH_P_MIN", 0.0F)
                          : 0.0F;
  const bool gate_probability = p_min > 0.0F;
  const bool value_width = width_value_ && temperature == 0.0F &&
                           df_cfg.has_selector && !gate_probability;
  // By price, greedy or sampled: the certainty of a sampled slot says nothing
  // about its draw, so the number of checked slots cannot favour a token.
  const bool priced_width =
      priced_width_ && df_cfg.has_selector && !gate_probability && !shared_pass;
  // This request decodes alone, so a greedy cycle is eligible for the
  // opt-in trimmed head plus rare-token table when the table fits.
  const bool draft_subset =
      UseDraftSubset(prompt_tokens, current_pos,
                     DFlashDraftSubsetAllowed(temperature > 0.0F, true));
  const auto draft_t0 = std::chrono::steady_clock::now();
  proposed_tokens_ = executor_->ForwardBlock(
      prompt_tokens.back(), current_pos, count, temperature, sample_uniforms,
      (gate_confidence || gate_probability || value_width || priced_width ||
       use_cal)
          ? &confidences
          : nullptr,
      temperature > 0.0F ? &proposal.candidate_ids : nullptr,
      temperature > 0.0F ? &proposal.candidate_probabilities : nullptr, {},
      draft_subset);
  const double draft_ms = use_cal
                              ? std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - draft_t0)
                                    .count()
                              : 0.0;

  const auto keep_slots = [&](std::size_t keep) {
    keep = std::min(keep, proposed_tokens_.size());
    proposed_tokens_.resize(keep);
    if (temperature > 0.0F && df_cfg.selector_top_k > 0) {
      const std::size_t width =
          static_cast<std::size_t>(df_cfg.selector_top_k) * keep;
      if (proposal.candidate_ids.size() > width) {
        proposal.candidate_ids.resize(width);
      }
      if (proposal.candidate_probabilities.size() > width) {
        proposal.candidate_probabilities.resize(width);
      }
    }
  };
  // Keep the prefix up to the first slot below the threshold; an empty prefix
  // makes the round a plain decode step (SpeculativeVerifier::VerifyStep, the
  // empty-proposal branch at speculative_verifier.cpp:1328).
  const auto keep_confident_prefix = [&](float threshold) {
    std::size_t keep = proposed_tokens_.size();
    for (std::size_t i = 0; i < confidences.size() && i < keep; ++i) {
      if (confidences[i] < threshold) {
        keep = i;
        break;
      }
    }
    keep_slots(keep);
  };
  priced_round_ = false;
  if (gate_confidence) {
    const float conf_min = DsparkEnvFloat("SUPERROC_DSPARK_CONF_MIN", 0.5F);
    if (conf_min > 0.0F) {
      keep_confident_prefix(conf_min);
    }
  } else if (gate_probability) {
    keep_confident_prefix(p_min);
  } else if (use_cal) {
    // Calibrated width): DFlash2-prior calibration with the
    // live-measured cycle costs. The draft EMA learns this round's count;
    // the width maximises expected tokens per (draft + verify) ms.
    const unsigned bucket = ValueBucketForDepth(current_pos);
    const std::uint32_t cnt =
        static_cast<std::uint32_t>(proposed_tokens_.size());
    if (cnt >= 1 && cnt <= 7) {
      double& avg = cal_draft_ms_[bucket][cnt];
      avg += 0.1 * (std::min(draft_ms, 2.0 * avg) - avg);
    }
    const std::size_t keep =
        value_cal_table_.Choose(confidences, cal_verify_ms_[bucket], draft_ms);
    proposed_tokens_.resize(std::min(keep, proposed_tokens_.size()));
    const std::size_t n = std::min(confidences.size(), proposed_tokens_.size());
    double run = 1.0, exp_tok = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      run *=
          value_cal_table_.Rate(i, DFlashCalibratedWidth::Bin(confidences[i]));
      exp_tok += run;
    }
    const double plain = cal_plain_ms_[bucket];
    const double lam = 1.0 / plain;
    const double v =
        1.0 + exp_tok -
        lam * cal_verify_ms_[bucket][std::min(n + 1, std::size_t{8})];
    const double g = v - lam * draft_ms - (1.0 - lam * plain);
    cal_gain_ = (1.0 - kValueAlpha) * cal_gain_ + kValueAlpha * g;
    cal_since_ = 0;
    cal_last_p_.assign(confidences.begin(),
                       confidences.begin() + static_cast<std::ptrdiff_t>(n));
    cal_last_depth_ = current_pos;
    cal_last_keep_ = n;
    cal_propose_ns_ = CalNowNs();
    cal_round_active_ = true;
  } else if (priced_width) {
    DFlashPricedWidth& prices = prices_.For(temperature > 0.0F);
    const unsigned bucket = ValueBucketForDepth(current_pos);
    keep_slots(prices.Choose(confidences, kInklingCheckMs[bucket]));
    const std::size_t kept =
        std::min(confidences.size(), proposed_tokens_.size());
    value_last_p_.assign(
        confidences.begin(),
        confidences.begin() + static_cast<std::ptrdiff_t>(kept));
    priced_position_ = current_pos;
    priced_round_ = kept != 0;
    priced_round_sampled_ = temperature > 0.0F;
    if (kept == 0) {
      // No feedback follows a round that checks nothing.
      prices.Observe({}, 0,
                     kInklingCheckMs[bucket][1] + kInklingDraftMs[bucket]);
    }
  } else if (value_width) {
    // Verify costs per row count by depth: Flint's own table, else the
    // Inkling DSpark table.
    const unsigned bucket = ValueBucketForDepth(current_pos);
    const double* costs =
        flint_verify_costs_ ? kFlintVerifyMs[bucket] : kValueInitVerify[bucket];
    if (flint_verify_costs_ && bucket == 1U && count <= 5) {
      static const bool price_round = [] {
        const char* flag =
            ::superroc::core::GetEnv("SUPERROC_FLINT_ROUND_COST");
        if (!flag || std::string_view(flag) != "1")
          return false;
        std::fprintf(stderr, "SUPERROC_FLINT_ROUND_COST 1 (a2 depth five)\n");
        return true;
      }();
      if (price_round)
        costs = kFlint11RoundMs;
    }
    const std::size_t keep = value_table_.Choose(confidences, costs);
    proposed_tokens_.resize(std::min(keep, proposed_tokens_.size()));
    value_last_p_.assign(confidences.begin(),
                         confidences.begin() +
                             static_cast<std::ptrdiff_t>(std::min(
                                 confidences.size(), proposed_tokens_.size())));
  }

  proposal.tokens = proposed_tokens_;
  proposal_active_ = !proposal.tokens.empty();
  return proposal;
}

void QwenDFlashGpuDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId correction_token) {
  (void)correction_token;
  if (!proposal_active_ || accepted.size() > proposed_tokens_.size()) {
    throw std::logic_error("DFlash GPU proposal feedback is invalid");
  }

  controller_.Observe(accepted.size(), proposed_tokens_.size());
  if (cal_round_active_) {
    // Attribute the Propose->Feedback gap to the verified rows and train
    // the calibrated table on the kept slots.
    const unsigned bucket = ValueBucketForDepth(cal_last_depth_);
    if (cal_propose_ns_ != 0) {
      const double verify_ms =
          static_cast<double>(CalNowNs() - cal_propose_ns_) / 1.0e6;
      if (verify_ms > 0.0 && verify_ms < 1000.0) {
        const std::size_t rows = std::min(cal_last_keep_ + 1, std::size_t{8});
        double& avg = cal_verify_ms_[bucket][rows];
        avg += 0.1 * (std::min(verify_ms, 2.0 * avg) - avg);
      }
    }
    value_cal_table_.Train(cal_last_p_, accepted.size());
    cal_last_p_.clear();
    cal_round_active_ = false;
    cal_propose_ns_ = 0;
  } else if (width_value_) {
    if (!priced_round_ || !priced_round_sampled_) {
      value_table_.Train(value_last_p_, accepted.size());
    }
    if (priced_round_) {
      const unsigned bucket = ValueBucketForDepth(priced_position_);
      const std::size_t rows =
          std::min<std::size_t>(proposed_tokens_.size() + 1U, 8U);
      prices_.For(priced_round_sampled_)
          .Observe(value_last_p_, accepted.size(),
                   kInklingCheckMs[bucket][rows] + kInklingDraftMs[bucket]);
      priced_round_ = false;
    }
    value_last_p_.clear();
  }
  proposal_active_ = false;
  proposed_tokens_.clear();
}

void QwenDFlashGpuDraftBackend::CalMarkPlain(std::uint32_t pos) noexcept {
  cal_empty_ns_ = CalNowNs();
  cal_last_empty_depth_ = pos;
  cal_have_empty_ = true;
  cal_propose_ns_ = 0;
  cal_round_active_ = false;
  ++cal_since_;
}

void QwenDFlashGpuDraftBackend::UpdateTargetHidden(
    std::span<const float> hidden) {
  const std::size_t enc_in_dim = executor_->GetTargetFeaturesSize();
  if (hidden.size() != enc_in_dim) {
    throw std::invalid_argument(
        "DFlash committed target feature width is invalid");
  }
  pending_target_features_.insert(pending_target_features_.end(),
                                  hidden.begin(), hidden.end());
}

void QwenDFlashGpuDraftBackend::UpdateTargetHiddenDevice(
    const float* device_row, std::size_t width) {
  if (!device_target_hidden_ || device_row == nullptr ||
      width != executor_->GetTargetFeaturesSize()) {
    throw std::invalid_argument(
        "DFlash committed device target feature width is invalid");
  }
  // The verify pass has finished (its logits were read); the row stays valid
  // until the target's next pass, so a blocking copy is enough.
  const std::size_t offset = pending_target_features_.size();
  pending_target_features_.resize(offset + width);
  HIP_CHECK(hipMemcpy(pending_target_features_.data() + offset, device_row,
                      width * sizeof(float), hipMemcpyDeviceToHost));
}

void QwenDFlashGpuDraftBackend::DiscardPendingTargetContext(
    std::uint32_t position) {
  if (proposal_active_ || executor_->GetInjectedContextLength() != position)
    throw std::logic_error("DFlash cancellation frontier is not retained");
  pending_target_features_.clear();
}

std::size_t QwenDFlashGpuDraftBackend::SnapshotPayloadBytes() const {
  const std::size_t gpu_bytes = CheckedPersistentAdd(
      executor_->SnapshotPayloadBytes(), sizeof(float) + sizeof(std::uint32_t));
  if (pending_target_features_.size() >
      (std::numeric_limits<std::size_t>::max() - gpu_bytes) / sizeof(float)) {
    throw std::overflow_error("DFlash snapshot size overflows");
  }
  return gpu_bytes + pending_target_features_.size() * sizeof(float);
}

std::optional<std::size_t> QwenDFlashGpuDraftBackend::SnapshotPayloadBytesAt(
    std::uint32_t position) const {
  // Feeding the target context flushes the pending features.
  return CheckedPersistentAdd(executor_->SnapshotPayloadBytesAt(position),
                              sizeof(float) + sizeof(std::uint32_t));
}

std::unique_ptr<speculative::IDraftBackendSnapshot>
QwenDFlashGpuDraftBackend::Snapshot() const {
  if (proposal_active_) {
    throw std::logic_error(
        "DFlash snapshot requires a committed proposal boundary");
  }
  return std::make_unique<QwenDFlashDraftSnapshot>(
      executor_->SaveSnapshot(), pending_target_features_,
      executor_->GetTargetFeaturesSize(), config_, controller_.State(),
      controller_.LastFullWidth(), primed_, draft_floor_);
}

void QwenDFlashGpuDraftBackend::RestoreSnapshot(
    const speculative::IDraftBackendSnapshot& snapshot) {
  const auto* dflash_snapshot =
      dynamic_cast<const QwenDFlashDraftSnapshot*>(&snapshot);
  if (dflash_snapshot == nullptr || dflash_snapshot->gpu_snapshot == nullptr) {
    throw std::invalid_argument(
        "DFlash draft snapshot is incompatible with the backend");
  }
  const std::size_t feature_width = executor_->GetTargetFeaturesSize();
  if (feature_width == 0 ||
      dflash_snapshot->config.max_context != config_.max_context ||
      dflash_snapshot->config.max_draft_tokens != config_.max_draft_tokens ||
      dflash_snapshot->config.policy != config_.policy ||
      dflash_snapshot->pending_target_features.size() % feature_width != 0) {
    throw std::invalid_argument(
        "DFlash draft snapshot has malformed pending target features");
  }
  auto controller = controller_;
  controller.Restore(dflash_snapshot->controller_state,
                     dflash_snapshot->last_full_width);
  executor_->RestoreSnapshot(*dflash_snapshot->gpu_snapshot);
  controller_ = controller;
  pending_target_features_ = dflash_snapshot->pending_target_features;
  proposed_tokens_.clear();
  primed_ = dflash_snapshot->primed;
  proposal_active_ = false;
  draft_vocab_stale_ = true;
  draft_floor_ = dflash_snapshot->draft_floor;
  value_last_p_.clear();
  cal_last_p_.clear();
  cal_round_active_ = false;
  cal_propose_ns_ = 0;
  cal_have_empty_ = false;
}

void QwenDFlashGpuDraftBackend::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  if (payload.size() < kDFlashDraftPersistentHeaderBytes ||
      !std::equal(kDFlashDraftPersistentMagic.begin(),
                  kDFlashDraftPersistentMagic.end(), payload.begin()) ||
      GetLittleEndian<std::uint32_t>(payload, 8) !=
          kDFlashDraftPersistentVersion ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kDFlashDraftPersistentHeaderBytes ||
      GetLittleEndian<std::uint64_t>(payload, 72) != 0) {
    throw std::invalid_argument("DFlash draft persistent header is invalid");
  }
  const std::uint32_t flags = GetLittleEndian<std::uint32_t>(payload, 16);
  const std::size_t feature_width = GetLittleEndian<std::uint32_t>(payload, 20);
  const std::size_t pending_count =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 24));
  const std::size_t gpu_payload_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
  const std::size_t total_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
  const std::uint32_t injected_context =
      GetLittleEndian<std::uint32_t>(payload, 48);
  const std::uint32_t max_context = GetLittleEndian<std::uint32_t>(payload, 52);
  const float controller_state =
      std::bit_cast<float>(GetLittleEndian<std::uint32_t>(payload, 56));
  const auto policy = GetLittleEndian<std::uint32_t>(payload, 60);
  const auto max_draft_tokens = GetLittleEndian<std::uint32_t>(payload, 64);
  const auto last_full_width = GetLittleEndian<std::uint32_t>(payload, 68);
  const std::size_t expected_feature_width = executor_->GetTargetFeaturesSize();

  if ((flags & ~kDFlashDraftPrimedFlag) != 0 || feature_width == 0 ||
      feature_width != expected_feature_width ||
      pending_count >
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t) ||
      pending_count % feature_width != 0 ||
      max_context != config_.max_context ||
      policy != static_cast<std::uint32_t>(config_.policy) ||
      max_draft_tokens != config_.max_draft_tokens ||
      injected_context > config_.max_context ||
      pending_count / feature_width >
          static_cast<std::size_t>(config_.max_context - injected_context) ||
      total_bytes != payload.size()) {
    throw std::invalid_argument(
        "DFlash draft persistent metadata is incompatible");
  }
  auto controller = controller_;
  controller.Restore(controller_state, last_full_width);
  const bool primed = (flags & kDFlashDraftPrimedFlag) != 0;
  if (!primed && (injected_context != 0 || pending_count != 0)) {
    throw std::invalid_argument("DFlash draft unprimed payload contains state");
  }
  const std::size_t gpu_offset = kDFlashDraftPersistentHeaderBytes;
  const std::size_t pending_offset =
      CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
  const std::size_t pending_bytes = pending_count * sizeof(std::uint32_t);
  if (CheckedPersistentAdd(pending_offset, pending_bytes) != payload.size()) {
    throw std::invalid_argument(
        "DFlash draft persistent payload size is invalid");
  }

  std::vector<float> pending_target_features;
  pending_target_features.reserve(pending_count);
  for (std::size_t index = 0; index < pending_count; ++index) {
    pending_target_features.push_back(
        std::bit_cast<float>(GetLittleEndian<std::uint32_t>(
            payload, pending_offset + index * sizeof(std::uint32_t))));
  }

  executor_->RestorePersistentSnapshot(
      payload.subspan(gpu_offset, gpu_payload_bytes));
  if (executor_->GetInjectedContextLength() != injected_context) {
    throw std::invalid_argument(
        "DFlash draft persistent context length is inconsistent");
  }
  pending_target_features_ = std::move(pending_target_features);
  controller_ = controller;
  proposed_tokens_.clear();
  primed_ = primed;
  proposal_active_ = false;
  // The persistent form carries no floor: a disk entry written inside a cold
  // hole can draft over zeroed rows. That costs acceptance only; every token
  // is still the verifier's.
  draft_floor_ = 0;
  value_last_p_.clear();
  cal_last_p_.clear();
  cal_round_active_ = false;
  cal_propose_ns_ = 0;
  cal_have_empty_ = false;
  draft_vocab_stale_ = true;
}

void QwenDFlashGpuDraftBackend::Reset() noexcept {
  executor_->Reset();
  controller_.Reset();
  pending_target_features_.clear();
  proposed_tokens_.clear();
  primed_ = false;
  proposal_active_ = false;
  draft_vocab_stale_ = true;
  draft_floor_ = 0;
  value_last_p_.clear();
  prices_.StartReply();
  // A reset starts a new session: reseed the calibrated tables and gain,
  // keep the measured cost tables (they are hardware costs, not session).
  value_cal_table_ = DFlashCalibratedWidth(false);
  value_cal_sampled_ = DFlashCalibratedWidth(true);
  cal_gain_ = 0.5;
  cal_since_ = 0;
  cal_last_p_.clear();
  cal_round_active_ = false;
  cal_propose_ns_ = 0;
  cal_have_empty_ = false;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
