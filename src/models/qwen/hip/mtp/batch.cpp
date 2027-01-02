#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/env.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/kernels/q4_0_gemv.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"
#include "src/models/qwen/hip/mtp/detail/batch_scratch.hpp"
#include "src/models/qwen/hip/mtp/kat_moe_ffn.hpp"
#include "src/models/qwen/hip/mtp/prime_route.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::hip {

/// LaunchMtpFusionNorms lives in kernels/mtp_batch.hip.
void LaunchMtpFusionNorms(const float* embed_rows, const float* h_rows,
                          const float* enorm, const float* hnorm, float* fusion,
                          std::size_t batch_size, std::size_t hidden, float eps,
                          hipStream_t stream);

namespace {

void CheckDraftBatch(hipError_t error, const char* what) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("MTP shared draft step: ") + what +
                             " failed: " + hipGetErrorString(error));
  }
}

/// Whether the sessions of a step can pass the block's dense feed-forward
/// together: a type whose shared launch gives each row its own launch's values.
/// SUPERROC_MTP_SHARED_FFN=0 runs one pass per session.
[[nodiscard]] bool ShareDenseFfn(const models::QwenLayerWeights& layer) {
  static const bool enabled = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_MTP_SHARED_FFN");
    return e == nullptr || e[0] != '0';
  }();
  const auto type = layer.ffn_gate.type;
  return enabled && !layer.is_moe && type == layer.ffn_up.type &&
         type == layer.ffn_down.type &&
         (type == core::GgmlType::kQ4_0 ||
          type == core::GgmlType::kQ4_0_ROCMFP4 ||
          type == core::GgmlType::kQ4_0_ROCMFP4_FAST);
}

/// The dense feed-forward of `count` rows, weights read once. `act` has room
/// for three rows of `intermediate` values per token.
void LaunchSharedFfn(const models::QwenLayerWeights& layer, const float* input,
                     float* act, float* out, std::size_t count,
                     std::size_t intermediate, std::size_t hidden,
                     hipStream_t stream) {
  if (layer.ffn_gate.type != core::GgmlType::kQ4_0 ||
      !TryLaunchQ4_0RowsSwiglu(layer.ffn_gate.data, layer.ffn_up.data, input,
                               act, count, intermediate, hidden, stream)) {
    float* const gate = act + count * intermediate;
    float* const up = gate + count * intermediate;
    LaunchSharedRowsGEMV(layer.ffn_gate.data, layer.ffn_gate.type, input, gate,
                         count, intermediate, hidden, stream);
    LaunchSharedRowsGEMV(layer.ffn_up.data, layer.ffn_up.type, input, up, count,
                         intermediate, hidden, stream);
    LaunchBatchedSwiGLUActivation(gate, up, act, nullptr, count * intermediate,
                                  stream);
  }
  LaunchSharedRowsGEMV(layer.ffn_down.data, layer.ffn_down.type, act, out,
                       count, hidden, intermediate, stream);
}

}  // namespace

void QwenMtpBatchScratch::Ensure(std::size_t hidden_size,
                                 std::size_t logit_rows) {
  if (host_probabilities != nullptr && hidden_elems == hidden_size &&
      logit_elems == logit_rows) {
    return;
  }
  Release();
  const auto device = [](auto*& pointer, std::size_t elements) {
    pointer = static_cast<std::remove_reference_t<decltype(pointer)>>(
        detail::AllocateDevice(elements * sizeof(*pointer)));
  };
  try {
    device(hidden, kMaxRows * hidden_size);
    device(logits, kMaxRows * logit_rows);
    device(tokens, kMaxRows);
    device(probabilities, kMaxRows);
    for (auto& event : ready) {
      CheckDraftBatch(hipEventCreateWithFlags(&event, hipEventDisableTiming),
                      "event creation");
    }
    CheckDraftBatch(
        hipHostMalloc(reinterpret_cast<void**>(&host_tokens),
                      kMaxRows * sizeof(*host_tokens), hipHostMallocDefault),
        "result buffer allocation");
    // Last: its pointer is the "already allocated" mark above.
    CheckDraftBatch(hipHostMalloc(reinterpret_cast<void**>(&host_probabilities),
                                  kMaxRows * sizeof(*host_probabilities),
                                  hipHostMallocDefault),
                    "result buffer allocation");
  } catch (...) {
    Release();
    throw;
  }
  hidden_elems = hidden_size;
  logit_elems = logit_rows;
}

void QwenMtpBatchScratch::Release() noexcept {
  const auto free_device = [](auto*& pointer) {
    if (pointer != nullptr) {
      (void)hipFree(pointer);
      pointer = nullptr;
    }
  };
  const auto free_host = [](auto*& pointer) {
    if (pointer != nullptr) {
      (void)hipHostFree(pointer);
      pointer = nullptr;
    }
  };
  free_device(hidden);
  free_device(logits);
  free_device(ffn);
  free_device(tokens);
  free_device(probabilities);
  free_host(host_tokens);
  free_host(host_probabilities);
  for (auto& event : ready) {
    if (event != nullptr) {
      (void)hipEventDestroy(event);
      event = nullptr;
    }
  }
  hidden_elems = 0;
  logit_elems = 0;
  ffn_elems = 0;
}

bool QwenMtpBatchScratch::EnsureFfn(std::size_t hidden_size,
                                    std::size_t intermediate_size) noexcept {
  const std::size_t wanted = hidden_size + 3 * intermediate_size;
  if (ffn != nullptr && ffn_elems == wanted) {
    return true;
  }
  if (ffn != nullptr) {
    (void)hipFree(ffn);
    ffn = nullptr;
    ffn_elems = 0;
  }
  void* memory = nullptr;
  if (hipMalloc(&memory, kMaxRows * wanted * sizeof(*ffn)) != hipSuccess) {
    // The error stays with the thread; the next launch must not see it.
    (void)hipGetLastError();
    return false;
  }
  ffn = static_cast<float*>(memory);
  ffn_elems = wanted;
  return true;
}

bool QwenMtpGpuExecutor::PrepareForwardBatch() {
  QwenMtpBatchScratch& scratch = *model_->BatchScratch();
  if (scratch.refused) {
    return false;
  }
  const auto& config = model_->GetWeights().config;
  try {
    scratch.Ensure(config.hidden_size,
                   draft_rows_ != 0 ? draft_rows_ : config.vocab_size);
  } catch (const std::exception& error) {
    // The error stays with the thread; the next launch must not see it.
    (void)hipGetLastError();
    scratch.refused = true;
    std::fprintf(stderr,
                 "[MTP] no GPU memory for the draft steps of several requests, "
                 "each drafts for itself: %s\n",
                 error.what());
    return false;
  }
  return true;
}

void QwenMtpGpuExecutor::ForwardBatch(std::span<BatchStep> steps) {
  static_assert(kMaxBatchSteps == QwenMtpBatchScratch::kMaxRows);
  if (steps.empty() || steps.size() > kMaxBatchSteps) {
    throw std::invalid_argument("MTP shared draft step count is invalid");
  }
  for (std::size_t t = 0; t < steps.size(); ++t) {
    if (steps[t].executor == nullptr ||
        steps[t].executor->model_ != steps.front().executor->model_) {
      throw std::invalid_argument("MTP shared draft step mixes models");
    }
    for (std::size_t other = 0; other < t; ++other) {
      if (steps[other].executor == steps[t].executor) {
        throw std::invalid_argument("MTP shared draft step repeats a session");
      }
    }
  }
  if (steps.size() == 1) {
    auto& step = steps.front();
    step.token =
        step.target_hidden.empty()
            ? step.executor->ForwardFeedback(step.input_token, step.position,
                                             true)
            : step.executor->ForwardTargetHidden(
                  step.input_token, step.target_hidden, step.position, true);
    return;
  }

  QwenMtpGpuExecutor& lead = *steps.front().executor;
  const auto& weights = lead.model_->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t count = steps.size();
  const bool trimmed = lead.draft_rows_ != 0;
  const std::size_t head_rows =
      trimmed ? lead.draft_head_rows_ : config.vocab_size;
  const std::size_t tail_rows =
      trimmed ? lead.draft_rows_ - lead.draft_head_rows_ : 0;
  QwenMtpBatchScratch& scratch = *lead.model_->BatchScratch();
  scratch.Ensure(hidden, head_rows + tail_rows);
  ++scratch.shared_steps;
  float* const tail = scratch.logits + count * head_rows;
  const hipStream_t stream = lead.stream_;
  const auto& layer = weights.layer;
  const std::size_t intermediate = config.intermediate_size;
  const bool share_ffn =
      ShareDenseFfn(layer) && scratch.EnsureFfn(hidden, intermediate);
  try {
    // Every session's block on its own stream: they share no buffer, and the
    // small launches of one fill the gaps between those of another.
    std::array<const float*, kMaxBatchSteps> rows{};
    for (std::size_t t = 0; t < count; ++t) {
      auto& step = steps[t];
      auto& executor = *step.executor;
      const float* const input =
          step.target_hidden.empty()
              ? executor.d_feedback_hidden_
              : executor.StageTargetHidden(step.target_hidden);
      if (share_ffn) {
        executor.LaunchBlockAttention(step.input_token, input, step.position,
                                      false);
        rows[t] = executor.d_normed_;
      } else {
        executor.LaunchBlock(step.input_token, input, step.position, false);
        rows[t] = executor.d_feedback_hidden_;
      }
      if (t != 0) {
        CheckDraftBatch(hipEventRecord(scratch.ready[t], executor.stream_),
                        "event record");
      }
    }
    for (std::size_t t = 1; t < count; ++t) {
      CheckDraftBatch(hipStreamWaitEvent(stream, scratch.ready[t], 0),
                      "stream wait");
    }
    if (share_ffn) {
      float* const out = scratch.ffn;
      float* const act = out + count * hidden;
      LaunchMtpGatherRows(rows.data(), count, hidden, scratch.hidden, stream);
      LaunchSharedFfn(layer, scratch.hidden, act, out, count, intermediate,
                      hidden, stream);
      for (std::size_t t = 0; t < count; ++t) {
        auto& executor = *steps[t].executor;
        executor.LaunchBlockOutput(out + t * hidden, stream);
        rows[t] = executor.d_feedback_hidden_;
      }
    }
    LaunchMtpGatherRows(rows.data(), count, hidden, scratch.hidden, stream);
    const auto project = [&](const void* data, float* logits,
                             std::size_t size) {
      if (IsDenseFp5(weights.output.type)) {
        DenseFp5Rows(data, scratch.hidden, logits, count, size, hidden, stream,
                     "batched draft output");
      } else {
        LaunchSharedRowsGEMV(data, weights.output.type, scratch.hidden, logits,
                             count, size, hidden, stream);
      }
    };
    project(weights.output.data, scratch.logits, head_rows);
    if (tail_rows != 0) {
      project(static_cast<const std::uint8_t*>(weights.output.data) +
                  static_cast<std::size_t>(lead.draft_tail_start_) *
                      lead.draft_row_bytes_,
              tail, tail_rows);
    }
    LaunchMtpDraftChoice(scratch.logits, tail, count, head_rows, tail_rows,
                         scratch.tokens, scratch.probabilities, stream);
    for (std::size_t t = 0; t < count; ++t) {
      if (!steps[t].keep_logits) {
        continue;
      }
      float* const logits = steps[t].executor->d_logits_;
      CheckDraftBatch(hipMemcpyAsync(logits, scratch.logits + t * head_rows,
                                     head_rows * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream),
                      "logit copy");
      if (tail_rows != 0) {
        CheckDraftBatch(hipMemcpyAsync(logits + head_rows, tail + t * tail_rows,
                                       tail_rows * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream),
                        "logit copy");
      }
    }
    CheckDraftBatch(hipMemcpyAsync(scratch.host_tokens, scratch.tokens,
                                   count * sizeof(*scratch.tokens),
                                   hipMemcpyDeviceToHost, stream),
                    "result copy");
    CheckDraftBatch(
        hipMemcpyAsync(scratch.host_probabilities, scratch.probabilities,
                       count * sizeof(*scratch.probabilities),
                       hipMemcpyDeviceToHost, stream),
        "result copy");
    // The lead stream waited for the others, so this drains all of them.
    CheckDraftBatch(hipStreamSynchronize(stream), "synchronization");
  } catch (...) {
    // No session may keep queued work: its stream shares scratch with its
    // target pass.
    for (const auto& step : steps) {
      (void)hipStreamSynchronize(step.executor->stream_);
    }
    throw;
  }
  for (std::size_t t = 0; t < count; ++t) {
    auto& executor = *steps[t].executor;
    executor.last_top1_probability_ = scratch.host_probabilities[t];
    steps[t].token = CheckedSampleToken(
        executor.DraftRowToken(scratch.host_tokens[t]), config.vocab_size);
  }
}

void QwenMtpGpuExecutor::ForwardTargetBatch(
    std::span<const tokenization::TokenId> tokens,
    std::span<const float> hidden_rows, std::uint32_t start_pos) {
  const std::size_t batch = tokens.size();
  if (batch == 0 ||
      hidden_rows.size() != batch * model_->GetConfig().hidden_size) {
    throw std::invalid_argument("MTP batched prime inputs are malformed");
  }
  if (start_pos != next_position_ ||
      static_cast<std::size_t>(start_pos) + batch > max_context_) {
    throw std::out_of_range("MTP batched prime positions are not sequential");
  }
  if (batch > kPrimeBatchRows) {
    throw std::out_of_range("MTP batched prime chunk exceeds the scratch");
  }
  const std::size_t hidden_size = model_->GetConfig().hidden_size;
  try {
    for (std::size_t done = 0; done < batch;) {
      const std::size_t count = std::min(kPrimeScratchRows, batch - done);
      ForwardTargetChunk(
          tokens.subspan(done, count),
          hidden_rows.subspan(done * hidden_size, count * hidden_size),
          start_pos + static_cast<std::uint32_t>(done));
      done += count;
    }
  } catch (...) {
    // All or nothing: the callers fall back to the serial prime from
    // start_pos, so no chunk may stay counted.
    if (next_position_ > start_pos) {
      Rewind(start_pos);
    }
    throw;
  }
}

void QwenMtpGpuExecutor::ForwardTargetChunk(
    std::span<const tokenization::TokenId> tokens,
    std::span<const float> hidden_rows, std::uint32_t start_pos) {
  const std::size_t batch = tokens.size();
  const auto& weights = model_->GetWeights();
  const auto& config = weights.config;
  const auto& layer = weights.layer;
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t total_kv =
      static_cast<std::size_t>(config.num_key_value_heads) * max_context_ *
      config.head_dim;
  // d_kv_cache_ is null, so the F32 writes are null too (the kernels
  // null-check each plane); d_kv_cache_ + total_kv must NOT be formed.
  float* const kv_f32_k = KvSinglePlane() ? nullptr : d_kv_cache_;
  float* const kv_f32_v = KvSinglePlane() ? nullptr : d_kv_cache_ + total_kv;
  // KAT-MTP F1: the full-block prime below runs the dense FFN GEMMs.
  // On a MoE block those weights are empty, so it would launch a null-weight
  // GEMM and fault the GPU with seats resident. Refuse before any
  // device work. The caller (PrimeTargetContext) catches this and falls back
  // to the serial prime, which runs the real MoE FFN.
  if (layer.is_moe &&
      ::superroc::core::GetEnv("SUPERROC_MTP_PRIME_FULL") != nullptr) {
    static bool announced_full_moe = false;
    if (!announced_full_moe) {
      announced_full_moe = true;
      std::fprintf(stderr,
                   "mtp-prime path=full refused on a MoE block; using the "
                   "serial prime\n");
    }
    throw std::runtime_error(
        "MTP full-block prime is unsupported on a MoE block");
  }
  switch (weights.token_embedding.type) {
    case core::GgmlType::kBF16:
    case core::GgmlType::kF32:
    case core::GgmlType::kQ4_0:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_K:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kQ4_0_ROCMFP4:  // KAT-MTP: tied trunk embedding
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      break;
    default:
      throw std::runtime_error(
          "MTP batched prime embedding type is unsupported");
  }

  std::vector<std::uint32_t> host_tokens(tokens.begin(), tokens.end());
  // The token vector and the caller's hidden rows outlive both terminal
  // drains. If a launch or allocation throws first, keep the upload sources
  // alive until the stream has finished with them, including partial enqueue.
  struct UploadFence {
    hipStream_t stream;
    bool pending = true;
    ~UploadFence() {
      if (pending)
        (void)hipStreamSynchronize(stream);
    }
  } upload{stream_};
  const auto token_error = hipMemcpyAsync(d_b_tokens_, host_tokens.data(),
                                          batch * sizeof(std::uint32_t),
                                          hipMemcpyHostToDevice, stream_);
  const auto hidden_error = hipMemcpyAsync(d_b_h_, hidden_rows.data(),
                                           hidden_rows.size() * sizeof(float),
                                           hipMemcpyHostToDevice, stream_);
  if (token_error != hipSuccess || hidden_error != hipSuccess) {
    throw std::runtime_error("MTP batched prime upload failed");
  }
  static const bool defer_upload = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_27B_GREEDY_FAST");
    return e && e[0] == '1' && e[1] == '\0';
  }();
  if (!defer_upload || layer.is_moe || config.vocab_size != 248320) {
    if (hipStreamSynchronize(stream_) != hipSuccess)
      throw std::runtime_error("MTP batched prime upload failed");
    upload.pending = false;
  } else {
    static const bool logged = [] {
      std::fprintf(
          stderr,
          "SUPERROC_27B_GREEDY_FAST 1 (defer MTP prime upload fence)\n");
      return true;
    }();
    (void)logged;
  }

  LaunchBatchedEmbeddingLookup(weights.token_embedding.data,
                               weights.token_embedding.type, d_b_tokens_,
                               d_b_embed_, batch, hidden, stream_);
  LaunchMtpFusionNorms(d_b_embed_, d_b_h_,
                       static_cast<const float*>(weights.embedding_norm.data),
                       static_cast<const float*>(weights.hidden_norm.data),
                       d_b_fusion_, batch, hidden, 1.0e-6F, stream_);
  RunPrimeGemm(weights.fusion_projection.data, weights.fusion_projection.type,
               d_b_fusion_, d_b_hidden_, batch, hidden, 2 * hidden, stream_);

  LaunchBatchedRMSNorm(d_b_hidden_,
                       static_cast<const float*>(layer.attn_norm.data),
                       d_b_normed_, nullptr, batch, hidden, 1.0e-6F, stream_);
  // Priming only fills the draft KV. K and V are projections of
  // this fused hidden, taken before attention, so Q, attention, the output
  // projection, and the FFN do not change the cache. Decode runs the full
  // block itself. SUPERROC_MTP_PRIME_FULL=1 keeps the old full block.
  const bool full_block =
      ::superroc::core::GetEnv("SUPERROC_MTP_PRIME_FULL") != nullptr;
  static bool announced = false;
  if (!announced) {
    announced = true;
    std::fprintf(stderr, "mtp-prime path=%s\n",
                 full_block ? "full" : "kv-only");
  }
  RunPrimeGemm(layer.attn_k.data, layer.attn_k.type, d_b_normed_, d_b_k_, batch,
               kv, hidden, stream_);
  RunPrimeGemm(layer.attn_v.data, layer.attn_v.type, d_b_normed_, d_b_v_, batch,
               kv, hidden, stream_);
  if (!full_block) {
    const detail::AttentionSupportParams tiled{
        .batch_size = batch,
        .start_pos = start_pos,
        .max_context = max_context_,
        .num_heads = config.num_attention_heads,
        .num_kv_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .has_k_cache_f16 = true,
        .has_v_cache_f16 = true,
    };
    LaunchBatchedPerHeadRMSNorm(
        d_b_k_, static_cast<const float*>(layer.attn_k_norm.data), d_b_k_,
        batch, config.num_key_value_heads, config.head_dim, 1.0e-6F, stream_);
    LaunchBatchedRoPE(nullptr, d_b_k_, batch, /*num_heads=*/0,
                      config.num_key_value_heads, config.head_dim,
                      config.rotary_dim, start_pos, config.rope_theta, stream_,
                      nullptr);
    if (detail::IsTiledAttentionSupported(tiled)) {
      const bool packed = LaunchPackTiledAttentionKv(
          d_b_k_, d_b_v_, kv_f32_k, kv_f32_v, d_kv_cache_f16_,
          static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv,
          /*layer_idx=*/0, start_pos, batch, max_context_,
          config.num_attention_heads, config.num_key_value_heads,
          config.head_dim, stream_,
          /*sync_prefix=*/start_pos > f16_prefix_packed_);
      if (!packed) {
        throw std::runtime_error("MTP batched prime KV pack shape unsupported");
      }
    } else {
      // KAT-MTP: 2 KV heads. Same bytes WriteKVCacheKernel stores for layer 0.
      static bool announced_general = false;
      if (!announced_general) {
        announced_general = true;
        std::fprintf(stderr, "mtp-prime path=kv-general\n");
      }
      LaunchKatMtpWriteKv(
          d_b_k_, d_b_v_, kv_f32_k, kv_f32_v, d_kv_cache_f16_,
          static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv, start_pos,
          batch, max_context_, config.num_key_value_heads, config.head_dim,
          stream_);
    }
    f16_prefix_packed_ = start_pos + static_cast<std::uint32_t>(batch);
    next_position_ += static_cast<std::uint32_t>(batch);
    // Terminal drain for the KV-only path.
    // Every drafter entry that queues a launch drains before returning.
    if (hipStreamSynchronize(stream_) != hipSuccess) {
      throw std::runtime_error("MTP batched prime completion failed");
    }
    upload.pending = false;
    MaybeFreeQ4Scratch();
    return;
  }
  EnsureFullPrimeScratch();
  LaunchBatchedPerHeadRMSNorm(
      d_b_k_, static_cast<const float*>(layer.attn_k_norm.data), d_b_k_, batch,
      config.num_key_value_heads, config.head_dim, 1.0e-6F, stream_);
  RunPrimeGemm(layer.attn_q.data, layer.attn_q.type, d_b_normed_, d_b_qg_,
               batch, 2 * attention, hidden, stream_);
  LaunchBatchedUnpackQG(d_b_qg_, d_b_q_, d_b_gate_, batch,
                        config.num_attention_heads, config.head_dim, stream_);
  LaunchBatchedPerHeadRMSNorm(
      d_b_q_, static_cast<const float*>(layer.attn_q_norm.data), d_b_q_, batch,
      config.num_attention_heads, config.head_dim, 1.0e-6F, stream_);
  LaunchBatchedRoPE(d_b_q_, d_b_k_, batch, config.num_attention_heads,
                    config.num_key_value_heads, config.head_dim,
                    config.rotary_dim, start_pos, config.rope_theta, stream_,
                    nullptr);
  const bool tiled = LaunchBatchedAttentionTile(
      d_b_q_, d_b_k_, d_b_v_, d_b_gate_, kv_f32_k, kv_f32_v, d_kv_cache_f16_,
      static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv, d_b_context_, 0,
      start_pos, batch, max_context_, config.num_attention_heads,
      config.num_key_value_heads, config.head_dim, stream_);
  if (!tiled) {
    throw std::runtime_error("MTP batched prime attention shape unsupported");
  }
  RunPrimeGemm(layer.attn_output.data, layer.attn_output.type, d_b_context_,
               d_b_attn_out_, batch, hidden, attention, stream_);
  LaunchBatchedResidualAdd(d_b_hidden_, d_b_attn_out_, d_b_hidden_, batch,
                           hidden, stream_);

  LaunchBatchedRMSNorm(d_b_hidden_,
                       static_cast<const float*>(layer.ffn_norm.data),
                       d_b_normed_, nullptr, batch, hidden, 1.0e-6F, stream_);
  RunPrimeGemm(layer.ffn_gate.data, layer.ffn_gate.type, d_b_normed_,
               d_b_ffn_act_, batch, config.intermediate_size, hidden, stream_);
  RunPrimeGemm(layer.ffn_up.data, layer.ffn_up.type, d_b_normed_, d_b_ffn_up_,
               batch, config.intermediate_size, hidden, stream_);
  LaunchBatchedSwiGLUActivation(d_b_ffn_act_, d_b_ffn_up_, d_b_ffn_act_,
                                nullptr, batch * config.intermediate_size,
                                stream_);
  RunPrimeGemm(layer.ffn_down.data, layer.ffn_down.type, d_b_ffn_act_,
               d_b_ffn_out_, batch, hidden, config.intermediate_size, stream_);
  LaunchBatchedResidualAdd(d_b_hidden_, d_b_ffn_out_, d_b_hidden_, batch,
                           hidden, stream_);

  f16_prefix_packed_ = start_pos + static_cast<std::uint32_t>(batch);
  next_position_ += static_cast<std::uint32_t>(batch);
  // Terminal drain, as on the kv-only return above.
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP batched prime completion failed");
  }
  upload.pending = false;
  MaybeFreeQ4Scratch();
}

void QwenMtpGpuExecutor::MaybeFreeQ4Scratch() {
  // SUPERROC_MTP_LEAN=1 implies the free (memory-tight seats).
  static const bool free_q4 = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_MTP_PRIME_FREE_Q4");
    const char* l = ::superroc::core::GetEnv("SUPERROC_MTP_LEAN");
    return (e != nullptr && e[0] == '1') || (l != nullptr && l[0] == '1');
  }();
  if (free_q4 && d_q4_bf16_ != nullptr) {
    // Both ForwardTargetChunk exits drain the stream before returning, so no
    // queued launch reads the image. The next prime regrows it on demand.
    static bool announced = false;
    if (!announced) {
      announced = true;
      std::fprintf(stderr,
                   "MTP prime: freeing Q4_0 scratch after each chunk "
                   "(SUPERROC_MTP_PRIME_FREE_Q4/LEAN)\n");
    }
    (void)hipFree(d_q4_bf16_);
    d_q4_bf16_ = nullptr;
    q4_bf16_elems_ = 0;
  }
}

void QwenMtpGpuExecutor::RunPrimeGemm(const void* weight, core::GgmlType type,
                                      const float* input, float* output,
                                      std::size_t batch, std::size_t rows_out,
                                      std::size_t cols_in, hipStream_t stream) {
  (void)stream;
  if (type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ8_K ||
      type == core::GgmlType::kQ4_0_ROCMFP4 ||
      type == core::GgmlType::kQ4_0_ROCMFP4_FAST) {
    // A prompt chunk reads the weight once per row tile through the target's
    // prefill route. The rows only fill the draft KV, so quantized activations
    // cost no output text. SUPERROC_MTP_PRIME_TILED=0 keeps the eight-row loop.
    static const bool tiled_on = [] {
      const char* e = ::superroc::core::GetEnv("SUPERROC_MTP_PRIME_TILED");
      return e == nullptr || e[0] != '0';
    }();
    if (tiled_on && MtpPrimeTiledShapeOk(type, batch, rows_out, cols_in) &&
        d_b_bf16_ != nullptr &&
        QuantizedActivationBytes(batch, cols_in) <=
            b_bf16_elems_ * sizeof(*d_b_bf16_)) {
      LaunchQuantizeActivationQ8_1FromFp32(input, d_b_bf16_, batch, cols_in,
                                           stream_);
      LaunchBatchedQuantGEMMPreQuantized(type, weight, d_b_bf16_, output, batch,
                                         rows_out, cols_in, stream_);
      return;
    }
    // KAT-MTP: the small-batch Q8 kernel is general for 1..8 rows. Wider
    // prime chunks share a weight read eight rows at a time.
    std::size_t done = 0;
    while (done < batch) {
      const std::size_t rows = std::min<std::size_t>(8, batch - done);
      LaunchBatchedQuantGEMMFp32(type, weight, input + done * cols_in,
                                 output + done * rows_out, rows, rows_out,
                                 cols_in, stream_);
      done += rows;
    }
    return;
  }
  const void* bf16_weight = weight;
  if (type == core::GgmlType::kQ4_0) {
    const std::size_t elements = rows_out * cols_in;
    if (elements > q4_bf16_elems_) {
      // Queued launches may still read the old image.
      if (hipStreamSynchronize(stream_) != hipSuccess) {
        throw std::runtime_error("MTP prime Q4_0 weight scratch sync failed");
      }
      auto* grown = static_cast<std::uint16_t*>(
          detail::AllocateDevice(elements * sizeof(std::uint16_t)));
      if (d_q4_bf16_ != nullptr) {
        (void)hipFree(d_q4_bf16_);
      }
      d_q4_bf16_ = grown;
      q4_bf16_elems_ = elements;
    }
    LaunchDequantQ4_0ToBf16(weight, d_q4_bf16_, elements, stream_);
    bf16_weight = d_q4_bf16_;
  }
  if (batch > 16 && hipblas_ != nullptr && d_b_bf16_ != nullptr &&
      batch * cols_in <= b_bf16_elems_) {
    LaunchFloatToBfloat16(input, d_b_bf16_, batch * cols_in, stream_);
    LaunchHipblasGEMMBF16(hipblas_, bf16_weight, d_b_bf16_, output, batch,
                          rows_out, cols_in, stream_);
    return;
  }
  LaunchExactBf16GEMMFp32SmallBatch(bf16_weight, input, output, batch, rows_out,
                                    cols_in, stream_);
}

std::vector<float> QwenMtpGpuExecutor::CopyKvCacheF32() {
  // M2/M5: the F32 plane does not exist by default; the kv-dump debug path
  // needs it.
  if (d_kv_cache_ == nullptr) {
    throw std::runtime_error(
        "MTP KV F32 export is unavailable with the single F16 plane "
        "(SUPERROC_MTP_KV_ONE=0 restores it)");
  }
  const auto& config = model_->GetConfig();
  const std::size_t total_kv =
      static_cast<std::size_t>(config.num_key_value_heads) * max_context_ *
      config.head_dim;
  std::vector<float> host(2 * total_kv);
  const auto error =
      hipMemcpyAsync(host.data(), d_kv_cache_, host.size() * sizeof(float),
                     hipMemcpyDeviceToHost, stream_);
  if (error != hipSuccess || hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP KV export failed");
  }
  return host;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
