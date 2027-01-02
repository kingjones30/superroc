#if defined(ENGINE_ENABLE_HIP)
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"  // GLIMMER
#include "src/models/inkling2/vision/image_rows.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/detail/verify_debug.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace superroc::hip {

tokenization::TokenId QwenGpuExecutor::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  CheckReset();
  if (pos >= arena_.GetMaxContext()) {
    throw std::length_error("token position exceeds the GPU context length");
  }
  const DirectStep step(arena_.stream);

  if (replaying_ssm_state_ && !compute_logits) {
    // LFM2 has no DeltaNet replay log: its committed rows are re-run
    // through the real decode step so the short-conv state advances.
    if (!weights_.config.lfm2 && arena_.CanReplaySsmPosition(pos)) {
      if (!arena_.KeepLoggedRows(pos, 1))
        ReplaySsmState(pos);
      return 0;
    }
    replaying_ssm_state_ = false;
    arena_.DisableSsmReplayCapture();
  } else if (replaying_ssm_state_) {
    replaying_ssm_state_ = false;
    arena_.DisableSsmReplayCapture();
  }

  arena_.MarkSsmReplayPosition(pos);
  last_hidden_offset_ = 0;
  // A step is not a prompt pass: a row of the one before is gone.
  prompt_pass_rows_ = 0;
  prompt_pass_first_ = 0;
  const auto& config = weights_.config;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool use_split_k_decode = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, config.num_attention_heads, config.num_key_value_heads,
      config.head_dim);
  // One recurrent pass per step. Its buffers are part of the graph key below
  // because the captured launches bake the state pointers.
  std::optional<RecurrentLogPass> logged;
  QwenRecurrentStateIo recurrent_state;
  if (LogsRecurrence(1, arena_.stream))
    logged = arena_.BeginRecurrentLogPass(pos, 1, arena_.stream);
  else
    recurrent_state = arena_.BeginRecurrentWrite();

  auto scratch = arena_.GetScratchView();
  auto* d_out_token = scratch.decode.sampled_token.data();

  // Copy token_id and pos to GPU device memory. A ringed Flint window
  // layer reads its slot from the slot buffer staged beside the positions.
  const std::uint32_t in_params[2] = {token_id, pos};
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(), in_params,
                           sizeof(in_params), hipMemcpyHostToDevice,
                           arena_.stream));
  if (arena_.FlintRingHalf() != 0U) {
    const std::uint32_t slot = arena_.FlintRingSlot(pos);
    HIP_CHECK(hipMemcpyAsync(arena_.d_flint_ring_slot, &slot, sizeof(slot),
                             hipMemcpyHostToDevice, arena_.stream));
  }

  // The step then leaves the head's input in `normed` and the two-stage head
  // follows it, outside of a captured graph.
  const bool two_stage = compute_logits && WantsTwoStageHead();
  if (compute_logits)
    last_kept_.Clear();
  const detail::DeferOutputHead defer(arena_, two_stage);
  const auto run_two_stage_head = [&]() -> tokenization::TokenId {
    const HeadPart part{this, 1};
    tokenization::TokenId token = 0;
    const float* input = config.inkling2 ? arena_.GetInkling2Scratch().normed
                                         : scratch.decode.normed.data();
    if (RunTwoStageHead({&part, 1}, false, input, {&token, 1}, arena_.stream))
      return token;
    two_stage_->Whole(input, LastLogits(), arena_.stream);
    LaunchBatchedGPUArgmax(LastLogits(), d_out_token, 1,
                           config.inkling2 && config.vocab_size_unpadded != 0
                               ? config.vocab_size_unpadded
                               : config.vocab_size,
                           scratch.ffn.out, arena_.stream);
    HIP_CHECK(hipMemcpyAsync(&token, d_out_token, sizeof(token),
                             hipMemcpyDeviceToHost, arena_.stream));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    return CheckedSampleToken(token, config.vocab_size);
  };

  // GLIMMER: host audit can throw. Do not capture this path in a HIP graph.
  // AUTO changes the launch grid (n_splits) with the live context, but
  // the graph key (BuildGraphCaptureKey + recurrent identity) does not carry
  // the split count and HipGraphDecodeExecutor captures only once
  // (capture_attempted_), so a captured 16-split graph would replay at 128
  // splits. No re-capture / split-keying path exists: capture is OFF when
  // AUTO is on (eager split-K still applies the per-pos counts).
  // With SUPERROC_FLINT_GRAPH_AUTO=1, Flint+split-K+AUTO keeps four
  // executors keyed by the full-layer split count, so the graph path stays
  // on under AUTO.
  const bool flint_graph_auto = config.flint && FlintGraphAutoEnabled() &&
                                FlintGraphEnabled() && FlintSplitKEnabled() &&
                                FlintSplitsAutoEnabled();
  // Stock expert formats read the routed ids back on the host and wait for
  // the stream inside the step, which a capture cannot record: those models
  // run the step eager.
  bool flint_stock_experts = false;
  if (config.flint) {
    for (const auto& layer : weights_.layers) {
      flint_stock_experts =
          flint_stock_experts || (layer.is_moe && layer.moe_kquant);
    }
  }
  const bool flint_eager_only =
      config.flint &&
      (flint_stock_experts || !FlintGraphEnabled() || !FlintSplitKEnabled() ||
       (FlintSplitsAutoEnabled() && !FlintGraphAutoEnabled()));
  if (cpu_prefix_ || config.attention_only || config.lfm2 || flint_eager_only ||
      config.cohere2moe || config.llama || config.inkling2) {
    const float* step_row = nullptr;
    if (config.inkling2) {
      step_row = inkling_step_row_;
      inkling_step_row_ = nullptr;
      // An image position needs its image row, here as in the prompt pass.
      const std::uint32_t handed[1] = {pos};
      if (const std::string coverage =
              models::inkling2::vision::ImageCoverageError(
                  inkling_image_positions_, pos, 1,
                  std::span<const std::uint32_t>(handed, 0),
                  step_row != nullptr);
          !coverage.empty()) {
        throw std::runtime_error(coverage);
      }
    }
    ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos, compute_logits,
                      recurrent_state, &vision_input_, step_row,
                      cpu_prefix_.get());
    if (!compute_logits) {
      return 0;
    }
    if (two_stage)
      return run_two_stage_head();
    std::uint32_t next_token_id = 0;
    // INKLING2: the loop step argmaxes into its own scratch, not the shared
    // decode slot this branch otherwise reads.
    const void* sampled =
        config.inkling2
            ? static_cast<const void*>(arena_.GetInkling2Scratch().sampled)
            : static_cast<const void*>(d_out_token);
    HIP_CHECK(hipMemcpyAsync(&next_token_id, sampled, sizeof(std::uint32_t),
                             hipMemcpyDeviceToHost, arena_.stream));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    return CheckedSampleToken(next_token_id, config.vocab_size);
  }

  EmitDecodeRouteTelemetry(weights_, policy_);
  auto graph_key = graph_key_;
  const auto target_layers = arena_.GetTargetLayerCapture();
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, target_layers.size());
  for (const auto layer : target_layers) {
    graph_key.workload_identity =
        ExtendQwenGraphWorkloadIdentity(graph_key.workload_identity, layer);
  }
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, arena_.RecurrentIoIdentity());
  if (two_stage) {
    graph_key.workload_identity =
        ExtendQwenGraphWorkloadIdentity(graph_key.workload_identity, 1);
  }
  // Fold the full-layer split count into the key so each split class
  // captures its own grid; non-AUTO paths use [0] exactly as the old
  // single executor.
  std::size_t graph_idx = 0;
  if (flint_graph_auto) {
    const std::uint32_t flint_splits = FlintSplitsFullForPos(pos);
    graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
        graph_key.workload_identity, flint_splits);
    graph_idx = FlintGraphAutoIndex(flint_splits);
  }
  auto& graph_executor = graph_executors_[graph_idx];
  const QwenGraphRejection graph_rejections = ResolveQwenGraphRejections(
      compute_logits, use_split_k_decode,
      graph_executor.IsEnabled() &&
          pos >= vision_input_.layout().PrefixLength());
  detail::EmitQwenGraphEligibility(
      graph_key.execution_identity, graph_key.workload_identity,
      static_cast<std::uint32_t>(graph_rejections));

  const auto launch_captured_graph = [&]() {
    if (!graph_executor.Launch(arena_.stream, graph_key)) {
      graph_executor.Reset();
      throw std::runtime_error(
          "Qwen HIP graph launch failed; captured graph was invalidated");
    }
  };

  // KAT: qwen35moe decode stays eager. hipGraph capture is invalidated by
  // the rocm_fp4 quant slot first hipMalloc and by the expert-scratch
  // growth, and a throw inside TryCapture skips the eager retry.
  // The stage snapshots synchronize the stream, which is
  // illegal inside a capture, so a debug run stays eager and says so once.
  const bool verify_debug_no_capture =
      detail::VerifyDebugEnabled() &&
      graph_rejections == QwenGraphRejection::kNone && !config.is_moe;
  if (verify_debug_no_capture) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(
          stderr,
          "SUPERROC_VERIFY_DEBUG=1: HIP graph capture disabled for this "
          "run (dense decode runs eager).\n");
    }
  }
  const RecurrentLogPass* const log_pass = logged ? &*logged : nullptr;
  if (graph_rejections == QwenGraphRejection::kNone &&
      (!config.is_moe || config.flint) && !detail::VerifyDebugEnabled()) {
    // A captured step reads there where its recurrent state stands.
    std::optional<RecurrentLogPass> recorded = logged;
    if (recorded) {
      recorded->live = arena_.RecurrentPlaceOnGpu();
      HIP_CHECK(hipMemcpyAsync(arena_.RecurrentPlaceOnGpu(), &recorded->place,
                               sizeof(recorded->place), hipMemcpyHostToDevice,
                               arena_.stream));
    }
    if (graph_executor.IsCapturedFor(graph_key)) {
      launch_captured_graph();
    } else {
      // Target feature taps change the captured copy operations.
      if (graph_executor.IsCaptured())
        graph_executor.Reset();
      const bool ok =
          graph_executor.TryCapture(arena_.stream, graph_key, [&]() {
            ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos,
                              compute_logits, recurrent_state, &vision_input_,
                              nullptr, nullptr,
                              recorded ? &*recorded : nullptr);
          });
      if (ok) {
        launch_captured_graph();
      } else {
        // Capture failed for this executor: disable it (the
        // failure mode would recur on every later token of it) and warn
        // once per executor.
        graph_executor.Disable();
        static bool warned[4] = {false, false, false, false};
        if (!warned[graph_idx]) {
          warned[graph_idx] = true;
          std::fprintf(stderr,
                       "Super ROC: HIP graph capture failed; decode continues "
                       "eager for this session.\n");
        }
        ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos,
                          compute_logits, recurrent_state, &vision_input_,
                          nullptr, nullptr, log_pass);
      }
    }
  } else {
    ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos, compute_logits,
                      recurrent_state, &vision_input_, nullptr, nullptr,
                      log_pass);
  }

  if (!compute_logits) {
    return 0;
  }
  if (two_stage)
    return run_two_stage_head();

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));

  return CheckedSampleToken(next_token_id, config.vocab_size);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
