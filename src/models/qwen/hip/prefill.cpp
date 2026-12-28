#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace superroc::hip {
void QwenGpuExecutor::CheckPrefillCancellation() const {
  if (cancellation_check_ && cancellation_check_())
    throw std::runtime_error("Qwen prefill cancelled");
}

void QwenGpuExecutor::PrefillLayerCheckpoint(std::uint32_t layer) {
  CheckPrefillCancellation();
  // Keep one four-layer group ahead of the GPU. Without backpressure, AR
  // can enqueue the whole prompt before the client disconnects; checking
  // cancellation on the host then cannot stop seconds of abandoned work.
  if (!cancellation_check_ || layer == 0 || layer % 4 != 0)
    return;
  for (auto& event : prefill_events_) {
    if (!event)
      HIP_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  }
  const auto slot = (layer / 4 - 1) % prefill_events_.size();
  HIP_CHECK(hipEventRecord(prefill_events_[slot], arena_.stream));
  if (layer < 8)
    return;
  hipError_t status;
  while ((status = hipEventQuery(prefill_events_[1 - slot])) ==
         hipErrorNotReady) {
    CheckPrefillCancellation();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  HIP_CHECK(status);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptBatch(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  CheckPrefillCancellation();
  if (prompt_tokens.empty()) {
    return 0;
  }
  if (compute_logits)
    last_kept_.Clear();
  // A row of an earlier pass is gone: asking for one now must throw.
  prompt_pass_rows_ = 0;
  prompt_pass_first_ = 0;
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  if (capture_prompt_hidden_) {
    h_prompt_hidden_.clear();
    const std::size_t captured_layers =
        std::max<std::size_t>(arena_.GetTargetLayerCapture().size(), 1U);
    h_prompt_hidden_.reserve(prompt_tokens.size() * captured_layers *
                             weights_.config.hidden_size);
  }

  const std::size_t end_pos =
      static_cast<std::size_t>(start_pos) + prompt_tokens.size();
  if (end_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }

  // Long-prompt prefill: size the persistent WMMA packed-KV workspace for
  // this prompt before the first chunk (a mid-prompt grow would wipe the
  // packed prefix). Chassis models only; the other families dispatch to
  // their own prefill paths. A failed allocation keeps the transient
  // whole-prefix pack of every chunk.
  {
    const auto& route = weights_.config;
    if (!route.attention_only && !route.lfm2 && !route.flint &&
        !route.inkling2 && !route.llama) {
      (void)arena_.EnsureWmmaPackedWorkspace(
          static_cast<std::uint32_t>(end_pos));
    }
  }

  // KAT: chunk limit is the arena batch. A one-token probe was not the fix.
  const std::size_t chunk_limit = GetPromptPassRows();

  tokenization::TokenId next_token = 0;
  try {
    std::size_t offset = 0;
    while (offset < prompt_tokens.size()) {
      CheckPrefillCancellation();
      const auto rest = prompt_tokens.subspan(offset);
      const std::uint32_t position =
          start_pos + static_cast<std::uint32_t>(offset);
      const std::size_t first = PairedFirstRows(rest.size(), position);
      std::size_t rows = std::min(first + chunk_limit, rest.size());
      if (first == 0) {
        // The pass that ends the prompt takes up to what the arena holds.
        rows = rest.size() <= arena_.GetMaxBatch() ? rest.size() : chunk_limit;
        rows = GlimmerPairableRows(rows, position);
      }
      const bool logits = compute_logits && rows == rest.size();
      next_token =
          first != 0
              ? ForwardPromptPair(rest.first(rows), first, position, logits)
              : ForwardPromptChunk(rest.first(rows), position, logits);
      offset += rows;
    }
  } catch (...) {
    (void)hipStreamSynchronize(arena_.stream);
    throw;
  }
  // The caller may run another session next. Its stream is not ordered behind
  // this one, but both use the same expert and workspace scratch, so nothing
  // of this prompt may still be queued. That holds after a cancellation too.
  if (!compute_logits)
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return next_token;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
