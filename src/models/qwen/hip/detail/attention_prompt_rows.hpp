#pragma once
// Launch of the prompt attention that keeps each row in one wave
// (kernels/attention_prompt_rows.hip).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace superroc::hip {

struct PromptRowsArgs {
  const float* q = nullptr;     // [batch][heads][head_dim]
  const float* gate = nullptr;  // same shape, or null
  // Packed planes: keys [kv head][key_rows][head_dim], values in 16-key tiles
  // [kv head][value_rows / 16][head_dim][16], both FP16.
  const void* k_packed = nullptr;
  const void* v_packed = nullptr;
  float* out = nullptr;          // [batch][heads][head_dim]
  const float* sinks = nullptr;  // one per query head, or null
  std::uint32_t start_pos = 0;
  std::uint32_t batch = 0;
  std::uint32_t key_rows = 0;
  std::uint32_t value_rows = 0;
  std::uint32_t kv_heads = 0;  // key / value heads in the packed planes
  std::uint32_t heads = 0;     // the model's query heads
  std::uint32_t model_kv_heads = 0;
  std::uint32_t head_dim = 0;
  // Leaves out the one-by-one sums at the causal edge (SUPERROC_ATTN_FASTEDGE).
  bool fast_edge = false;
};

/// SUPERROC_ATTN_ROWS=0 keeps the older kernels, whose output has the same
/// bits. Read once.
[[nodiscard]] inline bool PromptRowsAttentionEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ATTN_ROWS");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
  }();
  return on;
}

/// Whether this kernel has the head layout and is the faster one for a batch.
[[nodiscard]] bool PromptRowsAttentionIsFaster(std::uint32_t heads,
                                               std::uint32_t kv_heads,
                                               std::uint32_t head_dim,
                                               std::uint32_t batch);

/// Computes any batch. False when the head layout is not supported or the
/// launch failed.
[[nodiscard]] bool LaunchPromptRowsAttention(const PromptRowsArgs& args,
                                             hipStream_t stream);

/// The same with keys and values read from the cache of one layer,
/// [position][4 key / value heads][128], FP16, for 32 query heads
/// (attention_prompt_rows_cache.hip). Any batch; false when the launch failed.
/// `half_out` stores the same values rounded to FP16.
[[nodiscard]] bool LaunchPromptRowsCacheAttention(
    const float* q, const void* k_cache, const void* v_cache, void* out,
    const float* sinks, std::uint32_t start_pos, std::uint32_t batch,
    hipStream_t stream, bool half_out = false);

/// The older kernel on the same packed planes (attention_wmma.hip), for tests.
[[nodiscard]] bool LaunchPackedWmmaAttention(const PromptRowsArgs& args,
                                             hipStream_t stream);

}  // namespace superroc::hip
