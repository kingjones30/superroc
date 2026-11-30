// One Inkling 2 decode token at position SUPERROC_INK_PROFILE (default 512).
// Positions 0..pos-1 fill the cache with token id 1 (prompt path). The measured
// step is the decode step at `pos` (compute_logits on, so the head includes the
// argmax). Exit 0 measured, 1 fail, 77 skipped when SUPERROC_INK_GGUF is unset.
// SUPERROC_INK_DUMP is cleared so the debug probe kernels stay off.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/hip/executor.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_profile_token built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;

int main(int argc, const char* const* argv) {
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP inkling2_profile_token: SUPERROC_INK_GGUF is unset\n";
    return 77;
  }
  unsetenv("SUPERROC_INK_DUMP");
  unsetenv("SUPERROC_INK_DUMP_ALL");
  const char* pos_env = std::getenv("SUPERROC_INK_PROFILE");
  int pos = 512;
  if (pos_env != nullptr && pos_env[0] != '\0') {
    pos = std::atoi(pos_env);
  }
  // SUPERROC_INK_CTX sets the executor context (default 1024); the profiled
  // position must be inside it.
  int ctx = 1024;
  if (const char* ctx_env = std::getenv("SUPERROC_INK_CTX");
      ctx_env != nullptr && ctx_env[0] != '\0') {
    ctx = std::atoi(ctx_env);
  }
  if (ctx < 2 || pos < 1 || pos >= ctx) {
    std::cerr << "FAIL inkling2_profile_token: position " << pos
              << " is outside 1.." << (ctx - 1) << " (SUPERROC_INK_CTX=" << ctx
              << ")\n";
    return 1;
  }
  const std::string pos_text = std::to_string(pos);
  setenv("SUPERROC_INK_PROFILE", pos_text.c_str(), 1);

  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model_env, &error);
    if (owner == nullptr) {
      throw std::runtime_error(error);
    }
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    if (shared == nullptr) {
      throw std::runtime_error(error);
    }
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    auto executor = superroc::hip::QwenGpuExecutor::Create(
        shared, &error, static_cast<std::uint32_t>(ctx), policy);
    if (executor == nullptr) {
      throw std::runtime_error(error);
    }
    const auto& config = executor->GetConfig();
    if (!config.inkling2) {
      throw std::runtime_error("model is not inkling2");
    }
    const auto walk = superroc::models::inkling2::WalkOrder(config);
    int swa_slots = 0;
    int full_slots = 0;
    int loop_slots = 0;
    for (const auto& entry : walk) {
      if (config.LayerIsInklingSwa(entry.physical)) {
        ++swa_slots;
      } else {
        ++full_slots;
      }
      if (entry.pass >= 1) {
        ++loop_slots;
      }
    }
    std::cout << "INKFUSE_PROFILE config layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount() << " walk=" << walk.count
              << " hidden=" << config.hidden_size
              << " heads=" << config.num_attention_heads
              << " kv_heads=" << config.num_key_value_heads
              << " head_dim=" << config.head_dim
              << " experts=" << config.expert_count
              << " used=" << config.expert_used_count
              << " expert_ff=" << config.expert_feed_forward_length
              << " conv_width=" << config.conv_width
              << " rel_extent=" << config.relative_extent
              << " rel_dims=" << config.relative_dims
              << " loop=" << config.loop_start << ".." << config.loop_end
              << " x" << config.loop_count
              << " gate_rank=" << config.loop_gate_rank
              << " mix_block=" << config.mix_block_size
              << " swa_window=" << config.swa_window
              << " swa_slots=" << swa_slots << " full_slots=" << full_slots
              << " loop_slots=" << loop_slots << " vocab=" << config.vocab_size
              << " unpadded=" << config.vocab_size_unpadded
              << " softcap=" << config.final_softcap << " pos=" << pos
              << " context=" << ctx << " kv=fp32\n";
    std::cout << std::flush;
    // Positions 0..pos-1 through the prompt path (batched by default), then
    // the profiled position as one decode step (the batched prompt pass never
    // runs the decode step, so profiling inside it would measure nothing).
    std::vector<superroc::tokenization::TokenId> tokens(
        static_cast<std::size_t>(pos), 1);
    (void)executor->ForwardPromptBatch(tokens, 0, false);
    const auto next =
        executor->ForwardToken(1, static_cast<std::uint32_t>(pos), true);
    std::cout << "INKFUSE_PROFILE next_token=" << next << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL inkling2_profile_token: " << ex.what() << "\n";
    return 1;
  }
}

#endif
