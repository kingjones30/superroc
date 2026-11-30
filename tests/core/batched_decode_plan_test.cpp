// Cross-session batched decode advertisement.
//
// QwenTextRunner::SupportedPlans advertises kBatched widths 2..N only when the
// served family has a real batched decode path. The decision is the pure
// predicate ModelConfig::HasBatchedDecodePath, which this test pins down
// without a GPU: a family either takes QwenGpuExecutor::ForwardTokenBatch
// (only the plain Qwen hybrid chassis) or it must stay on StepDecodeBatch's
// serial per-session loop. Getting this wrong for an Inkling 2 model made
// -j >= 2 enter the Qwen-only path and page-fault the GPU.
#include <iostream>

#include "src/core/model_config.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

}  // namespace

int main() {
  using superroc::core::ModelConfig;

  // The default config is the plain Qwen hybrid chassis: it has the batched
  // decode path.
  Check(ModelConfig{}.HasBatchedDecodePath(), "qwen default has batched path");

  // Inkling 2 has no cross-session batched decode path (it page-faulted).
  {
    ModelConfig c;
    c.inkling2 = true;
    Check(!c.HasBatchedDecodePath(), "inkling2 serial");
  }
  // LFM2 (dense and MoE share the flag) stays serial.
  {
    ModelConfig c;
    c.lfm2 = true;
    Check(!c.HasBatchedDecodePath(), "lfm2 serial");
  }
  // Flint stays serial.
  {
    ModelConfig c;
    c.flint = true;
    Check(!c.HasBatchedDecodePath(), "flint serial");
  }
  // Plain Llama stays serial.
  {
    ModelConfig c;
    c.llama = true;
    Check(!c.HasBatchedDecodePath(), "llama serial");
  }
  // Glimmer's attention-only chassis stays serial.
  {
    ModelConfig c;
    c.attention_only = true;
    Check(!c.HasBatchedDecodePath(), "glimmer serial");
  }
  // Combining an unsupported family with anything else never re-enables it.
  {
    ModelConfig c;
    c.inkling2 = true;
    c.is_moe = true;
    c.expert_count = 128;
    Check(!c.HasBatchedDecodePath(), "inkling2 moe stays serial");
  }
  // The Qwen MoE chassis (KAT) keeps the batched path.
  {
    ModelConfig c;
    c.is_moe = true;
    c.expert_count = 128;
    Check(c.HasBatchedDecodePath(), "qwen moe has batched path");
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
