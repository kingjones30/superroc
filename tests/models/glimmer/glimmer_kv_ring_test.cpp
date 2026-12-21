// Glimmer compact KV ring mapping unit test. CPU only, no model file.
// Exit 0 pass, 1 fail.
#include <cstdint>
#include <iostream>

#include "src/core/model_config.hpp"

namespace {

int fails = 0;

void Expect(bool ok, const char* msg) {
  if (!ok) {
    ++fails;
    std::cerr << "FAIL glimmer_kv_ring_test: " << msg << '\n';
  }
}

superroc::core::ModelConfig GlimmerConfig(std::uint32_t layers) {
  superroc::core::ModelConfig cfg;
  cfg.architecture = "muse-glimmer";
  cfg.attention_only = true;
  cfg.num_layers = layers;
  cfg.swa_window = 2048;
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    // 3 sliding-window (RoPE) layers then 1 full-attention (NoPE) layer.
    cfg.use_rope[layer] = (layer % 4U == 3U) ? 0U : 1U;
  }
  return cfg;
}

}  // namespace

int main() {
  using superroc::core::ModelConfig;
  constexpr std::uint32_t kMaxContext = 32768;
  constexpr std::uint32_t kWindow = 2048;
  const ModelConfig cfg = GlimmerConfig(52);

  Expect(cfg.UsesCompactKvLayout(), "glimmer uses the compact KV layout");

  // Per-layer row geometry and ring flag across the 3-window + 1-full pattern.
  for (std::uint32_t layer = 0; layer < 52; ++layer) {
    const bool sliding = layer % 4U != 3U;
    Expect(cfg.LayerKvRing(layer, kMaxContext) == sliding,
           "sliding layers ring, full layers linear");
    Expect(cfg.LayerKvRows(layer, kMaxContext) ==
               (sliding ? kWindow : kMaxContext),
           "sliding layers hold W rows, full layers hold max_context rows");
    const std::uint32_t rows = cfg.LayerKvRows(layer, kMaxContext);
    for (std::uint32_t pos = 0; pos < 2U * kWindow + 7U; ++pos) {
      const std::uint32_t slot = cfg.LayerKvSlot(layer, pos, kMaxContext);
      if (sliding) {
        Expect(slot == pos % kWindow, "sliding slot = pos % W");
        if (pos >= kWindow && pos < 2U * kWindow) {
          Expect(slot == pos - kWindow, "ring wraps at W");
          Expect(slot < rows, "ring slot stays inside W rows");
        }
      } else {
        Expect(slot == pos, "full-attention slot = pos");
      }
    }
  }
  // Explicit wrap checkpoints at the window edge and beyond.
  Expect(cfg.LayerKvSlot(0, 0U, kMaxContext) == 0U, "pos 0 -> slot 0");
  Expect(cfg.LayerKvSlot(0, 2047U, kMaxContext) == 2047U,
         "pos W-1 -> slot W-1");
  Expect(cfg.LayerKvSlot(0, 2048U, kMaxContext) == 0U,
         "pos W -> slot 0 (wrap)");
  Expect(cfg.LayerKvSlot(0, 2049U, kMaxContext) == 1U, "pos W+1 -> slot 1");
  Expect(cfg.LayerKvSlot(0, 4096U, kMaxContext) == 0U,
         "pos 2W -> slot 0 (second wrap)");
  Expect(cfg.LayerKvSlot(0, 100000U, kMaxContext) == (100000U % kWindow),
         "large pos maps by pos % W");
  // Full-attention layers keep every position linearly.
  Expect(cfg.LayerKvRows(3, kMaxContext) == kMaxContext, "layer 3 full rows");
  Expect(cfg.LayerKvRing(3, kMaxContext) == false, "layer 3 not ring");
  Expect(cfg.LayerKvSlot(3, 2048U, kMaxContext) == 2048U,
         "full layer keeps position W");
  Expect(cfg.LayerKvSlot(3, 32767U, kMaxContext) == 32767U,
         "full layer keeps position max_context - 1");

  // When the context does not exceed the window, a sliding layer needs only
  // max_context rows and is addressed linearly (no wrap is reachable).
  for (std::uint32_t layer = 0; layer < 52; ++layer) {
    const std::uint32_t small = 1024;
    Expect(cfg.LayerKvRows(layer, small) == small, "small context rows");
    Expect(!cfg.LayerKvRing(layer, small), "small context is linear");
  }

  // Non-Glimmer models sharing the arena keep max_context rows and linear
  // addressing even if a sliding window is present in the config.
  ModelConfig other;
  other.architecture = "another-engine";
  other.attention_only = false;
  other.swa_window = kWindow;
  other.use_rope[0] = 1U;
  other.use_rope[3] = 0U;
  for (std::uint32_t layer = 0; layer < 8; ++layer) {
    Expect(other.LayerKvRows(layer, kMaxContext) == kMaxContext,
           "non-attention-only keeps max_context rows");
    Expect(!other.LayerKvRing(layer, kMaxContext),
           "non-attention-only stays linear");
  }

  if (fails != 0) {
    std::cerr << "FAIL glimmer_kv_ring_test: " << fails << " failures\n";
    return 1;
  }
  std::cout << "PASS glimmer_kv_ring_test\n";
  return 0;
}
