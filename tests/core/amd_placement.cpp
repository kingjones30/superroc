#include <array>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>

#include "src/cli/device_gate.hpp"
#include "src/core/hip/layer_placement.hpp"
#include "src/models/qwen/hip/detail/visit_weights.hpp"
#include "src/models/qwen/state.hpp"

using namespace superroc::hip::placement;
static void Require(bool value) {
  if (!value)
    throw std::runtime_error("unexpected layer placement");
}
template<typename F>
void Reject(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("accepted invalid placement");
}
static void Inventory() {
  using namespace superroc;
  models::QwenModelWeights w;
  w.layers.resize(1);
  w.mtp.emplace();
  std::set<const models::QwenTensorRef*> seen;
  Require(hip::VisitWeights(w, [&](auto& tensor, std::size_t group) {
    Require(group <= 1 && seen.insert(&tensor).second);
    if (&tensor == &w.layers[0].ffn_gate_inp_shexp)
      Require(group == 0);
    if (&tensor == &w.mtp->attn_qkv)
      Require(group == 1);
    return true;
  }));
  // 59 single fields (two are a stock file's per-expert output scales),
  // 3 arrays of 4, plus the five global references.
  Require(seen.size() == 2 * (59 + 3 * 4) + 5);
  Require(seen.count(&w.layers[0].ffn_gate_inp_shexp) &&
          seen.count(&w.mtp->attn_qkv));
  const auto& cw = w;
  for (auto* expected : seen)
    Require(!hip::VisitWeights(
        cw, [expected](const auto& t, std::size_t) { return &t != expected; }));
}
static void DeviceGate() {
  using superroc::cli::NeedsMatchingDevice;
  using Args2 = std::array<const char*, 2>;
  using Args3 = std::array<const char*, 3>;
  using Args4 = std::array<const char*, 4>;
  Require(NeedsMatchingDevice(Args3{"prompt", "-m", "x.gguf"}));
  Require(NeedsMatchingDevice(Args4{"serve", "llm", "-m", "x.gguf"}));
  // Work that needs no GPU runs on any machine.
  Require(!NeedsMatchingDevice(Args3{"serve", "asr", "--help"}));
  Require(!NeedsMatchingDevice(Args4{"serve", "--port", "0", "--help"}));
  Require(!NeedsMatchingDevice(Args2{"bench", "-h"}));
  Require(!NeedsMatchingDevice(Args3{"prompt", "--cpu", "hello"}));
  Require(!NeedsMatchingDevice(Args3{"eval", "--url", "http://x"}));
  Require(!NeedsMatchingDevice(Args2{"recipe", "x.gguf"}));
  Require(!NeedsMatchingDevice({}));
}
static void CarvedDeviceHeap() {
  using superroc::core::GgufMappedRegion;
  constexpr auto GiB = 1024 * MiB;
  std::array<GgufMappedRegion, 2> regions{GgufMappedRegion{.size = 10 * GiB},
                                          GgufMappedRegion{.size = 5 * GiB}};
  auto prefer = [&](std::size_t host, std::size_t free) {
    return PreferDeviceCopies(regions, host, free);
  };
  Require(prefer(31 * GiB, 90 * GiB));
  Require(!prefer(124 * GiB, 62 * GiB));
  Require(!prefer(31 * GiB, 31 * GiB));
  Require(!prefer(0, 90 * GiB) && !prefer(31 * GiB, 0));
  Require(prefer(31 * GiB, 46 * GiB));
  Require(!prefer(31 * GiB, 46 * GiB - 1));
  Require(prefer(2 * GiB, 20 * GiB));
  Require(!prefer(2 * GiB, 20 * GiB - 2));
  regions[1].size = Unlimited;
  Require(!prefer(31 * GiB, 90 * GiB));
  regions[1].anonymous = true;
  Require(prefer(31 * GiB, 41 * GiB));
  regions[0].size = 0;
  Require(!prefer(31 * GiB, 41 * GiB));
  regions[0].anonymous = true;
  Require(!prefer(31 * GiB, 41 * GiB));
}
int main() {
  CarvedDeviceHeap();
  DeviceGate();
  Inventory();
  Require(Align(0) == 0 && Align(1) == 256 && Align(257) == 512);
  Require(Supported("qwen35") && Supported("lfm2") && Supported("flint"));
  Require(!Supported("gemma4") && !Supported("invalid"));
  // Automatic sizing is a preference; a budget or a layer count is not.
  Require(!Requested() && !AutomaticOnly());
  setenv("SUPERROC_WEIGHT_MIB", "auto", 1);
  Require(Requested() && AutomaticOnly());
  setenv("SUPERROC_GPU_LAYERS", "4", 1);
  Require(!AutomaticOnly());
  unsetenv("SUPERROC_GPU_LAYERS");
  setenv("SUPERROC_WEIGHT_MIB", "2048", 1);
  Require(Requested() && !AutomaticOnly());
  unsetenv("SUPERROC_WEIGHT_MIB");
  Require(Budget("auto", 16 * 1024 * MiB) == 12 * 1024 * MiB);
  Require(Budget("auto", 512 * MiB) == 0 && Budget("0", 100) == 0);
  for (const char* text :
       {"-1", "+1", "2g", "1.5", "", "   ", "18446744073709551616"})
    Reject([&] { (void)Number(text); });
  Reject([] { (void)Budget("18446744073709551614", Unlimited); });
  Reject([] { (void)Align(Unlimited); });
  Reject([] { (void)Choose({1, 2}, 1, 2, 0, 99); });
  Reject([] { (void)Choose({1, 2}, 1, 0, 3, 99); });
  Reject([] { (void)Choose({2, 3}, 1, 0, 2, 4); });
  Reject([] { (void)Choose({Unlimited, 1}, 0, 0, 0, Unlimited); });
  const auto exact = Choose({2, 3}, 1, 0, 2, 5);
  Require(exact.first_gpu == 0 && !exact.shared_on_gpu &&
          exact.gpu_bytes == 5 && exact.mapped_bytes == 1);
  const auto both = Choose({2, 3}, 1, 0, 2, 6);
  Require(both.shared_on_gpu && both.gpu_bytes == 6 && !both.mapped_bytes);
  auto a = Choose({0, 0, 3, 4}, 2, 2, Unlimited, 6);
  Require(a.first_gpu == 3 && a.gpu_bytes == 6 && a.mapped_bytes == 3);
  auto b = Choose({1, 2}, 10, 0, Unlimited, 3);
  Require(!b.shared_on_gpu && b.first_gpu == 0 && b.mapped_bytes == 10);
  auto c = Choose({1, 2}, 10, 0, 0, 100);
  Require(c.first_gpu == 2 && !c.gpu_bytes && c.mapped_bytes == 13);
  const auto larger = Choose({600, 600}, 700, 0, Unlimited, 1200);
  Require(larger.first_gpu == 0 && !larger.shared_on_gpu &&
          larger.gpu_bytes == 1200 && larger.mapped_bytes == 700);
  const auto no_block = Choose({600}, 400, 0, Unlimited, 500);
  Require(no_block.first_gpu == 1 && !no_block.shared_on_gpu &&
          !no_block.gpu_bytes && no_block.mapped_bytes == 1000);
  // Whole-layer suffix, including highly nonuniform expert blocks.
  const std::vector<std::size_t> layers{2, 12, 7, 30, 1};
  auto last_first = layers.size();
  for (std::size_t budget = 0; budget <= 100; ++budget) {
    for (std::size_t count = 0, need = 0; count <= layers.size(); ++count) {
      if (count)
        need += layers[layers.size() - count];
      if (need > budget) {
        Reject([&] { (void)Choose(layers, 9, 0, count, budget); });
      } else {
        auto fixed = Choose(layers, 9, 0, count, budget);
        Require(fixed.first_gpu == layers.size() - count);
        Require(fixed.shared_on_gpu == (count && need + 9 <= budget));
        Require(fixed.gpu_bytes == need + (fixed.shared_on_gpu ? 9 : 0));
        Require(fixed.gpu_bytes + fixed.mapped_bytes == 61);
      }
    }
    auto p = Choose(layers, 9, 0, Unlimited, budget);
    std::size_t local = p.shared_on_gpu ? 9 : 0;
    for (auto i = p.first_gpu; i < layers.size(); ++i)
      local += layers[i];
    Require(local == p.gpu_bytes && local <= budget &&
            local + p.mapped_bytes == 61);
    Require(p.first_gpu <= last_first);
    last_first = p.first_gpu;
    const auto suffix = local - (p.shared_on_gpu ? 9 : 0);
    Require(p.shared_on_gpu ==
            (p.first_gpu < layers.size() && suffix + 9 <= budget));
    if (p.first_gpu)
      Require(suffix + layers[p.first_gpu - 1] > budget);
  }
  std::cout << "PASS layer placement, limits, arithmetic, invalid input and "
               "101 budgets\n";
}
