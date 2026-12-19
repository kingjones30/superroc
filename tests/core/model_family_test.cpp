// The model-family registry table.
#include "src/core/model_family.hpp"

#include <cstdlib>
#include <iostream>
#include <optional>
#include <string_view>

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
  using superroc::core::FindModelFamily;
  using superroc::core::IsModelFamily;
  using superroc::core::ModelFamilyArch;
  using superroc::core::ModelFamilyId;

  // Every exact family resolves to itself and spells its arch once.
  Check(IsModelFamily("qwen35moe", ModelFamilyId::kQwen35Moe), "qwen35moe");
  Check(IsModelFamily("qwen4exp", ModelFamilyId::kQwen4Exp), "qwen4exp");
  Check(IsModelFamily("deepseek4", ModelFamilyId::kDeepSeek4), "deepseek4");
  Check(IsModelFamily("bailingmoe3", ModelFamilyId::kBailingMoe3),
        "bailingmoe3");
  Check(IsModelFamily("muse-glimmer", ModelFamilyId::kMuseGlimmer),
        "muse-glimmer");
  Check(IsModelFamily("lfm2moe", ModelFamilyId::kLfm2Moe), "lfm2moe");
  Check(IsModelFamily("flint", ModelFamilyId::kFlint), "flint");
  Check(ModelFamilyArch(ModelFamilyId::kFlint) == "flint", "arch flint");
  Check(!IsModelFamily("flint", ModelFamilyId::kQwen35),
        "flint is not the qwen prefix");
  Check(ModelFamilyArch(ModelFamilyId::kLfm2Moe) == "lfm2moe", "arch lfm2moe");
  Check(ModelFamilyArch(ModelFamilyId::kQwen4Exp) == "qwen4exp",
        "arch qwen4exp");
  Check(ModelFamilyArch(ModelFamilyId::kQwen35Moe) == "qwen35moe",
        "arch qwen35moe");
  Check(ModelFamilyArch(ModelFamilyId::kQwen35).empty(),
        "prefix family has no canonical arch");

  // The old server gate accepted every arch that starts with "qwen".
  Check(IsModelFamily("qwen35", ModelFamilyId::kQwen35), "qwen35");
  Check(IsModelFamily("qwen3", ModelFamilyId::kQwen35), "qwen3 prefix");
  Check(IsModelFamily("qwen2", ModelFamilyId::kQwen35), "qwen2 prefix");
  // Exact entries win over the prefix entry.
  Check(!IsModelFamily("qwen35moe", ModelFamilyId::kQwen35),
        "qwen35moe is not the prefix family");
  Check(!IsModelFamily("qwen4exp", ModelFamilyId::kQwen35),
        "qwen4exp is not the prefix family");

  // Unknown and empty fail closed; near misses do not match.
  Check(FindModelFamily("") == nullptr, "empty");
  Check(IsModelFamily("llama", ModelFamilyId::kLlama), "llama");
  Check(ModelFamilyArch(ModelFamilyId::kLlama) == "llama", "arch llama");
  Check(!IsModelFamily("llama", ModelFamilyId::kQwen35),
        "llama is not the qwen prefix");
  Check(IsModelFamily("lfm2", ModelFamilyId::kLfm2), "lfm2 dense");
  Check(!IsModelFamily("lfm2", ModelFamilyId::kLfm2Moe), "lfm2 is not lfm2moe");
  Check(superroc::core::IsLfm2Family("lfm2") &&
            superroc::core::IsLfm2Family("lfm2moe") &&
            !superroc::core::IsLfm2Family("qwen35"),
        "lfm2 family");
  Check(ModelFamilyArch(ModelFamilyId::kLfm2) == "lfm2", "arch lfm2");
  Check(FindModelFamily("Qwen35") == nullptr, "case sensitive");
  Check(FindModelFamily("deepseek4x") == nullptr, "no suffix match");

  // A missing metadata value reaches the registry as "": no family.
  Check(!IsModelFamily(std::optional<std::string_view>{}.value_or(""),
                       ModelFamilyId::kLfm2Moe),
        "missing arch");

  // The server refusal texts are byte-identical to the pre-registry ones.
  const auto* glimmer = FindModelFamily("muse-glimmer");
  const auto* lfm2 = FindModelFamily("lfm2moe");
  const auto* kat = FindModelFamily("qwen35moe");
  // Muse-Glimmer vision is wired through the clip projector sidecar, so the
  // blanket refusal is empty like the other supported-vision families.
  Check(glimmer != nullptr && glimmer->vision_refusal.empty(),
        "glimmer vision text");
  Check(glimmer != nullptr && glimmer->speculative_refusal.empty(),
        "glimmer speculative text");
  Check(lfm2 != nullptr &&
            lfm2->vision_refusal == "lfm2moe does not support vision",
        "lfm2 vision text");
  Check(lfm2 != nullptr && lfm2->speculative_refusal.empty(),
        "lfm2 speculative text");
  Check(kat != nullptr && kat->vision_refusal.empty() &&
            kat->speculative_refusal.empty(),
        "kat refusals stay in its own dispatch");
  const auto* flint = FindModelFamily("flint");
  Check(flint != nullptr &&
            flint->vision_refusal == "flint does not support vision",
        "flint vision text");
  // flint gained DFlash2 drafting; like llama, the blanket refusal stays
  // empty and the serve loader refuses other backends.
  Check(flint != nullptr && flint->speculative_refusal.empty(),
        "flint speculative text");
  const auto* llama = FindModelFamily("llama");
  Check(llama != nullptr &&
            llama->vision_refusal == "llama does not support vision",
        "llama vision text");
  // llama gained DFlash2 drafting; like LFM2, the blanket
  // refusal stays empty and the serve loader refuses other backends.
  Check(llama != nullptr && llama->speculative_refusal.empty(),
        "llama speculative text");
  // inkling2_loop has DSpark drafting; like llama, the
  // blanket refusal stays empty and the serve loader refuses other backends
  // with the old refusal text.
  const auto* inkling = FindModelFamily("inkling2_loop");
  Check(inkling != nullptr && inkling->speculative_refusal.empty(),
        "inkling speculative text");

  // Compile-time use (package constants are initialised from the table).
  static_assert(
      superroc::core::IsModelFamily("lfm2moe", ModelFamilyId::kLfm2Moe));
  static_assert(ModelFamilyArch(ModelFamilyId::kBailingMoe3) == "bailingmoe3");

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "model_family_test: ALL OK\n";
  return EXIT_SUCCESS;
}
