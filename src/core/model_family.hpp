// The model-family registry.
//
// Every architecture name the engine recognises is spelled once, here. Code
// asks FindModelFamily(arch) / IsModelFamily(arch, id) instead of comparing
// `general.architecture` strings. Adding a family = one row in this table plus
// the family's own package (see docs/king/SUPERROC-REGISTRY.md).
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace superroc::core {

enum class ModelFamilyId : std::uint8_t {
  kQwen35,       // qwen35 and every other "qwen*" GGUF: Qwen hybrid chassis
  kQwen35Moe,    // KAT: MoE on the Qwen chassis
  kQwen4Exp,     // Qwen3.8-Flash-Next package
  kDeepSeek4,    // DeepSeek-V4-Flash package
  kBailingMoe3,  // Ling-3.0-flash package
  kMuseGlimmer,  // attention-only chassis on the Qwen config
  kLfm2Moe,      // LFM2.5: short-conv + GQA MoE on the Qwen chassis
  kLfm2,         // LFM2.5 dense: short-conv + GQA, SwiGLU FFN in every layer
  kFlint,  // RecursiveSI/flint: Qwen-chassis MoE, sliding/NoPE, attention sinks
  // Inkling 2 (inkling2_loop): relative-bias attention, short convs, MoE and
  // a re-entered core ("loop") that shares weights across cache slots.
  kInkling2Loop,
  kLlama,  // plain Llama: dense GQA + SwiGLU, adjacent-pair RoPE, untied output
  kRaon1,  // Raon-1 mini: hyper-connections, RDA + absorbed MLA, sigmoid MoE
  // MiniCPM5 MoE: the Flint chassis (sigmoid MoE + shared expert, dense lead)
  // with full RoPE attention, a separate sigmoid output gate, no q/k norm.
  kMiniCpm5Moe,
  // North Mini Code: the Flint chassis with a parallel block, RoPE on every
  // layer, a 4096 window on the windowed layers, no shared expert.
  kCohere2Moe,
  // Gemma 4: sliding/full hybrid, head 256/512, K=V full layers, GELU MoE
  kGemma4,
  // NemoChonk: the package in src/models/nemochonk (config and weight
  // binding first; the tokenizer, CPU reference and state contract follow).
  kNemoChonk,
  // Hy4 Flash: the package in src/models/hy4_flash (config, weight binding,
  // the Engram table and the device forward pass).
  kHy4Flash,
};

struct ModelFamily {
  ModelFamilyId id;
  std::string_view arch;  // the GGUF `general.architecture` value
  bool prefix_match;      // true: matches every arch that starts with `arch`
  // Non-empty: the HTTP server refuses --mmproj with exactly this text.
  std::string_view vision_refusal;
  // Non-empty: the HTTP server refuses every speculative backend with exactly
  // this text.
  std::string_view speculative_refusal;
};

inline constexpr std::array<ModelFamily, 17> kModelFamilies{{
    {ModelFamilyId::kQwen35Moe, "qwen35moe", false, "", ""},
    {ModelFamilyId::kQwen4Exp, "qwen4exp", false, "", ""},
    {ModelFamilyId::kDeepSeek4, "deepseek4", false, "", ""},
    {ModelFamilyId::kBailingMoe3, "bailingmoe3", false, "", ""},
    // Muse Glimmer accepts only DFlash2 drafting via --speculative dflash2;
    // the serve loader enforces that backend-by-backend (there is no MTP
    // head), so the blanket refusal stays empty. Vision is wired through the
    // clip projector sidecar opened by the serve loader.
    {ModelFamilyId::kMuseGlimmer, "muse-glimmer", false, "", ""},
    // LFM2 families accept only DSpark drafting via --speculative dflash2;
    // the serve loader enforces that backend-by-backend (there is no MTP
    // head), so the blanket refusal stays empty.
    {ModelFamilyId::kLfm2Moe, "lfm2moe", false,
     "lfm2moe does not support vision", ""},
    {ModelFamilyId::kLfm2, "lfm2", false, "lfm2 does not support vision", ""},
    // Flint accepts only DFlash2 drafting via --speculative dflash2; the
    // serve loader enforces that backend-by-backend (there is no MTP head),
    // so the blanket refusal stays empty.
    {ModelFamilyId::kFlint, "flint", false, "flint does not support vision",
     ""},
    // Inkling 2: served through its own executor path (decode, batched prompt
    // pass, snapshots). Vision arrives via --mmproj (the inkling2v tower).
    // It accepts DSpark drafting via --speculative dspark and DFlash-2
    // drafting via --speculative dflash2. The serve loader enforces that
    // backend-by-backend
    // and keeps the old refusal text for every other backend, so the blanket
    // refusal stays empty.
    {ModelFamilyId::kInkling2Loop, "inkling2_loop", false, "", ""},
    // Llama accepts only DFlash2 drafting via --speculative dflash2; the
    // serve loader enforces that backend-by-backend (there is no MTP head),
    // so the blanket refusal stays empty.
    {ModelFamilyId::kLlama, "llama", false, "llama does not support vision",
     ""},
    // Raon-1 mini: the package in src/models/raon1 (CPU reference forward
    // first; serving, vision and drafting are not wired yet).
    {ModelFamilyId::kRaon1, "raon1", false, "raon1 does not support vision",
     "raon1 has no speculative decoding yet"},
    {ModelFamilyId::kMiniCpm5Moe, "minicpm5_moe", false,
     "minicpm5_moe does not support vision",
     "minicpm5_moe has no speculative decoding yet"},
    {ModelFamilyId::kCohere2Moe, "cohere2moe", false,
     "cohere2moe does not support vision",
     "cohere2moe has no speculative decoding yet"},
    // Gemma 4: the package in src/models/gemma4 (config and weight binding
    // first; the CPU reference, tokenizer mode and the state contract follow).
    // Vision is refused until it is wired. Drafting: MTP only (--speculative
    // mtp with the gemma4 drafter file); the serve loader enforces that
    // backend-by-backend like LFM2/Flint/Llama, so the blanket refusal
    // stays empty.
    {ModelFamilyId::kGemma4, "gemma4", false,
     "gemma4 does not support vision yet", ""},
    // NemoChonk: the package in src/models/nemochonk. The first steps add the
    // config and weight binding only, so nothing routes here yet; the refusal
    // fields copy the Qwen4Exp row.
    {ModelFamilyId::kNemoChonk, "nemochonk", false, "", ""},
    // Hy4 Flash: the package in src/models/hy4_flash. Vision is refused
    // until it is wired. Drafting: DFlash2 only (--speculative dflash2
    // with the DFly2.1 drafter file); the serve loader enforces that
    // backend-by-backend, so the blanket refusal stays empty.
    {ModelFamilyId::kHy4Flash, "hy_v4_flash", false,
     "hy_v4_flash does not support vision yet", ""},
    {ModelFamilyId::kQwen35, "qwen", true, "", ""},
}};

/// Metadata reads: pass `GetMetadataString(...).value_or("")`; a missing
/// value is "", which is no family.
/// Exact entries first, then prefix entries, in table order.
/// nullptr = unsupported architecture (callers fail closed).
constexpr const ModelFamily* FindModelFamily(std::string_view arch) noexcept {
  for (const ModelFamily& family : kModelFamilies) {
    if (!family.prefix_match && family.arch == arch) {
      return &family;
    }
  }
  for (const ModelFamily& family : kModelFamilies) {
    if (family.prefix_match && arch.starts_with(family.arch)) {
      return &family;
    }
  }
  return nullptr;
}

// Same lookup order as FindModelFamily, without comparing a pointer into the
// table with nullptr (GCC does not accept that in a constant expression).
constexpr bool IsModelFamily(std::string_view arch, ModelFamilyId id) noexcept {
  for (const ModelFamily& family : kModelFamilies) {
    if (!family.prefix_match && family.arch == arch) {
      return family.id == id;
    }
  }
  for (const ModelFamily& family : kModelFamilies) {
    if (family.prefix_match && arch.starts_with(family.arch)) {
      return family.id == id;
    }
  }
  return false;
}

/// lfm2 (dense) and lfm2moe share the LFM2 runtime (short-conv + GQA, LFM2
/// chat).
constexpr bool IsLfm2Family(std::string_view arch) noexcept {
  return IsModelFamily(arch, ModelFamilyId::kLfm2) ||
         IsModelFamily(arch, ModelFamilyId::kLfm2Moe);
}

/// The canonical `general.architecture` spelling of an exact family.
constexpr std::string_view ModelFamilyArch(ModelFamilyId id) noexcept {
  for (const ModelFamily& family : kModelFamilies) {
    if (family.id == id && !family.prefix_match) {
      return family.arch;
    }
  }
  return {};
}

}  // namespace superroc::core
