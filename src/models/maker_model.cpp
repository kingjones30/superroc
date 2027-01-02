#include "src/models/maker_model.hpp"

#include <string_view>

#include "src/core/model_family.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::models {
namespace {

MakerModel QwenModel(const core::GgufReader& reader,
                     std::string_view architecture) {
  using Template = tokenization::QwenChatTemplate;
  const auto text =
      reader.GetMetadataString("tokenizer.chat_template").value_or("");
  if (Template::ProfileFor(reader) == Template::Profile::kQwen4)
    return Template::IsAgentVenusTemplate(text) ? MakerModel::kAgentVenus
                                                : MakerModel::kQwen4;
  // Every other Qwen file is rendered with the Qwen3.8 formatter, also those
  // of models that were never taught its effort instructions. Only a template
  // that has the setting, pinned or reworded, says that the model was.
  if (text.find("reasoning_effort") != std::string_view::npos)
    return MakerModel::kQwen38;
  // Qwen3.5 and Qwen3.6 write a thought only behind the last question. The
  // Qwen3.8 template keeps the old ones unless a request says otherwise.
  const bool drops_old_thoughts =
      text.find("last_query_index") != std::string_view::npos &&
      text.find("preserve_thinking is undefined") == std::string_view::npos;
  const auto config = reader.ExtractModelConfig();
  if (core::IsModelFamily(architecture, core::ModelFamilyId::kQwen4Exp) ||
      (config && config->num_layers == 64 && config->hidden_size == 5120 &&
       config->vocab_size == 248320))
    return drops_old_thoughts ? MakerModel::kQwen35Size27B
                              : MakerModel::kQwen38NoLevels;
  if (!drops_old_thoughts)
    return MakerModel::kUnspecified;
  const bool on_request =
      text.find("enable_thinking is defined and enable_thinking is true") !=
      std::string_view::npos;
  // The line that writes an earlier reply, with an empty thought before it. The
  // same words without a reply behind them open an answer in many templates.
  if (text.find(R"(<think>\n\n</think>\n\n' + content)") !=
      std::string_view::npos)
    return on_request ? MakerModel::kMiniCpmO55 : MakerModel::kMiniCpmV47;
  return on_request ? MakerModel::kQwen35OnRequest : MakerModel::kQwen35;
}

}  // namespace

MakerModel IdentifyMakerModel(const core::GgufReader& reader) {
  using Id = core::ModelFamilyId;
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  const auto is = [&](Id family) {
    return core::IsModelFamily(architecture, family);
  };
  if (is(Id::kMuseGlimmer))
    return tokenization::HasGlimmer15Template(reader) ? MakerModel::kGlimmer15
                                                      : MakerModel::kGlimmer1;
  if (core::IsLfm2Family(architecture)) {
    const auto* variant = tokenization::Lfm2TemplateVariantForGguf(reader);
    if (variant == nullptr || !variant->thinks)
      return MakerModel::kNeverThinks;
    return variant->generation_opens_think ? MakerModel::kLfm25Opened
                                           : MakerModel::kLfm25;
  }
  if (is(Id::kGemma4))
    return MakerModel::kGemma4;
  if (is(Id::kNemoChonk))
    return MakerModel::kNemoChonk;
  if (is(Id::kInkling2Loop))
    return MakerModel::kInkling2;
  if (is(Id::kFlint))
    return MakerModel::kFlint;
  if (is(Id::kDeepSeek4))
    return MakerModel::kDeepSeekV4Flash;
  if (is(Id::kBailingMoe3))
    return MakerModel::kLing3;
  if (is(Id::kRaon1))
    return MakerModel::kRaon1;
  if (is(Id::kHy4Flash))
    return MakerModel::kHy4Flash;
  if (is(Id::kLlama)) {
    const auto text =
        reader.GetMetadataString("tokenizer.chat_template").value_or("");
    return text.find("<|im_start|>assistant") != std::string_view::npos &&
                   text.find("<think>") != std::string_view::npos
               ? MakerModel::kUnspecified
               : MakerModel::kNeverThinks;
  }
  if (is(Id::kMiniCpm5Moe) || is(Id::kCohere2Moe))
    return MakerModel::kUnspecified;
  return QwenModel(reader, architecture);
}

}  // namespace superroc::models
