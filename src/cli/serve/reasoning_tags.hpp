#ifndef SUPERROC_CLI_SERVE_REASONING_TAGS_HPP_
#define SUPERROC_CLI_SERVE_REASONING_TAGS_HPP_

#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/model_config.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"

/// How the families write their thoughts: the tags the budget, the loop guard
/// and the parsers work with, and what the prompt leaves open. Kept apart from
/// the runners so that a test needs no device.
namespace superroc::server {

/// Qwen and Flash-Next: the prompt opens the thought; llama.cpp's Qwen3-Coder
/// format forces "\n</think>" and also ends reasoning at a tool call.
[[nodiscard]] inline TextModelRunner::ReasoningTags QwenReasoningTags() {
  return {.start = "<think>",
          .forced_end = "\n</think>",
          .ends = {"</think>", "<tool_call>"}};
}

/// DeepSeek: the prompt opens the thought.
[[nodiscard]] inline TextModelRunner::ReasoningTags DeepSeekReasoningTags() {
  return {.start = "<think>", .forced_end = "</think>", .ends = {"</think>"}};
}

/// Flint: the template knows no thinking switch.
[[nodiscard]] inline TextModelRunner::ReasoningTags FlintReasoningTags() {
  return {.start = "<think>",
          .forced_end = "</think>",
          .ends = {"</think>", "<tool_call>"},
          .model_opens = true,
          .leading_only = true};
}

/// Whether the prompt leaves the thought to a model that opens it itself, or
/// closes one for it (tokenization::kClosedThought). A budget of nothing is
/// thinking off as well.
[[nodiscard]] inline bool MayThink(const ChatRequest& request) {
  return request.reasoning.enabled.value_or(true) &&
         request.reasoning.budget_tokens != std::size_t{0};
}

/// Whether the request asks for a thought by name. Left to itself Flint opens
/// one before nearly every other question, but skips the tag before many math
/// problems and thinks in the answer, so its prompt opens the thought then.
[[nodiscard]] inline bool AsksToThink(const ChatRequest& request) {
  return request.reasoning.enabled.value_or(false) && MayThink(request);
}

/// NemoChonk: the model opens the block, always as the first thing of its
/// turn.
[[nodiscard]] inline TextModelRunner::ReasoningTags NemoChonkReasoningTags() {
  return {.start = "[THINK]",
          .forced_end = "[/THINK]",
          .ends = {"[/THINK]"},
          .model_opens = true,
          .leading_only = true};
}

/// Gemma 4: a channel with a name. The name belongs to the opener: a thought
/// that is closed at once has to hold the whole header, or its name would be
/// read as the answer. Behind a thought that was only cut it went on thinking
/// in the answer of one reply in four; with these words of its own it answers.
[[nodiscard]] inline TextModelRunner::ReasoningTags Gemma4ReasoningTags() {
  return {.start = "<|channel>thought\n",
          .forced_end = "<channel|>",
          .ends = {"<channel|>", "<|tool_call>"},
          .model_opens = true,
          .leading_only = true,
          .close_message = "I have enough. My answer:"};
}

/// Gemma 4: the template does not think unless it is told to.
inline constexpr bool kGemma4ThinksByDefault = false;

/// Gemma 4: the prompt opens the thought only where the turn goes on behind a
/// tool result. On every other turn that thinks, the model decides.
[[nodiscard]] inline TextGenerationBackend::InitialOutputState
Gemma4InitialOutputState(const ChatRequest& request) {
  using State = TextGenerationBackend::InitialOutputState;
  if (!request.reasoning.enabled.value_or(kGemma4ThinksByDefault))
    return State::kContent;
  return !request.messages.empty() &&
                 request.messages.back().role == tokenization::ChatRole::kTool
             ? State::kReasoning
             : State::kAuto;
}

/// LFM2 and LFM2.5: the 24B template opens the thought in the prompt, the
/// smaller models that think open it themselves, and the others never do: a
/// tag in their replies is text.
[[nodiscard]] inline TextModelRunner::ReasoningTags Lfm2ReasoningTags(
    const tokenization::Lfm2TemplateVariant& variant) {
  const bool opens = variant.thinks && !variant.generation_opens_think;
  return {.start = "<think>",
          .forced_end = "\n</think>",
          .ends = {"</think>", "<|tool_call_start|>"},
          .model_opens = opens,
          .leading_only = opens};
}

/// LFM2 and LFM2.5: a model that opens its thought itself may do so with
/// thinking off too. The empty block it leaves then is no part of the answer.
[[nodiscard]] inline TextGenerationBackend::InitialOutputState
Lfm2InitialOutputState(const tokenization::Lfm2TemplateVariant& variant,
                       bool thinking) {
  using State = TextGenerationBackend::InitialOutputState;
  if (variant.generation_opens_think)
    return thinking ? State::kReasoning : State::kContent;
  return thinking || variant.thinks ? State::kAuto : State::kContent;
}

/// Ling 3 and Raon: the prompt opens the thought. Their replies follow no
/// grammar, so the token that opens a call says where a thought ends that the
/// model did not close.
[[nodiscard]] inline TextModelRunner::ReasoningTags NativeCallReasoningTags(
    std::string_view call_open) {
  return {.start = "<think>",
          .forced_end = "</think>",
          .ends = {"</think>", call_open}};
}

/// Muse Glimmer: every message of a reply names its recipient, and a message
/// to the model itself is a thought. There can be several, each behind the
/// one before; the header is ordinary text that no ban can hold back. A spent
/// budget closes the message and opens the one to the user.
[[nodiscard]] inline TextModelRunner::ReasoningTags GlimmerReasoningTags() {
  return {.start = tokenization::kGlimmerReasoningStart,
          .forced_end = tokenization::kGlimmerReasoningForcedEnd,
          .ends = {tokenization::kGlimmerReasoningEnd},
          .model_opens = true,
          .opener_is_tag = false,
          .message_start = "<|start|>"};
}

/// Glimmer with tools: a spent budget only closes the thought. Whom the next
/// message is for stays the model's to say, or it could never call a tool.
[[nodiscard]] inline std::string GlimmerForcedEndWithTools() {
  return std::string(tokenization::kGlimmerReasoningEnd) +
         std::string(tokenization::kGlimmerGenerationPrompt);
}

/// The families that share the Qwen chassis and its runner. `lfm2` is the
/// template variant of an LFM2 model and null for the others.
[[nodiscard]] inline TextModelRunner::ReasoningTags QwenChassisReasoningTags(
    const core::ModelConfig& config,
    const tokenization::Lfm2TemplateVariant* lfm2, bool nanbeige) {
  // Inkling 2: the model writes its own message headers. A closed thought is
  // followed by the next one, where it chooses between a call and the answer.
  if (config.inkling2)
    return {.start = "<|content_thinking|>",
            .forced_end = "<|end_message|><|message_model|>",
            .ends = {"<|end_message|>"},
            .model_opens = true};
  if (lfm2 != nullptr)
    return Lfm2ReasoningTags(*lfm2);
  // North Mini Code: the prompt opens the thought, with tags of its own.
  if (config.cohere2moe)
    return {.start = "<|START_THINKING|>",
            .forced_end = "<|END_THINKING|>",
            .ends = {"<|END_THINKING|>", "<|START_ACTION|>"}};
  if (config.attention_only)
    return GlimmerReasoningTags();
  // MiniCPM5 and Nanbeige: the template closes a thought with blank lines
  // around the tag. A MiniCPM5 call does not begin with <tool_call>.
  if (config.minicpm5)
    return {.start = "<think>",
            .forced_end = "\n</think>\n\n",
            .ends = {"</think>"}};
  if (config.flint)
    return FlintReasoningTags();
  if (nanbeige)
    return {.start = "<think>",
            .forced_end = "\n</think>\n\n",
            .ends = {"</think>", "<tool_call>"}};
  return QwenReasoningTags();
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_REASONING_TAGS_HPP_
