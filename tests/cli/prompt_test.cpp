#include "src/cli/prompt/prompt.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

void TestDefaultOptions() {
  const std::array<const char*, 2> args = {"Hello", "world"};
  const auto opt = superroc::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->prompt_text == "Hello world");
  assert(opt->max_tokens == 128);
  assert(opt->sampling.temperature == 0.0F);
  assert(!opt->sampling_supplied.temperature && !opt->sampling_supplied.top_k);
  assert(opt->use_chat_template);
  assert(opt->system_prompt.empty());
  assert(opt->reasoning_mode == "auto");
  assert(opt->reasoning_effort == "auto");
  assert(opt->preserve_thinking == "auto");
  assert(!opt->verbose);
  assert(opt->draft_tokens == 7);
  assert(opt->min_draft_tokens == 1);
}

void TestExplicitFlags() {
  const std::array<const char*, 10> args = {
      "--model", "model.gguf", "-n", "256",  "--temperature",
      "0.7",     "--raw",      "-v", "Test", "prompt"};
  const auto opt = superroc::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->model_path == "model.gguf");
  assert(opt->max_tokens == 256);
  assert(opt->sampling.temperature > 0.69F &&
         opt->sampling.temperature < 0.71F);
  assert(opt->sampling_supplied.temperature && !opt->sampling_supplied.top_p);
  assert(!opt->use_chat_template);
  assert(opt->verbose);
  assert(opt->prompt_text == "Test prompt");
  const char* neutral[] = {"--temperature=0", "--top-k=0",
                           "--presence-penalty=0", "-s=0", "Hello"};
  const auto zero = superroc::cli::ParsePromptOptions(neutral);
  assert(zero);
  const auto sampling = superroc::sampling::ResolveTextSampling(
      superroc::MakerModel::kQwen38, false, zero->sampling,
      zero->sampling_supplied);
  assert(sampling.temperature == 0 && sampling.top_k == 0 &&
         sampling.presence_penalty == 0 && sampling.seed == 0);
  assert(sampling.top_p == 0.8F);
}

void TestFlashMtpFlags() {
  const char* args[] = {"--speculative",  "mtp", "--mtp-model",   "mtp.gguf",
                        "--draft-tokens", "3",   "--temperature", "0.7",
                        "--seed",         "1",   "Prompt"};
  const auto opt = superroc::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->speculative_backend == "mtp");
  assert(opt->draft_tokens == 3);
  assert(opt->sampling.temperature == 0.7F && opt->sampling.seed == 1);
}

void TestImageFlags() {
  const char* args[] = {"--image", "a.png",           "--image",
                        "b.jpg",   "--add-vision-id", "Compare"};
  const auto opt = superroc::cli::ParsePromptOptions(args);
  assert(opt && opt->add_vision_id);
  assert((opt->image_paths == std::vector<std::string>{"a.png", "b.jpg"}));
  assert(
      !superroc::cli::ParsePromptOptions(std::array{"Compare"})->add_vision_id);
  std::vector<const char*> many;
  for (unsigned i = 0; i < 17; ++i)
    many.insert(many.end(), {"--image", "a.png"});
  many.push_back("Compare");
  const auto parsed = superroc::cli::ParsePromptOptions(many);
  assert(parsed && parsed->image_paths.size() == 17);
  assert(!superroc::cli::ParsePromptOptions(std::array{"--image", ""}));
}

void TestInvalidFlags() {
  std::string err;
  const std::array<const char*, 1> args1 = {"--model"};
  assert(!superroc::cli::ParsePromptOptions(args1, &err).has_value());
  assert(!err.empty());

  const std::array<const char*, 2> args2 = {"-n", "not_a_number"};
  assert(!superroc::cli::ParsePromptOptions(args2, &err).has_value());

  const std::array<const char*, 2> args3 = {"-t", "invalid_float"};
  assert(!superroc::cli::ParsePromptOptions(args3, &err).has_value());

  const std::array<const char*, 4> args5 = {"--draft-tokens", "3",
                                            "--min-draft-tokens", "4"};
  assert(!superroc::cli::ParsePromptOptions(args5, &err).has_value());

  const std::array<const char*, 2> args6 = {"--top-p", "-0.01"};
  assert(!superroc::cli::ParsePromptOptions(args6, &err).has_value());
  const auto zero_top_p =
      superroc::cli::ParsePromptOptions(std::array{"--top-p", "0"}, &err);
  assert(zero_top_p && zero_top_p->sampling.top_p == 0.0F);

  const std::array<const char*, 6> unsupported_floor = {
      "--speculative",      "dflash2", "--dflash-model", "draft.gguf",
      "--min-draft-tokens", "2"};
  assert(
      !superroc::cli::ParsePromptOptions(unsupported_floor, &err).has_value());
  assert(err.find("min-draft-tokens") != std::string::npos);
  for (const char* policy : {"fixed", "adaptive", "unknown"}) {
    const std::array<const char*, 6> args = {"--speculative",  "dflash2",
                                             "--dflash-model", "draft.gguf",
                                             "--draft-policy", policy};
    const auto parsed = superroc::cli::ParsePromptOptions(args, &err);
    assert(parsed.has_value() == (std::string_view(policy) != "unknown"));
    if (parsed)
      assert(parsed->draft_policy == policy);
  }
  const std::array<const char*, 2> policy_without_backend = {"--draft-policy",
                                                             "adaptive"};
  assert(!superroc::cli::ParsePromptOptions(policy_without_backend, &err));

  const std::array<const char*, 2> args8 = {"--chat-template", "qwen"};
  assert(!superroc::cli::ParsePromptOptions(args8, &err).has_value());

  const std::array<const char*, 2> args9 = {"--reasoning-budget", "1024"};
  assert(!superroc::cli::ParsePromptOptions(args9, &err).has_value());

  // dflash2 always drafts from a sidecar, so the parser refuses a missing
  // --dflash-model. MTP may draft from the target's own embedded nextn block
  // (KAT, commit 041c205), so an empty --mtp-model is a legal parse; the
  // "Qwen MTP requires --mtp-model" refusal for a model without that block
  // is enforced when the runner is created, where the model is known.
  const std::array<const char*, 2> missing_dflash = {"--speculative",
                                                     "dflash2"};
  assert(!superroc::cli::ParsePromptOptions(missing_dflash, &err).has_value());
  assert(err.find("requires --") != std::string::npos);
  const std::array<const char*, 2> missing_mtp = {"--speculative", "mtp"};
  const auto mtp_default = superroc::cli::ParsePromptOptions(missing_mtp, &err);
  assert(mtp_default.has_value());
  assert(mtp_default->speculative_backend == "mtp");
  assert(mtp_default->mtp_model_path.empty());
  const std::array<const char*, 5> cpu_spec = {
      "--cpu", "--speculative", "dflash2", "--dflash-model", "draft.gguf"};
  assert(!superroc::cli::ParsePromptOptions(cpu_spec, &err).has_value());
  assert(err.find("ROCm") != std::string::npos);
  const std::array<const char*, 3> cpu_ar = {"--cpu", "--speculative", "off"};
  assert(superroc::cli::ParsePromptOptions(cpu_ar, &err).has_value());
}

void TestSamplingAndReasoningFlags() {
  const std::array<const char*, 29> args = {"--model",
                                            "model.gguf",
                                            "--top-p",
                                            "0.9",
                                            "--top-k",
                                            "50",
                                            "--min-p",
                                            "0.05",
                                            "--min-keep",
                                            "3",
                                            "-s",
                                            "42",
                                            "--repeat-penalty",
                                            "1.15",
                                            "--repeat-last-n",
                                            "128",
                                            "--frequency-penalty",
                                            "0.25",
                                            "--presence-penalty",
                                            "0.5",
                                            "--think",
                                            "on",
                                            "--reasoning-effort",
                                            "high",
                                            "--preserve-thinking",
                                            "off",
                                            "--no-display-prompt",
                                            "-p",
                                            "Explicit prompt text"};
  const auto opt = superroc::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->model_path == "model.gguf");
  assert(opt->sampling.top_p > 0.89F && opt->sampling.top_p < 0.91F);
  assert(opt->sampling.top_k == 50);
  assert(opt->sampling.min_p > 0.04F && opt->sampling.min_p < 0.06F);
  assert(opt->sampling.min_keep == 3);
  assert(opt->sampling.seed == 42);
  assert(opt->sampling.repeat_penalty > 1.14F &&
         opt->sampling.repeat_penalty < 1.16F);
  assert(opt->sampling.repeat_last_n == 128);
  assert(opt->sampling.frequency_penalty > 0.24F &&
         opt->sampling.frequency_penalty < 0.26F);
  assert(opt->sampling.presence_penalty > 0.49F &&
         opt->sampling.presence_penalty < 0.51F);
  const auto resolved = superroc::sampling::ResolveTextSampling(
      superroc::MakerModel::kQwen38, false, opt->sampling,
      opt->sampling_supplied);
  assert(resolved.temperature == 0.7F);
  assert(resolved.top_p == opt->sampling.top_p &&
         resolved.top_k == opt->sampling.top_k &&
         resolved.min_p == opt->sampling.min_p &&
         resolved.min_keep == opt->sampling.min_keep &&
         resolved.seed == opt->sampling.seed &&
         resolved.repeat_penalty == opt->sampling.repeat_penalty &&
         resolved.repeat_last_n == opt->sampling.repeat_last_n &&
         resolved.frequency_penalty == opt->sampling.frequency_penalty &&
         resolved.presence_penalty == opt->sampling.presence_penalty);
  assert(opt->reasoning_mode == "on");
  assert(opt->reasoning_effort == "high");
  assert(opt->preserve_thinking == "off");
  assert(!opt->display_prompt);
  assert(opt->prompt_text == "Explicit prompt text");
}

void TestImagesOff() {
  const std::array<const char*, 5> off = {"--model", "model.gguf", "--mmproj",
                                          "off", "hi"};
  const auto opt = superroc::cli::ParsePromptOptions(off);
  assert(opt.has_value() && opt->vision_off && opt->vision_model_path.empty());
  const std::array<const char*, 7> both = {
      "--model", "model.gguf",  "--mmproj",   "off",
      "--image", "picture.png", "describe it"};
  std::string error;
  assert(!superroc::cli::ParsePromptOptions(both, &error).has_value());
  assert(error.find("--mmproj is off") != std::string::npos);
}

void TestChatTemplateFamily() {
  using superroc::cli::ChatTemplateFamily;
  using superroc::cli::ChatTemplateFamilyForArchitecture;
  assert(ChatTemplateFamilyForArchitecture("flint") ==
         ChatTemplateFamily::kFlint);
  assert(ChatTemplateFamilyForArchitecture("muse-glimmer") ==
         ChatTemplateFamily::kMuseGlimmer);
  assert(ChatTemplateFamilyForArchitecture("lfm2") ==
         ChatTemplateFamily::kLfm2);
  assert(ChatTemplateFamilyForArchitecture("lfm2moe") ==
         ChatTemplateFamily::kLfm2);
  assert(ChatTemplateFamilyForArchitecture("inkling2_loop") ==
         ChatTemplateFamily::kInkling2);
  assert(ChatTemplateFamilyForArchitecture("minicpm5_moe") ==
         ChatTemplateFamily::kMiniCpm5);
  assert(ChatTemplateFamilyForArchitecture("qwen35") ==
         ChatTemplateFamily::kQwen);
  assert(ChatTemplateFamilyForArchitecture("") == ChatTemplateFamily::kQwen);
}

// A model file that has string metadata and no tensors.
std::vector<std::uint8_t> MetadataGguf(
    std::initializer_list<std::pair<std::string_view, std::string_view>>
        strings) {
  std::vector<std::uint8_t> bytes{'G', 'G', 'U', 'F'};
  const auto number = [&](auto value) {
    const std::size_t at = bytes.size();
    bytes.resize(at + sizeof(value));
    std::memcpy(bytes.data() + at, &value, sizeof(value));
  };
  const auto text = [&](std::string_view value) {
    number(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  number(std::uint32_t{3});
  number(std::uint64_t{0});
  number(std::uint64_t{strings.size()});
  for (const auto& [key, value] : strings) {
    text(key);
    number(static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    text(value);
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  return bytes;
}

void TestQwen4FileGetsItsOwnTemplate() {
  using superroc::ReasoningEffort;
  const auto render = [](std::string_view pre,
                         const superroc::ReasoningOptions& reasoning) {
    const auto file = MetadataGguf(
        {{"general.architecture", "qwen35moe"}, {"tokenizer.ggml.pre", pre}});
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        file.data(), file.size(), &error);
    assert(reader != nullptr);
    std::vector<superroc::tokenization::ContentSpan> spans;
    const auto prompt = superroc::cli::RenderChatForModel(
        *reader, nullptr,
        {{superroc::tokenization::ChatRole::kUser, "Hi", "", ""}}, reasoning,
        false, &spans);
    assert(prompt.has_value());
    return *prompt;
  };
  const auto says = [](const std::string& prompt, std::string_view text) {
    return prompt.find(text) != std::string::npos;
  };
  assert(says(render("qwen4", {}), "Reasoning effort is set to high."));
  assert(says(render("qwen4", {.effort = ReasoningEffort::kLow}),
              "Reasoning effort is set to low."));
  assert(says(render("qwen4", {.effort = ReasoningEffort::kMedium}),
              "Reasoning effort is set to high."));
  assert(!says(render("qwen35", {}), "Reasoning effort is set to high."));
}

// A command that names no level starts Inkling 2 where the server does.
void TestStartLevelOfThePromptCommand() {
  using superroc::ReasoningEffort;
  const auto file = MetadataGguf({{"general.architecture", "inkling2_loop"}});
  std::string error;
  const auto reader =
      superroc::core::GgufReader::OpenMemory(file.data(), file.size(), &error);
  assert(reader != nullptr);
  const auto level = [&](const superroc::ReasoningOptions& reasoning) {
    std::vector<superroc::tokenization::ContentSpan> spans;
    const auto prompt = superroc::cli::RenderChatForModel(
        *reader, nullptr,
        {{superroc::tokenization::ChatRole::kUser, "Hi", "", ""}}, reasoning,
        false, &spans);
    assert(prompt.has_value());
    const std::string_view before = "Thinking effort level: ";
    const auto at = prompt->find(before);
    assert(at != std::string::npos);
    return prompt->substr(at + before.size(), 3);
  };
  assert(level({}) == "0.2");
  assert(level({.enabled = false}) == "0.2");
  assert(level({.effort = ReasoningEffort::kHigh}) == "0.9");
}

int main() {
  TestDefaultOptions();
  TestExplicitFlags();
  TestSamplingAndReasoningFlags();
  TestFlashMtpFlags();
  TestImageFlags();
  TestInvalidFlags();
  TestImagesOff();
  TestChatTemplateFamily();
  TestQwen4FileGetsItsOwnTemplate();
  TestStartLevelOfThePromptCommand();
  std::cout << "All prompt CLI tests passed.\n";
  return 0;
}
