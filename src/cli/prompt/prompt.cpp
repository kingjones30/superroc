#include "src/cli/prompt/prompt.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/serve/recipe_drafter.hpp"
#include "src/core/amd/target.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/layer_placement.hpp"
#include "src/core/image.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/model_family.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/flint/flint_chat.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"
#include "src/models/maker_model.hpp"
#include "src/models/minicpm5/minicpm5_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/hip/detail/plan_weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"  // alias.
#include "src/core/speculative/alternating_draft_backend.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#endif

namespace superroc::cli {

// Hash emitted IDs in a portable byte order, after the timed generation.
// Decoded text alone can hide different token sequences.
static void PrintTokenTrace(std::span<const tokenization::TokenId> tokens) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(tokens.size() * sizeof(std::uint32_t));
  for (const auto token : tokens) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>(token >> shift));
    }
  }
  std::cerr << "[TokenTrace]: count=" << tokens.size()
            << " sha256=" << crypto::Sha256Hex(bytes) << '\n';
}

static void RegisterImageOptions(ArgParser& parser, PromptOptions& opt) {
  parser.AddFlag("", "--add-vision-id",
                 "Prefix image inputs with Picture N: in the chat template",
                 "Prompt", &opt.add_vision_id);
  parser.AddOption("", "--mmproj", "PATH",
                   "Qwen vision sidecar (auto-discovered beside model); off "
                   "loads none",
                   "Model", &opt.vision_model_path);
  parser.AddCustomOption(
      "", "--image", "PATH",
      "PNG/JPEG attached before text in the first user turn; repeat for "
      "multiple images",
      "Prompt",
      [&opt](std::string_view, std::string_view value, std::string* error) {
        if (value.empty()) {
          if (error)
            *error = "--image requires a file path";
          return false;
        }
        opt.image_paths.emplace_back(value);
        return true;
      });
}

static void AttachImages(const PromptOptions& opt,
                         tokenization::ChatMessage& message) {
  for (const auto& path : opt.image_paths) {
    message.images.push_back(
        {0, std::make_shared<const std::vector<std::uint8_t>>(
                core::ReadImageFile(path))});
  }
}

static void RegisterTextOptions(ArgParser& parser, PromptOptions& opt,
                                bool& speculative_explicit,
                                std::string_view command) {
  // Model
  parser.AddOption("-m", "--model", "PATH", "Path to GGUF model file", "Model",
                   &opt.model_path);
  RegisterImageOptions(parser, opt);

  // Prompt & Formatting
  if (command == "prompt") {
    parser.AddOption("-p", "--prompt", "TEXT", "Direct input prompt text",
                     "Prompt", &opt.prompt_text);
    parser.AddOption("-f", "--file", "PATH",
                     "File path to read input prompt text from", "Prompt",
                     &opt.prompt_file);
  }
  parser.AddOption("", "--system", "PROMPT",
                   "Optional system role instructions prepended to the prompt",
                   "Prompt", &opt.system_prompt);
  if (command == "prompt") {
    parser.AddInverseFlag("", "--raw",
                          "Disable chat template framing and pass raw tokens",
                          "Prompt", &opt.use_chat_template);
    parser.AddInverseFlag(
        "", "--no-display-prompt",
        "Suppress echoing the prompt before generated response", "Prompt",
        &opt.display_prompt);
  }
  // Sampling
  parser.AddOption("-n", "--max-tokens", "N",
                   "Maximum number of new tokens to generate (default: 128)",
                   "Sampling", &opt.max_tokens);
  RegisterSamplingOptions(parser, &opt.sampling, "Sampling", true, true);

  // Reasoning
  parser.AddOption("", "--think", "MODE",
                   "Reasoning mode: on, off, or auto (default: model)",
                   "Reasoning", &opt.reasoning_mode);
  parser.AddOption("", "--reasoning-effort", "LEVEL",
                   "Effort: auto, minimal, low, medium, high, xhigh, or max",
                   "Reasoning", &opt.reasoning_effort);
  parser.AddOption("", "--preserve-thinking", "MODE",
                   "Replay prior reasoning: on, off, or auto", "Reasoning",
                   &opt.preserve_thinking);

  // Speculative & Hardware
  const auto parse_speculative_backend =
      [&opt, &speculative_explicit](std::string_view, std::string_view value,
                                    std::string* error) -> bool {
    speculative_explicit = true;
    if (value == "off") {
      opt.speculative_backend.clear();
    } else if (value == "dspark" || value == "dflash2" || value == "mtp" ||
               value == "dflash2+mtp") {
      opt.speculative_backend = value;
    } else {
      if (error != nullptr)
        *error = "Unknown speculative backend: " + std::string(value);
      return false;
    }
    return true;
  };
  parser.AddCustomOption("", "--speculative", "MODE",
                         "Draft backend: dspark (DeepSeek V4 Flash), dflash2, "
                         "mtp, dflash2+mtp, or off",
                         "Speculative", parse_speculative_backend);
  parser.AddOption("", "--dflash-model", "PATH",
                   "Path to Qwen DFlash2 GGUF file", "Speculative",
                   &opt.dflash_model_path);
  parser.AddOption(
      "", "--draft-policy", "POLICY",
      "DFlash2 block length: fixed or adaptive (default: adaptive)",
      "Speculative", &opt.draft_policy);
  parser.AddOption("", "--dspark-model", "PATH",
                   "Path to the DeepSeek V4 Flash DSpark support GGUF file",
                   "Speculative", &opt.dspark_model_path);
  parser.AddOption("", "--mtp-model", "PATH",
                   "Path to quantized Qwen MTP draft head GGUF file",
                   "Speculative", &opt.mtp_model_path);
  parser.AddCustomOption(
      "-d", "--draft-tokens", "N",
      "Maximum speculative draft tokens evaluated per step (default: 7)",
      "Speculative",
      [&opt](std::string_view, std::string_view value,
             std::string* error) -> bool {
        std::uint32_t count = 0;
        const auto [ptr, ec] =
            std::from_chars(value.data(), value.data() + value.size(), count);
        if (ec != std::errc{} || ptr != value.data() + value.size() ||
            count == 0) {
          if (error != nullptr) {
            *error = "Invalid integer for draft-tokens: " + std::string(value);
          }
          return false;
        }
        opt.draft_tokens = count;
        return true;
      });

  parser.AddCustomOption(
      "", "--min-draft-tokens", "N", "Adaptive draft floor (default: 1)",
      "Speculative",
      [&opt](std::string_view, std::string_view value,
             std::string* error) -> bool {
        std::uint32_t count = 0;
        const auto [ptr, ec] =
            std::from_chars(value.data(), value.data() + value.size(), count);
        if (ec != std::errc{} || ptr != value.data() + value.size() ||
            count == 0) {
          if (error != nullptr) {
            *error =
                "Invalid integer for min-draft-tokens: " + std::string(value);
          }
          return false;
        }
        opt.min_draft_tokens = count;
        return true;
      });

  if (command == "prompt") {
    parser.AddFlag(
        "", "--plan-weights",
        "Estimate HIP weight placement without uploading or generating",
        "Hardware", &opt.plan_weights);
    parser.AddOption("", "--cpu-layers", "N",
                     "Run first N dense qwen35 blocks on CPU (HIP text only)",
                     "Hardware", &opt.cpu_layers);
  }
  parser.AddFlag("", "--cpu",
                 "Force CPU OpenMP execution fallback instead of GPU ROCm",
                 "Hardware", &opt.force_cpu);
  parser.AddFlag("-v", "--verbose",
                 "Print detailed timing, latency breakdown, and tok/s metrics",
                 "General", &opt.verbose);

  if (command == "prompt") {
    parser.JoinPositionals(&opt.prompt_text);
  }
}

static void PrintTextHelp(std::string_view program_name,
                          std::string_view command) {
  PromptOptions opt;
  bool speculative_explicit = false;
  ArgParser parser(std::string(program_name) + " " + std::string(command),
                   command == "chat" ? "Interactive conversation."
                                     : "Execute one prompt request and exit.");
  RegisterTextOptions(parser, opt, speculative_explicit, command);
  parser.PrintHelp();
}

void PrintPromptHelp(std::string_view program_name) {
  PrintTextHelp(program_name, "prompt");
}

void PrintChatHelp(std::string_view program_name) {
  PrintTextHelp(program_name, "chat");
}

namespace {

void PrintModelLoadTime(std::chrono::steady_clock::time_point start,
                        bool success = true) {
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto& output = success ? std::cout : std::cerr;
  output << "[Model Load]: " << load_seconds << " s";
  if (!success) {
    output << " (failed)";
  }
  output << '\n';
}

bool IsDeepSeekV4Flash(const core::GgufReader& reader) {
  return superroc::core::IsModelFamily(
      reader.GetMetadataString("general.architecture").value_or(""),
      superroc::core::ModelFamilyId::kDeepSeek4);
}

const MakerProfile& MakerOf(const core::GgufReader& reader) {
  return MakerProfileOf(models::IdentifyMakerModel(reader));
}

ReasoningOptions PromptReasoningOptions(const PromptOptions& options) {
  ReasoningOptions reasoning;
  if (options.reasoning_mode == "on") {
    reasoning.enabled = true;
  } else if (options.reasoning_mode == "off") {
    reasoning.enabled = false;
  }
  if (options.reasoning_effort != "auto") {
    reasoning.effort = ReasoningEffortFromName(options.reasoning_effort);
    reasoning.enabled = true;
  }
  if (options.preserve_thinking == "on") {
    reasoning.preserve_thinking = true;
  } else if (options.preserve_thinking == "off") {
    reasoning.preserve_thinking = false;
  }
  return reasoning;
}

void ResolvePromptSampling(const core::GgufReader& reader, PromptOptions* opt) {
  opt->sampling = sampling::ResolveTextSampling(
      models::IdentifyMakerModel(reader), PromptReasoningOptions(*opt).enabled,
      opt->sampling, opt->sampling_supplied,
      sampling::ReadFileSampling(reader));
}

#if defined(ENGINE_ENABLE_HIP)
constexpr std::uint32_t kDefaultContext = 4096;

std::shared_ptr<models::deepseek_v4_flash::Model> LoadDeepSeekModel(
    const PromptOptions& opt, const core::GgufReader& reader,
    std::chrono::steady_clock::time_point load_start) {
  if (opt.force_cpu) {
    std::cerr << "DeepSeek V4 Flash is supported only by the ROCm backend\n";
    PrintModelLoadTime(load_start, false);
    return nullptr;
  }
  std::string template_error;
  if (!models::deepseek_v4_flash::ValidateGgufTemplate(reader,
                                                       &template_error)) {
    std::cerr << "Unsupported DeepSeek chat template: " << template_error
              << '\n';
    PrintModelLoadTime(load_start, false);
    return nullptr;
  }
  const bool dspark_requested = opt.speculative_backend == "dspark";
  if (!opt.speculative_backend.empty() && !dspark_requested) {
    std::cerr << "DeepSeek V4 Flash supports only --speculative dspark\n";
    PrintModelLoadTime(load_start, false);
    return nullptr;
  }
  if (opt.speculative_backend == "dspark" && opt.dspark_model_path.empty()) {
    std::cerr << "--speculative dspark requires --dspark-model\n";
    PrintModelLoadTime(load_start, false);
    return nullptr;
  }
  if (dspark_requested && opt.min_draft_tokens != 1) {
    std::cerr << "DSpark uses model-owned adaptive drafting; "
                 "--min-draft-tokens is unsupported\n";
    return nullptr;
  }

  std::string error;
  auto model = models::deepseek_v4_flash::Model::Load(
      opt.model_path,
      models::deepseek_v4_flash::ModelOptions{
          .max_context = kDefaultContext,
          .dspark_model_path = dspark_requested ? opt.dspark_model_path : "",
      },
      &error);
  if (model == nullptr) {
    std::cerr << "Error creating DeepSeek V4 Flash model: " << error << '\n';
    PrintModelLoadTime(load_start, false);
    return nullptr;
  }
  PrintModelLoadTime(load_start);

  return model;
}

int GenerateDeepSeekResponse(
    const PromptOptions& opt,
    const std::shared_ptr<models::deepseek_v4_flash::Model>& model,
    models::deepseek_v4_flash::Session& session,
    std::span<const int> prompt_tokens, std::string* reply = nullptr) {
  std::string error;
  const bool dspark_requested = model->HasDspark();
  const auto emit = [&](int token) {
    const auto piece = model->DecodeToken(token);
    if (reply != nullptr)
      reply->append(piece);
    std::cout << piece << std::flush;
  };
  if (prompt_tokens.empty()) {
    std::cerr << "DeepSeek V4 Flash prompt produced no tokens\n";
    return 1;
  }
  if (prompt_tokens.size() >= kDefaultContext ||
      opt.max_tokens >= kDefaultContext - prompt_tokens.size()) {
    std::cerr << "DeepSeek V4 Flash prompt and output exceed the 4096-token "
                 "CLI context\n";
    return 1;
  }

  if (!session.Sync(prompt_tokens, &error)) {
    std::cerr << "DeepSeek V4 Flash prefill failed: " << error << '\n';
    return 1;
  }
  // Chat can extend an existing prefix. A new turn keeps its support KV but
  // must discard the previous turn's deferred draw and controller history.
  session.BeginRequest();

  if (opt.verbose) {
    std::cout << "[Engine]: DeepSeek V4 Flash ROCm (" SUPERROC_COMPILED_TARGET
                 ")\n"
              << "Model: " << model->ModelName() << '\n'
              << "Prompt tokens: " << prompt_tokens.size() << '\n'
              << "Max tokens: " << opt.max_tokens << '\n'
              << "--- Generation Output ---\n";
  }

  std::vector<sampling::TokenId> sampling_history;
  sampling_history.reserve(prompt_tokens.size());
  for (const int token : prompt_tokens) {
    if (token < 0) {
      std::cerr << "DeepSeek V4 Flash produced an invalid prompt token\n";
      return 1;
    }
    sampling_history.push_back(static_cast<sampling::TokenId>(token));
  }
  sampling::SamplerState sampler(opt.sampling, sampling_history);

  const bool use_dspark = session.DsparkEnabled();

  const auto generation_start = std::chrono::steady_clock::now();
  std::size_t generated = 0;
  std::vector<tokenization::TokenId> generated_ids;
  if (use_dspark) {
    std::vector<int> emitted;
    bool stop = false;
    while (generated < opt.max_tokens && !stop) {
      std::optional<models::deepseek_v4_flash::DsparkSamplerBridge> bridge;
      if (!opt.sampling.can_use_unmodified_argmax())
        bridge.emplace(sampler);
      if (!session.DsparkStep(opt.max_tokens - generated, opt.draft_tokens,
                              &emitted, &error,
                              bridge ? bridge->hook() : nullptr, true)) {
        std::cerr << "\nDeepSeek V4 Flash speculative decode failed: " << error
                  << '\n';
        return 1;
      }
      if (emitted.empty())
        break;
      if (bridge)
        sampler.SetRngState(bridge->rng_state());
      for (const int token : emitted) {
        if (model->IsStopToken(token) || generated >= opt.max_tokens) {
          stop = true;
          break;
        }
        sampler.Accept(static_cast<sampling::TokenId>(token));
        emit(token);
        if (opt.verbose)
          generated_ids.push_back(token);
        ++generated;
      }
    }
  } else {
    for (; generated < opt.max_tokens; ++generated) {
      const auto logits = session.CopyLogits(&error);
      if (logits.empty()) {
        std::cerr << "\nDeepSeek V4 Flash token selection failed: " << error
                  << '\n';
        return 1;
      }
      const int token = static_cast<int>(sampler.Sample(logits));
      if (model->IsStopToken(token)) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      emit(token);
      if (opt.verbose)
        generated_ids.push_back(token);
      // A reusable chat session must own the complete emitted prefix, like
      // the server and DSpark. Leaving its last token to the next bulk
      // prefill changes that call's boundary and numerical trajectory.
      if ((reply != nullptr || generated + 1 < opt.max_tokens) &&
          !session.Evaluate(token, &error)) {
        std::cerr << "\nDeepSeek V4 Flash decode failed: " << error << '\n';
        return 1;
      }
    }
  }
  std::cout << '\n';

  if (use_dspark) {
    const auto stats = session.DsparkStatistics();
    const double support_acceptance =
        stats.support_drafted != 0
            ? static_cast<double>(stats.support_accepted) /
                  static_cast<double>(stats.support_drafted)
            : 0.0;
    const double positional_acceptance =
        stats.support_drafted != 0
            ? static_cast<double>(stats.positional_accepted) /
                  static_cast<double>(stats.support_drafted)
            : 0.0;
    const double full_block_rate =
        stats.steps != 0 ? static_cast<double>(stats.full_blocks) /
                               static_cast<double>(stats.steps)
                         : 0.0;
    std::cerr << "[Speculative]: acceptance=" << support_acceptance
              << " drafted=" << stats.support_drafted
              << " accepted=" << stats.support_accepted
              << " verification_steps=" << stats.steps
              << " skipped=" << stats.skipped
              << " positional_acceptance=" << positional_acceptance
              << " positional_accepted=" << stats.positional_accepted
              << " full_block_rate=" << full_block_rate
              << " full_blocks=" << stats.full_blocks
              << " anchors=" << stats.anchors
              << " verifier_rows=" << stats.verifier_rows << '\n';
  }

  if (opt.verbose && generated > 0) {
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      generation_start)
            .count();
    std::cout << "Generated " << generated << " tokens on ROCm in " << seconds
              << "s (" << static_cast<double>(generated) / seconds
              << " tok/s)\n";
    PrintTokenTrace(generated_ids);
  }
  return 0;
}
int RunDeepSeekPrompt(const PromptOptions& opt, const core::GgufReader& reader,
                      std::chrono::steady_clock::time_point load_start) {
  auto model = LoadDeepSeekModel(opt, reader, load_start);
  if (!model)
    return 1;
  std::string error;
  auto session =
      model->CreateSession(opt.speculative_backend.empty()
                               ? superroc::core::SessionMode::kAutoregressive
                               : superroc::core::SessionMode::kSpeculative,
                           kDefaultContext, &error);
  if (!session) {
    std::cerr << "DeepSeek session creation failed: " << error << '\n';
    return 1;
  }
  std::vector<int> prompt_tokens;
  if (opt.use_chat_template) {
    const auto reasoning = PromptReasoningOptions(opt);
    std::vector<models::deepseek_v4_flash::ChatMessage> messages;
    if (!opt.system_prompt.empty()) {
      messages.push_back({.role = "system",
                          .content = opt.system_prompt,
                          .reasoning_content = {},
                          .tool_calls = {}});
    }
    messages.push_back({.role = "user",
                        .content = opt.prompt_text,
                        .reasoning_content = {},
                        .tool_calls = {}});
    prompt_tokens = model->EncodeChat(
        messages,
        models::deepseek_v4_flash::ResolveDeepSeekChatOptions(reasoning));
  } else {
    prompt_tokens = model->Tokenize(opt.prompt_text);
  }
  return GenerateDeepSeekResponse(opt, model, *session, prompt_tokens);
}

int RunDeepSeekChat(const PromptOptions& opt, const core::GgufReader& reader,
                    std::chrono::steady_clock::time_point load_start) {
  if (!opt.use_chat_template) {
    std::cerr << "DeepSeek interactive chat requires chat framing; use prompt "
                 "--raw for raw text\n";
    return 1;
  }
  auto model = LoadDeepSeekModel(opt, reader, load_start);
  if (!model)
    return 1;
  std::string error;
  auto session =
      model->CreateSession(opt.speculative_backend.empty()
                               ? superroc::core::SessionMode::kAutoregressive
                               : superroc::core::SessionMode::kSpeculative,
                           kDefaultContext, &error);
  if (!session) {
    std::cerr << "DeepSeek session creation failed: " << error << '\n';
    return 1;
  }
  std::vector<models::deepseek_v4_flash::ChatMessage> history;
  if (!opt.system_prompt.empty()) {
    history.push_back({.role = "system",
                       .content = opt.system_prompt,
                       .reasoning_content = {},
                       .tool_calls = {}});
  }
  const auto reasoning = PromptReasoningOptions(opt);
  const auto chat_options =
      models::deepseek_v4_flash::ResolveDeepSeekChatOptions(reasoning);
  std::cout << "=== SuperROC Interactive Chat (DeepSeek V4 Flash) ===\n"
            << "Type 'exit' or Ctrl+D to quit.\n\n";
  for (std::string input;;) {
    std::cout << ">>> User: " << std::flush;
    if (!std::getline(std::cin, input) || input == "exit" || input == "quit")
      break;
    if (input.empty())
      continue;
    history.push_back({.role = "user",
                       .content = input,
                       .reasoning_content = {},
                       .tool_calls = {}});
    const auto tokens = model->EncodeChat(history, chat_options);
    std::cout << "<<< Assistant: ";
    std::string reply;
    if (GenerateDeepSeekResponse(opt, model, *session, tokens, &reply) != 0)
      return 1;
    models::deepseek_v4_flash::ChatMessage response{};
    response.role = "assistant";
    if (chat_options.enable_thinking) {
      constexpr std::string_view end = "</think>";
      const auto boundary = reply.find(end);
      response.reasoning_content = reply.substr(0, boundary);
      if (boundary != std::string::npos) {
        response.content = reply.substr(boundary + end.size());
      }
    } else {
      response.content = std::move(reply);
    }
    history.push_back(std::move(response));
    std::cout << '\n';
  }
  return 0;
}

std::shared_ptr<models::qwen::vision::Encoder> LoadQwenVision(
    const PromptOptions& opt, const core::GgufReader& reader) {
  if (opt.image_paths.empty() && opt.vision_model_path.empty())
    return {};
  std::uint32_t width = 0;
  if (reader.GetMetadataUint64("qwen35.embedding_length") == 5120) {
    width = 5120;
  } else if (const auto moe =
                 reader.GetMetadataUint64("qwen35moe.embedding_length");
             !opt.vision_model_path.empty() && (moe == 2048 || moe == 3072)) {
    width = static_cast<std::uint32_t>(
        *moe);  // Qwen3.5/3.6 MoE: 2048 (35B-A3B) or 3072 (122B-A10B) merger
  } else if (const auto dense =
                 reader.GetMetadataUint64("qwen35.embedding_length");
             !opt.vision_model_path.empty() && dense == 4096) {
    width = static_cast<std::uint32_t>(*dense);  // Qwen3.5 dense 9B
  } else {
    throw std::invalid_argument(
        "image input supports Qwen3.8-27B, Flash-Next, Qwen3.5-9B and the "
        "Qwen3.5/3.6 MoE family");
  }
  auto encoder = models::qwen::vision::Encoder::Open(
      opt.model_path, opt.vision_model_path, width);
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  return encoder;
}

std::shared_ptr<const models::qwen::vision::Prompt> PrepareVision(
    const PromptOptions& opt, const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    const MakerProfile& maker) {
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  const auto reasoning = PromptReasoningOptions(opt);
  return std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, messages, {},
          tokenization::ResolveChatOptions(maker, reasoning, opt.add_vision_id),
          encoder->identity(), kDefaultContext));
}

std::shared_ptr<models::qwen38_flash_next::Model> LoadFlashNextModel(
    const PromptOptions& opt, const core::GgufReader& reader,
    std::chrono::steady_clock::time_point load_start) {
  std::string error;
  if (opt.force_cpu ||
      (!opt.speculative_backend.empty() && opt.speculative_backend != "mtp") ||
      (opt.speculative_backend == "mtp" && opt.min_draft_tokens != 1)) {
    std::cerr << "Flash-Next requires ROCm and supports MTP with "
                 "--min-draft-tokens 1\n";
    return nullptr;
  }
  if (opt.use_chat_template &&
      !tokenization::QwenChatTemplate::ValidateGgufTemplate(reader, &error)) {
    std::cerr << "Unsupported Flash-Next chat template: " << error << '\n';
    return nullptr;
  }
  auto model = models::qwen38_flash_next::Model::Load(
      opt.model_path,
      {.max_context = kDefaultContext,
       .mtp_model_path =
           opt.speculative_backend == "mtp" ? opt.mtp_model_path : "",
       .max_draft_tokens = opt.draft_tokens,
       .vision_model_path = opt.vision_off ? "off" : opt.vision_model_path},
      &error);
  PrintModelLoadTime(load_start, model != nullptr);
  if (!model)
    std::cerr << "Flash-Next load failed: " << error << '\n';
  return model;
}

int GenerateFlashNextResponse(const PromptOptions& opt,
                              const models::qwen38_flash_next::Model& model,
                              models::qwen38_flash_next::Session& session,
                              std::span<const tokenization::TokenId> prompt,
                              std::string* reply = nullptr) {
  if (prompt.empty() || prompt.size() >= session.ContextSize() ||
      opt.max_tokens > session.ContextSize() - prompt.size()) {
    std::cerr
        << "Flash-Next prompt and output exceed the 4096-token CLI context\n";
    return 1;
  }
  const std::vector<std::int32_t> input(prompt.begin(), prompt.end());
  std::string error;
  if (!session.Sync(input, &error)) {
    std::cerr << "Flash-Next prefill failed: " << error << '\n';
    return 1;
  }
  sampling::SamplerState sampler(opt.sampling, prompt);
  std::vector<tokenization::TokenId> generated;
  const auto stats_before = session.Statistics();
  const auto start = std::chrono::steady_clock::now();
  while (generated.size() < opt.max_tokens) {
    models::qwen38_flash_next::Session::DecodeResult decoded;
    if (!session.DecodeStep(opt.max_tokens - generated.size(), sampler,
                            &decoded, &error)) {
      std::cerr << "Flash-Next decode failed: " << error << '\n';
      return 1;
    }
    for (const auto token : decoded.tokens) {
      const auto piece = model.TokenText(token);
      std::cout << piece << std::flush;
      if (reply)
        reply->append(piece);
      generated.push_back(static_cast<tokenization::TokenId>(token));
    }
    if (decoded.stop)
      break;
  }
  std::cout << '\n';
  if (opt.verbose) {
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cerr << "Generated " << generated.size() << " tokens ("
              << generated.size() / seconds << " tok/s)\n";
    const auto& stats = session.Statistics();
    if (stats.cycles != stats_before.cycles) {
      std::cerr << "[Speculative]: cycles="
                << stats.cycles - stats_before.cycles
                << " drafted=" << stats.drafted - stats_before.drafted
                << " accepted=" << stats.accepted - stats_before.accepted
                << " lookup_proposed=" << stats.lookup - stats_before.lookup
                << " lookup_accepted="
                << stats.lookup_accepted - stats_before.lookup_accepted << '\n';
    }
    PrintTokenTrace(generated);
  }
  return 0;
}

std::unique_ptr<speculative::SpeculativeVerifier> CreateQwenVerifier(
    const PromptOptions& opt, hip::QwenGpuExecutor& executor) {
  std::string err;
  std::unique_ptr<speculative::IDraftBackend> draft_backend;
  if (opt.speculative_backend == "dflash2") {
    std::string dflash_path = opt.dflash_model_path;
    if (dflash_path.empty()) {
      throw std::invalid_argument("DFlash2 requires --dflash-model");
    }
    hip::QwenDFlashGpuDraftConfig cfg{
        .max_context = executor.GetMaxContext(),
        .max_draft_tokens = static_cast<std::uint32_t>(opt.draft_tokens),
        .policy = speculative::ParseDFlashDraftPolicy(opt.draft_policy),
    };
    draft_backend = hip::QwenDFlashGpuDraftBackend::CreateFromGguf(
        dflash_path, executor.GetSharedModel(), cfg, &err);
    if (draft_backend == nullptr) {
      throw std::runtime_error("Failed to initialize DFlash backend: " + err);
    }
  } else if (opt.speculative_backend == "mtp") {
    hip::QwenMtpGpuDraftConfig cfg{
        .max_context = executor.GetMaxContext(),
        .max_draft_tokens = static_cast<std::uint32_t>(opt.draft_tokens),
        .vision_input = &executor.VisionInput(),
    };
    if (opt.mtp_model_path.empty()) {
      // KAT-MTP: no sidecar, use the target's embedded nextn block.
      auto embedded = hip::QwenMtpGpuModel::CreateFromEmbedded(
          executor.GetSharedModel(), &err);
      if (embedded == nullptr) {
        throw std::runtime_error("Failed to initialize MTP backend: " + err);
      }
      draft_backend =
          hip::QwenMtpGpuDraftBackend::Create(std::move(embedded), cfg, &err);
    } else {
      draft_backend = hip::QwenMtpGpuDraftBackend::CreateFromGguf(
          opt.mtp_model_path, executor.GetSharedModel(), cfg, &err);
    }
    if (draft_backend == nullptr) {
      throw std::runtime_error("Failed to initialize MTP backend: " + err);
    }
    // The drafter's stream uses this session's slot set.
    if (superroc_fp4_slot_stream_alias(
            static_cast<hip::QwenMtpGpuDraftBackend*>(draft_backend.get())
                ->DraftStream(),
            executor.ArenaStream()) < 0) {
      throw std::runtime_error("Failed to alias MTP draft stream: " + err);
    }
  } else if (opt.speculative_backend == "dflash2+mtp") {
    if (opt.dflash_model_path.empty()) {
      throw std::invalid_argument("DFlash2 requires --dflash-model");
    }
    hip::QwenDFlashGpuDraftConfig dflash_cfg{
        .max_context = executor.GetMaxContext(),
        .max_draft_tokens = static_cast<std::uint32_t>(opt.draft_tokens),
        .policy = speculative::ParseDFlashDraftPolicy(opt.draft_policy),
    };
    auto dflash_backend = hip::QwenDFlashGpuDraftBackend::CreateFromGguf(
        opt.dflash_model_path, executor.GetSharedModel(), dflash_cfg, &err);
    if (dflash_backend == nullptr) {
      throw std::runtime_error("Failed to initialize DFlash backend: " + err);
    }
    hip::QwenMtpGpuDraftConfig mtp_cfg{
        .max_context = executor.GetMaxContext(),
        .max_draft_tokens = static_cast<std::uint32_t>(opt.draft_tokens),
        .vision_input = &executor.VisionInput(),
    };
    std::unique_ptr<speculative::IDraftBackend> mtp_backend;
    if (opt.mtp_model_path.empty()) {
      auto embedded = hip::QwenMtpGpuModel::CreateFromEmbedded(
          executor.GetSharedModel(), &err);
      if (embedded == nullptr) {
        throw std::runtime_error("Failed to initialize MTP backend: " + err);
      }
      mtp_backend = hip::QwenMtpGpuDraftBackend::Create(std::move(embedded),
                                                        mtp_cfg, &err);
    } else {
      mtp_backend = hip::QwenMtpGpuDraftBackend::CreateFromGguf(
          opt.mtp_model_path, executor.GetSharedModel(), mtp_cfg, &err);
    }
    if (mtp_backend == nullptr) {
      throw std::runtime_error("Failed to initialize MTP backend: " + err);
    }
    if (superroc_fp4_slot_stream_alias(
            static_cast<hip::QwenMtpGpuDraftBackend*>(mtp_backend.get())
                ->DraftStream(),
            executor.ArenaStream()) < 0) {
      throw std::runtime_error("Failed to alias MTP draft stream: " + err);
    }
    const auto& target_config = executor.GetConfig();
    auto pair = std::make_unique<speculative::AlternatingDraftBackend>(
        std::move(dflash_backend), std::move(mtp_backend),
        target_config.num_layers > 0 ? target_config.num_layers - 1 : 0,
        target_config.hidden_size);
    if (pair->TargetHiddenLayerIds().size() > 6) {
      throw std::invalid_argument(
          "dflash2+mtp needs more target hidden-layer taps than the "
          "capture supports");
    }
    draft_backend = std::move(pair);
  } else {
    throw std::invalid_argument("Unknown speculative backend: " +
                                opt.speculative_backend);
  }

  speculative::SpeculativeOptions s_opts;
  s_opts.max_draft_tokens = opt.draft_tokens;
  s_opts.min_draft_tokens = opt.min_draft_tokens;
  s_opts.initial_draft_tokens = opt.draft_tokens;
  const bool block_diffusion_draft = opt.speculative_backend == "dflash2";
  s_opts.enable_adaptive_draft_length = !block_diffusion_draft;
  s_opts.use_batched_verification = true;
  return std::make_unique<speculative::SpeculativeVerifier>(
      executor, std::move(draft_backend), s_opts);
}

void GenerateQwenGpuResponse(
    const PromptOptions& opt, hip::QwenGpuExecutor& executor,
    speculative::SpeculativeVerifier* verifier,
    std::span<const tokenization::TokenId> prompt_tokens,
    std::string* reply = nullptr) {
  models::GenerationOptions generation;
  generation.max_new_tokens = opt.max_tokens;
  generation.sampling = opt.sampling;
  std::size_t generated_count = 0;
  std::vector<tokenization::TokenId> generated_ids;
  if (opt.verbose)
    generated_ids.reserve(opt.max_tokens);
  const auto on_token = [&](tokenization::TokenId token,
                            std::string_view piece) {
    std::cout << piece << std::flush;
    if (reply != nullptr)
      reply->append(piece);
    ++generated_count;
    if (opt.verbose)
      generated_ids.push_back(token);
    return true;
  };
  const auto start = std::chrono::steady_clock::now();
  if (verifier != nullptr) {
    (void)verifier->Generate(prompt_tokens, generation, on_token);
  } else {
    (void)executor.Generate(prompt_tokens, generation, on_token);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::cout << '\n';
  if (opt.verbose) {
    if (verifier != nullptr) {
      const auto& stats = verifier->GetStats();
      std::cerr << "[Speculative]: acceptance=" << stats.AcceptanceRate()
                << " drafted=" << stats.total_draft_tokens
                << " accepted=" << stats.total_accepted_tokens
                << " verification_steps=" << stats.total_verification_steps
                << '\n';
    }
    const double rate = seconds > 0 ? generated_count / seconds : 0;
    std::cout << "Generated " << generated_count << " tokens on GPU in "
              << seconds << "s (" << rate << " tok/s)\n";
    PrintTokenTrace(generated_ids);
  }
}

// Prompt must apply the same Glimmer policy serve sets before load.
superroc::hip::QwenExecutionPolicy GlimmerAwarePolicy(
    const superroc::core::GgufReader& reader) {
  auto policy = superroc::hip::QwenExecutionPolicy::Production();
  if (superroc::core::IsModelFamily(
          reader.GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kMuseGlimmer)) {
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;  // Glimmer fp16-KV plane
  } else if (superroc::core::IsLfm2Family(
                 reader.GetMetadataString("general.architecture")
                     .value_or(""))) {
    policy.kv_cache_storage = superroc::hip::Lfm2KvCacheStorage();  // LFM2
    policy.fuse_qk_norm_rope_kv = false;
  } else if (superroc::core::IsModelFamily(
                 reader.GetMetadataString("general.architecture").value_or(""),
                 superroc::core::ModelFamilyId::kFlint) ||
             superroc::core::IsModelFamily(
                 reader.GetMetadataString("general.architecture").value_or(""),
                 superroc::core::ModelFamilyId::kMiniCpm5Moe) ||
             superroc::core::IsModelFamily(
                 reader.GetMetadataString("general.architecture").value_or(""),
                 superroc::core::ModelFamilyId::kCohere2Moe)) {
    // MiniCPM5 and North Mini Code run on the Flint chassis, so they take
    // Flint's caches (serve picks them from config.flint).
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    policy.fuse_qk_norm_rope_kv = false;
    policy.glimmer_fp16_kv = true;
  }
  return policy;
}

#endif

}  // namespace

static std::optional<PromptOptions> ParseTextOptions(
    std::span<const char* const> args, std::string* error_msg,
    std::string_view command) {
  PromptOptions opt;
  superroc::cli::ArgParser parser("superroc prompt",
                                  "Execute one prompt request and exit.");
  bool speculative_explicit = false;
  RegisterTextOptions(parser, opt, speculative_explicit, command);

  if (!parser.Parse(args, error_msg)) {
    return std::nullopt;
  }
  if (parser.IsHelpRequested()) {
    return std::nullopt;
  }
  if (opt.vision_model_path == "off") {
    if (!opt.image_paths.empty()) {
      if (error_msg != nullptr)
        *error_msg = "--image needs a vision sidecar, and --mmproj is off";
      return std::nullopt;
    }
    opt.vision_off = true;
    opt.vision_model_path.clear();
  }
  opt.sampling_supplied = SamplingOptionsSupplied(parser);
  try {
    opt.sampling.Validate();
  } catch (const std::invalid_argument& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return std::nullopt;
  }
  if ((!opt.image_paths.empty() || !opt.vision_model_path.empty()) &&
      (opt.force_cpu || !opt.use_chat_template)) {
    if (error_msg)
      *error_msg = "image input requires ROCm and chat framing";
    return std::nullopt;
  }
  if (!speculative_explicit && !opt.dspark_model_path.empty()) {
    opt.speculative_backend = "dspark";
  }
  if (opt.force_cpu && !opt.speculative_backend.empty()) {
    if (error_msg != nullptr) {
      *error_msg =
          "speculative decoding requires the ROCm backend; remove --cpu";
    }
    return std::nullopt;
  }
  const auto& backend = opt.speculative_backend;
  if ((backend == "dflash2" || backend == "dflash2+mtp") &&
      opt.dflash_model_path.empty()) {
    if (error_msg != nullptr)
      *error_msg = "DFlash2 requires --dflash-model";
    return std::nullopt;
  }
  // KAT-MTP: an empty --mtp-model is allowed here; the MTP setup below uses
  // the embedded nextn block when the target is a KAT qwen35moe, and reports
  // "Qwen MTP requires --mtp-model" for any other model.
  if (opt.draft_tokens == 0 || opt.min_draft_tokens == 0 ||
      opt.min_draft_tokens > opt.draft_tokens) {
    if (error_msg != nullptr) {
      *error_msg = "min-draft-tokens cannot exceed draft-tokens";
    }
    return std::nullopt;
  }
  if (!opt.draft_policy.empty() &&
      ((opt.draft_policy != "fixed" && opt.draft_policy != "adaptive") ||
       (opt.speculative_backend != "dflash2" &&
        opt.speculative_backend != "dflash2+mtp"))) {
    if (error_msg != nullptr)
      *error_msg = "--draft-policy requires DFlash2 and fixed or adaptive";
    return std::nullopt;
  }
  if (opt.min_draft_tokens != 1 &&
      (backend == "dflash2" || backend == "dflash2+mtp")) {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 requires --min-draft-tokens 1; bound blocks with "
          "--draft-tokens";
    return std::nullopt;
  }
  if (opt.reasoning_mode != "on" && opt.reasoning_mode != "off" &&
      opt.reasoning_mode != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--think must be on, off, or auto";
    }
    return std::nullopt;
  }
  if (opt.reasoning_effort != "auto" &&
      !ReasoningEffortFromName(opt.reasoning_effort).has_value()) {
    if (error_msg != nullptr) {
      *error_msg =
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max";
    }
    return std::nullopt;
  }
  if (opt.reasoning_mode == "off" && opt.reasoning_effort != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--reasoning-effort cannot be set while --think is off";
    }
    return std::nullopt;
  }
  if (opt.preserve_thinking != "on" && opt.preserve_thinking != "off" &&
      opt.preserve_thinking != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--preserve-thinking must be on, off, or auto";
    }
    return std::nullopt;
  }
  return opt;
}

std::optional<PromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error_msg) {
  return ParseTextOptions(args, error_msg, "prompt");
}

ChatTemplateFamily ChatTemplateFamilyForArchitecture(
    std::string_view architecture) {
  if (superroc::core::IsModelFamily(
          architecture, superroc::core::ModelFamilyId::kMuseGlimmer)) {
    return ChatTemplateFamily::kMuseGlimmer;
  }
  if (superroc::core::IsLfm2Family(architecture)) {
    return ChatTemplateFamily::kLfm2;
  }
  if (superroc::core::IsModelFamily(
          architecture, superroc::core::ModelFamilyId::kMiniCpm5Moe)) {
    return ChatTemplateFamily::kMiniCpm5;
  }
  if (superroc::core::IsModelFamily(architecture,
                                    superroc::core::ModelFamilyId::kFlint)) {
    return ChatTemplateFamily::kFlint;
  }
  if (superroc::core::IsModelFamily(
          architecture, superroc::core::ModelFamilyId::kInkling2Loop)) {
    return ChatTemplateFamily::kInkling2;
  }
  return ChatTemplateFamily::kQwen;
}

std::optional<std::string> RenderChatForModel(
    const superroc::core::GgufReader& reader,
    const tokenization::QwenTokenizer* tokenizer,
    const std::vector<tokenization::ChatMessage>& messages,
    const ReasoningOptions& reasoning, bool add_vision_id,
    std::vector<tokenization::ContentSpan>* content_spans) {
  const auto profile = tokenization::QwenChatTemplate::ProfileFor(reader);
  // Where the command names no level: the same start level as the server's.
  ReasoningOptions settled = reasoning;
  settled.maker = &MakerOf(reader);
  TakeStartLevel(&settled);
  const auto chat_options =
      tokenization::ResolveChatOptions(MakerOf(reader), settled, add_vision_id);
  const auto span = std::span<const tokenization::ChatMessage>(messages.data(),
                                                               messages.size());
  std::string chat_error;
  switch (ChatTemplateFamilyForArchitecture(
      reader.GetMetadataString("general.architecture").value_or(""))) {
    case ChatTemplateFamily::kMuseGlimmer: {
      std::unique_ptr<tokenization::QwenTokenizer> owned;
      if (tokenizer == nullptr) {
        owned =
            tokenization::QwenTokenizer::CreateFromGguf(reader, &chat_error);
        if (owned == nullptr) {
          std::cerr << "Error loading muse-glimmer tokenizer: " << chat_error
                    << "\n";
          return std::nullopt;
        }
        tokenizer = owned.get();
      }
      auto rendered = tokenization::HasGlimmer15Template(reader)
                          ? tokenization::Glimmer15Render(  // audit J1
                                *tokenizer, span, {}, chat_options, &chat_error,
                                content_spans)
                          : tokenization::GlimmerRender(  // audit J1
                                *tokenizer, span, {}, chat_options, &chat_error,
                                content_spans);
      if (!rendered.has_value()) {
        std::cerr << "Error formatting muse-glimmer chat template: "
                  << chat_error << "\n";
      }
      return rendered;
    }
    case ChatTemplateFamily::kLfm2: {
      const tokenization::Lfm2TemplateVariant* lfm2_variant =
          tokenization::Lfm2TemplateVariantForGguf(reader);
      if (lfm2_variant == nullptr) {
        std::cerr
            << "Error formatting lfm2 chat template: unsupported template\n";
        return std::nullopt;
      }
      auto rendered = tokenization::Lfm2Render(
          span, {}, chat_options, &chat_error, content_spans, *lfm2_variant);
      if (!rendered.has_value()) {
        std::cerr << "Error formatting lfm2moe chat template: " << chat_error
                  << "\n";
      }
      return rendered;
    }
    case ChatTemplateFamily::kMiniCpm5: {
      auto rendered = tokenization::MiniCpm5Render(span, {}, chat_options,
                                                   &chat_error, content_spans);
      if (!rendered.has_value()) {
        std::cerr << "Error formatting minicpm5 chat template: " << chat_error
                  << "\n";
      }
      return rendered;
    }
    case ChatTemplateFamily::kFlint: {
      auto rendered = tokenization::FlintRender(span, {}, chat_options,
                                                &chat_error, content_spans);
      if (!rendered.has_value()) {
        std::cerr << "Error formatting flint chat template: " << chat_error
                  << "\n";
      }
      return rendered;
    }
    case ChatTemplateFamily::kInkling2: {
      auto rendered = tokenization::Inkling2Render(span, {}, chat_options,
                                                   &chat_error, content_spans);
      if (!rendered.has_value()) {
        std::cerr << "Error formatting inkling2 chat template: " << chat_error
                  << "\n";
      }
      return rendered;
    }
    case ChatTemplateFamily::kQwen:
      break;
  }
  auto rendered = tokenization::QwenChatTemplate::RenderForProfile(
      profile, messages, {}, chat_options, &chat_error, nullptr, nullptr,
      content_spans);
  if (!rendered.has_value()) {
    std::cerr << "Error formatting chat template: " << chat_error << "\n";
  }
  return rendered;
}

int RunPrompt(std::span<const char* const> args) {
  std::string parse_err;
  const auto opt_res = ParsePromptOptions(args, &parse_err);
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintPromptHelp("superroc");
      return 2;
    }
    PrintPromptHelp("superroc");
    return 0;
  }

  auto opt = *opt_res;

  // A drafter file the mode never reads is otherwise silent: one line says
  // which --speculative would read it. The parser clears an explicit "off",
  // so recover it from the raw args to keep "off" silent.
  {
    std::string note_mode = opt.speculative_backend;
    if (note_mode.empty() && DraftingSwitchedOff(args)) {
      note_mode = "off";
    }
    if (const std::string unused =
            UnusedDrafterNote(note_mode, opt.dflash_model_path,
                              opt.dspark_model_path, opt.mtp_model_path);
        !unused.empty()) {
      std::cerr << unused << "\n";
    }
  }

  if (opt.plan_weights &&
      (opt.model_path.empty() || !opt.prompt_file.empty() ||
       !opt.prompt_text.empty() || !opt.speculative_backend.empty() ||
       !opt.image_paths.empty() || !opt.vision_model_path.empty())) {
    std::cerr
        << "--plan-weights needs a model and no prompt, images or drafting\n";
    return 2;
  }
  if (!opt.prompt_file.empty()) {
    std::ifstream file(opt.prompt_file);
    if (!file.is_open()) {
      std::cerr << "Error: could not open prompt file '" << opt.prompt_file
                << "'\n";
      return 1;
    }
    std::string file_content((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    if (!opt.prompt_text.empty()) {
      opt.prompt_text = file_content + "\n" + opt.prompt_text;
    } else {
      opt.prompt_text = std::move(file_content);
    }
  }

  if (opt.prompt_text.empty() && opt.model_path.empty()) {
    PrintPromptHelp("superroc");
    return 0;
  }

  if (opt.model_path.empty()) {
    std::cout
        << "superroc prompt: prompt received: \"" << opt.prompt_text << "\"\n"
        << "(Specify --model <PATH.gguf> to execute local model generation)\n";
    return 0;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  std::string err;
  auto reader_owner =
      superroc::core::GgufReader::OpenFile(opt.model_path, &err);
  if (!reader_owner) {
    std::cerr << "Error loading GGUF model '" << opt.model_path << "': " << err
              << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  const std::shared_ptr<const superroc::core::GgufReader> reader(
      std::move(reader_owner));
  ResolvePromptSampling(*reader, &opt);
  if ((superroc::hip::placement::Requested() || opt.plan_weights) &&
      (opt.force_cpu ||
       !superroc::hip::placement::Supported(
           reader->GetMetadataString("general.architecture").value_or("")))) {
    if (opt.force_cpu || opt.plan_weights ||
        !superroc::hip::placement::AutomaticOnly()) {
      std::cerr << "Weight placement requires a supported HIP text loader\n";
      return 2;
    }
    std::cerr << "Automatic weight placement is not available for this "
                 "architecture. Loading all weights on the device.\n";
  }
#if !defined(ENGINE_ENABLE_HIP)
  if (opt.plan_weights || hip::placement::Requested()) {
    std::cerr << "Weight placement requires HIP\n";
    return 2;
  }
#endif
  if (opt.cpu_layers) {
#if defined(ENGINE_ENABLE_HIP)
    int devices = 0;
    if (opt.force_cpu || opt.cpu_layers > 65535 ||
        reader->GetMetadataString("general.architecture").value_or("") !=
            "qwen35" ||
        !opt.speculative_backend.empty() || !opt.image_paths.empty() ||
        !opt.vision_model_path.empty() ||
        hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
      std::cerr << "--cpu-layers requires dense qwen35 text, HIP and no "
                   "drafting or images\n";
      return 2;
    }
#else
    std::cerr << "--cpu-layers requires HIP\n";
    return 2;
#endif
  }

#if defined(ENGINE_ENABLE_HIP)
  if (opt.plan_weights) {
    try {
      hip::PrintWeightPlan(*reader, static_cast<unsigned>(opt.cpu_layers));
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "Cannot plan weights: " << e.what() << '\n';
      return 2;
    }
  }
  if (IsDeepSeekV4Flash(*reader)) {
    if (!opt.image_paths.empty() || !opt.vision_model_path.empty()) {
      std::cerr << "DeepSeek does not support image input\n";
      return 2;
    }
    return RunDeepSeekPrompt(opt, *reader, model_load_start);
  }
#else
  if (IsDeepSeekV4Flash(*reader)) {
    std::cerr << "DeepSeek V4 Flash requires ENGINE_ENABLE_HIP=ON\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
#endif

  std::string rendered_prompt = opt.prompt_text;
  std::vector<tokenization::ContentSpan> content_spans;
  std::vector<tokenization::ChatMessage> messages;
  if (opt.use_chat_template) {
    if (!opt.system_prompt.empty()) {
      messages.push_back(
          {tokenization::ChatRole::kSystem, opt.system_prompt, "", ""});
    }
    messages.push_back(
        {tokenization::ChatRole::kUser, opt.prompt_text, "", ""});
    const auto reasoning = PromptReasoningOptions(opt);
    const auto rendered =
        RenderChatForModel(*reader, nullptr, messages, reasoning,
                           opt.add_vision_id, &content_spans);
    if (!rendered.has_value()) {
      return 1;
    }
    rendered_prompt = *rendered;
  }

  const auto encode_prompt = [&](const tokenization::QwenTokenizer& tokenizer) {
    return tokenization::QwenChatTemplate::EncodeRendered(
        tokenizer, rendered_prompt, 0, rendered_prompt.size(), content_spans,
        {});
  };

#if defined(ENGINE_ENABLE_HIP)
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kQwen4Exp)) {
    auto model = LoadFlashNextModel(opt, *reader, model_load_start);
    if (!model)
      return 1;
    auto session =
        model->CreateSession(opt.speculative_backend.empty()
                                 ? superroc::core::SessionMode::kAutoregressive
                                 : superroc::core::SessionMode::kSpeculative,
                             kDefaultContext, &err);
    if (!session) {
      std::cerr << "Flash-Next session failed: " << err << '\n';
      return 1;
    }
    try {
      if (!opt.image_paths.empty()) {
        AttachImages(opt, messages.back());
        auto vision = PrepareVision(opt, model->tokenizer(), messages,
                                    model->VisionEncoder(), MakerOf(*reader));
        session->ConfigureVision(vision);
        return GenerateFlashNextResponse(opt, *model, *session, vision->tokens);
      }
      const auto ids = encode_prompt(model->tokenizer());
      const std::vector<tokenization::TokenId> prompt(ids.begin(), ids.end());
      return GenerateFlashNextResponse(opt, *model, *session, prompt);
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
  int dev_count = 0;
  if (!opt.force_cpu && hipGetDeviceCount(&dev_count) == hipSuccess &&
      dev_count > 0) {
    auto gpu_exec = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        reader, &err, /*max_context=*/4096, GlimmerAwarePolicy(*reader),
        static_cast<unsigned>(opt.cpu_layers));
    if (gpu_exec) {
      // LLAMA (F3): prompt/chat drive only the Qwen tokenizer. Refuse
      // llama here with a clear error instead of dereferencing null below.
      if (gpu_exec->GetConfig().llama) {
        std::cerr << "Error: llama models are not supported by `prompt`; "
                     "serve them with `superroc serve`.\n";
        return 1;
      }
      PrintModelLoadTime(model_load_start);
      auto prompt_tokens = encode_prompt(gpu_exec->GetTokenizer());
      try {
        auto encoder = LoadQwenVision(opt, *reader);
        if (!opt.image_paths.empty()) {
          AttachImages(opt, messages.back());
          auto vision = PrepareVision(opt, gpu_exec->GetTokenizer(), messages,
                                      encoder, MakerOf(*reader));
          prompt_tokens = vision->tokens;
          gpu_exec->ConfigureVision(std::move(vision), std::move(encoder));
        }
      } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
      }

      if (opt.verbose) {
        const auto& config = gpu_exec->GetConfig();
        std::cout << "[Engine]: AMD " SUPERROC_COMPILED_TARGET " GPU Executor\n"
                  << "Model: " << config.architecture << " ("
                  << config.num_layers
                  << " layers, hidden=" << config.hidden_size
                  << ", heads=" << config.num_attention_heads << ")\n"
                  << "Prompt tokens (" << prompt_tokens.size() << "): ";
        for (const auto t : prompt_tokens) {
          std::cout << "[" << t << ": '"
                    << gpu_exec->GetTokenizer().DecodeToken(t) << "'] ";
        }
        std::cout << "\nMax tokens: " << opt.max_tokens << "\n"
                  << "--- Generation Output ---\n";
      }

      std::unique_ptr<speculative::SpeculativeVerifier> verifier;
      try {
        if (!opt.speculative_backend.empty()) {
          verifier = CreateQwenVerifier(opt, *gpu_exec);
        }
        GenerateQwenGpuResponse(opt, *gpu_exec, verifier.get(), prompt_tokens);
      } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
      }
      return 0;
    }
    std::cerr << "Error creating Qwen GPU executor: " << err << '\n';
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
#endif

  if (!opt.image_paths.empty() || !opt.vision_model_path.empty()) {
    std::cerr << "Image input requires ROCm\n";
    return 1;
  }
  if (!opt.speculative_backend.empty()) {
    std::cerr << "Qwen speculative decoding requires the ROCm backend\n";
    return 1;
  }
  auto generator = models::QwenGenerator::CreateFromGguf(*reader, &err);
  if (!generator) {
    std::cerr << "Error creating Qwen generator: " << err << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  PrintModelLoadTime(model_load_start);

  // LLAMA (F3): the CPU generator path also drives the Qwen tokenizer only.
  if (generator->GetConfig().llama) {
    std::cerr << "Error: llama models are not supported by `prompt`; "
                 "serve them with `superroc serve`.\n";
    return 1;
  }
  const auto prompt_tokens = encode_prompt(generator->GetTokenizer());

  if (opt.verbose) {
    const auto& config = generator->GetConfig();
    std::cout << "[Engine]: CPU (OpenMP Multi-Threaded)\n"
              << "Model: " << config.architecture << " (" << config.num_layers
              << " layers, hidden=" << config.hidden_size
              << ", heads=" << config.num_attention_heads << ")\n"
              << "Prompt tokens: " << prompt_tokens.size() << "\n"
              << "Max tokens: " << opt.max_tokens << "\n"
              << "Temperature: " << opt.sampling.temperature << "\n"
              << "--- Generation Output ---\n";
  }

  models::GenerationOptions gen_opts;
  gen_opts.max_new_tokens = opt.max_tokens;
  gen_opts.sampling = opt.sampling;

  const auto start_time = std::chrono::steady_clock::now();
  std::size_t generated_count = 0;

  const auto tokens = generator->Generate(
      prompt_tokens, gen_opts,
      [&](tokenization::TokenId, std::string_view piece) -> bool {
        std::cout << piece << std::flush;
        ++generated_count;
        return true;
      });

  std::cout << "\n";

  if (opt.verbose && generated_count > 0) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start_time);
    const double sec = static_cast<double>(elapsed.count()) / 1000.0;
    const double tok_per_sec =
        (sec > 0.0) ? (static_cast<double>(generated_count) / sec) : 0.0;
    std::cout << "Generated " << generated_count << " tokens on CPU in " << sec
              << "s (" << tok_per_sec << " tok/s)\n";
  }

  return 0;
}

int RunChat(std::span<const char* const> args) {
  std::string parse_err;
  const auto opt_res = ParseTextOptions(args, &parse_err, "chat");
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintChatHelp("superroc");
      return 2;
    }
    PrintChatHelp("superroc");
    return 0;
  }

  auto opt = *opt_res;
  if (opt.model_path.empty()) {
    std::cout << "superroc chat: interactive conversation mode\n"
              << "(Specify --model <PATH.gguf> to load model weights)\n";
    return 0;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  std::string err;
  auto reader_owner =
      superroc::core::GgufReader::OpenFile(opt.model_path, &err);
  if (!reader_owner) {
    std::cerr << "Error loading GGUF model '" << opt.model_path << "': " << err
              << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  const std::shared_ptr<const superroc::core::GgufReader> reader(
      std::move(reader_owner));
  ResolvePromptSampling(*reader, &opt);

#if defined(ENGINE_ENABLE_HIP)
  if (IsDeepSeekV4Flash(*reader)) {
    if (!opt.image_paths.empty() || !opt.vision_model_path.empty()) {
      std::cerr << "DeepSeek does not support image input\n";
      return 2;
    }
    return RunDeepSeekChat(opt, *reader, model_load_start);
  }
#else
  if (IsDeepSeekV4Flash(*reader)) {
    std::cerr << "DeepSeek V4 Flash requires ENGINE_ENABLE_HIP=ON\n";
    return 1;
  }
#endif

  const tokenization::QwenTokenizer* tokenizer = nullptr;
  std::string architecture;
  std::unique_ptr<models::QwenGenerator> generator;
#if defined(ENGINE_ENABLE_HIP)
  std::unique_ptr<hip::QwenGpuExecutor> gpu_executor;
  std::shared_ptr<models::qwen::vision::Encoder> vision_encoder;
  std::unique_ptr<speculative::SpeculativeVerifier> verifier;
  std::shared_ptr<models::qwen38_flash_next::Model> flash_model;
  std::unique_ptr<models::qwen38_flash_next::Session> flash_session;
  if (superroc::core::IsModelFamily(
          reader->GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kQwen4Exp)) {
    flash_model = LoadFlashNextModel(opt, *reader, model_load_start);
    if (!flash_model)
      return 1;
    flash_session = flash_model->CreateSession(
        opt.speculative_backend.empty()
            ? superroc::core::SessionMode::kAutoregressive
            : superroc::core::SessionMode::kSpeculative,
        kDefaultContext, &err);
    if (!flash_session) {
      std::cerr << "Flash-Next session failed: " << err << '\n';
      return 1;
    }
    tokenizer = &flash_model->tokenizer();
    architecture = std::string(superroc::core::ModelFamilyArch(
        superroc::core::ModelFamilyId::kQwen4Exp));
    vision_encoder = flash_model->VisionEncoder();
  }
  int device_count = 0;
  if (tokenizer == nullptr && !opt.force_cpu &&
      hipGetDeviceCount(&device_count) == hipSuccess && device_count > 0) {
    gpu_executor = hip::QwenGpuExecutor::CreateFromGguf(
        reader, &err, /*max_context=*/4096, GlimmerAwarePolicy(*reader));
    if (!gpu_executor) {
      std::cerr << "Error creating Qwen GPU executor: " << err << '\n';
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    try {
      vision_encoder = LoadQwenVision(opt, *reader);
      if (!opt.speculative_backend.empty()) {
        verifier = CreateQwenVerifier(opt, *gpu_executor);
      }
    } catch (const std::exception& exception) {
      std::cerr << exception.what() << '\n';
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    // LLAMA (F3): chat drives only the Qwen tokenizer. Refuse llama here
    // with a clear error instead of dereferencing null below.
    if (gpu_executor->GetConfig().llama) {
      std::cerr << "Error: llama models are not supported by `chat`; "
                   "serve them with `superroc serve`.\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    tokenizer = &gpu_executor->GetTokenizer();
    architecture = gpu_executor->GetConfig().architecture;
    if (opt.verbose)
      std::cout << "[Engine]: AMD " SUPERROC_COMPILED_TARGET " GPU Executor\n";
  }
#endif
  if (tokenizer == nullptr) {
    if (!opt.image_paths.empty() || !opt.vision_model_path.empty()) {
      std::cerr << "Image input requires ROCm\n";
      return 1;
    }
    if (!opt.speculative_backend.empty()) {
      std::cerr << "Qwen speculative decoding requires the ROCm backend\n";
      return 1;
    }
    generator = models::QwenGenerator::CreateFromGguf(*reader, &err);
    if (!generator) {
      std::cerr << "Error creating Qwen generator: " << err << '\n';
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    // LLAMA (F3): the CPU chat path also drives the Qwen tokenizer only.
    if (generator->GetConfig().llama) {
      std::cerr << "Error: llama models are not supported by `chat`; "
                   "serve them with `superroc serve`.\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    tokenizer = &generator->GetTokenizer();
    architecture = generator->GetConfig().architecture;
    if (opt.verbose)
      std::cout << "[Engine]: CPU (OpenMP Multi-Threaded)\n";
  }
  PrintModelLoadTime(model_load_start);

  std::cout << "=== SuperROC Interactive Chat (" << architecture << ") ===\n"
            << "Type 'exit' or Ctrl+D to quit.\n\n";

  std::vector<tokenization::ChatMessage> history;
  if (!opt.system_prompt.empty()) {
    history.push_back(
        {tokenization::ChatRole::kSystem, opt.system_prompt, "", ""});
  }

  bool first_turn = true;
  std::string user_input;
  while (true) {
    std::cout << ">>> User: " << std::flush;
    if (!std::getline(std::cin, user_input)) {
      break;
    }
    if (user_input == "exit" || user_input == "quit") {
      break;
    }
    if (user_input.empty()) {
      continue;
    }

    history.push_back({tokenization::ChatRole::kUser, user_input, "", ""});
    const auto reasoning = PromptReasoningOptions(opt);
    std::vector<tokenization::ContentSpan> content_spans;
    // Same family dispatch as `prompt` (Flint, MiniCPM5, Muse Glimmer, LFM2,
    // Inkling 2).
    const auto rendered_prompt =
        RenderChatForModel(*reader, tokenizer, history, reasoning,
                           opt.add_vision_id, &content_spans);
    if (!rendered_prompt.has_value()) {
      return 1;
    }

    auto prompt_tokens = tokenization::QwenChatTemplate::EncodeRendered(
        *tokenizer, *rendered_prompt, 0, rendered_prompt->size(), content_spans,
        {});

    std::cout << "<<< Assistant: ";
    std::string assistant_reply;

    try {
#if defined(ENGINE_ENABLE_HIP)
      if (first_turn)
        AttachImages(opt, history.back());
      first_turn = false;
      if (!opt.image_paths.empty()) {
        auto vision = PrepareVision(opt, *tokenizer, history, vision_encoder,
                                    MakerOf(*reader));
        prompt_tokens = vision->tokens;
        if (flash_session)
          flash_session->ConfigureVision(vision);
        if (gpu_executor)
          gpu_executor->ConfigureVision(vision, vision_encoder);
      }
      if (flash_model) {
        if (GenerateFlashNextResponse(opt, *flash_model, *flash_session,
                                      prompt_tokens, &assistant_reply) != 0)
          return 1;
      } else if (gpu_executor != nullptr) {
        GenerateQwenGpuResponse(opt, *gpu_executor, verifier.get(),
                                prompt_tokens, &assistant_reply);
      } else
#endif
      {
        models::GenerationOptions generation;
        generation.max_new_tokens = opt.max_tokens;
        generation.sampling = opt.sampling;
        (void)generator->Generate(
            prompt_tokens, generation,
            [&](tokenization::TokenId, std::string_view piece) {
              std::cout << piece << std::flush;
              assistant_reply += piece;
              return true;
            });
        std::cout << '\n';
      }
    } catch (const std::exception& exception) {
      std::cerr << "Generation failed: " << exception.what() << '\n';
      return 1;
    }

    std::cout << '\n';
    tokenization::ChatMessage reply{tokenization::ChatRole::kAssistant, ""};
    if (!ApplyThinking(MakerOf(*reader), reasoning).off) {
      constexpr std::string_view end = "</think>";
      const auto boundary = assistant_reply.find(end);
      reply.thought = assistant_reply.substr(0, boundary);
      if (boundary != std::string::npos) {
        reply.content = assistant_reply.substr(boundary + end.size());
      }
    } else {
      reply.content = std::move(assistant_reply);
    }
    history.push_back(std::move(reply));
  }

  return 0;
}

}  // namespace superroc::cli
