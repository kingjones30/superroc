#include <unistd.h>

#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "src/cli/serve/inference_backend.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/image.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "tests/testing/arguments.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {
using namespace superroc;
using Backend = server::InferenceBackend;

void Require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error(std::string(message));
}

std::string Lower(std::string value) {
  for (auto& character : value) {
    character =
        static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
  }
  return value;
}

server::ChatRequest ImageRequest(const std::filesystem::path& image) {
  server::ChatRequest request;
  // This 16-token recognition check evaluates the answer, not a thinking trace.
  request.reasoning.enabled = false;
  request.messages.emplace_back(tokenization::ChatRole::kUser,
                                "Describe the dominant color of this image, "
                                "then explain it in a full sentence.");
  request.messages.back().images.push_back(
      {0, std::make_shared<const std::vector<std::uint8_t>>(
              core::ReadImageFile(image))});
  return request;
}

void CheckConcurrent(Backend& backend,
                     std::span<const server::ChatRequest> requests,
                     std::span<const Backend::Result> expected,
                     const sampling::SamplingConfig& sampling,
                     bool timed_mtp = false) {
  std::vector<std::shared_ptr<Backend::GenerationRequest>> pending;
  for (const auto& request : requests)
    pending.push_back(backend.start_chat(request, 16, sampling));
  std::size_t width = 1;
  for (std::size_t i = 0; i < pending.size(); ++i) {
    const auto result = pending[i]->Wait();
    Require(result.tokens == expected[i].tokens,
            "concurrent image request changed token IDs");
    Require(result.draft_accepted_tokens <= result.draft_tokens,
            "image request accepted more tokens than it drafted");
    // Flash-Next's greedy controller measures batch cost and may select a
    // different depth at C4. Seeded sampling must replay both draws and depth.
    if (!timed_mtp || sampling.uses_random_sampling())
      Require(
          result.draft_tokens == expected[i].draft_tokens &&
              result.draft_accepted_tokens == expected[i].draft_accepted_tokens,
          "concurrent image request changed proposal/acceptance accounting");
    width = std::max(width, result.physical_execution_width);
  }
  Require(width > 1, "image test did not exercise a shared decode batch");
  std::cout << "image concurrency=" << requests.size()
            << " physical_width=" << width << '\n';
}

// How far (mean KL over 16 steps, in nats) a prompt read in two passes may
// come out from the same prompt read in one. A pass below 128 rows takes other
// prompt kernels than a wider one and rounds otherwise. Measured with
// qwen38_flash_next_picture_split_probe on Qwen4 35B: 0.28 at most with a
// picture, 0.45 at most when words stand in the picture's place. The limit
// finds only a gross break: positions counted wrongly on purpose reached 0.16,
// no more than sound cuts. CheckFlashPictureCuts finds those, it compares bits.
constexpr double kPassSizeMeanKl = 0.5;

void CheckFlashIncrementalOracle(
    const std::shared_ptr<models::qwen38_flash_next::Model>& model,
    const server::ChatRequest& request, const Backend::Result& cached) {
  const auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          model->tokenizer(), request.messages, {},
          tokenization::ResolveQwenChatOptions(request.reasoning,
                                               request.add_vision_id),
          model->VisionEncoder()->identity(), model->MaxContext()));
  const std::vector<std::int32_t> tokens(prompt->tokens.begin(),
                                         prompt->tokens.end());
  std::string error;
  auto incremental =
      model->CreateSession(superroc::core::SessionMode::kAutoregressive,
                           model->MaxContext(), &error);
  auto bulk = model->CreateSession(superroc::core::SessionMode::kAutoregressive,
                                   model->MaxContext(), &error);
  Require(incremental && bulk, error);
  incremental->ConfigureVision(prompt);
  bulk->ConfigureVision(prompt);
  Require(incremental->Sync(
              std::span(tokens).first(cached.cached_prompt_tokens), &error),
          error);
  Require(incremental->Sync(tokens, &error) && bulk->Sync(tokens, &error),
          error);
  std::vector<tokenization::TokenId> generated;
  double max_kl = 0, mean_kl = 0;
  unsigned steps = 0;
  float max_logit_error = 0;
  for (std::size_t i = 0; i < 16; ++i) {
    const auto left = incremental->Logits();
    const auto right = bulk->Logits();
    const float left_max = *std::max_element(left.begin(), left.end());
    const float right_max = *std::max_element(right.begin(), right.end());
    double left_sum = 0, right_sum = 0;
    for (std::size_t j = 0; j < left.size(); ++j) {
      Require(std::isfinite(left[j]) && std::isfinite(right[j]),
              "nonfinite Flash image logits");
      left_sum += std::exp(static_cast<double>(left[j] - left_max));
      right_sum += std::exp(static_cast<double>(right[j] - right_max));
      max_logit_error =
          std::max(max_logit_error, OrInf(std::abs(left[j] - right[j])));
    }
    double kl = 0;
    for (std::size_t j = 0; j < left.size(); ++j) {
      const double log_p = left[j] - left_max - std::log(left_sum);
      const double log_q = right[j] - right_max - std::log(right_sum);
      kl += std::exp(log_p) * (log_p - log_q);
    }
    max_kl = std::max(max_kl, OrInf(kl));
    mean_kl += OrInf(kl);
    ++steps;
    const auto token = static_cast<std::int32_t>(
        std::max_element(left.begin(), left.end()) - left.begin());
    if (model->IsStopToken(token))
      break;
    generated.push_back(static_cast<tokenization::TokenId>(token));
    Require(
        incremental->Evaluate(token, &error) && bulk->Evaluate(token, &error),
        error);
  }
  mean_kl /= steps;
  std::cout << "Flash fresh incremental oracle exact="
            << (generated == cached.tokens) << " prompt=" << tokens.size()
            << " cut=" << cached.cached_prompt_tokens
            << " picture_end=" << prompt->rope.PrefixLength()
            << " bulk_incremental_max_logit_error=" << max_logit_error
            << " max_KL_temperature1=" << max_kl
            << " mean_KL_temperature1=" << mean_kl << '\n';
  Require(generated == cached.tokens,
          "Flash snapshot changed incremental inference");
  Require(mean_kl <= kPassSizeMeanKl,
          "Flash image continuation is further from one pass than the rounding "
          "of other pass sizes");
}

/// A cut through a prompt with pictures must change no bit as long as both
/// sides run the kernels of the uncut pass: positions on three axes, mask,
/// recurrent state and the picture's own rows all cross it.
void CheckFlashPictureCuts(
    const std::shared_ptr<models::qwen38_flash_next::Model>& model,
    const std::filesystem::path& images) {
  std::string error;
  auto session = model->CreateSession(core::SessionMode::kAutoregressive,
                                      model->MaxContext(), &error);
  Require(session != nullptr, error);
  const auto prepare = [&](std::span<const char* const> names) {
    server::ChatRequest request = ImageRequest(images / names.front());
    for (const auto* name : names.subspan(1))
      request.messages.back().images.push_back(
          {0, std::make_shared<const std::vector<std::uint8_t>>(
                  core::ReadImageFile(images / name))});
    return std::make_shared<const models::qwen::vision::Prompt>(
        models::qwen::vision::Prepare(
            model->tokenizer(), request.messages, {},
            tokenization::ResolveQwenChatOptions(request.reasoning),
            model->VisionEncoder()->identity(), model->MaxContext()));
  };
  // The logits of the prompt and of three replies behind it, and the state.
  struct Outcome {
    std::vector<float> logits;
    std::vector<std::uint8_t> state;
  };
  const auto read =
      [&](const std::shared_ptr<const models::qwen::vision::Prompt>& prompt,
          std::initializer_list<std::size_t> cuts) {
        const std::vector<std::int32_t> tokens(prompt->tokens.begin(),
                                               prompt->tokens.end());
        session->Reset();
        session->ConfigureVision(prompt);
        for (const auto cut : cuts)
          Require(session->Sync(std::span(tokens).first(cut), &error), error);
        Require(session->Sync(tokens, &error), error);
        Outcome outcome;
        const auto snapshot = session->SaveSnapshot(&error);
        Require(snapshot != nullptr, error);
        outcome.state.resize(snapshot->SizeBytes());
        Require(snapshot->CopyTo(outcome.state), "cannot copy the state");
        for (int step = 0; step < 4; ++step) {
          const auto logits = session->Logits();
          outcome.logits.insert(outcome.logits.end(), logits.begin(),
                                logits.end());
          const auto token = static_cast<std::int32_t>(
              std::max_element(logits.begin(), logits.end()) - logits.begin());
          Require(session->Evaluate(token, &error), error);
        }
        return outcome;
      };
  const auto check = [&](const Outcome& expected, const Outcome& cut,
                         const std::string& where) {
    Require(std::ranges::equal(expected.logits, cut.logits),
            "a cut in a prompt with pictures changed logits: " + where);
    Require(expected.state == cut.state,
            "a cut in a prompt with pictures changed the state: " + where);
  };

  // From 128 rows on, a pass takes the wide prompt kernels: a prompt cut
  // anywhere between two such passes against the same prompt in one.
  constexpr std::array long_names{"red.png", "blue-wide.png", "blue.png",
                                  "blue-wide.png", "red.png"};
  const auto many = prepare(long_names);
  const auto size = many->tokens.size();
  Require(size > 2 * 128 + 64, "the prompt with five pictures is too short");
  std::vector<std::size_t> cuts;
  for (std::size_t cut = 128; cut + 128 <= size; cut += 7)
    cuts.push_back(cut);
  for (const auto& image : many->images) {
    const std::size_t begin = image.grid.offset;
    const auto end = begin + std::size_t{image.grid.height} * image.grid.width;
    for (const auto cut : {begin, begin + 1, end - 1, end, end + 1}) {
      if (cut >= 128 && cut + 128 <= size)
        cuts.push_back(cut);
    }
  }
  const auto whole = read(many, {});
  for (const auto cut : cuts)
    check(whole, read(many, {cut}),
          std::to_string(cut) + " of " + std::to_string(size));

  // Passes of 32 to 95 rows share one route too, another than the wide one:
  // every such cut through one picture leaves the same bits.
  constexpr std::array short_names{"blue-wide.png"};
  const auto one = prepare(short_names);
  const auto length = one->tokens.size();
  Require(length >= 95 + 32 && length <= 95 + 65,
          "the prompt with one picture has another size than the check needs");
  const auto& grid = one->images.front().grid;
  std::size_t inside = 0;
  const auto middle = read(one, {length / 2});
  for (std::size_t cut = length - 95; cut <= 95; cut += 5) {
    inside += cut > grid.offset && cut < grid.offset + grid.height * grid.width;
    check(middle, read(one, {cut}),
          std::to_string(cut) + " of " + std::to_string(length));
  }
  Require(inside >= 5, "the short cuts do not cross the picture");
  std::cout << "cuts through pictures exact: " << cuts.size() << " of " << size
            << " tokens, " << inside << " of " << length << " tokens\n";
}

void CheckQwenIncrementalOracle(
    const std::shared_ptr<const hip::QwenGpuModel>& model,
    const server::ChatRequest& request, const Backend::Result& previous,
    const Backend::Result& cached) {
  const auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          model->GetTokenizer(), request.messages, {},
          tokenization::ResolveQwenChatOptions(request.reasoning,
                                               request.add_vision_id),
          model->VisionEncoder()->identity(), 1024));
  hip::QwenGpuExecutor incremental(model, 1024);
  incremental.ConfigureVision(prompt, model->VisionEncoder());
  const auto tokens = std::span(prompt->tokens);
  // Replay the same execution history: the retained reply used decode
  // arithmetic, not matrix prefill. The separate cold comparison below
  // deliberately continues to check that stronger guarantee.
  (void)incremental.ForwardPromptBatch(tokens.first(previous.prompt_tokens));
  for (std::size_t i = previous.prompt_tokens; i < cached.cached_prompt_tokens;
       ++i)
    (void)incremental.ForwardToken(tokens[i], i);
  auto next = incremental.ForwardPromptBatch(
      tokens.subspan(cached.cached_prompt_tokens), cached.cached_prompt_tokens);
  std::vector<tokenization::TokenId> generated;
  for (std::size_t i = 0; i < cached.tokens.size(); ++i) {
    generated.push_back(next);
    next = incremental.ForwardToken(next, tokens.size() + i);
  }
  std::cout << "Qwen fresh live-history oracle exact="
            << (generated == cached.tokens)
            << " prefix=" << cached.cached_prompt_tokens
            << " total=" << tokens.size() << '\n';
  Require(generated == cached.tokens,
          "Qwen snapshot changed incremental inference");

  // Separate chunk invariance from replaying a generation history: BF16 BLAS
  // selected different reductions for the two batch shapes despite identical
  // normed rows, which amplified into different continuation tokens.
  incremental.Reset();
  (void)incremental.ForwardPromptBatch(tokens.first(previous.prompt_tokens));
  (void)incremental.ForwardPromptBatch(tokens.subspan(previous.prompt_tokens),
                                       previous.prompt_tokens);
  const auto split_logits = incremental.CopyLastLogits();
  const std::vector<float> expected(split_logits.begin(), split_logits.end());
  incremental.Reset();
  (void)incremental.ForwardPromptBatch(tokens);
  const auto cold_logits = incremental.CopyLastLogits();
  Require(std::ranges::equal(expected, cold_logits),
          "Qwen image prefill logits changed with chunk boundaries");
}

void CheckAppendSnapshotOracle(
    const std::shared_ptr<const hip::QwenGpuModel>& qwen,
    const std::shared_ptr<models::qwen38_flash_next::Model>& flash,
    const std::filesystem::path& images) {
  auto request = ImageRequest(images / "red.png");
  request.messages.emplace_back(tokenization::ChatRole::kAssistant, "Red.");
  request.messages.emplace_back(tokenization::ChatRole::kUser,
                                "Name only the newest image's color.");
  request.messages.back().images.push_back(
      {0, std::make_shared<const std::vector<std::uint8_t>>(
              core::ReadImageFile(images / "blue.png"))});
  const auto& tokenizer = flash ? flash->tokenizer() : qwen->GetTokenizer();
  const auto encoder = flash ? flash->VisionEncoder() : qwen->VisionEncoder();
  const auto full = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages, {},
          tokenization::ResolveQwenChatOptions(request.reasoning),
          encoder->identity(), 1024));
  const auto equal_logits = [](std::span<const float> a,
                               std::span<const float> b) {
    Require(!a.empty() && a.size() == b.size(), "missing append oracle logits");
    float maximum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      Require(std::isfinite(a[i]) && std::isfinite(b[i]),
              "nonfinite append logits");
      maximum = std::max(maximum, OrInf(std::abs(a[i] - b[i])));
    }
    std::cout << " append_max_logit_error=" << maximum << '\n';
    Require(maximum == 0, "attaching a future image changed computed state");
  };
  for (std::size_t image = 0; image < full->images.size(); ++image) {
    const auto count = full->images[image].grid.offset;
    auto before = std::make_shared<models::qwen::vision::Prompt>(*full);
    before->images.resize(image);
    before->rope = full->rope.Prefix(count);
    const auto identity = full->IdentityForPrefix(count);
    before->cache_identity.assign(identity.begin(), identity.end());
    if (flash) {
      const std::vector<std::int32_t> tokens(full->tokens.begin(),
                                             full->tokens.end());
      for (const auto mode : {core::SessionMode::kAutoregressive,
                              core::SessionMode::kSpeculative}) {
        if (mode == core::SessionMode::kSpeculative && !flash->HasMtp())
          continue;
        std::string error;
        auto delayed = flash->CreateSession(mode, 1024, &error);
        auto attached = flash->CreateSession(mode, 1024, &error);
        auto restored = flash->CreateSession(mode, 1024, &error);
        Require(delayed && attached && restored, error);
        delayed->ConfigureVision(before);
        attached->ConfigureVision(full);
        Require(delayed->Sync(std::span(tokens).first(count), &error), error);
        Require(attached->Sync(std::span(tokens).first(count), &error), error);
        equal_logits(delayed->Logits(), attached->Logits());
        delayed->ConfigureVision(full);
        Require(delayed->Position() == count, "image append reset the prefix");
        auto snapshot = delayed->SaveSnapshot(&error);
        Require(snapshot != nullptr, error);
        restored->ConfigureVision(full);
        Require(restored->RestoreSnapshot(*snapshot, &error), error);
        restored->ConfigureVision(full);
        Require(delayed->Sync(tokens, &error) &&
                    attached->Sync(tokens, &error) &&
                    restored->Sync(tokens, &error),
                error);
        equal_logits(delayed->Logits(), attached->Logits());
        equal_logits(delayed->Logits(), restored->Logits());
        sampling::SamplingConfig config;
        config.temperature = 0.8F;
        config.top_k = 20;
        config.seed = 1234;
        sampling::SamplerState a(config, full->tokens), b(config, full->tokens);
        models::qwen38_flash_next::Session::DecodeResult left, right;
        Require(delayed->DecodeStep(4, a, &left, &error) &&
                    restored->DecodeStep(4, b, &right, &error),
                error);
        Require(left.tokens == right.tokens && left.stop == right.stop,
                "restored appended image changed sampled AR/MTP decoding");
      }
    } else {
      hip::QwenGpuExecutor delayed(qwen, 1024), attached(qwen, 1024),
          restored(qwen, 1024);
      const auto tokens = std::span(full->tokens);
      delayed.ConfigureVision(before, encoder);
      attached.ConfigureVision(full, encoder);
      (void)delayed.ForwardPromptBatch(tokens.first(count));
      (void)attached.ForwardPromptBatch(tokens.first(count));
      equal_logits(delayed.CopyLastLogits(), attached.CopyLastLogits());
      delayed.ConfigureVision(full, encoder);
      auto snapshot = delayed.SaveSnapshot(count);
      Require(snapshot->PayloadBytes() ==
                  delayed.SnapshotPayloadBytes(count) +
                      image * sizeof(models::qwen::vision::ImageGrid),
              "snapshot accounts only consumed image metadata");
      restored.ConfigureVision(full, encoder);
      restored.RestoreSnapshot(*snapshot);
      restored.ConfigureVision(full, encoder);
      int cancellation_checks = 0;
      restored.SetCancellationCheck([&] { return ++cancellation_checks >= 5; });
      bool vision_cancelled = false;
      try {
        (void)restored.ForwardPromptBatch(tokens.subspan(count), count);
      } catch (const std::runtime_error& error) {
        vision_cancelled =
            std::string_view(error.what()) == "vision encoding cancelled";
      }
      Require(vision_cancelled && cancellation_checks == 5,
              "prefill must observe cancellation inside image encoding");
      restored.SetCancellationCheck({});
      restored.RestoreSnapshot(*snapshot);
      restored.ConfigureVision(full, encoder);
      (void)restored.ForwardPromptBatch(tokens.subspan(count), count);
      (void)delayed.ForwardPromptBatch(tokens.subspan(count), count);
      (void)attached.ForwardPromptBatch(tokens.subspan(count), count);
      equal_logits(delayed.CopyLastLogits(), restored.CopyLastLogits());

      // The completed image embedding is reusable after restoration, so the
      // next cancellation reaches the text layers rather than the encoder.
      restored.RestoreSnapshot(*snapshot);
      restored.ConfigureVision(full, encoder);
      cancellation_checks = 0;
      restored.SetCancellationCheck([&] { return ++cancellation_checks >= 5; });
      bool cancelled = false;
      try {
        (void)restored.ForwardPromptBatch(tokens.subspan(count), count);
      } catch (const std::runtime_error& error) {
        cancelled = std::string_view(error.what()) == "Qwen prefill cancelled";
      }
      Require(cancelled && cancellation_checks == 5,
              "prefill must observe cancellation within the layer stack");
      // Exercise bounded submission too, against the uncancellable executor.
      restored.SetCancellationCheck([] { return false; });
      restored.RestoreSnapshot(*snapshot);
      restored.ConfigureVision(full, encoder);
      (void)restored.ForwardPromptBatch(tokens.subspan(count), count);
      equal_logits(delayed.CopyLastLogits(), attached.CopyLastLogits());
      equal_logits(delayed.CopyLastLogits(), restored.CopyLastLogits());
    }
  }
  std::cout << "text/image and image/image snapshot oracle: exact\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 || !superroc::test::ExpandArguments(argc, argv))
    return 77;
  try {
    bool disk_only = false;
    bool append_only = false;
    bool known = argc >= 4;
    // Without a name the engine takes mmproj-BF16.gguf beside the model. The
    // published picture files are called after their model.
    const char* picture_file = std::getenv("SUPERROC_FN_MMPROJ");
    for (int i = 4; i < argc; ++i) {
      const std::string_view option(argv[i]);
      if (option == "--disk-only")
        disk_only = true;
      else if (option == "--append-only")
        append_only = true;
      else if (option == "--pictures" && i + 1 < argc)
        picture_file = argv[++i];
      else
        known = false;
    }
    Require(known && !(disk_only && append_only),
            "usage: qwen_vision_serving_test MODEL DRAFT_OR_DASH "
            "IMAGE_DIRECTORY [--disk-only|--append-only] [--pictures FILE]");
    const std::string model_path(argv[1]);
    const std::string draft = std::string_view(argv[2]) == "-" ? "" : argv[2];
    const std::filesystem::path images(argv[3]);
    std::string error;
    auto reader = std::shared_ptr<const core::GgufReader>(
        core::GgufReader::OpenFile(model_path, &error));
    Require(reader != nullptr, error);
    constexpr std::uint32_t context = 1024;
    const bool flash =
        reader->GetMetadataString("general.architecture") == "qwen4exp";
    server::TextSpeculativeConfig speculative;
    speculative.backend = draft.empty()
                              ? server::TextSpeculativeBackend::kDisabled
                          : flash ? server::TextSpeculativeBackend::kMtp
                                  : server::TextSpeculativeBackend::kDFlash;
    speculative.draft_model_path = draft;
    std::shared_ptr<const hip::QwenGpuModel> qwen;
    std::shared_ptr<models::qwen38_flash_next::Model> qfn;
    if (flash) {
      // Without a name the engine takes mmproj-BF16.gguf beside the model. The
      // published picture files are called after their model.
      const char* picture_file = std::getenv("SUPERROC_FN_MMPROJ");
      qfn = models::qwen38_flash_next::Model::Load(
          model_path,
          {.max_context = context,
           .mtp_model_path = draft,
           .vision_model_path = picture_file == nullptr ? "" : picture_file},
          &error);
      Require(qfn != nullptr, error);
      if (qfn->VisionEncoder() == nullptr) {
        std::cout << "skipped: no mmproj-BF16.gguf beside " << model_path
                  << " and no picture file is named\n";
        return 77;
      }
    } else {
      auto encoder = models::qwen::vision::Encoder::Open(model_path, {}, 5120);
      Require(encoder != nullptr, "missing vision sidecar");
      qwen =
          hip::QwenGpuModel::CreateFromGguf(reader, &error, std::move(encoder));
      Require(qwen != nullptr, error);
    }
    if (!disk_only)
      CheckAppendSnapshotOracle(qwen, qfn, images);
    if (flash && !disk_only)
      CheckFlashPictureCuts(qfn, images);
    if (append_only)
      return 0;
    const auto load = [&](bool use_spec,
                          const server::TextDiskCacheConfig& cache = {}) {
      auto backend = std::make_unique<Backend>();
      const auto mode =
          use_spec ? speculative : server::TextSpeculativeConfig{};
      auto mode_cache = cache;
      if (!use_spec)
        mode_cache.draft_model_artifact_fingerprint.clear();
      const bool loaded = flash ? backend->load(qfn, &error, context, 4, {}, {},
                                                mode, mode_cache)
                                : backend->load(qwen, &error, context, 4, {},
                                                {}, mode, mode_cache);
      Require(loaded, error);
      return backend;
    };
    std::array requests{
        ImageRequest(images / "red.png"), ImageRequest(images / "blue.png"),
        ImageRequest(images / "blue-wide.png"), server::ChatRequest{}};
    requests[3].messages.emplace_back(
        tokenization::ChatRole::kUser,
        "Continue counting from one, with commas between the numbers.");
    requests[3].reasoning.enabled = false;
    auto ar = load(false);
    sampling::SamplingConfig greedy;
    greedy.temperature = 0;
    sampling::SamplingConfig sampled;
    sampled.temperature = 0.8F;
    sampled.top_k = 30;
    sampled.top_p = 0.9F;
    sampled.min_p = 0.05F;
    sampled.seed = 47;
    std::array<Backend::Result, 4> references;
    std::unique_ptr<Backend> spec;
    if (!disk_only) {
      for (std::size_t i = 0; i < requests.size(); ++i) {
        references[i] = ar->chat(requests[i], 16, greedy);
        Require(!references[i].cache_hit,
                "different images shared a token-only cache entry");
        const auto replay = ar->chat(requests[i], 16, greedy);
        Require(replay.cache_hit && replay.prefill_tokens == 0 &&
                    replay.tokens == references[i].tokens,
                "image prefix replay is not exact");
        std::cout << "AR " << i << ": " << references[i].text << '\n';
      }
      Require(references[0].tokens != references[1].tokens &&
                  references[0].prompt_tokens == references[1].prompt_tokens,
              "same-size different images did not influence generation "
              "independently");
      Require(Lower(references[0].text).find("red") != std::string::npos &&
                  Lower(references[1].text).find("blue") != std::string::npos,
              "solid-color image recognition failed");
      ar.reset();
      ar = load(false);
      CheckConcurrent(*ar, requests, references, greedy);
      if (!draft.empty()) {
        spec = load(true);
        std::array<Backend::Result, 4> speculative_references;
        for (std::size_t i = 0; i < requests.size(); ++i) {
          speculative_references[i] = spec->chat(requests[i], 16, greedy);
          Require(speculative_references[i].tokens == references[i].tokens,
                  "greedy image speculation differs from autoregression");
          Require(speculative_references[i].draft_tokens > 0,
                  "image request bypassed speculative decoding");
        }
        spec.reset();
        spec = load(true);
        CheckConcurrent(*spec, requests, speculative_references, greedy, flash);
      }
      // Sampled replay and per-request RNG independence. Existing sampler
      // suites cover the distribution itself; this checks image-path
      // integration.
      for (auto* backend : {ar.get(), spec.get()}) {
        if (!backend)
          continue;
        std::array<Backend::Result, 4> expected;
        for (std::size_t i = 0; i < requests.size(); ++i) {
          expected[i] = backend->chat(requests[i], 16, sampled);
          Require(expected[i].tokens ==
                      backend->chat(requests[i], 16, sampled).tokens,
                  "seeded image generation is not reproducible");
        }
        CheckConcurrent(*backend, requests, expected, sampled,
                        flash && backend == spec.get());
        auto interrupted = requests[0];
        interrupted.messages.back().content =
            "Name the image color, then count from one to one hundred.";
        for (const auto& sampling : {greedy, sampled}) {
          const auto expected = backend->chat(interrupted, 8, sampling);
          std::size_t pieces = 0;
          const auto cancelled =
              backend->chat(interrupted, 128, sampling, {},
                            [&](std::string_view) { return ++pieces < 3; });
          Require(cancelled.cancelled,
                  "image cancellation fixture did not interrupt generation");
          const auto resumed = backend->chat(interrupted, 8, sampling);
          Require(resumed.cache_hit && resumed.prefill_tokens == 0 &&
                      resumed.tokens == expected.tokens,
                  "cancelled image request lost its exact reusable frontier");
        }
        std::cout << "image cancellation/resume exact, speculative="
                  << (backend == spec.get()) << '\n';
      }
    } else {
      references[0] = ar->chat(requests[0], 16, greedy);
    }
    // Cancellation above introduces a fifth independent prompt into four
    // slots. Re-establish the conversation before requiring live-prefix reuse.
    const auto root_replay = ar->chat(requests[0], 16, greedy);
    Require(root_replay.tokens == references[0].tokens,
            "image root changed after cancellation or cache eviction");
    references[0] = root_replay;
    auto continuation = requests[0];
    continuation.messages.emplace_back(tokenization::ChatRole::kAssistant,
                                       references[0].text);
    continuation.messages.emplace_back(
        tokenization::ChatRole::kUser,
        "What color did you see? Explain in one sentence.");
    auto multi_image = requests[0];
    multi_image.messages.back().content =
        "Reply with two color names only: first image, then second image.";
    multi_image.messages.back().images.push_back(
        requests[1].messages.back().images.front());
    const auto continued = ar->chat(continuation, 16, greedy);
    Require(continued.cache_hit && continued.cached_prompt_tokens > 0 &&
                continued.prefill_tokens > 0,
            "image continuation did not reuse its prefix");
    if (!disk_only) {
      const auto multiple = ar->chat(multi_image, 32, greedy);
      std::cout << "multiple images: " << multiple.text << '\n';
      const auto colors = Lower(multiple.text);
      Require(colors.find("red") != std::string::npos &&
                  colors.find("blue") != std::string::npos &&
                  colors.find("red") < colors.find("blue"),
              "multiple image order/content was lost");
    }
    ar.reset();
    spec.reset();
    // Fresh executors are independent cold oracles for a continued image chat.
    ar = load(false);
    const auto cold_continuation = ar->chat(continuation, 16, greedy);
    const bool continuation_exact =
        cold_continuation.tokens == continued.tokens;
    if (!continuation_exact) {
      std::cout << "continued cache: " << continued.text
                << "\ncontinued cold: " << cold_continuation.text << '\n';
      std::cout << "cached IDs:";
      for (auto token : continued.tokens)
        std::cout << ' ' << token;
      std::cout << "\ncold IDs:";
      for (auto token : cold_continuation.tokens)
        std::cout << ' ' << token;
      std::cout << '\n';
    }
    ar.reset();
    if (!flash)
      CheckQwenIncrementalOracle(qwen, continuation, references[0], continued);
    if (flash)
      CheckFlashIncrementalOracle(qfn, continuation, continued);

    std::array<char, 64> pattern{};
    const std::string temporary = "/tmp/superroc-vision-cache-XXXXXX";
    std::copy(temporary.begin(), temporary.end(), pattern.begin());
    Require(::mkdtemp(pattern.data()) != nullptr, "cannot create test cache");
    struct Cleanup {
      std::filesystem::path path;
      ~Cleanup() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
      }
    } cleanup{pattern.data()};
    server::TextDiskCacheConfig cache{
        .directory = cleanup.path,
        .capacity_bytes = std::size_t{2} << 30,
        .staging_capacity_bytes = std::size_t{512} << 20,
        .model_artifact_fingerprint = core::GgufIdentityHex(*reader)};
    if (!draft.empty()) {
      auto draft_reader = core::GgufReader::OpenFile(draft, &error);
      Require(draft_reader != nullptr, error);
      cache.draft_model_artifact_fingerprint =
          core::GgufIdentityHex(*draft_reader);
    }
    // Disk spacing may retain the stable user frontier rather than another
    // snapshot just a few assistant-prefix tokens later. Bound re-prefill by
    // that actual template suffix, while keeping token equality strict.
    // The in-memory retries above still require zero prefill.
    std::array<std::size_t, 2> disk_frontiers{};
    for (std::size_t i = 0; i < disk_frontiers.size(); ++i) {
      const auto prompt = models::qwen::vision::Prepare(
          flash ? qfn->tokenizer() : qwen->GetTokenizer(), requests[i].messages,
          {},
          tokenization::ResolveQwenChatOptions(requests[i].reasoning,
                                               requests[i].add_vision_id),
          (flash ? qfn->VisionEncoder() : qwen->VisionEncoder())->identity(),
          context);
      disk_frontiers[i] = prompt.stable_prefix_tokens;
      Require(
          disk_frontiers[i] > 0 && disk_frontiers[i] <= prompt.tokens.size(),
          "image prompt has no stable disk frontier");
    }
    const auto restored_prompt = [&](const Backend::Result& result,
                                     std::size_t i) {
      return result.cache_disk_hit &&
             result.cached_prompt_tokens >= disk_frontiers[i] &&
             result.cached_prompt_tokens + result.prefill_tokens ==
                 result.prompt_tokens;
    };
    for (const bool use_spec : {false, true}) {
      if (use_spec && draft.empty())
        continue;
      cache.directory = cleanup.path / (use_spec ? "spec" : "ar");
      auto first = load(use_spec, cache);
      const auto red = first->chat(requests[0], 16, greedy);
      const auto sampled_red = first->chat(requests[0], 16, sampled);
      // Shutdown drains bounded persistence. A GPU-backed Qwen snapshot can
      // occupy most of the staging budget; a second concurrent enqueue is
      // allowed to miss. Qualify restoration independently of disk speed.
      first.reset();
      first = load(use_spec, cache);
      const auto blue = first->chat(requests[1], 16, greedy);
      const auto sampled_blue = first->chat(requests[1], 16, sampled);
      Require(
          red.cache_disk_queued_bytes > 0 && blue.cache_disk_queued_bytes > 0,
          "image snapshots did not reach disk");
      first.reset();
      {
        auto replay = load(use_spec, cache);
        for (const auto i : {0U, 1U}) {
          const auto result = replay->chat(requests[i], 16, sampled);
          std::cout << "sampled disk image=" << i << " speculative=" << use_spec
                    << " hit=" << result.cache_disk_hit
                    << " prefill=" << result.prefill_tokens
                    << " cached=" << result.cached_prompt_tokens
                    << " prompt=" << result.prompt_tokens << " exact="
                    << (result.tokens ==
                        (i == 0 ? sampled_red.tokens : sampled_blue.tokens))
                    << '\n';
          Require(restored_prompt(result, i) &&
                      result.tokens ==
                          (i == 0 ? sampled_red.tokens : sampled_blue.tokens),
                  "disk-restored sampled image replay differs");
        }
      }
      auto restored = load(use_spec, cache);
      for (const auto i : {0U, 1U}) {
        const auto result = restored->chat(requests[i], 16, greedy);
        std::cout << "disk image=" << i << " speculative=" << use_spec
                  << " hit=" << result.cache_disk_hit
                  << " prefill=" << result.prefill_tokens << " exact="
                  << (result.tokens == (i == 0 ? red.tokens : blue.tokens))
                  << '\n';
        Require(restored_prompt(result, i) &&
                    result.tokens == (i == 0 ? red.tokens : blue.tokens),
                "disk-restored image state or identity differs");
      }
      const auto result = restored->chat(continuation, 16, greedy);
      Require(result.cached_prompt_tokens > red.prompt_tokens,
              "continued image check must reuse generated history");
      if (!flash)
        CheckQwenIncrementalOracle(qwen, continuation, red, result);
      if (flash || !disk_only)
        Require(result.tokens == continued.tokens,
                "disk-restored image continuation differs");
      std::cout << "disk image identity/layout replay exact, speculative="
                << use_spec << '\n';
    }
    if (!disk_only)
      Require(continuation_exact,
              "continued image cache differs from cold prefill");
    std::cout << (disk_only ? "image disk restoration: passed\n"
                            : "image AR/speculation, sampling, concurrency and "
                              "disk restoration: passed\n");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
