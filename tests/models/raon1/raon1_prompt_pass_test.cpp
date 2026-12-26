// Raon-1 mini: a prompt read the way the server reads it, in batch passes of
// Session::EvaluateBatch, against the same model reading one token at a time.
// The switches are the server's: `--recipe tuned` applies the family's tuned
// ones (grouped 8-bit experts and dense products, fused attention, the
// lane-spread delta scan), without it a plain start.
//
// Eight short prompts take one pass each. Eight beginnings of one long text
// end before, at and behind the passes' limits, so that later passes need the
// cache rows, the convolution history and the recurrent state of earlier ones.
//
// usage: raon1_prompt_pass_test [model.gguf] [--recipe tuned]
// The model file can come from RAON1_TARGET_MODEL. Exit 0 pass, 1 fail, 77
// skipped (no file named).

#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/recipe.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/engine.hpp"
#include "tests/testing/prompt_pass.hpp"

namespace {

namespace raon1 = superroc::models::raon1;
using superroc::test::PromptReader;
using superroc::test::PromptTokens;

// Whole kernels end 0.003 to 0.02 apart. With one of them broken on purpose
// (the last row left out by the attention, the experts or the shared expert,
// the cache read one row off, the convolution history or the delta state not
// carried over), the short prompts or the long text end 0.25 to 6 apart.
constexpr double kMaxDivergence = 0.1;

// The server's pass; the prompts below end around its multiples.
constexpr std::size_t kPass = 512;

void Need(bool ok, const std::string& what, const std::string& error) {
  if (!ok)
    throw std::runtime_error(what + ": " + error);
}

PromptReader Reader(const std::shared_ptr<raon1::Model>& model) {
  std::string error;
  constexpr std::uint32_t kContext = 4096;
  const std::shared_ptr<raon1::Session> session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, kContext, &error);
  Need(session != nullptr, "session", error);
  return {
      .reset = [session] { session->Reset(); },
      .read =
          [session](std::span<const std::uint32_t> tokens) {
            const std::vector<std::int32_t> ids(tokens.begin(), tokens.end());
            std::string error;
            for (std::size_t at = 0; at < ids.size(); at += kPass)
              Need(session->EvaluateBatch(
                       std::span(ids).subspan(at,
                                              std::min(kPass, ids.size() - at)),
                       &error),
                   "a prompt pass", error);
          },
      .step =
          [session](std::uint32_t token) {
            std::string error;
            Need(session->Evaluate(static_cast<std::int32_t>(token), &error),
                 "a step", error);
          },
      .logits =
          [session] {
            const auto logits = session->Logits();
            return std::vector<float>(logits.begin(), logits.end());
          }};
}

superroc::test::ServedModel Load(const std::string& path,
                                 const std::optional<std::string>& recipe) {
  const auto applied = superroc::cli::RunFamilyRecipe(
      path, superroc::cli::ParseRecipeChoice(recipe));
  Need(applied.has_value(), path, "its header cannot be read");
  for (const auto& line : applied->log)
    std::cout << line << "\n";
  std::string error;
  const auto file = superroc::core::GgufReader::OpenFile(path, &error);
  Need(file != nullptr, path, error);
  const std::shared_ptr<superroc::tokenization::QwenTokenizer> tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*file, &error);
  Need(tokenizer != nullptr, "tokenizer", error);
  const std::shared_ptr<raon1::Model> model =
      raon1::Model::Load(path, {}, &error);
  Need(model != nullptr, "load", error);
  Need(raon1::BatchedPrefillEnabled(), "SUPERROC_RAON_BATCHED_PREFILL",
       "the batch pass is off");
  Need(raon1::PrefillChunkTokens() == kPass, "the server's pass",
       "it has another length now, change kPass");
  // One cache form and one session for both ways to read.
  const auto reader = Reader(model);
  return {.encode =
              [tokenizer](const std::string& text) {
                const auto ids = tokenizer->Encode(text);
                return PromptTokens{ids.begin(), ids.end()};
              },
          .reference = [reader] { return reader; },
          .served = [reader] { return reader; }};
}

int Run(const std::string& path, const std::optional<std::string>& recipe) {
  const std::vector<std::size_t> lengths = {
      kPass / 4,   kPass - 1,   kPass,     kPass + 2,
      kPass + 100, kPass + 200, 2 * kPass, 2 * kPass + 8};
  const std::vector<std::size_t> plain_lengths = {kPass + 2, kPass + 200};
  const bool ok = superroc::test::CheckPassesAgainstSteps(
      [&](const auto& choice) { return Load(path, choice); }, recipe,
      superroc::test::StoreRoomText(120), lengths, plain_lengths,
      kMaxDivergence);
  std::cout << (ok ? "PASS" : "FAIL") << " raon1_prompt_pass_test\n";
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  std::optional<std::string> recipe;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--recipe" && i + 1 < argc)
      recipe = argv[++i];
    else
      path = argv[i];
  }
  if (const char* named = std::getenv("RAON1_TARGET_MODEL");
      path.empty() && named != nullptr)
    path = named;
  if (path.empty()) {
    std::cerr << "SKIP raon1_prompt_pass_test: RAON1_TARGET_MODEL is not "
                 "set\n";
    return 77;
  }
  try {
    return Run(path, recipe);
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
