// Two-turn cache boundary: after a length-limited first turn the
// drafter-off and drafter-on sessions must store the same row count
// (the last emitted token is not stored), and the second turn's
// top-1 logprobs must be bit-equal for every one of 64 tokens.
// Needs a real model file and a GPU. A missing file prints why and
// returns 77 (skip). A load that fails with both files present fails.
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen38_flash_next/engine.hpp"
#include "tests/testing/arguments.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace sampling = superroc::sampling;

void Require(bool ok, const std::string& what) {
  if (!ok) {
    throw std::runtime_error(what);
  }
}

bool SameBits(double a, double b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// Greedy sampler. Logprobs stay off unless `report` is set: reporting
// does not change the token, it only records the top entry.
sampling::SamplerState MakeSampler(
    const std::vector<sampling::TokenId>& history, bool report) {
  sampling::SamplingConfig config;
  config.seed = 1;
  config.logprobs = report;
  config.logprobs_top_n = report ? 1 : 0;
  return sampling::SamplerState(config, history);
}

std::vector<sampling::TokenId> AsHistory(const std::vector<std::int32_t>& ids) {
  return std::vector<sampling::TokenId>(ids.begin(), ids.end());
}

struct Turn1 {
  std::unique_ptr<qfn::Session> session;
  std::vector<std::int32_t> stored;
  std::vector<std::int32_t> emitted;
  std::uint32_t rows{0};
};

// Drafter on. Stop at the first verify step that fills a 2-token
// budget: that step is the end of the turn, and each step says that its
// budget is all that is left. Steps that emit one token are stored in full.
Turn1 RunOn(const std::shared_ptr<qfn::Model>& model,
            const std::vector<std::int32_t>& prompt) {
  std::string error;
  Turn1 turn;
  turn.session = model->CreateSession(superroc::core::SessionMode::kSpeculative,
                                      512, &error);
  Require(turn.session != nullptr, error);
  Require(turn.session->Sync(prompt, &error), error);
  auto sampler = MakeSampler(AsHistory(prompt), false);
  bool filled = false;
  for (int step = 0; step < 48 && !filled; ++step) {
    qfn::Session::DecodeResult result;
    Require(turn.session->DecodeStep(2, sampler, &result, &error, false, 1,
                                     /*ends_request=*/true),
            error);
    Require(!result.stop && !result.tokens.empty(),
            "drafter-on turn ended before the budget");
    Require(result.tokens.size() <= 2, "step emitted more than its budget");
    turn.emitted.insert(turn.emitted.end(), result.tokens.begin(),
                        result.tokens.end());
    filled = result.tokens.size() == 2;
  }
  Require(filled, "no fully accepted budget step");
  turn.stored.assign(turn.session->Tokens().begin(),
                     turn.session->Tokens().end());
  turn.rows = static_cast<std::uint32_t>(turn.stored.size());
  Require(turn.session->Position() == turn.rows,
          "on position disagrees with stored tokens");
  return turn;
}

// Drafter off, matching `expect` token for token. Every token but the
// last is ingested. The last is sampled and left out, which is the
// end-of-generation rule when the final advance is not required.
Turn1 RunOff(const std::shared_ptr<qfn::Model>& model,
             const std::vector<std::int32_t>& prompt,
             const std::vector<std::int32_t>& expect) {
  std::string error;
  Turn1 turn;
  turn.session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, 512, &error);
  Require(turn.session != nullptr, error);
  Require(turn.session->Sync(prompt, &error), error);
  auto sampler = MakeSampler(AsHistory(prompt), false);
  Require(expect.size() >= 2, "nothing to match");
  for (std::size_t i = 0; i + 1 < expect.size(); ++i) {
    qfn::Session::DecodeResult result;
    Require(turn.session->DecodeStep(1, sampler, &result, &error, false),
            error);
    Require(result.tokens.size() == 1, "off step did not emit one token");
    Require(result.tokens[0] == expect[i],
            "off token " + std::to_string(i) + " differs");
    turn.emitted.push_back(result.tokens[0]);
  }
  const auto logits = turn.session->Logits();
  Require(!logits.empty(), "off turn has no logits for the last token");
  const auto last = static_cast<std::int32_t>(sampler.Sample(logits));
  Require(last == expect.back(), "off last token differs");
  turn.emitted.push_back(last);
  turn.stored.assign(turn.session->Tokens().begin(),
                     turn.session->Tokens().end());
  turn.rows = static_cast<std::uint32_t>(turn.stored.size());
  Require(turn.session->Position() == turn.rows,
          "off position disagrees with stored tokens");
  return turn;
}

std::vector<sampling::CapturedTokenLogprobs> Generate(
    qfn::Session& session, bool draft, std::size_t count,
    sampling::SamplerState& sampler) {
  std::vector<sampling::CapturedTokenLogprobs> out;
  std::string error;
  std::size_t left = count;
  while (left > 0) {
    qfn::Session::DecodeResult result;
    const std::size_t budget = draft ? left : 1;
    Require(session.DecodeStep(budget, sampler, &result, &error, false), error);
    Require(!result.stop && !result.tokens.empty(),
            "turn 2 ended before 64 tokens");
    Require(result.logprobs.size() == result.tokens.size(),
            "turn 2 logprobs do not match tokens");
    Require(result.tokens.size() <= left, "turn 2 step passed its budget");
    out.insert(out.end(), result.logprobs.begin(), result.logprobs.end());
    left -= result.tokens.size();
  }
  return out;
}

void RequireBitEqual(const std::vector<sampling::CapturedTokenLogprobs>& off,
                     const std::vector<sampling::CapturedTokenLogprobs>& on) {
  Require(off.size() == 64 && on.size() == 64, "turn 2 did not yield 64");
  for (std::size_t i = 0; i < 64; ++i) {
    const auto where = std::to_string(i);
    Require(off[i].token == on[i].token, "turn 2 token " + where);
    Require(SameBits(off[i].logprob, on[i].logprob), "turn 2 logprob " + where);
    Require(off[i].top.size() == 1 && on[i].top.size() == 1,
            "turn 2 top-1 missing at " + where);
    Require(off[i].top[0].token == on[i].top[0].token,
            "turn 2 top token " + where);
    Require(SameBits(off[i].top[0].logprob, on[i].top[0].logprob),
            "turn 2 top logprob " + where);
  }
}

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv))
    return 77;
  if (argc != 5 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: boundary_rows_test --model FILE --mtp-model "
                 "MTP.gguf\n";
    return 77;
  }
  try {
    // Skip only when a named file is absent. A load that fails with
    // both files present is a real fault.
    if (!std::filesystem::exists(argv[2]) ||
        !std::filesystem::exists(argv[4])) {
      std::cerr << "no model file, skipping\n";
      return 77;
    }
    std::string error;
    auto model = qfn::Model::Load(argv[2],
                                  {.max_context = 2048,
                                   .mtp_model_path = argv[4],
                                   .vision_model_path = {},
                                   .decode_concurrency = 1,
                                   .max_logit_rows = 8},
                                  &error);
    if (model == nullptr) {
      std::cerr << "model load failed: " << error << '\n';
      return 1;
    }
    Require(model->HasMtp(), "model has no drafter");
    const auto prompt = model->Tokenize("Continue: red, blue, red, blue,");
    Require(!prompt.empty(), "empty prompt");

    Turn1 on = RunOn(model, prompt);
    Turn1 off = RunOff(model, prompt, on.emitted);
    const auto want =
        static_cast<std::uint32_t>(prompt.size() + on.emitted.size() - 1);
    std::cout << "turn 1 emitted " << on.emitted.size() << " stored off "
              << off.rows << " on " << on.rows << " want " << want << '\n';
    Require(on.rows == want, "on stored " + std::to_string(on.rows) + " want " +
                                 std::to_string(want) +
                                 " (last emitted token was kept)");
    Require(off.rows == on.rows, "stored row count differs");
    Require(off.stored == on.stored, "stored tokens differ");
    Require(off.emitted == on.emitted, "turn 1 text differs");

    std::vector<std::int32_t> prompt2 = off.stored;
    prompt2.push_back(on.emitted.back());
    const auto follow = model->Tokenize(" What comes next?");
    Require(!follow.empty(), "empty follow-up");
    prompt2.insert(prompt2.end(), follow.begin(), follow.end());
    Require(off.session->Sync(prompt2, &error), error);
    Require(on.session->Sync(prompt2, &error), error);
    auto off_sampler = MakeSampler(AsHistory(prompt2), true);
    auto on_sampler = MakeSampler(AsHistory(prompt2), true);
    const auto off_lp = Generate(*off.session, false, 64, off_sampler);
    const auto on_lp = Generate(*on.session, true, 64, on_sampler);
    RequireBitEqual(off_lp, on_lp);
    std::cout << "turn 2 logprobs 64 bit-equal\n";
    std::cout << "boundary row checks pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
