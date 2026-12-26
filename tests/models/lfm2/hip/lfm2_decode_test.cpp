// LFM2 prompts and replies end to end, for any LFM2 or LFM2.5 file.
// The reference is the plain path of the same file: the prompt read one token
// at a time over the full-precision cache. Eight short prompts are read in one
// batch pass each, over that cache and over the half-precision one that a
// server uses, and must lead to the reference's predictions up to rounding: at
// the end of the prompt, and behind each of the first tokens of the reply,
// which need the state that the batch pass leaves behind. A prompt read twice
// gives the same 48 greedy tokens.
// Two exact paths can part at one position, so the rule is on the median of the
// prompts, each with its worst position (MaxPathDivergence).
// Both paths share the binding of the weights, the rotary base and the output
// head, so two more checks look at them: questions whose answer is one known
// word, for every file, and for the published files the mean loss over a fixed
// passage, which a wrong rotary base moves although the answers stay right.
// usage: lfm2_decode_test [gguf]  (or LFM2_A_GGUF under ctest)
// Exit 0 pass, 1 fail, 77 skipped (no file named).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/models/lfm2/hip/lfm2_logits.hpp"
#include "tests/testing/step_set.hpp"

namespace {

using Token = superroc::tokenization::TokenId;
using Storage = superroc::hip::QwenKvCacheStorage;

constexpr std::array<const char*, 8> kPrompts = {
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is the capital of Australia? Answer in one word.",
    "List three prime numbers greater than 50.",
    "The first train of the day leaves at six in the morning, and",
    "Translate into French: the library is closed on Sundays.",
    "In the year 1903 two brothers from Ohio",
    "A recipe for bread needs flour, water, salt and"};

// The predictions at the end of a prompt and behind this many reply tokens.
constexpr std::size_t kReplyTokens = 8;

// Questions with one known answer, which the question does not hold.
struct Question {
  const char* text;
  const char* answer;
};
constexpr std::array<Question, 2> kQuestions = {{
    {"What is the capital of Australia? Answer in one word.", "Canberra"},
    {"What is 12 times 12? Answer with the number.", "144"},
}};

// Names, places and numbers come back late in the passage, so its loss depends
// on far tokens too.
constexpr const char* kPassage =
    "Marta Lindqvist kept the lighthouse at Ostrava Point for thirty-one "
    "years. "
    "Every evening at a quarter past six she climbed the 212 steps, cleaned "
    "the "
    "lens with a linen cloth and wrote the weather into a green notebook. Her "
    "brother Tomas, who repaired boats in the harbour of Kelm, came on the "
    "first "
    "Sunday of the month with bread, lamp oil and letters. In the winter of "
    "1931 "
    "the ferry did not run for nine weeks, and the letters came all at once in "
    "March. One of them was from a museum in the capital: it asked for the "
    "green "
    "notebooks. Marta read it twice, put it under the bread and said nothing. "
    "On "
    "the next first Sunday of the month Tomas asked what the museum wanted. "
    "She "
    "told him that the museum wanted the green notebooks, all thirty-one years "
    "of "
    "them, and that she had not answered. That evening, at a quarter past six, "
    "they climbed the 212 steps together. Tomas held the lamp while Marta "
    "Lindqvist "
    "cleaned the lens with a linen cloth and wrote the weather into a green "
    "notebook, and from the harbour of Kelm people saw the lighthouse at "
    "Ostrava "
    "Point as on every other evening.";

// The mean loss, in nats per token, that this engine measured for the published
// files. Another file has no entry, and only its value is printed. A rotary
// base 100 times too small or too large moves the loss by 1.4 to 15 %.
struct PassageLoss {
  const char* file;
  double loss;
};
constexpr std::array<PassageLoss, 4> kPassageLosses = {{
    {"LFM2.5-1.2B-Instruct-Q4_0_ROCMFP4_LEAN.gguf", 2.9428},
    {"LFM2.5-2.6B-Q4_0_ROCMFP4_LEAN.gguf", 3.1238},
    {"LFM2.5-8B-A1B-Q4_0_ROCMFP4_LEAN.gguf", 3.6208},
    {"lfm2.5-24b-a2b-D-LEAN.gguf", 2.7606},
}};
constexpr double kLossTolerance = 0.01;

struct Reference {
  std::vector<Token> prompt;
  std::vector<Token> reply;
  std::vector<std::vector<float>> logits;
};

std::unique_ptr<superroc::hip::QwenGpuExecutor> Load(
    const std::shared_ptr<const superroc::core::GgufReader>& reader,
    Storage storage) {
  superroc::hip::QwenExecutionPolicy policy;
  policy.kv_cache_storage = storage;
  policy.fuse_qk_norm_rope_kv = false;
  std::string error;
  constexpr std::uint32_t kContext = 4096;
  auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
      reader, &error, kContext, policy);
  if (executor == nullptr)
    throw std::runtime_error("load: " + error);
  if (!executor->GetConfig().lfm2)
    throw std::runtime_error("not an LFM2 file");
  return executor;
}

// The first `count` greedy tokens behind a prompt read in one batch pass.
std::vector<Token> Reply(superroc::hip::QwenGpuExecutor* executor,
                         const std::vector<Token>& prompt, std::size_t count) {
  executor->Reset();
  std::vector<Token> ids = {executor->ForwardPromptBatch(prompt, 0, true)};
  auto position = static_cast<std::uint32_t>(prompt.size());
  while (ids.size() < count)
    ids.push_back(executor->ForwardToken(ids.back(), position++, true));
  return ids;
}

// The predictions at the end of `prompt` and behind each of the first tokens
// of `reply`. The prompt is read in one batch pass or token by token.
std::vector<std::vector<float>> LogitsAlong(
    superroc::hip::QwenGpuExecutor* executor, const std::vector<Token>& prompt,
    const std::vector<Token>& reply, bool batch) {
  std::vector<std::vector<float>> logits;
  const auto keep = [&] {
    const auto last = executor->CopyLastLogits();
    logits.emplace_back(last.begin(), last.end());
  };
  executor->Reset();
  std::uint32_t position = 0;
  if (batch) {
    (void)executor->ForwardPromptBatch(prompt, 0, true);
    position = static_cast<std::uint32_t>(prompt.size());
  } else {
    for (const auto token : prompt) {
      (void)executor->ForwardToken(token, position,
                                   position + 1 == prompt.size());
      ++position;
    }
  }
  keep();
  for (std::size_t i = 0; i < kReplyTokens; ++i) {
    (void)executor->ForwardToken(reply[i], position++, true);
    keep();
  }
  return logits;
}

// Whether one token comes twelve times in a row.
bool Repeats(const std::vector<Token>& ids) {
  std::size_t run = 1;
  for (std::size_t i = 1; i < ids.size() && run < 12; ++i)
    run = ids[i] == ids[i - 1] ? run + 1 : 1;
  return run >= 12;
}

// The questions in the chat form, each reply up to its first stop token. A
// model that thinks first names the answer in its thought.
bool KnowsTheAnswers(superroc::hip::QwenGpuExecutor* executor) {
  const auto& tokenizer = executor->GetTokenizer();
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = tokenizer.AddBosToken();
  bool ok = true;
  for (const auto& question : kQuestions) {
    const auto prompt =
        tokenizer.Encode("<|im_start|>user\n" + std::string(question.text) +
                             "<|im_end|>\n<|im_start|>assistant\n",
                         options);
    auto ids = Reply(executor, prompt, 96);
    ids.erase(std::ranges::find_if(
                  ids, [&](Token id) { return tokenizer.IsStopToken(id); }),
              ids.end());
    const std::string reply = tokenizer.Decode(std::span<const Token>(ids));
    const bool good =
        reply.find(question.answer) != std::string::npos && !Repeats(ids);
    ok = ok && good;
    std::cout << (good ? "ok   " : "FAIL ") << question.text << " "
              << question.answer << "\n";
    if (!good)
      std::cout << "    " << reply << "\n";
  }
  return ok;
}

// The mean loss over the passage, read one token at a time.
bool PassageLossHolds(superroc::hip::QwenGpuExecutor* executor,
                      const std::string& path) {
  const auto& tokenizer = executor->GetTokenizer();
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = tokenizer.AddBosToken();
  const auto ids = tokenizer.Encode(kPassage, options);
  executor->Reset();
  double sum = 0;
  for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
    (void)executor->ForwardToken(ids[i], static_cast<std::uint32_t>(i), true);
    const auto logits = executor->CopyLastLogits();
    const double top = *std::ranges::max_element(logits);
    double total = 0;
    for (const float logit : logits)
      total += std::exp(logit - top);
    sum += std::log(total) - (logits[ids[i + 1]] - top);
  }
  const double loss = sum / static_cast<double>(ids.size() - 1);
  const auto known = std::ranges::find_if(
      kPassageLosses,
      [&](const PassageLoss& entry) { return path.ends_with(entry.file); });
  std::cout << "passage of " << ids.size() << " tokens: mean loss " << loss;
  if (known == kPassageLosses.end()) {
    std::cout << ", no value on record for this file\n";
    return true;
  }
  const bool ok = std::abs(loss - known->loss) <= kLossTolerance * known->loss;
  std::cout << ", on record " << known->loss << (ok ? "" : " FAIL") << "\n";
  return ok;
}

// One batch pass per prompt over this executor's cache, against the reference.
bool Check(superroc::hip::QwenGpuExecutor* executor, const char* cache,
           const std::vector<Reference>& references) {
  bool ok = true;
  std::vector<double> worst;
  std::cout << cache << " cache\n";
  for (const auto& reference : references) {
    const auto logits =
        LogitsAlong(executor, reference.prompt, reference.reply, true);
    std::vector<double> apart;
    for (std::size_t i = 0; i < logits.size(); ++i)
      apart.push_back(
          superroc::test::LogitDivergence(reference.logits[i], logits[i]));
    worst.push_back(*std::ranges::max_element(apart));
    const auto reply = Reply(executor, reference.prompt, 48);
    const bool same = reply == Reply(executor, reference.prompt, 48);
    ok = ok && same;
    std::cout << "  " << reference.prompt.size()
              << " prompt tokens: divergence " << apart.front()
              << " at their end, at most " << worst.back()
              << " over the reply's first tokens"
              << (same ? "" : ", the second reply DIFFERS") << "\n    "
              << executor->GetTokenizer().Decode(std::span<const Token>(reply))
              << "\n";
  }
  const double median = superroc::test::Median(worst);
  const double limit =
      superroc::test::MaxPathDivergence(executor->GetConfig().expert_count > 0);
  ok = ok && median <= limit;
  std::cout << (ok ? "ok   " : "FAIL ") << cache << " cache: median " << median
            << ", limit " << limit << "\n";
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const char* path = argc >= 2 ? argv[1] : std::getenv("LFM2_A_GGUF");
  if (path == nullptr) {
    std::cerr << "SKIP lfm2_decode_test: LFM2_A_GGUF is not set\n";
    return 77;
  }
  try {
    std::string error;
    auto opened = superroc::core::GgufReader::OpenFile(path, &error);
    if (opened == nullptr) {
      std::cerr << "SKIP lfm2_decode_test: " << path << " unreadable: " << error
                << '\n';
      return 77;
    }
    const std::shared_ptr<const superroc::core::GgufReader> reader(
        std::move(opened));
    auto executor = Load(reader, Storage::kFp32);
    const auto& tokenizer = executor->GetTokenizer();
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = tokenizer.AddBosToken();
    std::vector<Reference> references;
    for (const char* text : kPrompts) {
      Reference reference;
      reference.prompt = tokenizer.Encode(text, options);
      reference.reply = Reply(executor.get(), reference.prompt, kReplyTokens);
      reference.logits =
          LogitsAlong(executor.get(), reference.prompt, reference.reply, false);
      references.push_back(std::move(reference));
    }
    // For scale: how far apart the predictions behind different prompts are.
    std::vector<double> between;
    for (std::size_t i = 1; i < references.size(); ++i)
      between.push_back(superroc::test::LogitDivergence(
          references[i - 1].logits.front(), references[i].logits.front()));
    std::cout << "between two prompts: median "
              << superroc::test::Median(between) << "\n";
    bool ok = KnowsTheAnswers(executor.get());
    ok = PassageLossHolds(executor.get(), path) && ok;
    ok = Check(executor.get(), "full-precision", references) && ok;
    executor.reset();
    executor = Load(reader, Storage::kFp16);
    ok = Check(executor.get(), "half-precision", references) && ok;
    std::cout << (ok ? "PASS" : "FAIL") << " lfm2_decode_test\n";
    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << '\n';
    return 1;
  }
}
