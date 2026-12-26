#pragma once

// Does a model that reads a prompt in passes, the way the server does, end in
// the same place as the same model reading it one token at a time?
//
// The predictions are compared at the end of the prompt and behind each of the
// first tokens that follow it, which need everything a pass leaves behind:
// cache rows, convolution history, recurrent state. Two exact paths can part at
// one position, most of all in a mixture, where rounding can choose another
// expert, so the rule is on the median over eight prompts, each counted with
// its worst position. A test sets its limit from kernels broken on purpose.

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superroc::test {

using PromptTokens = std::vector<std::uint32_t>;

/// The tokens behind a prompt whose predictions are compared too.
inline constexpr std::size_t kFollowingTokens = 8;

/// Kullback-Leibler divergence, in nats, of the tokens that `other` predicts
/// from those that `reference` predicts. Two exact paths through one model are
/// a few hundredths apart at most positions; a path that reads wrong numbers is
/// off by whole units. Infinite when a logit is not finite.
inline double LogitDivergence(std::span<const float> reference,
                              std::span<const float> other) {
  if (reference.empty() || reference.size() != other.size())
    throw std::runtime_error("two sets of logits of one size are needed");
  for (const auto logits : {reference, other})
    for (const float value : logits)
      if (!std::isfinite(value))
        return std::numeric_limits<double>::infinity();
  const double top_a = *std::ranges::max_element(reference);
  const double top_b = *std::ranges::max_element(other);
  double sum_a = 0;
  double sum_b = 0;
  double weighted = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double a = reference[i] - top_a;
    const double b = other[i] - top_b;
    const double p = std::exp(a);
    sum_a += p;
    sum_b += std::exp(b);
    weighted += p * (a - b);
  }
  return weighted / sum_a - std::log(sum_a) + std::log(sum_b);
}

inline double Median(std::vector<double> values) {
  if (values.empty())
    throw std::runtime_error("the median needs a value");
  std::ranges::sort(values);
  const std::size_t half = values.size() / 2;
  return values.size() % 2 ? values[half]
                           : (values[half - 1] + values[half]) / 2;
}

/// A model and its state, as this check uses them.
struct PromptReader {
  /// Forgets everything read.
  std::function<void()> reset;
  /// Reads the next tokens of a prompt the way the server does.
  std::function<void(std::span<const std::uint32_t>)> read;
  /// Reads one token the way a reply does.
  std::function<void(std::uint32_t)> step;
  /// The predictions behind the last token read.
  std::function<std::vector<float>()> logits;
};

struct PromptCase {
  PromptTokens prompt;
  PromptTokens following;
  /// The reference's predictions at the end of the prompt and behind each of
  /// the following tokens.
  std::vector<std::vector<float>> logits;
};

inline constexpr std::array<const char*, 8> kShortPrompts = {
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is the capital of Australia? Answer in one word.",
    "List three prime numbers greater than 50.",
    "The first train of the day leaves at six in the morning, and",
    "Translate into French: the library is closed on Sundays.",
    "In the year 1903 two brothers from Ohio",
    "A recipe for bread needs flour, water, salt and"};

/// A text of any length in which a line is worth remembering: entries of a
/// store room, and questions about earlier entries with their answers. The
/// answers can only be predicted from tokens that were read long before, often
/// in an earlier pass.
inline std::string StoreRoomText(std::size_t entries) {
  constexpr std::array<const char*, 16> kThings = {
      "lamps",  "chairs",   "kettles", "ropes",  "mirrors", "drums",
      "clocks", "blankets", "ladders", "pumps",  "maps",    "violins",
      "tents",  "helmets",  "buckets", "candles"};
  constexpr std::array<const char*, 23> kPeople = {
      "Jana",   "Omar",   "Lucia", "Peter",  "Aiko",  "Tomas",
      "Ingrid", "Samuel", "Nadia", "Viktor", "Elena", "Rashid",
      "Clara",  "Bruno",  "Mei",   "Oskar",  "Paula", "Dimitri",
      "Farah",  "Henrik", "Rosa",  "Kwame",  "Sofia"};
  constexpr std::array<const char*, 19> kCities = {
      "Lisbon", "Oslo",   "Nairobi", "Kyoto",  "Quito",  "Dublin", "Prague",
      "Lima",   "Hanoi",  "Cairo",   "Boston", "Krakow", "Perth",  "Ankara",
      "Bergen", "Havana", "Porto",   "Vienna", "Calgary"};
  const auto number = [](std::size_t i) { return 101 + (i * 367) % 8999; };
  const auto pieces = [](std::size_t i) {
    return 2 + (i * i * 7 + i * 3) % 89;
  };
  const auto thing = [&](std::size_t i) {
    return kThings[(i * 5 + i / 16) % kThings.size()];
  };
  const auto person = [&](std::size_t i) {
    return kPeople[(i * 7 + i / 23) % kPeople.size()];
  };
  const auto city = [&](std::size_t i) {
    return kCities[(i * 11 + i / 19) % kCities.size()];
  };
  std::string text = "The book of the store room, with questions.\n\n";
  for (std::size_t i = 0; i < entries; ++i) {
    text += "Box " + std::to_string(number(i)) + " holds " +
            std::to_string(pieces(i)) + " " + thing(i) + " for " + person(i) +
            " in " + city(i) + ".\n";
    if (i % 3 != 2)
      continue;
    const std::size_t asked = (i * 29 + 7) % (i + 1);
    text += "Question: what is in box " + std::to_string(number(asked)) +
            ", and who gets it? Answer: " + std::to_string(pieces(asked)) +
            " " + thing(asked) + " for " + person(asked) + " in " +
            city(asked) + ".\n";
  }
  return text;
}

inline std::uint32_t MostLikely(std::span<const float> logits) {
  return static_cast<std::uint32_t>(std::ranges::max_element(logits) -
                                    logits.begin());
}

/// The reference for short prompts: each is read one token at a time and
/// followed by the model's own greedy reply.
inline std::vector<PromptCase> ReferenceReplies(
    const PromptReader& reader, const std::vector<PromptTokens>& prompts) {
  std::vector<PromptCase> cases;
  for (const auto& prompt : prompts) {
    PromptCase one;
    one.prompt = prompt;
    reader.reset();
    for (const auto token : prompt)
      reader.step(token);
    one.logits.push_back(reader.logits());
    while (one.following.size() < kFollowingTokens) {
      one.following.push_back(MostLikely(one.logits.back()));
      reader.step(one.following.back());
      one.logits.push_back(reader.logits());
    }
    cases.push_back(std::move(one));
  }
  return cases;
}

/// Prompts that are the first tokens of one text, one of every length, each
/// followed by the text's own next tokens. Without predictions yet.
inline std::vector<PromptCase> Beginnings(
    const PromptTokens& text, std::span<const std::size_t> lengths) {
  std::vector<PromptCase> cases;
  for (const std::size_t length : lengths) {
    if (length == 0 || length + kFollowingTokens > text.size())
      throw std::runtime_error("the text is shorter than a prompt of " +
                               std::to_string(length) + " tokens");
    PromptCase one;
    one.prompt.assign(text.begin(), text.begin() + length);
    one.following.assign(text.begin() + length,
                         text.begin() + length + kFollowingTokens);
    cases.push_back(std::move(one));
  }
  return cases;
}

/// The reference for long prompts: one text, read one token at a time once.
inline std::vector<PromptCase> ReferenceBeginnings(
    const PromptReader& reader, const PromptTokens& text,
    std::span<const std::size_t> lengths) {
  auto cases = Beginnings(text, lengths);
  reader.reset();
  const std::size_t last = *std::ranges::max_element(lengths);
  for (std::size_t read = 1; read <= last + kFollowingTokens; ++read) {
    reader.step(text[read - 1]);
    std::vector<float> logits;
    for (auto& one : cases)
      if (read >= one.prompt.size() &&
          read <= one.prompt.size() + kFollowingTokens) {
        if (logits.empty())
          logits = reader.logits();
        one.logits.push_back(logits);
      }
  }
  return cases;
}

/// The same prompts, each read in the reader's own passes: the reference for
/// longer passes than a one-token reference can reach.
inline std::vector<PromptCase> ReferencePasses(
    const PromptReader& reader, const PromptTokens& text,
    std::span<const std::size_t> lengths) {
  auto cases = Beginnings(text, lengths);
  for (auto& one : cases) {
    reader.reset();
    reader.read(one.prompt);
    one.logits.push_back(reader.logits());
    for (const auto token : one.following) {
      reader.step(token);
      one.logits.push_back(reader.logits());
    }
  }
  return cases;
}

/// Calls `make` in a process of its own and returns what it made. Many switches
/// are read once per process, so a reference under other switches than those of
/// the pass needs one. Call it before anything has used the GPU: the memory is
/// free again when it returns.
inline std::vector<PromptCase> FromAnotherProcess(
    const std::function<std::vector<PromptCase>()>& make) {
  const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::tmpfile(),
                                                             &std::fclose);
  if (file == nullptr)
    throw std::runtime_error("no temporary file for a reference");
  const auto write = [&](const auto& values) {
    const std::uint64_t count = values.size();
    if (std::fwrite(&count, sizeof(count), 1, file.get()) != 1 ||
        std::fwrite(values.data(), sizeof(values[0]), count, file.get()) !=
            count)
      throw std::runtime_error("a reference cannot be written");
  };
  const auto read = [&](auto* values) {
    std::uint64_t count = 0;
    if (std::fread(&count, sizeof(count), 1, file.get()) != 1)
      return false;
    values->resize(count);
    return std::fread(values->data(), sizeof((*values)[0]), count,
                      file.get()) == count;
  };
  std::cout.flush();
  const pid_t child = fork();
  if (child < 0)
    throw std::runtime_error("no process for a reference");
  if (child == 0) {
    int status = 1;
    try {
      for (const auto& one : make()) {
        write(one.prompt);
        write(one.following);
        for (const auto& logits : one.logits)
          write(logits);
      }
      status = std::fflush(file.get()) == 0 ? 0 : 1;
    } catch (const std::exception& error) {
      std::cerr << "a reference failed: " << error.what() << "\n";
    }
    std::cout.flush();
    _exit(status);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0)
    throw std::runtime_error("the process that makes a reference failed");
  std::rewind(file.get());
  std::vector<PromptCase> cases;
  for (PromptCase one; read(&one.prompt); one = {}) {
    bool whole = read(&one.following);
    one.logits.resize(one.following.size() + 1);
    for (auto& logits : one.logits)
      whole = whole && read(&logits);
    if (!whole)
      throw std::runtime_error("a reference is incomplete");
    cases.push_back(std::move(one));
  }
  if (cases.empty())
    throw std::runtime_error("a reference is empty");
  return cases;
}

/// For scale: how far apart the predictions behind different prompts are. NaN
/// for a single prompt.
inline double DivergenceBetweenPrompts(const std::vector<PromptCase>& cases) {
  if (cases.size() < 2)
    return std::numeric_limits<double>::quiet_NaN();
  std::vector<double> between;
  for (std::size_t i = 1; i < cases.size(); ++i)
    between.push_back(
        LogitDivergence(cases[i - 1].logits.front(), cases[i].logits.front()));
  return Median(between);
}

/// Reads every prompt in passes and compares the predictions with the
/// reference. True when the median of the prompts' worst positions is at most
/// `limit` and every prompt's worst position is a finite number: one NaN
/// would leave the median of eight prompts unchanged, so it fails on its own.
/// `name` says in the output what was read.
inline bool CheckPromptPasses(const PromptReader& reader,
                              const std::vector<PromptCase>& cases,
                              double limit, std::string_view name,
                              std::ostream& out = std::cout) {
  std::vector<double> worst;
  for (const auto& one : cases) {
    reader.reset();
    reader.read(one.prompt);
    std::vector<double> apart = {
        LogitDivergence(one.logits.front(), reader.logits())};
    for (std::size_t i = 0; i < one.following.size(); ++i) {
      reader.step(one.following[i]);
      apart.push_back(LogitDivergence(one.logits[i + 1], reader.logits()));
    }
    worst.push_back(*std::ranges::max_element(apart));
    out << "  " << one.prompt.size() << " prompt tokens: divergence "
        << apart.front() << " at their end, at most " << worst.back()
        << " over the next " << one.following.size() << "\n";
  }
  const double median = Median(worst);
  bool all_finite = true;
  for (const double value : worst)
    all_finite = all_finite && std::isfinite(value);
  const bool ok = median <= limit && all_finite;
  out << (ok ? "ok   " : "FAIL ") << name << ": median " << median << ", limit "
      << limit << " (between two prompts " << DivergenceBetweenPrompts(cases)
      << ")" << (all_finite ? "" : " not finite") << "\n";
  return ok;
}

/// A loaded model as a test sees it. The readers own their sessions; the
/// reference is asked for steps only.
struct ServedModel {
  std::function<PromptTokens(const std::string&)> encode;
  std::function<PromptReader()> reference;
  std::function<PromptReader()> served;
};

/// Loads the model under the switches of a server started with this recipe.
using ServedModelLoader =
    std::function<ServedModel(const std::optional<std::string>& recipe)>;

/// The served passes against the same model reading one token at a time: eight
/// short prompts, and beginnings of `text` of the given lengths.
///
/// The switches of a tuned start line change the decode step as well. A fault
/// that the pass and the step share would not show between them, so with a
/// recipe the beginnings of `plain_lengths` are compared with the step of a
/// plain start, too.
inline bool CheckPassesAgainstSteps(const ServedModelLoader& load,
                                    const std::optional<std::string>& recipe,
                                    const std::string& text,
                                    std::span<const std::size_t> lengths,
                                    std::span<const std::size_t> plain_lengths,
                                    double limit) {
  std::vector<PromptCase> plain;
  if (recipe)
    plain = FromAnotherProcess([&] {
      const auto model = load(std::nullopt);
      return ReferenceBeginnings(model.reference(), model.encode(text),
                                 plain_lengths);
    });
  const auto model = load(recipe);
  std::vector<PromptTokens> prompts;
  for (const char* prompt : kShortPrompts)
    prompts.push_back(model.encode(prompt));
  std::vector<PromptCase> replies;
  std::vector<PromptCase> beginnings;
  {
    const auto reference = model.reference();
    replies = ReferenceReplies(reference, prompts);
    beginnings = ReferenceBeginnings(reference, model.encode(text), lengths);
  }
  const auto served = model.served();
  bool ok = CheckPromptPasses(served, replies, limit, "short prompts");
  ok = CheckPromptPasses(served, beginnings, limit, "a long text") && ok;
  if (!plain.empty())
    ok = CheckPromptPasses(served, plain, limit,
                           "a long text against the step of a plain start") &&
         ok;
  return ok;
}

}  // namespace superroc::test
