// What a Gemma 4 block drafter holds after the prompt steps of a chat: fresh
// prompts, turns restored at an earlier position, edited and unrelated ones,
// live continuations and cancelled replies. The drafter here keeps the rules of
// the real backend: rows and tokens of a step match in number, steps follow
// each other without a gap, and nothing joins a drafter that was not primed.
// CPU only.

#include "src/cli/serve/gemma4_draft_context.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {
using superroc::server::Gemma4DraftContext;
using Token = Gemma4DraftContext::Token;
using Prompt = std::vector<Token>;
namespace spec = superroc::speculative;

constexpr std::size_t kCapacity = 64, kWidth = 3, kChunk = 48;
int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL gemma4_draft_context_test: %s\n", what.c_str());
    ++failures;
  }
}

// The row the target computes for position `at`: every token up to it counts.
float Row(std::span<const Token> tokens, std::size_t at) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (std::size_t i = 0; i <= at; ++i)
    hash = (hash ^ tokens[i]) * 1099511628211ULL;
  return static_cast<float>(hash % 1000003);
}

class Drafter final : public spec::IDraftBackend {
public:
  std::string_view Name() const noexcept override { return "test"; }
  spec::DraftProposal Propose(std::span<const Token>, std::uint32_t,
                              std::uint32_t) override {
    return {};
  }
  bool PrimeTargetContext(const spec::DraftTargetContext& part) override {
    Reset();
    ++primes;
    if (refuse || part.prompt_tokens.empty() || !Fits(part))
      return false;
    primed = true;
    Take(part);
    return true;
  }
  bool AppendTargetContext(const spec::DraftTargetContext& part,
                           std::uint32_t at) override {
    if (!primed || !Fits(part))
      return false;
    if (at != position)
      throw std::logic_error("history is incomplete");
    Take(part);
    return true;
  }
  std::optional<std::uint32_t> TargetContextPosition() const noexcept override {
    return primed ? std::optional(static_cast<std::uint32_t>(position))
                  : std::nullopt;
  }
  void Reset() noexcept override {
    primed = false;
    position = 0;
    rows.clear();
  }
  void UpdateTargetHidden(std::span<const float> hidden) override {
    rows[position++] = hidden[0];
  }

  bool refuse{}, primed{};
  int primes{};
  std::size_t position{}, taken{};
  std::map<std::size_t, float> rows;

private:
  static bool Fits(const spec::DraftTargetContext& part) {
    return part.skip_tokens == part.prompt_tokens.size() ||
           (part.hidden_size == kWidth &&
            part.prompt_hidden_states.size() ==
                part.prompt_tokens.size() * kWidth);
  }
  void Take(const spec::DraftTargetContext& part) {
    const auto count = part.prompt_tokens.size();
    for (std::size_t i = part.skip_tokens; i < count; ++i, ++taken)
      rows[position + i] = part.prompt_hidden_states[i * kWidth];
    position += count;
  }
};

struct Chat {
  Gemma4DraftContext context{kCapacity, kWidth};
  Drafter drafter;
  bool armed{};
  std::size_t copied{};

  // The runner's side of one request: the state holds prompt[0, from), either
  // restored (or empty) or the live one of the last reply.
  void Read(const Prompt& prompt, std::size_t from, bool live = false,
            std::size_t broken_step = SIZE_MAX) {
    copied = 0;
    drafter.taken = 0;
    if (!live) {
      drafter.Reset();
      armed = false;
    }
    std::size_t step = 0;
    for (auto at = from; at < prompt.size(); ++step) {
      const auto end = std::min(prompt.size(), at + kChunk);
      armed = context.Read(drafter, armed, prompt, at, end,
                           [&](std::size_t row, std::span<float> out) {
                             if (step == broken_step)
                               return false;
                             for (std::size_t i = 0; i < out.size(); ++i)
                               out[i] = Row(prompt, at + row + i / kWidth);
                             copied += out.size() / kWidth;
                             return true;
                           });
      at = end;
    }
  }
  void Reply(Prompt& chat, const Prompt& tokens) {
    for (const auto token : tokens) {
      chat.push_back(token);
      context.Commit(token);
      if (armed) {
        const std::vector<float> row(kWidth, Row(chat, chat.size() - 1));
        drafter.UpdateTargetHidden(row);
      }
    }
  }
  // The drafter stands at the end of `prompt` and holds the right row for
  // every position its window reaches.
  void ExpectDrafts(const Prompt& prompt, const std::string& what) {
    Expect(armed, what + ": drafts");
    Expect(drafter.position == prompt.size(), what + ": position");
    Expect(std::equal(prompt.begin(), prompt.end(), context.tokens().begin(),
                      context.tokens().end()),
           what + ": tokens");
    std::size_t wrong = 0;
    const auto first = prompt.size() - std::min(prompt.size(), kCapacity);
    for (auto at = first; at < prompt.size(); ++at) {
      const auto row = drafter.rows.find(at);
      wrong += row == drafter.rows.end() || row->second != Row(prompt, at);
    }
    Expect(wrong == 0, what + ": " + std::to_string(wrong) + " rows wrong");
  }
  void ExpectPlain(const std::string& what) {
    Expect(!armed && !drafter.primed, what + ": runs without drafts");
  }
};

Prompt Tokens(std::size_t count, Token seed) {
  Prompt tokens(count);
  for (std::size_t i = 0; i < count; ++i)
    tokens[i] = seed * 1000 + static_cast<Token>(i);
  return tokens;
}
void Add(Prompt& prompt, const Prompt& more) {
  prompt.insert(prompt.end(), more.begin(), more.end());
}

// The next turn of a chat, restored where both prompts still agree: the reply
// is written without the empty thought channel the first prompt ended in.
void NextTurn(std::size_t first, std::size_t reply, std::size_t more) {
  const auto what = "a turn after " + std::to_string(first) + " tokens";
  Chat chat;
  Prompt one = Tokens(first, 1);
  chat.Read(one, 0);
  chat.ExpectDrafts(one, "first turn of " + std::to_string(first));
  const auto stable = one.size() - 4;
  Prompt two(one.begin(), one.begin() + static_cast<std::ptrdiff_t>(stable));
  const auto words = Tokens(reply, 2);
  chat.Reply(one, words);
  chat.ExpectDrafts(one, what + ", the reply before it");
  Add(two, words);
  Add(two, Tokens(more, 3));
  chat.Read(two, stable);
  chat.ExpectDrafts(two, what);
  // Retried, and with its last message edited.
  chat.Read(two, stable);
  chat.ExpectDrafts(two, what + ", sent again");
  two.resize(stable + reply);
  Add(two, Tokens(more, 4));
  chat.Read(two, stable);
  chat.ExpectDrafts(two, what + ", edited");
}

void OtherChats() {
  Chat chat;
  const auto system = Tokens(20, 1);
  Prompt a = system, b = system;
  Add(a, Tokens(30, 2));
  Add(b, Tokens(200, 3));
  chat.Read(a, 0);
  chat.Read(b, system.size());
  chat.ExpectDrafts(b, "another chat on the same system prompt");
  // Back to the first one: the rows held now are the other chat's.
  Add(a, Tokens(10, 4));
  chat.Read(a, 50);
  chat.ExpectPlain("a chat whose rows are gone");
  // A long new message fills the window again.
  Add(a, Tokens(kCapacity, 5));
  chat.Read(a, 50);
  chat.ExpectDrafts(a, "a chat whose new message fills the window");
}

void LiveTurns() {
  Chat chat;
  Prompt prompt = Tokens(100, 1);
  chat.Read(prompt, 0);
  for (Token turn = 2; turn < 5; ++turn) {
    chat.Reply(prompt, Tokens(7, turn));
    const auto from = prompt.size();
    Add(prompt, Tokens(turn == 3 ? 130 : 11, turn + 10));
    const auto primes = chat.drafter.primes;
    chat.Read(prompt, from, /*live=*/true);
    chat.ExpectDrafts(prompt, "live turn " + std::to_string(turn));
    Expect(chat.drafter.primes == primes, "a live turn adds to the drafter");
  }
  // A cancelled reply: the state went back, the drafter did not.
  const auto stop = prompt.size();
  chat.Reply(prompt, Tokens(5, 9));
  prompt.resize(stop);
  Add(prompt, Tokens(12, 20));
  chat.Read(prompt, stop, /*live=*/true);
  Expect(!chat.armed || chat.drafter.position == prompt.size(),
         "after a cancelled reply the drafter stands at the end or is off");
  if (chat.armed)
    chat.ExpectDrafts(prompt, "after a cancelled reply");
}

// A drafter that takes nothing, and rows that cannot be read, cost the reply
// its drafts and nothing else.
void Refusals() {
  Chat chat;
  Prompt prompt = Tokens(100, 1);
  chat.drafter.refuse = true;
  chat.Read(prompt, 0);
  chat.ExpectPlain("a refused prime");
  chat.drafter.refuse = false;
  chat.Read(prompt, 0, false, 2);
  chat.ExpectPlain("rows that cannot be read");
  chat.Read(prompt, 0);
  chat.ExpectDrafts(prompt, "the prompt after a refusal");
}

// Only what the window reads is copied and handed over, however long the
// prompt is.
void LongPrompt() {
  Chat chat;
  const auto prompt = Tokens(5000, 1);
  chat.Read(prompt, 0);
  chat.ExpectDrafts(prompt, "a long prompt");
  Expect(chat.copied == kCapacity,
         "a long prompt copies " + std::to_string(chat.copied) + " rows");
  Expect(chat.drafter.taken == kCapacity, "a long prompt hands over a window");
}

// The options of the command line reach the drafter, and a longer draft than
// one check can take is shortened and said so.
void BlockDrafts() {
  using superroc::server::ChooseGemma4BlockDrafts;
  using superroc::speculative::DFlashDraftPolicy;
  using superroc::speculative::DFlashLengthController;
  const auto fixed =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kFixed, 7, 16, 16);
  const auto adaptive =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kAdaptive, 7, 16, 16);
  DFlashLengthController full(fixed.policy, fixed.limit);
  DFlashLengthController follows(adaptive.policy, adaptive.limit);
  for (int round = 0; round < 20; ++round) {
    full.Observe(0, 7);
    follows.Observe(0, 7);
  }
  Expect(full.Choose(7) == 7, "fixed drafts stay full after refusals");
  Expect(follows.Choose(7) < 7, "adaptive drafts get shorter after refusals");
  Expect(!fixed.shortened && fixed.limit == 7, "seven drafts fit one check");
  const auto longer =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kFixed, 15, 16, 16);
  Expect(!longer.shortened && longer.limit == 15, "fifteen drafts fit sixteen");
  const auto wider =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kFixed, 15, 16, 8);
  Expect(wider.shortened && wider.limit == 7, "fifteen drafts become seven");
  const auto small =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kFixed, 7, 5, 16);
  Expect(small.shortened && small.limit == 4, "a block of five drafts four");
  const auto few =
      ChooseGemma4BlockDrafts(DFlashDraftPolicy::kFixed, 3, 16, 16);
  Expect(!few.shortened && few.limit == 3, "fewer drafts stay as asked for");
}
}  // namespace

int main() {
  BlockDrafts();
  NextTurn(30, 5, 12);
  NextTurn(60, 9, 20);
  NextTurn(500, 40, 25);
  NextTurn(500, 40, 300);
  OtherChats();
  LiveTurns();
  Refusals();
  LongPrompt();
  if (failures == 0)
    std::printf("PASS gemma4_draft_context_test\n");
  return failures != 0;
}
