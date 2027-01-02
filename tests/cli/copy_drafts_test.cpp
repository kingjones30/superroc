// What a Gemma 4 reply copies out of its conversation: the tokens proposed
// for a step, and what the helper holds after fresh, restored, cancelled and
// sampled turns. The target verifies every proposal, so these checks are about
// speed: a missed or a stale copy never changes a reply.

#include "src/cli/serve/copy_drafts.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/speculative/spec_controller.hpp"

namespace {

using superroc::server::CopyDrafts;
using Token = CopyDrafts::Token;
using Tokens = std::vector<Token>;

int checks = 0;
void Check(bool value, const char* what) {
  ++checks;
  if (!value)
    throw std::runtime_error(what);
}

Tokens Count(Token first, std::size_t n) {
  Tokens tokens(n);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}

/// Runs a reply of exactly `text` over a state that holds `state`, as the
/// decode step does, and returns the number of verified rounds.
struct Reply {
  std::size_t rounds{0}, proposed{0}, accepted{0}, widest{0};
};
Reply Run(CopyDrafts& copies, Tokens& state, std::span<const Token> text,
          bool sampled = false, std::uint32_t limit = 15) {
  Reply reply;
  for (std::size_t at = 0; at < text.size();) {
    const auto left = static_cast<std::uint32_t>(text.size() - at - 1);
    const auto copy =
        copies.Propose(text[at], static_cast<std::uint32_t>(state.size()),
                       std::min(limit, left), sampled);
    const Tokens drafts(copy.begin(), copy.end());
    std::size_t kept = 0;
    while (kept < drafts.size() && drafts[kept] == text[at + 1 + kept])
      ++kept;
    copies.Commit(text[at], std::span<const Token>(drafts), kept);
    state.insert(state.end(), text.begin() + at, text.begin() + at + 1 + kept);
    at += 1 + kept;
    ++reply.rounds;
    reply.proposed += drafts.size();
    reply.accepted += kept;
    reply.widest = std::max(reply.widest, drafts.size());
  }
  return reply;
}

void CheckRepeatedText() {
  Tokens state = Count(1000, 400);
  CopyDrafts copies;
  copies.Start(state);
  // The reply says something of its own and then repeats the prompt.
  Tokens text = Count(50000, 20);
  text.insert(text.end(), state.begin() + 100, state.begin() + 300);
  const auto reply = Run(copies, state, text);
  Check(reply.accepted == reply.proposed, "a repeated passage is copied right");
  Check(reply.accepted > 150, "most of a repeated passage is copied");
  Check(reply.widest > 3, "a running copy grows wider than a fresh one");
  Check(reply.rounds < 70, "copied tokens save rounds");
  // The reply is a source as well.
  const Tokens again(state.end() - 120, state.end() - 40);
  Check(Run(copies, state, again).accepted > 40, "a reply repeats itself");
}

void CheckNoSource() {
  Tokens state = Count(1000, 400);
  CopyDrafts copies;
  copies.Start(state);
  Check(Run(copies, state, Count(70000, 100)).proposed == 0,
        "text without a source is left to the draft model");
}

void CheckLimit() {
  Tokens state = Count(1000, 400);
  CopyDrafts copies;
  copies.Start(state);
  const Tokens text(state.begin(), state.begin() + 100);
  Check(Run(copies, state, text, false, 2).widest == 2, "the limit holds");
  Check(copies.Propose(1, static_cast<std::uint32_t>(state.size()), 0, false)
            .empty(),
        "no room for a draft, no copy");
}

// A restored turn starts from the same tokens as a fresh one and proposes the
// same; what the turn before left behind does not count.
void CheckTurns() {
  const Tokens prompt = Count(1000, 400);
  const Tokens text(prompt.begin() + 50, prompt.begin() + 250);
  Tokens fresh = prompt;
  CopyDrafts one;
  one.Start(fresh);
  const auto first = Run(one, fresh, text);

  CopyDrafts two;
  Tokens other = Count(90000, 300);
  two.Start(other);
  (void)Run(two, other, Tokens(other.begin(), other.begin() + 100));
  Tokens restored = prompt;
  two.Start(restored);
  const auto second = Run(two, restored, text);
  Check(first.rounds == second.rounds && first.proposed == second.proposed &&
            first.accepted == second.accepted,
        "a restored turn copies like a fresh one");
}

// A cancelled turn, or a plain step the helper was not told about, leaves the
// state at another position. No copy then, until the next prompt.
void CheckPosition() {
  Tokens state = Count(1000, 400);
  CopyDrafts copies;
  copies.Start(state);
  Tokens text(state.begin(), state.begin() + 60);
  (void)Run(copies, state, text);
  Check(copies
            .Propose(text[0], static_cast<std::uint32_t>(state.size() - 7), 15,
                     false)
            .empty(),
        "no copy for a state that moved");
  copies.Start(std::span<const Token>(state).first(400));
  state.resize(400);
  Check(Run(copies, state, text).accepted > 30, "the next prompt copies again");
}

// A fake DFlash2 drafter for the Hy4 reply: correct next tokens with high
// confidence, every sixth one wrong with low confidence. The target always
// wins, so the reply text must not depend on how many drafts were kept.
struct FakeDrafter {
  static constexpr float kGood = 0.9F;
  static constexpr float kBad = 0.4F;
  // Proposes up to `max_n` drafts behind `at` in `target`.
  static std::size_t Propose(const Tokens& target, std::size_t at,
                             std::size_t max_n, Tokens& drafts,
                             std::vector<float>& confidence) {
    drafts.clear();
    confidence.clear();
    for (std::size_t i = 0; i < max_n && at + 1 + i < target.size(); ++i) {
      if ((at + 1 + i) % 6 == 5) {
        drafts.push_back(target[at + 1 + i] + 100000);
        confidence.push_back(kBad);
      } else {
        drafts.push_back(target[at + 1 + i]);
        confidence.push_back(kGood);
      }
    }
    return drafts.size();
  }
};

Tokens RunHy4Fake(const Tokens& target, std::size_t max_n, bool priced,
                  superroc::speculative::SpecController* ctrl = nullptr) {
  Tokens out;
  std::size_t pos = 0;
  constexpr float kMinConfidence = 0.45F;
  while (pos < target.size()) {
    // The first token of the round comes from the target, as SelectNext does.
    // Drafts propose what follows it; verification keeps the matching prefix.
    Tokens drafts;
    std::vector<float> conf;
    if (priced && ctrl != nullptr) {
      ctrl->BeginRound();
      const bool exploring = ctrl->Exploring();
      const bool call = exploring || ctrl->CallDrafter(0);
      if (call) {
        Tokens full;
        std::vector<float> full_conf;
        FakeDrafter::Propose(target, pos, 7, full, full_conf);
        if (!full.empty()) {
          std::size_t keep = std::min<std::size_t>(
              ctrl->ChoosePrefix(full_conf, 0), full.size());
          keep = std::min(keep, max_n);
          drafts.assign(full.begin(), full.begin() + keep);
          conf.assign(full_conf.begin(), full_conf.begin() + keep);
        }
      }
    } else {
      Tokens full;
      std::vector<float> full_conf;
      FakeDrafter::Propose(target, pos, max_n, full, full_conf);
      for (std::size_t i = 0; i < full.size(); ++i) {
        if (full_conf[i] < kMinConfidence) {
          break;
        }
        drafts.push_back(full[i]);
        conf.push_back(full_conf[i]);
      }
    }
    std::size_t kept = 0;
    while (kept < drafts.size() && pos + 1 + kept < target.size() &&
           drafts[kept] == target[pos + 1 + kept]) {
      ++kept;
    }
    // The reply draws every token from the target: the first plus the kept
    // drafts. A refused draft never changes the text, only the round count.
    out.push_back(target[pos]);
    for (std::size_t i = 0; i < kept; ++i) {
      out.push_back(target[pos + 1 + i]);
    }
    if (priced && ctrl != nullptr && !drafts.empty()) {
      const std::size_t judged = std::min(drafts.size(), kept + 1);
      ctrl->ObserveRound(std::span<const float>(conf.data(), judged), kept,
                         1 + kept, 1 + drafts.size(), drafts.size(), 8.4,
                         64.0 + 12.5 * drafts.size(), 0);
      ctrl->ObserveChain(conf);
    }
    pos += 1 + kept;
  }
  return out;
}

void CheckHy4DraftCounts() {
  const Tokens target = Count(5000, 30);
  const Tokens none = RunHy4Fake(target, 0, false);
  const Tokens one = RunHy4Fake(target, 1, false);
  const Tokens three = RunHy4Fake(target, 3, false);
  const Tokens seven = RunHy4Fake(target, 7, false);
  Check(none == target, "0 drafts keep the text");
  Check(one == target, "1 draft keeps the text");
  Check(three == target, "3 drafts keep the text");
  Check(seven == target, "7 drafts keep the text");
  superroc::speculative::SpecConfig config{};
  config.limit = 7;
  config.prior = {64.0F, 12.5F, 8.4F, 8.4F, 0.0F};
  config.lam_seed = 0.080;
  config.frozen = false;
  config.accept_prior = superroc::speculative::kSpecDFlash2Prior;
  superroc::speculative::SpecController ctrl(config);
  const Tokens priced_text = RunHy4Fake(target, 7, true, &ctrl);
  Check(priced_text == target, "the priced drafts keep the text");
}

// At a temperature a copy needs a longer match, and only the prompt counts.
void CheckSampled() {
  Tokens state = Count(1000, 400);
  CopyDrafts copies;
  copies.Start(state);
  const Tokens text(state.begin() + 100, state.begin() + 200);
  const auto sampled = Run(copies, state, text, true);
  Check(sampled.accepted > 40, "a sampled reply copies from its prompt");
  Tokens greedy_state = Count(1000, 400);
  CopyDrafts greedy;
  greedy.Start(greedy_state);
  Check(Run(greedy, greedy_state, text).rounds < sampled.rounds,
        "a greedy reply starts to copy earlier");

  Tokens own = Count(1000, 400);
  CopyDrafts reply;
  reply.Start(own);
  Tokens novel = Count(60000, 80);
  novel.insert(novel.end(), novel.begin(), novel.begin() + 80);
  Check(Run(reply, own, novel, true).proposed == 0,
        "a sampled reply is no source for itself");
}

}  // namespace

int main() {
  try {
    CheckRepeatedText();
    CheckNoSource();
    CheckLimit();
    CheckTurns();
    CheckPosition();
    CheckSampled();
    CheckHy4DraftCounts();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "copy_drafts_test: " << checks << " checks passed\n";
  return 0;
}
