// Batch parity probe: a cohort of sessions decodes one cycle at a time,
// once alone (DecodeStep, priced at the cohort width) and once together
// (DecodeBatch), from the same restored state. Greedy and sampled members,
// two of them past the sparse-attention budget, so the drafter catch-up,
// chain steps and their selection all run in both paths. Reports every
// member and cycle whose tokens, sampler state, drafted or accepted counts
// differ. A member whose tokens diverge is not compared after that cycle.
// The greedy members' final snapshots are compared byte for byte; the
// sampled member only keeps the cohort unplanned and is reported, not
// judged. DOC, a plain text file, supplies prompts that prompt lookup
// cannot copy from; without it the prompts repeat one sentence.
// With `ar` the cohort instead advances one argmax token per cycle (Evaluate
// alone against EvaluateBatch): no verification and no draft is involved,
// only the drafter catch-up, so the logits and the snapshots (which hold
// the drafter's cache) isolate the catch-up path.
// With `soak` every member samples with its own seed and is judged. Each
// member first runs alone; then PROBE_REPEAT cohorts (default 40) of changing
// size and order decode together, in every second one the members join at
// different rounds. Every cycle must give the tokens, the sampler state and
// the snapshot of the lone run, whoever shares its passes and however wide
// they are. Sampled replies follow every bit of the logits, so they show what
// an argmax hides. With PROBE_TEMPERATURE=0 (default 0.7) the members plan
// their drafts together, as greedy requests on a server do, and the text is
// judged instead of the cycles. PROBE_PRESENCE sets a presence penalty.
// Between the cohorts a member runs alone again as the control. SOAK-READY on
// stdout is the cue to start other work on the device beside the cohorts.
// With `cancel` one member leaves a shared step, at every point where the step
// asks for it (at most PROBE_REPEAT points when set). Its peers must not
// notice, and it must go on as alone from its restored start.
// With `saves` nothing decodes: every state is copied to the host over and
// over, which shows a copy that loses a part (PROBE_RESTORE=N puts the states
// back every N rounds).
// `soak` and `cancel` fail when no pass had PROBE_MIN_WIDTH rows (default 9);
// 33 and more take the expert pass in two parts. SUPERROC_SPEC_TRACE=2 with
// LFN_MTP_P_MIN=-1 makes every chain as long as it can be. The shared expert
// step needs SUPERROC_Q4_WIDE65=3 and SUPERROC_Q4_VERIFY83=2, which a recipe
// sets.
// A device narrowed to one work-group processor (HSA_CU_MASK=0:0-1) runs a
// launch's groups one after another and so shows a group that reads what
// another group of its launch writes.
// Exit 0 when something was compared and every judged comparison matches.
// PROBE_MAX_DRAFT (1..7, default 7) caps the drafts per cycle; PROBE_MEMBERS
// (2..8, default 4) sets the cohort size.
//   batch_parity_probe --model FIRST.gguf --mtp-model MTP.gguf [CYCLES]
//                      [DOC] [ar | soak | cancel | saves]
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace sampling = superroc::sampling;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Cycle {
  std::vector<std::int32_t> tokens;
  std::uint64_t rng;
  std::uint64_t state;
  bool operator==(const Cycle&) const = default;
};

std::uint64_t Digest(std::span<const std::uint8_t> bytes) {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  std::size_t at = 0;
  for (; at + 8 <= bytes.size(); at += 8) {
    std::uint64_t word = 0;
    std::memcpy(&word, bytes.data() + at, 8);
    hash = (hash ^ word) * 0x9e3779b97f4a7c15ULL;
    hash ^= hash >> 29;
  }
  for (; at < bytes.size(); ++at)
    hash = (hash ^ bytes[at]) * 0x100000001b3ULL;
  return hash;
}

unsigned long Setting(const char* name, unsigned long otherwise) {
  const char* v = std::getenv(name);
  return v != nullptr ? std::strtoul(v, nullptr, 10) : otherwise;
}

// Requests with everything they do alone: what a cohort is judged by.
class Lone {
public:
  static constexpr std::size_t kBudget = 8;

  Lone(qfn::Model& model, const std::string& doc, std::size_t members,
       unsigned cycles)
      : model_(model), cycles_(cycles) {
    if (const char* v = std::getenv("PROBE_TEMPERATURE"))
      temperature_ = std::strtof(v, nullptr);
    if (const char* v = std::getenv("PROBE_PRESENCE"))
      presence_ = std::strtof(v, nullptr);
    // Every second request is long: two cross the 2,048 tokens of the
    // selection budget while they decode, two start behind it.
    constexpr std::size_t kLong[4] = {2040, 2600, 3000, 2046};
    std::string error;
    for (std::size_t i = 0; i < members; ++i) {
      auto& start = starts_.emplace_back();
      const bool is_long = i % 2 != 0;
      start.prompt =
          doc.empty()
              ? model.Tokenize("Request " + std::to_string(i) +
                               ": write the minutes of the bridge inspection "
                               "meeting, with one line for each cracked "
                               "bearing.")
              : model.Tokenize(doc.substr(i * 1500, is_long ? 20000 : 1200));
      if (is_long) {
        const auto pattern = start.prompt;
        start.prompt.resize(kLong[i / 2 % 4]);
        for (std::size_t t = pattern.size(); t < start.prompt.size(); ++t)
          start.prompt[t] = pattern[t % pattern.size()];
      }
      auto first = model.CreateSession(
          superroc::core::SessionMode::kSpeculative, kContext, &error);
      Require(first && first->Sync(start.prompt, &error), error);
      start.state = first->SaveSnapshot(&error);
      Require(start.state != nullptr, error);
      start.alone = Run(i, cycles_);
    }
  }

  [[nodiscard]] std::size_t size() const { return starts_.size(); }
  [[nodiscard]] float temperature() const { return temperature_; }
  [[nodiscard]] const std::vector<Cycle>& alone(std::size_t i) const {
    return starts_[i].alone;
  }
  void Restore(std::size_t i, qfn::Session& session) const {
    std::string error;
    Require(session.RestoreSnapshot(*starts_[i].state, &error), error);
  }
  [[nodiscard]] std::unique_ptr<qfn::Session> Session(std::size_t i) const {
    std::string error;
    auto made = model_.CreateSession(superroc::core::SessionMode::kSpeculative,
                                     kContext, &error);
    Require(made != nullptr, error);
    Restore(i, *made);
    return made;
  }
  [[nodiscard]] sampling::SamplerState Sampler(std::size_t i) const {
    sampling::SamplingConfig config;
    config.seed = static_cast<std::int64_t>(100 + i);
    config.temperature = temperature_;
    config.presence_penalty = presence_;
    const auto& prompt = starts_[i].prompt;
    return sampling::SamplerState(
        config, std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  }
  static Cycle After(const qfn::Session& session,
                     const qfn::Session::DecodeResult& result,
                     const sampling::SamplerState& sampler) {
    std::string error;
    const auto state = session.SaveSnapshot(&error);
    Require(state != nullptr, error);
    return {result.tokens, sampler.rng_state(), Digest(state->bytes())};
  }
  // Steps of a restored session by itself.
  [[nodiscard]] std::vector<Cycle> Run(std::size_t i, unsigned cycles,
                                       qfn::Session* session = nullptr) const {
    std::unique_ptr<qfn::Session> own;
    if (session == nullptr) {
      own = Session(i);
      session = own.get();
    }
    std::vector<Cycle> run;
    auto sampler = Sampler(i);
    for (unsigned c = 0; c < cycles; ++c) {
      std::string error;
      qfn::Session::DecodeResult result;
      Require(session->DecodeStep(kBudget, sampler, &result, &error, false),
              error);
      run.push_back(After(*session, result, sampler));
    }
    return run;
  }

private:
  static constexpr std::uint32_t kContext = 4096;
  struct Start {
    std::unique_ptr<qfn::SessionSnapshot> state;
    std::vector<std::int32_t> prompt;
    std::vector<Cycle> alone;
  };
  qfn::Model& model_;
  unsigned cycles_;
  float temperature_{0.7F};
  float presence_{0.F};
  std::vector<Start> starts_;
};

// One request leaves at a point of a shared step, another point each time. The
// others must end the step as alone, and so must the one that left once it is
// back at its start.
int Cancel(qfn::Model& model, const std::string& doc, std::size_t members) {
  constexpr unsigned kAfter = 3;
  const Lone lone(model, doc, members, kAfter);
  std::string error;
  std::vector<std::unique_ptr<qfn::Session>> sessions;
  for (std::size_t i = 0; i < members; ++i)
    sessions.push_back(lone.Session(i));
  // How often a step asks: one that is never told to stop. Then the points.
  unsigned total = 0;
  std::size_t left = 0, wrong = 0, widest = 0;
  const auto step = [&](std::size_t victim, unsigned point) {
    unsigned asked = 0;
    std::vector<sampling::SamplerState> samplers;
    std::vector<qfn::Session::DecodeResult> results(members);
    std::vector<qfn::Session::BatchOutcome> outcomes(members);
    std::vector<qfn::Session::DecodeRequest> requests;
    std::vector<std::uint64_t> drafted;
    samplers.reserve(members);
    for (std::size_t i = 0; i < members; ++i) {
      lone.Restore(i, *sessions[i]);
      samplers.push_back(lone.Sampler(i));
      drafted.push_back(sessions[i]->Statistics().drafted);
      requests.push_back({sessions[i].get(), Lone::kBudget, &samplers[i],
                          &results[i], false, &outcomes[i]});
    }
    sessions[victim]->SetCancellationCheck(
        [&] { return ++asked >= point && point != 0; });
    const bool all = qfn::Session::DecodeBatch(requests, &error);
    sessions[victim]->SetCancellationCheck({});
    const bool gone = !outcomes[victim].completed;
    Require(all != gone, "the batch and its requests disagree");
    if (point == 0)
      total = asked;
    left += gone;
    std::size_t rows = 0;
    for (std::size_t i = 0; i < members; ++i) {
      rows += 1 + sessions[i]->Statistics().drafted - drafted[i];
      if (i == victim && gone)
        continue;
      if (outcomes[i].completed && Lone::After(*sessions[i], results[i],
                                               samplers[i]) == lone.alone(i)[0])
        continue;
      ++wrong;
      std::cout << "CANCEL-MISMATCH point=" << point << " left=" << victim
                << " member=" << i << " " << outcomes[i].error << "\n";
    }
    widest = std::max(widest, rows);
    if (!gone)
      return;
    lone.Restore(victim, *sessions[victim]);
    if (lone.Run(victim, kAfter, sessions[victim].get()) !=
        lone.alone(victim)) {
      ++wrong;
      std::cout << "CANCEL-MISMATCH point=" << point << " member=" << victim
                << " differs after it came back\n";
    }
  };
  step(0, 0);
  // PROBE_REPEAT caps the number of points; unset takes every one.
  const auto cap = Setting("PROBE_REPEAT", total);
  Require(total != 0 && cap != 0, "no point to leave at");
  const auto stride =
      std::max<unsigned>(1, static_cast<unsigned>((total + cap - 1) / cap));
  std::size_t points = 0;
  for (unsigned point = 1; point <= total; point += stride)
    step(points++ % members, point);
  std::cout << "CANCEL members=" << members << " asked=" << total
            << " points=" << points << " left=" << left << " widest=" << widest
            << " wrong=" << wrong << "\n";
  return wrong == 0 && left != 0 && widest >= Setting("PROBE_MIN_WIDTH", 9) ? 0
                                                                            : 1;
}

// Saves every member's state again and again and compares each copy with the
// first one, byte by byte. The sessions do not move, so any difference comes
// from the copy. PROBE_REPEAT counts the rounds over all members.
int Saves(qfn::Model& model, const std::string& doc, std::size_t members) {
  const Lone lone(model, doc, members, 1);
  std::string error;
  std::vector<std::unique_ptr<qfn::Session>> sessions;
  std::vector<std::vector<std::uint8_t>> first;
  for (std::size_t i = 0; i < members; ++i) {
    sessions.push_back(lone.Session(i));
    const auto state = sessions[i]->SaveSnapshot(&error);
    Require(state != nullptr, error);
    first.emplace_back(state->bytes().begin(), state->bytes().end());
  }
  const auto rounds = Setting("PROBE_REPEAT", 100);
  const auto restore = Setting("PROBE_RESTORE", 0);
  constexpr std::size_t kPage = 4096;
  std::size_t saves = 0, wrong = 0, pages = 0, empty = 0, second_right = 0;
  for (unsigned r = 0; r < rounds; ++r) {
    for (std::size_t i = 0; i < members; ++i) {
      if (restore != 0 && r % restore == restore - 1)
        lone.Restore(i, *sessions[i]);
      const auto state = sessions[i]->SaveSnapshot(&error);
      Require(state != nullptr, error);
      const auto got = state->bytes();
      const auto& want = first[i];
      Require(got.size() == want.size(), "the size of a state changed");
      ++saves;
      if (std::memcmp(got.data(), want.data(), got.size()) == 0)
        continue;
      ++wrong;
      const auto base = reinterpret_cast<std::uintptr_t>(got.data());
      for (std::size_t at = 0; at < got.size();) {
        const auto n = std::min(got.size() - at, kPage - (base + at) % kPage);
        if (std::memcmp(got.data() + at, want.data() + at, n) != 0) {
          const auto zeros = static_cast<std::size_t>(
              std::count(got.begin() + at, got.begin() + at + n, 0));
          ++pages;
          empty += zeros == n;
          std::cout << "SAVE-MISMATCH round=" << r << " member=" << i
                    << " offset=" << at << " of=" << got.size()
                    << " page_at=" << (base + at) % kPage << " bytes=" << n
                    << " zeros=" << zeros << "\n";
        }
        at += n;
      }
      const auto again = sessions[i]->SaveSnapshot(&error);
      Require(again != nullptr, error);
      second_right += std::ranges::equal(again->bytes(), want);
    }
  }
  std::cout << "SAVES members=" << members << " saves=" << saves
            << " wrong=" << wrong << " pages=" << pages
            << " pages_of_zeros=" << empty << " second_right=" << second_right
            << "\n";
  return wrong == 0 && saves != 0 ? 0 : 1;
}

// Requests alone against the same requests in many cohorts.
int Soak(qfn::Model& model, const std::string& doc, std::size_t members,
         unsigned cycles) {
  std::string error;
  const auto repeats = Setting("PROBE_REPEAT", 40);
  const Lone lone(model, doc, members, cycles);
  // The cue for a load beside the cohorts: the references stand.
  std::cout << "SOAK-READY" << std::endl;
  std::size_t wrong = 0, compared = 0, lone_runs = 0, lone_wrong = 0;
  std::size_t texts = 0, texts_wrong = 0, text_tokens = 0;
  std::size_t wrong_copies = 0;
  std::map<std::size_t, std::pair<std::size_t, std::size_t>> widths, replays;
  // Where and by how much a member's state left the lone run's.
  const auto locate = [&](std::size_t i, unsigned cycle,
                          std::span<const std::uint8_t> got) {
    auto single = lone.Session(i);
    auto draws = lone.Sampler(i);
    for (unsigned c = 0; c <= cycle; ++c) {
      qfn::Session::DecodeResult result;
      Require(single->DecodeStep(Lone::kBudget, draws, &result, &error, false),
              error);
    }
    const auto kept = single->SaveSnapshot(&error);
    Require(kept != nullptr, error);
    const auto want = kept->bytes();
    std::size_t words = 0, first = 0, last = 0;
    for (std::size_t at = 0; at + 4 <= std::min(got.size(), want.size());
         at += 4) {
      if (std::memcmp(got.data() + at, want.data() + at, 4) == 0)
        continue;
      first = words++ == 0 ? at : first;
      last = at;
    }
    std::cout << "  state bytes=" << want.size() << "/" << got.size()
              << " different_words=" << words << " first=" << first
              << " last=" << last;
    const auto show = [&](std::size_t at) {
      float x = 0, y = 0;
      std::memcpy(&x, want.data() + at, 4);
      std::memcpy(&y, got.data() + at, 4);
      std::cout << " [" << at << "] " << x << " against " << y;
    };
    if (words != 0) {
      show(first);
      show(last);
    }
    const auto a = single->Logits();
    std::cout << " logits=" << a.size() << "\n";
  };
  std::mt19937 dice{20261224};
  for (unsigned r = 0; r < repeats; ++r) {
    // Between the cohorts one member runs alone again, the control: when this
    // differs too, the cohort is not to blame.
    ++lone_runs;
    lone_wrong += lone.Run(r % members, cycles) != lone.alone(r % members);
    // 8, 7, ... 2 members, starting with another one each time. In every
    // second cohort they join at different rounds, so the passes take other
    // widths and other mixes of chain lengths than a common start gives.
    const std::size_t count = members - (r / 2) % (members - 1);
    const bool staggered = r % 2 != 0;
    struct Member {
      std::size_t id;
      unsigned join;
      std::unique_ptr<qfn::Session> session;
      sampling::SamplerState sampler;
      unsigned cycle{0};
      bool left{false};
      std::size_t replay{1};
      std::vector<std::int32_t> text;
    };
    std::vector<Member> cohort;
    for (std::size_t k = 0; k < count; ++k) {
      const auto id = (k * (r % 4 > 1 ? members - 1 : 1) + r) % members;
      cohort.push_back({id, staggered ? dice() % 9 : 0U, lone.Session(id),
                        lone.Sampler(id)});
    }
    for (unsigned round = 0;; ++round) {
      std::vector<std::size_t> live;
      for (std::size_t k = 0; k < count; ++k)
        if (round >= cohort[k].join && cohort[k].cycle < cycles)
          live.push_back(k);
      if (live.empty() && round > 9)
        break;
      if (live.empty())
        continue;
      std::vector<qfn::Session::DecodeResult> results(live.size());
      std::vector<qfn::Session::DecodeRequest> requests;
      std::vector<std::uint64_t> drafted;
      for (std::size_t j = 0; j < live.size(); ++j) {
        auto& m = cohort[live[j]];
        drafted.push_back(m.session->Statistics().drafted);
        requests.push_back(
            {m.session.get(), Lone::kBudget, &m.sampler, &results[j], false});
      }
      Require(qfn::Session::DecodeBatch(requests, &error), error);
      // The drafter first replays what each member committed last time.
      std::size_t rows = 0, replay = 0;
      std::string lengths;
      for (std::size_t j = 0; j < live.size(); ++j) {
        const auto n =
            1 + cohort[live[j]].session->Statistics().drafted - drafted[j];
        rows += n;
        replay += cohort[live[j]].replay;
        cohort[live[j]].replay = results[j].tokens.size();
        lengths += (j != 0 ? "," : "") + std::to_string(n);
      }
      auto& [passes, bad] = widths[rows];
      auto& [replay_passes, replay_bad] = replays[replay];
      ++passes;
      ++replay_passes;
      for (std::size_t j = 0; j < live.size(); ++j) {
        auto& m = cohort[live[j]];
        const auto cycle = m.cycle++;
        m.text.insert(m.text.end(), results[j].tokens.begin(),
                      results[j].tokens.end());
        if (m.left)
          continue;
        const auto& expected = lone.alone(m.id)[cycle];
        const bool tokens = results[j].tokens == expected.tokens;
        const bool draws = m.sampler.rng_state() == expected.rng;
        const auto saved = m.session->SaveSnapshot(&error);
        Require(saved != nullptr, error);
        const bool state = Digest(saved->bytes()) == expected.state;
        ++compared;
        if (tokens && draws && state)
          continue;
        m.left = true;
        ++wrong;
        ++bad;
        ++replay_bad;
        // The session has not moved on. A second copy that is right says the
        // state on the device was right and the first copy was not.
        const auto second = m.session->SaveSnapshot(&error);
        Require(second != nullptr, error);
        const bool copy_only =
            tokens && draws && Digest(second->bytes()) == expected.state;
        wrong_copies += copy_only;
        std::cout << "SOAK-MISMATCH cohort=" << r << " round=" << round
                  << " rows=" << rows << " replay=" << replay
                  << " lengths=" << lengths << " place=" << j
                  << " member=" << m.id << " cycle=" << cycle
                  << " tokens_equal=" << tokens << " rng_equal=" << draws
                  << " state_equal=" << state
                  << " second_copy_equal=" << copy_only;
        if (wrong <= 6)
          locate(m.id, cycle, saved->bytes());
        else
          std::cout << "\n";
      }
    }
    // The text alone: a chain of another length commits more or fewer tokens
    // in a step, so the common part of both token strings is what counts.
    for (const auto& m : cohort) {
      std::vector<std::int32_t> want;
      for (const auto& c : lone.alone(m.id))
        want.insert(want.end(), c.tokens.begin(), c.tokens.end());
      const auto common = std::min(want.size(), m.text.size());
      const auto at = static_cast<std::size_t>(
          std::mismatch(want.begin(),
                        want.begin() + static_cast<std::ptrdiff_t>(common),
                        m.text.begin())
              .first -
          want.begin());
      ++texts;
      text_tokens += common;
      if (at == common)
        continue;
      if (++texts_wrong <= 6)
        std::cout << "SOAK-TEXT cohort=" << r << " member=" << m.id
                  << " differs at token " << at << " of " << common << "\n";
    }
  }
  for (const auto& [name, table] : {std::pair{"SOAK-WIDTHS", &widths},
                                    std::pair{"SOAK-REPLAYS", &replays}}) {
    std::cout << name << " rows:passes(first differences)";
    for (const auto& [rows, seen] : *table)
      std::cout << " " << rows << ":" << seen.first << "(" << seen.second
                << ")";
    std::cout << "\n";
  }
  std::cout << "SOAK members=" << members << " cycles=" << cycles
            << " cohorts=" << repeats << " compared=" << compared
            << " wrong=" << wrong << " of_these_only_the_copy=" << wrong_copies
            << " lone_runs=" << lone_runs << " lone_wrong=" << lone_wrong
            << "\n"
            << "SOAK-TEXTS temperature=" << lone.temperature()
            << " texts=" << texts << " different=" << texts_wrong
            << " tokens_compared=" << text_tokens << "\n";
  // At temperature 0 the requests plan their drafts together, so a step of a
  // cohort may end elsewhere than alone: there the text decides.
  const bool same = lone.temperature() == 0.F
                        ? texts_wrong == 0 && text_tokens != 0
                        : wrong == 0 && compared != 0;
  const auto widest = widths.empty() ? 0 : widths.rbegin()->first;
  if (widest < Setting("PROBE_MIN_WIDTH", 9)) {
    std::cout << "SOAK-NARROW no pass was as wide as PROBE_MIN_WIDTH\n";
    return 1;
  }
  return same && lone_wrong == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: batch_parity_probe --model FIRST.gguf --mtp-model "
                 "MTP.gguf [CYCLES]\n";
    return 77;
  }
  try {
    const unsigned cycles =
        argc > 5 ? static_cast<unsigned>(std::strtoul(argv[5], nullptr, 10))
                 : 24;
    std::string doc;
    if (argc > 6) {
      std::ifstream in(argv[6]);
      std::stringstream text;
      text << in.rdbuf();
      doc = text.str();
      Require(doc.size() > 60000, "DOC must hold at least 60000 characters");
    }
    std::uint32_t max_draft = 7;
    if (const char* v = std::getenv("PROBE_MAX_DRAFT"))
      max_draft = std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)), 1, 7);
    std::string error;
    auto model = qfn::Model::Load(argv[2],
                                  {.max_context = 6145,
                                   .mtp_model_path = argv[4],
                                   .max_draft_tokens = max_draft,
                                   .decode_concurrency = 8},
                                  &error);
    Require(model != nullptr, error);
    Require(model->HasMtp(), "the probe needs a drafter");
    // PROBE_MEMBERS (2..8, default 4) keeps the first members of the cohort.
    std::size_t members = 4;
    if (const char* v = std::getenv("PROBE_MEMBERS"))
      members = std::clamp<std::size_t>(std::strtoul(v, nullptr, 10), 2, 8);
    if (argc > 7 && std::string_view(argv[7]) == "soak")
      return Soak(*model, doc, members, cycles);
    if (argc > 7 && std::string_view(argv[7]) == "saves")
      return Saves(*model, doc, members);
    if (argc > 7 && std::string_view(argv[7]) == "cancel")
      return Cancel(*model, doc, members);
    // Prompt lengths: two short, two past the 2048-token selection budget,
    // then one more of each and two that cross the budget while decoding.
    const std::size_t lengths[8] = {0, 4095, 0, 2600, 0, 3000, 2040, 2046};
    std::vector<std::unique_ptr<qfn::Session>> serial, batched;
    std::vector<sampling::SamplerState> serial_samplers, batch_samplers;
    for (std::size_t i = 0; i < members; ++i) {
      serial.push_back(model->CreateSession(
          superroc::core::SessionMode::kSpeculative, 6145, &error));
      batched.push_back(model->CreateSession(
          superroc::core::SessionMode::kSpeculative, 6145, &error));
      Require(serial.back() && batched.back(), error);
      std::vector<std::int32_t> prompt;
      if (!doc.empty()) {
        // Distinct passages; the short members keep their first 300 tokens.
        const auto last = doc.size() - std::min<std::size_t>(45000, doc.size());
        prompt = model->Tokenize(doc.substr(std::min(i * 15000, last), 45000));
        prompt.resize(std::min<std::size_t>(
            prompt.size(), lengths[i] != 0 ? lengths[i] : 300));
      } else {
        prompt = model->Tokenize(
            "Request " + std::to_string(i) +
            ": the committee reviewed the bridge inspection report, listed "
            "the cracked bearings, scheduled repairs for spring, and asked "
            "for a cost estimate before the next meeting. Continue the "
            "minutes:");
        if (lengths[i] > prompt.size()) {
          const auto pattern = prompt;
          prompt.resize(lengths[i]);
          for (std::size_t t = pattern.size(); t < prompt.size(); ++t)
            prompt[t] = pattern[t % pattern.size()];
        }
      }
      Require(serial.back()->Sync(prompt, &error), error);
      auto snapshot = serial.back()->SaveSnapshot(&error);
      Require(snapshot && batched.back()->RestoreSnapshot(*snapshot, &error),
              error);
      std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
      sampling::SamplingConfig config;
      config.seed = static_cast<std::int64_t>(11 + i);
      if (i == 2) {
        // One sampled member keeps the cohort unplanned, as in serving.
        config.temperature = 0.8F;
        config.top_k = 40;
      }
      serial_samplers.emplace_back(config, history);
      batch_samplers.emplace_back(config, history);
    }
    const bool ar = argc > 7 && std::string_view(argv[7]) == "ar";
    if (ar) {
      std::size_t logit_mismatch = 0;
      for (unsigned cycle = 0; cycle < cycles; ++cycle) {
        std::vector<qfn::Session::AdvanceRequest> advances;
        for (std::size_t i = 0; i < members; ++i) {
          const auto logits = serial[i]->Logits();
          const auto token = static_cast<std::int32_t>(
              std::max_element(logits.begin(), logits.end()) - logits.begin());
          Require(serial[i]->Evaluate(token, &error), error);
          advances.push_back({batched[i].get(), token});
        }
        Require(qfn::Session::EvaluateBatch(advances, &error), error);
        for (std::size_t i = 0; i < members; ++i) {
          const auto a = serial[i]->Logits();
          const auto b = batched[i]->Logits();
          if (a.size() != b.size() ||
              std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
            ++logit_mismatch;
        }
      }
      std::size_t snapshot_mismatch = 0;
      for (std::size_t i = 0; i < members; ++i) {
        const auto a = serial[i]->SaveSnapshot(&error);
        const auto b = batched[i]->SaveSnapshot(&error);
        Require(a && b, error);
        const bool same = std::equal(a->bytes().begin(), a->bytes().end(),
                                     b->bytes().begin(), b->bytes().end());
        snapshot_mismatch += same ? 0 : 1;
        std::cout << "AR member=" << i << " position=" << serial[i]->Position()
                  << " snapshot_equal=" << (same ? 1 : 0) << "\n";
      }
      std::cout << "ARPARITY members=" << members << " cycles=" << cycles
                << " logit_mismatch=" << logit_mismatch
                << " snapshot_mismatch=" << snapshot_mismatch << "\n";
      return logit_mismatch == 0 && snapshot_mismatch == 0 ? 0 : 1;
    }
    std::size_t token_mismatch = 0;
    std::size_t stat_mismatch = 0;
    std::vector<bool> diverged(members, false);
    constexpr std::size_t kSampled = 2;
    std::uint64_t serial_drafted = 0, serial_accepted = 0;
    std::uint64_t batch_drafted = 0, batch_accepted = 0;
    for (unsigned cycle = 0; cycle < cycles; ++cycle) {
      std::vector<qfn::Session::DecodeResult> expected(members),
          actual(members);
      std::vector<qfn::Session::DecodeRequest> requests;
      std::vector<qfn::Session::SpeculativeStats> serial_before, batch_before;
      for (std::size_t i = 0; i < members; ++i) {
        const std::size_t budget = 1 + (i * 3 + cycle * 5 + 7) % 8;
        serial_before.push_back(serial[i]->Statistics());
        batch_before.push_back(batched[i]->Statistics());
        Require(serial[i]->DecodeStep(budget, serial_samplers[i], &expected[i],
                                      &error, false, members),
                error);
        requests.push_back(
            {batched[i].get(), budget, &batch_samplers[i], &actual[i], false});
      }
      Require(qfn::Session::DecodeBatch(requests, &error), error);
      for (std::size_t i = 0; i < members; ++i) {
        if (diverged[i])
          continue;
        const auto& a = serial[i]->Statistics();
        const auto& b = batched[i]->Statistics();
        const auto ad = a.drafted - serial_before[i].drafted;
        const auto aa = a.accepted - serial_before[i].accepted;
        const auto bd = b.drafted - batch_before[i].drafted;
        const auto ba = b.accepted - batch_before[i].accepted;
        if (i != kSampled) {
          serial_drafted += ad;
          serial_accepted += aa;
          batch_drafted += bd;
          batch_accepted += ba;
        }
        const bool same_tokens = expected[i].tokens == actual[i].tokens;
        const bool same_rng =
            serial_samplers[i].rng_state() == batch_samplers[i].rng_state();
        const bool tokens = same_tokens && same_rng;
        const bool stats = ad == bd && aa == ba;
        diverged[i] = !tokens;
        if (i != kSampled) {
          token_mismatch += tokens ? 0 : 1;
          stat_mismatch += stats ? 0 : 1;
        }
        if (!tokens || !stats) {
          std::cout << "MISMATCH cycle=" << cycle << " member=" << i
                    << " position=" << serial[i]->Position()
                    << " serial_drafted=" << ad << " serial_accepted=" << aa
                    << " batch_drafted=" << bd << " batch_accepted=" << ba
                    << " tokens_equal=" << (same_tokens ? 1 : 0)
                    << " rng_equal=" << (same_rng ? 1 : 0)
                    << " serial_tokens=" << expected[i].tokens.size()
                    << " batch_tokens=" << actual[i].tokens.size() << "\n";
        }
      }
    }
    std::size_t snapshot_mismatch = 0;
    for (std::size_t i = 0; i < members; ++i) {
      if (i == kSampled || diverged[i])
        continue;
      const auto a = serial[i]->SaveSnapshot(&error);
      const auto b = batched[i]->SaveSnapshot(&error);
      Require(a && b, error);
      if (!std::equal(a->bytes().begin(), a->bytes().end(), b->bytes().begin(),
                      b->bytes().end()))
        ++snapshot_mismatch;
    }
    std::cout << "PARITY members=" << members << " cycles=" << cycles
              << " token_mismatch=" << token_mismatch
              << " stat_mismatch=" << stat_mismatch
              << " snapshot_mismatch=" << snapshot_mismatch
              << " serial_drafted=" << serial_drafted
              << " serial_accepted=" << serial_accepted
              << " batch_drafted=" << batch_drafted
              << " batch_accepted=" << batch_accepted << "\n";
    return token_mismatch == 0 && stat_mismatch == 0 && snapshot_mismatch == 0
               ? 0
               : 1;
  } catch (const std::exception& e) {
    std::cerr << "batch_parity_probe: " << e.what() << "\n";
    return 2;
  }
}
