#include "src/models/qwen38_flash_next/prompt_lookup.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qfn = superroc::models::qwen38_flash_next;
using Lookup = qfn::PromptLookup;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::int32_t> Range(std::int32_t first, std::size_t count) {
  std::vector<std::int32_t> out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = first + static_cast<std::int32_t>(i);
  return out;
}

// A copied passage is proposed once the context repeats kMinMatch tokens of
// it; the proposal continues where the earlier copy continued.
void CheckCopy() {
  auto committed = Range(1000, 40);  // the "file"
  const auto noise = Range(5000, 7);
  committed.insert(committed.end(), noise.begin(), noise.end());
  // The answer starts quoting the file: 10 committed + anchor + one draft.
  committed.insert(committed.end(), committed.begin() + 5,
                   committed.begin() + 15);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {1015, 1016};
  const auto match = lookup.Find(committed, tail);
  Require(match.length == 12, "a 12-token copy was not matched in full");
  Require(match.start == 17 && committed[match.start] == 1017,
          "the proposal does not continue the copied passage");
  // One token shorter is below the gate.
  const std::vector<std::int32_t> short_tail = {1015};
  Require(lookup.Find(committed, short_tail).length == 0,
          "an 11-token match passed the 12-token gate");
  Require(lookup.Find(committed, tail, Lookup::kSampledMinMatch).length == 0,
          "a short syntax match passed the sampled gate");
  const auto long_tail = Range(1015, 14);
  const auto sampled =
      lookup.Find(committed, long_tail, Lookup::kSampledMinMatch);
  Require(sampled.length == 24 && sampled.start == 29,
          "a 24-token match did not pass the sampled gate");
}

// Several earlier occurrences of the key: the one matching furthest back
// wins, not merely the most recent.
void CheckLongestWins() {
  std::vector<std::int32_t> committed;
  const auto a = Range(100, 20);  // occurrence with a long shared history
  committed.insert(committed.end(), a.begin(), a.end());
  committed.push_back(7);
  // A later occurrence of the last three tokens (117 118 119) with a
  // different history and continuation.
  committed.insert(committed.end(), {900, 901, 117, 118, 119, 8});
  // Context: the long history again.
  committed.insert(committed.end(), a.begin(), a.begin() + 17);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {117, 118, 119};
  const auto match = lookup.Find(committed, tail);
  Require(match.length >= 12 && committed[match.start] == 7,
          "the longest-matching occurrence was not chosen");
}

// Incremental indexing equals indexing everything at once; a shorter
// history (a reset session) restarts the index.
void CheckIncremental() {
  auto committed = Range(1, 30);
  committed.insert(committed.end(), committed.begin(), committed.begin() + 20);
  Lookup whole;
  whole.Extend(committed);
  Lookup steps;
  for (std::size_t n = 1; n <= committed.size(); n += 3) {
    steps.Extend(std::span<const std::int32_t>(committed).first(n));
  }
  steps.Extend(committed);
  const std::vector<std::int32_t> tail = {21};
  const auto a = whole.Find(committed, tail);
  const auto b = steps.Find(committed, tail);
  Require(a.length == b.length && a.start == b.start && a.length >= 12,
          "incremental indexing differs from a full build");
  const auto fresh = Range(500, 10);
  steps.Extend(fresh);
  Require(steps.Find(fresh, tail).length == 0,
          "a shorter history kept old keys");
}

// A history rewritten in place (a cache restore) at the same or a greater
// length restarts the index instead of proposing the old tokens.
void CheckRewrite() {
  auto committed = Range(1, 30);
  committed.insert(committed.end(), committed.begin(), committed.begin() + 20);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {21};
  Require(lookup.Find(committed, tail).length >= 12, "setup: no copy found");
  // Same length, different tokens: nothing of the old history may match.
  auto rewritten = Range(700, committed.size());
  lookup.Extend(rewritten);
  const std::vector<std::int32_t> old_tail = {1, 2, 3};
  Require(lookup.Find(rewritten, old_tail).length == 0,
          "a same-length rewrite kept old keys");
  // Longer and different from the start: rebuilt from the new history.
  auto longer = Range(300, 25);
  longer.insert(longer.end(), longer.begin(), longer.begin() + 15);
  lookup.Extend(longer);
  const std::vector<std::int32_t> new_tail = {315};
  const auto match = lookup.Find(longer, new_tail);
  Require(match.length >= 12 && longer[match.start] == 316,
          "a longer rewrite was not re-indexed");
}

// Proposals always start inside the committed tokens, never in the tail.
void CheckProposalInsideCommitted() {
  auto committed = Range(1, 20);
  committed.insert(committed.end(), committed.begin(), committed.end());
  Lookup lookup;
  for (std::size_t n = 1; n <= committed.size(); ++n) {
    const auto view = std::span<const std::int32_t>(committed).first(n);
    lookup.Extend(view);
    for (std::size_t t = 0; t <= 3; ++t) {
      const std::vector<std::int32_t> tail(committed.begin(),
                                           committed.begin() + t);
      const auto match = lookup.Find(view, tail);
      Require(match.length == 0 || match.start < view.size(),
              "a proposal started past the committed tokens");
    }
  }
}

// After a verified copy, a match of kResumeMinMatch tokens is enough where
// that copy's source continues: the output edited a few tokens and rejoined
// the text it was copying. Elsewhere the kMinMatch gate still applies.
void CheckResume() {
  auto committed = Range(1000, 40);  // the "file"
  const auto noise = Range(5000, 7);
  committed.insert(committed.end(), noise.begin(), noise.end());
  // The answer copied file[5, 20), then replaced file[20, 22) with an edit
  // and rejoined at file[22].
  committed.insert(committed.end(), committed.begin() + 5,
                   committed.begin() + 20);
  committed.insert(committed.end(), {7001, 7002, 1022, 1023, 1024});
  const std::vector<std::int32_t> tail = {1025, 1026};
  Lookup lookup;
  lookup.Extend(committed);
  Require(lookup.Find(committed, tail).length == 0,
          "a 5-token match passed without a copy to resume");
  // A long matching prefix did not predict the continuation: a fully
  // rejected copy must not open the shorter gate.
  lookup.Observe(20, 8, 0);
  Require(lookup.Find(committed, tail).length == 0,
          "a rejected full match enabled short copies");
  lookup.Observe(20, 8, 3);
  Require(lookup.Find(committed, tail).length == 0,
          "a mostly rejected full match enabled short copies");
  lookup.Observe(20, 8, 4);
  const auto match = lookup.Find(committed, tail);
  Require(match.length == 5 && match.start == 27,
          "a resumed copy was not matched");
  // A resumed copy that keeps half its tokens still resumes; one that keeps
  // fewer has left the text, until a full match copies again.
  lookup.Observe(match.start, 8, 4);
  Require(lookup.Find(committed, tail).length == 5,
          "a resumed copy that kept half stopped resuming");
  lookup.Observe(match.start, 8, 3);
  Require(lookup.Find(committed, tail).length == 0,
          "a mostly rejected resumed copy kept resuming");
  lookup.Observe(20, 8, 4);
  Require(lookup.Find(committed, tail).length == 5,
          "a full copy did not restart resuming");
  const std::vector<std::int32_t> short_tail = {1025};
  Require(lookup.Find(committed, short_tail).length == 0,
          "a 4-token match resumed a copy");
  // A long copy in a run that has held breaks at an edited place: the run is
  // remembered, until a few such copies in a row have ended it.
  lookup.Observe(4, 20, 20);
  lookup.Observe(24, 40, 7);
  Require(lookup.Find(committed, tail).length == 5,
          "an edit inside a long copy ended the run");
  lookup.Observe(27, 40, 0);
  Require(lookup.Find(committed, tail).length == 0,
          "an empty copy after it did not end a short run");
  std::vector<Lookup> runs(1);
  runs[0].Extend(committed);
  for (int i = 0; i < 5; ++i)
    runs[0].Observe(24, 1, 1);
  for (std::size_t i = 0; i < 40; ++i)
    runs[0].Observe(24 + i % 2, 2, 2);
  for (int broken = 0; broken < 2; ++broken) {
    runs[0].Observe(27, 40, 0);
    Require(runs[0].Find(committed, tail).length == 5,
            "one or two empty copies ended a long run");
  }
  runs[0].Observe(27, 40, 0);
  Require(runs[0].Find(committed, tail).length == 0,
          "three empty copies did not end a long run");
  // Clear() forgets the run with everything else.
  runs[0].Observe(4, 20, 20);
  runs[0].Clear();
  runs[0].Extend(committed);
  runs[0].Observe(24, 40, 3);
  Require(runs[0].Find(committed, tail).length == 0, "a run outlived Clear()");
  // A copy whose source continues far from this match does not lower the
  // gate, and Clear() forgets the copy.
  lookup.Observe(600, 8, 4);
  Require(lookup.Find(committed, tail).length == 0,
          "a distant copy lowered the gate");
  // A saved state resumes the same copy after a restore; a new request
  // starts with nothing to resume.
  lookup.Observe(20, 8, 4);
  const auto state = lookup.Save();
  Require(Lookup::Valid(state, committed.size()) && !Lookup::Valid(state, 19) &&
              !Lookup::Valid({.request_start = 1000}, committed.size()),
          "prompt-lookup state validation");
  Lookup restored;
  restored.Restore(state);
  restored.Extend(committed);
  Require(restored.Find(committed, tail).start == 27,
          "a restored state did not resume the copy");
  restored.BeginRequest();
  Require(restored.Find(committed, tail).length == 0 &&
              restored.Save().resume == Lookup::kNoState,
          "a new request resumed the last copy");
  lookup.Clear();
  lookup.Extend(committed);
  Require(lookup.Find(committed, tail).length == 0,
          "Clear() kept the last copy");
}

// A request's first decode step copies nothing; the flag survives a
// snapshot taken before that step and not one taken after it.
void CheckFirstStep() {
  Lookup lookup;
  lookup.BeginRequest();
  const auto before = lookup.Save();
  Require(!lookup.Step(10) && lookup.Step(11) && lookup.Step(12),
          "only a request's first step skips copying");
  Require(lookup.Save().request_start == 10, "request boundary drifted");
  Lookup restored;
  restored.Restore(before);
  Require(!restored.Step(10), "a restored first step copied");
  restored.Restore(lookup.Save());
  Require(restored.Step(12), "a restored later step skipped copying");
  restored.BeginRequest();
  Require(!restored.Step(20), "a new request copied on its first step");
}

void CheckRequestBoundary() {
  auto committed = Range(1000, 64);
  const auto noise = Range(5000, 7);
  committed.insert(committed.end(), noise.begin(), noise.end());
  // Twenty tokens of shared framing precede the actual generated answer.
  const auto wrapper = Range(1005, 20);
  committed.insert(committed.end(), wrapper.begin(), wrapper.end());
  Lookup lookup;
  // Force reindexing a shorter history after Step has set the boundary.
  const auto old_history = Range(7000, 160);
  lookup.Extend(old_history);
  lookup.BeginRequest();
  const auto start = committed.size();
  Require(!lookup.Step(start), "first step copied");
  const auto prefix = Range(1025, 3);
  committed.insert(committed.end(), prefix.begin(), prefix.end());
  lookup.Extend(committed);
  Require(lookup.Step(committed.size()), "second step skipped");
  const std::vector<std::int32_t> tail{1028};
  Require(lookup.Find(committed, tail, Lookup::kSampledMinMatch).length == 0,
          "the shared wrapper inflated a four-token answer into a full match");
  const auto rest = Range(1028, 20);
  committed.insert(committed.end(), rest.begin(), rest.end());
  lookup.Extend(committed);
  const std::vector<std::int32_t> next{1048};
  const auto match = lookup.Find(committed, next, Lookup::kSampledMinMatch);
  Require(match.length == 24 && match.start == 49,
          "a real matching answer did not copy");
  Lookup restored;
  restored.Restore(lookup.Save());
  restored.Extend(committed);
  Require(restored.Find(committed, next, Lookup::kSampledMinMatch).length == 24,
          "restoring a snapshot lost the request boundary");
  restored.Clear();
  Require(Lookup::Valid(restored.Save(), 0),
          "cleared request boundary is stale");
}

void CheckNoMatch() {
  const auto committed = Range(1, 100);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {7, 8, 9};
  Require(lookup.Find(committed, tail).length == 0,
          "a context without history of its own tokens matched");
  Require(Lookup{}.Find(committed, tail).length == 0, "an empty index matched");
}

void CheckSampledSources() {
  auto committed = Range(1000, 40);
  const auto boundary = committed.size();
  Lookup sampled;
  Lookup greedy;
  Require(!sampled.Step(boundary) && !greedy.Step(boundary),
          "first step copied");
  // A new answer generates a passage twice. Only greedy lookup may copy it.
  const auto passage = Range(5000, 40);
  committed.insert(committed.end(), passage.begin(), passage.end());
  committed.push_back(9000);
  committed.insert(committed.end(), passage.begin(), passage.begin() + 23);
  const std::vector<std::int32_t> tail{5023};
  sampled.Extend(committed, true);
  greedy.Extend(committed);
  Require(
      sampled.IndexedTokens() == boundary &&
          sampled.Find(committed, tail, Lookup::kSampledMinMatch).length == 0,
      "sampled lookup copied from its own new answer");
  Require(greedy.Find(committed, tail).length == 24,
          "greedy lookup lost repetition within an answer");
  Lookup restored;
  restored.Restore(sampled.Save());
  restored.Extend(committed, true);
  Require(
      restored.IndexedTokens() == boundary &&
          restored.Find(committed, tail, Lookup::kSampledMinMatch).length == 0,
      "restoring a sampled request expanded its copy sources");

  // Original context still supplies copies, bounded by its last token.
  const auto original = Range(1015, 23);
  committed.insert(committed.end(), original.begin(), original.end());
  const std::vector<std::int32_t> original_tail{1038};
  sampled.Extend(committed, true);
  const auto match =
      sampled.Find(committed, original_tail, Lookup::kSampledMinMatch);
  Require(match.length == 24 && match.start == 39 &&
              sampled.IndexedTokens() - match.start == 1,
          "a sampled copy crossed its source boundary");
  // In the next request, the previous answer becomes eligible context.
  sampled.BeginRequest();
  const auto next_boundary = committed.size();
  Require(!sampled.Step(next_boundary), "new request first step copied");
  committed.insert(committed.end(), passage.begin(), passage.begin() + 23);
  sampled.Extend(committed, true);
  Require(
      sampled.IndexedTokens() == next_boundary &&
          sampled.Find(committed, tail, Lookup::kSampledMinMatch).length == 24,
      "a new request could not copy the preceding answer");
}

// Deep search looks past the default candidate cap: a unique passage buried
// under more than kMaxCandidates but fewer than 128 same-key distractors is
// missed by default and found with deep=true, which still honors the minimum
// gate and the first-request boundary.
void CheckDeepCandidates() {
  const auto passage = Range(1000, 24);
  const std::int32_t k0 = passage[21];
  const std::int32_t k1 = passage[22];
  const std::int32_t k2 = passage[23];
  std::vector<std::int32_t> committed = passage;
  constexpr std::size_t kDistractors = 32;
  static_assert(kDistractors > Lookup::kMaxCandidates && kDistractors < 128);
  for (std::size_t i = 0; i < kDistractors; ++i) {
    committed.push_back(static_cast<std::int32_t>(9000 + i));
    committed.push_back(k0);
    committed.push_back(k1);
    committed.push_back(k2);
  }
  // Query with the full passage as the context suffix.
  committed.insert(committed.end(), passage.begin(), passage.begin() + 21);
  const std::vector<std::int32_t> tail = {k0, k1, k2};
  Lookup lookup;
  lookup.Extend(committed);
  Require(lookup.Find(committed, tail).length == 0,
          "default search should miss a passage buried under 32 distractors");
  const auto deep = lookup.Find(committed, tail, Lookup::kMinMatch, true);
  Require(deep.length == passage.size() && deep.start == passage.size(),
          "deep search did not find the original exact start and length");
  Require(lookup.Find(committed, tail, deep.length + 1, true).length == 0,
          "deep search ignored the minimum gate");
  Lookup bounded;
  bounded.Extend(committed);
  bounded.BeginRequest();
  Require(!bounded.Step(committed.size()), "setup: first step copied");
  Require(bounded.Find(committed, tail, Lookup::kMinMatch, true).length == 0,
          "deep search leaked across the first-request boundary");
}

void CheckRepeatPeriod() {
  for (std::size_t period = 2; period <= 9; ++period) {
    const Lookup::Match match{65 - period, 20};
    Require(Lookup::RepeatPeriod(match, 64, 64, 1, true) ==
                (period <= 8 ? period : 0),
            "period boundary");
    Require(!Lookup::RepeatPeriod(match, 64, 64, 1, false), "sampled");
    Require(!Lookup::RepeatPeriod(match, 64, 64, 2, true), "neural tail");
    Require(!Lookup::RepeatPeriod(match, 63, 64, 1, true), "stale index");
    Require(
        !Lookup::RepeatPeriod({match.start, 2 * period - 1}, 64, 64, 1, true),
        "short evidence");
  }
  Require(!Lookup::RepeatPeriod({64, 20}, 64, 64, 1, true), "no source");
  Require(!Lookup::RepeatPeriod({3, 20}, 4, 4, 1, true), "invalid match");
}

// A file shown with line numbers is copied without them: across line ends, up
// to its last token, and again after an edited line.
void CheckNumberedFiles() {
  using superroc::speculative::NumberedFiles;
  const auto one = [](std::string_view text, std::string_view want,
                      const char* what) {
    const auto files = NumberedFiles(text);
    Require(files.size() == 1 && files[0] == want, what);
  };
  one("read:\n     9\tdef f():\n    10\t\n    11\t    return 1\ndone\n",
      "def f():\n\n    return 1\n", "numbers and a tab");
  one("     1\xE2\x86\x92"
      "a\n     2\xE2\x86\x92  b\n     3\xE2\x86\x92"
      "c",
      "a\n  b\nc", "numbers and an arrow, no newline at the end");
  one("1: a\n2:\n3:   b\n", "a\n\n  b\n", "a colon and a space");
  one("1:a\n2: b\n3:c\n", "a\n b\nc\n", "a colon alone keeps the space");
  one(" 98 | a\n 99 | b\n100 |   c\n", "a\nb\n  c\n", "a bar");
  one("1\ta\r\n2\t\r\n3\tb\r\n", "a\r\n\r\nb\r\n", "carriage returns stay");
  Require(NumberedFiles("1\ta\n2\tb\n").empty(), "two lines are no file");
  Require(NumberedFiles("1\ta\n3\tb\n4\tc\n").empty(), "a gap ends a file");
  Require(NumberedFiles("1. a\n2. b\n3. c\n").empty(), "a list is no file");
  Require(NumberedFiles("12345678\ta\n12345679\tb\n12345680\tc\n").empty(),
          "long numbers are data");
  const auto two = NumberedFiles("1\ta\n2\tb\n3\tc\n1\td\n2\te\n3\tf\n");
  Require(two.size() == 2 && two[0] == "a\nb\nc\n" && two[1] == "d\ne\nf\n",
          "numbers that start again start another file");

  // One token per byte, so positions are easy to read.
  int decoded = 0;
  const auto source = [&decoded] {
    return std::make_unique<superroc::speculative::NumberedSource>(
        [&decoded](std::span<const std::int32_t> tokens) {
          ++decoded;
          return std::string(tokens.begin(), tokens.end());
        },
        [](std::string_view text) {
          return std::vector<std::int32_t>(text.begin(), text.end());
        });
  };
  const auto bytes = [](std::string_view text) {
    return std::vector<std::int32_t>(text.begin(), text.end());
  };
  const std::string file =
      "int first();\nint second();\nint third(long value);\nint fourth();\n";
  const std::string shown =
      "file:\n 1\tint first();\n 2\tint second();\n 3\tint third(long "
      "value);\n 4\tint fourth();\nrewrite it\n";
  auto committed = bytes(shown);
  Lookup lookup;
  lookup.UseNumberedSource(source());
  Require(!lookup.Step(committed.size()), "a first step copies nothing");
  const auto say = [&](std::string_view text) {
    const auto more = bytes(text);
    committed.insert(committed.end(), more.begin(), more.end());
    lookup.Extend(committed);
  };
  const auto copied = [&](Lookup::Match match, std::size_t limit) {
    std::string out;
    for (std::size_t i = 0; i < lookup.Available(match.start, limit); ++i)
      out.push_back(
          static_cast<char>(lookup.Token(committed, match.start + i)));
    return out;
  };
  say("int first();");
  auto match = lookup.Find(committed, {});
  Require(match.length == 12 && copied(match, 200) == file.substr(12),
          "the copy goes on over the line numbers to the end of the file");
  Require(copied(match, 5) == "\nint ", "and stops at the limit");
  lookup.Observe(match.start, 20, 20);
  say(file.substr(12, 20) + "int 3rd(");
  Require(lookup.Find(committed, {}).length == 0, "an edit ends the copy");
  say("long ");
  match = lookup.Find(committed, {});
  Require(match.length >= Lookup::kResumeMinMatch &&
              copied(match, 200) == "value);\nint fourth();\n",
          "and the copy goes on right after it");
  lookup.Observe(match.start, 8, 8);
  const auto state = lookup.Save();
  Require(Lookup::Valid(state, committed.size()), "its state can be saved");

  // The same history restored into another session proposes the same.
  Lookup restored;
  restored.UseNumberedSource(source());
  restored.Restore(state);
  restored.Extend(committed);
  const auto again = restored.Find(committed, {});
  match = lookup.Find(committed, {});
  Require(again.start == match.start && again.length == match.length,
          "a restored session copies as the original would");

  // The next request reads only what was added; another history starts over.
  // One read is the prompt part, one is the reply part for escaped ends.
  const int before = decoded;
  lookup.BeginRequest();
  Require(!lookup.Step(committed.size()), "a new request");
  say("int second();");
  Require(decoded == before + 2, "added tokens are read once");
  say("\n");
  Require(decoded == before + 3, "and not again in the same request");
  Require(!copied(lookup.Find(committed, {}), 9).empty(),
          "files of earlier requests stay sources");
  lookup.Clear();
  committed = bytes("nothing numbered here\n");
  Require(!lookup.Step(committed.size()), "another conversation");
  say("int first();\nint second();");
  Require(lookup.Find(committed, {}).length == 0,
          "files of another conversation are no source");

  // An answer that repeats the listing with its numbers copies the listing.
  Lookup listing;
  listing.UseNumberedSource(source());
  committed = bytes(shown);
  Require(!listing.Step(committed.size()), "a listing");
  const auto numbered = bytes(" 1\tint first();");
  committed.insert(committed.end(), numbered.begin(), numbered.end());
  listing.Extend(committed);
  match = listing.Find(committed, {});
  Require(match.start < Lookup::kNumberedBase &&
              listing.Token(committed, match.start + 2) == '2',
          "the longer match with the numbers wins");

  // Starting over keeps the tokens of files it already read, and a file cut at
  // the end of one prompt is whole in the next.
  {
    int encoded = 0;
    superroc::speculative::NumberedSource kept(
        [](std::span<const std::int32_t> tokens) {
          return std::string(tokens.begin(), tokens.end());
        },
        [&encoded](std::string_view text) {
          ++encoded;
          return std::vector<std::int32_t>(text.begin(), text.end());
        });
    const auto text_of = [&kept] {
      std::string out;
      for (const auto token : kept.Tokens())
        out += token < 0 ? '|' : static_cast<char>(token);
      return out;
    };
    Require(kept.Update(bytes("1\ta\n2\tb\n3\tc\nask\n")) && encoded == 1,
            "one file is tokenized once");
    Require(!kept.Update(bytes("1\ta\n2\tb\n3\tc\nother\n")) && encoded == 1 &&
                text_of() == "a\nb\nc\n|",
            "a known file is not tokenized again");
    Require(!kept.Update(bytes("x\n1\ta\n2\tb\n")) && text_of().empty(),
            "two lines are not a file yet");
    Require(!kept.Update(bytes("x\n1\ta\n2\tb\n3\tc\n")) &&
                text_of() == "a\nb\nc\n|",
            "a file cut between two prompts is read whole");
    Require(!kept.Update(bytes("x\n1\ta\n2\tb\n3\tc\n4\td")) &&
                text_of() == "a\nb\nc\nd|",
            "a line cut between two prompts is read whole");
  }

  // The file was read with numbers and then written anew without them. A copy
  // of the new version goes on when both match equally long.
  {
    std::string same;
    for (char c = 'a'; c <= 'z'; ++c)
      same += std::string(6, c) + " is a word\n";
    std::string listing;
    int number = 0;
    std::istringstream lines("old head\n" + same);
    for (std::string line; std::getline(lines, line);)
      listing += std::to_string(++number) + "\t" + line + "\n";
    const std::string prompt =
        listing + "\nwritten:\nnew head\n" + same + "new end\nagain\n";
    std::string reply = "new head\n" + same.substr(0, 40);
    auto committed = bytes(prompt + reply);
    Lookup rewrite;
    rewrite.UseNumberedSource(source());
    (void)rewrite.Step(prompt.size());
    rewrite.Extend(committed);
    auto match = rewrite.Find(committed, {});
    const auto written = prompt.find("new head");
    Require(match.start == written + reply.size(),
            "the longer match is the version without numbers");
    rewrite.Observe(match.start, 51, 51);
    for (int i = 0; i < 51; ++i)
      committed.push_back(prompt[written + reply.size() + i]);
    rewrite.Extend(committed);
    match = rewrite.Find(committed, {});
    Require(match.start == written + reply.size() + 51,
            "at a tie the running copy goes on");
  }
}

// The prompt as inside a JSON string: each rule once.
void CheckJsonEscaped() {
  using superroc::speculative::JsonEscaped;
  Require(JsonEscaped("\\") == "\\\\", "a backslash gains one");
  Require(JsonEscaped("\"") == "\\\"", "a quote gains a backslash");
  Require(JsonEscaped("\n") == "\\n", "a newline becomes n");
  Require(JsonEscaped("\r") == "\\r", "a return becomes r");
  Require(JsonEscaped("\t") == "\\t", "a tab becomes t");
  Require(JsonEscaped(std::string("\x00", 1)) == "\\u0000",
          "a nul becomes an escape");
  Require(JsonEscaped(std::string("\x01", 1)) == "\\u0001",
          "a control byte becomes an escape");
  Require(JsonEscaped(std::string("\x07", 1)) == "\\u0007",
          "a bell becomes an escape");
  Require(JsonEscaped(std::string("\x1b", 1)) == "\\u001b",
          "an escape byte is lower case hex");
  Require(JsonEscaped(std::string("\x1f", 1)) == "\\u001f",
          "a unit separator becomes an escape");
  Require(JsonEscaped("aZ09 _-") == "aZ09 _-", "plain bytes stay");
  Require(JsonEscaped(std::string("\x7f", 1)) == std::string("\x7f", 1),
          "a delete stays");
  Require(JsonEscaped(std::string("\x80\xff", 2)) == std::string("\x80\xff", 2),
          "high bytes stay");
}

// AddEscaped holds the prompt again; a second call does nothing, and an
// Update after it starts over with only the numbered files.
void CheckEscapedSource() {
  using superroc::speculative::NumberedSource;
  auto source = [] {
    return NumberedSource(
        [](std::span<const std::int32_t> tokens) {
          return std::string(tokens.begin(), tokens.end());
        },
        [](std::string_view text) {
          return std::vector<std::int32_t>(text.begin(), text.end());
        });
  };
  const auto bytes = [](std::string_view text) {
    return std::vector<std::int32_t>(text.begin(), text.end());
  };
  NumberedSource kept = source();
  Require(kept.Update(bytes("1\ta\n2\tb\n3\tc\nask\n")),
          "setup: one file read");
  const std::size_t plain = kept.Tokens().size();
  Require(plain == 7, "setup: three lines and an end");
  kept.AddEscaped();
  const std::size_t once = kept.Tokens().size();
  Require(once > plain, "an escaped copy was added");
  kept.AddEscaped();
  Require(kept.Tokens().size() == once, "a second AddEscaped does nothing");
  Require(!kept.Update(bytes("1\ta\n2\tb\n3\tc\nask\nmore\n")),
          "an Update after AddEscaped starts over");
  Require(kept.Tokens().size() == plain, "only the numbered files stay");
  std::string out;
  for (const auto token : kept.Tokens())
    out += token < 0 ? '|' : static_cast<char>(token);
  Require(out == "a\nb\nc\n|", "the known file was not read again");
}

// Twelve lines, plain or numbered, written escaped: nothing before the third
// escaped end, then the copy goes on with exactly the escaped text.
void CheckEscapedPlain() {
  using superroc::speculative::NumberedSource;
  const auto bytes = [](std::string_view text) {
    return std::vector<std::int32_t>(text.begin(), text.end());
  };
  const auto make = [] {
    return std::make_unique<NumberedSource>(
        [](std::span<const std::int32_t> tokens) {
          return std::string(tokens.begin(), tokens.end());
        },
        [](std::string_view text) {
          return std::vector<std::int32_t>(text.begin(), text.end());
        });
  };
  std::string prompt;
  std::vector<std::string> lines;
  for (int i = 0; i < 12; ++i) {
    std::string line = "v";
    line += static_cast<char>('0' + i / 10);
    line += static_cast<char>('0' + i % 10);
    line += " = ";
    line += static_cast<char>('0' + i % 10);
    line += ";\n";
    lines.push_back(line);
    prompt += line;
  }
  const std::string escaped = superroc::speculative::JsonEscaped(prompt);
  const auto continued = [](Lookup& lookup,
                            const std::vector<std::int32_t>& committed,
                            Lookup::Match match, std::size_t limit) {
    std::string out;
    for (std::size_t i = 0; i < lookup.Available(match.start, limit); ++i)
      out.push_back(
          static_cast<char>(lookup.Token(committed, match.start + i)));
    return out;
  };
  // Plain prompt: no numbered files, only the escaped prompt can match.
  {
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(prompt);
    Require(!lookup.Step(committed.size()), "setup: a first step copies none");
    lookup.Extend(committed);
    std::string reply;
    for (int i = 0; i < 2; ++i) {
      const std::string part = superroc::speculative::JsonEscaped(lines[i]);
      reply += part;
      const auto more = bytes(part);
      committed.insert(committed.end(), more.begin(), more.end());
      lookup.Extend(committed);
      Require(lookup.Find(committed, {}).length == 0,
              "no escaped copy before the third end");
    }
    const std::string part = superroc::speculative::JsonEscaped(lines[2]);
    reply += part;
    const auto more = bytes(part);
    committed.insert(committed.end(), more.begin(), more.end());
    lookup.Extend(committed);
    const auto match = lookup.Find(committed, {});
    Require(match.start >= Lookup::kNumberedBase, "the copy is escaped");
    Require(match.length == reply.size(), "the reply length matched");
    Require(continued(lookup, committed, match, 200) ==
                escaped.substr(reply.size()),
            "the copy goes on with the escaped text");
  }
  // Numbered prompt: the reply writes the file without numbers, escaped.
  {
    std::string numbered;
    for (int i = 0; i < 12; ++i)
      numbered += std::to_string(i + 1) + "\t" + lines[i];
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(numbered);
    Require(!lookup.Step(committed.size()), "setup: a numbered first step");
    lookup.Extend(committed);
    std::string reply;
    for (int i = 0; i < 2; ++i) {
      const std::string part = superroc::speculative::JsonEscaped(lines[i]);
      reply += part;
      const auto more = bytes(part);
      committed.insert(committed.end(), more.begin(), more.end());
      lookup.Extend(committed);
      Require(lookup.Find(committed, {}).length == 0,
              "no numbered escaped copy before the third end");
    }
    const std::string part = superroc::speculative::JsonEscaped(lines[2]);
    reply += part;
    const auto more = bytes(part);
    committed.insert(committed.end(), more.begin(), more.end());
    lookup.Extend(committed);
    const auto match = lookup.Find(committed, {}, Lookup::kMinMatch, true);
    Require(match.start >= Lookup::kNumberedBase, "the numbered copy is out");
    Require(match.length == reply.size(), "the numbered reply matched");
    Require(continued(lookup, committed, match, 200) ==
                escaped.substr(reply.size()),
            "the numbered copy goes on escaped");
  }
}

// Raw newlines reset the count, a doubled backslash counts as none, a pair
// split over two calls counts, and SUPERROC_LOOKUP_ESCAPED=0 keeps it off.
void CheckEscapedReplies() {
  using superroc::speculative::NumberedSource;
  const auto bytes = [](std::string_view text) {
    return std::vector<std::int32_t>(text.begin(), text.end());
  };
  const auto make = [] {
    return std::make_unique<NumberedSource>(
        [](std::span<const std::int32_t> tokens) {
          return std::string(tokens.begin(), tokens.end());
        },
        [](std::string_view text) {
          return std::vector<std::int32_t>(text.begin(), text.end());
        });
  };
  std::string prompt;
  for (int i = 0; i < 12; ++i)
    prompt += std::string("v") + static_cast<char>('0' + i / 10) +
              static_cast<char>('0' + i % 10) + " = " +
              static_cast<char>('0' + i % 10) + ";\n";
  const auto push = [&](Lookup& lookup, std::vector<std::int32_t>& committed,
                        std::string_view part) {
    const auto more = bytes(part);
    committed.insert(committed.end(), more.begin(), more.end());
    lookup.Extend(committed);
  };
  // Raw lines hold \n inside strings but end raw: never three in a row.
  {
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(prompt);
    Require(!lookup.Step(committed.size()), "setup: a raw first step");
    lookup.Extend(committed);
    push(lookup, committed, "q00 = \"a\\n\";\n");
    push(lookup, committed, "q11 = \"b\\n\";\n");
    push(lookup, committed, "q22 = \"c\\n\";\n");
    Require(lookup.Find(committed, {}).length == 0,
            "raw newlines never start the escaped copy");
    push(lookup, committed, "v00 = 0;\\n");
    push(lookup, committed, "v01 = 1;\\n");
    Require(lookup.Find(committed, {}).length == 0,
            "raw lines left no count behind");
    push(lookup, committed, "v02 = 2;\\n");
    const auto match = lookup.Find(committed, {});
    Require(match.start >= Lookup::kNumberedBase && match.length >= 12,
            "two escaped ends after raw lines need one more");
  }
  // A doubled backslash before n is no line end.
  {
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(prompt);
    Require(!lookup.Step(committed.size()), "setup: a doubled first step");
    lookup.Extend(committed);
    push(lookup, committed, "aa\\\\nbb\\\\ncc\\\\n");
    Require(lookup.Find(committed, {}).length == 0,
            "a doubled backslash counts as no end");
  }
  // A backslash at the end of one call and n at the next counts as one end.
  {
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(prompt);
    Require(!lookup.Step(committed.size()), "setup: a split first step");
    lookup.Extend(committed);
    push(lookup, committed, "v00 = 0;\\n");
    push(lookup, committed, "v01 = 1;\\n");
    push(lookup, committed, "v02 = 2;\\");
    Require(lookup.Find(committed, {}).length == 0,
            "a split pair is not yet an end");
    push(lookup, committed, "n");
    const auto match = lookup.Find(committed, {});
    Require(match.start >= Lookup::kNumberedBase,
            "a split pair counts as an end");
  }
  // SUPERROC_LOOKUP_ESCAPED=0 keeps the escaped copy off.
  {
    Require(superroc::speculative::CopiesEscapedText(),
            "setup: escaped copies are on");
    setenv("SUPERROC_LOOKUP_ESCAPED", "0", 1);
    Require(!superroc::speculative::CopiesEscapedText(),
            "the switch turns escaped copies off");
    Lookup lookup;
    lookup.UseNumberedSource(make());
    auto committed = bytes(prompt);
    Require(!lookup.Step(committed.size()), "setup: a switched first step");
    lookup.Extend(committed);
    push(lookup, committed, "v00 = 0;\\n");
    push(lookup, committed, "v01 = 1;\\n");
    push(lookup, committed, "v02 = 2;\\n");
    Require(lookup.Find(committed, {}).length == 0,
            "SUPERROC_LOOKUP_ESCAPED=0 keeps it off");
    unsetenv("SUPERROC_LOOKUP_ESCAPED");
    Require(superroc::speculative::CopiesEscapedText(),
            "unsetting turns escaped copies on");
  }
}

// A file of forty parts that differ in one token, and a reply that repeats the
// first one. Newer places match for a while and are more than the search looks
// at, but the copy that runs stays in its own part. A token of the target's own
// ends that.
void CheckRunningCopyStays() {
  constexpr std::size_t kParts = 40;
  constexpr std::size_t kPart = 100;  // the token that differs stands at 30
  std::vector<std::int32_t> committed;
  for (std::size_t part = 0; part < kParts; ++part) {
    const auto text = Range(1000, kPart);
    committed.insert(committed.end(), text.begin(), text.end());
    committed[part * kPart + 30] = 5000 + static_cast<std::int32_t>(part);
  }
  const auto reply = [&](std::size_t tokens) {
    auto text = committed;
    text.insert(text.end(), committed.begin(),
                committed.begin() + static_cast<std::ptrdiff_t>(tokens));
    return text;
  };
  for (const std::size_t copied : {40, 64, 99}) {
    // Seven tokens were copied, the target wrote the next one: `copied` stand.
    Lookup lookup;
    lookup.Observe(copied - 8, 7, 7);
    const auto text = reply(copied);
    lookup.Extend(text);
    const auto match = lookup.Find(text, {});
    Require(match.start == copied && lookup.Continues(match.start),
            "a running copy left its place");
    Require(match.length == std::min(copied, Lookup::kMaxMatch),
            "the match of a running copy has another length");
  }
  // The target wrote part seven's token: the copy goes on there.
  Lookup lookup;
  lookup.Observe(23, 7, 7);
  auto text = reply(31);
  text.back() = 5007;
  lookup.Extend(text);
  Require(lookup.Find(text, {}).start == 7 * kPart + 31,
          "a copy went on although the target left its text");
}

int main() {
  try {
    CheckRepeatPeriod();
    CheckCopy();
    CheckLongestWins();
    CheckIncremental();
    CheckRewrite();
    CheckProposalInsideCommitted();
    CheckResume();
    CheckRunningCopyStays();
    CheckFirstStep();
    CheckRequestBoundary();
    CheckSampledSources();
    CheckNoMatch();
    CheckDeepCandidates();
    CheckNumberedFiles();
    CheckJsonEscaped();
    CheckEscapedSource();
    CheckEscapedPlain();
    CheckEscapedReplies();
  } catch (const std::exception& e) {
    std::cerr << "prompt_lookup_test: " << e.what() << "\n";
    return 1;
  }
  std::cout << "prompt_lookup_test: ok\n";
  return 0;
}
