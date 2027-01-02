#include <atomic>
#include <future>
#include <iostream>

#include "src/models/minicpmo/voice.hpp"

namespace mo = superroc::models::minicpmo;
namespace sp = mo::speech;

void Check(bool ok) {
  if (!ok)
    throw std::runtime_error("Unexpected voice sequence.");
}

struct Talker {
  unsigned next = 0;
  std::vector<sp::Id> produced;
  bool drawing = false;
  unsigned batch = 25;
  std::vector<unsigned> counts;
  std::vector<bool> finals;
  void Start(std::span<const float> v, unsigned seed) {
    Check(v.empty() && seed == 42);
  }
  void Push(std::span<const sp::Id> ids, std::span<const float> rows) {
    Check(rows.size() == sp::kHidden * ids.size());
    for (unsigned i = 0; i < ids.size(); ++i) {
      Check(ids[i] == int(next) && rows[i * sp::kHidden] == next);
      ++next;
    }
    counts.push_back(ids.size());
  }
  void Next(sp::Generation g, sp::Trace* trace, std::span<const sp::Id> forced,
            const std::function<bool(sp::Id)>& sink) {
    Check(!trace && forced.empty());
    Check(g.mode == sp::Mode::kSimplex && !g.greedy && !g.draws);
    finals.push_back(g.final);
    Check(finals.size() == counts.size());
    drawing = true;
    for (unsigned i = 0; i < (g.final ? 30 : batch); ++i) {
      const auto code = static_cast<sp::Id>(produced.size());
      produced.push_back(code);
      if (!sink(code))
        break;
    }
    drawing = false;
  }
};

struct Renderer {
  std::vector<sp::Piece> pieces;
  void RenderInto(const sp::Piece& piece, std::vector<float>& pcm) {
    pieces.push_back(piece);
    pcm.assign(1, float(piece.codes.front()));
  }
};

void Run(unsigned tokens, bool cancel, unsigned batch = 25) {
  Talker talk;
  talk.batch = batch;
  mo::VoiceTiming timing;
  Renderer sound;
  std::vector<float> samples;
  bool stop = false;
  mo::VoiceSequence session(
      talk, sound, 42,
      [&](std::span<const float> pcm) {
        if (!sound.pieces.back().last) {
          Check(talk.drawing);
          Check(talk.produced.size() == 18 + 15 * samples.size());
        }
        samples.push_back(pcm.front());
      },
      [&] { return stop; }, &timing);
  for (unsigned i = 0; i < tokens; ++i) {
    session.Push(i, std::vector<float>(sp::kHidden, float(i)));
    Check(talk.counts.size() == (i + 1 + 5) / 10);
  }
  stop = cancel;
  session.Finish();
  session.Finish();
  const unsigned groups = (tokens + 5) / 10;
  const bool flush = !cancel && tokens != 0;
  Check(talk.counts.size() == groups + unsigned(flush));
  for (unsigned i = 0; i < groups; ++i)
    Check(talk.counts[i] == (i ? 10 : 5) && !talk.finals[i]);
  if (flush)
    Check(talk.finals.back() &&
          talk.counts.back() == (groups ? (tokens - 5) % 10 : tokens));

  // Feed the same complete code history in one push as a reference.
  Check(talk.produced.size() == groups * batch + (flush ? 30 : 0));
  sp::CodeStream reference(15);
  auto pieces = reference.Push(talk.produced, false);
  if (flush)
    for (auto& tail : reference.Push({}, true))
      pieces.push_back(std::move(tail));
  Check(timing.codes == talk.produced.size());
  Check((timing.first_codes >= 0) == !talk.produced.empty());
  Check((timing.first_sound >= 0) == !samples.empty());
  Check(timing.samples == samples.size());
  Check(samples.size() == sound.pieces.size() &&
        pieces.size() == samples.size());
  for (unsigned i = 0; i < pieces.size(); ++i) {
    Check(pieces[i].codes == sound.pieces[i].codes);
    Check(pieces[i].last == sound.pieces[i].last);
    Check(samples[i] == pieces[i].codes.front());
  }
}

void CancelDuringDraw() {
  Talker talk;
  Renderer sound;
  bool stop = false;
  mo::VoiceSequence session(
      talk, sound, 42, [&](std::span<const float>) { stop = true; },
      [&] { return stop; });
  for (unsigned i = 0; i < 5; ++i)
    session.Push(i, std::vector<float>(sp::kHidden, float(i)));
  session.Finish();
  Check(sound.pieces.size() == 1 && !sound.pieces.front().last);
  Check(talk.produced.size() == 18);
}

void WarmupOrder() {
  mo::VoiceWarmup early;
  early.BeforeRequest();
  bool warmed = false;
  early.IfIdle([&] { warmed = true; });
  Check(!warmed);

  mo::VoiceWarmup gate;
  std::promise<void> warming, release, requesting;
  std::atomic<bool> active = false;
  auto loading = std::async(std::launch::async, [&] {
    std::vector<std::string> order{"load"};
    gate.IfIdle([&] {
      active = true;
      warming.set_value();
      release.get_future().wait();
      order.push_back("warm");
      active = false;
    });
    return order;
  });
  warming.get_future().wait();
  auto request = std::async(std::launch::async, [&] {
    requesting.set_value();
    gate.BeforeRequest();
    Check(!active);
    auto order = loading.get();
    order.push_back("adopt");
    return order;
  });
  requesting.get_future().wait();
  const auto blocked = request.wait_for(std::chrono::milliseconds(20));
  release.set_value();
  Check(blocked == std::future_status::timeout);
  Check(request.get() == std::vector<std::string>{"load", "warm", "adopt"});
}

int main() try {
  WarmupOrder();
  for (unsigned n : {0, 1, 4, 5, 6, 9, 10, 11, 14, 15, 16, 20, 24, 25})
    Run(n, false);
  Run(11, true);
  Run(25, false, 9);
  Run(15, false, 18);
  CancelDuringDraw();
  std::cout << "Voice sequence passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
