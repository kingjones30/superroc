#include <array>
#include <iostream>
#include <utility>

#include "src/models/minicpmo/speech/arithmetic.hpp"
#include "src/models/minicpmo/speech/sampling.hpp"

namespace {
using namespace superroc::models::minicpmo::speech;

void Check(bool ok, const char* operation) {
  if (!ok)
    throw std::runtime_error(operation);
}

template<class F>
void Reject(F f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("Invalid speech input accepted.");
}

void Layout() {
  Check(Prompt({}, true) == std::vector<Id>({248101, 248100}), "empty prompt");
  const std::array<Id, 2> bounds{0, kTextCount - 1};
  Check(Prompt(bounds, false) == std::vector<Id>({0, bounds.back(), kAudioBos}),
        "continuing markers");
  Check(Prompt(bounds, true) ==
            std::vector<Id>({0, bounds.back(), kTextEos, kAudioBos}),
        "terminal markers");
  Reject([] { Prompt(std::array<Id, 1>{kTextCount}, true); });
  Reject([] { Prompt(std::array<Id, 1>{-1}, true); });
  std::vector<Id> full(kCapacity - 1);
  Check(Prompt(full, false).size() == kCapacity, "cache boundary");
  Reject([&] { Prompt(full, true); });
  Check(Budget({}, 0) == 2048 && Budget({Mode::kDuplex}, 0) == 26 &&
            Budget({Mode::kSimplex}, 0) == 75 &&
            Budget({Mode::kSimplex}, 10) == 300 &&
            Budget({Mode::kSimplex}, 25) == 500,
        "draw budget");
}

void Sampling() {
  std::vector<float> x(kEos + 1);
  auto p = Scores(x, {}, Mode::kReply, false);
  Check(std::all_of(p.begin(), p.end(),
                    [&](float v) { return v == 1.F / x.size(); }),
        "unwarped first draw");
  std::array<Id, 2> prior{0, 0};
  x[0] = 0.8F;
  x[1] = -0.8F;
  p = Scores(x, prior, Mode::kDuplex, true);
  Check(p.back() == 0 &&
            std::abs(std::log(p[0] / p[2]) - 1.F / (1.05F * 1.05F)) < 1e-6F,
        "positive repetition and mask");
  std::vector<Id> history(16, 1);
  history.insert(history.begin(), 0);
  p = Scores(x, history, Mode::kDuplex, false);
  Check(std::abs(std::log(p[1] / p[2]) + std::pow(1.05F, 16.F)) < 1e-6F &&
            std::abs(std::log(p[0] / p[2]) - 1.F) < 1e-6F,
        "repetition window");
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = -float(i) / kEos;
  p = Scores(x, prior, Mode::kReply, false);
  auto kept = [&] {
    return std::count_if(p.begin(), p.end(), [](float v) { return v > 0; });
  };
  Check(kept() == 25, "top p before top k");
  x[0] = 25;
  p = Scores(x, prior, Mode::kReply, false);
  Check(kept() == 3, "minimum support");
  x[0] = std::numeric_limits<float>::infinity();
  Reject([&] { Scores(x, {}, Mode::kReply, false); });
}

void Pieces() {
  std::vector<Id> sequence(25 + 25 + 3);
  std::iota(sequence.begin(), sequence.end(), 0);
  CodeStream stream;
  auto ids = std::span<const Id>(sequence);
  Check(stream.Push(ids.first(25), false).empty(), "wait for lookahead");
  auto out = stream.Push(ids.subspan(25), false);
  Check(out.size() == 2 && !out.front().last && !out.back().last,
        "piece count");
  for (std::size_t i = 0; i < out.size(); ++i)
    Check(out[i].codes.size() == 25 + 3 &&
              std::equal(out[i].codes.begin(), out[i].codes.end(),
                         ids.begin() + i * 25),
          "piece overlap");
  auto tail = stream.Push({}, true);
  Check(tail.size() == 1 && tail[0].last &&
            tail[0].codes == std::vector<Id>(ids.end() - 3, ids.end()),
        "flush");
  Reject([&] { stream.Push({}, true); });
  Check(CodeStream().Push({}, true).empty(), "empty flush");
  Check(CodeStream().Push(ids, true).front().codes == sequence,
        "final yield intact");
  Reject([] { CodeStream().Push(std::array<Id, 1>{kEos}, true); });
  Reject([] { CodeStream().Push(std::array<Id, 1>{-1}, false); });
}

void Duplex() {
  DuplexTurn short_turn(3);
  auto padded = short_turn.Split({}, true, false);
  Check(padded.size() == 1 && padded.front().last &&
            padded.front().codes == std::vector<Id>(8, 4218),
        "short-turn silence");
  DuplexTurn turn(3);
  std::vector<Id> ids(25);
  std::iota(ids.begin(), ids.end(), 0);
  auto first = turn.Split(ids, false, false);
  Check(first.size() == 1 && first[0].codes.size() == 25 + 3 &&
            std::equal(ids.begin(), ids.end(), first[0].codes.begin() + 3),
        "duplex prefix");
  auto part = std::span<const Id>(ids).first(7);
  auto early = turn.Split(part, false, false, part.last(1));
  Check(early.size() == 1 && early[0].codes.size() == 10, "duplex early flush");
  auto rest = turn.Split({}, true, false);
  Check(rest.size() == 1 && rest[0].last && rest[0].codes.size() == 3,
        "duplex lookahead");
  Reject([&] { turn.Split({}, true, false); });
  std::array<std::uint8_t, 4> endpoints{0, 128, 255, 127};
  auto pcm = DuplexTurn::Pcm(endpoints, true);
  Check(pcm.size() == 2 && pcm[0] == -1.F && pcm[1] == 32767.F / 32768.F,
        "signed little-endian PCM");
  auto piece = DuplexTurn::Pcm(endpoints, false);
  Check(piece.size() == 24000 && piece.front() == 0 &&
            std::equal(pcm.begin(), pcm.end(), piece.end() - pcm.size()),
        "left pad");
  Reject([] { DuplexTurn::Pcm(std::array<std::uint8_t, 1>{}, true); });
}

// Independent float32 reference in input-major accumulation order.
std::vector<float> Reference(std::span<const float> x, std::span<const float> w,
                             std::span<const float> bias, std::size_t width) {
  auto out = w.size() / width;
  std::vector<float> y(x.size() / width * out);
  for (std::size_t k = 0; k < x.size(); ++k)
    for (std::size_t j = 0; j < out; ++j)
      y[(k / width) * out + j] += x[k] * w[j * width + k % width];
  if (!bias.empty())
    for (std::size_t i = 0; i < y.size(); ++i)
      y[i] += bias[i % out];
  return y;
}

void Projections() {
  // Basis rows select the first and last column for every linear shape.
  for (auto [in, out] :
       std::initializer_list<std::pair<unsigned, unsigned>>{{192, 80},
                                                            {512, 80},
                                                            {320, 512},
                                                            {9, 1},
                                                            {512, 1},
                                                            {512, 512},
                                                            {512, 2048},
                                                            {2048, 512},
                                                            {256, 512},
                                                            {512, 4608},
                                                            {512, 1024}}) {
    std::vector<float> x(2 * in), w(in * out), bias(out);
    x.front() = x.back() = 1;
    std::iota(w.begin(), w.end(), 0.F);
    std::iota(bias.begin(), bias.end(), 0.F);
    Check(detail::Affine(x, w, bias, in, out) == Reference(x, w, bias, in),
          "affine");
    Check(detail::Affine(x, w, {}, in, out) == Reference(x, w, {}, in),
          "linear");
    Reject([&] { detail::Affine(x, w, bias, in, out + 1); });
  }
  std::vector<float> table(kEos * 512);
  std::iota(table.begin(), table.end(), 0.F);
  std::array<Id, 2> ids{kEos - 1, 0};
  auto rows = detail::Gather(table, ids);
  for (std::size_t i = 0; i < rows.size(); ++i)
    Check(rows[i] == table.at(ids[i / 512] * 512 + i % 512), "code embedding");
  Check(detail::Family("estimator.blocks.15.mlp.fc1.weight") ==
            "estimator.blocks.N.mlp.fcN.weight",
        "tensor family");
}

}  // namespace

int main() {
  try {
    Layout();
    Sampling();
    Pieces();
    Duplex();
    Projections();
    std::cout << "Speech layout, sampling, overlap and projections passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
