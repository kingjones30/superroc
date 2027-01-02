#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "reference.hpp"
#include "src/models/minicpmo/speech/sampling.hpp"

namespace {
namespace speech = superroc::models::minicpmo::speech;
using speech::Id;
using Path = std::filesystem::path;

using reference::Compare;
using reference::Read;

bool Run(const Path& file, const Path& dir) {
  speech::Talker talker(file);
  auto ids = Read<Id>(dir / "ids.npy");
  auto hidden = Read<float>(dir / "hidden.npy");
  bool ok = true;
  for (bool greedy : {true, false}) {
    std::string mode = greedy ? "greedy" : "sample";
    auto codes = Read<Id>(dir / (mode + "_codes.npy"));
    auto scores = Read<float>(dir / (mode + "_scores.npy"));
    auto steps = scores.size() / (speech::kEos + 1);
    if (steps == 0 || steps > 20 || codes.size() + 1 < steps)
      throw std::runtime_error("Invalid reference draw count.");
    talker.Start();
    talker.Push(ids, hidden);
    speech::Trace trace;
    speech::Generation g;
    g.greedy = greedy;
    g.draws = steps;
    std::vector<Id> forced;
    // Both modes follow the reference's own codes: after the first tie that
    // rounding decides the other way, free replies would differ for good.
    forced = codes;
    forced.resize(steps, speech::kEos);
    (void)talker.Next(g, &trace, forced);
    if (greedy) {
      ok &= Compare(dir, "input", trace.input);
      ok &= Compare(dir, "layer1", trace.layer1);
      ok &= Compare(dir, "layer20", trace.layer20);
      ok &= Compare(dir, "norm", trace.norm);
      const std::size_t width = speech::kEos + 1;
      std::size_t same = 0, ties = 0;
      for (std::size_t i = 0; i < steps; ++i) {
        const auto row = trace.scores.begin() + i * width;
        const auto best = std::max_element(row, row + width) - row;
        same += best == forced[i];
        ties += best != forced[i] && row[best] - row[forced[i]] < 2e-3F;
      }
      std::cout << "greedy codes equal " << same << ", ties " << ties << " of "
                << steps << '\n';
      ok &= same + ties == steps;
    } else {
      std::cout << "sample scores on maker prefixes, draws=" << steps << '\n';
    }
    ok &= Compare(dir, mode + "_logits", trace.logits);
    ok &= Compare(dir, mode + "_scores", trace.scores);
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3)
      throw std::runtime_error(
          "Usage: minicpmo_talker_test TTS.gguf TRACE_DIR");
    return Run(argv[1], argv[2]) ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
