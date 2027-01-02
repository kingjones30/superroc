#include <chrono>
#include <iomanip>

#include "reference.hpp"
#include "src/models/minicpmo/speech/token2wav.hpp"

namespace {
namespace speech = superroc::models::minicpmo::speech;
using reference::Compare;
using reference::Path;
using reference::Read;
using Vec = std::vector<float>;

void Wave(const Path& path, const Vec& pcm) {
  std::ofstream f(path, std::ios::binary);
  auto put = [&](std::uint32_t n, int count) {
    for (int i = 0; i < count; ++i)
      f.put(char((n >> (8 * i)) & 255));
  };
  f.write("RIFF", 4);
  put(36 + pcm.size() * 2, 4);
  f.write("WAVEfmt ", 8);
  put(16, 4);
  put(1, 2);
  put(1, 2);
  put(24000, 4);
  put(24000 * 2, 4);
  put(2, 2);
  put(16, 2);
  f.write("data", 4);
  put(pcm.size() * 2, 4);
  for (float v : pcm)
    put(int(std::clamp(v, -1.F, 1.F) * 32767.F), 2);
  f.close();
  if (!f)
    throw std::runtime_error("Cannot write " + path.string());
}

bool Run(const speech::Token2Wav& model, const Path& dir, bool whole, bool gpu,
         bool compare = true, bool timed = false) {
  auto ids = Read<speech::Id>(dir / "codes.npy");
  if (ids.size() < 20 || ids.size() > 600)
    throw std::runtime_error("Expected 20 to 600 reference codes.");
  Vec table;
  if (compare) {
    table = Read<float>(dir / "source_noise.npy");
    if (table.size() != ids.size() * 2 * 480 * 9)
      throw std::runtime_error("Invalid excitation noise length.");
  }
  speech::SoundStream stream(model, gpu);
  bool ok = true;
  Vec utterance;
  std::map<std::string, double> elapsed;
  Vec pcm;
  pcm.reserve((2 * ids.size() + 8) * 480);
  double render = 0, first = 0;
  constexpr std::size_t advance = 15, lookahead = 3;
  for (std::size_t i = 0; i < ids.size();) {
    auto left = ids.size() - i;
    bool last = whole || left < advance + lookahead;
    auto fresh = last ? left : advance;
    auto count = last ? fresh : fresh + lookahead;
    speech::Piece piece{{ids.begin() + i, ids.begin() + i + count}, last};
    if (compare) {
      std::string name =
          whole ? "whole_" : "piece" + std::to_string(i / advance + 1) + "_";
      if (piece.codes != Read<speech::Id>(dir / (name + "codes.npy")))
        throw std::runtime_error("Unexpected code overlap for " + name);
      auto noise = Read<float>(dir / (name + "noise.npy"));
      if (noise.size() != 2 * fresh * 80)
        throw std::runtime_error("Wrong flow noise length.");
      if (timed) {
        auto start = std::chrono::steady_clock::now();
        stream.RenderInto(piece, pcm, noise, table);
        auto end = std::chrono::steady_clock::now();
        double ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        render += ms;
        if (!i)
          first = ms;
      } else {
        speech::SoundTrace trace;
        pcm = stream.Render(piece, &trace, noise, table);
        for (auto& [stage, value] : trace.stages)
          ok &= Compare(dir, name + stage, value);
        for (auto& [stage, ms] : trace.milliseconds)
          elapsed[stage] += ms;
      }
    } else {
      pcm = stream.Render(piece);
    }
    utterance.insert(utterance.end(), pcm.begin(), pcm.end());
    i += fresh;
  }
  double seconds = double(ids.size() * 2 * 480) / 24000;
  if (timed) {
    std::cout << (whole ? "whole" : "stream")
              << " render ms_per_audio_second=" << render / seconds;
    if (!whole)
      std::cout << " first_piece_ms=" << first;
    std::cout << '\n';
    return Compare(dir, whole ? "whole_samples" : "stream_samples", utterance,
                   false);
  }
  if (compare && !whole)
    ok &= Compare(dir, "stream_samples", utterance);

  for (auto& [stage, ms] : elapsed)
    std::cout << (whole ? "whole " : "stream ") << stage
              << " ms_per_audio_second=" << ms / seconds << '\n';
  Wave(dir / (!compare ? "prompt_cache.wav"
              : whole  ? "whole.wav"
                       : "stream.wav"),
       utterance);
  return ok;
}
}  // namespace

int main(int argc, char** argv) try {
  if ((argc != 3 && argc != 4) ||
      (argc == 4 && std::string_view(argv[3]) != "--cpu"))
    throw std::runtime_error(
        "usage: minicpmo_sound_test GGUF_DIR REF_DIR [--cpu]");
  std::cout << std::setprecision(9);
  const Path dir(argv[2]);
  bool ok;
  {
    speech::Token2Wav model(argv[1], dir / "voice.gguf");
    if (model.VoiceSteps() != 10)
      throw std::runtime_error("Expected a ten-step reference voice.");
    ok = true;
    bool gpu = argc == 3;
    for (int streams = 1; streams <= (gpu ? 2 : 1); ++streams)
      for (bool timed : {false, true}) {
        if (timed && !gpu)
          continue;
        for (bool whole : {true, false})
          for (int i = 0; i < streams; ++i) {
            std::cout << "streams=" << streams << " turn=" << i + 1
                      << " mode=" << (timed ? "timed" : "trace") << '\n';
            ok &= Run(model, dir, whole, gpu, true, timed);
          }
      }
  }
  speech::Token2Wav prompt(argv[1]);
  if (prompt.VoiceSteps() != 5)
    throw std::runtime_error("Expected a five-step prompt cache.");
  Run(prompt, dir, false, argc == 3, false);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
