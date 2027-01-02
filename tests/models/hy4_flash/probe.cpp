// hy4_probe: windows of logits for the whole-model gate.
//
// hy4_probe MODEL.gguf IDS.jsonl OUTDIR [--width N] [--one-by-one]
// For every line {"w":number,"ids":[...]} of IDS.jsonl a fresh session
// forwards the ids and writes all logits of all rows as float32 to
// OUTDIR/window-W.bin, the ids to OUTDIR/window-W.ids.json, and
// OUTDIR/manifest.json carries {"vocabulary":120832}. Prints the prompt
// time of every window; --one-by-one forwards row by row and prints the
// single-step times too.
// --layers 0,1,11 also dumps the streams after those blocks (block 42
// is the embedding output, the input of block 0) as float32
// [row][4][hidden] to OUTDIR/layer-B-wW-rLO-HI.f32 for the global rows
// in --dumprows LO-HI,LO-HI (default 1-2041,2049-3001).
#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/hy4_flash/engine.hpp"

namespace {

int Usage(const char* program) {
  std::cerr << "usage: " << program
            << " MODEL.gguf IDS.jsonl OUTDIR [--width N] [--one-by-one]"
               " [--saved] [--trace FILE] [--layers LIST]"
               " [--dumprows LO-HI,LO-HI]\n";
  return 2;
}

// "0,1,11" -> {0,1,11}; empty or malformed -> false.
bool ParseLayers(const std::string& text, std::vector<std::uint32_t>* layers) {
  layers->clear();
  std::size_t at = 0;
  while (at < text.size()) {
    std::uint32_t value = 0;
    bool any = false;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
      value = value * 10 + static_cast<std::uint32_t>(text[at] - '0');
      ++at;
      any = true;
    }
    if (!any) {
      return false;
    }
    layers->push_back(value);
    if (at < text.size()) {
      if (text[at] != ',') {
        return false;
      }
      ++at;
    }
  }
  return !layers->empty();
}

// "1-2041,2049-3001" -> {{1,2041},{2049,3001}}; half-open global rows.
bool ParseRanges(const std::string& text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* ranges) {
  ranges->clear();
  std::size_t at = 0;
  const auto number = [&](std::uint32_t* out) {
    std::uint32_t value = 0;
    bool any = false;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
      value = value * 10 + static_cast<std::uint32_t>(text[at] - '0');
      ++at;
      any = true;
    }
    if (any) {
      *out = value;
    }
    return any;
  };
  while (at < text.size()) {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    if (!number(&lo) || at >= text.size() || text[at] != '-') {
      return false;
    }
    ++at;
    if (!number(&hi) || hi <= lo) {
      return false;
    }
    ranges->emplace_back(lo, hi);
    if (at < text.size()) {
      if (text[at] != ',') {
        return false;
      }
      ++at;
    }
  }
  return !ranges->empty();
}

// Scans one {"w":number,"ids":[...]} line. Returns false on any shape but
// that one.
bool ParseLine(const std::string& line, std::uint32_t* w,
               std::vector<std::uint32_t>* ids) {
  const auto number = [&](std::size_t at, std::uint32_t* out) {
    std::uint32_t value = 0;
    bool any = false;
    while (at < line.size() && line[at] >= '0' && line[at] <= '9') {
      value = value * 10 + static_cast<std::uint32_t>(line[at] - '0');
      ++at;
      any = true;
    }
    if (!any) {
      return false;
    }
    *out = value;
    return true;
  };
  const std::size_t wk = line.find("\"w\"");
  const std::size_t ik = line.find("\"ids\"");
  if (wk == std::string::npos || ik == std::string::npos || wk > ik) {
    return false;
  }
  std::size_t at = line.find(':', wk);
  if (at == std::string::npos) {
    return false;
  }
  ++at;
  while (at < line.size() && line[at] == ' ') {
    ++at;
  }
  if (!number(at, w)) {
    return false;
  }
  at = line.find('[', ik);
  if (at == std::string::npos) {
    return false;
  }
  ++at;
  ids->clear();
  for (;;) {
    while (at < line.size() &&
           (line[at] == ' ' || line[at] == ',' || line[at] == '\n')) {
      ++at;
    }
    if (at < line.size() && line[at] == ']') {
      return true;
    }
    std::uint32_t id = 0;
    if (!number(at, &id)) {
      return false;
    }
    while (at < line.size() && line[at] >= '0' && line[at] <= '9') {
      ++at;
    }
    ids->push_back(id);
  }
}

bool WriteIds(const std::string& path, std::uint32_t w,
              const std::vector<std::uint32_t>& ids) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  out << "{\"w\":" << w << ",\"ids\":[";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    out << (i != 0 ? "," : "") << ids[i];
  }
  out << "]}\n";
  return static_cast<bool>(out);
}

bool WriteBin(const std::string& path, const std::vector<float>& logits) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(logits.data()),
            static_cast<std::streamsize>(logits.size() * sizeof(float)));
  return static_cast<bool>(out);
}

// Saves the conversation, puts it back into another session and reads eight
// more tokens in both, one by one: every logit has to be the same.
bool SameAfterRestore(const superroc::models::hy4_flash::Hy4FlashModel& model,
                      superroc::models::hy4_flash::Hy4FlashSession& session,
                      superroc::models::hy4_flash::Hy4FlashSession& other,
                      const std::vector<std::uint32_t>& ids) {
  std::string error;
  std::vector<std::uint8_t> image(model.SessionBytes(session));
  if (!model.SaveSession(session, image, &error) ||
      !model.RestoreSession(other, image, &error)) {
    std::cerr << "hy4_probe: saved conversation: " << error << '\n';
    return false;
  }
  const std::uint32_t position = session.Position();
  for (std::size_t i = 0; i < 8; ++i) {
    std::vector<float> a;
    std::vector<float> b;
    const std::uint32_t id = ids[(i * 7) % ids.size()];
    if (!session.Forward(std::span(&id, 1), &a, &error) ||
        !other.Forward(std::span(&id, 1), &b, &error)) {
      std::cerr << "hy4_probe: behind a saved conversation: " << error << '\n';
      return false;
    }
    if (a != b) {
      std::cout << "saved at " << position << ": DIFFERENT at token " << i
                << '\n';
      return false;
    }
  }
  std::cout << "saved at " << position << ", " << image.size()
            << " bytes: the same\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::models::hy4_flash::Hy4FlashModel;
  if (argc < 4) {
    return Usage(argv[0]);
  }
  const std::string model_path = argv[1];
  const std::string ids_path = argv[2];
  const std::string out_dir = argv[3];
  std::uint32_t width = 8192;
  bool one_by_one = false;
  bool saved = false;
  std::string trace_path;
  std::vector<std::uint32_t> dump_layers;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> dump_ranges{
      {1, 2041}, {2049, 3001}};
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--one-by-one") {
      one_by_one = true;
    } else if (arg == "--saved") {
      saved = true;
    } else if (arg == "--trace" && i + 1 < argc) {
      trace_path = argv[++i];
    } else if (arg == "--width" && i + 1 < argc) {
      width = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--layers" && i + 1 < argc) {
      if (!ParseLayers(argv[++i], &dump_layers)) {
        return Usage(argv[0]);
      }
    } else if (arg == "--dumprows" && i + 1 < argc) {
      if (!ParseRanges(argv[++i], &dump_ranges)) {
        return Usage(argv[0]);
      }
    } else {
      return Usage(argv[0]);
    }
  }

  std::string error;
  auto model = Hy4FlashModel::Load(model_path, {}, &error);
  if (model == nullptr) {
    std::cerr << "hy4_probe: load failed: " << error << '\n';
    return 1;
  }
  std::ifstream in(ids_path);
  if (!in) {
    std::cerr << "hy4_probe: cannot open " << ids_path << '\n';
    return 1;
  }
  std::string line;
  std::uint32_t windows = 0;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::uint32_t w = 0;
    std::vector<std::uint32_t> ids;
    if (!ParseLine(line, &w, &ids) || ids.empty()) {
      std::cerr << "hy4_probe: bad ids line: " << line.substr(0, 80) << '\n';
      return 1;
    }
    if (width != 0 && ids.size() > width) {
      std::cerr << "hy4_probe: window " << w << " has " << ids.size()
                << " rows, over --width " << width << '\n';
      return 1;
    }
    auto session = model->CreateSession(width + 8, &error);
    if (session == nullptr) {
      std::cerr << "hy4_probe: session failed: " << error << '\n';
      return 1;
    }
    // One line a block: milliseconds since the last one, the mean square of
    // each stream and the first 32 values of stream 0 of a few rows.
    std::ofstream trace;
    auto last = std::chrono::steady_clock::now();
    if (!trace_path.empty() || !dump_layers.empty()) {
      trace.open(trace_path, std::ios::app);
      session->TapBlocks([&](std::uint32_t block, std::uint32_t first,
                             std::span<const float> x) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - last)
                              .count();
        const std::size_t hidden = model->config().hidden_size;
        const std::size_t rows = x.size() / (4 * hidden);
        if (std::find(dump_layers.begin(), dump_layers.end(), block) !=
            dump_layers.end()) {
          for (const auto& range : dump_ranges) {
            const std::uint32_t lo = std::max(range.first, first);
            const std::uint32_t hi = std::min(
                range.second, first + static_cast<std::uint32_t>(rows));
            if (lo >= hi) {
              continue;
            }
            const std::string path =
                out_dir + "/layer-" + std::to_string(block) + "-w" +
                std::to_string(w) + "-r" + std::to_string(range.first) + "-" +
                std::to_string(range.second) + ".f32";
            std::ofstream out(path, std::ios::binary | std::ios::app);
            const std::size_t begin =
                static_cast<std::size_t>(lo - first) * 4 * hidden;
            const std::size_t count =
                static_cast<std::size_t>(hi - lo) * 4 * hidden;
            out.write(reinterpret_cast<const char*>(x.data() + begin),
                      static_cast<std::streamsize>(count * sizeof(float)));
          }
        }
        if (!trace) {
          last = std::chrono::steady_clock::now();
          return;
        }
        trace << "{\"window\":" << w << ",\"block\":" << block
              << ",\"first\":" << first << ",\"rows\":" << rows
              << ",\"took\":" << ms << ",\"ms\":[";
        for (std::size_t st = 0; st < 4; ++st) {
          double sum = 0.0;
          for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t h = 0; h < hidden; ++h) {
              const double v = x[((r * 4 + st) * hidden) + h];
              sum += v * v;
            }
          }
          trace << (st != 0 ? "," : "")
                << sum / static_cast<double>(rows * hidden);
        }
        trace << "],\"s0\":{";
        bool comma = false;
        for (const std::size_t row : {0, 1, 100, 2047, 2048, 4095}) {
          if (row < first || row >= first + rows) {
            continue;
          }
          trace << (comma ? "," : "") << "\"" << row << "\":[";
          for (std::size_t h = 0; h < 32; ++h) {
            trace << (h != 0 ? "," : "") << x[((row - first) * 4 * hidden) + h];
          }
          trace << "]";
          comma = true;
        }
        trace << "}}\n";
        last = std::chrono::steady_clock::now();
      });
    }
    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!one_by_one) {
      if (!session->ForwardAllRows(ids, &logits, &error)) {
        std::cerr << "hy4_probe: window " << w << " failed: " << error << '\n';
        return 1;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      std::cout << "window " << w << ": prompt " << ms << " ms over "
                << ids.size() << " rows\n";
      if (saved) {
        const auto other = model->CreateSession(width + 8, &error);
        if (other == nullptr ||
            !SameAfterRestore(*model, *session, *other, ids)) {
          std::cerr << "hy4_probe: a saved conversation goes on differently\n";
          return 1;
        }
      }
    } else {
      double step_sum = 0.0;
      for (std::size_t r = 0; r < ids.size(); ++r) {
        const auto s0 = std::chrono::steady_clock::now();
        std::vector<std::uint32_t> one{ids[r]};
        std::vector<float> row;
        if (!session->Forward(one, &row, &error)) {
          std::cerr << "hy4_probe: window " << w << " row " << r
                    << " failed: " << error << '\n';
          return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - s0)
                              .count();
        if (r == 0) {
          std::cout << "window " << w << ": prompt " << ms << " ms\n";
        } else {
          step_sum += ms;
        }
        logits.insert(logits.end(), row.begin(), row.end());
      }
      if (ids.size() > 1) {
        std::cout << "window " << w << ": single steps "
                  << step_sum / (ids.size() - 1) << " ms mean over "
                  << (ids.size() - 1) << " steps\n";
      }
    }
    const std::string base = out_dir + "/window-" + std::to_string(w);
    if (!WriteBin(base + ".bin", logits) ||
        !WriteIds(base + ".ids.json", w, ids)) {
      std::cerr << "hy4_probe: cannot write " << base << '\n';
      return 1;
    }
    ++windows;
  }
  {
    std::ofstream manifest(out_dir + "/manifest.json",
                           std::ios::binary | std::ios::trunc);
    manifest << "{\"vocabulary\":" << model->config().vocab_size << "}\n";
    if (!manifest) {
      std::cerr << "hy4_probe: cannot write the manifest\n";
      return 1;
    }
  }
  std::cout << "hy4_probe: " << windows << " window(s)\n";
  return 0;
}

#endif  // defined(ENGINE_ENABLE_HIP)
