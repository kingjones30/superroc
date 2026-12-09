// gemma4_gpu_test -- the gemma4 GPU engine against the CPU reference.
//
// Usage:
//   gemma4_gpu_test --load FILE [FILE ...]
//       loads each file (bind, upload, warm-up, state), prints the device
//       bytes and frees it.
//   gemma4_gpu_test FILE --block-gate BLOCKS.bin [--blocks "0 5 29"]
//       per-block isolation: each listed block runs alone on the GPU for every
//       row of the CPU reference's export (gemma4_reference_test
//       --export-blocks), fed the CPU block input of that row and the CPU's
//       K/V history; every traced tensor is compared with the CPU's (worst
//       row's relative error; NaN fails; expert ids must be equal; a tensor
//       the CPU traces and the GPU does not fails, except full-block K).
//   gemma4_gpu_test FILE --teacher RECORD.bin [--max-context N]
//       decode steps over the record's prompt and continuation ids (a
//       reference record: magic, vocab, prompt length, continuation length,
//       ids, then one logits row per id), KL(record || GPU) per row and
//       top-1 agreement; fails above --max-kl (0.107) or below --min-top1
//       (0.95).
//
// Exit 0 on success, 1 on a failure or a gate miss, 77 without arguments.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/gemma4/hip/gemma4_engine.hpp"

namespace g4 = superroc::models::gemma4::gpu;

namespace {

constexpr double kBlockTolerance = 1e-4;

using File = std::unique_ptr<FILE, int (*)(FILE*)>;

File Open(const std::string& path, const char* mode) {
  return File(std::fopen(path.c_str(), mode), &std::fclose);
}

bool Get32(FILE* f, std::uint32_t* v) {
  return std::fread(v, sizeof(*v), 1, f) == 1;
}

int Load(int argc, char** argv) {
  int bad = 0;
  for (int i = 2; i < argc; ++i) {
    std::string error;
    g4::EngineOptions opt;
    opt.max_context = 8192;
    auto engine = g4::Engine::Load(argv[i], opt, &error);
    if (!engine) {
      std::printf("LOAD_FAIL %s: %s\n", argv[i], error.c_str());
      ++bad;
      continue;
    }
    std::printf("LOAD_OK %s: weights %zu B, state %zu B (context %u)\n",
                argv[i], engine->WeightBytes(), engine->StateBytes(),
                opt.max_context);
  }
  std::printf("RESULT load %d/%d\n", argc - 2 - bad, argc - 2);
  return bad == 0 ? 0 : 1;
}

struct Tensor {
  std::uint32_t width{0};
  std::uint32_t rows{0};
  std::vector<float> data;
};

struct BlockExport {
  std::uint32_t rows{0};
  std::uint32_t hidden{0};
  std::vector<float> input;  // [rows][hidden]
  std::vector<float> k;      // [rows][kv heads][head dim]
  std::vector<float> v;
  std::map<std::string, Tensor> tensors;
};

bool ReadTensors(FILE* f, std::map<std::string, Tensor>* out) {
  std::uint32_t count = 0;
  if (!Get32(f, &count)) {
    return false;
  }
  for (std::uint32_t i = 0; i < count; ++i) {
    std::uint32_t len = 0;
    if (!Get32(f, &len)) {
      return false;
    }
    std::string name(len, '\0');
    Tensor t;
    if (std::fread(name.data(), 1, len, f) != len || !Get32(f, &t.width) ||
        !Get32(f, &t.rows)) {
      return false;
    }
    t.data.resize(static_cast<std::size_t>(t.width) * t.rows);
    if (std::fread(t.data.data(), sizeof(float), t.data.size(), f) !=
        t.data.size()) {
      return false;
    }
    (*out)[name] = std::move(t);
  }
  return true;
}

int BlockGate(const std::string& model, const std::string& path,
              const std::vector<std::uint32_t>& blocks) {
  File f = Open(path, "rb");
  std::uint32_t magic = 0, nb = 0, rows = 0, hidden = 0;
  if (!f || !Get32(f.get(), &magic) || magic != 0x4B423447U ||
      !Get32(f.get(), &nb) || !Get32(f.get(), &rows) ||
      !Get32(f.get(), &hidden)) {
    std::printf("RESULT block gate: cannot read %s\n", path.c_str());
    return 1;
  }
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(rows, 1024);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT block gate: load: %s\n", error.c_str());
    return 1;
  }
  const auto& c = engine->config();
  std::vector<BlockExport> ex(nb);
  for (std::uint32_t b = 0; b < nb; ++b) {
    BlockExport& e = ex[b];
    e.rows = rows;
    e.hidden = hidden;
    e.input.resize(static_cast<std::size_t>(rows) * hidden);
    const std::size_t kv =
        static_cast<std::size_t>(rows) * c.HeadCountKv(b) * c.HeadDim(b);
    e.k.resize(kv);
    e.v.resize(kv);
    if (std::fread(e.input.data(), sizeof(float), e.input.size(), f.get()) !=
            e.input.size() ||
        std::fread(e.k.data(), sizeof(float), kv, f.get()) != kv ||
        std::fread(e.v.data(), sizeof(float), kv, f.get()) != kv ||
        !ReadTensors(f.get(), &e.tensors)) {
      std::printf("RESULT block gate: short export at block %u\n", b);
      return 1;
    }
  }
  int failed = 0;
  for (const std::uint32_t b : blocks) {
    if (b >= nb) {
      std::printf("BLOCK %u: not in the export: FAIL\n", b);
      ++failed;
      continue;
    }
    // The CPU's K/V history of this block; each GPU row then overwrites
    // only its own position, so row r attends over CPU rows 0 .. r-1.
    if (!engine->LoadKvHistory(b, rows, ex[b].k.data(), ex[b].v.data(),
                               &error)) {
      std::printf("BLOCK %u: history: %s: FAIL\n", b, error.c_str());
      ++failed;
      continue;
    }
    // GPU traced tensors of this block, row by row.
    std::map<std::string, std::vector<float>> gpu;
    engine->SetTrace([&](std::int32_t blk, const char* name, const float* d,
                         std::size_t width, std::size_t) {
      if (blk == static_cast<std::int32_t>(b)) {
        auto& v = gpu[name];
        v.insert(v.end(), d, d + width);
      }
    });
    std::vector<float> out(hidden);
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (!engine->RunBlock(
              b, r, ex[b].input.data() + static_cast<std::size_t>(r) * hidden,
              out.data(), &error)) {
        std::printf("BLOCK %u: row %u: %s\n", b, r, error.c_str());
        ++failed;
        break;
      }
    }
    engine->SetTrace(nullptr);
    // Names the GPU does not trace by design: full blocks keep no K plane.
    const bool full = c.IsFull(b);
    double worst = 0.0;
    std::string worst_name;
    std::size_t compared = 0;
    bool bad = false;
    for (const auto& [name, cpu] : ex[b].tensors) {
      const auto it = gpu.find(name);
      if (it == gpu.end()) {
        if (full && name == "Kcur_pos") {
          continue;
        }
        std::printf("BLOCK %u %-24s missing on the GPU side\n", b,
                    name.c_str());
        bad = true;
        continue;
      }
      if (it->second.size() != cpu.data.size()) {
        std::printf("BLOCK %u %-24s size %zu vs %zu\n", b, name.c_str(),
                    it->second.size(), cpu.data.size());
        bad = true;
        continue;
      }
      ++compared;
      if (name == "ffn_moe_ids") {
        std::size_t diff = 0;
        for (std::size_t i = 0; i < cpu.data.size(); ++i) {
          diff += cpu.data[i] != it->second[i] ? 1U : 0U;
        }
        std::printf("BLOCK %u %-24s %zu of %zu ids differ\n", b, name.c_str(),
                    diff, cpu.data.size());
        bad = bad || diff != 0;
        continue;
      }
      double row_worst = 0.0;
      for (std::uint32_t r = 0; r < cpu.rows; ++r) {
        double sq_c = 0.0, sq_d = 0.0;
        for (std::uint32_t i = 0; i < cpu.width; ++i) {
          const std::size_t at = static_cast<std::size_t>(r) * cpu.width + i;
          const double a = cpu.data[at];
          const double g = it->second[at];
          sq_c += a * a;
          sq_d += (g - a) * (g - a);
        }
        const double rel = std::sqrt(sq_d / std::max(sq_c, 1e-30));
        if (!std::isfinite(rel)) {
          row_worst = INFINITY;
          break;
        }
        row_worst = std::max(row_worst, rel);
      }
      std::printf("BLOCK %u %-24s worst row rel %.3e\n", b, name.c_str(),
                  row_worst);
      if (!(row_worst <= worst)) {
        worst = row_worst;
        worst_name = name;
      }
    }
    if (compared == 0) {
      bad = true;
    }
    const bool ok = !bad && worst <= kBlockTolerance;
    failed += ok ? 0 : 1;
    std::printf("BLOCK %u: worst %s rel %.3e %s\n", b, worst_name.c_str(),
                worst, ok ? "PASS" : "FAIL");
  }
  std::printf("RESULT block gate: %zu blocks, %d failed (tolerance %.0e)\n",
              blocks.size(), failed, kBlockTolerance);
  return failed == 0 ? 0 : 1;
}

double LogSumExp(const float* x, std::size_t n) {
  double mx = x[0];
  for (std::size_t i = 1; i < n; ++i) {
    mx = std::max(mx, static_cast<double>(x[i]));
  }
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    s += std::exp(static_cast<double>(x[i]) - mx);
  }
  return mx + std::log(s);
}

std::size_t Argmax(const float* x, std::size_t n) {
  std::size_t b = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > x[b]) {
      b = i;
    }
  }
  return b;
}

int Teacher(const std::string& model, const std::string& path,
            std::uint32_t max_context, double max_kl, double min_top1) {
  File f = Open(path, "rb");
  std::int32_t hdr[4] = {};
  if (!f || std::fread(hdr, 4, 4, f.get()) != 4 || hdr[0] != 0x47344c47) {
    std::printf("RESULT teacher: cannot read %s\n", path.c_str());
    return 1;
  }
  const std::size_t V = static_cast<std::size_t>(hdr[1]);
  const std::size_t n = static_cast<std::size_t>(hdr[2]) + hdr[3];
  std::vector<std::int32_t> ids(n);
  std::vector<float> rows(n * V);
  if (std::fread(ids.data(), 4, n, f.get()) != n ||
      std::fread(rows.data(), 4, rows.size(), f.get()) != rows.size()) {
    std::printf("RESULT teacher: short record\n");
    return 1;
  }
  std::string error;
  g4::EngineOptions opt;
  opt.max_context =
      std::max<std::uint32_t>(max_context, static_cast<std::uint32_t>(n));
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT teacher: load: %s\n", error.c_str());
    return 1;
  }
  std::vector<float> logits(V);
  double kl_sum = 0.0, kl_max = 0.0;
  std::size_t top1 = 0;
  for (std::size_t r = 0; r < n; ++r) {
    if (!engine->DecodeStep(ids[r], logits.data(), &error)) {
      std::printf("RESULT teacher: step %zu: %s\n", r, error.c_str());
      return 1;
    }
    const float* ref = rows.data() + r * V;
    const double lp = LogSumExp(ref, V), lq = LogSumExp(logits.data(), V);
    double kl = 0.0;
    for (std::size_t i = 0; i < V; ++i) {
      const double a = ref[i] - lp;
      kl += std::exp(a) * (a - (logits[i] - lq));
    }
    kl = std::max(kl, 0.0);
    kl_sum += kl;
    kl_max = std::max(kl_max, kl);
    top1 += Argmax(ref, V) == Argmax(logits.data(), V) ? 1U : 0U;
  }
  const double mean_kl = kl_sum / static_cast<double>(n);
  const double top1_rate = static_cast<double>(top1) / static_cast<double>(n);
  const bool pass = mean_kl <= max_kl && top1_rate >= min_top1;
  std::printf(
      "RESULT teacher %s: rows %zu, top1 %zu/%zu, mean KL %.3e, max "
      "KL %.3e (bars: mean KL <= %.3g, top1 >= %.3g): %s\n",
      path.c_str(), n, top1, n, mean_kl, kl_max, max_kl, min_top1,
      pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s --load FILE... | FILE --block-gate BLOCKS.bin "
                 "[--blocks LIST] | FILE --teacher RECORD.bin\n",
                 argv[0]);
    return 77;
  }
  if (std::string_view(argv[1]) == "--load") {
    return Load(argc, argv);
  }
  const std::string model = argv[1];
  std::string gate, teacher;
  std::vector<std::uint32_t> blocks = {0, 5, 29};
  std::uint32_t max_context = 4096;
  // CONTRACT section 8 item 3: 1.5 x the 8-bit-code floor (7.1e-2), top-1 at
  // least 95 %.
  double max_kl = 0.107;
  double min_top1 = 0.95;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--block-gate" && has) {
      gate = argv[++i];
    } else if (a == "--teacher" && has) {
      teacher = argv[++i];
    } else if (a == "--max-kl" && has) {
      max_kl = std::atof(argv[++i]);
    } else if (a == "--min-top1" && has) {
      min_top1 = std::atof(argv[++i]);
    } else if (a == "--max-context" && has) {
      max_context = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--blocks" && has) {
      blocks.clear();
      std::istringstream s(argv[++i]);
      std::uint32_t b = 0;
      while (s >> b) {
        blocks.push_back(b);
      }
    } else {
      std::fprintf(stderr, "gemma4_gpu_test: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (!gate.empty()) {
    return BlockGate(model, gate, blocks);
  }
  if (!teacher.empty()) {
    return Teacher(model, teacher, max_context, max_kl, min_top1);
  }
  return 2;
}
