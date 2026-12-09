// gemma4_reference_test -- checks the gemma4 CPU reference forward against
// next-token logits recorded from the reference engine on the same file.
//
// Usage:
//   gemma4_reference_test <model.gguf> --ref DIR --prompts NAME[,NAME...]
//                         [--numerics engine|float]
//                         [--expert-scale-applications N]
//                         [--max-context N] [--sums DIR] [--rows]
//                         [--save DIR] [--f32-accumulation]
//
// For each prompt NAME the reference record DIR/NAME.bin holds: int32 magic
// 0x47344c47, vocabulary size, prompt length P, continuation length G; the P
// prompt ids; the G greedy ids of the reference engine; then P + G rows of
// float32 logits, row r being the distribution after token r of the prompt
// followed by the continuation.
//
// The prompt runs as one batched Forward and every prompt row is scored;
// then the model continues greedily token by token on its own, and each of
// its rows is scored while its continuation still equals the reference's.
// Per row: KL(reference || ours) over the whole vocabulary in double, and
// whether the top-1 tokens agree (ties go to the lower id on both sides).
//
// --sums DIR writes DIR/NAME.sums.txt during the prompt pass: per traced
// tensor `name[-block] rows sum_last sumsq_last sum_all sumsq_all`, the
// same layout the reference recorder writes, to find the first block where
// the two sides part.
//
// --save DIR writes this run's own record (prompt rows, then the rows of its
// own continuation) in the same layout, so two settings of the reference can
// be scored against each other. --f32-accumulation accumulates the matrix
// products in f32 instead of double (a sensitivity probe).
//
// Exit 0 when every row's top-1 agrees, the mean KL is at most 1e-4 and
// every continuation is identical; 1 otherwise; 77 without arguments (the
// ctest skip code). CPU only: no HIP, no GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/reference.hpp"
#include "src/models/gemma4/weights.hpp"

namespace gemma4 = superroc::models::gemma4;

namespace {

constexpr std::int32_t kMagic = 0x47344c47;
constexpr double kMaxMeanKl = 1e-4;

struct Record {
  std::int32_t vocab{0};
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> gen;
  std::vector<float> rows;  ///< (prompt + gen) x vocab
};

bool ReadRecord(const std::string& path, Record* r, std::string* error) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    *error = "cannot open " + path;
    return false;
  }
  std::int32_t hdr[4] = {};
  if (std::fread(hdr, sizeof(std::int32_t), 4, f.get()) != 4 ||
      hdr[0] != kMagic || hdr[1] <= 0 || hdr[2] <= 0 || hdr[3] < 0) {
    *error = "bad header in " + path;
    return false;
  }
  r->vocab = hdr[1];
  r->prompt.resize(static_cast<std::size_t>(hdr[2]));
  r->gen.resize(static_cast<std::size_t>(hdr[3]));
  const std::size_t nrows =
      static_cast<std::size_t>(hdr[2]) + static_cast<std::size_t>(hdr[3]);
  r->rows.resize(nrows * static_cast<std::size_t>(hdr[1]));
  if (std::fread(r->prompt.data(), sizeof(std::int32_t), r->prompt.size(),
                 f.get()) != r->prompt.size() ||
      std::fread(r->gen.data(), sizeof(std::int32_t), r->gen.size(), f.get()) !=
          r->gen.size() ||
      std::fread(r->rows.data(), sizeof(float), r->rows.size(), f.get()) !=
          r->rows.size()) {
    *error = "short read in " + path;
    return false;
  }
  return true;
}

std::size_t Argmax(const float* x, std::size_t n) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > x[best]) {
      best = i;
    }
  }
  return best;
}

/// log(sum(exp(x))) in double.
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

/// KL(P || Q) for the softmax distributions of two logit rows.
double KlDivergence(const float* p_logits, const float* q_logits,
                    std::size_t n) {
  const double lp = LogSumExp(p_logits, n);
  const double lq = LogSumExp(q_logits, n);
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(p_logits[i]) - lp;
    const double b = static_cast<double>(q_logits[i]) - lq;
    kl += std::exp(a) * (a - b);
  }
  return std::max(kl, 0.0);
}

struct Score {
  std::size_t rows{0};
  std::size_t top1{0};
  double kl_sum{0.0};
  double kl_max{0.0};
  float max_abs{0.0F};

  bool print_rows{false};

  void Add(const float* ref, const float* ours, std::size_t n) {
    ++rows;
    const std::size_t ra = Argmax(ref, n);
    const std::size_t oa = Argmax(ours, n);
    top1 += ra == oa ? 1U : 0U;
    const double kl = KlDivergence(ref, ours, n);
    if (print_rows) {
      std::printf("  row %zu: KL %.3e top1 ref %zu ours %zu%s\n", rows - 1, kl,
                  ra, oa, ra == oa ? "" : "  <== differs");
    }
    kl_sum += kl;
    kl_max = std::max(kl_max, kl);
    for (std::size_t i = 0; i < n; ++i) {
      max_abs = std::max(max_abs, std::abs(ref[i] - ours[i]));
    }
  }
  void Merge(const Score& o) {
    rows += o.rows;
    top1 += o.top1;
    kl_sum += o.kl_sum;
    kl_max = std::max(kl_max, o.kl_max);
    max_abs = std::max(max_abs, o.max_abs);
  }
  [[nodiscard]] double MeanKl() const {
    return rows == 0 ? 0.0 : kl_sum / static_cast<double>(rows);
  }
};

/// Per traced tensor: rows, sums over the last row and over all rows.
struct SumsWriter {
  FILE* out{nullptr};
  void operator()(std::int32_t block, const char* name, const float* data,
                  std::size_t width, std::size_t rows) const {
    if (out == nullptr || rows == 0) {
      return;
    }
    double sl = 0.0;
    double ql = 0.0;
    double sa = 0.0;
    double qa = 0.0;
    const std::size_t n = width * rows;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = data[i];
      sa += v;
      qa += v * v;
      if (i >= (rows - 1) * width) {
        sl += v;
        ql += v * v;
      }
    }
    if (block >= 0) {
      std::fprintf(out, "%s-%d %zu %.9e %.9e %.9e %.9e\n", name, block, rows,
                   sl, ql, sa, qa);
    } else {
      std::fprintf(out, "%s %zu %.9e %.9e %.9e %.9e\n", name, rows, sl, ql, sa,
                   qa);
    }
  }
};

std::vector<std::string> Split(const std::string& s) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  while (pos <= s.size()) {
    const std::size_t e = s.find(',', pos);
    const std::string part =
        s.substr(pos, e == std::string::npos ? e : e - pos);
    if (!part.empty()) {
      out.push_back(part);
    }
    if (e == std::string::npos) {
      break;
    }
    pos = e + 1;
  }
  return out;
}

double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <model.gguf> --ref DIR --prompts NAME[,NAME...] "
                 "[--numerics engine|float] [--expert-scale-applications N] "
                 "[--max-context N] [--sums DIR] [--rows] [--save DIR] "
                 "[--f32-accumulation]\n",
                 argv[0]);
    return 77;
  }
  const std::string model_path = argv[1];
  std::string ref_dir;
  std::string sums_dir;
  bool print_rows = false;
  std::string save_dir;
  std::vector<std::string> names;
  gemma4::ReferenceOptions opt;
  opt.max_context = 2048;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--ref" && has) {
      ref_dir = argv[++i];
    } else if (a == "--prompts" && has) {
      names = Split(argv[++i]);
    } else if (a == "--numerics" && has) {
      const std::string_view m = argv[++i];
      opt.numerics = m == "float" ? gemma4::Numerics::kFloat
                                  : gemma4::Numerics::kEngineMatch;
    } else if (a == "--expert-scale-applications" && has) {
      opt.expert_scale_applications =
          static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--max-context" && has) {
      opt.max_context = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--f32-accumulation") {
      opt.float_accumulation = true;
    } else if (a == "--save" && has) {
      save_dir = argv[++i];
    } else if (a == "--rows") {
      print_rows = true;
    } else if (a == "--sums" && has) {
      sums_dir = argv[++i];
    } else {
      std::fprintf(stderr, "gemma4_reference_test: unknown argument %s\n",
                   argv[i]);
      return 2;
    }
  }
  if (ref_dir.empty() || names.empty()) {
    std::fprintf(stderr, "gemma4_reference_test: --ref and --prompts needed\n");
    return 2;
  }

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(
      model_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (!reader) {
    std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
    return 1;
  }
  auto config = gemma4::Config::FromGguf(*reader, &error);
  if (!config) {
    std::fprintf(stderr, "gemma4_reference_test: config: %s\n", error.c_str());
    return 1;
  }
  auto weights = gemma4::Weights::Bind(*reader, *config, &error);
  if (!weights) {
    std::fprintf(stderr, "gemma4_reference_test: bind: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = config->vocab_size;
  gemma4::ReferenceModel model(*weights, opt);
  const char* mode =
      opt.numerics == gemma4::Numerics::kFloat ? "float" : "engine";
  std::printf("model %s numerics %s expert-scale-applications %u\n",
              model_path.c_str(), mode, opt.expert_scale_applications);
  {
    // The per-expert scales, so a run can say whether applying them once or
    // twice matters at all.
    float lo = 1e30F;
    float hi = -1e30F;
    double sum = 0.0;
    std::size_t count = 0;
    for (const auto& l : weights->layers) {
      const auto* s =
          static_cast<const float*>(l.ffn_down_exps_scale.tensor.data);
      for (std::size_t e = 0; e < config->expert_count; ++e) {
        lo = std::min(lo, s[e]);
        hi = std::max(hi, s[e]);
        sum += s[e];
        ++count;
      }
    }
    std::printf(
        "ffn_down_exps.scale over %zu entries: min %.6g max %.6g "
        "mean %.6g\n",
        count, static_cast<double>(lo), static_cast<double>(hi),
        sum / static_cast<double>(count));
  }

  Score total;
  std::size_t prompts_identical = 0;
  std::size_t gen_equal_total = 0;
  std::size_t gen_total = 0;
  double prompt_seconds = 0.0;
  std::size_t prompt_tokens = 0;
  double step_seconds = 0.0;
  std::size_t step_tokens = 0;
  for (const std::string& name : names) {
    Record rec;
    if (!ReadRecord(ref_dir + "/" + name + ".bin", &rec, &error)) {
      std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
      return 1;
    }
    if (static_cast<std::size_t>(rec.vocab) != V) {
      std::fprintf(stderr, "gemma4_reference_test: vocabulary differs\n");
      return 1;
    }
    model.Reset();
    SumsWriter sums;
    if (!sums_dir.empty()) {
      sums.out = std::fopen((sums_dir + "/" + name + ".sums.txt").c_str(), "w");
      model.SetTrace(sums);
    }
    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.Forward(rec.prompt, true, logits, &error)) {
      std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
      return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    prompt_seconds += Seconds(t0, t1);
    prompt_tokens += rec.prompt.size();
    if (sums.out != nullptr) {
      std::fclose(sums.out);
      model.SetTrace(nullptr);
    }
    Score score;
    score.print_rows = print_rows;
    const std::size_t P = rec.prompt.size();
    for (std::size_t r = 0; r < P; ++r) {
      score.Add(rec.rows.data() + r * V, logits.data() + r * V, V);
    }
    // Free greedy continuation, scored while it follows the reference.
    std::vector<std::int32_t> ours;
    std::size_t next = Argmax(logits.data() + (P - 1) * V, V);
    bool same = true;
    std::size_t equal = 0;
    std::vector<float> step;
    std::vector<float> saved;
    for (std::size_t g = 0; g < rec.gen.size(); ++g) {
      ours.push_back(static_cast<std::int32_t>(next));
      same = same && ours.back() == rec.gen[g];
      equal += same ? 1U : 0U;
      const auto s0 = std::chrono::steady_clock::now();
      if (!model.Step(static_cast<std::int32_t>(next), step, &error)) {
        std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
        return 1;
      }
      step_seconds += Seconds(s0, std::chrono::steady_clock::now());
      if (!save_dir.empty()) {
        saved.insert(saved.end(), step.begin(), step.end());
      }
      ++step_tokens;
      if (same) {
        score.Add(rec.rows.data() + (P + g) * V, step.data(), V);
      }
      next = Argmax(step.data(), V);
    }
    if (!save_dir.empty()) {
      // Our own record in the reference layout: prompt rows, then the rows
      // of our continuation (scored or not), so two settings of this
      // reference can be compared with each other.
      std::unique_ptr<FILE, int (*)(FILE*)> f(
          std::fopen((save_dir + "/" + name + ".bin").c_str(), "wb"),
          &std::fclose);
      if (f) {
        const std::int32_t hdr[4] = {kMagic, static_cast<std::int32_t>(V),
                                     static_cast<std::int32_t>(P),
                                     static_cast<std::int32_t>(ours.size())};
        std::fwrite(hdr, sizeof(std::int32_t), 4, f.get());
        std::fwrite(rec.prompt.data(), sizeof(std::int32_t), P, f.get());
        std::fwrite(ours.data(), sizeof(std::int32_t), ours.size(), f.get());
        std::fwrite(logits.data(), sizeof(float), P * V, f.get());
        std::fwrite(saved.data(), sizeof(float), saved.size(), f.get());
      }
    }
    const bool identical = equal == rec.gen.size();
    prompts_identical += identical ? 1U : 0U;
    gen_equal_total += equal;
    gen_total += rec.gen.size();
    std::string ids;
    for (const auto t : ours) {
      ids += std::to_string(t) + ' ';
    }
    std::printf(
        "PROMPT %s: prompt %zu, rows %zu, top1 %zu/%zu, mean KL %.3e, max KL "
        "%.3e, max |dlogit| %.4g, continuation %zu/%zu %s\n",
        name.c_str(), P, score.rows, score.top1, score.rows, score.MeanKl(),
        score.kl_max, static_cast<double>(score.max_abs), equal, rec.gen.size(),
        identical ? "identical" : "DIFFERS");
    std::printf("  ours %s\n", ids.c_str());
    total.Merge(score);
  }
  const bool pass = total.top1 == total.rows && total.MeanKl() <= kMaxMeanKl &&
                    prompts_identical == names.size();
  std::printf(
      "RESULT G3 numerics %s scale-apps %u: rows %zu, top1 %zu/%zu, mean KL "
      "%.3e, max KL %.3e, max |dlogit| %.4g, continuations identical %zu/%zu "
      "(%zu/%zu tokens), prompt pass %.3f s/token, step %.3f s/token: %s\n",
      mode, opt.expert_scale_applications, total.rows, total.top1, total.rows,
      total.MeanKl(), total.kl_max, static_cast<double>(total.max_abs),
      prompts_identical, names.size(), gen_equal_total, gen_total,
      prompt_tokens == 0 ? 0.0 : prompt_seconds / prompt_tokens,
      step_tokens == 0 ? 0.0 : step_seconds / step_tokens,
      pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
