// gemma4_mtp_test -- acceptance of the gemma4 drafter (CPU reference) when
// its proposals are verified by the target's CPU reference.
//
// Usage:
//   gemma4_mtp_test <target.gguf> <drafter.gguf> --ref DIR
//                   --prompts NAME[,NAME...] [--tokens N] [--depth D]
//                   [--numerics engine|float] [--q81] [--expect-rate R
//                   --tolerance T]
//   gemma4_mtp_test <target.gguf> <drafter.gguf> --bind
//                   (binds the drafter file alone and prints its tensor-type
//                   histogram; the target file is not opened)
//
// For each prompt the prompt ids come from the reference record DIR/NAME.bin
// (the layout of gemma4_reference_test). The target runs the prompt as one
// batched Forward, then continues greedily for N tokens (default 200),
// keeping its hidden state before the output norm for every row (the trace
// of block l_out of the last block). Draft chains: at a cycle start c (the
// target's state holds positions 0 .. c - 1 and seq[c] is the token sampled
// last), the drafter runs D steps at query position c, fed (seq[c], h[c - 1])
// first and then (its own token, its own h_out); proposal i is compared with
// seq[c + 1 + i]. A chain is a function of c only, so it is computed once
// per visited c. For each depth d = 1 .. D a cycle walk from c = P (the
// prompt length) proposes d tokens, accepts the matching prefix a, and moves
// to c + a + 1 (the reference build's protocol with a fixed draft length;
// proposals that would run past the generated sequence are not counted).
// Prints per prompt and depth: proposed, accepted, rate, tokens per cycle.
//
// With --expect-rate R (percent) the run fails unless the depth-D rate over
// all prompts is within T points (default 2) of R. Exit 0 = pass, 1 = fail,
// 77 without arguments (the ctest skip code). CPU only.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/mtp.hpp"
#include "src/models/gemma4/reference.hpp"
#include "src/models/gemma4/weights.hpp"
#include "tests/testing/arguments.hpp"

namespace gemma4 = superroc::models::gemma4;

namespace {

constexpr std::int32_t kMagic = 0x47344c47;

bool ReadPrompt(const std::string& path, std::vector<std::int32_t>* prompt,
                std::string* error) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    *error = "cannot open " + path;
    return false;
  }
  std::int32_t hdr[4] = {};
  if (std::fread(hdr, sizeof(std::int32_t), 4, f.get()) != 4 ||
      hdr[0] != kMagic || hdr[2] <= 0) {
    *error = "bad header in " + path;
    return false;
  }
  prompt->resize(static_cast<std::size_t>(hdr[2]));
  if (std::fread(prompt->data(), sizeof(std::int32_t), prompt->size(),
                 f.get()) != prompt->size()) {
    *error = "short read in " + path;
    return false;
  }
  return true;
}

std::int32_t Argmax(const float* x, std::size_t n) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > x[best]) {
      best = i;
    }
  }
  return static_cast<std::int32_t>(best);
}

double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

/// The drafter file's tensor-type histogram. The published drafter holds 49
/// tensors: 23 Q8_0 (the five matrices of each of the four blocks, the tied
/// head and the two projections) and 26 F32 (the six vectors of each block
/// plus the output norm and the RoPE factors). Binding is what proves that
/// every one of them is used; any other count is a failure.
int BindCheck(const std::string& drafter_path) {
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(
      drafter_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (!reader) {
    std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
    return 1;
  }
  const auto mconfig = gemma4::MtpConfig::FromGguf(*reader, &error);
  const auto mweights =
      mconfig ? gemma4::MtpWeights::Bind(*reader, *mconfig, &error)
              : std::nullopt;
  if (!mweights) {
    std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
    return 1;
  }
  // Keyed by the type code and printed from the highest code down, so the
  // quantized formats come before the plain float one.
  std::map<std::uint16_t, std::size_t> hist;
  for (const auto& t : reader->GetTensors()) {
    ++hist[static_cast<std::uint16_t>(t.type)];
  }
  const std::size_t total = reader->GetTensors().size();
  std::printf("bind: %zu tensors, ", total);
  bool first = true;
  for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
    std::printf(
        "%s%s %zu", first ? "" : ", ",
        std::string(superroc::core::ToString(
                        static_cast<superroc::core::GgmlType>(it->first)))
            .c_str(),
        it->second);
    first = false;
  }
  std::printf("\n");
  const auto q8_0 = static_cast<std::uint16_t>(superroc::core::GgmlType::kQ8_0);
  const auto f32 = static_cast<std::uint16_t>(superroc::core::GgmlType::kF32);
  const bool ok =
      total == 49 && hist[q8_0] == 23 && hist[f32] == 26 && hist.size() == 2;
  std::printf("bind check %s: 49 tensors, Q8_0 23, F32 26 expected\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv)) {
    return 77;
  }
  if (argc < 3) {
    std::printf("gemma4_mtp_test: needs a target and a drafter file\n");
    return 77;
  }
  const std::string target_path = argv[1];
  const std::string drafter_path = argv[2];
  for (int i = 3; i < argc; ++i) {
    if (std::string(argv[i]) == "--bind") {
      return BindCheck(drafter_path);
    }
  }
  std::string ref_dir;
  std::vector<std::string> names;
  std::size_t gen_tokens = 200;
  std::uint32_t depth = 4;
  double expect_rate = -1.0;
  double tolerance = 2.0;
  gemma4::ReferenceOptions opt;
  opt.numerics = gemma4::Numerics::kFloat;
  gemma4::MtpOptions mopt;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--ref" && has) {
      ref_dir = argv[++i];
    } else if (a == "--prompts" && has) {
      std::stringstream ss(argv[++i]);
      std::string n;
      while (std::getline(ss, n, ',')) {
        names.push_back(n);
      }
    } else if (a == "--tokens" && has) {
      gen_tokens = static_cast<std::size_t>(std::atoi(argv[++i]));
    } else if (a == "--depth" && has) {
      depth = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--numerics" && has) {
      const std::string m = argv[++i];
      opt.numerics = m == "engine" ? gemma4::Numerics::kEngineMatch
                                   : gemma4::Numerics::kFloat;
    } else if (a == "--q81") {
      mopt.q8_1_activations = true;
    } else if (a == "--expect-rate" && has) {
      expect_rate = std::atof(argv[++i]);
    } else if (a == "--tolerance" && has) {
      tolerance = std::atof(argv[++i]);
    } else {
      std::fprintf(stderr, "gemma4_mtp_test: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (ref_dir.empty() || names.empty() || depth == 0 || depth > 16 ||
      gen_tokens < 2) {
    std::fprintf(stderr, "gemma4_mtp_test: --ref, --prompts needed\n");
    return 2;
  }
  opt.ApplyPreset();
  if (mopt.q8_1_activations) {
    for (std::size_t c = 0; c < 4; ++c) {
      opt.activation[c] = gemma4::ActivationRounding::kQ8_1;
    }
    opt.gelu_half_table = false;
  }

  std::string error;
  auto treader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  auto dreader = superroc::core::GgufReader::OpenFile(
      drafter_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (!treader || !dreader) {
    std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
    return 1;
  }
  auto config = gemma4::Config::FromGguf(*treader, &error);
  auto weights =
      config ? gemma4::Weights::Bind(*treader, *config, &error) : std::nullopt;
  auto mconfig = gemma4::MtpConfig::FromGguf(*dreader, &error);
  auto mweights = mconfig ? gemma4::MtpWeights::Bind(*dreader, *mconfig, &error)
                          : std::nullopt;
  if (!weights || !mweights) {
    std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
    return 1;
  }
  const gemma4::Config& c = *config;
  const gemma4::MtpConfig& mc = *mconfig;
  if (mc.target_hidden_size != c.hidden_size || mc.vocab_size != c.vocab_size) {
    std::fprintf(stderr, "gemma4_mtp_test: drafter does not fit the target\n");
    return 1;
  }
  // The drafter's blocks read the target's last sliding and last full block.
  std::uint32_t swa_block = c.block_count;
  std::uint32_t full_block = c.block_count;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsSliding(b)) {
      swa_block = b;
    } else {
      full_block = b;
    }
  }
  std::printf(
      "drafter: %u blocks, hidden %u, ff %u, vocab %u; reads target blocks "
      "%u (sliding) and %u (full); numerics %s%s\n",
      mc.block_count, mc.hidden_size, mc.feed_forward_length, mc.vocab_size,
      swa_block, full_block,
      opt.numerics == gemma4::Numerics::kFloat ? "float" : "engine",
      mopt.q8_1_activations ? " + q8_1 activations" : "");
  const auto t_load = std::chrono::steady_clock::now();
  gemma4::MtpReference drafter(*mweights, weights->token_embd, mopt);
  std::printf("drafter weights decoded in %.1f s\n",
              Seconds(t_load, std::chrono::steady_clock::now()));

  const std::size_t V = c.vocab_size;
  const std::size_t H = c.hidden_size;
  std::vector<std::size_t> tot_prop(depth + 1, 0);
  std::vector<std::size_t> tot_acc(depth + 1, 0);
  std::vector<std::size_t> tot_cycles(depth + 1, 0);
  double draft_seconds = 0.0;
  std::size_t draft_steps = 0;
  for (const std::string& name : names) {
    std::vector<std::int32_t> prompt;
    if (!ReadPrompt(ref_dir + "/" + name + ".bin", &prompt, &error)) {
      std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
      return 1;
    }
    const std::size_t P = prompt.size();
    opt.max_context = static_cast<std::uint32_t>(P + gen_tokens + 8);
    gemma4::ReferenceModel model(*weights, opt);
    // h rows: the last block's output (before the output norm), per row.
    std::vector<float> h;
    const std::int32_t last = static_cast<std::int32_t>(c.block_count) - 1;
    model.SetTrace([&](std::int32_t block, const char* tname, const float* d,
                       std::size_t width, std::size_t rows) {
      if (block == last && std::strcmp(tname, "l_out") == 0 && width == H) {
        h.insert(h.end(), d, d + width * rows);
      }
    });
    std::vector<std::int32_t> seq = prompt;
    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.Forward(prompt, false, logits, &error)) {
      std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
      return 1;
    }
    seq.push_back(Argmax(logits.data(), V));
    while (seq.size() < P + gen_tokens) {
      if (!model.Step(seq.back(), logits, &error)) {
        std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
        return 1;
      }
      seq.push_back(Argmax(logits.data(), V));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (h.size() != (seq.size() - 1) * H) {
      std::fprintf(stderr, "gemma4_mtp_test: %zu hidden rows for %zu rows\n",
                   h.size() / H, seq.size() - 1);
      return 1;
    }
    std::printf("%s: prompt %zu, generated %zu greedy tokens in %.1f s\n",
                name.c_str(), P, gen_tokens, Seconds(t0, t1));
    const gemma4::MtpTargetKv swa{
        model.KHistory(swa_block), model.VHistory(swa_block),
        c.HeadCountKv(swa_block), c.HeadDim(swa_block)};
    const gemma4::MtpTargetKv full{
        model.KHistory(full_block), model.VHistory(full_block),
        c.HeadCountKv(full_block), c.HeadDim(full_block)};
    // The last committed position of the generated run is seq.size() - 2.
    const std::size_t end = seq.size() - 1;
    std::map<std::size_t, std::vector<std::int32_t>> chains;
    auto chain = [&](std::size_t cs) -> const std::vector<std::int32_t>& {
      auto it = chains.find(cs);
      if (it != chains.end()) {
        return it->second;
      }
      std::vector<std::int32_t> out;
      std::vector<float> hin(
          h.begin() + static_cast<std::ptrdiff_t>((cs - 1) * H),
          h.begin() + static_cast<std::ptrdiff_t>(cs * H));
      std::vector<float> hout;
      std::vector<float> dl;
      std::int32_t tok = seq[cs];
      const auto s0 = std::chrono::steady_clock::now();
      for (std::uint32_t i = 0; i < depth; ++i) {
        if (!drafter.Step(tok, hin.data(), static_cast<std::uint32_t>(cs), swa,
                          full, dl, hout, &error)) {
          std::fprintf(stderr, "gemma4_mtp_test: %s\n", error.c_str());
          std::exit(1);
        }
        tok = Argmax(dl.data(), dl.size());
        out.push_back(tok);
        hin = hout;
        ++draft_steps;
      }
      draft_seconds += Seconds(s0, std::chrono::steady_clock::now());
      return chains.emplace(cs, std::move(out)).first->second;
    };
    for (std::uint32_t d = 1; d <= depth; ++d) {
      std::size_t prop = 0;
      std::size_t acc = 0;
      std::size_t cycles = 0;
      std::size_t cs = P;
      while (cs + d <= end) {
        const auto& ch = chain(cs);
        std::size_t a = 0;
        while (a < d && ch[a] == seq[cs + 1 + a]) {
          ++a;
        }
        prop += d;
        acc += a;
        ++cycles;
        cs += a + 1;
      }
      tot_prop[d] += prop;
      tot_acc[d] += acc;
      tot_cycles[d] += cycles;
      std::printf(
          "%s depth %u: proposed %zu accepted %zu rate %.2f %% tokens/cycle "
          "%.3f\n",
          name.c_str(), d, prop, acc, prop ? 100.0 * acc / prop : 0.0,
          cycles ? static_cast<double>(acc + cycles) / cycles : 0.0);
    }
  }
  std::printf("draft step %.3f s (CPU), %zu steps\n",
              draft_steps ? draft_seconds / draft_steps : 0.0, draft_steps);
  double rate_d = 0.0;
  for (std::uint32_t d = 1; d <= depth; ++d) {
    const double rate = tot_prop[d] ? 100.0 * tot_acc[d] / tot_prop[d] : 0.0;
    std::printf(
        "ALL depth %u: proposed %zu accepted %zu rate %.2f %% tokens/cycle "
        "%.3f\n",
        d, tot_prop[d], tot_acc[d], rate,
        tot_cycles[d]
            ? static_cast<double>(tot_acc[d] + tot_cycles[d]) / tot_cycles[d]
            : 0.0);
    rate_d = rate;
  }
  if (expect_rate >= 0.0) {
    const bool ok = std::fabs(rate_d - expect_rate) <= tolerance;
    std::printf(
        "RESULT %s: depth %u rate %.2f %% vs expected %.2f %% +- %.1f\n",
        ok ? "PASS" : "FAIL", depth, rate_d, expect_rate, tolerance);
    return ok ? 0 : 1;
  }
  std::printf("RESULT REPORT: no --expect-rate given\n");
  return 0;
}
