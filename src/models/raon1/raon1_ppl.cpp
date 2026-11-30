// raon1_ppl -- the perplexity of the ROCm engine, scored the way
// llama-perplexity scores a window (tools/perplexity/perplexity.cpp):
//   tokens  = the file's BPE ids, no BOS (the artifact's add_bos_token is 0,
//             so common_tokenize's add_bos adds nothing)
//   first   = n_ctx / 2
//   the logits at window position p (p >= first) score token p + 1
//   scored per window = n_ctx - first - 1
//   PPL = exp(sum(nll) / count) over every window, +/- the standard error of
//   the mean log-probability sqrt(var(nll_i) / (count - 1)) * PPL
// Every window starts from a reset session. By default it is fed through the
// decode step token by token (Session::Evaluate), the same path the greedy
// gates run; --batched feeds it through the batched prompt pass instead and
// scores the logits of every position. The last token of a window is
// evaluated but never scored, as in llama-perplexity.
//
// Usage:
//   raon1_ppl <model.gguf> <corpus.txt> [n_ctx=512] [n_chunks=4] [--json FILE]
//             [--batched] [--pp N]...
//
// Needs the GPU: build with ENGINE_ENABLE_HIP and run it on a free GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/engine.hpp"

namespace raon1 = superroc::models::raon1;
namespace tok = superroc::tokenization;

namespace {

int Fail(const std::string& what) {
  std::fprintf(stderr, "raon1_ppl: %s\n", what.c_str());
  return 1;
}

bool ReadFileBytes(const std::string& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }
  out->assign((std::istreambuf_iterator<char>(in)),
              std::istreambuf_iterator<char>());
  return !in.bad();
}

double NowSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// -log p(target) under one f32 logit row, accumulated in double.
double Nll(std::span<const float> logits, std::uint32_t target) {
  double max_logit = -1e300;
  for (const float v : logits) {
    max_logit = std::max(max_logit, static_cast<double>(v));
  }
  double sum_exp = 0.0;
  for (const float v : logits) {
    sum_exp += std::exp(static_cast<double>(v) - max_logit);
  }
  return max_logit + std::log(sum_exp) - static_cast<double>(logits[target]);
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (u < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", u);
      out += buf;
    } else {
      out += c;
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: raon1_ppl <model.gguf> <corpus.txt> [n_ctx=512] "
                 "[n_chunks=4] [--json FILE]\n");
    return 2;
  }
  const std::string model_path = argv[1];
  const std::string corpus_path = argv[2];
  std::uint32_t n_ctx = 512;
  int n_chunks_req = 4;
  std::string json_file;
  bool batched = false;
  std::vector<std::uint32_t> pp_sizes;
  const auto is_option = [](const char* a) {
    return std::strcmp(a, "--json") == 0 || std::strcmp(a, "--batched") == 0 ||
           std::strncmp(a, "--pp", 4) == 0;
  };
  if (argc > 3 && !is_option(argv[3])) {
    n_ctx = static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10));
  }
  if (argc > 4 && !is_option(argv[4])) {
    n_chunks_req = std::atoi(argv[4]);
  }
  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_file = argv[++i];
    } else if (std::strcmp(argv[i], "--batched") == 0) {
      batched = true;
    } else if (std::strcmp(argv[i], "--pp") == 0 && i + 1 < argc) {
      pp_sizes.push_back(
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    }
  }
  if (n_ctx < 2 || n_chunks_req < 1) {
    return Fail("n_ctx must be >= 2 and n_chunks >= 1");
  }
  if (batched) {
    // Read by the engine at run time; set before the model loads.
    ::setenv("SUPERROC_RAON_BATCHED_PREFILL", "1", 1);
  }

  std::string text;
  if (!ReadFileBytes(corpus_path, &text)) {
    return Fail("cannot read " + corpus_path);
  }

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    return Fail("cannot open " + model_path + ": " + error);
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer) {
    return Fail("cannot build the tokenizer: " + error);
  }
  tok::TokenizerOptions topt;
  topt.parse_special_tokens = true;
  topt.add_bos = tokenizer->AddBosToken();
  const std::vector<tok::TokenId> encoded = tokenizer->Encode(text, topt);
  // The batch entry points take int32 ids; the tokenizer hands back uint32.
  const std::vector<std::int32_t> tokens(encoded.begin(), encoded.end());
  const int n_chunk_max = static_cast<int>(tokens.size() / n_ctx);
  const int n_chunk = std::min(n_chunks_req, n_chunk_max);
  std::printf(
      "PPL_TOKENS %zu (file %zu bytes, n_ctx %u, windows max %d, "
      "requested %d, add_bos %d)\n",
      tokens.size(), text.size(), n_ctx, n_chunk_max, n_chunks_req,
      topt.add_bos ? 1 : 0);
  std::fflush(stdout);
  if (n_chunk < 1) {
    return Fail("the corpus tokenizes to fewer than one window");
  }

  const double load_t0 = NowSeconds();
  raon1::ModelOptions mopts;
  mopts.backend = raon1::BackendKind::kRocm;
  auto model = raon1::Model::Load(model_path, mopts, &error);
  if (!model) {
    return Fail(error);
  }
  const double load_s = NowSeconds() - load_t0;
  std::uint32_t session_ctx = n_ctx + 16;
  for (const std::uint32_t pp : pp_sizes) {
    session_ctx = std::max(session_ctx, pp + 16);
  }
  auto session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, session_ctx, &error);
  if (!session) {
    return Fail(error);
  }
  std::printf("PPL_LOAD sec %.3f resident_bytes %zu batched %d\n", load_s,
              model->ResidentBytes(), batched ? 1 : 0);
  std::fflush(stdout);

  const std::uint32_t first = n_ctx / 2;
  const std::uint32_t per_window = n_ctx - first - 1;
  double nll = 0.0;
  double nll2 = 0.0;
  std::uint64_t count = 0;
  std::vector<double> window_nll;
  std::vector<double> window_ppl;
  std::vector<double> window_seconds;
  double total_s = 0.0;
  std::printf("PPL_SCORING windows %d n_ctx %u first %u scored_per_window %u\n",
              n_chunk, n_ctx, first, per_window);
  const std::size_t vocab = model->config().vocab_size;
  std::vector<float> all_logits;
  if (batched) {
    all_logits.resize(static_cast<std::size_t>(n_ctx) * vocab);
  }
  for (int i = 0; i < n_chunk; ++i) {
    const std::size_t start = static_cast<std::size_t>(i) * n_ctx;
    session->Reset();
    double w_nll = 0.0;
    const double t0 = NowSeconds();
    if (batched) {
      // The whole window through the prompt pass, every position's logits.
      const std::span<const std::int32_t> window(tokens.data() + start, n_ctx);
      if (!session->EvaluateBatchAll(window, all_logits, &error)) {
        return Fail("window " + std::to_string(i) + ": " + error);
      }
      for (std::uint32_t j = first; j + 1 < n_ctx; ++j) {
        const std::span<const float> row(
            all_logits.data() + static_cast<std::size_t>(j) * vocab, vocab);
        const double v = Nll(row, tokens[start + j + 1]);
        nll += v;
        nll2 += v * v;
        w_nll += v;
        ++count;
      }
    } else {
      for (std::uint32_t j = 0; j < n_ctx; ++j) {
        const auto id = static_cast<std::int32_t>(tokens[start + j]);
        if (!session->Evaluate(id, &error)) {
          return Fail("window " + std::to_string(i) + " token " +
                      std::to_string(j) + ": " + error);
        }
        if (j >= first && j + 1 < n_ctx) {
          const double v = Nll(session->Logits(), tokens[start + j + 1]);
          nll += v;
          nll2 += v * v;
          w_nll += v;
          ++count;
        }
      }
    }
    const double w_s = NowSeconds() - t0;
    total_s += w_s;
    window_nll.push_back(w_nll);
    window_ppl.push_back(std::exp(w_nll / static_cast<double>(per_window)));
    window_seconds.push_back(w_s);
    // llama-perplexity's running line: the cumulative PPL after each window.
    std::printf("[%d]%.4f,", i + 1, std::exp(nll / static_cast<double>(count)));
    std::fflush(stdout);
  }
  std::printf("\n");
  for (int i = 0; i < n_chunk; ++i) {
    std::printf(
        "PPL_WINDOW %d nll %.6f count %u ppl %.4f sec %.3f tok_s %.3f\n", i,
        window_nll[i], per_window, window_ppl[i], window_seconds[i],
        static_cast<double>(n_ctx) / window_seconds[i]);
  }
  const double mean = nll / static_cast<double>(count);
  double var = nll2 / static_cast<double>(count) - mean * mean;
  const double ppl = std::exp(mean);
  const double se =
      var > 0.0 ? std::sqrt(var / static_cast<double>(count - 1)) * ppl : 0.0;
  const double tok_s =
      total_s > 0.0 ? static_cast<double>(n_ctx) * n_chunk / total_s : 0.0;
  std::printf("Final estimate: PPL = %.4f +/- %.5f\n", ppl, se);
  std::printf(
      "PPL_FINAL ppl %.6f se %.6f scored %llu windows %d n_ctx %u "
      "tokens %zu step_tok_s %.3f load_s %.3f resident_bytes %zu "
      "batched %d\n",
      ppl, se, static_cast<unsigned long long>(count), n_chunk, n_ctx,
      tokens.size(), tok_s, load_s, model->ResidentBytes(), batched ? 1 : 0);

  // ---- prompt pass: N corpus tokens from a reset session, tokens/s ----
  for (const std::uint32_t pp : pp_sizes) {
    if (static_cast<std::size_t>(pp) > tokens.size()) {
      return Fail("--pp " + std::to_string(pp) + " exceeds the corpus");
    }
    session->Reset();
    const std::span<const std::int32_t> prompt(tokens.data(), pp);
    // One warm pass so the lazily created scratch is not in the timing.
    if (!session->EvaluateBatch(prompt, &error)) {
      return Fail("pp warm-up: " + error);
    }
    session->Reset();
    const double t0 = NowSeconds();
    if (!session->EvaluateBatch(prompt, &error)) {
      return Fail("pp " + std::to_string(pp) + ": " + error);
    }
    const double s = NowSeconds() - t0;
    std::printf(
        "PREFILL_TOK_S pp %u %.3f (%.3f s, batched %d, state_bytes %zu)\n", pp,
        s > 0.0 ? static_cast<double>(pp) / s : 0.0, s, batched ? 1 : 0,
        session->AllocatedBytes());
    std::fflush(stdout);
  }

  if (!json_file.empty()) {
    std::FILE* jf = std::fopen(json_file.c_str(), "w");
    if (jf == nullptr) {
      return Fail("cannot write " + json_file);
    }
    std::fprintf(jf, "{\n");
    std::fprintf(jf, "  \"model\": \"%s\",\n", JsonEscape(model_path).c_str());
    std::fprintf(jf, "  \"corpus\": \"%s\",\n",
                 JsonEscape(corpus_path).c_str());
    std::fprintf(jf, "  \"n_ctx\": %u,\n", n_ctx);
    std::fprintf(jf, "  \"first\": %u,\n", first);
    std::fprintf(jf, "  \"windows\": %d,\n", n_chunk);
    std::fprintf(jf, "  \"windows_max\": %d,\n", n_chunk_max);
    std::fprintf(jf, "  \"tokens\": %zu,\n", tokens.size());
    std::fprintf(jf, "  \"scored\": %llu,\n",
                 static_cast<unsigned long long>(count));
    std::fprintf(jf, "  \"nll_sum\": %.9f,\n", nll);
    std::fprintf(jf, "  \"ppl\": %.9f,\n", ppl);
    std::fprintf(jf, "  \"ppl_se\": %.9f,\n", se);
    std::fprintf(jf, "  \"step_tok_s\": %.3f,\n", tok_s);
    std::fprintf(jf, "  \"load_seconds\": %.3f,\n", load_s);
    std::fprintf(jf, "  \"resident_bytes\": %zu,\n", model->ResidentBytes());
    std::fprintf(jf, "  \"window_nll\": [");
    for (int i = 0; i < n_chunk; ++i) {
      std::fprintf(jf, "%s%.9f", i ? ", " : "", window_nll[i]);
    }
    std::fprintf(jf, "],\n  \"window_ppl\": [");
    for (int i = 0; i < n_chunk; ++i) {
      std::fprintf(jf, "%s%.9f", i ? ", " : "", window_ppl[i]);
    }
    std::fprintf(jf, "]\n}\n");
    std::fclose(jf);
    std::printf("JSON %s\n", json_file.c_str());
  }
  return 0;
}
