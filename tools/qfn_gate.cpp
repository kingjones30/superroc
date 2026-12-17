// In-turn window perplexity and top-1 agreement.
//
// Usage: qfn_gate <model.gguf> <corpus.txt> <window> <max_windows> <nll_out>
// Each window is the chat prefix plus the next non-overlapping corpus slice.
// The second half is scored with a sync of the first part, then prompt passes
// (Session::PrefillLogits). Only corpus targets in that half are written.
// QFN_GATE_PASS is the prompt-pass row count (default 1024, allowed 256..1024).
// QFN_GATE_ONEPASS=1 scores that half from one prompt pass of the whole window.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "tools/ppl_ref.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace {

struct TokenScore {
  double nll;
  std::size_t argmax;
};

TokenScore ScoreToken(std::span<const float> view, std::int32_t target,
                       std::size_t* argmax_hits) {
  if (view.empty() ||
      !std::all_of(view.begin(), view.end(),
                   [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("non-finite logits");
  if (target < 0 || static_cast<std::size_t>(target) >= view.size())
    throw std::runtime_error("target token outside vocab");
  double max_logit = -1e300;
  for (const float v : view)
    max_logit = std::max(max_logit, static_cast<double>(v));
  double sum_exp = 0.0;
  for (const float v : view)
    sum_exp += std::exp(static_cast<double>(v) - max_logit);
  const double nll =
      max_logit + std::log(sum_exp) - static_cast<double>(view[target]);
  std::size_t argmax = 0;
  for (std::size_t i = 1; i < view.size(); ++i)
    if (view[i] > view[argmax])
      argmax = i;
  *argmax_hits += argmax == static_cast<std::size_t>(target);
  return TokenScore{nll, argmax};
}

constexpr char kTurnPrefix[] =
    "<|im_start|>user\nContinue this document.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n";

std::uint32_t PassRows() {
  const char* env = std::getenv("QFN_GATE_PASS");
  if (env == nullptr || env[0] == '\0')
    return 1024;
  const unsigned long value = std::stoul(env);
  if (value < 256 || value > 1024)
    throw std::runtime_error("QFN_GATE_PASS must be 256..1024");
  return static_cast<std::uint32_t>(value);
}

bool OnePass() {
  const char* env = std::getenv("QFN_GATE_ONEPASS");
  return env != nullptr && std::string_view(env) == "1";
}

std::vector<std::int32_t> EncodeIds(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    std::string_view text, bool add_bos, bool parse_special) {
  superroc::tokenization::TokenizerOptions opt;
  opt.add_bos = add_bos;
  opt.add_eos = false;
  opt.parse_special_tokens = parse_special;
  const auto encoded = tokenizer.Encode(text, opt);
  std::vector<std::int32_t> ids;
  ids.reserve(encoded.size());
  for (const auto id : encoded)
    ids.push_back(static_cast<std::int32_t>(id));
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 6) {
      std::cerr << "usage: qfn_gate <model.gguf> <corpus.txt> <window> "
                   "<max_windows> <nll_out>\n";
      return 2;
    }
    const std::uint32_t window =
        static_cast<std::uint32_t>(std::stoul(argv[3]));
    const std::uint32_t max_windows =
        static_cast<std::uint32_t>(std::stoul(argv[4]));
    const std::uint32_t pass_rows = PassRows();
    const bool one_pass = OnePass();
    if (window < 2)
      throw std::runtime_error("window must be >= 2");

    std::ifstream in(argv[2]);
    if (!in)
      throw std::runtime_error(std::string("cannot open ") + argv[2]);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    std::string error;
    auto reader = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (reader == nullptr)
      throw std::runtime_error(error);
    const bool add_bos =
        reader->GetMetadataBool("tokenizer.ggml.add_bos_token").value_or(false);
    reader.reset();

    namespace qfn = superroc::models::qwen38_flash_next;
    auto model = qfn::Model::Load(
        argv[1],
        qfn::ModelOptions{.max_context = window,
                          .max_logit_rows = one_pass ? window : pass_rows},
        &error);
    if (model == nullptr)
      throw std::runtime_error(error);

    const std::vector<std::int32_t> prefix =
        EncodeIds(model->tokenizer(), kTurnPrefix, false, true);
    const std::vector<std::int32_t> tokens =
        EncodeIds(model->tokenizer(), text, add_bos, false);
    if (prefix.empty() || prefix.size() >= window)
      throw std::runtime_error("chat prefix does not fit in the window");
    const std::size_t prefix_len = prefix.size();
    const std::size_t corpus_per =
        static_cast<std::size_t>(window) - prefix_len;
    const std::size_t first = static_cast<std::size_t>(window) / 2;
    // Targets first+1 .. window-1 are the second half. Keep the ones whose
    // target index falls in the corpus slice.
    const std::size_t score_from = std::max(first + 1, prefix_len);
    if (score_from >= window)
      throw std::runtime_error("no corpus rows in the second half");
    const std::size_t scored_per =
        static_cast<std::size_t>(window) - score_from;

    std::size_t n_win = tokens.size() / corpus_per;
    if (max_windows > 0)
      n_win = std::min(n_win, static_cast<std::size_t>(max_windows));
    if (n_win == 0)
      throw std::runtime_error(
          "corpus tokenizes to fewer than one window (got " +
          std::to_string(tokens.size()) + " tokens, need " +
          std::to_string(corpus_per) + ")");
    std::cerr << "tokens=" << tokens.size() << " prefix=" << prefix_len
              << " window=" << window << " corpus_per=" << corpus_per
              << " windows=" << n_win << " pass=";
    if (one_pass)
      std::cerr << "onepass";
    else
      std::cerr << pass_rows;
    std::cerr << " scored_per=" << scored_per
              << " add_bos=" << (add_bos ? 1 : 0) << "\n";

    auto session = model->CreateSession(
        superroc::core::SessionMode::kAutoregressive, window, &error);
    if (session == nullptr)
      throw std::runtime_error(error);

    superroc::tools::PplRef ppl_ref;
    ppl_ref.Open();
    double nll = 0.0;
    std::size_t count = 0;
    std::size_t argmax_hits = 0;
    std::FILE* nll_out = std::fopen(argv[5], "w");
    if (nll_out == nullptr)
      throw std::runtime_error(std::string("cannot write ") + argv[5]);

    for (std::size_t window_i = 0; window_i < n_win; ++window_i) {
      const std::size_t start = window_i * corpus_per;
      std::vector<std::int32_t> seen;
      seen.reserve(window);
      seen.insert(seen.end(), prefix.begin(), prefix.end());
      seen.insert(seen.end(),
                  tokens.begin() + static_cast<std::ptrdiff_t>(start),
                  tokens.begin() +
                      static_cast<std::ptrdiff_t>(start + corpus_per));
      if (seen.size() != window)
        throw std::runtime_error("window length mismatch");

      session->Reset();

      double chunk_nll = 0.0;
      std::size_t chunk_scored = 0;
      std::size_t chunk_hits = 0;
      auto take_view = [&](std::span<const float> view,
                           std::size_t target_index) {
        if (target_index < prefix_len)
          return;
        const std::int32_t target = seen[target_index];
        const TokenScore scored = ScoreToken(view, target, &chunk_hits);
        if (std::fprintf(nll_out, "%zu %zu %d %.17g %zu\n", window_i,
                         chunk_scored, static_cast<int>(target), scored.nll,
                         scored.argmax) < 0 ||
            std::fflush(nll_out) != 0)
          throw std::runtime_error("write failed: nll_out");
        ppl_ref.Add(view, scored.nll);
        chunk_nll += scored.nll;
        ++chunk_scored;
        if ((count + chunk_scored) % 256 == 0)
          std::cerr << "window " << (window_i + 1) << " scored "
                    << (count + chunk_scored) << "\n";
      };

      if (one_pass) {
        std::vector<float> rows(static_cast<std::size_t>(window) *
                                model->VocabSize());
        if (!session->PrefillLogits(std::span<const std::int32_t>(seen),
                                    window, rows, &error))
          throw std::runtime_error("prompt pass failed: " + error);
        for (std::size_t r = first; r + 1 < window; ++r)
          take_view(std::span<const float>(rows).subspan(
                        r * model->VocabSize(), model->VocabSize()),
                    r + 1);
      } else {
        if (!session->Sync(
                std::span<const std::int32_t>(seen).subspan(0, first + 1),
                &error))
          throw std::runtime_error("window prefill failed: " + error);
        take_view(session->Logits(), first + 1);
        std::vector<float> rows;
        for (std::size_t pos = first + 1; pos + 1 < window;) {
          const auto w = static_cast<std::uint32_t>(
              std::min<std::size_t>(pass_rows, window - 1 - pos));
          rows.resize(static_cast<std::size_t>(w) * model->VocabSize());
          if (!session->PrefillLogits(
                  std::span<const std::int32_t>(seen).subspan(pos, w), w, rows,
                  &error))
            throw std::runtime_error("prompt pass failed: " + error);
          for (std::uint32_t r = 0; r < w; ++r)
            take_view(std::span<const float>(rows).subspan(
                          static_cast<std::size_t>(r) * model->VocabSize(),
                          model->VocabSize()),
                      pos + r + 1);
          pos += w;
        }
      }
      if (chunk_scored != scored_per)
        throw std::runtime_error(
            "window scored " + std::to_string(chunk_scored) +
            " tokens, expected " + std::to_string(scored_per));
      const std::size_t consumed_expect =
          one_pass ? static_cast<std::size_t>(window)
                   : static_cast<std::size_t>(window) - 1;
      if (session->Tokens().size() != consumed_expect)
        throw std::runtime_error(
            "window consumed " + std::to_string(session->Tokens().size()) +
            " tokens, expected " + std::to_string(consumed_expect));
      nll += chunk_nll;
      count += chunk_scored;
      argmax_hits += chunk_hits;
      const double ppl_chunk =
          std::exp(chunk_nll / static_cast<double>(chunk_scored));
      std::cerr << "window=" << (window_i + 1) << " scored=" << chunk_scored
                << " nll=" << chunk_nll << " ppl=" << ppl_chunk
                << " argmax_hits=" << chunk_hits << "\n";
    }
    if (nll_out != nullptr) {
      const bool write_error = std::ferror(nll_out) != 0;
      if (std::fclose(nll_out) != 0 || write_error)
        throw std::runtime_error("write failed: nll_out");
      nll_out = nullptr;
    }
    ppl_ref.Report();
    const double ppl = std::exp(nll / static_cast<double>(count));
    const double top1 =
        100.0 * static_cast<double>(argmax_hits) / static_cast<double>(count);
    std::printf(
        "GATE window=%u windows=%zu scored=%zu ppl=%.17g top1=%zu/%zu %.6f%%\n",
        window, n_win, count, ppl, argmax_hits, count, top1);
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qfn_gate: " << e.what() << "\n";
    return 1;
  }
}
