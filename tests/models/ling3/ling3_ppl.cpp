// ling3_ppl.cpp -- Super ROC perplexity over a text file, using the window
// rule of llama.cpp's tools/perplexity/perplexity.cpp (the default stride=0
// path), so the two numbers are comparable:
//
//   * the file is tokenized ONCE with the engine's Ling tokenizer, with
//     add_bos = false and parse_special = false. llama-perplexity calls
//     common_tokenize(ctx, prompt, /*add_special=*/true,
//     /*parse_special=*/false); this artifact declares
//     tokenizer.ggml.add_bos_token = false, so add_special inserts nothing. No
//     BOS is forced on any chunk either (perplexity.cpp only substitutes BOS
//     when add_bos is true).
//   * the first `chunks` NON-OVERLAPPING windows of `ctx` tokens are run
//     (start = i * ctx, exactly like perplexity.cpp's `start = i * n_ctx`).
//   * each window scores tokens at positions ctx/2 + 1 .. ctx - 1 from the
//     logits at positions ctx/2 .. ctx - 2: ctx/2 - 1 NLL terms, the
//     "second half of the window" rule (perplexity.cpp: first = n_ctx/2;
//     process_logits over n_ctx - 1 - first tokens).
//
// The ROCm batched path returns every position's logits when the out span is
// n * vocab and LING3_BATCH_ALL_LOGITS=1 was set before state creation. This
// tool sets that variable itself, before Model::Load, so a plain invocation
// gives the same all-position representation llama_decode produces for the
// reference.
//
//   ling3_ppl <model.gguf> <text-file> [chunks=4] [ctx=512] [--step N]
//             [--pass N[,N...]] [--turn]
//
// Several texts, joined by commas in place of <text-file>, give `chunks`
// windows each on the one loaded model and a TEXT line with the perplexity of
// each.
//
// --turn puts every window into the model's own turn: its first tokens are the
// chat form around a short request and the text is the reply. The scored half
// is text either way.
//
// --skip N leaves out the first N windows of every text. --nll FILE writes one
// line per scored token: pass, window, position, token, negative log
// probability; two runs are compared position by position with it.
//
// --step N scores the first N windows through the single-token Step path: each
// window's tokens are fed one at a time (the server's decode path), and the
// NLL of the second half is accumulated exactly as the batched path does. The
// batch path below is the default and is unchanged; the two share the window
// and scoring rule, so the only difference is how the forward pass runs.
//
// --pass N,... reads every window in passes of N tokens, as the server reads a
// prompt, and scores all windows once per entry on the one loaded model
// (default: a window is one pass).
//
// Exit: 0 ok, 2 load failed (error printed verbatim), 3 tokenization too
// short, 4 a forward pass failed. Result lines are prefixed so a log grep
// finds them.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <string>
#include <vector>

#include "src/models/ling3/engine.hpp"

namespace l3 = ::superroc::models::ling3;

namespace {

std::string ReadFile(const char* path, bool* ok) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *ok = false;
    return {};
  }
  std::string data((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  *ok = in.good() || in.eof();
  return data;
}

// FNV-1a over the token ids as little-endian int32, so two runs (or two
// tokenizers) can be compared without dumping thousands of ids.
std::uint32_t TokenIdHash(const std::vector<std::int32_t>& ids) {
  std::uint32_t h = 2166136261u;
  for (std::int32_t id : ids) {
    const std::uint32_t v = static_cast<std::uint32_t>(id);
    for (int b = 0; b < 4; ++b) {
      h ^= (v >> (8 * b)) & 0xFFu;
      h *= 16777619u;
    }
  }
  return h;
}

// -log P(target) from one row of raw logits, the same reduction
// llama.cpp's log_softmax() performs (max subtraction for stability).
double RowNll(const float* row, std::size_t vocab, std::int32_t target) {
  float max_logit = row[0];
  for (std::size_t i = 1; i < vocab; ++i) {
    if (row[i] > max_logit) {
      max_logit = row[i];
    }
  }
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    sum_exp += std::exp(static_cast<double>(row[i] - max_logit));
  }
  return static_cast<double>(max_logit) + std::log(sum_exp) -
         static_cast<double>(row[static_cast<std::size_t>(target)]);
}

}  // namespace

int main(int argc, char** argv) {
  std::setbuf(stdout, nullptr);
  if (argc < 3) {
    std::printf(
        "usage: %s <model.gguf> <text-file> [chunks=4] [ctx=512] [--step N] "
        "[--pass N[,N...]] [--turn] [--skip N] [--nll FILE]\n",
        argv[0]);
    return 64;
  }
  const char* model_path = argv[1];
  const char* text_path = argv[2];
  int chunks = 4;
  int ctx = 512;
  int step_windows = 0;
  bool in_turn = false;
  int skip = 0;
  const char* nll_path = nullptr;
  std::vector<int> passes;
  {
    std::vector<const char*> positional;
    for (int i = 3; i < argc; ++i) {
      if (std::strcmp(argv[i], "--step") == 0) {
        if (i + 1 >= argc) {
          std::printf("BAD_ARGS: --step needs a window count\n");
          return 64;
        }
        step_windows = std::atoi(argv[++i]);
        if (step_windows < 1) {
          std::printf("BAD_ARGS: --step %d (needs >= 1)\n", step_windows);
          return 64;
        }
      } else if (std::strcmp(argv[i], "--pass") == 0 && i + 1 < argc) {
        for (const char* at = argv[++i]; *at != '\0';) {
          char* end = nullptr;
          const long rows = std::strtol(at, &end, 10);
          if (end == at || rows < 1 || (*end != '\0' && *end != ',')) {
            std::printf("BAD_ARGS: --pass %s\n", argv[i]);
            return 64;
          }
          passes.push_back(static_cast<int>(rows));
          at = *end == ',' ? end + 1 : end;
        }
      } else if (std::strcmp(argv[i], "--turn") == 0) {
        in_turn = true;
      } else if (std::strcmp(argv[i], "--skip") == 0 && i + 1 < argc) {
        skip = std::max(0, std::atoi(argv[++i]));
      } else if (std::strcmp(argv[i], "--nll") == 0 && i + 1 < argc) {
        nll_path = argv[++i];
      } else {
        positional.push_back(argv[i]);
      }
    }
    if (!positional.empty())
      chunks = std::atoi(positional[0]);
    if (positional.size() > 1)
      ctx = std::atoi(positional[1]);
  }
  if (chunks < 1 || ctx < 4 || (ctx % 2) != 0) {
    std::printf("BAD_ARGS: chunks=%d ctx=%d (ctx must be even and >= 4)\n",
                chunks, ctx);
    return 64;
  }

  // Read before the model load so an unreadable file fails cheaply.
  std::vector<std::string> names;
  std::vector<std::string> texts;
  for (const std::string paths = text_path;
       const auto part : std::views::split(paths, ',')) {
    names.emplace_back(part.begin(), part.end());
    bool file_ok = false;
    texts.push_back(ReadFile(names.back().c_str(), &file_ok));
    if (!file_ok) {
      std::printf("TEXT_FAIL: cannot read %s\n", names.back().c_str());
      return 3;
    }
  }

  // BatchBufs allocates the chunk-sized all-position logits buffer only when
  // this is set at state creation (rocm_backend.cpp BatchAllLogits()).
  setenv("LING3_BATCH_ALL_LOGITS", "1", 1);

  l3::ModelOptions opt;
  opt.max_context = static_cast<std::uint32_t>(ctx);
  opt.backend = l3::BackendKind::kRocm;
  opt.prefill_batch = 1;
  opt.stream_experts = false;

  std::string err;
  auto model = l3::Model::Load(model_path, opt, &err);
  if (!model) {
    std::printf("LOAD_FAIL: %s\n", err.c_str());
    return 2;
  }
  const l3::Config& c = model->config();
  const std::size_t vocab = static_cast<std::size_t>(c.vocab_size);
  std::printf(
      "LOAD_OK: layers %u (+%u MTP), hidden %u, vocab %zu, resident %.2f GiB\n",
      c.num_layers, c.nextn_layers, c.hidden_size, vocab,
      static_cast<double>(model->ResidentBytes()) / (1u << 30));

  // Exact reference tokenization: add_bos=false, parse_special=false. Of each
  // text the whole windows that are scored are kept, one text after the other.
  const int wanted = step_windows > 0 ? step_windows : chunks;
  std::vector<std::int32_t> tokens;
  std::vector<int> windows;
  for (std::size_t t = 0; t < texts.size(); ++t) {
    const std::vector<std::int32_t> ids = model->tokenizer().Encode(
        texts[t], /*add_bos=*/false, /*parse_special=*/false);
    std::printf("TOKENIZE %s: %zu tokens, %zu bytes, hash=%08x\n",
                names[t].c_str(), ids.size(), texts[t].size(),
                TokenIdHash(ids));
    // perplexity.cpp refuses a file shorter than two windows.
    if (ids.size() / 2 < static_cast<std::size_t>(ctx)) {
      std::printf("TEXT_SHORT: %zu tokens < 2*ctx=%d\n", ids.size(), 2 * ctx);
      return 3;
    }
    const int whole =
        static_cast<int>(ids.size() / static_cast<std::size_t>(ctx));
    if (skip >= whole) {
      std::printf("TEXT_SHORT: %d windows, %d left out\n", whole, skip);
      return 3;
    }
    windows.push_back(std::min(wanted, whole - skip));
    const auto from = ids.begin() + static_cast<std::ptrdiff_t>(skip) * ctx;
    tokens.insert(tokens.end(), from,
                  from + static_cast<std::ptrdiff_t>(windows.back()) * ctx);
  }
  const int n_chunk = std::accumulate(windows.begin(), windows.end(), 0);
  const int first = ctx / 2;
  const int scored_per_chunk = ctx - 1 - first;
  std::vector<std::int32_t> turn;
  if (in_turn) {
    turn = model->tokenizer().Encode(
        "<role>SYSTEM</role>\ndetailed thinking off<|role_end|>"
        "<role>HUMAN</role>Write the text.<|role_end|>"
        "<role>ASSISTANT</role>\n<think></think>",
        /*add_bos=*/false, /*parse_special=*/true);
    if (turn.size() >= static_cast<std::size_t>(first)) {
      std::printf("BAD_ARGS: ctx=%d is too short for --turn\n", ctx);
      return 64;
    }
  }
  std::printf("MODE %s, %zu tokens of chat form\n",
              step_windows > 0 ? "step" : "batch", turn.size());
  std::printf("WINDOWS: %d, ctx=%d, first=%d, scored_per_window=%d\n", n_chunk,
              ctx, first, scored_per_chunk);

  std::unique_ptr<std::FILE, int (*)(std::FILE*)> nll_file(
      nll_path != nullptr ? std::fopen(nll_path, "w") : nullptr, &std::fclose);
  if (nll_path != nullptr && nll_file == nullptr) {
    std::printf("NLL_FAIL: cannot write %s\n", nll_path);
    return 3;
  }
  std::string serr;
  void* state = model->NewState(&serr);
  if (state == nullptr) {
    std::printf("STATE_FAIL: %s\n", serr.c_str());
    return 4;
  }

  // One row per position, n * vocab floats.
  std::vector<float> logits(static_cast<std::size_t>(ctx) * vocab);
  // The Step path needs one position's logits at a time.
  std::vector<float> step_logits(vocab);
  if (passes.empty() || step_windows > 0)
    passes.assign(1, ctx);
  for (const int pass : passes) {
    std::printf("PASS %d\n", pass);
    double nll = 0.0;
    std::int64_t count = 0;
    std::vector<double> window_nll;
    for (int i = 0; i < n_chunk; ++i) {
      const std::size_t start =
          static_cast<std::size_t>(i) * static_cast<std::size_t>(ctx);
      std::vector<std::int32_t> ids(
          tokens.begin() + static_cast<std::ptrdiff_t>(start),
          tokens.begin() + static_cast<std::ptrdiff_t>(start) + ctx);
      std::copy(turn.begin(), turn.end(), ids.begin());
      const std::int32_t* window = ids.data();

      model->ResetState(state);
      double win_nll = 0.0;
      if (step_windows > 0) {
        // Single-token Step path: the server's decode arithmetic. Position j's
        // logits are produced by feeding window token j; the scored terms are
        // the same first+1 .. ctx-1 as the batch path.
        for (int j = 0; j < ctx; ++j) {
          if (!model->Step(window[j], state, step_logits, &serr)) {
            std::printf("STEP_FAIL at %d pos %d (start %zu): %s\n", i, j, start,
                        serr.c_str());
            model->DestroyState(state);
            return 4;
          }
          if (j >= first && j < ctx - 1) {
            const double one = RowNll(step_logits.data(), vocab, window[j + 1]);
            win_nll += one;
            if (nll_file != nullptr)
              std::fprintf(nll_file.get(), "0 %d %d %d %.9g\n", i, j,
                           window[j + 1], one);
          }
        }
        std::printf(
            "WINDOW %d: start %zu first_id %d last_id %d logit_rows %d "
            "(step)\n",
            i, start, window[0], window[ctx - 1], ctx);
      } else {
        for (int at = 0; at < ctx; at += pass) {
          const int rows = std::min(pass, ctx - at);
          if (!model->StepBatch(
                  window + at, rows, state,
                  std::span<float>(
                      logits.data() + static_cast<std::size_t>(at) * vocab,
                      static_cast<std::size_t>(rows) * vocab),
                  {}, {}, &serr)) {
            std::printf("WINDOW_FAIL at %d (start %zu + %d): %s\n", i, start,
                        at, serr.c_str());
            model->DestroyState(state);
            return 4;
          }
        }

        std::printf(
            "WINDOW %d: start %zu first_id %d last_id %d logit_rows %d\n", i,
            start, window[0], window[ctx - 1], ctx);
        for (int j = first; j < ctx - 1; ++j) {
          // Logits at position j predict token j+1; perplexity.cpp scores
          // tokens first+1 .. n_ctx-1, i.e. exactly these terms.
          const float* row =
              logits.data() + static_cast<std::size_t>(j) * vocab;
          const double one = RowNll(row, vocab, window[j + 1]);
          win_nll += one;
          if (nll_file != nullptr)
            std::fprintf(nll_file.get(), "%d %d %d %d %.9g\n", pass, i, j,
                         window[j + 1], one);
        }
      }
      nll += win_nll;
      window_nll.push_back(win_nll);
      count += scored_per_chunk;
      std::printf("CHUNK %d PPL %.4f  window_scored %d  cumulative PPL %.4f\n",
                  i, std::exp(win_nll / scored_per_chunk), scored_per_chunk,
                  std::exp(nll / static_cast<double>(count)));
    }
    for (std::size_t t = 0, at = 0; t < windows.size();
         at += static_cast<std::size_t>(windows[t++])) {
      const auto from = window_nll.begin() + static_cast<std::ptrdiff_t>(at);
      std::printf("TEXT %s PPL %.5f\n", names[t].c_str(),
                  std::exp(std::accumulate(from, from + windows[t], 0.0) /
                           (scored_per_chunk * windows[t])));
    }
    std::printf("PPL %.4f\n", std::exp(nll / static_cast<double>(count)));
    std::printf("SCORED %lld\n", static_cast<long long>(count));
  }
  model->DestroyState(state);
  std::printf("TOKENS %zu\n", tokens.size());
  return 0;
}
