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
//
// --step N scores the first N windows through the single-token Step path: each
// window's tokens are fed one at a time (the server's decode path), and the
// NLL of the second half is accumulated exactly as the batched path does. The
// batch path below is the default and is unchanged; the two share the window
// and scoring rule, so the only difference is how the forward pass runs.
//
// Exit: 0 ok, 2 load failed (error printed verbatim), 3 tokenization too
// short, 4 a forward pass failed. Result lines are prefixed so a log grep
// finds them.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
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
        "usage: %s <model.gguf> <text-file> [chunks=4] [ctx=512] [--step N]\n",
        argv[0]);
    return 64;
  }
  const char* model_path = argv[1];
  const char* text_path = argv[2];
  int chunks = 4;
  int ctx = 512;
  int step_windows = 0;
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
  bool file_ok = false;
  const std::string text = ReadFile(text_path, &file_ok);
  if (!file_ok) {
    std::printf("TEXT_FAIL: cannot read %s\n", text_path);
    return 3;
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

  // Exact reference tokenization: add_bos=false, parse_special=false.
  const std::vector<std::int32_t> tokens = model->tokenizer().Encode(
      text, /*add_bos=*/false, /*parse_special=*/false);
  std::printf(
      "TOKENIZE: %zu tokens, %zu bytes, add_bos=0 parse_special=0, hash=%08x\n",
      tokens.size(), text.size(), TokenIdHash(tokens));
  std::printf("TOKEN_IDS_HEAD:");
  for (std::size_t i = 0; i < tokens.size() && i < 16; ++i) {
    std::printf(" %d", tokens[i]);
  }
  std::printf("\nTOKEN_IDS_TAIL:");
  for (std::size_t i = tokens.size() > 4 ? tokens.size() - 4 : 0;
       i < tokens.size(); ++i) {
    std::printf(" %d", tokens[i]);
  }
  std::printf("\n");

  // perplexity.cpp refuses a file shorter than two windows.
  if (tokens.size() <
      static_cast<std::size_t>(2) * static_cast<std::size_t>(ctx)) {
    std::printf("TEXT_SHORT: %zu tokens < 2*ctx=%d\n", tokens.size(), 2 * ctx);
    return 3;
  }
  const int n_chunk_max =
      static_cast<int>(tokens.size() / static_cast<std::size_t>(ctx));
  const int wanted = step_windows > 0 ? step_windows : chunks;
  const int n_chunk = wanted < n_chunk_max ? wanted : n_chunk_max;
  const int first = ctx / 2;
  const int scored_per_chunk = ctx - 1 - first;
  std::printf("MODE %s\n", step_windows > 0 ? "step" : "batch");
  std::printf("WINDOWS: %d of max %d, ctx=%d, first=%d, scored_per_window=%d\n",
              n_chunk, n_chunk_max, ctx, first, scored_per_chunk);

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
  double nll = 0.0;
  std::int64_t count = 0;
  for (int i = 0; i < n_chunk; ++i) {
    const std::size_t start =
        static_cast<std::size_t>(i) * static_cast<std::size_t>(ctx);
    const std::int32_t* window = tokens.data() + start;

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
          win_nll += RowNll(step_logits.data(), vocab, window[j + 1]);
        }
      }
      std::printf(
          "WINDOW %d: start %zu first_id %d last_id %d logit_rows %d (step)\n",
          i, start, window[0], window[ctx - 1], ctx);
    } else {
      if (!model->StepBatch(window, ctx, state, logits, {}, {}, &serr)) {
        std::printf("WINDOW_FAIL at %d (start %zu): %s\n", i, start,
                    serr.c_str());
        model->DestroyState(state);
        return 4;
      }

      std::printf("WINDOW %d: start %zu first_id %d last_id %d logit_rows %d\n",
                  i, start, window[0], window[ctx - 1], ctx);
      for (int j = first; j < ctx - 1; ++j) {
        // Logits at position j predict token j+1; perplexity.cpp scores
        // tokens first+1 .. n_ctx-1, i.e. exactly these terms.
        const float* row = logits.data() + static_cast<std::size_t>(j) * vocab;
        win_nll += RowNll(row, vocab, window[j + 1]);
      }
    }
    nll += win_nll;
    count += scored_per_chunk;
    std::printf("CHUNK %d PPL %.4f  window_scored %d  cumulative PPL %.4f\n", i,
                std::exp(win_nll / scored_per_chunk), scored_per_chunk,
                std::exp(nll / static_cast<double>(count)));
  }
  model->DestroyState(state);

  const double ppl = std::exp(nll / static_cast<double>(count));
  std::printf("PPL %.4f\n", ppl);
  std::printf("SCORED %lld\n", static_cast<long long>(count));
  std::printf("TOKENS %zu\n", tokens.size());
  return 0;
}
