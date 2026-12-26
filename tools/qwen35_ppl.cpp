// Teacher-forced perplexity on the GPU executor, scored the
// way llama.cpp tools/perplexity/perplexity.cpp scores a chunk:
//   first = n_ctx/2
//   logits at position p (p >= first) score token p+1
//   scored count per chunk is n_ctx - first - 1
//   when tokenizer.ggml.add_bos_token is set, chunk token 0 is replaced
//   with the BOS id for the forward (the corpus token is not what is scored)
// Prints the running PPL after each chunk, which is what llama-perplexity
// prints as [1]…,[2]…. Usage: qwen35_ppl <model.gguf> <corpus.txt> [n_ctx]
// Dual mode: qwen35_ppl <model.gguf> <corpus.txt> [n_ctx] dual
// [max_chunks] [n_prefill]: per chunk, score every position through the
// decode path exactly as the gate loop does, then re-score n_prefill evenly
// spaced positions (default 32) through the pure prefill path (Reset +
// one-shot prefix prefill per position, batch >= first+1 so the F16 route
// engages), and report paired agreement. Per-position DPOS lines on stderr
// carry the paired NLLs for the d/p standard error. Tool code only.
// Prompt mode: qwen35_ppl <model.gguf> <corpus.txt> [n_ctx] prompt
// [max_chunks] [first] [more texts...]: feeds each window as one prompt,
// exactly as a server reads a prompt, and scores every row from `first` on
// (default n_ctx/2) through the model's own output head. Thousands of
// prompt-pass positions per window where dual mode has 32, so a small shift can
// be told from scatter. The last row of every window must equal the engine's
// own last logits bit for bit, or the run stops. QWEN35_PPL_NLL=FILE writes one
// line per position (text, window, position, target, nll, top token) for a
// paired comparison. Every further text is scored on its own, in the same
// process.
// QWEN35_PPL_REPLY=ROWS scores the rows from `first` on in prompt mode as a
// reply does: ROWS at a time through the check pass of drafted tokens. Every
// other pass ends with a wrong token, which is dropped again.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "tools/ppl_ref.hpp"

namespace {

double ScoreToken(std::span<const float> view,
                  superroc::tokenization::TokenId target,
                  std::size_t* argmax_hit) {
  if (view.empty() || target >= view.size() ||
      !std::all_of(view.begin(), view.end(),
                   [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("non-finite or short logits");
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
  if (argmax_hit != nullptr)
    *argmax_hit += argmax == target ? 1 : 0;
  return nll;
}

// Scored-position record shared by both paths (paired comparison).
struct ScoredPos {
  double nll = 0.0;
  double logp_true = 0.0;
  std::size_t top = 0;
};

ScoredPos ScoreView(std::span<const float> view,
                    superroc::tokenization::TokenId target) {
  if (view.empty() || target >= view.size() ||
      !std::all_of(view.begin(), view.end(),
                   [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("non-finite or short logits");
  double max_logit = -1e300;
  for (const float v : view)
    max_logit = std::max(max_logit, static_cast<double>(v));
  double sum_exp = 0.0;
  for (const float v : view)
    sum_exp += std::exp(static_cast<double>(v) - max_logit);
  const double lse = max_logit + std::log(sum_exp);
  ScoredPos out;
  out.nll = lse - static_cast<double>(view[target]);
  out.logp_true = static_cast<double>(view[target]) - lse;
  out.top = 0;
  for (std::size_t i = 1; i < view.size(); ++i)
    if (view[i] > view[out.top])
      out.top = i;
  return out;
}

void Hip(hipError_t rc, const char* what) {
  if (rc != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(rc));
}

// Logits of captured hidden rows, computed with the kernels the prompt pass
// runs on its last row: output norm, then the output head, row by row.
class PromptHead {
public:
  static constexpr std::size_t kRows = 64;
  PromptHead(superroc::hip::QwenGpuExecutor& executor, std::size_t window)
      : executor_(executor),
        hidden_(executor.GetModel().GetWeights().config.hidden_size),
        vocab_(executor.GetModel().GetWeights().config.vocab_size) {
    Hip(hipMalloc(&d_hidden_, window * hidden_ * sizeof(float)), "hidden rows");
    Hip(hipMalloc(&d_normed_, kRows * hidden_ * sizeof(float)), "normed rows");
    Hip(hipMalloc(&d_logits_, kRows * vocab_ * sizeof(float)), "logit rows");
    host_.resize(kRows * vocab_);
  }
  PromptHead(const PromptHead&) = delete;
  PromptHead& operator=(const PromptHead&) = delete;
  ~PromptHead() {
    (void)hipFree(d_hidden_);
    (void)hipFree(d_normed_);
    (void)hipFree(d_logits_);
  }
  void Load(std::span<const float> rows) {
    Hip(hipMemcpy(d_hidden_, rows.data(), rows.size_bytes(),
                  hipMemcpyHostToDevice),
        "copy hidden rows");
  }
  // Rows [first, first + count) of the loaded window; count <= kRows. One row
  // goes through the engine's one-row head. Several rows share one read of the
  // output matrix, eight at a time, which agrees with it within rounding.
  std::span<const float> Logits(std::size_t first, std::size_t count) {
    const auto& weights = executor_.GetModel().GetWeights();
    hipStream_t stream = executor_.ArenaStream();
    for (std::size_t r = 0; r < count; ++r) {
      superroc::hip::LaunchRMSNorm(
          d_hidden_ + ((first + r) * hidden_),
          static_cast<const float*>(weights.output_norm.data),
          d_normed_ + (r * hidden_), hidden_, 1e-6F, stream);
    }
    if (count == 1) {
      superroc::hip::LaunchGEMV(weights.output.data, weights.output.type,
                                d_normed_, d_logits_, vocab_, hidden_, stream);
    } else {
      for (std::size_t r = 0; r < count; r += 8) {
        superroc::hip::LaunchSharedRowsGEMV(
            weights.output.data, weights.output.type, d_normed_ + (r * hidden_),
            d_logits_ + (r * vocab_), std::min<std::size_t>(8, count - r),
            vocab_, hidden_, stream);
      }
    }
    Hip(hipMemcpyAsync(host_.data(), d_logits_, count * vocab_ * sizeof(float),
                       hipMemcpyDeviceToHost, stream),
        "copy logits");
    Hip(hipStreamSynchronize(stream), "logits");
    return {host_.data(), count * vocab_};
  }
  [[nodiscard]] std::size_t vocab() const { return vocab_; }

private:
  superroc::hip::QwenGpuExecutor& executor_;
  std::size_t hidden_;
  std::size_t vocab_;
  float* d_hidden_ = nullptr;
  float* d_normed_ = nullptr;
  float* d_logits_ = nullptr;
  std::vector<float> host_;
};

// The logits of rows [first, end) of `window` from check passes, handed on pass
// by pass as (index of the first row, logits).
template<typename Take>
void ScoreReply(superroc::hip::QwenGpuExecutor& executor,
                std::span<const superroc::tokenization::TokenId> window,
                std::size_t first, std::size_t rows, const Take& take) {
  (void)executor.ForwardPromptBatch(
      std::vector<superroc::tokenization::TokenId>(
          window.begin(), window.begin() + static_cast<std::ptrdiff_t>(first)));
  bool wrong = false;
  for (std::size_t at = first; at + 1 < window.size(); wrong = !wrong) {
    const std::size_t count = std::min(rows, window.size() - 1 - at);
    std::vector<superroc::tokenization::TokenId> tokens(
        window.begin() + static_cast<std::ptrdiff_t>(at),
        window.begin() + static_cast<std::ptrdiff_t>(at + count));
    const std::size_t kept = wrong && count > 1 ? count - 1 : count;
    if (kept != count)
      tokens.back() = tokens.back() == 0 ? 1 : 0;
    const auto position = static_cast<std::uint32_t>(at);
    executor.SaveState(position);
    (void)executor.ForwardVerificationChunk(tokens, position, true);
    const auto logits = executor.GetVerificationLogits();
    executor.FinishVerification();
    if (kept != count) {
      executor.RestoreState();
      executor.CommitVerificationChunk(std::span(tokens).first(kept), position);
    }
    take(at, logits.first(logits.size() / count * kept), kept);
    at += kept;
  }
}

struct PromptText {
  std::string file;
  std::vector<superroc::tokenization::TokenId> tokens;
};

int RunPromptMode(superroc::hip::QwenGpuExecutor& executor,
                  std::span<const PromptText> texts, std::size_t n_ctx,
                  std::size_t max_chunks, std::size_t first, bool add_bos,
                  superroc::tokenization::TokenId bos, const char* model) {
  using superroc::tools::PplRef;
  executor.SetPromptHiddenCapture(true);
  PromptHead head(executor, n_ctx);
  PplRef ref;
  ref.Open();
  std::FILE* nll_out = nullptr;
  if (const char* path = ::superroc::core::GetEnv("QWEN35_PPL_NLL");
      path != nullptr && path[0] != '\0') {
    nll_out = std::fopen(path, "w");
    if (nll_out == nullptr)
      throw std::runtime_error(std::string("cannot write ") + path);
  }
  const std::size_t scored_per = n_ctx - first - 1;
  std::size_t reply_rows = 0;
  if (const char* e = ::superroc::core::GetEnv("QWEN35_PPL_REPLY"))
    reply_rows = std::stoul(e);
  for (std::size_t text = 0; text < texts.size(); ++text) {
    const std::span<const superroc::tokenization::TokenId> tokens =
        texts[text].tokens;
    std::size_t n_chunk = tokens.size() / n_ctx;
    if (n_chunk == 0)
      throw std::runtime_error(texts[text].file +
                               " is shorter than one window");
    if (max_chunks > 0)
      n_chunk = std::min(n_chunk, max_chunks);
    double nll = 0.0;
    std::size_t scored = 0;
    std::size_t hits = 0;
    for (std::size_t chunk = 0; chunk < n_chunk; ++chunk) {
      executor.Reset();
      std::vector<superroc::tokenization::TokenId> window(
          tokens.begin() + static_cast<std::ptrdiff_t>(chunk * n_ctx),
          tokens.begin() + static_cast<std::ptrdiff_t>((chunk + 1) * n_ctx));
      if (add_bos)
        window[0] = bos;
      double prompt_s = 0;
      if (reply_rows == 0) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)executor.ForwardPromptBatch(window);
        prompt_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
        const auto last = executor.CopyLastLogits();
        const std::vector<float> engine_last(last.begin(), last.end());
        const auto rows = executor.GetPromptHiddenStates();
        if (rows.size() !=
            n_ctx * executor.GetModel().GetWeights().config.hidden_size)
          throw std::runtime_error("the prompt pass did not return every row");
        head.Load(rows);
        const auto own_last = head.Logits(n_ctx - 1, 1);
        if (!std::equal(engine_last.begin(), engine_last.end(),
                        own_last.begin(), own_last.end()))
          throw std::runtime_error("the head here differs from the engine's");
        const auto shared = head.Logits(n_ctx - 8, 8).last(head.vocab());
        for (std::size_t i = 0; i < shared.size(); ++i)
          if (!(std::fabs(shared[i] - engine_last[i]) < 0.01F))
            throw std::runtime_error(
                "the shared-rows head differs from the "
                "engine's by more than rounding");
      }

      std::vector<PplRef::Record> before;
      if (ref.On() && !ref.writing)
        before = ref.Read(scored_per);
      std::vector<ScoredPos> out(scored_per);
      std::vector<PplRef::Record> records(ref.writing ? scored_per : 0U);
      std::vector<PplRef::Shift> shifts(before.size());
      const auto score = [&](std::size_t done, std::span<const float> logits,
                             std::size_t count) {
        const std::size_t workers =
            std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2U,
                                    1U, std::min<std::size_t>(count, 16U));
        std::vector<std::exception_ptr> failed(workers);
        std::vector<std::thread> pool;
        for (std::size_t w = 0; w < workers; ++w) {
          pool.emplace_back([&, w] {
            try {
              for (std::size_t r = w; r < count; r += workers) {
                const auto view =
                    logits.subspan(r * head.vocab(), head.vocab());
                const std::size_t i = done + r;
                out[i] = ScoreView(view, window[first + i + 1]);
                if (!records.empty())
                  records[i] = PplRef::MakeRecord(view, out[i].nll);
                if (!shifts.empty())
                  shifts[i] = PplRef::Compare(view, out[i].nll, before[i]);
              }
            } catch (...) {
              failed[w] = std::current_exception();
            }
          });
        }
        for (auto& thread : pool)
          thread.join();
        for (const auto& error : failed)
          if (error)
            std::rethrow_exception(error);
      };
      if (reply_rows != 0) {
        ScoreReply(
            executor, window, first, reply_rows,
            [&](std::size_t at, std::span<const float> logits,
                std::size_t count) { score(at - first, logits, count); });
      } else {
        for (std::size_t done = 0; done < scored_per;) {
          const std::size_t count =
              std::min(PromptHead::kRows, scored_per - done);
          score(done, head.Logits(first + done, count), count);
          done += count;
        }
      }
      if (!records.empty())
        ref.Write(records);
      for (const auto& shift : shifts)
        ref.Take(shift);
      double window_nll = 0.0;
      for (std::size_t i = 0; i < scored_per; ++i) {
        window_nll += out[i].nll;
        hits += out[i].top == window[first + i + 1] ? 1U : 0U;
        if (nll_out != nullptr)
          std::fprintf(nll_out, "%zu %zu %zu %u %.9g %zu\n", text, chunk,
                       first + i, static_cast<unsigned>(window[first + i + 1]),
                       out[i].nll, out[i].top);
      }
      nll += window_nll;
      scored += scored_per;
      std::cout << "[" << (chunk + 1) << "]"
                << std::exp(nll / static_cast<double>(scored)) << ", chunk_ppl="
                << std::exp(window_nll / static_cast<double>(scored_per))
                << " prompt_s=" << prompt_s << "\n"
                << std::flush;
    }
    ref.Summary();
    std::cout << "PPL " << std::exp(nll / static_cast<double>(scored))
              << " scored_tokens=" << scored << " vocab=" << head.vocab()
              << " argmax_hits=" << hits << " n_ctx=" << n_ctx
              << " chunks=" << n_chunk << " first=" << first
              << " add_bos=" << (add_bos ? 1 : 0)
              << " mode=prompt model=" << model
              << " corpus=" << texts[text].file << "\n";
  }
  if (nll_out != nullptr && std::fclose(nll_out) != 0)
    throw std::runtime_error("write failed: QWEN35_PPL_NLL");
  ref.Report();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: qwen35_ppl <model.gguf> <corpus.txt> [n_ctx] "
                   "[dual [max_chunks [n_prefill]] | "
                   "prompt [max_chunks [first [more texts...]]]]\n";
      return 2;
    }
    const std::size_t n_ctx =
        argc > 3 ? static_cast<std::size_t>(std::stoul(argv[3])) : 4096;
    if (n_ctx < 2 || (n_ctx % 2) != 0)
      throw std::runtime_error("n_ctx must be even and at least 2");
    const std::size_t first = n_ctx / 2;
    // Mode switch. Absent (or anything but "dual") keeps the gate loop
    // below byte-identical; "dual" adds the prefill-path pass + comparison.
    const bool dual = argc > 4 && std::string(argv[4]) == "dual";
    const bool prompt = argc > 4 && std::string(argv[4]) == "prompt";
    std::size_t max_chunks = 0;
    if (argc > 5)
      max_chunks = static_cast<std::size_t>(std::stoul(argv[5]));
    std::size_t n_prefill = 32;
    if (argc > 6)
      n_prefill = static_cast<std::size_t>(std::stoul(argv[6]));
    if (dual && n_prefill == 0)
      throw std::runtime_error("n_prefill must be >= 1 in dual mode");

    std::ifstream in(argv[2]);
    if (!in)
      throw std::runtime_error(std::string("cannot open ") + argv[2]);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (owner == nullptr)
      throw std::runtime_error(error);
    bool add_bos = false;
    const char* add_bos_src = "absent-default-false";
    if (auto flag = owner->GetMetadataBool("tokenizer.ggml.add_bos_token")) {
      add_bos = *flag;
      add_bos_src = "bool";
    } else if (auto number =
                   owner->GetMetadataUint32("tokenizer.ggml.add_bos_token")) {
      add_bos = *number != 0;
      add_bos_src = "u32";
    }

    auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error, 12288);
    if (executor == nullptr)
      throw std::runtime_error(error);
    const auto bos = executor->GetTokenizer().GetBosTokenId();
    if (add_bos && bos == superroc::tokenization::kInvalidTokenId)
      throw std::runtime_error("add_bos is set but the vocab has no BOS id");
    const auto tokens = executor->GetTokenizer().Encode(text);
    std::size_t n_chunk = tokens.size() / n_ctx;
    if (n_chunk == 0)
      throw std::runtime_error("corpus is shorter than one n_ctx chunk");
    if (max_chunks > 0)
      n_chunk = std::min(n_chunk, max_chunks);
    if (prompt) {
      const std::size_t from =
          argc > 6 ? static_cast<std::size_t>(std::stoul(argv[6])) : first;
      if (from + 1 >= n_ctx)
        throw std::runtime_error("first must leave a position to score");
      std::vector<PromptText> texts;
      texts.push_back({argv[2], tokens});
      for (int i = 7; i < argc; ++i) {
        std::ifstream more(argv[i]);
        if (!more)
          throw std::runtime_error(std::string("cannot open ") + argv[i]);
        const std::string body{std::istreambuf_iterator<char>(more), {}};
        texts.push_back({argv[i], executor->GetTokenizer().Encode(body)});
      }
      return RunPromptMode(*executor, texts, n_ctx, max_chunks, from, add_bos,
                           bos, argv[1]);
    }
    std::cerr << "tokens=" << tokens.size() << " n_ctx=" << n_ctx
              << " chunks=" << n_chunk << " first=" << first
              << " add_bos=" << (add_bos ? 1 : 0) << " (" << add_bos_src
              << ") bos=" << bos << (dual ? " mode=dual" : " mode=gate")
              << "\n";

    const std::size_t scored_per = n_ctx - first - 1;
    if (dual && n_prefill > scored_per)
      throw std::runtime_error("n_prefill exceeds scored positions per chunk");

    double nll = 0.0;
    std::size_t scored = 0, argmax_hits = 0, vocab = 0;
    // Dual accumulators (paired positions only for the _p side).
    double nll_d = 0.0, nll_p = 0.0, abs_dlogp = 0.0;
    std::size_t scored_paired = 0, agree = 0, hits_d = 0, hits_p = 0;
    superroc::tools::PplRef ppl_ref;
    ppl_ref.Open();
    for (std::size_t chunk = 0; chunk < n_chunk; ++chunk) {
      executor->Reset();
      std::vector<superroc::tokenization::TokenId> window(
          tokens.begin() + static_cast<std::ptrdiff_t>(chunk * n_ctx),
          tokens.begin() + static_cast<std::ptrdiff_t>((chunk + 1) * n_ctx));
      if (add_bos)
        window[0] = bos;
      if (!dual) {
        // Phase timing on stderr only (stdout unchanged).
        const auto t0 = std::chrono::steady_clock::now();
        (void)executor->ForwardPromptBatch(
            std::span<const superroc::tokenization::TokenId>(window.data(),
                                                             first + 1));
        const auto t1 = std::chrono::steady_clock::now();
        double chunk_nll = 0.0;
        std::size_t chunk_scored = 0;
        for (std::size_t pos = first; pos + 1 < n_ctx; ++pos) {
          if (pos > first) {
            (void)executor->ForwardToken(window[pos],
                                         static_cast<std::uint32_t>(pos));
          }
          const auto view = executor->CopyLastLogits();
          vocab = view.size();
          const double one = ScoreToken(view, window[pos + 1], &argmax_hits);
          ppl_ref.Add(view, one);
          chunk_nll += one;
          nll += one;
          ++chunk_scored;
          ++scored;
        }
        const auto t2 = std::chrono::steady_clock::now();
        std::cout << "[" << (chunk + 1) << "]"
                  << std::exp(nll / static_cast<double>(scored))
                  << " chunk_ppl="
                  << std::exp(chunk_nll / static_cast<double>(chunk_scored))
                  << " chunk_scored=" << chunk_scored << "\n"
                  << std::flush;
        const double pre_s = std::chrono::duration<double>(t1 - t0).count();
        const double dec_s = std::chrono::duration<double>(t2 - t1).count();
        std::cerr << "PHASE mode=gate chunk=" << (chunk + 1)
                  << " prefill_s=" << pre_s
                  << " decode_steps=" << (chunk_scored - 1)
                  << " decode_step_s=" << dec_s << "\n";
        continue;
      }
      // Dual mode. Decode pass first: identical call sequence to the
      // gate loop (same prefill + same ForwardToken steps), so its PPL must
      // reproduce the gate number; per-position records are kept for pairing.
      std::vector<ScoredPos> dec(scored_per);
      (void)executor->ForwardPromptBatch(
          std::span<const superroc::tokenization::TokenId>(window.data(),
                                                           first + 1));
      double chunk_nll_d = 0.0;
      for (std::size_t i = 0; i < scored_per; ++i) {
        const std::size_t pos = first + i;
        if (pos > first) {
          (void)executor->ForwardToken(window[pos],
                                       static_cast<std::uint32_t>(pos));
        }
        const auto view = executor->CopyLastLogits();
        vocab = view.size();
        dec[i] = ScoreView(view, window[pos + 1]);
        chunk_nll_d += dec[i].nll;
        if ((i + 1) % 256 == 0)
          std::cerr << "chunk " << (chunk + 1) << " decode " << (i + 1) << "/"
                    << scored_per << "\n";
      }
      // Prefill pass: n_prefill evenly spaced scored positions (endpoints
      // included), each Reset + one-shot prefix prefill so every GEMM runs
      // the prefill route (batch = pos+1 >= first+1 >= 1024 keeps F16).
      double chunk_nll_p = 0.0, chunk_nll_dp = 0.0, chunk_abs = 0.0;
      std::size_t chunk_agree = 0, chunk_hits_d = 0, chunk_hits_p = 0;
      for (std::size_t j = 0; j < n_prefill; ++j) {
        const std::size_t i = (n_prefill == 1)
                                  ? scored_per / 2
                                  : (j * (scored_per - 1)) / (n_prefill - 1);
        const std::size_t pos = first + i;
        executor->Reset();
        (void)executor->ForwardPromptBatch(
            std::span<const superroc::tokenization::TokenId>(window.data(),
                                                             pos + 1));
        const auto view = executor->CopyLastLogits();
        const ScoredPos pre = ScoreView(view, window[pos + 1]);
        chunk_nll_p += pre.nll;
        nll_p += pre.nll;
        chunk_nll_dp += dec[i].nll;
        nll_d += dec[i].nll;
        chunk_abs += std::fabs(dec[i].logp_true - pre.logp_true);
        abs_dlogp += std::fabs(dec[i].logp_true - pre.logp_true);
        chunk_agree += dec[i].top == pre.top ? 1 : 0;
        agree += dec[i].top == pre.top ? 1 : 0;
        chunk_hits_d += dec[i].top == window[pos + 1] ? 1 : 0;
        hits_d += dec[i].top == window[pos + 1] ? 1 : 0;
        chunk_hits_p += pre.top == window[pos + 1] ? 1 : 0;
        hits_p += pre.top == window[pos + 1] ? 1 : 0;
        ++scored_paired;
        // Per-paired-position NLLs for the d/p standard
        // error (delta method over per-position deltas). stderr keeps the
        // DUAL/stdout contract untouched.
        std::cerr << "DPOS chunk=" << (chunk + 1) << " j=" << j
                  << " pos=" << pos << " nll_d=" << dec[i].nll
                  << " nll_p=" << pre.nll << " top_d=" << dec[i].top
                  << " top_p=" << pre.top << " target=" << window[pos + 1]
                  << "\n";
        if ((j + 1) % 8 == 0 || j + 1 == n_prefill)
          std::cerr << "chunk " << (chunk + 1) << " prefill " << (j + 1) << "/"
                    << n_prefill << "\n";
      }
      nll += chunk_nll_d;
      scored += scored_per;
      std::cout << "[dual " << (chunk + 1) << "]"
                << " ppl_decode_full="
                << std::exp(chunk_nll_d / static_cast<double>(scored_per))
                << " ppl_decode_paired="
                << std::exp(chunk_nll_dp / static_cast<double>(n_prefill))
                << " ppl_prefill="
                << std::exp(chunk_nll_p / static_cast<double>(n_prefill))
                << " paired=" << n_prefill << " agree=" << chunk_agree
                << " mean_abs_dlogp="
                << (chunk_abs / static_cast<double>(n_prefill))
                << " hits_d=" << chunk_hits_d << " hits_p=" << chunk_hits_p
                << "\n"
                << std::flush;
    }
    if (!dual) {
      ppl_ref.Report();
      std::cout << "PPL " << std::exp(nll / static_cast<double>(scored))
                << " scored_tokens=" << scored << " vocab=" << vocab
                << " argmax_hits=" << argmax_hits << " n_ctx=" << n_ctx
                << " chunks=" << n_chunk << " add_bos=" << (add_bos ? 1 : 0)
                << " model=" << argv[1] << " corpus=" << argv[2] << "\n";
      return 0;
    }
    std::cout << "DUAL ppl_decode_full="
              << std::exp(nll / static_cast<double>(scored))
              << " ppl_decode_paired="
              << std::exp(nll_d / static_cast<double>(scored_paired))
              << " ppl_prefill="
              << std::exp(nll_p / static_cast<double>(scored_paired))
              << " scored_tokens=" << scored << " paired=" << scored_paired
              << " agree=" << agree << " agree_frac="
              << (static_cast<double>(agree) /
                  static_cast<double>(scored_paired))
              << " mean_abs_dlogp="
              << (abs_dlogp / static_cast<double>(scored_paired))
              << " argmax_hits_d=" << hits_d << " argmax_hits_p=" << hits_p
              << " vocab=" << vocab << " n_ctx=" << n_ctx
              << " chunks=" << n_chunk << " add_bos=" << (add_bos ? 1 : 0)
              << " model=" << argv[1] << " corpus=" << argv[2] << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qwen35_ppl: " << e.what() << "\n";
    return 1;
  }
}
