// North Mini Code (cohere2moe) stage-1 forward checks. All inputs are
// token-id files (one id per line, or comma separated), so the numbers do
// not depend on the serving tokenizer (stage 2).
// Usage:
//   north_forward <model.gguf> ppl-decode <ids.txt> [n_ctx] [first]
//   north_forward <model.gguf> ppl-batch <ids.txt> [n_ctx] [first]
//   north_forward <model.gguf> greedy <prompt.txt> <n_gen> [batch]
//   north_forward <model.gguf> agree <prompt.txt> <ref.txt>
//   north_forward <model.gguf> verify <prompt.txt> <width> <positions>
//   north_forward <model.gguf> snapshot <prompt.txt> <split> <n_gen>
//   north_forward <model.gguf> topk <prompt.txt> <n_positions>
//   north_forward <model.gguf> ppl-prefill <ids.txt> [n_ctx] [first]
//   north_forward <model.gguf> prefill-logits <ids.txt> <n> <out.bin>
//   north_forward <model.gguf> taps <ids.txt> <n> <out.bin>
// ppl-prefill scores through ForwardPromptBatch (the prompt route the
// SUPERROC_NORTH_PREFILL_ROWS switch selects); prefill-logits writes the
// per-row logits of the first n prompt rows (batched route via row
// materialisation, rows route via the verification logits); taps writes
// the [n][5][hidden] drafter tap capture (layers 2, 13, 24, 35, 46).
// SUPERROC_NORTH_DUMP=<file> also writes every scored position's argmax
// and loss; the results with and without it must agree.
#include <algorithm>
#include <array>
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
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using Token = superroc::tokenization::TokenId;

std::vector<Token> ReadIds(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();
  for (char& c : text) {
    if (c == ',' || c == '\n' || c == '\r' || c == '\t') {
      c = ' ';
    }
  }
  std::stringstream stream(text);
  std::vector<Token> ids;
  std::string word;
  while (stream >> word) {
    ids.push_back(static_cast<Token>(std::stoul(word)));
  }
  if (ids.empty()) {
    throw std::runtime_error("no token ids in " + path);
  }
  return ids;
}

double TokenNll(std::span<const float> logits, std::uint32_t target) {
  if (target >= logits.size()) {
    throw std::runtime_error("target outside the vocabulary");
  }
  double max_logit = -1.0e300;
  for (const float value : logits) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("non-finite logit");
    }
    max_logit = std::max(max_logit, static_cast<double>(value));
  }
  double sum_exp = 0.0;
  for (const float value : logits) {
    sum_exp += std::exp(static_cast<double>(value) - max_logit);
  }
  return (max_logit + std::log(sum_exp)) -
         static_cast<double>(logits[target]);
}

std::size_t Argmax(std::span<const float> values) {
  return static_cast<std::size_t>(
      std::max_element(values.begin(), values.end()) - values.begin());
}

std::unique_ptr<superroc::hip::QwenGpuExecutor> MakeExecutor(
    const char* model, std::uint32_t max_context) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(model, &error);
  if (owner == nullptr) {
    throw std::runtime_error(error);
  }
  superroc::hip::QwenExecutionPolicy policy;
  policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
  policy.fuse_qk_norm_rope_kv = false;
  policy.glimmer_fp16_kv = true;
  auto executor = superroc::hip::QwenGpuExecutor::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error, max_context, policy);
  if (executor == nullptr) {
    throw std::runtime_error(error);
  }
  return executor;
}

std::ofstream& DumpFile() {
  static std::ofstream out = [] {
    std::ofstream file;
    if (const char* path = std::getenv("SUPERROC_NORTH_DUMP")) {
      file.open(path);
    }
    return file;
  }();
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 4) {
      std::cerr << "usage: north_forward <model> <mode> <ids> [args]\n";
      return 2;
    }
    const std::string mode = argv[2];
    const auto ids = ReadIds(argv[3]);

    if (mode == "ppl-decode" || mode == "ppl-batch") {
      const std::uint32_t n_ctx =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 512;
      const std::uint32_t first =
          argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5]))
                   : n_ctx / 2;
      if (ids.size() < n_ctx) {
        throw std::runtime_error("ids shorter than one chunk");
      }
      auto executor = MakeExecutor(argv[1], n_ctx);
      double sum_nll = 0.0;
      std::size_t count = 0;
      executor->Reset();
      if (mode == "ppl-decode") {
        for (std::uint32_t pos = 0; pos + 1 < n_ctx; ++pos) {
          const bool score = pos >= first;
          (void)executor->ForwardToken(ids[pos], pos, true);
          if (score) {
            const auto logits = executor->CopyLastLogits();
            const double nll = TokenNll(logits, ids[pos + 1]);
            sum_nll += nll;
            ++count;
            if (DumpFile().is_open()) {
              DumpFile() << pos << ' ' << Argmax(logits) << ' ' << nll
                         << '\n';
            }
          }
        }
      } else {
        std::uint32_t start = 0;
        while (start < n_ctx) {
          const std::uint32_t rows =
              std::min<std::uint32_t>(8, n_ctx - start);
          const auto chunk = std::span<const Token>(ids).subspan(start, rows);
          const auto predictions =
              executor->ForwardVerificationChunk(chunk, start, true);
          (void)predictions;
          const auto all = executor->GetVerificationLogits();
          const std::size_t vocab = executor->GetConfig().vocab_size;
          if (all.size() < static_cast<std::size_t>(rows) * vocab) {
            throw std::runtime_error("verification logits short");
          }
          for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint32_t pos = start + r;
            if (pos < first || pos + 1 >= n_ctx) {
              continue;
            }
            const auto logits =
                all.subspan(static_cast<std::size_t>(r) * vocab, vocab);
            const double nll = TokenNll(logits, ids[pos + 1]);
            sum_nll += nll;
            ++count;
            if (DumpFile().is_open()) {
              DumpFile() << pos << ' ' << Argmax(logits) << ' ' << nll
                         << '\n';
            }
          }
          start += rows;
        }
      }
      const double ppl = std::exp(sum_nll / static_cast<double>(count));
      std::printf("PPL %.6f scored_tokens=%zu n_ctx=%u first=%u mode=%s\n",
                  ppl, count, n_ctx, first, mode.c_str());
      return 0;
    }

    if (mode == "ppl-prefill") {
      const std::uint32_t n_ctx =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 512;
      const std::uint32_t first =
          argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5]))
                   : n_ctx / 2;
      if (ids.size() < n_ctx) {
        throw std::runtime_error("ids shorter than one chunk");
      }
      auto executor = MakeExecutor(argv[1], n_ctx);
      double sum_nll = 0.0;
      std::size_t count = 0;
      executor->Reset();
      const bool rows_route =
          std::getenv("SUPERROC_NORTH_PREFILL_ROWS") != nullptr &&
          std::string(std::getenv("SUPERROC_NORTH_PREFILL_ROWS")) == "1";
      if (rows_route) {
        // The rows route keeps its per-row logits in the verification
        // buffer, not in the prompt batch hidden rows.
        std::uint32_t start = 0;
        while (start < n_ctx) {
          const std::uint32_t rows =
              std::min<std::uint32_t>(8, n_ctx - start);
          const auto chunk = std::span<const Token>(ids).subspan(start, rows);
          (void)executor->ForwardVerificationChunk(chunk, start, true);
          const auto all = executor->GetVerificationLogits();
          const std::size_t vocab = executor->GetConfig().vocab_size;
          for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint32_t pos = start + r;
            if (pos < first || pos + 1 >= n_ctx) {
              continue;
            }
            sum_nll += TokenNll(
                all.subspan(static_cast<std::size_t>(r) * vocab, vocab),
                ids[pos + 1]);
            ++count;
          }
          start += rows;
        }
        const double ppl = std::exp(sum_nll / static_cast<double>(count));
        std::printf("PPL %.6f scored_tokens=%zu n_ctx=%u first=%u mode=%s\n",
                    ppl, count, n_ctx, first, mode.c_str());
        return 0;
      }
      std::uint32_t start = 0;
      while (start < n_ctx) {
        const std::uint32_t rows = std::min<std::uint32_t>(512, n_ctx - start);
        const auto chunk = std::span<const Token>(ids).subspan(start, rows);
        (void)executor->ForwardPromptBatch(chunk, start, false);
        for (std::uint32_t r = 0; r < rows; ++r) {
          const std::uint32_t pos = start + r;
          if (pos < first || pos + 1 >= n_ctx) {
            continue;
          }
          executor->MaterializeFlintRowLogits(r);
          const auto logits = executor->CopyLastLogits();
          sum_nll += TokenNll(logits, ids[pos + 1]);
          ++count;
        }
        start += rows;
      }
      const double ppl = std::exp(sum_nll / static_cast<double>(count));
      std::printf("PPL %.6f scored_tokens=%zu n_ctx=%u first=%u mode=%s\n",
                  ppl, count, n_ctx, first, mode.c_str());
      return 0;
    }

    if (mode == "prefill-logits") {
      if (argc < 6) {
        throw std::runtime_error("prefill-logits needs n and an output file");
      }
      const std::uint32_t n =
          static_cast<std::uint32_t>(std::stoul(argv[4]));
      if (ids.size() < n) {
        throw std::runtime_error("ids shorter than n");
      }
      std::ofstream out(argv[5], std::ios::binary);
      if (!out) {
        throw std::runtime_error("cannot open logits output");
      }
      auto executor = MakeExecutor(argv[1], 8192);
      const std::size_t vocab = executor->GetConfig().vocab_size;
      const bool rows_route =
          std::getenv("SUPERROC_NORTH_PREFILL_ROWS") != nullptr &&
          std::string(std::getenv("SUPERROC_NORTH_PREFILL_ROWS")) == "1";
      executor->Reset();
      if (rows_route) {
        std::uint32_t start = 0;
        while (start < n) {
          const std::uint32_t rows = std::min<std::uint32_t>(8, n - start);
          const auto chunk = std::span<const Token>(ids).subspan(start, rows);
          (void)executor->ForwardVerificationChunk(chunk, start, true);
          const auto all = executor->GetVerificationLogits();
          if (all.size() < static_cast<std::size_t>(rows) * vocab) {
            throw std::runtime_error("verification logits short");
          }
          out.write(reinterpret_cast<const char*>(all.data()),
                    static_cast<std::streamsize>(rows * vocab * sizeof(float)));
          start += rows;
        }
      } else {
        std::uint32_t start = 0;
        while (start < n) {
          const std::uint32_t rows = std::min<std::uint32_t>(512, n - start);
          const auto chunk = std::span<const Token>(ids).subspan(start, rows);
          (void)executor->ForwardPromptBatch(chunk, start, false);
          for (std::uint32_t r = 0; r < rows; ++r) {
            executor->MaterializeFlintRowLogits(r);
            const auto logits = executor->CopyLastLogits();
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(vocab * sizeof(float)));
          }
          start += rows;
        }
      }
      std::printf("LOGITS rows=%u vocab=%zu route=%s\n", n, vocab,
                  rows_route ? "rows" : "batched");
      return 0;
    }

    if (mode == "taps") {
      if (argc < 6) {
        throw std::runtime_error("taps needs n and an output file");
      }
      const std::uint32_t n =
          static_cast<std::uint32_t>(std::stoul(argv[4]));
      if (ids.size() < n) {
        throw std::runtime_error("ids shorter than n");
      }
      std::ofstream out(argv[5], std::ios::binary);
      if (!out) {
        throw std::runtime_error("cannot open taps output");
      }
      auto executor = MakeExecutor(argv[1], 8192);
      const std::array<std::uint32_t, 5> tap_layers{2, 13, 24, 35, 46};
      executor->SetPromptHiddenCapture(
          true, std::span<const std::uint32_t>(tap_layers), 0);
      const bool rows_route =
          std::getenv("SUPERROC_NORTH_PREFILL_ROWS") != nullptr &&
          std::string(std::getenv("SUPERROC_NORTH_PREFILL_ROWS")) == "1";
      executor->Reset();
      std::size_t written = 0;
      if (rows_route) {
        std::uint32_t start = 0;
        while (start < n) {
          const std::uint32_t rows = std::min<std::uint32_t>(8, n - start);
          const auto chunk = std::span<const Token>(ids).subspan(start, rows);
          (void)executor->ForwardVerificationChunk(chunk, start, false);
          const auto hidden = executor->GetVerificationHiddenStates();
          out.write(reinterpret_cast<const char*>(hidden.data()),
                    static_cast<std::streamsize>(hidden.size() *
                                                 sizeof(float)));
          written += hidden.size();
          start += rows;
        }
      } else {
        (void)executor->ForwardPromptBatch(
            std::span<const Token>(ids).subspan(0, n), 0, false);
        const auto hidden = executor->GetPromptHiddenStates();
        out.write(reinterpret_cast<const char*>(hidden.data()),
                  static_cast<std::streamsize>(hidden.size() * sizeof(float)));
        written += hidden.size();
      }
      executor->SetPromptHiddenCapture(false);
      std::printf("TAPS floats=%zu route=%s\n", written,
                  rows_route ? "rows" : "batched");
      return 0;
    }

    if (mode == "greedy") {
      const std::uint32_t n_gen =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 64;
      const bool batch = argc > 5 && std::string(argv[5]) == "batch";
      auto executor = MakeExecutor(argv[1], 8192);
      executor->Reset();
      std::uint32_t pos = 0;
      Token next = 0;
      if (batch) {
        next = executor->ForwardPromptBatch(
            std::span<const Token>(ids), 0, true);
        pos = static_cast<std::uint32_t>(ids.size());
      } else {
        for (const Token token : ids) {
          next = executor->ForwardToken(token, pos, true);
          ++pos;
        }
      }
      std::printf("greedy_ids %u", next);
      if (DumpFile().is_open()) {
        DumpFile() << "next " << next << '\n';
      }
      for (std::uint32_t i = 1; i < n_gen; ++i) {
        next = executor->ForwardToken(next, pos, true);
        ++pos;
        std::printf(",%u", next);
        if (DumpFile().is_open()) {
          DumpFile() << "next " << next << '\n';
        }
      }
      std::printf("\n");
      return 0;
    }

    if (mode == "agree") {
      if (argc < 5) {
        throw std::runtime_error("agree needs a reference file");
      }
      const auto ref = ReadIds(argv[4]);
      auto executor = MakeExecutor(argv[1], 8192);
      executor->Reset();
      std::uint32_t pos = 0;
      for (const Token token : ids) {
        (void)executor->ForwardToken(token, pos, true);
        ++pos;
      }
      std::size_t agree = 0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const auto logits = executor->CopyLastLogits();
        if (Argmax(logits) == ref[i]) {
          ++agree;
        }
        if (i + 1 < ref.size() || true) {
          (void)executor->ForwardToken(ref[i], pos, true);
          ++pos;
        }
      }
      std::printf("AGREE %zu/%zu %.4f\n", agree, ref.size(),
                  ref.empty() ? 0.0
                              : static_cast<double>(agree) /
                                    static_cast<double>(ref.size()));
      return 0;
    }

    if (mode == "verify") {
      const std::uint32_t width =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 8;
      const std::uint32_t positions =
          argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5])) : 200;
      if (width < 2 || width > 8) {
        throw std::runtime_error("width must be in 2..8");
      }
      auto executor = MakeExecutor(argv[1], 8192);
      const std::size_t vocab = executor->GetConfig().vocab_size;
      std::size_t checked = 0;
      std::size_t top1_same = 0;
      double max_rel = 0.0;
      std::uint32_t base = 0;
      executor->Reset();
      while (checked < positions) {
        const std::uint32_t rows =
            std::min<std::uint32_t>(width, positions - checked);
        // Reference: one-token steps from a saved state. The executor
        // already holds the one-token state at base (advanced below), so
        // no replay from zero is needed.
        executor->SaveState(base);
        std::vector<std::vector<float>> ref_logits;
        std::vector<Token> chunk;
        for (std::uint32_t r = 0; r < rows; ++r) {
          const Token token = ids[(base + r) % ids.size()];
          chunk.push_back(token);
          (void)executor->ForwardToken(token, base + r, true);
          const auto logits = executor->CopyLastLogits();
          ref_logits.emplace_back(logits.begin(), logits.end());
        }
        executor->RestoreState();
        const auto predictions =
            executor->ForwardVerificationChunk(chunk, base, true);
        (void)predictions;
        const auto all = executor->GetVerificationLogits();
        if (all.size() < static_cast<std::size_t>(rows) * vocab) {
          throw std::runtime_error("verification logits short");
        }
        for (std::uint32_t r = 0; r < rows; ++r) {
          const auto got =
              all.subspan(static_cast<std::size_t>(r) * vocab, vocab);
          const auto& ref_row = ref_logits[r];
          if (Argmax(got) == Argmax(ref_row)) {
            ++top1_same;
          }
          for (std::size_t v = 0; v < vocab; ++v) {
            const double denom =
                std::max(1.0, static_cast<double>(std::fabs(ref_row[v])));
            max_rel = std::max(
                max_rel, std::fabs(static_cast<double>(got[v]) -
                                   static_cast<double>(ref_row[v])) /
                             denom);
          }
          ++checked;
        }
        // Advance the clean one-token state to the next base.
        executor->RestoreState();
        for (std::uint32_t r = 0; r < rows; ++r) {
          (void)executor->ForwardToken(chunk[r], base + r, false);
        }
        base += rows;
        if (base + rows > 4096) {
          executor->Reset();
          base = 0;
        }
      }
      std::printf(
          "VERIFY width=%u positions=%zu top1_same=%zu max_rel=%.3e\n",
          width, checked, top1_same, max_rel);
      return (top1_same == checked && max_rel <= 1e-3) ? 0 : 1;
    }

    if (mode == "snapshot") {
      const std::uint32_t split =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 8;
      const std::uint32_t n_gen =
          argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5])) : 32;
      if (split == 0 || split >= ids.size()) {
        throw std::runtime_error("split outside the prompt");
      }
      auto executor = MakeExecutor(argv[1], 8192);
      auto generate = [&](Token first_token) {
        std::vector<Token> out;
        std::uint32_t pos = static_cast<std::uint32_t>(ids.size());
        Token current = first_token;
        out.push_back(current);
        for (std::uint32_t i = 1; i < n_gen; ++i) {
          current = executor->ForwardToken(current, pos, true);
          out.push_back(current);
          ++pos;
        }
        return out;
      };
      auto run_plain = [&]() {
        executor->Reset();
        const Token next = executor->ForwardPromptBatch(
            std::span<const Token>(ids), 0, true);
        return generate(next);
      };
      auto run_restored = [&]() {
        executor->Reset();
        (void)executor->ForwardPromptBatch(
            std::span<const Token>(ids).subspan(0, split), 0, false);
        executor->SaveState(split);
        (void)executor->ForwardPromptBatch(
            std::span<const Token>(ids).subspan(split), split, true);
        executor->RestoreState();
        const Token next = executor->ForwardPromptBatch(
            std::span<const Token>(ids).subspan(split), split, true);
        return generate(next);
      };
      const auto first_run = run_plain();
      const auto second_run = run_restored();
      const bool same = first_run == second_run;
      std::printf("SNAPSHOT same=%d tokens=%zu first=", same ? 1 : 0,
                  first_run.size());
      for (std::size_t i = 0; i < first_run.size(); ++i) {
        std::printf("%s%u", i == 0 ? "" : ",", first_run[i]);
      }
      std::printf("\n");
      return same ? 0 : 1;
    }

    if (mode == "topk") {
      const std::uint32_t n_positions =
          argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 8;
      auto executor = MakeExecutor(argv[1], 8192);
      executor->Reset();
      const std::uint32_t begin =
          ids.size() > n_positions
              ? static_cast<std::uint32_t>(ids.size()) - n_positions
              : 0;
      for (std::uint32_t pos = 0; pos < ids.size(); ++pos) {
        (void)executor->ForwardToken(ids[pos], pos, true);
        if (pos < begin) {
          continue;
        }
        const auto logits = executor->CopyLastLogits();
        double max_logit = -1.0e300;
        for (const float value : logits) {
          max_logit = std::max(max_logit, static_cast<double>(value));
        }
        double sum_exp = 0.0;
        for (const float value : logits) {
          sum_exp += std::exp(static_cast<double>(value) - max_logit);
        }
        const double log_z = max_logit + std::log(sum_exp);
        std::vector<std::size_t> order(logits.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::partial_sort(
            order.begin(), order.begin() + 10, order.end(),
            [&](std::size_t a, std::size_t b) {
              return logits[a] > logits[b];
            });
        std::printf("TOPK pos=%u", pos);
        for (int j = 0; j < 10; ++j) {
          std::printf(" %zu:%.6f", order[j],
                      static_cast<double>(logits[order[j]]) - log_z);
        }
        std::printf("\n");
      }
      return 0;
    }

    std::cerr << "unknown mode " << mode << "\n";
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "north_forward: " << ex.what() << "\n";
    return 1;
  }
}
