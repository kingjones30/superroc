// Inkling 2: the forward pass against the llama.cpp reference pack built on
// OUR Q8_0 file. SUPERROC_INK_DUMP=1 turns the per-slot sums on;
// the sums are compared against ink-ref/q8/evalcb-p1-sums.txt within 2e-2
// relative, the 48-token greedy continuations of the three reference prompts
// against ink-ref/q8/greedy.jsonl.
//   SUPERROC_INK_GGUF   the Q8_0 model file (also argv[1])
//   SUPERROC_INK_PROMPT prompt-p1.txt
//   SUPERROC_INK_REF    evalcb-p1-sums.txt
//   SUPERROC_INK_GREEDY greedy.jsonl (reference ids + per-step top-5) or
//                      greedy-cli.jsonl (llama-cli text, 3 records)
//   SUPERROC_INK_GREEDY_PROMPTS prompts-greedy.txt
// I5A extras: SUPERROC_INK_SKIP_SUMS=1 (sums report-only),
//   SUPERROC_INK_GREEDY_MIN=N (match threshold, default 2),
//   SUPERROC_INK_DUMP_IDS=1 (print the 48 produced ids per prompt),
//   SUPERROC_INK_TOPK_STEPS=29,30 (report-only: print the model's own top-2
//     ids + raw logits at those greedy steps for prompt index 0 only),
//   SUPERROC_INK_PPL_RATIO=R (one-sided PPL gate ppl <= ref*R, feeds verdict),
//   SUPERROC_INK_PPL_REF (the ref PPL, e.g. 7.6624 Q8_0 or 7.6544 BF16),
//   SUPERROC_INK_SPEED=1 (decode ms/token + prompt seconds, report-only),
//   SUPERROC_INK_EXPERTS=ref (old grouped-Q8 expert path).
// Exit 0 pass, 1 fail, 77 skipped.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_forward_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"

namespace fs = std::filesystem;
namespace json = superroc::json;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;
constexpr float kSumTolerance = 2.0e-2F;
constexpr float kSumAbsoluteFloor = 1.0F;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  Expect(!input.fail(), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

struct GreedyRecord {
  std::string id;
  std::vector<TokenId> tokens;  // greedy.jsonl: the reference ids per step
  std::string text;             // greedy-cli.jsonl: the generated text only
  // greedy.jsonl also carries the reference's per-step top-5 (id, logprob).
  std::vector<std::vector<std::pair<TokenId, float>>> top5;
};

std::vector<GreedyRecord> ReadGreedy(const fs::path& path) {
  std::vector<GreedyRecord> records;
  std::ifstream input(path);
  Expect(!input.fail(), "cannot open " + path.string());
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    json::Value row = json::parse(line);
    GreedyRecord record;
    record.id = row.member_str("id");
    if (const json::Value* ids = row.find("tokens");
        ids != nullptr && ids->is_array() && !ids->empty()) {
      for (const json::Value& id : ids->items()) {
        record.tokens.push_back(static_cast<TokenId>(id.as_size(0)));
      }
      if (const json::Value* top = row.find("top5");
          top != nullptr && top->is_array()) {
        for (const json::Value& step : top->items()) {
          std::vector<std::pair<TokenId, float>> entries;
          for (const json::Value& entry : step.items()) {
            entries.emplace_back(
                static_cast<TokenId>(entry.member_size("id")),
                static_cast<float>(entry.member_double("logprob")));
          }
          record.top5.push_back(std::move(entries));
        }
      }
    } else {
      record.text = row.member_str("text");
    }
    records.push_back(std::move(record));
  }
  return records;
}

/// llama-cli prints no control token, so the text-only reference skips them.
std::string DecodeForCli(const superroc::tokenization::QwenTokenizer& tokenizer,
                         const std::vector<TokenId>& tokens) {
  std::string text;
  for (const TokenId id : tokens) {
    const std::string piece(tokenizer.DecodeToken(id));
    if (piece.size() > 2 && piece.front() == '<' && piece[1] == '|' &&
        piece[piece.size() - 2] == '|' && piece.back() == '>') {
      continue;
    }
    text += piece;
  }
  return text;
}

std::vector<TokenId> TopIds(const std::vector<float>& logits, int n) {
  std::vector<TokenId> order(logits.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = static_cast<TokenId>(i);
  }
  const int take = std::min<int>(n, static_cast<int>(order.size()));
  std::partial_sort(
      order.begin(), order.begin() + take, order.end(),
      [&logits](TokenId a, TokenId b) { return logits[a] > logits[b]; });
  order.resize(static_cast<std::size_t>(take));
  return order;
}

/// report-only per-step top-2 print for the g1
/// near-tie measurement. SUPERROC_INK_TOPK_STEPS=29,30 selects the greedy
/// steps; the caller prints "TOPK step=<s> id1=<a> l1=<x> id2=<b> l2=<y>"
/// for greedy prompt index 0 only. Never feeds the verdict.
std::vector<std::size_t> TopkSteps() {
  std::vector<std::size_t> steps;
  const char* env = std::getenv("SUPERROC_INK_TOPK_STEPS");
  if (env == nullptr) {
    return steps;
  }
  std::istringstream parts(env);
  std::string piece;
  while (std::getline(parts, piece, ',')) {
    std::istringstream num(piece);
    std::size_t s = 0;
    if (num >> s) {
      steps.push_back(s);
    }
  }
  return steps;
}

std::vector<TokenId> Tokenize(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    const std::string& prompt) {
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(prompt, options);
}

/// name -> the reference sum, and the slot index each name reads.
struct ReferenceSum {
  std::string name;
  double sum;
  std::size_t index;
};

std::vector<ReferenceSum> ReadReferenceSums(const fs::path& path,
                                            std::size_t slots) {
  std::vector<ReferenceSum> sums;
  std::ifstream input(path);
  Expect(!input.fail(), "cannot open " + path.string());
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.rfind("kept ", 0) == 0) {
      continue;
    }
    std::istringstream fields(line);
    std::string name;
    std::string shape;
    double value = 0.0;
    if (!(fields >> name >> shape >> value)) {
      continue;
    }
    const std::size_t kSums = 19;  // TRANSIENT i32 probe: match 19-wide dump
    auto slot_index = [&](std::size_t offset, std::size_t digits) {
      return kSums * static_cast<std::size_t>(std::stoul(name.substr(digits))) +
             offset;
    };
    ReferenceSum entry;
    entry.name = name;
    entry.sum = value;
    if (name.rfind("attn_out-", 0) == 0) {
      entry.index = slot_index(0, 9);
    } else if (name.rfind("ffn_out-", 0) == 0) {
      entry.index = slot_index(1, 8);
    } else if (name.rfind("l_out-", 0) == 0) {
      entry.index = slot_index(2, 6);
    } else if (name.rfind("Qcur-", 0) == 0) {
      entry.index = slot_index(3, 5);
    } else if (name.rfind("Kcur-", 0) == 0) {
      entry.index = slot_index(4, 5);
    } else if (name.rfind("Vcur-", 0) == 0) {
      entry.index = slot_index(5, 5);
    } else if (name.rfind("Rcur-", 0) == 0) {
      entry.index = slot_index(6, 5);
    } else if (name.rfind("kqv_out-", 0) == 0) {
      entry.index = slot_index(7, 8);
    } else if (name.rfind("ffn_inp-", 0) == 0) {
      // llama.cpp names the block residual stream ffn_inp; that is the
      // attention output this dump keeps at offset 0.
      entry.index = slot_index(0, 8);
    } else if (name.rfind("ffn_moe_out-", 0) == 0) {
      entry.index = slot_index(9, 12);
    } else if (name == "result_norm") {
      entry.index = kSums * slots + 0;
    } else if (name == "result_output") {
      entry.index = kSums * slots + 1;
    } else {
      continue;
    }
    sums.push_back(entry);
  }
  return sums;
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* list_check = std::getenv("SUPERROC_INK_PROJ_LIST_CHECK");
  if (list_check != nullptr && list_check[0] == '1' && list_check[1] == '\0') {
    return superroc_fp4_gemv_fp4_q8_list_check() == 0 ? 0 : 1;
  }
  const char* model_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model_env == nullptr || model_env[0] == '\0' || !fs::exists(model_env)) {
    std::cout << "SKIP inkling2_forward_test: SUPERROC_INK_GGUF is unset\n";
    return kSkipped;
  }
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model_env, &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    // SUPERROC_INK_CTX overrides the GPU context length (default 1024);
    // the depth probe needs CTX >= DEPTH + generated tokens.
    std::uint32_t max_ctx = 1024;
    if (std::getenv("SUPERROC_INK_CTX") != nullptr) {
      max_ctx = static_cast<std::uint32_t>(
          std::stoul(std::getenv("SUPERROC_INK_CTX")));
    }
    auto executor =
        superroc::hip::QwenGpuExecutor::Create(shared, &error, max_ctx, policy);
    Expect(executor != nullptr, error);
    const auto& config = executor->GetConfig();
    Expect(config.inkling2, "model is not inkling2_loop");
    const std::size_t slots = config.LoopSlotCount();
    std::cout << "model layers=" << config.num_layers << " slots=" << slots
              << " vocab=" << config.vocab_size
              << " unpadded=" << config.vocab_size_unpadded << "\n";

    const fs::path prompt_path =
        std::getenv("SUPERROC_INK_PROMPT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PROMPT"))
            : fs::path("prompt-p1.txt");
    const fs::path ref_path = std::getenv("SUPERROC_INK_REF") != nullptr
                                  ? fs::path(std::getenv("SUPERROC_INK_REF"))
                                  : fs::path("evalcb-p1-sums.txt");
    const fs::path greedy_path =
        std::getenv("SUPERROC_INK_GREEDY") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_GREEDY"))
            : fs::path("greedy.jsonl");
    const fs::path prompts_path =
        std::getenv("SUPERROC_INK_GREEDY_PROMPTS") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_GREEDY_PROMPTS"))
            : fs::path("prompts-greedy.txt");
    for (const fs::path& path :
         {prompt_path, ref_path, greedy_path, prompts_path}) {
      if (!fs::exists(path)) {
        std::cout << "inkling2_forward_test: skipped, no reference file "
                  << path.string() << '\n';
        return kSkipped;
      }
    }

    const auto& tokenizer = executor->GetTokenizer();

    // --- gate 2: the per-slot sums within 2e-2 relative ---
    const auto prompt_tokens = Tokenize(tokenizer, ReadFile(prompt_path));
    executor->Reset();
    (void)executor->ForwardPromptBatch(prompt_tokens, 0, false);
    auto sums = executor->CopyInkling2Dump();
    // TRANSIENT i32 probe (revert to 18 after the run, with kSums below).
    constexpr std::size_t kPerSlot = 19;
    // No-dump run (SUPERROC_INK_DUMP unset turns the fused attention path on):
    // the executor produces no sums. Under SKIP_SUMS the sums gate is
    // report-only, so fill zeros and go on to the greedy and PPL gates.
    if (sums.empty() && std::getenv("SUPERROC_INK_DUMP") == nullptr &&
        std::getenv("SUPERROC_INK_SKIP_SUMS") != nullptr) {
      sums.assign(kPerSlot * slots + 2, 0.0F);
      std::cout
          << "NOTE no SUPERROC_INK_DUMP: sums not produced (report-only)\n";
    }
    Expect(sums.size() == kPerSlot * slots + 2,
           "dump size " + std::to_string(sums.size()) + " want " +
               std::to_string(kPerSlot * slots + 2));
    const auto reference = ReadReferenceSums(ref_path, slots);
    Expect(reference.size() >= 130,
           "reference sums thin: " + std::to_string(reference.size()));
    std::size_t failed = 0;
    for (const auto& entry : reference) {
      Expect(entry.index < sums.size(), "reference " + entry.name + " index " +
                                            std::to_string(entry.index) +
                                            " out of range");
      const double got = static_cast<double>(sums[entry.index]);
      const double gap =
          std::fabs(got - entry.sum) / std::max(std::fabs(entry.sum), 1e-9);
      const bool ok = gap <= kSumTolerance ||
                      std::fabs(got - entry.sum) <= kSumAbsoluteFloor;
      if (!ok) {
        ++failed;
      }
    }
    std::cout << (failed == 0 ? "PASS " : "FAIL ") << "sums " << failed << "/"
              << reference.size() << " outside " << kSumTolerance << "\n";
    for (const auto& entry : reference) {
      const double got = static_cast<double>(sums[entry.index]);
      const double gap =
          std::fabs(got - entry.sum) / std::max(std::fabs(entry.sum), 1e-9);
      if (gap <= kSumTolerance ||
          std::fabs(got - entry.sum) <= kSumAbsoluteFloor) {
        continue;
      }
      std::cout << "  " << entry.name << " want=" << entry.sum << " got=" << got
                << " rel=" << gap << "\n";
    }
    std::cout << "first slots (attn / ffn / l_out / Q / K / V / R / kqv /"
                 " ffn_inp / moe / gated / proj / w / gu / situ / down):\n";
    for (std::size_t s2 = 0; s2 < 3 && s2 < slots; ++s2) {
      std::cout << "  slot " << s2 << " attn=" << sums[kPerSlot * s2 + 0]
                << " ffn=" << sums[kPerSlot * s2 + 1]
                << " l_out=" << sums[kPerSlot * s2 + 2]
                << " Q=" << sums[kPerSlot * s2 + 3]
                << " K=" << sums[kPerSlot * s2 + 4]
                << " V=" << sums[kPerSlot * s2 + 5]
                << " R=" << sums[kPerSlot * s2 + 6]
                << " kqv=" << sums[kPerSlot * s2 + 7]
                << " ffn_inp=" << sums[kPerSlot * s2 + 8]
                << " moe=" << sums[kPerSlot * s2 + 9]
                << " gated=" << sums[kPerSlot * s2 + 10]
                << " proj=" << sums[kPerSlot * s2 + 11]
                << " w=" << sums[kPerSlot * s2 + 12]
                << " gu=" << sums[kPerSlot * s2 + 13]
                << " situ=" << sums[kPerSlot * s2 + 14]
                << " down=" << sums[kPerSlot * s2 + 15]
                << " ids=" << sums[kPerSlot * s2 + 16]
                << " routin=" << sums[kPerSlot * s2 + 17] << "\n";
    }
    std::cout << "key sums: l_out-0=" << sums[2]
              << " l_out-17=" << sums[kPerSlot * 17 + 2]
              << " l_out-18=" << sums[kPerSlot * 18 + 2]
              << " l_out-24=" << sums[kPerSlot * 24 + 2]
              << " l_out-47=" << sums[kPerSlot * 47 + 2]
              << " result_norm=" << sums[kPerSlot * slots]
              << " result_output=" << sums[kPerSlot * slots + 1] << "\n";
    // Full per-slot dump for offline joins against the eval-callback file:
    // SUPERROC_INK_DUMP_ALL=1 prints every slot (index 18 is the transient
    // slot_block probe when kInkling2DumpPerSlot == 19, else absent).
    if (std::getenv("SUPERROC_INK_DUMP_ALL") != nullptr) {
      for (std::size_t s2 = 0; s2 < slots; ++s2) {
        std::cout << "  dump slot " << s2;
        for (std::size_t f = 0; f < kPerSlot; ++f) {
          std::cout << " [" << f << "]=" << sums[kPerSlot * s2 + f];
        }
        std::cout << "\n";
      }
    }
    const bool sums_ok = failed == 0;
    // TRANSIENT i32 probe: last-step logits (argmax + tail) for PPL diagnosis.
    if (std::getenv("SUPERROC_INK_DUMP_ALL") != nullptr) {
      const auto logits = executor->CopyInkling2Logits();
      double sum = 0.0;
      for (const float value : logits) {
        sum += value;
      }
      std::cout << "INKLOGITS sum=" << sum << " top5:";
      for (const TokenId id : TopIds(logits, 5)) {
        std::cout << " " << id << ":" << logits[id];
      }
      std::cout << "\n";
    }
    // TRANSIENT i32 probe: sums-only mode for per-step diagnosis.
    if (std::getenv("SUPERROC_INK_SUMS_ONLY") != nullptr) {
      std::cout << "INKLING2_FORWARD " << (failed == 0 ? "PASS" : "FAIL")
                << " (sums-only)\n";
      return failed == 0 ? 0 : 1;
    }
    // --- gate 1: the greedy continuations must match llama.cpp ---
    const auto records = ReadGreedy(greedy_path);
    std::vector<std::string> prompts;
    {
      std::ifstream input(prompts_path);
      std::string line;
      while (std::getline(input, line)) {
        if (line.empty()) {
          continue;
        }
        json::Value row = json::parse(line);
        prompts.push_back(row.member_str("prompt"));
      }
    }
    Expect(prompts.size() == records.size(),
           "greedy prompt count " + std::to_string(prompts.size()) +
               " != record count " + std::to_string(records.size()));

    int greedy_matched = 0;
    const std::vector<std::size_t> topk_steps = TopkSteps();
    const auto want_topk = [&](std::size_t step) {
      return std::find(topk_steps.begin(), topk_steps.end(), step) !=
             topk_steps.end();
    };
    // Raw logits of the distribution this step's token was drawn from, at
    // full float precision in a local stream (cout state untouched).
    const auto print_topk = [&](std::size_t step) {
      const auto logits = executor->CopyInkling2Logits();
      const std::vector<TokenId> top = TopIds(logits, 2);
      std::ostringstream line;
      line.precision(10);
      line << "TOPK step=" << step;
      if (top.size() > 0) {
        line << " id1=" << top[0] << " l1=" << logits[top[0]];
      }
      if (top.size() > 1) {
        line << " id2=" << top[1] << " l2=" << logits[top[1]];
      }
      std::cout << line.str() << "\n";
    };
    for (std::size_t r = 0; r < records.size(); ++r) {
      const GreedyRecord& record = records[r];
      const auto tokens = Tokenize(tokenizer, prompts[r]);
      executor->Reset();
      TokenId next = executor->ForwardPromptBatch(tokens, 0, true);
      std::vector<TokenId> produced;
      produced.push_back(next);
      if (r == 0 && want_topk(0)) {
        print_topk(0);
      }
      constexpr std::size_t kGreedyTokens = 48;
      for (std::size_t step = 1; step < kGreedyTokens; ++step) {
        produced.push_back(executor->ForwardToken(
            produced.back(),
            static_cast<std::uint32_t>(tokens.size() + step - 1), true));
        if (r == 0 && want_topk(step)) {
          print_topk(step);
        }
      }
      // The ids are the gate; the top-5 of the first divergent step says
      // whether the model disagreed or merely broke a near tie.
      bool full = false;
      std::string mismatch;
      if (!record.tokens.empty()) {
        full = produced == record.tokens;
        if (!full) {
          const std::size_t step = [&] {
            for (std::size_t i = 0;
                 i < produced.size() && i < record.tokens.size(); ++i) {
              if (produced[i] != record.tokens[i]) {
                return i;
              }
            }
            return std::min(produced.size(), record.tokens.size());
          }();
          std::ostringstream line;
          line << "first diff at step " << step << " got=" << produced[step]
               << " want="
               << (step < record.tokens.size()
                       ? std::to_string(record.tokens[step])
                       : std::string("end"));
          if (step < record.top5.size()) {
            line << " ref top5:";
            for (const auto& [id, logprob] : record.top5[step]) {
              line << " " << id << ":" << logprob;
            }
          }
          const auto logits = executor->CopyInkling2Logits();
          if (!logits.empty()) {
            line << " | our top5:";
            for (const TokenId id : TopIds(logits, 5)) {
              line << " " << id << ":" << logits[id];
            }
          }
          mismatch = line.str();
        }
      } else {
        const std::string text = DecodeForCli(tokenizer, produced);
        full = text == record.text;
        if (!full) {
          mismatch = "got=" + text + " want=" + record.text;
        }
      }
      greedy_matched += full ? 1 : 0;
      std::cout << (full ? "PASS " : "FAIL ") << "greedy " << record.id
                << " prompt_tokens=" << tokens.size()
                << " generated=" << produced.size();
      if (!full) {
        std::cout << "\n  " << mismatch
                  << "\n  our text = " << DecodeForCli(tokenizer, produced);
      }
      std::cout << "\n";
      // 5A.6: SUPERROC_INK_DUMP_IDS prints the 48 produced ids per prompt so a
      // later run can count agreements against another reference file.
      if (std::getenv("SUPERROC_INK_DUMP_IDS") != nullptr) {
        std::cout << "greedy_ids " << record.id;
        for (const TokenId id : produced)
          std::cout << " " << id;
        std::cout << "\n";
      }
    }
    // I5A: SUPERROC_INK_GREEDY_MIN overrides the match threshold (default 2,
    // the bar; 3 for the Q8_0 5A gate, 0 for ROCmFP4 files where greedy is
    // report-only evidence).
    int greedy_min = 2;
    if (std::getenv("SUPERROC_INK_GREEDY_MIN") != nullptr) {
      greedy_min = std::atoi(std::getenv("SUPERROC_INK_GREEDY_MIN"));
    }
    const bool greedy_ok = greedy_matched >= greedy_min;

    // --- gate 3: perplexity on the same 8 chunks llama.cpp scored ---
    // Each chunk of 512 tokens runs from an empty cache; the logits of
    // position i score token i+1, so 8 x 511 token log-probabilities, the
    // same population llama-perplexity -c 512 --chunks 8 uses.
    const double ppl_ref = std::getenv("SUPERROC_INK_PPL_REF") != nullptr
                               ? std::atof(std::getenv("SUPERROC_INK_PPL_REF"))
                               : 0.0;
    const fs::path ppl_path =
        std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
            : fs::path("ppl.txt");
    // I5A: SUPERROC_INK_PPL_RATIO=R makes the PPL a one-sided gate
    // (ppl <= ref * R) that feeds the final verdict; without it the PPL is
    // report-only with the old two-sided 1 % print, as in the first version.
    double ppl_ratio = 0.0;
    if (std::getenv("SUPERROC_INK_PPL_RATIO") != nullptr) {
      ppl_ratio = std::atof(std::getenv("SUPERROC_INK_PPL_RATIO"));
    }
    bool ppl_ok = true;
    if (ppl_ref > 0.0 && fs::exists(ppl_path)) {
      constexpr std::size_t kCtx = 512;
      constexpr std::size_t kChunks = 8;
      // Like llama-perplexity ("calculate the perplexity over the last half
      // of the window"), each chunk scores only positions 256..510
      // (255 tokens); the first half runs for context only.
      constexpr std::size_t kFirst = 256;
      const auto corpus = Tokenize(tokenizer, ReadFile(ppl_path));
      const std::size_t scored =
          std::min<std::size_t>(kChunks, corpus.size() / kCtx) *
          (kCtx - 1 - kFirst);
      double nll = 0.0;
      std::cout << "ppl corpus tokens=" << corpus.size()
                << " first=" << (corpus.empty() ? 0 : corpus[0]) << " chunks";
      for (std::size_t c = 0; c < kChunks && (c + 1) * kCtx <= corpus.size();
           ++c) {
        executor->Reset();
        const std::size_t base = c * kCtx;
        for (std::size_t i = 0; i < kCtx; ++i) {
          (void)executor->ForwardToken(corpus[base + i],
                                       static_cast<std::uint32_t>(i), true);
          if (i + 1 == kCtx) {
            break;
          }
          if (i + 1 <= kFirst) {
            continue;
          }
          const auto logits = executor->CopyInkling2Logits();
          const double best = *std::max_element(logits.begin(), logits.end());
          double sum_exp = 0.0;
          for (const float value : logits) {
            sum_exp += std::exp(static_cast<double>(value) - best);
          }
          // -log p(next) = (best - logits[next]) + log(sum exp(logit - best));
          // sum_exp >= 1 because the max term contributes exp(0).
          nll += best - static_cast<double>(logits[corpus[base + i + 1]]) +
                 std::log(sum_exp);
        }
        std::cout << " [" << c << "]"
                  << std::exp(nll / static_cast<double>((c + 1) *
                                                        (kCtx - 1 - kFirst)));
      }
      const double ppl = std::exp(nll / static_cast<double>(scored));
      const bool ppl_pass = ppl_ratio > 0.0
                                ? ppl <= ppl_ref * ppl_ratio
                                : std::fabs(ppl - ppl_ref) / ppl_ref <= 0.01;
      if (ppl_ratio > 0.0) {
        ppl_ok = ppl_pass;
      }
      std::cout << (ppl_pass ? "PASS " : "FAIL ") << "ppl " << ppl << " (ref "
                << ppl_ref << ", " << scored << " tokens"
                << (ppl_ratio > 0.0
                        ? ", gate ppl <= " + std::to_string(ppl_ref * ppl_ratio)
                        : ", report-only")
                << ")\n";
    }

    // I5A.5: first speed numbers (host wall around the synchronous decode
    // steps; report-only). Per file: 128 generated tokens after the 27-token
    // prompt and after a 512-token prompt, plus the token-by-token prompt
    // time. SUPERROC_INK_SPEED=1 turns it on.
    if (std::getenv("SUPERROC_INK_SPEED") != nullptr) {
      const auto time_seconds = [&](const std::string& label,
                                    const std::vector<TokenId>& prompt,
                                    std::size_t n_gen) {
        executor->Reset();
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < prompt.size(); ++i) {
          (void)executor->ForwardToken(prompt[i], static_cast<std::uint32_t>(i),
                                       true);
        }
        const auto t1 = std::chrono::steady_clock::now();
        TokenId next = executor->ForwardToken(
            prompt.back(), static_cast<std::uint32_t>(prompt.size() - 1), true);
        const auto t2 = std::chrono::steady_clock::now();
        for (std::size_t step = 0; step < n_gen; ++step) {
          next = executor->ForwardToken(
              next, static_cast<std::uint32_t>(prompt.size() + step), true);
        }
        const auto t3 = std::chrono::steady_clock::now();
        (void)next;
        const double prompt_s = std::chrono::duration<double>(t1 - t0).count();
        const double gen_s = std::chrono::duration<double>(t3 - t2).count();
        std::cout << "SPEED " << label << " prompt_tokens=" << prompt.size()
                  << " prompt_s=" << prompt_s << " decode_s=" << gen_s
                  << " decode_ms_per_tok="
                  << gen_s * 1000.0 / static_cast<double>(n_gen)
                  << " decode_tok_per_s=" << static_cast<double>(n_gen) / gen_s
                  << "\n";
      };
      time_seconds("prompt27", prompt_tokens, 128);
      std::vector<TokenId> prompt512;
      {
        const auto corpus = Tokenize(tokenizer, ReadFile(ppl_path));
        for (std::size_t i = 0; i < 512 && i < corpus.size(); ++i) {
          prompt512.push_back(corpus[i]);
        }
      }
      if (prompt512.size() == 512) {
        time_seconds("prompt512", prompt512, 128);
      }
      // Decode at depth. SUPERROC_INK_DEPTH=N feeds an N-token prompt
      // token by token, then times 32 decode tokens (report-only).
      if (const char* depth_env = std::getenv("SUPERROC_INK_DEPTH")) {
        const std::size_t depth = std::stoul(depth_env);
        std::vector<TokenId> prompt_depth;
        {
          const auto corpus = Tokenize(tokenizer, ReadFile(ppl_path));
          for (std::size_t i = 0; i < depth && i < corpus.size(); ++i) {
            prompt_depth.push_back(corpus[i]);
          }
        }
        if (!prompt_depth.empty()) {
          time_seconds("prompt" + std::to_string(prompt_depth.size()),
                       prompt_depth, 32);
        }
      }
    }

    // I5A: SUPERROC_INK_SKIP_SUMS=1 reports the sums without gating (F16 KV
    // and FP4 experts move them legitimately); the PPL ratio gate feeds the
    // verdict only when SUPERROC_INK_PPL_RATIO is set.
    const bool skip_sums = std::getenv("SUPERROC_INK_SKIP_SUMS") != nullptr;
    const bool verdict = (sums_ok || skip_sums) && greedy_ok && ppl_ok;
    std::cout << "INKLING2_FORWARD " << (verdict ? "PASS" : "FAIL")
              << " (greedy " << greedy_matched << "/" << records.size()
              << " min " << greedy_min << ", sums " << failed << "/"
              << reference.size() << (skip_sums ? " report-only" : "")
              << ", ppl "
              << (ppl_ratio > 0.0 ? (ppl_ok ? "gate-pass" : "gate-FAIL")
                                  : "report-only")
              << ")\n";
    Expect(verdict, "gates: sums " + std::to_string(failed) + " of " +
                        std::to_string(reference.size()) +
                        " outside tolerance, greedy " +
                        std::to_string(greedy_matched) + " of " +
                        std::to_string(records.size()) +
                        " continuations match");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_forward_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
