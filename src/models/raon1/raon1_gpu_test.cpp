// raon1_gpu_test -- the ROCm engine against the CPU oracle.
//
// One prompt (the second line of the prompt set, rendered through the chat
// template like the reference test does), fed token by token through
// Model::Step. Then:
//   * a per-op comparison at the prompt's last position: the GPU trace against
//     ReferenceModel's trace, op by op, each with cos and rel_max. The exit
//     code rests on the state after each block and the logits (cos >= 0.995)
//     and on the same next token. The table's verdict at 0.9999 is a bring-up
//     aid that a healthy engine misses on many lines: the reference computes
//     in F32, and ffn_moe_gate / up / down show the expert of the last slot,
//     which is another one where two experts are almost tied. The MoE top-k is
//     compared as a set;
//   * greedy decode of --tokens ids (default 64) against llama.cpp's
//     return_tokens (--gen FILE, its /completion JSON), first difference
//     reported;
//   * decode tokens/second over the greedy steps.
//
// Usage:
//   raon1_gpu_test <model.gguf> [--prompts FILE] [--gen FILE] [--tokens N]
//                  [--report FILE] [--json FILE]
//
// Needs the GPU: build with ENGINE_ENABLE_HIP and run it on a free GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"
#include "src/models/raon1/engine.hpp"
#include "src/models/raon1/reference.hpp"
#include "src/models/raon1/weights.hpp"
#include "tests/testing/or_inf.hpp"

namespace raon1 = superroc::models::raon1;
namespace chat = superroc::models::raon1::chat;
namespace tok = superroc::tokenization;

namespace {

constexpr const char* kFallbackPrompt =
    "A train leaves at 9:15 and travels 210 km at 84 km/h. When does it "
    "arrive?";

constexpr double kCosMin = 0.9999;
// The regression verdict (the exit code) is looser than the table's 0.9999
// column, which is a bring-up aid: with quantized weights and activations a
// healthy engine keeps the residual stream after each block and the final
// logits above 0.998 against the F32 reference, and a wrong kernel drops them
// far below this bound from the first block on.
constexpr double kRegressionCosMin = 0.995;

int Fail(const std::string& what) {
  std::fprintf(stderr, "raon1_gpu_test: %s\n", what.c_str());
  return 1;
}

std::string ReadFileText(const std::string& path, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr) {
      *error = "cannot open " + path;
    }
    return {};
  }
  std::string out((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>());
  if (in.bad()) {
    if (error != nullptr) {
      *error = "cannot read " + path;
    }
    return {};
  }
  return out;
}

/// The prompt carried by the second line of a JSON-lines file (the shape the
/// lane's prompts6.jsonl uses: the last user message).
std::string PromptFromFile(const std::string& path, std::string* how) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *how = "cannot open " + path;
    return {};
  }
  std::string line;
  if (!std::getline(in, line) || !std::getline(in, line)) {
    *how = path + " has no second line";
    return {};
  }
  while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
    line.pop_back();
  }
  try {
    const superroc::json::Value v = superroc::json::parse(line);
    if (!v.is_object()) {
      *how = "line 2 of " + path + " is not a JSON object";
      return {};
    }
    for (const char* key : {"prompt", "text", "content", "user"}) {
      if (const auto* m = v.find(key); m != nullptr && m->is_string()) {
        *how = std::string("line 2 of ") + path + " (member \"" + key + "\")";
        return m->str();
      }
    }
    if (const auto* msgs = v.find("messages");
        msgs != nullptr && msgs->is_array() && !msgs->items().empty()) {
      const auto& items = msgs->items();
      for (std::size_t i = items.size(); i-- > 0;) {
        const superroc::json::Value& msg = items[i];
        if (!msg.is_object()) {
          continue;
        }
        const auto* content = msg.find("content");
        if (content == nullptr || !content->is_string()) {
          continue;
        }
        const std::string role = msg.member_str("role");
        if (!role.empty() && role != "user") {
          continue;
        }
        *how = "line 2 of " + path + " (messages[" + std::to_string(i) +
               "].content)";
        return content->str();
      }
    }
    *how = "line 2 of " + path + " has no user message";
  } catch (const std::exception& e) {
    *how = std::string("cannot parse line 2 of ") + path + ": " + e.what();
  }
  return {};
}

/// llama.cpp's /completion greedy ids: every `generated[].id`.
bool LoadGeneratedIds(const std::string& path, std::vector<std::int32_t>* ids,
                      std::string* error) {
  const std::string text = ReadFileText(path, error);
  if (text.empty()) {
    return false;
  }
  try {
    const superroc::json::Value v = superroc::json::parse(text);
    const auto* gen = v.find("generated");
    if (gen == nullptr || !gen->is_array()) {
      *error = path + " has no generated array";
      return false;
    }
    ids->clear();
    for (const auto& e : gen->items()) {
      const auto* id = e.find("id");
      if (id == nullptr || !id->is_number()) {
        *error = path + " has a generated entry without a numeric id";
        return false;
      }
      ids->push_back(static_cast<std::int32_t>(id->as_size()));
    }
    return true;
  } catch (const std::exception& e) {
    *error = std::string("cannot parse ") + path + ": " + e.what();
    return false;
  }
}

/// Last value traced per (block, name): one prompt position's operators.
class OpMap {
public:
  struct Entry {
    std::vector<float> data;
    std::size_t count{0};
  };
  using Key = std::pair<std::int32_t, std::string>;

  void Add(std::uint32_t block, const char* name, const float* data,
           std::size_t n) {
    Key key{static_cast<std::int32_t>(block), std::string(name)};
    Entry& e = map_[key];
    e.data.assign(data, data + n);
    ++e.count;
  }
  void SetTrace(raon1::Trace* slot) {
    *slot = [this](std::uint32_t block, const char* name, const float* data,
                   std::size_t n) { Add(block, name, data, n); };
  }
  [[nodiscard]] const std::map<Key, Entry>& map() const { return map_; }
  [[nodiscard]] bool empty() const { return map_.empty(); }

private:
  std::map<Key, Entry> map_;
};

struct Metrics {
  bool same_size{false};
  double cos{std::numeric_limits<double>::quiet_NaN()};
  double rel{0.0};
};

Metrics Compare(const float* ours, std::size_t no, const float* ref,
                std::size_t nr) {
  Metrics m;
  if (no != nr || no == 0) {
    return m;
  }
  m.same_size = true;
  double dot = 0.0;
  double nn_a = 0.0;
  double nn_b = 0.0;
  double max_ref = 0.0;
  double max_diff = 0.0;
  for (std::size_t i = 0; i < no; ++i) {
    const double a = static_cast<double>(ours[i]);
    const double b = static_cast<double>(ref[i]);
    dot += a * b;
    nn_a += a * a;
    nn_b += b * b;
    // A NaN difference must fail the gate, not read as zero.
    max_diff = std::max(max_diff, superroc::test::OrInf(std::fabs(a - b)));
    max_ref = std::max(max_ref, std::fabs(b));
  }
  m.cos = (nn_a > 0.0 && nn_b > 0.0) ? dot / (std::sqrt(nn_a) * std::sqrt(nn_b))
                                     : std::numeric_limits<double>::quiet_NaN();
  m.rel = max_ref > 0.0 ? max_diff / max_ref
                        : std::numeric_limits<double>::infinity();
  return m;
}

/// The MoE top-k ids compared as sets (the values are ids stored as floats).
bool SameIdSet(const float* a, std::size_t na, const float* b, std::size_t nb) {
  if (na != nb) {
    return false;
  }
  std::vector<std::int32_t> x(na);
  std::vector<std::int32_t> y(nb);
  for (std::size_t i = 0; i < na; ++i) {
    x[i] = static_cast<std::int32_t>(a[i]);
    y[i] = static_cast<std::int32_t>(b[i]);
  }
  std::sort(x.begin(), x.end());
  std::sort(y.begin(), y.end());
  return x == y;
}

std::string IdList(const float* v, std::size_t n) {
  std::string out;
  for (std::size_t i = 0; i < n; ++i) {
    if (i > 0) {
      out += ",";
    }
    out += std::to_string(static_cast<std::int32_t>(v[i]));
  }
  return out;
}

double NowSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  // The artifact is the first argument, or RAON1_TARGET_MODEL when the test
  // runs under ctest. With neither it is skipped (SKIP_RETURN_CODE 77).
  const bool model_from_arg = argc >= 2 && argv[1][0] != '-';
  const char* env_model = std::getenv("RAON1_TARGET_MODEL");
  if (!model_from_arg && (env_model == nullptr || env_model[0] == '\0')) {
    std::printf(
        "raon1_gpu_test: skipped (usage: raon1_gpu_test <model.gguf> "
        "[--prompts FILE] [--gen FILE] [--tokens N] [--report FILE] "
        "[--json FILE]; or set RAON1_TARGET_MODEL)\n");
    return 77;
  }
  const std::string model_path = model_from_arg ? argv[1] : env_model;
  std::string prompts_file;
  std::string gen_file;
  std::string report_file;
  std::string json_file;
  std::uint32_t max_tokens = 64;

  for (int i = model_from_arg ? 2 : 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "raon1_gpu_test: %s needs a value\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--prompts") {
      prompts_file = next("--prompts");
    } else if (arg == "--gen") {
      gen_file = next("--gen");
    } else if (arg == "--tokens") {
      max_tokens = static_cast<std::uint32_t>(
          std::strtoul(next("--tokens").c_str(), nullptr, 10));
    } else if (arg == "--report") {
      report_file = next("--report");
    } else if (arg == "--json") {
      json_file = next("--json");
    } else {
      std::fprintf(stderr, "raon1_gpu_test: unknown option %s\n", arg.c_str());
      return 2;
    }
  }

  std::string how;
  std::string prompt;
  if (!prompts_file.empty()) {
    prompt = PromptFromFile(prompts_file, &how);
  }
  if (prompt.empty()) {
    prompt = kFallbackPrompt;
    how = how.empty() ? "built-in fallback prompt"
                      : how + "; using the built-in fallback prompt";
  }
  std::fprintf(stderr, "raon1_gpu_test: prompt from %s\n", how.c_str());

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    return Fail("cannot open " + model_path + ": " + error);
  }
  auto weights = raon1::ModelWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    return Fail("cannot bind " + model_path + ": " + error);
  }
  const raon1::Config& c = weights->config;
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer) {
    return Fail("cannot build the tokenizer: " + error);
  }
  tok::TokenizerOptions topt;
  topt.parse_special_tokens = true;

  std::vector<chat::Message> messages{{"user", prompt, ""}};
  chat::RenderOptions ropts;
  ropts.add_generation_prompt = true;
  ropts.enable_thinking = true;
  std::string chat_error;
  const auto rendered = chat::RenderChat(messages, ropts, &chat_error);
  if (!rendered.has_value()) {
    return Fail("chat template: " + chat_error);
  }
  const std::vector<tok::TokenId> prompt_tokens =
      tokenizer->Encode(*rendered, topt);
  if (prompt_tokens.empty()) {
    return Fail("the prompt encoded to zero tokens");
  }
  std::printf("PROMPT_TOKENS %zu:", prompt_tokens.size());
  for (const auto t : prompt_tokens) {
    std::printf(" %u", t);
  }
  std::printf("\n");
  std::fflush(stdout);

  // ---- the GPU model ----
  raon1::ModelOptions mopts;
  mopts.backend = raon1::BackendKind::kRocm;
  const double load_t0 = NowSeconds();
  auto model = raon1::Model::Load(model_path, mopts, &error);
  if (!model) {
    return Fail(error);
  }
  const double load_s = NowSeconds() - load_t0;
  std::printf("GPU_LOAD sec %.3f resident_bytes %zu\n", load_s,
              model->ResidentBytes());

  const std::uint32_t session_ctx =
      static_cast<std::uint32_t>(prompt_tokens.size() + max_tokens + 16);
  auto session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, session_ctx, &error);
  if (!session) {
    return Fail(error);
  }
  std::printf("SESSION state_bytes %zu max_ctx %u\n", session->AllocatedBytes(),
              session_ctx);

  // ---- the CPU oracle, with a small cache (we only run the prompt) ----
  raon1::ReferenceModel reference(
      *weights, static_cast<std::uint32_t>(prompt_tokens.size() + 8));

  OpMap gpu_ops;
  OpMap cpu_ops;
  raon1::Trace gpu_trace;
  gpu_ops.SetTrace(&gpu_trace);

  std::vector<float> ref_logits;

  // ---- prompt: all but the last position untraced ----
  const std::size_t n_prompt = prompt_tokens.size();
  double prefill_s = 0.0;
  {
    const double t0 = NowSeconds();
    for (std::size_t i = 0; i + 1 < n_prompt; ++i) {
      if (!session->Evaluate(static_cast<std::int32_t>(prompt_tokens[i]),
                             &error)) {
        return Fail("gpu prompt token " + std::to_string(i) + ": " + error);
      }
    }
    prefill_s = NowSeconds() - t0;
  }
  for (std::size_t i = 0; i + 1 < n_prompt; ++i) {
    if (!reference.Step(static_cast<std::int32_t>(prompt_tokens[i]), ref_logits,
                        &error)) {
      return Fail("cpu prompt token " + std::to_string(i) + ": " + error);
    }
  }

  // ---- the last prompt position, traced on both sides ----
  model->SetTrace(gpu_trace);
  if (!session->Evaluate(static_cast<std::int32_t>(prompt_tokens[n_prompt - 1]),
                         &error)) {
    return Fail("gpu last prompt token: " + error);
  }
  model->SetTrace(raon1::Trace{});
  raon1::Trace cpu_trace;
  cpu_ops.SetTrace(&cpu_trace);
  reference.SetTrace(cpu_trace);
  if (!reference.Step(static_cast<std::int32_t>(prompt_tokens[n_prompt - 1]),
                      ref_logits, &error)) {
    return Fail("cpu last prompt token: " + error);
  }
  reference.SetTrace(raon1::Trace{});

  std::FILE* rep = nullptr;
  if (!report_file.empty()) {
    rep = std::fopen(report_file.c_str(), "w");
    if (rep == nullptr) {
      return Fail("cannot write " + report_file);
    }
  }
  struct Emit {
    std::FILE* rep{nullptr};
    void operator()(const char* fmt, ...) const {
      va_list ap;
      va_start(ap, fmt);
      std::vfprintf(stdout, fmt, ap);
      va_end(ap);
      if (rep != nullptr) {
        va_start(ap, fmt);
        std::vfprintf(rep, fmt, ap);
        va_end(ap);
      }
    }
  };
  const Emit emit{rep};
  emit("PROMPT_TOKENS %zu\n", n_prompt);
  emit("GPU_LOAD sec %.3f resident_bytes %zu\n", load_s,
       model->ResidentBytes());
  emit("SESSION state_bytes %zu max_ctx %u\n", session->AllocatedBytes(),
       session_ctx);

  // ---- per-op comparison, CPU map order (block, name) ----
  std::size_t compared = 0;
  std::size_t failures = 0;
  std::size_t missing = 0;
  std::size_t topk_ok = 0;
  std::size_t topk_n = 0;
  double worst_cos = 2.0;
  std::int32_t worst_block = 0;
  std::string worst_name;
  std::string mla_v_note;
  std::size_t regressions = 0;
  std::string first_regression;
  emit(
      "# op table: GPU vs CPU reference, last prompt position. Its verdict "
      "(cos >= 0.9999) does NOT decide the result, REGRESSION_CHECK does.\n");
  emit("#block\tname\tn\tcos\trel_max\tverdict\n");
  for (const auto& [key, ce] : cpu_ops.map()) {
    const std::int32_t block = key.first;
    const std::string& name = key.second;
    const auto it = gpu_ops.map().find(key);
    if (name == "mla_v") {
      if (it == gpu_ops.map().end()) {
        mla_v_note =
            "mla_v is not observable from the GPU: ling3's fused MLA kernel "
            "does not emit the per-head latent (no new kernel was allowed)";
        continue;
      }
    }
    if (it == gpu_ops.map().end()) {
      ++missing;
      emit("MISSING\t%d\t%s\tn %zu\n", block, name.c_str(), ce.data.size());
      continue;
    }
    const std::vector<float>& ge = it->second.data;
    if (name == "ffn_moe_topk") {
      ++topk_n;
      const bool ok =
          SameIdSet(ge.data(), ge.size(), ce.data.data(), ce.data.size());
      if (ok) {
        ++topk_ok;
      }
      emit("%d\t%s\t%zu\tset\tids[%s] vs [%s]\t%s\n", block, name.c_str(),
           ce.data.size(), IdList(ge.data(), ge.size()).c_str(),
           IdList(ce.data.data(), ce.data.size()).c_str(),
           ok ? "pass" : "FAIL");
      if (!ok) {
        ++failures;
      }
      continue;
    }
    const Metrics m =
        Compare(ge.data(), ge.size(), ce.data.data(), ce.data.size());
    if (!m.same_size) {
      ++failures;
      emit("%d\t%s\tshape %zu vs %zu\t-\t-\tFAIL\n", block, name.c_str(),
           ge.size(), ce.data.size());
      continue;
    }
    ++compared;
    const bool ok = std::isfinite(m.cos) && m.cos >= kCosMin;
    if (!ok) {
      ++failures;
    }
    const bool is_logits = name == "result_output";
    if (name == "l_out" || is_logits) {
      bool regressed = !(std::isfinite(m.cos) && m.cos >= kRegressionCosMin);
      if (is_logits && !ge.empty() &&
          std::max_element(ge.begin(), ge.end()) - ge.begin() !=
              std::max_element(ce.data.begin(), ce.data.end()) -
                  ce.data.begin()) {
        regressed = true;  // the two sides pick a different next token
      }
      if (regressed) {
        if (regressions == 0) {
          first_regression = "block " + std::to_string(block) + " " + name;
        }
        ++regressions;
      }
    }
    if (std::isfinite(m.cos) && m.cos < worst_cos) {
      worst_cos = m.cos;
      worst_block = block;
      worst_name = name;
    }
    emit("%d\t%s\t%zu\t%.9f\t%.4e\t%s\n", block, name.c_str(), ce.data.size(),
         m.cos, m.rel, ok ? "pass" : "FAIL");
  }
  if (!mla_v_note.empty()) {
    emit("#note: %s\n", mla_v_note.c_str());
  }
  emit(
      "OP_SUMMARY compared %zu failures %zu missing %zu topk_set %zu/%zu "
      "worst_cos %.9f at block %d %s\n",
      compared, failures, missing, topk_ok, topk_n, worst_cos, worst_block,
      worst_name.c_str());
  emit("GPU_OPS %zu CPU_OPS %zu\n", gpu_ops.map().size(), cpu_ops.map().size());
  emit("REGRESSION_CHECK l_out and logits cos >= %.3f, same next token: %s\n",
       kRegressionCosMin,
       regressions == 0 ? "pass" : ("FAIL at " + first_regression).c_str());
  std::fflush(stdout);

  // ---- greedy decode, compared with llama.cpp ----
  std::vector<std::int32_t> ref_gen;
  if (!gen_file.empty()) {
    if (!LoadGeneratedIds(gen_file, &ref_gen, &error)) {
      return Fail(error);
    }
  } else {
    std::fprintf(stderr, "raon1_gpu_test: --gen not given; no id comparison\n");
  }

  std::vector<std::int32_t> generated;
  double decode_s = 0.0;
  double decode_steps = 0.0;
  if (max_tokens > 0) {
    generated.push_back(session->Argmax());
    const double t0 = NowSeconds();
    for (std::uint32_t i = 1; i < max_tokens; ++i) {
      if (!session->Evaluate(generated.back(), &error)) {
        return Fail("gpu decode token " + std::to_string(i) + ": " + error);
      }
      generated.push_back(session->Argmax());
    }
    decode_s = NowSeconds() - t0;
    decode_steps = max_tokens > 1 ? static_cast<double>(max_tokens - 1) : 1.0;
    std::printf("DECODE_TOK_S %.3f (%u tokens, %.3f s over %.0f steps)\n",
                decode_steps / decode_s, max_tokens, decode_s, decode_steps);
    std::printf(
        "PREFILL_TOK_S %.3f (%zu tokens, %.3f s)\n",
        prefill_s > 0.0 ? static_cast<double>(n_prompt - 1) / prefill_s : 0.0,
        n_prompt - 1, prefill_s);
  }

  std::size_t equal = 0;
  std::size_t first_diff = static_cast<std::size_t>(-1);
  const std::size_t n_cmp = std::min(
      {generated.size(), ref_gen.size(), static_cast<std::size_t>(max_tokens)});
  for (std::size_t i = 0; i < n_cmp; ++i) {
    if (generated[i] == ref_gen[i]) {
      ++equal;
    } else if (first_diff == static_cast<std::size_t>(-1)) {
      first_diff = i;
    }
  }
  std::printf("GREEDY_IDS gpu %zu:", generated.size());
  for (const auto t : generated) {
    std::printf(" %d", t);
  }
  std::printf("\n");
  std::printf("GREEDY ids equal %zu/%zu\n", equal,
              std::min(static_cast<std::size_t>(max_tokens), ref_gen.size()));
  if (first_diff != static_cast<std::size_t>(-1) &&
      first_diff < ref_gen.size()) {
    std::printf("GREEDY_FIRST_DIFF %zu gpu %d ref %d\n", first_diff,
                generated[first_diff], ref_gen[first_diff]);
  }

  const double decode_tok_s = decode_s > 0.0 ? decode_steps / decode_s : 0.0;
  const double prefill_tok_s =
      prefill_s > 0.0 ? static_cast<double>(n_prompt - 1) / prefill_s : 0.0;

  // ---- decode speed on the bench protocol: `bench -p 16 -n 64` ----
  // A fresh sequence, 16 prompt tokens, then 64 one-token decode steps; only
  // the 64 steps are timed (the first generated id comes free with the prompt
  // pass, as in bench).
  double bench_tok_s = 0.0;
  const std::size_t bench_prompt = std::min<std::size_t>(16, n_prompt);
  if (max_tokens > 0) {
    session->Reset();
    for (std::size_t i = 0; i < bench_prompt; ++i) {
      if (!session->Evaluate(prompt_tokens[i], &error)) {
        return Fail("gpu bench prompt token " + std::to_string(i) + ": " +
                    error);
      }
    }
    std::int32_t next = session->Argmax();
    const double t0 = NowSeconds();
    for (std::uint32_t i = 0; i < max_tokens; ++i) {
      if (!session->Evaluate(next, &error)) {
        return Fail("gpu bench decode token " + std::to_string(i) + ": " +
                    error);
      }
      next = session->Argmax();
    }
    const double bench_s = NowSeconds() - t0;
    bench_tok_s =
        bench_s > 0.0 ? static_cast<double>(max_tokens) / bench_s : 0.0;
    std::printf("BENCH_DECODE_TOK_S %.3f (p %zu n %u, %.3f s)\n", bench_tok_s,
                bench_prompt, max_tokens, bench_s);
  }

  if (rep != nullptr) {
    std::fclose(rep);
  }

  if (!json_file.empty()) {
    std::FILE* jf = std::fopen(json_file.c_str(), "w");
    if (jf == nullptr) {
      return Fail("cannot write " + json_file);
    }
    std::fprintf(jf, "{\n");
    std::fprintf(jf, "  \"prompt_tokens\": %zu,\n", n_prompt);
    std::fprintf(jf, "  \"gpu_load_seconds\": %.3f,\n", load_s);
    std::fprintf(jf, "  \"resident_bytes\": %zu,\n", model->ResidentBytes());
    std::fprintf(jf, "  \"ops_compared\": %zu,\n", compared);
    std::fprintf(jf, "  \"ops_failed\": %zu,\n", failures);
    std::fprintf(jf, "  \"ops_missing\": %zu,\n", missing);
    std::fprintf(jf, "  \"topk_set_equal\": %zu,\n", topk_ok);
    std::fprintf(jf, "  \"topk_blocks\": %zu,\n", topk_n);
    std::fprintf(jf, "  \"worst_cos\": %.9f,\n",
                 std::isfinite(worst_cos) ? worst_cos : 0.0);
    std::fprintf(jf, "  \"worst_block\": %d,\n", worst_block);
    std::fprintf(jf, "  \"worst_name\": \"%s\",\n", worst_name.c_str());
    std::fprintf(jf, "  \"greedy_equal\": %zu,\n", equal);
    std::fprintf(
        jf, "  \"greedy_total\": %zu,\n",
        std::min(static_cast<std::size_t>(max_tokens), ref_gen.size()));
    std::fprintf(jf, "  \"first_diff\": %lld,\n",
                 first_diff == static_cast<std::size_t>(-1)
                     ? -1LL
                     : static_cast<long long>(first_diff));
    std::fprintf(jf, "  \"prefill_tokens\": %zu,\n", n_prompt - 1);
    std::fprintf(jf, "  \"prefill_seconds\": %.3f,\n", prefill_s);
    std::fprintf(jf, "  \"prefill_tok_s\": %.3f,\n", prefill_tok_s);
    std::fprintf(jf, "  \"decode_steps\": %.0f,\n", decode_steps);
    std::fprintf(jf, "  \"decode_seconds\": %.3f,\n", decode_s);
    std::fprintf(jf, "  \"decode_tok_s\": %.3f,\n", decode_tok_s);
    std::fprintf(jf, "  \"bench_prompt_tokens\": %zu,\n", bench_prompt);
    std::fprintf(jf, "  \"bench_decode_tok_s\": %.3f\n", bench_tok_s);
    std::fprintf(jf, "}\n");
    std::fclose(jf);
    std::printf("JSON %s\n", json_file.c_str());
  }
  if (!report_file.empty()) {
    std::printf("REPORT %s\n", report_file.c_str());
  }
  // A residual stream or logits that left the reference fails the run: the
  // table alone was easy to miss while the process still exited 0.
  if (regressions > 0) {
    std::fprintf(stderr,
                 "raon1_gpu_test: the engine left the CPU reference at %s "
                 "(%zu of the block outputs and logits below %.3f or a "
                 "different next token)\n",
                 first_regression.c_str(), regressions, kRegressionCosMin);
    return 1;
  }
  return 0;
}
