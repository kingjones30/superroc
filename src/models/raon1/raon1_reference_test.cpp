// raon1_reference_test -- drives the Raon-1 mini CPU reference forward.
//
// Loads the GGUF, binds every tensor, builds the tokenizer, renders one user
// turn through the chat template, feeds the prompt token by token and then
// decodes greedily. Prints the prompt ids, the top-5 logits at the first
// generated position, the generated ids and their text, and the seconds per
// token, then one RESULT line for the lane log.
//
// Usage:
//   raon1_reference_test <model.gguf> [--prompt TEXT] [--prompts FILE]
//                        [--tokens N] [--trace]
//
// The divergence hunt against llama.cpp adds:
//   --template FILE         encode FILE's exact bytes (the llama.cpp template)
//   --encode-file FILE      print the tokenizer's ids of FILE and exit
//   --tokenizer-check IDS   compare --template's ids with IDS (llama.cpp
//                           /tokenize JSON) and exit
//   --ids IDS               prompt token ids from the /tokenize JSON
//   --teacher-forced GEN    teacher-force llama.cpp's greedy ids in GEN (its
//                           /completion JSON) and compare top-1/top-5
//   --sums FILE             accumulate per-op tensor sums (all positions and
//                           the last position) over the prompt into FILE
//   --previews FILE         per-op element previews (first trace's first 3 and
//                           last trace's last 3) into FILE, in dump order
//   --rows FILE             per-op, per-trace element previews (every prompt
//                           position's first 3 and last 3), one line per trace
//
// --prompts names a JSON-lines file; its second line is used, through the
// first string member named "prompt", "text", "content" or "user". Without a
// usable file the built-in fallback prompt is used. CPU only: no HIP, no GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"
#include "src/models/raon1/reference.hpp"
#include "src/models/raon1/weights.hpp"

namespace raon1 = superroc::models::raon1;
namespace chat = superroc::models::raon1::chat;
namespace tok = superroc::tokenization;

namespace {

constexpr const char* kFallbackPrompt =
    "A train leaves at 9:15 and travels 210 km at 84 km/h. When does it "
    "arrive?";

int Fail(const std::string& what) {
  std::fprintf(stderr, "raon1_reference_test: %s\n", what.c_str());
  return 1;
}

/// A whole file, byte for byte (the llama.cpp template must be tokenized
/// exactly as written, including a trailing newline).
std::string ReadFileBytes(const std::string& path, std::string* error) {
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

std::string ReadFileText(const std::string& path, std::string* error) {
  return ReadFileBytes(path, error);
}

/// The second line of a JSON-lines file, as the prompt string it carries.
std::string PromptFromFile(const std::string& path, std::string* how) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *how = "cannot open " + path;
    return {};
  }
  std::string line;
  if (!std::getline(in, line)) {
    *how = path + " has no second line";
    return {};
  }
  if (!std::getline(in, line)) {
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
    // The lane's prompts file shape: {"messages": [{"role": "user",
    // "content": "..."}]}. Take the last user message.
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
    *how = "line 2 of " + path +
           " has no string member prompt/text/content/user or user message";
  } catch (const std::exception& e) {
    *how = std::string("cannot parse line 2 of ") + path + ": " + e.what();
  }
  return {};
}

/// Escapes the control characters that would break the one-line RESULT
/// record; the human-readable TEXT line above keeps the raw decoded bytes.
std::string EscapeForResultLine(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (const char c : s) {
    switch (c) {
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
        break;
    }
  }
  return out;
}

/// Prompt ids from a llama.cpp /tokenize JSON: every `tokens[].id`.
bool LoadPromptIds(const std::string& path, std::vector<tok::TokenId>* ids,
                   std::string* error) {
  const std::string text = ReadFileText(path, error);
  if (text.empty()) {
    return false;
  }
  try {
    const superroc::json::Value v = superroc::json::parse(text);
    const auto* tokens = v.find("tokens");
    if (tokens == nullptr || !tokens->is_array()) {
      *error = path + " has no tokens array";
      return false;
    }
    ids->clear();
    for (const auto& t : tokens->items()) {
      const auto* id = t.find("id");
      if (id == nullptr || !id->is_number()) {
        *error = path + " has a token without a numeric id";
        return false;
      }
      ids->push_back(static_cast<tok::TokenId>(id->as_size()));
    }
    return true;
  } catch (const std::exception& e) {
    *error = std::string("cannot parse ") + path + ": " + e.what();
    return false;
  }
}

/// One llama.cpp /completion entry: the sampled id and its top-5 ids.
struct RefPosition {
  tok::TokenId id{tok::kInvalidTokenId};
  std::vector<tok::TokenId> top5;
};

bool LoadGenerated(const std::string& path, std::vector<RefPosition>* out,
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
    out->clear();
    for (const auto& e : gen->items()) {
      RefPosition pos;
      const auto* id = e.find("id");
      if (id == nullptr || !id->is_number()) {
        *error = path + " has a generated entry without a numeric id";
        return false;
      }
      pos.id = static_cast<tok::TokenId>(id->as_size());
      if (const auto* top = e.find("top5"); top != nullptr && top->is_array()) {
        for (const auto& t : top->items()) {
          const auto* tid = t.find("id");
          if (tid != nullptr && tid->is_number()) {
            pos.top5.push_back(static_cast<tok::TokenId>(tid->as_size()));
          }
        }
      }
      out->push_back(std::move(pos));
    }
    return true;
  } catch (const std::exception& e) {
    *error = std::string("cannot parse ") + path + ": " + e.what();
    return false;
  }
}

/// Indices of the k largest logits, descending (ties keep the lower id, the
/// same argmax order the greedy loop uses).
std::vector<std::size_t> TopK(const std::vector<float>& logits, std::size_t k) {
  k = std::min(k, logits.size());
  std::vector<std::size_t> order(logits.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::partial_sort(
      order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k),
      order.end(),
      [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
  order.resize(k);
  return order;
}

/// log(softmax) of every logit, accumulated in double like the reference
/// engine's sampler.
std::vector<double> LogSoftmax(const std::vector<float>& logits) {
  double mx = -std::numeric_limits<double>::infinity();
  for (const float v : logits) {
    mx = std::max(mx, static_cast<double>(v));
  }
  double sum = 0.0;
  for (const float v : logits) {
    sum += std::exp(static_cast<double>(v) - mx);
  }
  const double lse = mx + std::log(sum);
  std::vector<double> out(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    out[i] = static_cast<double>(logits[i]) - lse;
  }
  return out;
}

/// Accumulates the traced tensors by (block, name) over the whole prompt,
/// and separately for the last position (llama.cpp's eval callback sums the
/// whole ubatch; its result_norm/logits are the last position only).
class SumCollector {
public:
  struct Key {
    std::int32_t block{0};
    std::string name;
    bool operator<(const Key& o) const {
      return block != o.block ? block < o.block : name < o.name;
    }
  };
  struct Entry {
    double all{0.0};
    double last{0.0};
    std::uint64_t count{0};
    // Element previews in llama.cpp's dump order: the first three elements of
    // the first trace (prompt position 0) and the last three of the most
    // recent trace (prompt position N-1).
    std::size_t n{0};
    float first3[3]{0.0F, 0.0F, 0.0F};
    float last3[3]{0.0F, 0.0F, 0.0F};
  };
  /// One trace's previews: the first three and last three elements. With one
  /// trace per prompt position these line up with the rows llama.cpp prints.
  struct Row {
    std::size_t n{0};
    float first3[3]{0.0F, 0.0F, 0.0F};
    float last3[3]{0.0F, 0.0F, 0.0F};
  };

  void BeginStep() { step_.clear(); }
  void Add(std::uint32_t block, const char* name, const float* data,
           std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      sum += static_cast<double>(data[i]);
    }
    const Key key{static_cast<std::int32_t>(block), std::string(name)};
    if (totals_.find(key) == totals_.end()) {
      order_.push_back(key);
    }
    Entry& e = totals_[key];
    // The per-step value is tracked separately so `last` is one position.
    auto it = step_.find(key);
    double& s = (it == step_.end()) ? step_[key] : it->second;
    s += sum;
    e.all += sum;
    // `count` counts traces; the caller decides what a step is.
    for (std::size_t i = 0; i < 3; ++i) {
      const float head = (i < n) ? data[i] : 0.0F;
      const float tail = (n > i) ? data[n - 1 - i] : 0.0F;
      if (e.count == 0) {
        e.first3[i] = head;
      }
      e.last3[i] = tail;  // reverse order: last3[0] is the final element
    }
    // Per-trace copy for the row comparison (one row per position).
    Row& row = rows_[key].emplace_back();
    row.n = n;
    for (std::size_t j = 0; j < 3; ++j) {
      row.first3[j] = (j < n) ? data[j] : 0.0F;
      row.last3[j] = (n > j) ? data[n - 1 - j] : 0.0F;
    }
    e.n = n;
    e.count += 1;
    (void)s;
  }
  void EndStep() {
    for (const auto& [key, v] : step_) {
      totals_[key].last = v;
    }
    ++steps_;
  }
  [[nodiscard]] const std::vector<Key>& order() const { return order_; }
  [[nodiscard]] const std::map<Key, Entry>& totals() const { return totals_; }

  bool Write(const std::string& path, std::string* error) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
      *error = "cannot open " + path;
      return false;
    }
    std::fprintf(f, "# block\tname\tsum_all\tsum_last\tcount\n");
    for (const Key& key : order_) {
      const auto it = totals_.find(key);
      if (it == totals_.end()) {
        continue;
      }
      const Entry& e = it->second;
      std::fprintf(f, "%d\t%s\t%.9g\t%.9g\t%llu\n", key.block, key.name.c_str(),
                   e.all, e.last, static_cast<unsigned long long>(e.count));
    }
    std::fclose(f);
    return true;
  }

  /// Element previews for the first (position 0) and last (position N-1)
  /// trace of each op, in the order llama.cpp's dump prints them.
  bool WritePreviews(const std::string& path, std::string* error) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
      *error = "cannot open " + path;
      return false;
    }
    std::fprintf(
        f, "# block\tname\tn\tfirst0\tfirst1\tfirst2\tlast0\tlast1\tlast2\n");
    for (const Key& key : order_) {
      const auto it = totals_.find(key);
      if (it == totals_.end()) {
        continue;
      }
      const Entry& e = it->second;
      std::fprintf(
          f, "%d\t%s\t%zu\t%.7g\t%.7g\t%.7g\t%.7g\t%.7g\t%.7g\n", key.block,
          key.name.c_str(), e.n, static_cast<double>(e.first3[0]),
          static_cast<double>(e.first3[1]), static_cast<double>(e.first3[2]),
          static_cast<double>(e.last3[2]), static_cast<double>(e.last3[1]),
          static_cast<double>(e.last3[0]));
    }
    std::fclose(f);
    return true;
  }

  /// Every trace's (first three, last three) elements, one line per trace, so
  /// the comparison can use all prompt positions instead of just the ends.
  bool WriteRows(const std::string& path, std::string* error) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
      *error = "cannot open " + path;
      return false;
    }
    std::fprintf(
        f,
        "# "
        "block\tname\ttrace\tn\tfirst0\tfirst1\tfirst2\tlast0\tlast1\tlast2\n");
    for (const Key& key : order_) {
      const auto it = rows_.find(key);
      if (it == rows_.end()) {
        continue;
      }
      const std::vector<Row>& rs = it->second;
      for (std::size_t t = 0; t < rs.size(); ++t) {
        const Row& r = rs[t];
        std::fprintf(
            f, "%d\t%s\t%zu\t%zu\t%.7g\t%.7g\t%.7g\t%.7g\t%.7g\t%.7g\n",
            key.block, key.name.c_str(), t, r.n,
            static_cast<double>(r.first3[0]), static_cast<double>(r.first3[1]),
            static_cast<double>(r.first3[2]), static_cast<double>(r.last3[2]),
            static_cast<double>(r.last3[1]), static_cast<double>(r.last3[0]));
      }
    }
    std::fclose(f);
    return true;
  }

private:
  std::map<Key, Entry> totals_;
  std::map<Key, std::vector<Row>> rows_;
  std::map<Key, double> step_;
  std::vector<Key> order_;
  std::uint64_t steps_{0};
};

/// Full f32 copies of every traced tensor of the last prompt position,
/// one binary per op (int64 ne[4], then the f32 values) plus a TSV manifest,
/// so the Python comparator can diff against llama.cpp's tensor dump.
class LastStepDumper {
public:
  struct Tensor {
    std::int32_t block{0};
    std::string name;
    std::vector<float> data;
  };

  void BeginStep() { tensors_.clear(); }
  void Add(std::uint32_t block, const char* name, const float* data,
           std::size_t n) {
    Tensor t;
    t.block = static_cast<std::int32_t>(block);
    t.name = name;
    t.data.assign(data, data + n);
    tensors_.push_back(std::move(t));
  }
  [[nodiscard]] std::size_t size() const { return tensors_.size(); }

  bool Write(const std::string& dir, std::string* error) const {
    const std::string index_path = dir + "/index.tsv";
    std::FILE* idx = std::fopen(index_path.c_str(), "w");
    if (idx == nullptr) {
      *error = "cannot open " + index_path;
      return false;
    }
    std::fprintf(idx, "#file\tblock\tname\tllama_name\tn\tsum\n");
    std::map<std::string, std::size_t> used;
    for (const Tensor& t : tensors_) {
      const std::string llama = LlamaName(t);
      const std::string base =
          Prefix(t.block) + "-" + Sanitize(std::string_view(llama));
      std::string fname = base + ".bin";
      const std::size_t seen = used[fname]++;
      if (seen > 0) {
        fname = base + "-" + std::to_string(seen) + ".bin";
      }
      const std::string path = dir + "/" + fname;
      std::FILE* f = std::fopen(path.c_str(), "wb");
      if (f == nullptr) {
        std::fclose(idx);
        *error = "cannot open " + path;
        return false;
      }
      const std::int64_t hdr[4] = {static_cast<std::int64_t>(t.data.size()), 1,
                                   1, 1};
      std::fwrite(hdr, sizeof(hdr), 1, f);
      std::fwrite(t.data.data(), sizeof(float), t.data.size(), f);
      std::fclose(f);
      double sum = 0.0;
      for (const float v : t.data) {
        sum += static_cast<double>(v);
      }
      std::fprintf(idx, "%s\t%d\t%s\t%s\t%zu\t%.9g\n", fname.c_str(), t.block,
                   t.name.c_str(), llama.c_str(), t.data.size(), sum);
    }
    std::fclose(idx);
    return true;
  }

private:
  /// The names e2_compare.py maps ours to: the reference engine names its
  /// graph nodes after the op and appends "-<block>"; the embedding and the
  /// two tail tensors carry no block suffix, and the MLA attention output is
  /// the graph's kqv_out.
  static std::string LlamaName(const Tensor& t) {
    if (t.name == "inp_embd") {
      return "embd";
    }
    if (t.name == "mla_attn_out") {
      return "kqv_out";
    }
    if (t.block < 0) {
      return t.name;
    }
    return t.name + "-" + std::to_string(t.block);
  }
  static std::string Prefix(std::int32_t block) {
    return block >= 0 ? "blk." + std::to_string(block) : std::string("common");
  }
  static std::string Sanitize(std::string_view s) {
    std::string out;
    for (const char c : s) {
      const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                      c == '-';
      if (ok) {
        out += c;
      } else if (out.empty() || out.back() != '_') {
        out += '_';
      }
    }
    return out.empty() ? std::string("unnamed") : out;
  }

  std::vector<Tensor> tensors_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <model.gguf> [--prompt TEXT] [--prompts FILE] "
                 "[--tokens N] [--trace] [--template FILE] "
                 "[--encode-file FILE] [--tokenizer-check IDS] [--ids IDS] "
                 "[--teacher-forced GEN] [--sums FILE] "
                 "[--previews FILE] [--rows FILE] [--dump-dir DIR]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  std::string prompt;
  std::string prompts_file;
  std::string template_file;
  std::string encode_file;
  std::string tokenizer_check;
  std::string ids_file;
  std::string teacher_forced;
  std::string sums_file;
  std::string previews_file;
  std::string rows_file;
  std::string dump_dir;
  std::size_t max_tokens = 24;
  bool trace = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "raon1_reference_test: %s needs a value\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--prompt") {
      prompt = next("--prompt");
    } else if (arg == "--prompts") {
      prompts_file = next("--prompts");
    } else if (arg == "--tokens") {
      max_tokens = std::strtoul(next("--tokens").c_str(), nullptr, 10);
    } else if (arg == "--trace") {
      trace = true;
    } else if (arg == "--template") {
      template_file = next("--template");
    } else if (arg == "--encode-file") {
      encode_file = next("--encode-file");
    } else if (arg == "--tokenizer-check") {
      tokenizer_check = next("--tokenizer-check");
    } else if (arg == "--ids") {
      ids_file = next("--ids");
    } else if (arg == "--teacher-forced") {
      teacher_forced = next("--teacher-forced");
    } else if (arg == "--sums") {
      sums_file = next("--sums");
    } else if (arg == "--previews") {
      previews_file = next("--previews");
    } else if (arg == "--rows") {
      rows_file = next("--rows");
    } else if (arg == "--dump-dir") {
      dump_dir = next("--dump-dir");
    } else {
      std::fprintf(stderr, "raon1_reference_test: unknown option %s\n",
                   arg.c_str());
      return 2;
    }
  }

  std::string how;
  if (prompt.empty() && !prompts_file.empty()) {
    prompt = PromptFromFile(prompts_file, &how);
  }
  if (prompt.empty() && template_file.empty() && ids_file.empty()) {
    prompt = kFallbackPrompt;
    how = how.empty() ? "built-in fallback prompt"
                      : how + "; using the built-in fallback prompt";
  }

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
  std::uint32_t n_mla = 0;
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    n_mla += c.IsMla(i) ? 1U : 0U;
  }
  std::fprintf(
      stderr,
      "raon1_reference_test: arch %s, %u blocks (%u MLA, %u RDA), "
      "hidden %u, vocab %u, hc %u streams\n",
      std::string(
          reader->GetMetadataString("general.architecture").value_or(""))
          .c_str(),
      c.block_count, n_mla, c.block_count - n_mla, c.hidden_size, c.vocab_size,
      c.hc_count);
  std::fprintf(
      stderr, "raon1_reference_test: config keys %u, tensors bound %llu/%llu\n",
      c.key_count, static_cast<unsigned long long>(weights->bound_tensors),
      static_cast<unsigned long long>(reader->GetTensorCount()));

  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer) {
    return Fail("cannot build the tokenizer: " + error);
  }
  const std::string pre(
      reader->GetMetadataString("tokenizer.ggml.pre").value_or(""));
  std::fprintf(stderr,
               "raon1_reference_test: tokenizer pre '%s', vocab %zu, %zu "
               "specials, eos %u\n",
               pre.c_str(), tokenizer->GetVocabSize(),
               tokenizer->SpecialTokens().size(), tokenizer->GetEosTokenId());

  tok::TokenizerOptions topt;
  topt.parse_special_tokens = true;

  // --- encode a file's exact bytes and print the ids. ---
  if (!encode_file.empty()) {
    std::string perr;
    const std::string text = ReadFileBytes(encode_file, &perr);
    if (text.empty() && !perr.empty()) {
      return Fail(perr);
    }
    const std::vector<tok::TokenId> ids = tokenizer->Encode(text, topt);
    std::printf("ENCODED %zu bytes %zu tokens:", text.size(), ids.size());
    for (const auto t : ids) {
      std::printf(" %u", t);
    }
    std::printf("\n");
    return 0;
  }

  // --- our tokens of the exact template vs llama.cpp's. ---
  if (!tokenizer_check.empty()) {
    if (template_file.empty()) {
      return Fail("--tokenizer-check needs --template FILE");
    }
    std::string perr;
    const std::string text = ReadFileBytes(template_file, &perr);
    if (text.empty() && !perr.empty()) {
      return Fail(perr);
    }
    const std::vector<tok::TokenId> ours = tokenizer->Encode(text, topt);
    std::vector<std::size_t> ref_ids;
    std::vector<std::string> ref_pieces;
    {
      const std::string jtext = ReadFileText(tokenizer_check, &perr);
      if (jtext.empty()) {
        return Fail(perr.empty() ? "cannot read " + tokenizer_check : perr);
      }
      try {
        const superroc::json::Value v = superroc::json::parse(jtext);
        const auto* tokens = v.find("tokens");
        if (tokens == nullptr || !tokens->is_array()) {
          return Fail(tokenizer_check + " has no tokens array");
        }
        for (const auto& t : tokens->items()) {
          const auto* id = t.find("id");
          ref_ids.push_back(id != nullptr ? id->as_size() : 0);
          const auto* piece = t.find("piece");
          ref_pieces.push_back(piece != nullptr && piece->is_string()
                                   ? piece->str()
                                   : std::string());
        }
      } catch (const std::exception& e) {
        return Fail(std::string("cannot parse ") + tokenizer_check + ": " +
                    e.what());
      }
    }
    std::printf("TOKENIZER ours %zu ref %zu\n", ours.size(), ref_ids.size());
    const std::size_t n = std::min(ours.size(), ref_ids.size());
    std::size_t first_diff = n;
    std::size_t ndiff = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (ours[i] != ref_ids[i]) {
        if (first_diff == n) {
          first_diff = i;
        }
        ++ndiff;
      }
    }
    if (ours.size() != ref_ids.size()) {
      ndiff += 1;
    }
    std::printf("TOKENIZER_DIFFS %zu\n", ndiff);
    if (first_diff < n) {
      const std::string ours_piece =
          tokenizer->DecodeTokenCopy(ours[first_diff]);
      std::string ref_piece;
      if (first_diff < ref_pieces.size()) {
        ref_piece = ref_pieces[first_diff];
      }
      std::printf("TOKENIZER_FIRST_DIFF %zu ours %u [%s] ref %zu [%s]\n",
                  first_diff, ours[first_diff],
                  EscapeForResultLine(ours_piece).c_str(), ref_ids[first_diff],
                  EscapeForResultLine(ref_piece).c_str());
    } else if (ours.size() != ref_ids.size()) {
      std::printf("TOKENIZER_FIRST_DIFF %zu (length) ours %zu ref %zu\n", n,
                  ours.size(), ref_ids.size());
    } else {
      std::printf("TOKENIZER_IDENTICAL %zu\n", ours.size());
    }
    return 0;
  }

  // --- Resolve the prompt ids for the driven modes. ---
  std::vector<tok::TokenId> prompt_tokens;
  if (!ids_file.empty()) {
    std::string perr;
    if (!LoadPromptIds(ids_file, &prompt_tokens, &perr)) {
      return Fail(perr);
    }
  } else if (!template_file.empty()) {
    std::string perr;
    const std::string text = ReadFileBytes(template_file, &perr);
    if (text.empty() && !perr.empty()) {
      return Fail(perr);
    }
    prompt_tokens = tokenizer->Encode(text, topt);
  } else {
    std::fprintf(stderr, "raon1_reference_test: prompt from %s\n", how.c_str());
    std::vector<std::string> pieces;
    pieces = tokenizer->PreTokenizePieces(
        "A train leaves at 9:15 and travels 210 km at 84 km/h.");
    std::fprintf(stderr,
                 "raon1_reference_test: split of \"A train leaves at 9:15 and "
                 "travels 210 km at 84 km/h.\":");
    for (const auto& p : pieces) {
      std::fprintf(stderr, " [%s]", p.c_str());
    }
    std::fprintf(stderr, "\n");

    std::vector<chat::Message> messages{{"user", prompt, ""}};
    chat::RenderOptions options;
    options.add_generation_prompt = true;
    options.enable_thinking = true;
    std::string cerr;
    const auto rendered = chat::RenderChat(messages, options, &cerr);
    if (!rendered.has_value()) {
      return Fail("chat template: " + cerr);
    }
    std::fprintf(stderr,
                 "raon1_reference_test: rendered prompt (%zu bytes):\n%s\n",
                 rendered->size(), rendered->c_str());
    prompt_tokens = tokenizer->Encode(*rendered, topt);
  }
  std::fprintf(stderr, "raon1_reference_test: prompt is %zu tokens\n",
               prompt_tokens.size());
  std::printf("PROMPT_TOKENS %zu:", prompt_tokens.size());
  for (const auto t : prompt_tokens) {
    std::printf(" %u", t);
  }
  std::printf("\n");

  raon1::ReferenceModel model(*weights, c.context_length);
  std::unique_ptr<SumCollector> sums;
  std::unique_ptr<LastStepDumper> dumper;
  if (!dump_dir.empty()) {
    dumper = std::make_unique<LastStepDumper>();
    model.SetTrace([&](std::uint32_t block, const char* name, const float* v,
                       std::size_t n) { dumper->Add(block, name, v, n); });
  } else if (!sums_file.empty() || !previews_file.empty() ||
             !rows_file.empty()) {
    sums = std::make_unique<SumCollector>();
    model.SetTrace([&](std::uint32_t block, const char* name, const float* v,
                       std::size_t n) { sums->Add(block, name, v, n); });
  } else if (trace) {
    model.SetTrace([](std::uint32_t block, const char* name, const float* v,
                      std::size_t n) {
      std::printf("RA1-TRACE %u %s", block, name);
      const std::size_t lead = n < 3 ? n : 3;
      for (std::size_t r = 0; r < lead; ++r) {
        std::printf(" %.6f", static_cast<double>(v[r]));
      }
      if (n > 6) {
        for (std::size_t r = n - 3; r < n; ++r) {
          std::printf(" %.6f", static_cast<double>(v[r]));
        }
      }
      std::printf("\n");
    });
  }

  std::vector<float> logits;

  // --- teacher-force llama.cpp's ids and compare. ---
  if (!teacher_forced.empty()) {
    std::vector<RefPosition> ref;
    std::string perr;
    if (!LoadGenerated(teacher_forced, &ref, &perr)) {
      return Fail(perr);
    }
    if (ref.empty()) {
      return Fail(teacher_forced + " generated no positions");
    }
    for (const auto t : prompt_tokens) {
      if (!model.Step(static_cast<std::int32_t>(t), logits, &error)) {
        return Fail(error);
      }
    }
    std::size_t first_miss = ref.size();
    std::size_t top1_hits = 0;
    std::size_t overlap_total = 0;
    const auto compare = [&](std::size_t pos) {
      const std::vector<std::size_t> top = TopK(logits, 5);
      const std::vector<double> lp = LogSoftmax(logits);
      const tok::TokenId our_top1 = static_cast<tok::TokenId>(top[0]);
      const bool hit = our_top1 == ref[pos].id;
      if (hit) {
        ++top1_hits;
      } else if (first_miss == ref.size()) {
        first_miss = pos;
      }
      std::size_t overlap = 0;
      for (const std::size_t t : top) {
        for (const tok::TokenId r : ref[pos].top5) {
          if (t == r) {
            ++overlap;
            break;
          }
        }
      }
      overlap_total += overlap;
      std::printf("TF_POS %zu ref_top1 %u our_top1 %u %s our_top5", pos,
                  ref[pos].id, our_top1, hit ? "MATCH" : "MISS");
      for (const std::size_t t : top) {
        std::printf(" %zu:%.4f", t, lp[t]);
      }
      std::printf(" overlap %zu/%zu\n", overlap, ref[pos].top5.size());
    };
    compare(0);
    for (std::size_t p = 0; p + 1 < ref.size(); ++p) {
      if (!model.Step(static_cast<std::int32_t>(ref[p].id), logits, &error)) {
        return Fail(error);
      }
      compare(p + 1);
    }
    std::printf("TF_SUMMARY top1_hits %zu/%zu overlap %zu; first_top1_diff ",
                top1_hits, ref.size(), overlap_total);
    if (first_miss == ref.size()) {
      std::printf("none\n");
    } else {
      std::printf("%zu\n", first_miss);
    }
    return 0;
  }

  // --- full f32 dump of every op at the last prompt position. ---
  if (dumper != nullptr) {
    for (const auto t : prompt_tokens) {
      dumper->BeginStep();
      if (!model.Step(static_cast<std::int32_t>(t), logits, &error)) {
        return Fail(error);
      }
    }
    std::string perr;
    if (!dumper->Write(dump_dir, &perr)) {
      return Fail(perr);
    }
    std::printf("DUMP_WRITTEN %s positions %zu tensors %zu\n", dump_dir.c_str(),
                prompt_tokens.size(), dumper->size());
    return 0;
  }

  // --- per-op tensor sums over the prompt. ---
  if (sums != nullptr) {
    for (const auto t : prompt_tokens) {
      sums->BeginStep();
      if (!model.Step(static_cast<std::int32_t>(t), logits, &error)) {
        return Fail(error);
      }
      sums->EndStep();
    }
    std::string perr;
    if (!sums_file.empty()) {
      if (!sums->Write(sums_file, &perr)) {
        return Fail(perr);
      }
      std::printf("SUMS_WRITTEN %s positions %zu ops %zu\n", sums_file.c_str(),
                  prompt_tokens.size(), sums->order().size());
    }
    if (!previews_file.empty()) {
      if (!sums->WritePreviews(previews_file, &perr)) {
        return Fail(perr);
      }
      std::printf("PREVIEWS_WRITTEN %s positions %zu ops %zu\n",
                  previews_file.c_str(), prompt_tokens.size(),
                  sums->order().size());
    }
    if (!rows_file.empty()) {
      if (!sums->WriteRows(rows_file, &perr)) {
        return Fail(perr);
      }
      std::printf("ROWS_WRITTEN %s positions %zu ops %zu\n", rows_file.c_str(),
                  prompt_tokens.size(), sums->order().size());
    }
    return 0;
  }

  // --- default: greedy decode. ---
  using clock = std::chrono::steady_clock;
  std::vector<tok::TokenId> generated;
  const auto t0 = clock::now();
  std::size_t steps = 0;

  // Prefill: every prompt token but the last; the last one is fed by the loop.
  for (std::size_t i = 0; i + 1 < prompt_tokens.size(); ++i) {
    if (!model.Step(static_cast<std::int32_t>(prompt_tokens[i]), logits,
                    &error)) {
      return Fail(error);
    }
    ++steps;
  }
  tok::TokenId next = prompt_tokens.empty() ? 0 : prompt_tokens.back();

  std::printf("TOP5_FIRST_POSITION");
  std::vector<std::pair<std::size_t, float>> top5;
  for (std::size_t step = 0; step < max_tokens; ++step) {
    if (!model.Step(static_cast<std::int32_t>(next), logits, &error)) {
      return Fail(error);
    }
    ++steps;
    // Top-5 of the first generated position: the distribution that picks
    // token 1.
    if (step == 0) {
      const std::vector<std::size_t> order = TopK(logits, 5);
      for (const std::size_t i : order) {
        top5.emplace_back(i, logits[i]);
        std::printf(" %zu:%.6f", i, static_cast<double>(logits[i]));
      }
      std::printf("\n");
    }
    // Greedy: the first index of the maximum.
    std::size_t best = 0;
    for (std::size_t t = 1; t < logits.size(); ++t) {
      if (logits[t] > logits[best]) {
        best = t;
      }
    }
    generated.push_back(static_cast<tok::TokenId>(best));
    next = static_cast<tok::TokenId>(best);
  }
  const double seconds =
      std::chrono::duration<double>(clock::now() - t0).count();
  const double per_token = steps ? seconds / static_cast<double>(steps) : 0.0;

  std::printf("TOKENS %zu:", generated.size());
  for (const auto t : generated) {
    std::printf(" %u", t);
  }
  std::printf("\n");
  const std::string text = tokenizer->Decode(generated);
  std::printf("TEXT %s\n", text.c_str());
  std::printf("TIMING steps %zu seconds %.3f s_per_token %.4f\n", steps,
              seconds, per_token);

  std::printf(
      "RESULT: config keys %u, tensors bound %llu/%llu; tokenizer pre raon "
      "%s; reference %zu tokens",
      c.key_count, static_cast<unsigned long long>(weights->bound_tensors),
      static_cast<unsigned long long>(reader->GetTensorCount()),
      pre == "raon" ? "QwenTokenizer PreTokenizer::kRaon (ICU NFC, then a "
                      "code-point walk of the reference regex: CJK runs, "
                      "letter runs over single spaces, digit triples)"
                    : "NOT raon (file says otherwise)",
      generated.size());
  for (const auto t : generated) {
    std::printf(" %u", t);
  }
  std::printf(" text %s; top5", EscapeForResultLine(text).c_str());
  for (const auto& [id, logit] : top5) {
    std::printf(" %zu:%.4f", id, static_cast<double>(logit));
  }
  std::printf("; s/token %.4f (%zu steps in %.1f s)\n", per_token, steps,
              seconds);
  return 0;
}
