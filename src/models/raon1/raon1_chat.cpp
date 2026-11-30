// raon1_chat -- the ROCm engine's text gates.
//
//   greedy  every prompt of a JSON-lines file ({"id", "messages"}), rendered
//           through the chat template (thinking on), decoded greedily for up
//           to --max-tokens tokens or until the end-of-turn id; compared
//           with llama-server replies when --ref DIR is given
//           (DIR/greedy-<tag>-p<id>.json: reasoning_content, content, the
//           reference is at most 160 tokens long), or with an earlier run of
//           this tool's own replies when --ref-ours DIR is given (same file
//           names; the first differing token id and the logit margin are
//           printed).
//   sampled (--sample): prompts 1 and 3, temperature 1.0, seeds 1 and 2
//           (top-k 40, top-p 0.95, min-p 0.05, llama-server's defaults), four
//           texts saved for review.
//   bench   (--bench): decode tokens/s on `bench -p 16 -n 64` (prompt 2's
//           first 16 tokens, 64 timed steps).
//   --batched feeds every prompt through the batched prompt pass instead of
//           the decode step.
//
// Usage:
//   raon1_chat <model.gguf> --prompts FILE --tag TAG --out DIR
//             [--max-tokens 200] [--ref DIR | --ref-ours DIR] [--sample]
//             [--bench] [--batched]
//
// Outputs (all under --out): greedy-<tag>-p<id>.{json,txt},
// sampled-<tag>-p<id>-s<seed>.{json,txt}; summary lines on stdout.
//
// Needs the GPU: build with ENGINE_ENABLE_HIP and run it on a free GPU.

#include <algorithm>
#include <array>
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
#include "src/core/json.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"
#include "src/models/raon1/engine.hpp"

namespace raon1 = superroc::models::raon1;
namespace chat = superroc::models::raon1::chat;
namespace tok = superroc::tokenization;

namespace {

constexpr const char* kThinkEnd = "</think>";

int Fail(const std::string& what) {
  std::fprintf(stderr, "raon1_chat: %s\n", what.c_str());
  return 1;
}

std::string ReadFileText(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  std::string out((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>());
  return in.bad() ? std::string() : out;
}

double NowSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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

std::string TrimForLog(const std::string& s, std::size_t n) {
  std::string out;
  for (const char c : s) {
    if (out.size() >= n) {
      out += "...";
      break;
    }
    if (c == '\n') {
      out += "\\n";
    } else {
      out += c;
    }
  }
  return out;
}

/// One prompt of the JSON-lines file: the last user message.
struct Prompt {
  int id{0};
  std::string text;
};

bool LoadPrompts(const std::string& path, std::vector<Prompt>* out) {
  const std::string text = ReadFileText(path);
  if (text.empty()) {
    return false;
  }
  std::size_t begin = 0;
  while (begin < text.size()) {
    std::size_t end = text.find('\n', begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    std::string line = text.substr(begin, end - begin);
    begin = end + 1;
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const superroc::json::Value v = superroc::json::parse(line);
    Prompt p;
    p.id = static_cast<int>(v.member_size("id", 0));
    const auto* msgs = v.find("messages");
    if (msgs == nullptr || !msgs->is_array()) {
      return false;
    }
    for (std::size_t i = msgs->items().size(); i-- > 0;) {
      const superroc::json::Value& m = msgs->items()[i];
      const auto* content = m.find("content");
      if (content == nullptr || !content->is_string()) {
        continue;
      }
      const std::string role = m.member_str("role");
      if (!role.empty() && role != "user") {
        continue;
      }
      p.text = content->str();
      break;
    }
    if (p.text.empty()) {
      return false;
    }
    out->push_back(p);
  }
  return !out->empty();
}

/// A llama-server reply, the fields the comparison reads.
struct RefReply {
  bool loaded{false};
  std::string reasoning;
  std::string content;
  std::string finish;
  std::size_t completion_tokens{0};
  std::size_t prompt_tokens{0};
};

RefReply LoadRefReply(const std::string& path) {
  RefReply r;
  const std::string text = ReadFileText(path);
  if (text.empty()) {
    return r;
  }
  try {
    const superroc::json::Value v = superroc::json::parse(text);
    const auto* choices = v.find("choices");
    if (choices == nullptr || !choices->is_array() ||
        choices->items().empty()) {
      return r;
    }
    const superroc::json::Value& c = choices->items()[0];
    r.finish = c.member_str("finish_reason", "?");
    const auto* msg = c.find("message");
    if (msg == nullptr) {
      return r;
    }
    r.reasoning = msg->member_str("reasoning_content");
    r.content = msg->member_str("content");
    const auto* usage = v.find("usage");
    if (usage != nullptr) {
      r.completion_tokens = usage->member_size("completion_tokens", 0);
      r.prompt_tokens = usage->member_size("prompt_tokens", 0);
    }
    r.loaded = true;
  } catch (const std::exception&) {
    r.loaded = false;
  }
  return r;
}

/// An earlier run of this tool (its greedy-<tag>-p<id>.json): the generated
/// ids and how the reply ended.
struct OursRef {
  bool loaded{false};
  std::string finish;
  std::vector<tok::TokenId> ids;
};

OursRef LoadOursRef(const std::string& path) {
  OursRef r;
  const std::string text = ReadFileText(path);
  if (text.empty()) {
    return r;
  }
  try {
    const superroc::json::Value v = superroc::json::parse(text);
    r.finish = v.member_str("finish_reason", "?");
    const std::string ids = v.member_str("ids");
    std::size_t begin = 0;
    while (begin < ids.size()) {
      const char* start = ids.c_str() + begin;
      char* end = nullptr;
      const unsigned long id = std::strtoul(start, &end, 10);
      if (end == start) {
        break;
      }
      r.ids.push_back(static_cast<tok::TokenId>(id));
      begin += static_cast<std::size_t>(end - start) + 1;
    }
    r.loaded = true;
  } catch (const std::exception&) {
    r.loaded = false;
    r.ids.clear();
  }
  return r;
}

struct Generated {
  std::vector<tok::TokenId> ids;
  std::vector<std::string> pieces;
  std::string text;       // every piece, the tags included
  std::string reasoning;  // before </think>
  std::string content;    // after </think>, leading newlines dropped
  bool stopped{false};    // the end-of-turn id ended it
  double decode_s{0.0};
  /// The logit of the reference's id at every step (--ref-ours), so the
  /// margin at a first difference can be reported; -inf when none.
  std::vector<float> ref_logit;
  /// Top-5 (id, logit) of the distribution every id was taken from, so the
  /// margin at a first difference can be reported.
  struct Top {
    tok::TokenId id{0};
    float logit{-INFINITY};
  };
  std::vector<std::array<Top, 5>> top5;
};

/// The five highest logits of a row (ties keep the lower id).
std::array<Generated::Top, 5> Top5Of(std::span<const float> logits) {
  std::array<Generated::Top, 5> best{};
  const auto better = [](const Generated::Top& a, const Generated::Top& b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
  };
  for (std::size_t id = 0; id < logits.size(); ++id) {
    const Generated::Top cand{static_cast<tok::TokenId>(id), logits[id]};
    if (better(cand, best[4])) {
      int slot = 4;
      while (slot > 0 &&
             better(cand, best[static_cast<std::size_t>(slot - 1)])) {
        best[static_cast<std::size_t>(slot)] =
            best[static_cast<std::size_t>(slot - 1)];
        --slot;
      }
      best[static_cast<std::size_t>(slot)] = cand;
    }
  }
  return best;
}

/// Char offset of the token that holds `char_pos`.
std::size_t TokenAt(const Generated& g, std::size_t char_pos) {
  std::size_t off = 0;
  for (std::size_t i = 0; i < g.pieces.size(); ++i) {
    off += g.pieces[i].size();
    if (char_pos < off) {
      return i;
    }
  }
  return g.pieces.size();
}

/// Compares our stream with the reference reply: the reasoning verbatim, the
/// end tag, then the content verbatim after any newlines we emit after the
/// tag. Returns true when the reference is a prefix of ours (the reference
/// is at most 160 tokens; ours may run on). `why` names the first difference.
bool CompareReply(const Generated& g, const RefReply& r, std::string* why,
                  std::size_t* diff_token) {
  const std::string& t = g.text;
  std::size_t pos = 0;
  const auto common = [&](const std::string& ref) {
    std::size_t k = 0;
    while (k < ref.size() && pos + k < t.size() && t[pos + k] == ref[k]) {
      ++k;
    }
    return k;
  };
  std::size_t k = common(r.reasoning);
  if (k < r.reasoning.size()) {
    *why = "reasoning differs at char " + std::to_string(k) + ": ours <" +
           TrimForLog(t.substr(pos + k, 40), 40) + "> ref <" +
           TrimForLog(r.reasoning.substr(k, 40), 40) + ">";
    *diff_token = TokenAt(g, pos + k);
    return false;
  }
  pos += r.reasoning.size();
  // llama-server's thinking end tag is "\n</think>": the newline before the
  // tag belongs to the tag, so the reference reasoning stops without it.
  if (pos < t.size() && t[pos] == '\n') {
    ++pos;
  }
  k = common(kThinkEnd);
  if (k != std::strlen(kThinkEnd)) {
    *why = "no </think> after the reasoning: ours <" +
           TrimForLog(t.substr(pos, 40), 40) + ">";
    *diff_token = TokenAt(g, pos + k);
    return false;
  }
  pos += std::strlen(kThinkEnd);
  // The server drops the newline(s) that follow the tag; ours are kept only
  // when the reference content itself starts with them.
  while (pos < t.size() && (t[pos] == '\n' || t[pos] == ' ') &&
         (r.content.empty() || r.content[0] != t[pos])) {
    ++pos;
  }
  k = common(r.content);
  if (k < r.content.size()) {
    *why = "content differs at char " + std::to_string(k) + ": ours <" +
           TrimForLog(t.substr(pos + k, 40), 40) + "> ref <" +
           TrimForLog(r.content.substr(k, 40), 40) + ">";
    *diff_token = TokenAt(g, pos + k);
    return false;
  }
  *why = "reference reply is a prefix of ours";
  *diff_token = static_cast<std::size_t>(-1);
  return true;
}

std::string IdList(const std::vector<tok::TokenId>& ids) {
  std::string out;
  for (const auto id : ids) {
    out += std::to_string(id);
    out += ' ';
  }
  return out;
}

void WriteReply(const std::string& path, const std::string& model_path,
                const std::string& tag, const Prompt& p,
                std::span<const tok::TokenId> prompt_tokens, const Generated& g,
                const std::string& how, int seed) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (f == nullptr) {
    return;
  }
  std::fprintf(f, "{\n");
  std::fprintf(f, "  \"model\": \"%s\",\n", JsonEscape(model_path).c_str());
  std::fprintf(f, "  \"tag\": \"%s\",\n", tag.c_str());
  std::fprintf(f, "  \"id\": %d,\n", p.id);
  std::fprintf(f, "  \"prompt\": \"%s\",\n", JsonEscape(p.text).c_str());
  std::fprintf(f, "  \"sampling\": \"%s\",\n", how.c_str());
  if (seed >= 0) {
    std::fprintf(f, "  \"seed\": %d,\n", seed);
  }
  std::fprintf(f, "  \"prompt_tokens\": %zu,\n", prompt_tokens.size());
  std::fprintf(f, "  \"completion_tokens\": %zu,\n", g.ids.size());
  std::fprintf(f, "  \"finish_reason\": \"%s\",\n",
               g.stopped ? "stop" : "length");
  std::fprintf(f, "  \"decode_tok_s\": %.3f,\n",
               g.decode_s > 0.0 && !g.ids.empty()
                   ? static_cast<double>(g.ids.size() - 1) / g.decode_s
                   : 0.0);
  std::fprintf(f, "  \"ids\": \"%s\",\n", IdList(g.ids).c_str());
  std::fprintf(f, "  \"reasoning_content\": \"%s\",\n",
               JsonEscape(g.reasoning).c_str());
  std::fprintf(f, "  \"content\": \"%s\"\n", JsonEscape(g.content).c_str());
  std::fprintf(f, "}\n");
  std::fclose(f);
}

void SplitThink(Generated* g) {
  const std::size_t tag = g->text.find(kThinkEnd);
  if (tag == std::string::npos) {
    g->reasoning = g->text;
    return;
  }
  g->reasoning = g->text.substr(0, tag);
  std::size_t start = tag + std::strlen(kThinkEnd);
  while (start < g->text.size() && g->text[start] == '\n') {
    ++start;
  }
  g->content = g->text.substr(start);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: raon1_chat <model.gguf> --prompts FILE --tag TAG "
                 "--out DIR [--max-tokens 200] [--max-ctx 4096] "
                 "[--ref DIR | --ref-ours DIR] [--sample] [--bench] "
                 "[--batched]\n");
    return 2;
  }
  const std::string model_path = argv[1];
  std::string prompts_file;
  std::string tag = "run";
  std::string out_dir;
  std::string ref_dir;
  std::string ref_ours_dir;
  std::uint32_t max_tokens = 200;
  std::uint32_t max_ctx = 4096;
  bool sample = false;
  bool bench = false;
  bool batched = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "raon1_chat: %s needs a value\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--prompts") {
      prompts_file = next("--prompts");
    } else if (arg == "--tag") {
      tag = next("--tag");
    } else if (arg == "--out") {
      out_dir = next("--out");
    } else if (arg == "--ref") {
      ref_dir = next("--ref");
    } else if (arg == "--ref-ours") {
      ref_ours_dir = next("--ref-ours");
    } else if (arg == "--batched") {
      batched = true;
    } else if (arg == "--max-tokens") {
      max_tokens = static_cast<std::uint32_t>(
          std::strtoul(next("--max-tokens").c_str(), nullptr, 10));
    } else if (arg == "--max-ctx") {
      max_ctx = static_cast<std::uint32_t>(
          std::strtoul(next("--max-ctx").c_str(), nullptr, 10));
    } else if (arg == "--sample") {
      sample = true;
    } else if (arg == "--bench") {
      bench = true;
    } else {
      std::fprintf(stderr, "raon1_chat: unknown option %s\n", arg.c_str());
      return 2;
    }
  }
  if (prompts_file.empty() || out_dir.empty()) {
    return Fail("--prompts and --out are required");
  }
  if (!ref_dir.empty() && !ref_ours_dir.empty()) {
    return Fail("--ref and --ref-ours are alternatives");
  }
  if (batched) {
    // Read by the engine at run time; set before the model loads.
    ::setenv("SUPERROC_RAON_BATCHED_PREFILL", "1", 1);
  }
  std::vector<Prompt> prompts;
  if (!LoadPrompts(prompts_file, &prompts)) {
    return Fail("cannot read prompts from " + prompts_file);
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
  const tok::TokenId eos = tokenizer->GetEosTokenId();

  const double load_t0 = NowSeconds();
  raon1::ModelOptions mopts;
  mopts.backend = raon1::BackendKind::kRocm;
  auto model = raon1::Model::Load(model_path, mopts, &error);
  if (!model) {
    return Fail(error);
  }
  const double load_s = NowSeconds() - load_t0;
  auto session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, max_ctx, &error);
  if (!session) {
    return Fail(error);
  }
  std::printf(
      "CHAT_LOAD sec %.3f resident_bytes %zu state_bytes %zu batched %d\n",
      load_s, model->ResidentBytes(), session->AllocatedBytes(),
      batched ? 1 : 0);

  // Prompt ids per prompt, kept for the bench and the files.
  std::vector<std::vector<tok::TokenId>> prompt_ids(prompts.size());
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    std::vector<chat::Message> messages{{"user", prompts[i].text, ""}};
    chat::RenderOptions ropts;
    ropts.add_generation_prompt = true;
    ropts.enable_thinking = true;
    std::string chat_error;
    const auto rendered = chat::RenderChat(messages, ropts, &chat_error);
    if (!rendered.has_value()) {
      return Fail("chat template: " + chat_error);
    }
    prompt_ids[i] = tokenizer->Encode(*rendered, topt);
  }

  double last_prompt_s = 0.0;
  const auto run_prompt = [&](std::size_t i) -> bool {
    session->Reset();
    const double tp0 = NowSeconds();
    bool ok = true;
    if (batched) {
      const std::vector<std::int32_t> ids(prompt_ids[i].begin(),
                                          prompt_ids[i].end());
      ok = session->EvaluateBatch(ids, &error);
    } else {
      for (const auto id : prompt_ids[i]) {
        if (!session->Evaluate(static_cast<std::int32_t>(id), &error)) {
          ok = false;
          break;
        }
      }
    }
    last_prompt_s = NowSeconds() - tp0;
    if (!ok) {
      Fail("prompt " + std::to_string(prompts[i].id) + ": " + error);
      return false;
    }
    return true;
  };
  const auto piece_of = [&](tok::TokenId id) {
    return tokenizer->DecodeTokenCopy(id);
  };

  // ---- greedy, every prompt ----
  std::size_t equal = 0;
  std::size_t compared = 0;
  std::string first_diffs;
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    if (!run_prompt(i)) {
      return 1;
    }
    OursRef ours_ref;
    if (!ref_ours_dir.empty()) {
      ours_ref = LoadOursRef(ref_ours_dir + "/greedy-" + tag + "-p" +
                             std::to_string(prompts[i].id) + ".json");
    }
    const auto ref_logit_at = [&](std::size_t n) {
      if (!ours_ref.loaded || n >= ours_ref.ids.size()) {
        return -INFINITY;
      }
      return session->Logits()[ours_ref.ids[n]];
    };
    Generated g;
    const double t0 = NowSeconds();
    for (std::uint32_t n = 0; n < max_tokens; ++n) {
      g.top5.push_back(Top5Of(session->Logits()));
      g.ref_logit.push_back(ref_logit_at(n));
      const tok::TokenId id = static_cast<tok::TokenId>(session->Argmax());
      g.ids.push_back(id);
      g.pieces.push_back(piece_of(id));
      g.text += g.pieces.back();
      if (id == eos || tokenizer->IsStopToken(id)) {
        g.stopped = true;
        break;
      }
      if (!session->Evaluate(static_cast<std::int32_t>(id), &error)) {
        return Fail("greedy step " + std::to_string(n) + ": " + error);
      }
    }
    g.decode_s = NowSeconds() - t0;
    SplitThink(&g);
    const std::string base =
        out_dir + "/greedy-" + tag + "-p" + std::to_string(prompts[i].id);
    WriteReply(base + ".json", model_path, tag, prompts[i], prompt_ids[i], g,
               "greedy", -1);
    {
      std::FILE* f = std::fopen((base + ".txt").c_str(), "w");
      if (f != nullptr) {
        std::fprintf(f, "%s", g.text.c_str());
        std::fclose(f);
      }
    }
    std::string verdict;
    if (!ref_dir.empty()) {
      const RefReply r = LoadRefReply(ref_dir + "/greedy-" + tag + "-p" +
                                      std::to_string(prompts[i].id) + ".json");
      if (!r.loaded) {
        verdict = "NO_REF";
      } else {
        std::string why;
        std::size_t diff_token = 0;
        ++compared;
        if (CompareReply(g, r, &why, &diff_token)) {
          ++equal;
          verdict = "EQUAL";
        } else {
          verdict =
              "DIFF first_diff_token " + std::to_string(diff_token) +
              " ours <" +
              TrimForLog(diff_token < g.pieces.size() ? g.pieces[diff_token]
                                                      : std::string(),
                         30) +
              "> (" + why + ")";
          if (first_diffs.empty()) {
            first_diffs = "p" + std::to_string(prompts[i].id) + "@" +
                          std::to_string(diff_token);
          } else {
            first_diffs += ",p" + std::to_string(prompts[i].id) + "@" +
                           std::to_string(diff_token);
          }
          if (diff_token < g.top5.size()) {
            std::string top;
            for (const auto& e : g.top5[diff_token]) {
              top += " " + std::to_string(e.id) + ":" +
                     std::to_string(static_cast<double>(e.logit)) + "(<" +
                     TrimForLog(piece_of(e.id), 12) + ">)";
            }
            std::printf("FIRST_DIFF_TOP5 p%d pos %zu ours%s\n", prompts[i].id,
                        diff_token, top.c_str());
          }
        }
        std::printf(
            "GREEDY p%d prompt_tokens %zu (ref %zu) tokens %zu "
            "finish %s (ref %s, %zu tokens) prompt_s %.3f "
            "decode_tok_s %.2f %s\n",
            prompts[i].id, prompt_ids[i].size(), r.prompt_tokens, g.ids.size(),
            g.stopped ? "stop" : "length", r.finish.c_str(),
            r.completion_tokens, last_prompt_s,
            g.decode_s > 0.0
                ? static_cast<double>(g.ids.size() - 1) / g.decode_s
                : 0.0,
            verdict.c_str());
      }
    } else if (ours_ref.loaded) {
      // Token by token against the earlier run: the first differing id and
      // our top-1 margin over the id it took there.
      ++compared;
      const std::size_t common = std::min(g.ids.size(), ours_ref.ids.size());
      std::size_t diff = common;
      for (std::size_t n = 0; n < common; ++n) {
        if (g.ids[n] != ours_ref.ids[n]) {
          diff = n;
          break;
        }
      }
      const bool same = diff == common && (ours_ref.finish != "stop" ||
                                           g.ids.size() == ours_ref.ids.size());
      if (same) {
        ++equal;
        verdict = "EQUAL_OURS";
      } else {
        verdict =
            "DIFF_OURS first_diff_token " + std::to_string(diff) + " ours <" +
            TrimForLog(diff < g.pieces.size() ? g.pieces[diff] : std::string(),
                       30) +
            "> ref <" +
            TrimForLog(diff < ours_ref.ids.size() ? piece_of(ours_ref.ids[diff])
                                                  : std::string(),
                       30) +
            ">";
        if (first_diffs.empty()) {
          first_diffs =
              "p" + std::to_string(prompts[i].id) + "@" + std::to_string(diff);
        } else {
          first_diffs +=
              ",p" + std::to_string(prompts[i].id) + "@" + std::to_string(diff);
        }
        if (diff < g.top5.size()) {
          const float margin = g.top5[diff][0].logit - g.ref_logit[diff];
          std::printf(
              "FIRST_DIFF_OURS p%d pos %zu ours %d:%.6f ref %d:%.6f "
              "margin %.6f\n",
              prompts[i].id, diff, static_cast<int>(g.top5[diff][0].id),
              static_cast<double>(g.top5[diff][0].logit),
              static_cast<int>(ours_ref.ids[diff]),
              static_cast<double>(g.ref_logit[diff]),
              static_cast<double>(margin));
          verdict += " margin " + std::to_string(static_cast<double>(margin));
        }
      }
      std::printf(
          "GREEDY p%d prompt_tokens %zu tokens %zu finish %s (ref %s, "
          "%zu tokens) prompt_s %.3f decode_tok_s %.2f %s\n",
          prompts[i].id, prompt_ids[i].size(), g.ids.size(),
          g.stopped ? "stop" : "length", ours_ref.finish.c_str(),
          ours_ref.ids.size(), last_prompt_s,
          g.decode_s > 0.0 ? static_cast<double>(g.ids.size() - 1) / g.decode_s
                           : 0.0,
          verdict.c_str());
    } else {
      std::printf(
          "GREEDY p%d prompt_tokens %zu tokens %zu finish %s "
          "prompt_s %.3f decode_tok_s %.2f\n",
          prompts[i].id, prompt_ids[i].size(), g.ids.size(),
          g.stopped ? "stop" : "length", last_prompt_s,
          g.decode_s > 0.0 ? static_cast<double>(g.ids.size() - 1) / g.decode_s
                           : 0.0);
    }
    std::printf("GREEDY_TEXT p%d reasoning <%s>\n", prompts[i].id,
                TrimForLog(g.reasoning, 160).c_str());
    std::printf("GREEDY_TEXT p%d content <%s>\n", prompts[i].id,
                TrimForLog(g.content, 200).c_str());
    std::fflush(stdout);
  }
  if (compared > 0) {
    std::printf("GREEDY_SUMMARY equal %zu/%zu first_diffs %s\n", equal,
                compared, first_diffs.empty() ? "none" : first_diffs.c_str());
  }

  // ---- sampled: prompts 1 and 3, temperature 1, seeds 1 and 2 ----
  if (sample) {
    std::size_t saved = 0;
    for (const int pid : {1, 3}) {
      for (const std::int64_t seed : {1, 2}) {
        std::size_t idx = prompts.size();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
          if (prompts[i].id == pid) {
            idx = i;
          }
        }
        if (idx == prompts.size()) {
          continue;
        }
        if (!run_prompt(idx)) {
          return 1;
        }
        superroc::sampling::SamplingConfig cfg;
        cfg.temperature = 1.0F;
        cfg.top_k = 40;
        cfg.top_p = 0.95F;
        cfg.min_p = 0.05F;
        cfg.seed = seed;
        superroc::sampling::SamplerState state(
            cfg, std::span<const tok::TokenId>(prompt_ids[idx]));
        Generated g;
        const double t0 = NowSeconds();
        for (std::uint32_t n = 0; n < max_tokens; ++n) {
          tok::TokenId id = 0;
          try {
            id = state.Sample(session->Logits());
          } catch (const std::exception& e) {
            return Fail(std::string("sampler: ") + e.what());
          }
          g.ids.push_back(id);
          g.pieces.push_back(piece_of(id));
          g.text += g.pieces.back();
          if (id == eos || tokenizer->IsStopToken(id)) {
            g.stopped = true;
            break;
          }
          state.Accept(id);
          if (!session->Evaluate(static_cast<std::int32_t>(id), &error)) {
            return Fail("sampled step " + std::to_string(n) + ": " + error);
          }
        }
        g.decode_s = NowSeconds() - t0;
        SplitThink(&g);
        const std::string base = out_dir + "/sampled-" + tag + "-p" +
                                 std::to_string(pid) + "-s" +
                                 std::to_string(seed);
        WriteReply(base + ".json", model_path, tag, prompts[idx],
                   prompt_ids[idx], g,
                   "temperature 1.0, top_k 40, top_p 0.95, "
                   "min_p 0.05",
                   static_cast<int>(seed));
        std::FILE* f = std::fopen((base + ".txt").c_str(), "w");
        if (f != nullptr) {
          std::fprintf(f, "%s", g.text.c_str());
          std::fclose(f);
        }
        ++saved;
        std::printf("SAMPLED p%d s%d tokens %zu finish %s content <%s>\n", pid,
                    static_cast<int>(seed), g.ids.size(),
                    g.stopped ? "stop" : "length",
                    TrimForLog(g.content, 160).c_str());
      }
    }
    std::printf("SAMPLED_SUMMARY saved %zu\n", saved);
  }

  // ---- bench -p 16 -n 64 ----
  if (bench) {
    std::size_t idx = 1 < prompt_ids.size() ? 1 : 0;
    const std::size_t bench_prompt =
        std::min<std::size_t>(16, prompt_ids[idx].size());
    session->Reset();
    for (std::size_t i = 0; i < bench_prompt; ++i) {
      if (!session->Evaluate(static_cast<std::int32_t>(prompt_ids[idx][i]),
                             &error)) {
        return Fail("bench prompt: " + error);
      }
    }
    std::int32_t next = session->Argmax();
    const double t0 = NowSeconds();
    for (std::uint32_t i = 0; i < 64; ++i) {
      if (!session->Evaluate(next, &error)) {
        return Fail("bench decode: " + error);
      }
      next = session->Argmax();
    }
    const double bench_s = NowSeconds() - t0;
    std::printf("BENCH_DECODE_TOK_S %.3f (p %zu n 64, %.3f s)\n",
                bench_s > 0.0 ? 64.0 / bench_s : 0.0, bench_prompt, bench_s);
  }
  return 0;
}
