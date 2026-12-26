// Incremental admission self-check for the Inkling template: verify mode must
// tokenize exactly like the full path on replayed conversations, random and
// hostile texts, the byte-identical render whose content spans differ, and
// edited prefixes; and the reusable frontier the serve path derives without a
// second render must equal the mismatch against a real continued render.
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::ContentSpan;
using superroc::tokenization::Inkling2IncAdmitHitCount;
using superroc::tokenization::Inkling2IncAdmitMismatchCount;
using superroc::tokenization::Inkling2IncAdmitResetForTest;
using superroc::tokenization::Inkling2Render;
using superroc::tokenization::Inkling2RenderAndTokenize;
using superroc::tokenization::Inkling2StableFrontier;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
  if (!ok)
    ++failures;
}

const std::vector<std::string> kWords = {
    "river",   "stone",    "light",   "harbor", "winter", "paper",   "garden",
    "signal",  "mountain", "window",  "silver", "forest", "anchor",  "bridge",
    "cloud",   "drum",     "ember",   "field",  "gate",   "harvest", "island",
    "journey", "kite",     "lantern", "meadow", "north",  "ocean",   "path",
    "quiet",   "rain",     "song",    "trail",  "union",  "valley",  "wind",
    "yellow",  "zephyr",   "amber",   "brook",  "cedar",  "dawn",    "elm",
    "frost",   "grove",    "hill",    "ivory",  "jasper", "kelp",    "lark",
    "maple",   "nimbus",   "otter",   "pine",   "quartz", "ridge",   "spruce",
    "thrush",  "umber",    "vireo",   "willow", "xenon",  "yarrow",  "birch",
    "clover",  "dune",     "egret",   "fern",   "gull",   "heath",   "iris",
    "juniper", "kestrel",  "loon",    "moss",   "newt",   "orchid",  "plover",
    "quail",   "reed",     "sedge",   "tern",   "urchin", "vole",    "wren",
    "yew",     "alder",    "bison",   "cove",   "darter", "eagle",   "finch",
    "heron",   "ibis"};

std::string RandomText(std::mt19937& rng, int min_words, int max_words) {
  int n = min_words + static_cast<int>(rng() % (max_words - min_words + 1));
  std::string out;
  for (int i = 0; i < n; ++i) {
    if (i)
      out.push_back(' ');
    out += kWords[rng() % kWords.size()];
  }
  return out;
}

ChatTemplateOptions Options(const std::string& effort) {
  ChatTemplateOptions options;
  options.reasoning_strength = effort;
  return options;
}

ChatMessage MakeUser(const std::string& text) {
  return ChatMessage(ChatRole::kUser, text);
}

// Every third assistant turn carries its reasoning, as a client resends it.
ChatMessage MakeAssistant(std::mt19937& rng, const std::string& text) {
  ChatMessage message(ChatRole::kAssistant, text);
  if (rng() % 3 == 0) {
    message.thought = RandomText(rng, 1, 60);
  }
  return message;
}

const std::vector<std::string> kHostiles = {"<|end_message|>",
                                            "<|message_model|>",
                                            "<|message_user|><|content_text|>",
                                            "<|content_model_end_sampling|>",
                                            "x<|end_message|>",
                                            "<|content_text|>"};

std::string WithHostiles(const std::string& base, std::mt19937& rng) {
  std::string out = base;
  const int placements = 1 + static_cast<int>(rng() % 2);
  for (int p = 0; p < placements; ++p) {
    const std::string& h = kHostiles[rng() % kHostiles.size()];
    const int where = static_cast<int>(rng() % 3);
    if (where == 0) {
      out = h + " " + out;
    } else if (where == 1) {
      std::size_t pos = out.size() > 1 ? rng() % (out.size() - 1) : 0;
      out = out.substr(0, pos) + " " + h + " " + out.substr(pos);
    } else {
      out = out + " " + h;
    }
  }
  // Sometimes the hostile spelling is the very last bytes of a user text.
  if (rng() % 4 == 0)
    out += "<|message_user|>";
  return out;
}

std::uint64_t frontier_checks = 0;
std::uint64_t frontier_mismatches = 0;

// One conversation, replayed turn by turn: every prefix renders and
// tokenizes with the switch in verify mode (the full path is run and
// compared inside), and the frontier without a second render is checked
// against the mismatch with a real continued render.
void ReplayConversation(const QwenTokenizer& tok,
                        const std::vector<ChatMessage>& full,
                        const std::vector<ChatTool>& tools,
                        const ChatTemplateOptions& options,
                        bool check_frontier) {
  std::vector<ChatMessage> prefix;
  for (const auto& m : full) {
    prefix.push_back(m);
    auto tokens = Inkling2RenderAndTokenize(tok, prefix, tools, options);
    if (!tokens.has_value()) {
      Check(false, "render failed on a replayed prefix");
      return;
    }
    if (!check_frontier)
      continue;
    const auto frontier = Inkling2StableFrontier(tok, *tokens);
    if (!frontier.has_value()) {
      Check(false, "frontier known for this tokenizer");
      return;
    }
    auto continuation = prefix;
    continuation.emplace_back(ChatRole::kUser, "");
    auto continued =
        Inkling2RenderAndTokenize(tok, continuation, tools, options);
    if (!continued.has_value()) {
      Check(false, "continued render failed");
      return;
    }
    const std::size_t mismatch =
        std::mismatch(tokens->begin(), tokens->end(), continued->begin(),
                      continued->end())
            .first -
        tokens->begin();
    ++frontier_checks;
    if (mismatch != *frontier)
      ++frontier_mismatches;
  }
}

std::vector<ChatMessage> RandomConversation(std::mt19937& rng, int c,
                                            bool hostiles) {
  const int turns = 2 + static_cast<int>(rng() % 11);
  const auto text = [&](int lo, int hi) {
    const std::string base = RandomText(rng, lo, hi);
    return hostiles ? WithHostiles(base, rng) : base;
  };
  std::vector<ChatMessage> full;
  if (rng() % 4 == 0) {
    full.push_back(ChatMessage(ChatRole::kSystem, text(1, 30)));
  }
  full.push_back(MakeUser(text(1, 400)));
  bool last_assistant_had_call = false;
  std::string last_call_id;
  for (int t = 1; t < turns; ++t) {
    const int pick = static_cast<int>(rng() % 10);
    if (last_assistant_had_call) {
      ChatMessage tool_msg(ChatRole::kTool, "Sunny, 21C. " + text(1, 20));
      tool_msg.tool_call_id = last_call_id;
      full.push_back(std::move(tool_msg));
      last_assistant_had_call = false;
    } else if (full.back().role == ChatRole::kUser ||
               full.back().role == ChatRole::kSystem) {
      if (pick < 2) {
        // A tool call with text; every other such turn without text, which
        // opens with no header at all.
        ChatMessage a = MakeAssistant(rng, pick == 0 ? text(1, 60) : "");
        ChatMessage::ToolCall call;
        call.id = "call_" + std::to_string(c) + "_" + std::to_string(t);
        call.name = "get_weather";
        call.arguments = {{"city", "Paris", true}};
        a.tool_calls.push_back(std::move(call));
        last_call_id = a.tool_calls.back().id;
        full.push_back(std::move(a));
        last_assistant_had_call = true;
      } else if (pick == 2 && full.back().role == ChatRole::kUser) {
        full.push_back(MakeUser(text(1, 400)));
      } else {
        full.push_back(MakeAssistant(rng, text(1, 400)));
      }
    } else {
      full.push_back(MakeUser(text(1, 400)));
    }
  }
  return full;
}

// The byte-identical pair: A renders three turns; B is one user message
// holding the bytes between the first user header's end and the last
// message end, so both renders are byte-identical with other content spans.
// B_plus appends one more user turn to B, so its render extends A's bytes
// while its spans differ.
std::optional<std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>>>
HolePair(const std::vector<ChatTool>& tools, const ChatTemplateOptions& options,
         std::vector<ChatMessage>* b_plus) {
  std::vector<ChatMessage> a = {
      MakeUser("alpha beta gamma"),
      ChatMessage(ChatRole::kAssistant, "delta epsilon"),
      MakeUser("zeta eta theta")};
  std::string err;
  auto ra = Inkling2Render(a, tools, options, &err);
  if (!ra) {
    std::cout << "FAIL hole render A: " << err << "\n";
    ++failures;
    return std::nullopt;
  }
  const std::string kHeader = "<|message_user|><|content_text|>";
  const std::size_t hpos = ra->find(kHeader);
  if (hpos == std::string::npos) {
    std::cout << "FAIL hole: no user header\n";
    ++failures;
    return std::nullopt;
  }
  const std::size_t hend = hpos + kHeader.size();
  const std::size_t last_end = ra->rfind("<|end_message|>");
  if (last_end == std::string::npos || last_end <= hend) {
    std::cout << "FAIL hole: no last end\n";
    ++failures;
    return std::nullopt;
  }
  const std::string middle = ra->substr(hend, last_end - hend);
  std::vector<ChatMessage> b = {MakeUser(middle)};
  auto rb = Inkling2Render(b, tools, options, &err);
  if (!rb || *rb != *ra) {
    std::cout << "FAIL hole: B render differs (rb="
              << (rb ? std::to_string(rb->size()) : std::string("null"))
              << " ra=" << ra->size() << ")\n";
    ++failures;
    return std::nullopt;
  }
  std::vector<ChatMessage> bp = b;
  bp.push_back(MakeUser("one more turn"));
  auto rbp = Inkling2Render(bp, tools, options, &err);
  if (!rbp || rbp->size() <= ra->size() ||
      rbp->compare(0, ra->size(), *ra) != 0) {
    std::cout << "FAIL hole: B+ render does not extend A\n";
    ++failures;
    return std::nullopt;
  }
  *b_plus = std::move(bp);
  return std::make_pair(std::move(a), std::move(b));
}

}  // namespace

int main(int argc, char** argv) {
  ::setenv("SUPERROC_SERVE_INCREMENTAL_ADMIT", "verify", 1);
  const char* from_arg = argc > 1 ? argv[1] : nullptr;
  const char* from_env = std::getenv("SUPERROC_INK_GGUF");
  std::string path = from_arg != nullptr && from_arg[0] != '\0'
                         ? from_arg
                         : (from_env != nullptr ? from_env : "");
  if (path.empty()) {
    std::cout << "SKIP incremental_admit_test: SUPERROC_INK_GGUF is unset\n";
    return 77;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::cout << "FAIL open: " << error << "\n";
    return 1;
  }
  auto tok = QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tok == nullptr) {
    std::cout << "FAIL tokenizer: " << error << "\n";
    return 1;
  }
  for (const char* marker : {"<|message_system|>", "<|message_user|>",
                             "<|message_model|>", "<|message_tool|>"}) {
    Check(tok->FindSpecialToken(marker).has_value(),
          std::string("tokenizer splits ") + marker);
  }

  Inkling2IncAdmitResetForTest();
  std::mt19937 rng(12345);
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get the weather for a city.";
  tool.parameters_json =
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}";
  const std::vector<ChatTool> tools = {tool};
  const ChatTemplateOptions options = Options("");
  const ChatTemplateOptions off = Options("none");

  // (a) 300 seeded random conversations, replayed turn by turn, with the
  // frontier check against a real continued render on every prefix. Every
  // second one has thinking off: a closed thought ends its prompts.
  for (int c = 0; c < 300; ++c) {
    ReplayConversation(*tok, RandomConversation(rng, c, false), tools,
                       c % 2 == 0 ? options : off, true);
  }
  const std::uint64_t hits_a = Inkling2IncAdmitHitCount();
  const std::uint64_t mism_a = Inkling2IncAdmitMismatchCount();
  std::cout << "after (a): hits=" << hits_a << " mismatches=" << mism_a
            << " frontier_checks=" << frontier_checks
            << " frontier_mismatches=" << frontier_mismatches << "\n";

  // (b) The same shape with marker spellings at start, middle and end of
  // message texts (and of the resent reasoning).
  for (int c = 0; c < 300; ++c) {
    ReplayConversation(*tok, RandomConversation(rng, c, true), tools, options,
                       true);
  }
  const std::uint64_t hits_ab = Inkling2IncAdmitHitCount();
  const std::uint64_t mism_ab = Inkling2IncAdmitMismatchCount();
  std::cout << "after (a)+(b): hits=" << hits_ab << " mismatches=" << mism_ab
            << " frontier_checks=" << frontier_checks
            << " frontier_mismatches=" << frontier_mismatches << "\n";
  Check(mism_ab == 0, "verify mismatches 0 in (a)+(b)");
  Check(hits_ab >= 500, "at least 500 reuses in (a)+(b)");
  Check(frontier_mismatches == 0, "frontier equals the continued mismatch");

  // (c) The same bytes with another message split, both orders. A and B
  // render identical bytes with different spans; B+ extends them with B's
  // single span. The equal render takes the full path both ways; A->B+ (the
  // same bytes, other split) takes the full path; B->B+ is a real reuse
  // that verify mode checks for exactness.
  std::vector<ChatMessage> hole_bp;
  auto hole = HolePair(tools, options, &hole_bp);
  bool hole_ok = hole.has_value() && failures == 0;
  if (hole_ok) {
    auto& [hole_a, hole_b] = *hole;
    Inkling2IncAdmitResetForTest();
    (void)Inkling2RenderAndTokenize(*tok, hole_a, tools, options);
    const std::uint64_t h0 = Inkling2IncAdmitHitCount();
    (void)Inkling2RenderAndTokenize(*tok, hole_bp, tools, options);
    Check(Inkling2IncAdmitHitCount() == h0,
          "same bytes, other split, extending (A->B+) full path");
    (void)Inkling2RenderAndTokenize(*tok, hole_b, tools, options);
    Check(Inkling2IncAdmitHitCount() == h0, "same bytes A->B full path");
    (void)Inkling2RenderAndTokenize(*tok, hole_bp, tools, options);
    Check(Inkling2IncAdmitHitCount() == h0 + 1,
          "B->B+ reuses (one span, same split)");
    Check(Inkling2IncAdmitMismatchCount() == 0, "A->B+->B->B+ exact");

    Inkling2IncAdmitResetForTest();
    (void)Inkling2RenderAndTokenize(*tok, hole_b, tools, options);
    (void)Inkling2RenderAndTokenize(*tok, hole_a, tools, options);
    Check(Inkling2IncAdmitHitCount() == 0, "same bytes B->A full path");
    (void)Inkling2RenderAndTokenize(*tok, hole_bp, tools, options);
    Check(Inkling2IncAdmitHitCount() == 0,
          "same bytes, other split, extending (B->A->B+) full path");
    Check(Inkling2IncAdmitMismatchCount() == 0, "B->A->B+ exact");
  }

  // (d) Edited prefix, changed system message, changed options.
  {
    Inkling2IncAdmitResetForTest();
    std::vector<ChatMessage> base = {
        MakeUser(RandomText(rng, 50, 80)),
        MakeAssistant(rng, RandomText(rng, 50, 80)),
        MakeUser("Summarise in one sentence.")};
    (void)Inkling2RenderAndTokenize(*tok, base, tools, options);
    const std::uint64_t h0 = Inkling2IncAdmitHitCount();
    std::vector<ChatMessage> edited = base;
    edited[0].content += " extra edited sentence here.";
    (void)Inkling2RenderAndTokenize(*tok, edited, tools, options);
    Check(Inkling2IncAdmitHitCount() == h0, "edited earlier message full path");
  }
  {
    Inkling2IncAdmitResetForTest();
    ChatMessage sys(ChatRole::kSystem, "Be terse.");
    std::vector<ChatMessage> base = {sys, MakeUser("Say hello in one line.")};
    (void)Inkling2RenderAndTokenize(*tok, base, tools, options);
    const std::uint64_t h0 = Inkling2IncAdmitHitCount();
    std::vector<ChatMessage> changed = base;
    changed[0].content = "Be verbose and poetic.";
    (void)Inkling2RenderAndTokenize(*tok, changed, tools, options);
    Check(Inkling2IncAdmitHitCount() == h0, "changed system message full path");
  }
  {
    Inkling2IncAdmitResetForTest();
    std::vector<ChatMessage> base = {
        MakeUser(RandomText(rng, 50, 80)),
        MakeAssistant(rng, RandomText(rng, 50, 80)),
        MakeUser("Now say goodbye.")};
    const ChatTemplateOptions low = Options("low");
    const ChatTemplateOptions none = Options("none");
    (void)Inkling2RenderAndTokenize(*tok, base, tools, low);
    const std::uint64_t h0 = Inkling2IncAdmitHitCount();
    (void)Inkling2RenderAndTokenize(*tok, base, tools, none);
    Check(Inkling2IncAdmitHitCount() == h0, "changed effort option full path");
    std::vector<ChatMessage> longer = base;
    longer.push_back(MakeAssistant(rng, "Goodbye."));
    longer.push_back(MakeUser("And again?"));
    (void)Inkling2RenderAndTokenize(*tok, longer, tools, none);
    const std::uint64_t h1 = Inkling2IncAdmitHitCount();
    Check(h1 == h0 + 1, "same options extended reuses");
    // The same request again: same bytes, nothing new at the cut.
    (void)Inkling2RenderAndTokenize(*tok, longer, tools, none);
    const std::uint64_t h2 = Inkling2IncAdmitHitCount();
    Check(h2 == h1 + 1, "exact repeat reuses the whole prompt");
    ChatTemplateOptions thinking_off = none;
    thinking_off.enable_thinking = false;
    (void)Inkling2RenderAndTokenize(*tok, longer, tools, thinking_off);
    Check(Inkling2IncAdmitHitCount() == h2,
          "changed thinking option full path");
  }
  Check(Inkling2IncAdmitMismatchCount() == 0, "verify mismatches 0 in (c)+(d)");

  std::cout << "inkling2_incremental_admit_test: hits_ab=" << hits_ab
            << " mism_ab=" << mism_ab << " frontier_checks=" << frontier_checks
            << " frontier_mismatches=" << frontier_mismatches
            << " hits_now=" << Inkling2IncAdmitHitCount()
            << " mism_now=" << Inkling2IncAdmitMismatchCount()
            << (failures == 0 ? " passed" : " FAILED") << "\n";
  return failures == 0 ? 0 : 1;
}
