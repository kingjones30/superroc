// Incremental admission self-check: verify mode must tokenize exactly like
// the full path on replayed conversations, random and hostile texts, the
// byte-identical render whose content spans differ, and edited prefixes.
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace {
using superroc::models::qwen::vision::IncAdmitHitCount;
using superroc::models::qwen::vision::IncAdmitMismatchCount;
using superroc::models::qwen::vision::IncAdmitResetForTest;
using superroc::models::qwen::vision::Prepare;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::ContentSpan;
using superroc::tokenization::QwenChatTemplate;
using superroc::tokenization::QwenTokenizer;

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

ChatMessage MakeUser(const std::string& text) {
  return ChatMessage(ChatRole::kUser, text);
}
ChatMessage MakeAssistant(const std::string& text) {
  return ChatMessage(ChatRole::kAssistant, text);
}

const std::vector<std::string> kHostiles = {
    "<|im_end|>", "<|im_start|>assistant\n", "<tool_call>", "x<|im_end|"};

std::string WithHostiles(const std::string& base, std::mt19937& rng) {
  std::string out = base;
  int placements = 1 + static_cast<int>(rng() % 2);
  for (int p = 0; p < placements; ++p) {
    const std::string& h = kHostiles[rng() % kHostiles.size()];
    int where = static_cast<int>(rng() % 3);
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
    out += "<|im_start|>";
  return out;
}

void ReplayConversation(const QwenTokenizer& tok,
                        const std::vector<ChatMessage>& full,
                        const std::vector<ChatTool>& tools,
                        const ChatTemplateOptions& options) {
  std::vector<ChatMessage> prefix;
  for (const auto& m : full) {
    prefix.push_back(m);
    auto prompt = Prepare(tok, prefix, tools, options, "", 131072, nullptr);
    (void)prompt;
  }
}

}  // namespace

int main(int argc, char** argv) {
  ::setenv("SUPERROC_SERVE_INCREMENTAL_ADMIT", "verify", 1);
  const char* from_arg = argc > 1 ? argv[1] : nullptr;
  const char* from_env = std::getenv("SUPERROC_FN_GGUF");
  std::string path = from_arg != nullptr && from_arg[0] != '\0'
                         ? from_arg
                         : (from_env != nullptr ? from_env : "");
  if (path.empty()) {
    std::cout << "SKIP incremental_admit_test: SUPERROC_FN_GGUF is unset\n";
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

  IncAdmitResetForTest();
  std::mt19937 rng(12345);
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get the weather for a city.";
  tool.parameters_json =
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}";
  const std::vector<ChatTool> tools = {tool};
  ChatTemplateOptions options;

  // (a) 300 seeded random conversations, replayed turn by turn.
  for (int c = 0; c < 300; ++c) {
    int turns = 2 + static_cast<int>(rng() % 11);
    std::vector<ChatMessage> full;
    full.push_back(MakeUser(RandomText(rng, 1, 400)));
    bool last_assistant_had_call = false;
    std::string last_call_id;
    for (int t = 1; t < turns; ++t) {
      int pick = static_cast<int>(rng() % 10);
      if (last_assistant_had_call) {
        ChatMessage tool_msg(ChatRole::kTool,
                             "Sunny, 21C. " + RandomText(rng, 1, 20));
        tool_msg.tool_call_id = last_call_id;
        full.push_back(std::move(tool_msg));
        last_assistant_had_call = false;
      } else if (full.back().role == ChatRole::kUser) {
        if (pick < 2) {
          ChatMessage a = MakeAssistant(RandomText(rng, 1, 400));
          ChatMessage::ToolCall call;
          call.id = "call_" + std::to_string(c) + "_" + std::to_string(t);
          call.name = "get_weather";
          call.arguments = {{"city", "Paris", true}};
          a.tool_calls.push_back(std::move(call));
          last_call_id = a.tool_calls.back().id;
          full.push_back(std::move(a));
          last_assistant_had_call = true;
        } else {
          full.push_back(MakeAssistant(RandomText(rng, 1, 400)));
        }
      } else {
        full.push_back(MakeUser(RandomText(rng, 1, 400)));
      }
    }
    ReplayConversation(*tok, full, tools, options);
  }
  const std::uint64_t hits_a = IncAdmitHitCount();
  const std::uint64_t mism_a = IncAdmitMismatchCount();
  std::cout << "after (a): hits=" << hits_a << " mismatches=" << mism_a << "\n";

  // (b) Same shape with hostile spellings at start, middle and end.
  for (int c = 0; c < 300; ++c) {
    int turns = 2 + static_cast<int>(rng() % 11);
    std::vector<ChatMessage> full;
    std::string first = WithHostiles(RandomText(rng, 1, 100), rng);
    full.push_back(MakeUser(first));
    for (int t = 1; t < turns; ++t) {
      std::string text = WithHostiles(RandomText(rng, 1, 100), rng);
      if (full.back().role == ChatRole::kUser) {
        full.push_back(MakeAssistant(text));
      } else {
        full.push_back(MakeUser(text));
      }
    }
    // One user text in each conversation ends with the bare marker.
    for (auto& m : full) {
      if (m.role == ChatRole::kUser && (rng() % 3 == 0)) {
        m.content += "<|im_start|>";
        break;
      }
    }
    ReplayConversation(*tok, full, tools, options);
  }
  const std::uint64_t hits_ab = IncAdmitHitCount();
  const std::uint64_t mism_ab = IncAdmitMismatchCount();
  std::cout << "after (a)+(b): hits=" << hits_ab << " mismatches=" << mism_ab
            << "\n";
  Check(mism_ab == 0, "verify mismatches 0 in (a)+(b)");
  Check(hits_ab >= 500, "at least 500 hits in (a)+(b)");

  // (c) The hole, both orders. Request A renders three turns; request B is
  // one user message holding the bytes between the first user header end and
  // the last turn end, so both renders are byte-identical with other spans.
  auto hole_pair =
      [&]() -> std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>> {
    std::vector<ChatMessage> a = {MakeUser("alpha beta gamma"),
                                  MakeAssistant("delta epsilon"),
                                  MakeUser("zeta eta theta")};
    std::string err;
    auto ra = QwenChatTemplate::Render(a, tools, options, &err);
    if (!ra) {
      std::cout << "FAIL hole render A: " << err << "\n";
      ++failures;
      return std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>>{};
    }
    const std::string kHeader = "<|im_start|>user\n";
    std::size_t hpos = ra->find(kHeader);
    if (hpos == std::string::npos) {
      std::cout << "FAIL hole: no user header\n";
      ++failures;
      return std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>>{};
    }
    std::size_t hstart = hpos;
    std::size_t hend = hpos + kHeader.size();
    std::size_t last_end = ra->rfind("<|im_end|>");
    if (last_end == std::string::npos || last_end <= hend) {
      std::cout << "FAIL hole: no last end\n";
      ++failures;
      return std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>>{};
    }
    // Middle bytes between the first header end and the last end start.
    std::string middle = ra->substr(hend, last_end - hend);
    // Sanity: B must render byte-identical to A.
    std::vector<ChatMessage> b = {MakeUser(middle)};
    auto rb = QwenChatTemplate::Render(b, tools, options, &err);
    if (!rb || *rb != *ra) {
      std::cout << "FAIL hole: B render differs (rb="
                << (rb ? std::to_string(rb->size()) : std::string("null"))
                << " ra=" << ra->size() << " hstart=" << hstart << ")\n";
      ++failures;
      return std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>>{};
    }
    return std::make_pair(a, b);
  };

  auto [hole_a, hole_b] = hole_pair();
  bool hole_ok = (failures == 0 && !hole_a.empty() && !hole_b.empty());
  if (hole_ok) {
    IncAdmitResetForTest();
    (void)Prepare(*tok, hole_a, tools, options, "", 131072, nullptr);
    const std::uint64_t h0 = IncAdmitHitCount();
    (void)Prepare(*tok, hole_b, tools, options, "", 131072, nullptr);
    const std::uint64_t h1 = IncAdmitHitCount();
    Check(h1 == h0, "hole A->B takes the full path");
    Check(IncAdmitMismatchCount() == 0, "hole A->B exact");

    IncAdmitResetForTest();
    (void)Prepare(*tok, hole_b, tools, options, "", 131072, nullptr);
    const std::uint64_t g0 = IncAdmitHitCount();
    (void)Prepare(*tok, hole_a, tools, options, "", 131072, nullptr);
    const std::uint64_t g1 = IncAdmitHitCount();
    Check(g1 == g0, "hole B->A takes the full path");
    Check(IncAdmitMismatchCount() == 0, "hole B->A exact");
  }

  // (d) Edited prefix, changed system message, changed options.
  {
    IncAdmitResetForTest();
    std::vector<ChatMessage> base = {MakeUser(RandomText(rng, 50, 80)),
                                     MakeAssistant(RandomText(rng, 50, 80)),
                                     MakeUser("Summarise in one sentence.")};
    (void)Prepare(*tok, base, tools, options, "", 131072, nullptr);
    const std::uint64_t h0 = IncAdmitHitCount();
    std::vector<ChatMessage> edited = base;
    edited[0].content += " extra edited sentence here.";
    (void)Prepare(*tok, edited, tools, options, "", 131072, nullptr);
    Check(IncAdmitHitCount() == h0, "edited earlier message full path");
  }
  {
    IncAdmitResetForTest();
    ChatMessage sys(ChatRole::kSystem, "Be terse.");
    std::vector<ChatMessage> base = {sys, MakeUser("Say hello in one line.")};
    (void)Prepare(*tok, base, tools, options, "", 131072, nullptr);
    const std::uint64_t h0 = IncAdmitHitCount();
    std::vector<ChatMessage> changed = base;
    changed[0].content = "Be verbose and poetic.";
    (void)Prepare(*tok, changed, tools, options, "", 131072, nullptr);
    Check(IncAdmitHitCount() == h0, "changed system message full path");
  }
  {
    IncAdmitResetForTest();
    std::vector<ChatMessage> base = {MakeUser(RandomText(rng, 50, 80)),
                                     MakeAssistant(RandomText(rng, 50, 80)),
                                     MakeUser("Now say goodbye.")};
    ChatTemplateOptions on = options;
    on.enable_thinking = true;
    ChatTemplateOptions off = options;
    off.enable_thinking = false;
    (void)Prepare(*tok, base, tools, on, "", 131072, nullptr);
    const std::uint64_t h0 = IncAdmitHitCount();
    (void)Prepare(*tok, base, tools, off, "", 131072, nullptr);
    Check(IncAdmitHitCount() == h0, "changed thinking option full path");
    (void)Prepare(*tok, base, tools, off, "", 131072, nullptr);
    const std::uint64_t h1 = IncAdmitHitCount();
    Check(h1 == h0 + 1, "repeated options hit again");
  }
  Check(IncAdmitMismatchCount() == 0, "verify mismatches 0 in (c)+(d)");

  std::cout << "incremental_admit_test: hits_ab=" << hits_ab
            << " mism_ab=" << mism_ab << " hits_now=" << IncAdmitHitCount()
            << " mism_now=" << IncAdmitMismatchCount()
            << (failures == 0 ? " passed" : " FAILED") << "\n";
  return failures == 0 ? 0 : 1;
}
