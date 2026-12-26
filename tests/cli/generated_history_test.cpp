#include "src/cli/serve/generated_history.hpp"

#include <cstdlib>
#include <iostream>

using superroc::server::GeneratedHistory;
using superroc::server::RestoreGeneratedReasoning;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;

namespace {
void Check(bool ok, const char* why) {
  if (!ok) {
    std::cerr << why << '\n';
    std::exit(1);
  }
}
}  // namespace

int main() {
  auto& history = GeneratedHistory::Instance();
  std::vector<ChatMessage> turns{{ChatRole::kUser, "first"}};
  history.Remember(turns, "a", "yes", "one");
  turns.emplace_back(ChatRole::kAssistant, "yes");
  turns.emplace_back(ChatRole::kUser, "second");
  history.Remember(turns, "a", "no", "two");
  turns.emplace_back(ChatRole::kAssistant, "no");
  turns.emplace_back(ChatRole::kUser, "last");

  auto restored = RestoreGeneratedReasoning(turns, "a");
  Check(restored && restored->size() == turns.size(), "duplicated a turn");
  for (std::size_t i = 0; i < turns.size(); ++i) {
    Check((*restored)[i].role == turns[i].role &&
              (*restored)[i].content == turns[i].content,
          "changed the role or content");
    Check(turns[i].thought.empty(), "modified the original echo");
  }
  Check((*restored)[1].thought == "one" && (*restored)[3].thought == "two",
        "did not use the original client prefix");
  Check(!RestoreGeneratedReasoning(turns, "b"), "crossed client boundary");
  turns.back().images.emplace_back();
  Check(!RestoreGeneratedReasoning(turns, "a"), "restored vision history");
  turns.back().images.clear();
  turns[3].content = "changed";
  restored = RestoreGeneratedReasoning(turns, "a");
  Check(restored && restored->size() == turns.size() &&
            (*restored)[1].thought == "one" && (*restored)[3].thought.empty(),
        "restored a changed reply");
  turns[1].content = "other";
  Check(!RestoreGeneratedReasoning(turns, "a"), "ignored first divergence");
  turns[1].thought = "client supplied";
  turns[3].tool_calls.push_back({"id", "tool", {}});
  turns[4].role = ChatRole::kTool;
  history.Remember(turns, "a", "final", "three");
  turns.emplace_back(ChatRole::kAssistant, "final");
  turns.emplace_back(ChatRole::kUser, "next");
  restored = RestoreGeneratedReasoning(turns, "a");
  Check(restored && restored->size() == turns.size() &&
            (*restored)[1].thought == "client supplied" &&
            (*restored)[3].thought.empty() && (*restored)[5].thought == "three",
        "lost explicit reasoning or tool history");
}
