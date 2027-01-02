#include "src/cli/serve/thought_log.hpp"

#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/core/json.hpp"

namespace {

using superroc::server::ReplySpans;
using superroc::server::SplitThoughts;
using superroc::server::ThoughtControls;
using superroc::server::ThoughtLog;
using superroc::server::ThoughtRecord;
namespace fs = std::filesystem;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

std::vector<std::string> Lines(const fs::path& path) {
  std::vector<std::string> lines;
  std::ifstream input(path);
  for (std::string line; std::getline(input, line);)
    lines.push_back(line);
  return lines;
}

std::string Text(const superroc::json::Value& value, const std::string& key) {
  const auto* found = value.find(key);
  return found != nullptr && found->is_string() ? found->str() : "missing";
}

double Number(const superroc::json::Value& value, const std::string& key) {
  const auto* found = value.find(key);
  return found != nullptr && found->is_number() ? found->as_double(-1) : -1;
}

ThoughtRecord Record(std::string_view thought, std::string_view after) {
  ThoughtRecord record;
  record.model = "test";
  record.controls = superroc::json::Value::object();
  record.prompt_tokens = 11;
  record.thought_tokens = 5;
  record.reply_tokens = 9;
  record.finish = "stop";
  record.ended_by = "answer_watch";
  record.thought_seconds = 1.25;
  record.thought = thought;
  record.after = after;
  return record;
}

void TestOneLineForAReply() {
  const auto path =
      fs::temp_directory_path() /
      ("superroc-think-log-" + std::to_string(::getpid()) + ".jsonl");
  fs::remove(path);
  Expect(!ThoughtLog::Enabled(), "the log is off by default");
  ThoughtLog::Write(Record("nobody", "reads this"));
  Expect(ThoughtLog::Open("think.jsonl").has_value() && !ThoughtLog::Enabled(),
         "a relative path opens nothing");
  ::umask(0);
  Expect(!ThoughtLog::Open(path.string()) && ThoughtLog::Enabled(),
         "an absolute one opens the log");
  struct stat status{};
  Expect(::stat(path.c_str(), &status) == 0 && (status.st_mode & 0777) == 0600,
         "only the owner may read it");
  std::string after;
  for (int i = 0; i < 2500; ++i)
    after += "\xCF\x80";
  ThoughtLog::Write(Record("one\ntwo \xFF", after));
  ThoughtLog::Write(Record("three", ""));
  // Past the limit a write is cut short; the signal would end the process.
  (void)std::signal(SIGXFSZ, SIG_IGN);
  rlimit original{};
  Expect(::getrlimit(RLIMIT_FSIZE, &original) == 0, "the limit reads");
  auto limited = original;
  limited.rlim_cur = fs::file_size(path) + 16;
  Expect(::setrlimit(RLIMIT_FSIZE, &limited) == 0, "the limit holds");
  ThoughtLog::Write(Record(std::string(1000, 'x'), ""));
  Expect(::setrlimit(RLIMIT_FSIZE, &original) == 0, "the limit is lifted");
  ThoughtLog::Write(Record("four", ""));
  // Another start goes on behind what is there.
  ThoughtLog::Close();
  Expect(!ThoughtLog::Enabled() && !ThoughtLog::Open(path.string()),
         "the log opens again");
  ThoughtLog::Write(Record("five", ""));
  ThoughtLog::Close();

  // Neither a link nor a file that others may read becomes the log.
  const fs::path link = path.string() + ".link";
  fs::remove(link);
  fs::create_symlink(path, link);
  Expect(ThoughtLog::Open(link.string()).has_value() && !ThoughtLog::Enabled(),
         "a link opens nothing");
  fs::remove(link);
  Expect(::chmod(path.c_str(), 0644) == 0 &&
             ThoughtLog::Open(path.string()).has_value() &&
             !ThoughtLog::Enabled(),
         "a file others may read opens nothing");

  const auto lines = Lines(path);
  fs::remove(path);
  Expect(lines.size() == 5, "one line for each reply, a torn one included");
  const auto first = superroc::json::parse(lines[0]);
  Expect(Text(first, "thought") == "one\ntwo \xEF\xBF\xBD" &&
             Text(first, "after").size() == 4000 &&
             Text(first, "ended_by") == "answer_watch" &&
             Text(first, "time").ends_with("Z") &&
             Number(first, "thought_seconds") == 1.25 &&
             Number(first, "prompt_tokens") == 11,
         "the line holds the thought whole and 2,000 characters behind it");
  Expect(Text(superroc::json::parse(lines[3]), "thought") == "four" &&
             Text(superroc::json::parse(lines[4]), "thought") == "five",
         "a torn line spoils no other");
}

void TestSplit() {
  ReplySpans spans;
  spans.begin = ReplySpans::Begin::kThought;
  spans.thought_starts = {"<think>"};
  spans.thought_ends = {"</think>"};
  const auto plain = SplitThoughts(spans, "a b</think>\n\nThe end.");
  Expect(plain.thought == "a b" && plain.after == "\n\nThe end.",
         "the tag belongs to neither part");
  spans.call_starts = {"<tool_call>"};
  const auto call = SplitThoughts(spans, "plan<tool_call>x</tool_call>");
  Expect(call.thought == "plan" && call.after == "<tool_call>x</tool_call>",
         "a call that ends the thought follows it whole");
  const auto quoted = SplitThoughts(spans, "a <tool_call> tag</think>Yes.");
  Expect(quoted.thought == "a <tool_call> tag" && quoted.after == "Yes.",
         "one that the thought only mentions stays in it");
  spans.begin = ReplySpans::Begin::kMayThink;
  Expect(SplitThoughts(spans, "No thought.").thought.empty(),
         "a reply without a thought has none");
  const auto cut = SplitThoughts(spans, "<think>never done");
  Expect(cut.thought == "never done" && cut.after.empty(),
         "a thought that ran into the limit is all there is");
  spans.reopens = true;
  const auto two =
      SplitThoughts(spans, "<think>one</think> and <think>two</think>Yes.");
  Expect(two.thought == "one\ntwo" && two.after == "Yes.",
         "behind two thoughts stands what follows the second");
}

void TestControls() {
  superroc::ReasoningOptions reasoning;
  superroc::sampling::SamplingConfig sampling;
  Expect(ThoughtControls(reasoning, sampling, "").dump() == "{}",
         "nothing in force, nothing named");
  reasoning.enabled = true;
  reasoning.budget_tokens = 64;
  auto guard = std::make_shared<superroc::sampling::ReasoningLoopGuard>();
  guard->answer = {.times = 3, .gap = 200};
  sampling.reasoning_loop_guard = guard;
  auto controls = ThoughtControls(reasoning, sampling, "In short:");
  Expect(controls.find("budget") == nullptr &&
             controls.find("loop_guard") == nullptr &&
             Text(controls, "answer_watch") == "3:200" &&
             Text(controls, "open_message") == "In short:",
         "only what the sampler does is in force");
  sampling.reasoning_budget =
      std::make_shared<superroc::sampling::ReasoningBudget>();
  Expect(Number(ThoughtControls(reasoning, sampling, ""), "budget") == 64,
         "a budget is named as it was asked for");
}

}  // namespace

int main() {
  TestOneLineForAReply();
  TestSplit();
  TestControls();
  std::cout << "thought_log_test passed\n";
}
