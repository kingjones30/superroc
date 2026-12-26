// Runs every file of examples/orchestrator as a user would, against the real
// HTTP server with a made-up model: orchestrator_examples_test [DIR [PYTHON]].
// Node and the OpenAI client are optional; without them their example is named
// as skipped.

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/text_generation_backend.hpp"

namespace {

using superroc::server::ChatRequest;
using superroc::server::TextGenerationBackend;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

// Repeats what it is asked, so a test can see which text reached the model.
class EchoBackend final : public TextGenerationBackend {
public:
  std::string model_id() const override { return "test-model"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 65536; }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const ChatRequest& request, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    Result result;
    // A model that thinks until its limit unless it is told not to.
    if (request.reasoning.enabled.value_or(true)) {
      result.text = "<think>The user wants";
      result.finish_reason = FinishReason::kLength;
      result.completion_tokens = 1;
      if (on_token)
        (void)on_token(result.text);
      return result;
    }
    const std::string text = Reply(request);
    result.finish_reason = FinishReason::kStop;
    result.prompt_tokens = 10;
    result.cached_prompt_tokens = 4;
    for (std::size_t at = 0; at < text.size(); at += 40) {
      const std::string piece = text.substr(at, 40);
      if (on_token && !on_token(piece)) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      ++result.completion_tokens;
    }
    return result;
  }

private:
  static std::string Reply(const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Candidate 1:") != std::string::npos)
      return "2";
    if (last.starts_with("Files of a folder:")) {
      // Every listed file but the first.
      std::string reviews;
      std::size_t at = last.find("\n- ");
      while ((at = last.find("\n- ", at + 1)) != std::string::npos) {
        const std::string name =
            last.substr(at + 3, last.find(" (", at) - at - 3);
        reviews += (reviews.empty() ? "" : ",") + std::string(R"({"file":")") +
                   name + R"(","look_for":"braces"})";
      }
      return R"({"reviews":[)" + reviews + "]}";
    }
    if (request.response_format != nullptr)
      return R"({"topic":"order","urgent":true,"order":1182})";
    bool lead = false;
    for (const auto& tool : request.tools)
      lead = lead || tool.name == "delegate";
    if (lead && !request.subagent &&
        request.messages.back().role == superroc::tokenization::ChatRole::kUser)
      return "<tool_call>\n<function=delegate>\n<parameter=tasks>\n"
             R"([{"id":"rail","prompt":"Rail"},{"id":"road","prompt":"Road"}])"
             "\n</parameter>\n</function>\n</tool_call>";
    return "answer:" + last;
  }
};

struct Run {
  int code;
  std::string output;
};

Run Shell(const std::string& command) {
  std::cout << "$ " << command << '\n';
  FILE* pipe = ::popen((command + " 2>&1").c_str(), "r");
  Expect(pipe != nullptr, "a shell starts");
  Run run{.code = 0, .output = ""};
  char buffer[4096];
  while (const std::size_t n = std::fread(buffer, 1, sizeof buffer, pipe))
    run.output.append(buffer, n);
  const int status = ::pclose(pipe);
  run.code = WIFEXITED(status) ? WEXITSTATUS(status) : 128;
  return run;
}

void ExpectOutput(const Run& run, const std::vector<std::string>& parts) {
  Expect(run.code == 0,
         "exit code " + std::to_string(run.code) + ":\n" + run.output);
  for (const std::string& part : parts)
    Expect(run.output.find(part) != std::string::npos,
           "expected \"" + part + "\" in:\n" + run.output);
}

// The parts stand in the output in this order.
void ExpectOrder(const Run& run, const std::vector<std::string>& parts) {
  std::size_t at = 0;
  for (const std::string& part : parts) {
    at = run.output.find(part, at);
    Expect(at != std::string::npos,
           "\"" + part + "\" in its place in:\n" + run.output);
  }
}

std::string Quoted(const std::filesystem::path& path) {
  return "'" + path.string() + "'";
}

void TestCurl(const std::filesystem::path& examples) {
  ExpectOutput(
      Shell("bash " + Quoted(examples / "curl.sh")),
      {R"("status":"completed")",
       // The summary was written from the results of the three readers.
       R"("output":"answer:Write a note to the customers. Use this:\nanswer:What was the cause)",
       "event: orchestration.created", "event: output.delta",
       "event: orchestration.completed", "data: [DONE]"});
}

void TestBatch(const std::filesystem::path& examples, const std::string& python,
               const std::filesystem::path& folder) {
  const std::string script = python + " " + Quoted(examples / "batch.py");
  ExpectOutput(Shell(script), {R"(mail 1: {"topic":"order")", "mail 6: {",
                               "6 tasks, 60 tokens read, 24 of them"});
  std::ofstream(folder / "mail.txt") << "Dear {{name}}, where is my order?";
  ExpectOutput(Shell(script + " " + Quoted(folder / "mail.txt")),
               {R"(mail 1: {"topic":"order")", "1 tasks"});
  const Run refused = Shell("SUPERROC_MODEL=other " + script);
  Expect(refused.code == 1 &&
             refused.output.find("'other' is not served") != std::string::npos,
         "a refused plan says why: " + refused.output);
}

void TestOpenAiClient(const std::filesystem::path& examples,
                      const std::string& python) {
  if (Shell(python + " -c 'import openai'").code != 0) {
    std::cout << "SKIPPED openai_client.py: the OpenAI client is not "
                 "installed\n";
    return;
  }
  ExpectOutput(Shell(python + " " + Quoted(examples / "openai_client.py")),
               {"(workers: 2)", "1: answer:A name", "3: answer:A name",
                "completed - answer:Write two sentences that announce the talk "
                "\"answer:A title for a talk about old bicycles.\"."});
}

void TestFetch(const std::filesystem::path& examples) {
  if (Shell("node --version").code != 0) {
    std::cout << "SKIPPED stream.mjs: node is not installed\n";
    return;
  }
  const Run run = Shell("node " + Quoted(examples / "stream.mjs") + " 'Tea?'");
  ExpectOutput(run, {"[for starts]", "[for] answer:Give the two strongest",
                     "[against] answer:Give the two strongest",
                     "answer:Decide, in two sentences.\nFor:\nanswer:Give",
                     "[completed after "});
  // Both opinions are there before the decision is written.
  ExpectOrder(run, {"[for] ", "\nanswer:Decide", "[completed after "});
  ExpectOrder(run, {"[against] ", "\nanswer:Decide"});
}

void TestFolderReview(const std::filesystem::path& examples,
                      const std::string& python,
                      const std::filesystem::path& folder) {
  const auto files = folder / "review";
  std::filesystem::create_directories(files / "sub");
  std::ofstream(files / "a.txt") << "The lead leaves this one out.\n";
  std::ofstream(files / "page.html") << "<p>Dear {{ user.name }}</p>\n";
  std::ofstream(files / "sub" / "notes.md") << "# Notes\n";
  std::ofstream(files / "{{name}}.txt") << "A name that looks like a task.\n";
  // Each of these bytes is three as text: more than one task may hold.
  std::ofstream(files / "zlatin1.txt", std::ios::binary)
      << std::string(60000, '\xe9');
  std::ofstream(files / "picture.bin", std::ios::binary)
      << std::string("\0\1\2", 3);
  std::ofstream(files / ".hidden") << "secret\n";
  const Run run = Shell(python + " " + Quoted(examples / "folder_review.py") +
                        " " + Quoted(files));
  ExpectOutput(run,
               {"The lead chose 4 of 5 files:", "page.html: braces",
                "sub/notes.md: braces", "{{name}}.txt: braces",
                "answer:Write the report", "[[name]].txt:\nanswer:{{name}}",
                // The template's own braces reached the worker.
                "<p>Dear {{ user.name }}</p>", " at once"});
  Expect(run.output.find("leaves this one out") == std::string::npos &&
             run.output.find("secret") == std::string::npos,
         "only the chosen files are read out: " + run.output);
}

}  // namespace

int main(int argc, char** argv) {
  const std::filesystem::path examples =
      argc > 1 ? argv[1] : "examples/orchestrator";
  const std::string python = argc > 2 ? argv[2] : "python3";
  std::string pattern =
      (std::filesystem::temp_directory_path() / "examples-XXXXXX").string();
  Expect(::mkdtemp(pattern.data()) != nullptr, "a folder of its own");
  const std::filesystem::path folder = pattern;

  superroc::server::HttpServer server("127.0.0.1", 0,
                                      std::make_shared<EchoBackend>());
  std::string error;
  Expect(server.start(&error), "the server starts: " + error);
  std::jthread worker([&] { server.run(false); });
  const std::string url = "http://127.0.0.1:" + std::to_string(server.port());
  ::setenv("SUPERROC_URL", url.c_str(), 1);
  ::unsetenv("SUPERROC_MODEL");
  ::unsetenv("SUPERROC_API_KEY");
  ::setenv("NO_PROXY", "127.0.0.1", 1);

  TestCurl(examples);
  TestBatch(examples, python, folder);
  TestOpenAiClient(examples, python);
  TestFetch(examples);
  TestFolderReview(examples, python, folder);

  server.stop();
  worker.join();
  std::filesystem::remove_all(folder);
  std::cout << "orchestrator_examples_test: ok\n";
  return 0;
}
