#include "src/cli/bench/bench.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace {

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

void TestDefaultOptions() {
  const std::array<const char*, 0> args{};
  const auto options = superroc::cli::ParseBenchOptions(args);
  Expect(options.has_value(), "default options parse");
  Expect(options->model_path.empty(), "no implicit model path");
  Expect(options->n_prompts == std::vector<std::size_t>{2048},
         "default prefill is 2048 tokens");
  Expect(options->n_depths == std::vector<std::size_t>{0},
         "default depth is zero");
  Expect(options->repetitions == 1, "default is one repetition");
  Expect(options->draft_tokens == 7, "default draft ceiling is seven");
  Expect(options->min_draft_tokens == 1, "default minimum draft is one");
  Expect(options->sampling.temperature == 0.0F && options->sampling.seed == 0,
         "benchmark sampling defaults remain greedy");
}

void TestDs4SamplingOptions() {
  const std::array<const char*, 4> args = {"--temperature", "0.6", "--seed",
                                           "7"};
  const auto options = superroc::cli::ParseBenchOptions(args);
  Expect(options && options->sampling.temperature == 0.6F &&
             options->sampling.seed == 7,
         "DS4 benchmark retains temperature and seed");
  for (const char* value : {"-1", "nan", "inf"}) {
    const std::array<const char*, 2> invalid = {"--temperature", value};
    Expect(!superroc::cli::ParseBenchOptions(invalid),
           "invalid benchmark temperature is rejected");
  }
  const std::array<const char*, 2> invalid_seed = {"--seed", "-1"};
  Expect(!superroc::cli::ParseBenchOptions(invalid_seed),
         "negative benchmark seed is rejected");
}

void TestFlashMtpSamplingOptions() {
  const char* args[] = {"--speculative",
                        "mtp",
                        "--mtp-model",
                        "mtp.gguf",
                        "--draft-tokens",
                        "3",
                        "--temperature",
                        "0.8",
                        "--seed",
                        "73",
                        "--top-k",
                        "40",
                        "--top-p",
                        "0.9",
                        "--min-p",
                        "0.01",
                        "--min-keep",
                        "2",
                        "--repeat-penalty",
                        "1.1",
                        "--repeat-last-n",
                        "16",
                        "--frequency-penalty",
                        "0.2",
                        "--presence-penalty",
                        "0.1"};
  const auto options = superroc::cli::ParseBenchOptions(args);
  Expect(options.has_value(), "Flash MTP sampling options parse");
  const auto& s = options->sampling;
  Expect(options->draft_tokens == 3 && s.temperature == 0.8F && s.seed == 73 &&
             s.top_k == 40 && s.top_p == 0.9F && s.min_p == 0.01F &&
             s.min_keep == 2 && s.repeat_penalty == 1.1F &&
             s.repeat_last_n == 16 && s.frequency_penalty == 0.2F &&
             s.presence_penalty == 0.1F,
         "Flash MTP benchmark retains every sampling control");
}

void TestDepthOptions() {
  const std::array<const char*, 8> args = {
      "--n-prompt",    "2048",      "--n-gen",
      "128",           "--n-depth", "4096,8192,12288,16384",
      "--repetitions", "1"};
  const auto options = superroc::cli::ParseBenchOptions(args);
  Expect(options.has_value(), "depth options parse");
  Expect(options->n_prompts == std::vector<std::size_t>{2048},
         "prompt length parsed");
  Expect(options->n_gens == std::vector<std::size_t>{128},
         "generation length parsed");
  Expect(
      options->n_depths == std::vector<std::size_t>{4096, 8192, 12288, 16384},
      "depth list parsed");
  Expect(options->repetitions == 1, "repetition count parsed");
}

void TestInvalidDepth() {
  std::string error;
  const std::array<const char*, 2> args = {"--n-depth", "invalid"};
  Expect(!superroc::cli::ParseBenchOptions(args, &error).has_value(),
         "invalid depth rejected");
  Expect(!error.empty(), "invalid depth reports an error");

  const std::array<const char*, 4> range_args = {"--draft-tokens", "3",
                                                 "--min-draft-tokens", "4"};
  Expect(!superroc::cli::ParseBenchOptions(range_args, &error).has_value(),
         "invalid draft range rejected");

  const std::array<const char*, 4> unsupported_floor = {
      "--speculative", "dflash2", "--min-draft-tokens", "2"};
  Expect(!superroc::cli::ParseBenchOptions(unsupported_floor, &error)
                 .has_value() &&
             error.find("min-draft-tokens") != std::string::npos,
         "DFlash2 rejects an unsupported minimum draft length");
  for (const char* policy : {"fixed", "adaptive", "unknown"}) {
    const std::array<const char*, 4> args = {"--speculative", "dflash2",
                                             "--draft-policy", policy};
    const auto parsed = superroc::cli::ParseBenchOptions(args, &error);
    Expect(parsed.has_value() == (std::string_view(policy) != "unknown"),
           "DFlash benchmark validates its controller");
    if (parsed)
      Expect(parsed->draft_policy == policy,
             "DFlash benchmark retains the requested controller");
  }
  const std::array<const char*, 2> policy_without_backend = {"--draft-policy",
                                                             "adaptive"};
  Expect(!superroc::cli::ParseBenchOptions(policy_without_backend, &error),
         "a DFlash controller requires its backend");
}

void TestInvalidWorkload() {
  for (const char* option : {"-p", "-n", "-d"}) {
    for (const char* count : {"32x", "32,bad", "32,", ",32", "-1"}) {
      const char* args[] = {option, count};
      Expect(!superroc::cli::ParseBenchOptions(args),
             "malformed workload is rejected");
    }
  }
  const char* no_runs[] = {"-r", "0"};
  Expect(!superroc::cli::ParseBenchOptions(no_runs),
         "zero repetitions are rejected");
  const char* empty[] = {"-p", "0", "-n", "0"};
  Expect(!superroc::cli::ParseBenchOptions(empty),
         "empty benchmark is rejected");
  const char* decode[] = {"-p", "0", "-n", "64"};
  const auto options = superroc::cli::ParseBenchOptions(decode);
  Expect(options && options->n_prompts.empty() && options->n_gens.size() == 1,
         "zero still disables an individual workload");
}

void TestQwenRequiredContext() {
  superroc::cli::BenchOptions options;
  options.n_prompts = {512};
  options.n_gens = {4096};
  options.n_depths = {0};
  auto context = superroc::cli::QwenBenchRequiredContext(options);
  Expect(context && *context >= 16 + 4096,
         "depth-0 generation counts the 16 primed tokens");
  options.speculative_backend = "dflash2";
  options.draft_tokens = 7;
  context = superroc::cli::QwenBenchRequiredContext(options);
  Expect(context && *context >= 16 + 4096 + 8,
         "speculative generation counts the verify rows");
  options.speculative_backend.clear();
  options.n_gens = {128};
  options.n_depths = {8192};
  context = superroc::cli::QwenBenchRequiredContext(options);
  Expect(context && *context >= 8192 + 512 && *context >= 8192 + 128,
         "depth runs keep depth plus workload");
  options.n_depths = {0};
  options.n_gens = {128};
  context = superroc::cli::QwenBenchRequiredContext(options);
  Expect(context && *context == 4096, "small runs keep the 4096 floor");
  options.n_depths = {std::size_t{0xffffffffu}};
  Expect(!superroc::cli::QwenBenchRequiredContext(options).has_value(),
         "oversized context is refused");
}

// Answers token requests with times that are easy to read back: 1 ms for each
// computed prompt token, 2 ms for each token behind the first one. The prompt
// cache keeps every `cache_step`-th position of the prompts it saw.
class FakeServedModel final : public superroc::server::TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;

  struct Seen {
    std::vector<std::uint32_t> prompt;
    std::size_t max_tokens;
    bool ignore_eos;
    bool cached;
    float temperature;
  };

  class Request final : public GenerationRequest {
  public:
    explicit Request(Result result) : result_(std::move(result)) {}
    Result Wait(const TokenCallback&, const ProgressCallback&,
                const StartCallback&) override {
      return result_;
    }
    void Cancel() noexcept override {}

  private:
    Result result_;
  };

  std::string model_id() const override { return "fake"; }
  bool ready() const override { return true; }
  std::size_t count_tokens(std::string_view) const override { return 0; }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    throw std::logic_error("the benchmark sends token IDs");
  }
  Result chat(const superroc::server::ChatRequest&, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&, const TokenCallback&) override {
    throw std::logic_error("the benchmark sends token IDs");
  }

  std::shared_ptr<GenerationRequest> start_tokens(
      std::vector<std::uint32_t> prompt, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck&, bool, bool ignore_eos, std::string_view,
      const std::vector<std::string>&, bool, bool cache_prompt) override {
    std::size_t common = 0;
    if (cache_prompt) {
      for (const auto& request : seen) {
        std::size_t same = 0;
        while (request.cached && same < request.prompt.size() &&
               same < prompt.size() && request.prompt[same] == prompt[same])
          ++same;
        common = std::max(common, same);
      }
      common = std::min(common, prompt.size() - 1) / cache_step * cache_step;
    }
    Result result;
    result.prompt_tokens = prompt.size();
    result.cached_prompt_tokens = common;
    result.prefill_tokens = prompt.size() - common;
    result.prefill_ms = static_cast<double>(result.prefill_tokens);
    result.completion_tokens = std::min(max_tokens, most_tokens);
    result.decode_ms = 2.0 * static_cast<double>(max_tokens - 1);
    result.tokens.assign(result.completion_tokens, 7);
    if (drafts) {
      result.draft_tokens = 4;
      result.draft_accepted_tokens = 3;
    }
    seen.push_back(
        {prompt, max_tokens, ignore_eos, cache_prompt, sampling.temperature});
    return std::make_shared<Request>(std::move(result));
  }

  std::vector<Seen> seen;
  std::size_t cache_step{1};
  std::size_t most_tokens{1u << 20};
  bool drafts{false};
};

struct ServedRun {
  std::string rows;
  std::string log;
};

ServedRun RunServed(const superroc::cli::BenchOptions& options,
                    FakeServedModel& model) {
  std::ostringstream rows, log;
  Expect(superroc::cli::RunServedBenchmark(
             options, {.name = "fake", .size = "1 GiB", .params = "1 B"}, model,
             rows, log) == 0,
         "the served benchmark ends well");
  return {.rows = rows.str(), .log = log.str()};
}

bool Has(const std::string& text, std::string_view part) {
  return text.find(part) != std::string::npos;
}

// With --json every row is followed by its runs, for programs that read them.
void TestServedRunLines() {
  superroc::cli::BenchOptions options;
  options.n_prompts = {32};
  options.n_gens = {8};
  options.repetitions = 2;
  FakeServedModel model;
  Expect(!Has(RunServed(options, model).rows, "tok_s"),
         "no run lines without --json");
  options.json = true;
  const auto rows = RunServed(options, model).rows;
  std::istringstream lines(rows);
  std::string line;
  std::vector<std::string> tests;
  while (std::getline(lines, line)) {
    if (!line.starts_with("{"))
      continue;
    const auto run = superroc::json::parse(line);
    tests.push_back(run.find("test")->str());
    Expect(run.find("tok_s")->size() == 2, "one speed for every counted run");
  }
  Expect(tests == std::vector<std::string>{"pp32", "tg8"},
         "one line behind each row, with the name of the row");
}

void TestServedFamilies() {
  using superroc::cli::BenchRunsServed;
  for (const char* served : {"gemma4", "nemochonk", "raon1", "bailingmoe3"})
    Expect(BenchRunsServed(served, ""), served);
  for (const char* own : {"qwen35", "qwen35moe", "qwen4exp", "deepseek4",
                          "flint", "muse-glimmer", "inkling2_loop", "llama"})
    Expect(!BenchRunsServed(own, "") && !BenchRunsServed(own, "mtp"), own);
  Expect(BenchRunsServed("inkling2_loop", "dspark"),
         "only the server loads the Inkling 2 DSpark drafter");
  Expect(!BenchRunsServed("qwen35", "dspark"), "no Qwen file takes DSpark");
  Expect(!BenchRunsServed("", ""), "a file without a family");

  superroc::cli::BenchOptions options;
  Expect(superroc::cli::ServedBenchRefusal(options).empty(),
         "the default options pass");
  options.concurrency = {1, 2};
  Expect(!superroc::cli::ServedBenchRefusal(options).empty(),
         "several requests at once are refused");
  options.concurrency = {1};
  options.validate_prefill_tokens = 64;
  Expect(!superroc::cli::ServedBenchRefusal(options).empty(),
         "--validate-prefill is refused, not ignored");
}

void TestServedRows() {
  superroc::cli::BenchOptions options;
  options.n_prompts = {512};
  options.n_gens = {128};
  options.repetitions = 2;
  options.sampling.temperature = 0.5F;
  FakeServedModel model;
  auto run = RunServed(options, model);
  // A warm-up and two counted runs of each row.
  Expect(model.seen.size() == 6, "a warm-up comes before the counted runs");
  Expect(Has(run.rows, " pp512 |") && Has(run.rows, "1000.00 ± 0.00"),
         "the prompt row gives computed tokens over prompt time");
  // 128 tokens in 256 ms: the first token of the reply came with the prompt.
  Expect(Has(run.rows, " tg128 |") && Has(run.rows, " 500.00 ± 0.00"),
         "the generation row leaves out the token of the prompt");
  for (const auto& request : model.seen) {
    Expect(!request.cached, "a run without depth uses no prompt cache");
    Expect(request.ignore_eos, "an end token does not shorten a run");
    Expect(request.temperature == 0.5F, "the sampling options arrive");
  }
  Expect(model.seen[0].prompt.size() == 512 && model.seen[0].max_tokens == 1 &&
             model.seen[3].prompt.size() == 16 &&
             model.seen[3].max_tokens == 129,
         "prompt and reply lengths of the runs");
  Expect(run.log.empty(), "nothing to remark");
}

void TestServedDepth() {
  superroc::cli::BenchOptions options;
  options.n_prompts = {100};
  options.n_gens = {};
  options.n_depths = {1000};
  options.repetitions = 3;
  FakeServedModel exact;
  auto run = RunServed(options, exact);
  Expect(Has(run.rows, "pp100 @ d1000 |") && run.log.empty(),
         "a cache that holds the depth measures the prompt alone");
  for (std::size_t i = 1; i < exact.seen.size(); ++i) {
    Expect(exact.seen[i].cached && exact.seen[i].prompt.size() == 1100,
           "depth runs read the depth from the cache");
    for (std::size_t j = 1; j < i; ++j)
      Expect(exact.seen[i].prompt[1000] != exact.seen[j].prompt[1000],
             "no run may find the prompt of another run");
  }
  // Saved positions every 256 tokens: 768 of 1000 stay, 232 are read again.
  FakeServedModel coarse;
  coarse.cache_step = 256;
  run = RunServed(options, coarse);
  Expect(Has(run.rows, "1000.00 ± 0.00"),
         "the speed counts every computed token");
  Expect(Has(run.log, "held 768 of 1000 tokens") && Has(run.log, "other 232"),
         "a row that covers more than its name says so");
}

void TestServedDrafts() {
  superroc::cli::BenchOptions options;
  options.n_prompts = {};
  options.n_gens = {64};
  options.speculative_backend = "mtp";
  options.verbose = true;
  FakeServedModel model;
  model.drafts = true;
  auto run = RunServed(options, model);
  Expect(Has(run.rows, " tg64-mtp |") && Has(run.log, "acceptance=0.750") &&
             Has(run.log, "sha256="),
         "a drafted row names its drafter and its acceptance");
  FakeServedModel plain;
  run = RunServed(options, plain);
  Expect(Has(run.log, "drafted no token"),
         "a drafter that never drafted is named");

  FakeServedModel early;
  early.most_tokens = 10;
  bool refused = false;
  try {
    (void)RunServed(options, early);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Expect(refused, "a reply that ends early gives no speed");
}

void TestDraftTokensGiven() {
  const std::array<const char*, 2> args = {"--draft-tokens", "7"};
  const auto given = superroc::cli::ParseBenchOptions(args);
  const auto open =
      superroc::cli::ParseBenchOptions(std::span<const char* const>{});
  Expect(
      given && given->draft_tokens_given && open && !open->draft_tokens_given,
      "the loader learns whether a draft length was given");
}

#if defined(ENGINE_ENABLE_HIP)
// A GGUF file that holds an architecture, a name and one small tensor.
std::filesystem::path WriteSmallGguf(std::string_view architecture) {
  std::string bytes = "GGUF";
  const auto pod = [&](auto value) {
    bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  const auto text = [&](std::string_view value) {
    pod(std::uint64_t{value.size()});
    bytes.append(value);
  };
  const auto field = [&](std::string_view key, std::string_view value) {
    text(key);
    pod(std::uint32_t{8});  // a string
    text(value);
  };
  pod(std::uint32_t{3});  // version
  pod(std::uint64_t{1});  // tensors
  pod(std::uint64_t{2});  // metadata fields
  field("general.architecture", architecture);
  field("general.name", "small");
  text("token_embd.weight");
  pod(std::uint32_t{1});   // dimensions
  pod(std::uint64_t{32});  // elements
  pod(std::uint32_t{0});   // F32
  pod(std::uint64_t{0});   // offset
  bytes.resize((bytes.size() + 31) / 32 * 32 + 32 * sizeof(float));
  const auto path = std::filesystem::temp_directory_path() /
                    ("bench_test_" + std::to_string(::getpid()) + "_" +
                     std::string(architecture) + ".gguf");
  std::ofstream(path, std::ios::binary) << bytes;
  return path;
}

void TestRunBenchLoadsServedFamilies() {
  for (const char* architecture : {"gemma4", "nemochonk"}) {
    const auto path = WriteSmallGguf(architecture);
    const std::string name = path.string();
    const std::array<const char*, 8> args = {
        "--model", name.c_str(), "-p", "5000", "-n", "8", "-d", "0,100"};
    auto model = std::make_shared<FakeServedModel>();
    std::uint32_t context = 0;
    const auto load = [&](const superroc::cli::BenchOptions& options,
                          std::uint32_t max_context, std::string*) {
      Expect(options.model_path == name, "the loader gets the options");
      context = max_context;
      return std::static_pointer_cast<superroc::server::TextGenerationBackend>(
          model);
    };
    Expect(superroc::cli::RunBench(args, load) == 0, architecture);
    Expect(!model->seen.empty(), "the rows ran on the loaded model");
    std::size_t longest = 0;
    for (const auto& request : model->seen)
      longest = std::max(longest, request.prompt.size() + request.max_tokens);
    Expect(longest == 5101 && context >= longest,
           "the context holds the deepest prompt and its first token");

    const auto refuse = [](const superroc::cli::BenchOptions&, std::uint32_t,
                           std::string* error) {
      *error = "no such drafter";
      return std::shared_ptr<superroc::server::TextGenerationBackend>{};
    };
    Expect(superroc::cli::RunBench(args, refuse) == 1,
           "a model that does not load ends the command");
    Expect(superroc::cli::RunBench(args) == 1,
           "a program without a loader says so");
    std::filesystem::remove(path);
  }
}
#endif

}  // namespace

int main() {
  TestDefaultOptions();
  TestDs4SamplingOptions();
  TestFlashMtpSamplingOptions();
  TestDepthOptions();
  TestInvalidDepth();
  TestInvalidWorkload();
  TestQwenRequiredContext();
  TestServedRunLines();
  TestServedFamilies();
  TestServedRows();
  TestServedDepth();
  TestServedDrafts();
  TestDraftTokensGiven();
#if defined(ENGINE_ENABLE_HIP)
  TestRunBenchLoadsServedFamilies();
#endif
  std::cout << "All benchmark CLI tests passed.\n";
  return 0;
}
