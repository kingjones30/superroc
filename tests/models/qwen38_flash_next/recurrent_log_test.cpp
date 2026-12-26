// The recurrent state behind a log of rows (superroc::hip::RecurrentRows)
// with a real model: a text goes through single steps and through check
// passes of changing width whose last rows are dropped again. Each kept row
// must have the bits of its single step, and the rows must be those of an
// executor without the log up to rounding.
//
// recurrent_log_test --model FIRST.gguf --mtp-model MTP.gguf TEXT
//                    [PROMPT] [STEPS]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

namespace q = superroc::models::qwen38_flash_next;
using Mode = q::rocm::Executor::ForwardMode;
using Rows = std::vector<std::vector<float>>;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Text {
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> steps;
};

std::unique_ptr<q::rocm::Session> Start(const q::rocm::Executor& executor,
                                        const Text& text,
                                        superroc::core::SessionMode mode,
                                        std::size_t stepped = 0) {
  std::string error;
  auto session = executor.CreateSession(
      mode,
      static_cast<std::uint32_t>(text.prompt.size() + text.steps.size() + 64),
      &error);
  Require(session != nullptr, error);
  Require(executor.EnsureRollback(*session, 7, &error), error);
  std::vector<float> last(executor.config().vocab_size);
  const std::span<const std::int32_t> prompt = text.prompt;
  Require(executor.Forward(*session, prompt.first(prompt.size() - stepped), 1,
                           last.data(), Mode::kPrefill, &error),
          error);
  for (const auto& token : prompt.last(stepped)) {
    Require(executor.Forward(*session, {&token, 1}, 1, last.data(),
                             Mode::kDecode, &error),
            error);
  }
  return session;
}

Rows Single(const q::rocm::Executor& executor, const Text& text,
            std::size_t vocabulary, std::size_t stepped = 0) {
  auto session = Start(executor, text,
                       superroc::core::SessionMode::kAutoregressive, stepped);
  std::string error;
  Rows rows;
  for (const auto token : text.steps) {
    Require(executor.Forward(*session, {&token, 1}, 1,
                             rows.emplace_back(vocabulary).data(),
                             Mode::kDecode, &error),
            error);
  }
  return rows;
}

/// Median milliseconds of a pass of `width` rows, all of them kept.
double Pace(const q::rocm::Executor& executor, const Text& text,
            std::size_t width) {
  auto session =
      Start(executor, text, superroc::core::SessionMode::kSpeculative);
  std::string error;
  std::vector<double> times;
  const std::span<const std::int32_t> steps = text.steps;
  for (std::size_t at = 0;
       at + width <= std::min<std::size_t>(steps.size(), 160 * width);
       at += width) {
    const auto start = std::chrono::steady_clock::now();
    Require(
        executor.Forward(*session, steps.subspan(at, width),
                         static_cast<std::uint32_t>(width), nullptr,
                         width == 1 ? Mode::kDecode : Mode::kVerify, &error),
        error);
    times.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count());
    if (width > 1) {
      Require(executor.Rollback(*session, static_cast<std::uint32_t>(width),
                                &error),
              error);
    }
  }
  std::ranges::nth_element(times, times.begin() + times.size() / 2);
  return times[times.size() / 2];
}

Rows Checked(const q::rocm::Executor& executor, const Text& text,
             std::size_t vocabulary) {
  auto session =
      Start(executor, text, superroc::core::SessionMode::kSpeculative);
  std::string error;
  std::mt19937 random(7);
  Rows rows;
  std::vector<float> logits;
  while (rows.size() < text.steps.size()) {
    const std::size_t left = text.steps.size() - rows.size();
    const std::size_t width = 1 + random() % 8;
    const std::size_t keep = std::min({1 + random() % width, width, left});
    std::vector<std::int32_t> tokens;
    for (std::size_t i = 0; i < width; ++i)
      tokens.push_back(i < keep ? text.steps[rows.size() + i]
                                : static_cast<std::int32_t>(random() % 50000));
    logits.resize(width * vocabulary);
    Require(
        executor.Forward(*session, tokens, static_cast<std::uint32_t>(width),
                         logits.data(),
                         width == 1 ? Mode::kDecode : Mode::kVerify, &error),
        error);
    if (width > 1) {
      Require(
          executor.Rollback(*session, static_cast<std::uint32_t>(keep), &error),
          error);
    }
    for (std::size_t i = 0; i < keep; ++i)
      rows.emplace_back(logits.begin() + i * vocabulary,
                        logits.begin() + (i + 1) * vocabulary);
  }
  return rows;
}

struct Difference {
  std::size_t equal{0};  ///< rows with the same bits
  std::size_t top{0};    ///< rows with the same best token
  double kl{0};          ///< mean
  double worst{0};
};

Difference Compare(const Rows& a, const Rows& b) {
  Difference result;
  for (std::size_t r = 0; r < a.size(); ++r) {
    const auto& x = a[r];
    const auto& y = b[r];
    result.equal +=
        std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    const auto best = [](const std::vector<float>& v) {
      return std::ranges::max_element(v) - v.begin();
    };
    result.top += best(x) == best(y);
    const double top_x = x[best(x)], top_y = y[best(y)];
    double sum_x = 0, sum_y = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      sum_x += std::exp(x[i] - top_x);
      sum_y += std::exp(y[i] - top_y);
    }
    const double shift = std::log(sum_y / sum_x) + top_y - top_x;
    double kl = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
      kl += std::exp(x[i] - top_x) / sum_x * (x[i] - y[i] + shift);
    result.kl += superroc::test::OrInf(kl) / static_cast<double>(a.size());
    result.worst = std::max(result.worst, superroc::test::OrInf(kl));
  }
  return result;
}

/// Mean surprise at the text itself.
double Loss(const Rows& rows, const Text& text) {
  double loss = 0;
  for (std::size_t r = 0; r + 1 < rows.size(); ++r) {
    const auto& x = rows[r];
    const double top = *std::ranges::max_element(x);
    double sum = 0;
    for (const float value : x)
      sum += std::exp(value - top);
    loss += std::log(sum) - (x[text.steps[r + 1]] - top);
  }
  return loss / static_cast<double>(rows.size() - 1);
}

void Print(const char* name, const Difference& d, std::size_t rows) {
  std::printf(
      "%s: %zu of %zu rows the same bits, %zu the same token, "
      "mean KL %.2e, worst %.2e\n",
      name, d.equal, rows, d.top, d.kl, d.worst);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::fprintf(stderr,
                 "Usage: recurrent_log_test --model FIRST.gguf "
                 "--mtp-model MTP.gguf TEXT [PROMPT] [STEPS]\n");
    return 77;
  }
  try {
    std::string error;
    auto reader = superroc::core::GgufReader::OpenFile(argv[2], &error);
    Require(reader != nullptr, error);
    auto weights = q::ModelWeights::Bind(*reader, &error);
    Require(weights.has_value(), error);
    const auto& c = weights->config;
    auto tokenizer =
        superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
    Require(bool(tokenizer), error);
    auto drafter = superroc::core::GgufReader::OpenFile(argv[4], &error);
    Require(drafter != nullptr, error);
    auto mtp = q::MtpWeights::Bind(*drafter, c, &error);
    Require(mtp.has_value(), error);
    std::unique_ptr<q::NgramTable> ngram;
    if (c.ple_layer >= 0) {
      const auto& t = weights->ple_table;
      ngram = q::NgramTable::Open(
          reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
          t.rows, c.ple_head_dim, t.type, &error);
      Require(ngram != nullptr, error);
    }
    auto device = q::rocm::DeviceModel::Upload(*weights, *reader, &*mtp,
                                               drafter.get(), &error);
    Require(device != nullptr, error);

    std::ifstream in(argv[5], std::ios::binary);
    const std::string file((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    const auto ids = tokenizer->Encode(file);
    const std::size_t prompt =
        argc > 6 ? std::strtoul(argv[6], nullptr, 10) : 700;
    const std::size_t steps =
        argc > 7 ? std::strtoul(argv[7], nullptr, 10) : 240;
    Require(ids.size() >= prompt + steps, "the text is too short");
    const Text text{{ids.begin(), ids.begin() + prompt},
                    {ids.begin() + prompt, ids.begin() + prompt + steps}};

    // More rows in a check than the log takes: the second one has no log.
    Rows single[2];
    Rows checked[2];
    double pace[2][3];
    std::size_t bytes[2];
    Rows other;  // what rounding alone does: the prompt's end in single steps
    for (int plain = 0; plain < 2; ++plain) {
      const auto executor =
          q::rocm::Executor::Create(*device, ngram.get(),
                                    {.max_batch = 2048,
                                     .max_logit_rows = 9,
                                     .max_speculative = plain != 0 ? 9U : 8U},
                                    &error);
      Require(executor != nullptr, error);
      bytes[plain] = executor->SessionBytes(
          superroc::core::SessionMode::kSpeculative, 4096, 7);
      single[plain] = Single(*executor, text, c.vocab_size);
      checked[plain] = Checked(*executor, text, c.vocab_size);
      for (int i = 0; i < 3; ++i)
        pace[plain][i] = Pace(*executor, text, std::size_t{1} << i);
      if (plain != 0)
        other = Single(*executor, text, c.vocab_size, 8);
    }
    const auto same = Compare(single[0], checked[0]);
    Print("with the log, single steps and checks", same, steps);
    Print("without it, single steps and checks", Compare(single[1], checked[1]),
          steps);
    const auto apart = Compare(single[1], single[0]);
    Print("single steps without and with the log", apart, steps);
    Print("checks without and with the log", Compare(checked[1], checked[0]),
          steps);
    Print("without it, the prompt's last 8 tokens in single steps",
          Compare(single[1], other), steps);
    std::printf(
        "loss on the text: %.4f with the log, %.4f without, %.4f with "
        "the prompt's end in single steps\n",
        Loss(single[0], text), Loss(single[1], text), Loss(other, text));
    for (int i = 0; i < 3; ++i) {
      std::printf(
          "%d rows: %.3f ms a pass with the log, %.3f without "
          "(%+.1f%% passes a second)\n",
          1 << i, pace[0][i], pace[1][i], 100 * (pace[1][i] / pace[0][i] - 1));
    }
    std::printf(
        "a drafting session of 4096 tokens: %.1f MB with the log, "
        "%.1f without\n",
        static_cast<double>(bytes[0]) / 1e6,
        static_cast<double>(bytes[1]) / 1e6);
    const bool good = same.equal == steps;
    std::printf("recurrent log: %s\n", good ? "PASS" : "FAIL");
    return good ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
}
