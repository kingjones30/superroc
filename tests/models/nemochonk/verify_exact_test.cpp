// A check pass gives the logits that plain steps give, bit for bit, and the
// session goes on from it as from plain steps.
//
// The test takes a prompt and a greedy continuation in plain steps. Then it
// feeds the same tokens in passes of two, three and four rows, keeps all of
// them or only the first ones, and compares every logit of every row.
//
// It also prints checksums of what must not depend on a family switch that is
// listed as exact: a long prompt's logits and hidden row, the session image
// behind it, and the plain steps. Run it once with SUPERROC_NEMO_* switches
// and once without, and compare the CHECKSUM lines.
//
// Usage: nemochonk_verify_exact_test [model.gguf]  (skips 77 without one)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk/engine.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::models::nemochonk::ForwardOutput;
using superroc::models::nemochonk::Model;
using superroc::models::nemochonk::Session;
using superroc::models::nemochonk::VerifyOutput;

constexpr std::uint32_t kPrompt = 700;
constexpr std::uint32_t kLongPrompt = 4400;
constexpr std::uint32_t kSteps = 72;

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
  g_failures += ok ? 0 : 1;
}

std::uint64_t Checksum(const void* data, std::size_t bytes,
                       std::uint64_t sum = 1469598103934665603ULL) {
  const auto* p = static_cast<const unsigned char*>(data);
  std::size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    std::uint64_t word = 0;
    std::memcpy(&word, p + i, 8);
    sum = (sum ^ word) * 1099511628211ULL;
    sum ^= sum >> 29;
  }
  for (; i < bytes; ++i)
    sum = (sum ^ p[i]) * 1099511628211ULL;
  return sum;
}

std::uint64_t Checksum(const std::vector<float>& v, std::uint64_t sum) {
  return Checksum(v.data(), v.size() * sizeof(float), sum);
}

std::uint32_t Argmax(std::span<const float> logits) {
  return static_cast<std::uint32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

/// A text that is not one repeated pattern, without a tokenizer.
std::vector<std::uint32_t> Tokens(std::uint32_t count) {
  std::vector<std::uint32_t> out(count);
  std::uint32_t x = 12345;
  for (std::uint32_t i = 0; i < count; ++i) {
    x = x * 1664525U + 1013904223U;
    out[i] = i % 5 == 4 && i > 50 ? out[i - 50] : 1000 + (x >> 8) % 40000;
  }
  return out;
}

/// The plain steps: tokens[i] is fed at step i and gave logits[i].
struct Plain {
  std::vector<std::uint32_t> tokens;
  std::vector<std::vector<float>> logits;
  std::vector<std::vector<float>> hidden;
};

bool Run(Model& model, std::string* error) {
  using Clock = std::chrono::steady_clock;
  const auto since = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
  };
  const auto prompt = Tokens(kPrompt);
  auto a = model.CreateSession(kLongPrompt + 200, error);
  auto b = model.CreateSession(kPrompt + 200, error);
  if (a == nullptr || b == nullptr)
    return false;

  // A long prompt, the state behind it and a few steps from there.
  {
    const auto text = Tokens(kLongPrompt);
    ForwardOutput out;
    if (!a->Forward(text, &out, false, error))
      return false;
    std::printf("CHECKSUM long prompt logits %016llx hidden %016llx\n",
                static_cast<unsigned long long>(Checksum(out.logits, 1)),
                static_cast<unsigned long long>(Checksum(out.hidden, 1)));
    std::vector<std::uint8_t> image(model.SessionBytes(*a));
    model.SaveSession(*a, image);
    std::printf(
        "CHECKSUM long prompt session image %zu bytes %016llx\n", image.size(),
        static_cast<unsigned long long>(Checksum(image.data(), image.size())));
    std::uint64_t sum = 1;
    std::uint32_t next = Argmax(out.logits);
    for (int i = 0; i < 16; ++i) {
      if (!a->Forward({&next, 1}, &out, false, error))
        return false;
      sum = Checksum(out.logits, sum);
      next = Argmax(out.logits);
    }
    std::printf("CHECKSUM 16 steps behind it %016llx\n",
                static_cast<unsigned long long>(sum));
    a->Reset();
  }

  Plain plain;
  {
    ForwardOutput out;
    if (!a->Forward(prompt, &out, false, error))
      return false;
    std::uint64_t sum = Checksum(out.logits, 1);
    std::uint32_t next = Argmax(out.logits);
    double ms = 0.0;
    for (std::uint32_t i = 0; i < kSteps; ++i) {
      const auto start = Clock::now();
      if (!a->Forward({&next, 1}, &out, false, error))
        return false;
      ms += since(start);
      plain.tokens.push_back(next);
      plain.logits.push_back(out.logits);
      plain.hidden.push_back(out.hidden);
      sum = Checksum(out.logits, sum);
      next = Argmax(out.logits);
    }
    std::printf("CHECKSUM %u plain steps %016llx (%.2f ms each)\n", kSteps,
                static_cast<unsigned long long>(sum), ms / kSteps);
  }

  const std::size_t vocab = plain.logits[0].size();
  const std::size_t width = plain.hidden[0].size();
  for (std::uint32_t rows = 2; rows <= 4; ++rows) {
    for (const bool with_logits : {true, false}) {
      ForwardOutput out;
      b->Reset();
      if (!b->Forward(prompt, &out, false, error))
        return false;
      std::size_t checked = 0;
      std::size_t wrong = 0;
      double worst = 0.0;
      double ms = 0.0;
      int passes = 0;
      std::uint64_t sum = 1;
      for (std::uint32_t at = 0; at + rows <= kSteps;) {
        VerifyOutput pass;
        const auto start = Clock::now();
        if (!b->Verify(std::span(plain.tokens).subspan(at, rows), &pass, error,
                       with_logits))
          return false;
        ms += since(start);
        for (std::uint32_t r = 0; r < rows; ++r) {
          const auto& want = plain.logits[at + r];
          if (with_logits) {
            const float* got = pass.logits.data() + r * vocab;
            sum = Checksum(got, vocab * sizeof(float), sum);
            if (std::memcmp(got, want.data(), vocab * sizeof(float)) != 0) {
              ++wrong;
              for (std::size_t i = 0; i < vocab; ++i)
                worst = std::max(worst,
                                 superroc::test::OrInf(std::fabs(
                                     static_cast<double>(got[i]) - want[i])));
            }
          } else if (pass.argmax.size() != rows ||
                     pass.argmax[r] != Argmax(want)) {
            ++wrong;
          }
          if (std::memcmp(pass.rows.data() + r * width,
                          plain.hidden[at + r].data(),
                          width * sizeof(float)) != 0)
            ++wrong;
          ++checked;
        }
        // All rows, then all but one, ... then only the first.
        const std::uint32_t kept = rows - 1 - passes % rows;
        if (!b->CommitVerify(kept, error, false, !with_logits))
          return false;
        at += kept + 1;
        ++passes;
      }
      // A plain step from here has to continue the same text.
      const std::uint32_t at =
          static_cast<std::uint32_t>(b->Position()) - kPrompt;
      if (at < kSteps) {
        if (!b->Forward(std::span(plain.tokens).subspan(at, 1), &out, false,
                        error))
          return false;
        ++checked;
        if (std::memcmp(out.logits.data(), plain.logits[at].data(),
                        vocab * sizeof(float)) != 0)
          ++wrong;
      }
      char line[200];
      std::snprintf(line, sizeof(line),
                    "%u rows%s: %zu rows checked, %zu wrong, largest "
                    "difference %.3g, %.2f ms a pass",
                    rows, with_logits ? "" : ", tokens only", checked, wrong,
                    worst, ms / passes);
      Check(wrong == 0, line);
      if (with_logits)
        std::printf("CHECKSUM %u rows %016llx\n", rows,
                    static_cast<unsigned long long>(sum));
    }
  }
  // A pass with the shortlist head lowers scores far below the best one. The
  // head row gives the plain step's row back. Without the 4-bit copy of the
  // head (SUPERROC_NEMO_MTP_SCREEN=band) no score is lowered.
  {
    ForwardOutput out;
    b->Reset();
    if (!b->Forward(prompt, &out, false, error))
      return false;
    std::size_t lowered = 0;
    std::size_t wrong = 0;
    std::size_t checked = 0;
    double ms = 0.0;
    std::vector<float> full;
    for (std::uint32_t at = 0; at + 3 <= 30; at += 3) {
      VerifyOutput pass;
      if (!b->Verify(std::span(plain.tokens).subspan(at, 3), &pass, error, true,
                     false, 10.0F) ||
          !b->CommitVerify(2, error))
        return false;
      for (std::uint32_t r = 0; r < 3; ++r) {
        const auto& want = plain.logits[at + r];
        lowered += std::memcmp(pass.logits.data() + r * vocab, want.data(),
                               vocab * sizeof(float)) != 0;
        const auto start = Clock::now();
        if (!b->HeadRow(std::span(pass.rows).subspan(r * width, width), &full,
                        error))
          return false;
        ms += since(start);
        wrong += full != want;
        ++checked;
      }
    }
    char line[160];
    std::snprintf(line, sizeof(line),
                  "full row behind the shortlist head: %zu rows checked, %zu "
                  "of them lowered, %zu wrong, %.2f ms a row",
                  checked, lowered, wrong, ms / checked);
    Check(wrong == 0, line);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path =
      argc > 1 ? argv[1] : std::getenv("SUPERROC_NEMOCHONK_MODEL");
  if (path == nullptr || *path == '\0') {
    std::printf("skip: no model path\n");
    return 77;
  }
  std::string error;
  const auto model = Model::Load(path, {}, &error);
  if (model == nullptr || !Run(*model, &error)) {
    std::fprintf(stderr, "FAIL: %s\n", error.c_str());
    return 1;
  }
  return g_failures == 0 ? 0 : 1;
}
