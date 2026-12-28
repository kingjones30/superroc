// Picture split probe: how far does a prompt that is read in two passes come
// out from the same prompt read in one, with a picture in it and without?
//
//   picture_split_probe --model FIRST.gguf [--mtp-model MTP.gguf]
//       --mmproj PICTURES.gguf [--context N] [--steps N] [--grid N]
//       [--rows] [--wrong] CASES
//
// CASES holds one case per line, its fields apart by tabs:
//   NAME  PICTURE[,PICTURE...] or -  TURN[ || TURN...]  [ANSWER]
// The pictures belong to the first turn; turns are the user's and the
// assistant's in turn, the last one the user's. ANSWER is the text both arms
// are led through, \n in it a new line; without one it is the greedy answer of
// the one-pass arm.
//
// Each case with pictures also runs as text of the same length: the picture's
// tokens replaced by words, every other token and every cut the same. That is
// the scale for the picture's distances. --grid N cuts at every multiple of N
// that leaves 16 rows on both sides, otherwise the cuts lie before, inside and
// behind the picture. --rows adds an arm that reads the prompt row by row.
// --wrong adds what a fault looks like: behind a cut in the middle of the
// picture, the second pass counts the picture's rows and columns the wrong way
// round, or takes the first picture to be one column wider.
// A diagnostic: it reports and exits 0.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "tests/testing/or_inf.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace vision = superroc::models::qwen::vision;
namespace tokenization = superroc::tokenization;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::string> Split(const std::string& text,
                               std::string_view separator) {
  std::vector<std::string> parts;
  std::size_t begin = 0;
  for (;;) {
    const auto end = text.find(separator, begin);
    parts.push_back(text.substr(begin, end - begin));
    if (end == std::string::npos)
      return parts;
    begin = end + separator.size();
  }
}

/// One arm: the logits in front of every token of the answer.
struct Trail {
  std::vector<std::vector<float>> logits;
};

struct Distance {
  double first_kl{0}, mean_kl{0}, max_kl{0};
  double max_logit{0};       ///< largest difference of any logit
  double max_seen_logit{0};  ///< the same among tokens with 1e-4 or more
  std::size_t same_top{0}, steps{0};
  double loss_change{0};  ///< mean loss of the answer: two passes minus one
  bool same_bits{true};
};

std::vector<double> LogProbabilities(std::span<const float> logits) {
  const double top = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (const float value : logits)
    sum += std::exp(value - top);
  std::vector<double> out(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i)
    out[i] = logits[i] - top - std::log(sum);
  return out;
}

Distance Compare(const Trail& one, const Trail& two,
                 std::span<const std::int32_t> answer) {
  Distance d;
  d.steps = answer.size();
  for (std::size_t step = 0; step < answer.size(); ++step) {
    const auto& a = one.logits[step];
    const auto& b = two.logits[step];
    const auto p = LogProbabilities(a), q = LogProbabilities(b);
    double kl = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      Require(std::isfinite(a[i]) && std::isfinite(b[i]),
              "a logit is not finite");
      const double apart = std::abs(static_cast<double>(a[i]) - b[i]);
      d.same_bits = d.same_bits && a[i] == b[i];
      d.max_logit = std::max(d.max_logit, apart);
      if (std::max(p[i], q[i]) > std::log(1e-4))
        d.max_seen_logit = std::max(d.max_seen_logit, apart);
      kl += std::exp(p[i]) * (p[i] - q[i]);
    }
    if (step == 0)
      d.first_kl = kl;
    d.mean_kl += kl / static_cast<double>(answer.size());
    d.max_kl = std::max(d.max_kl, superroc::test::OrInf(kl));
    d.same_top += std::max_element(a.begin(), a.end()) - a.begin() ==
                  std::max_element(b.begin(), b.end()) - b.begin();
    d.loss_change += (p[answer[step]] - q[answer[step]]) /
                     static_cast<double>(answer.size());
  }
  return d;
}

double Loss(const Trail& trail, std::span<const std::int32_t> answer) {
  double loss = 0;
  for (std::size_t step = 0; step < answer.size(); ++step)
    loss -= LogProbabilities(trail.logits[step])[answer[step]];
  return loss / static_cast<double>(answer.size());
}

class Runner {
public:
  Runner(std::shared_ptr<qfn::Model> model, std::uint32_t context)
      : model_(std::move(model)) {
    session_ = model_->CreateSession(
        superroc::core::SessionMode::kAutoregressive, context, &error_);
    Require(session_ != nullptr, error_);
  }

  /// Reads `tokens` in passes that end at `cuts` and at the end (`rows`: one
  /// row at a time), then leads the session through `answer`; an empty one is
  /// filled with the greedy answer of `steps` tokens at most.
  Trail Run(const std::shared_ptr<const vision::Prompt>& picture,
            std::span<const std::int32_t> tokens,
            std::span<const std::uint32_t> cuts, bool rows,
            std::vector<std::int32_t>* answer, std::size_t steps,
            const std::shared_ptr<const vision::Prompt>& behind = {}) {
    session_->Reset();
    session_->ConfigureVision(nullptr);
    if (picture)
      session_->ConfigureVision(picture);
    if (rows) {
      Require(session_->Sync(tokens.first(1), &error_), error_);
      for (std::size_t i = 1; i < tokens.size(); ++i)
        Require(session_->Evaluate(tokens[i], &error_), error_);
    } else {
      for (const auto cut : cuts)
        Require(session_->Sync(tokens.first(cut), &error_), error_);
      if (behind)
        session_->ConfigureVision(behind);
      Require(session_->Sync(tokens, &error_), error_);
    }
    Trail trail;
    const bool greedy = answer->empty();
    for (std::size_t step = 0; greedy ? step < steps : step < answer->size();
         ++step) {
      const auto logits = session_->Logits();
      trail.logits.emplace_back(logits.begin(), logits.end());
      if (greedy) {
        const auto token = static_cast<std::int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        answer->push_back(token);
        if (model_->IsStopToken(token))
          break;
      }
      if (step + 1 < (greedy ? steps : answer->size()))
        Require(session_->Evaluate((*answer)[step], &error_), error_);
    }
    return trail;
  }

private:
  std::shared_ptr<qfn::Model> model_;
  std::unique_ptr<qfn::Session> session_;
  std::string error_;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_path, draft, pictures, cases;
    std::uint32_t context = 4096, grid = 0;
    std::size_t steps = 24;
    bool rows = false, wrong = false;
    for (int i = 1; i < argc; ++i) {
      const std::string_view name(argv[i]);
      const auto value = [&] {
        Require(i + 1 < argc, "a value is missing behind " + std::string(name));
        return std::string(argv[++i]);
      };
      if (name == "--model")
        model_path = value();
      else if (name == "--mtp-model")
        draft = value();
      else if (name == "--mmproj")
        pictures = value();
      else if (name == "--context")
        context = static_cast<std::uint32_t>(std::stoul(value()));
      else if (name == "--steps")
        steps = std::stoul(value());
      else if (name == "--grid")
        grid = static_cast<std::uint32_t>(std::stoul(value()));
      else if (name == "--rows")
        rows = true;
      else if (name == "--wrong")
        wrong = true;
      else
        cases = name;
    }
    Require(!model_path.empty() && !cases.empty(),
            "usage: picture_split_probe --model FIRST.gguf [--mtp-model "
            "MTP.gguf] --mmproj PICTURES.gguf [--context N] [--steps N] "
            "[--grid N] [--rows] CASES");
    std::string error;
    auto model = qfn::Model::Load(model_path,
                                  {.max_context = context,
                                   .mtp_model_path = draft,
                                   .vision_model_path = pictures},
                                  &error);
    Require(model != nullptr, error);
    Require(model->VisionEncoder() != nullptr, "no picture file");
    Runner runner(model, context);
    // Words for the picture's place in the text arm.
    const auto filler = model->Tokenize(
        " The harbor office opens at seven and the first ferry leaves twenty "
        "minutes later with mail, bread and a crate of tools for the island. "
        "On windy days the captain waits for a call from the lighthouse before "
        "he unties the ropes, and nobody complains, because everyone remembers "
        "the winter of the broken pier. A new clerk writes the names of the "
        "passengers into a blue book: two teachers, a plumber, the doctor's "
        "son and a woman with three yellow suitcases who asked twice whether "
        "the hotel was open.");

    std::ifstream in(cases);
    Require(in.good(), "cannot read " + cases);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line.front() == '#')
        continue;
      const auto fields = Split(line, "\t");
      Require(fields.size() >= 3, "a case needs a name, pictures and turns");
      std::vector<tokenization::ChatMessage> messages;
      for (const auto& turn : Split(fields[2], " || "))
        messages.emplace_back(messages.size() % 2 == 0
                                  ? tokenization::ChatRole::kUser
                                  : tokenization::ChatRole::kAssistant,
                              turn);
      if (fields[1] != "-") {
        for (const auto& path : Split(fields[1], ","))
          messages.front().images.push_back(
              {0, std::make_shared<const std::vector<std::uint8_t>>(
                      superroc::core::ReadImageFile(path))});
      }
      tokenization::ChatTemplateOptions options;
      options.enable_thinking = false;
      const auto prompt = std::make_shared<const vision::Prompt>(
          vision::Prepare(model->tokenizer(), messages, {}, options,
                          model->VisionEncoder()->identity(), context));
      const std::vector<std::int32_t> tokens(prompt->tokens.begin(),
                                             prompt->tokens.end());
      const auto size = static_cast<std::uint32_t>(tokens.size());
      const bool with_picture = !prompt->rope.images.empty();
      std::uint32_t begin = size / 3, end = size * 2 / 3;
      if (with_picture) {
        begin = prompt->rope.images.front().offset;
        end = prompt->rope.PrefixLength();
      }
      std::vector<std::uint32_t> cuts;
      if (grid != 0) {
        for (std::uint32_t cut = grid; cut + 16 <= size; cut += grid) {
          if (cut >= 16)
            cuts.push_back(cut);
        }
      } else {
        const auto middle = (begin + end) / 2;
        cuts = {begin / 2, begin,   begin + 1,        middle,   end - 1,
                end,       end + 1, (end + size) / 2, size - 8, size - 1};
        if (end - begin > 400) {
          cuts.push_back(begin + 130);
          cuts.push_back(end - 130);
        }
        std::ranges::sort(cuts);
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        std::erase_if(cuts, [&](auto cut) { return cut == 0 || cut >= size; });
      }
      for (const bool as_text : {false, true}) {
        if (as_text && !with_picture)
          break;
        auto read = tokens;
        if (as_text) {
          std::size_t word = 0;
          for (std::uint32_t i = 0; i < size; ++i) {
            if (prompt->rope.images.front().offset <= i &&
                read[i] == static_cast<std::int32_t>(vision::kImageToken))
              read[i] = filler[word++ % filler.size()];
          }
        }
        const auto picture = as_text || !with_picture ? nullptr : prompt;
        std::vector<std::int32_t> answer;
        if (!as_text && fields.size() > 3 && !fields[3].empty()) {
          std::string text = fields[3];
          for (auto at = text.find("\\n"); at != std::string::npos;
               at = text.find("\\n"))
            text.replace(at, 2, "\n");
          answer = model->Tokenize(text);
        }
        const auto one = runner.Run(picture, read, {}, false, &answer, steps);
        const auto again = runner.Run(picture, read, {}, false, &answer, steps);
        const auto control = Compare(one, again, answer);
        std::string shown = model->Decode(answer);
        std::ranges::replace(shown, '\n', '/');
        // The engine's own messages leave the stream with two fixed digits.
        std::cout << std::defaultfloat << std::setprecision(4);
        std::cout << "CASE " << fields[0] << (as_text ? " AS-TEXT" : "")
                  << " tokens=" << size << " picture=" << begin << ".." << end
                  << (with_picture && !as_text ? "" : " (none)")
                  << " answer_tokens=" << answer.size()
                  << " loss=" << Loss(one, answer)
                  << " repeat_same_bits=" << control.same_bits << " | "
                  << shown.substr(0, 160) << '\n';
        const auto report = [&](const std::string& name, const Trail& two) {
          const auto d = Compare(one, two, answer);
          std::cout << std::defaultfloat << std::setprecision(4);
          std::cout << "  " << fields[0] << (as_text ? " T " : " P ") << name
                    << " bits=" << (d.same_bits ? "same" : "other")
                    << " kl_first=" << d.first_kl << " kl_mean=" << d.mean_kl
                    << " kl_max=" << d.max_kl << " logit_max=" << d.max_logit
                    << " logit_seen=" << d.max_seen_logit
                    << " top=" << d.same_top << '/' << d.steps
                    << " loss_change=" << d.loss_change << std::endl;
        };
        for (const auto cut : cuts) {
          const std::uint32_t at[] = {cut};
          report(
              "cut=" + std::to_string(cut) + "+" + std::to_string(size - cut),
              runner.Run(picture, read, at, false, &answer, steps));
        }
        if (wrong && picture) {
          const std::uint32_t at[] = {(begin + end) / 2};
          auto turned = std::make_shared<vision::Prompt>(*prompt);
          for (auto& grid : turned->rope.images)
            std::swap(grid.width, grid.height);
          report("WRONG-turned cut=" + std::to_string(at[0]),
                 runner.Run(picture, read, at, false, &answer, steps, turned));
          // One column more moves everything behind the picture; with a second
          // picture behind it that is no valid layout.
          if (prompt->rope.images.size() == 1) {
            auto shifted = std::make_shared<vision::Prompt>(*prompt);
            shifted->rope.images.front().width += 1;
            report(
                "WRONG-wider cut=" + std::to_string(at[0]),
                runner.Run(picture, read, at, false, &answer, steps, shifted));
          }
        }
        if (rows)
          report("rows", runner.Run(picture, read, {}, true, &answer, steps));
      }
    }
    std::cout << "PICTURE-SPLIT-DONE\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
