// MEASURE-ONLY (never part of a patch): what a NemoChonk setting costs in a
// reply. The prompt goes through the prompt pass in the server's chunks, the
// text after it through check passes of two and three rows in turn, fed with
// the true tokens as if they were drafts; everything inside an assistant turn.
// The switches come from the environment, MARGIN is SUPERROC_NEMO_SHORT_HEAD (0
// = off). usage: nemochonk_check_ppl MODEL PROMPT SCORED FIRST_WINDOW WINDOWS
// CHUNK:MARGIN:EACH_FILE[,...] REF write|read TEXT...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tools/ppl_ref.hpp"

using namespace superroc;
using models::nemochonk::ForwardOutput;
using models::nemochonk::Model;
using models::nemochonk::VerifyOutput;
using tools::PplRef;

int main(int argc, char** argv) {
  if (argc < 10)
    return 2;
  const std::size_t prompt = std::stoul(argv[2]), scored = std::stoul(argv[3]),
                    first = std::stoul(argv[4]), windows = std::stoul(argv[5]);
  std::string error;
  auto reader = core::GgufReader::OpenFile(argv[1], &error);
  if (reader == nullptr) {
    std::cerr << error << "\n";
    return 1;
  }
  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  auto model = Model::Load(argv[1], {}, &error);
  if (tokenizer == nullptr || model == nullptr) {
    std::cerr << error << "\n";
    return 1;
  }
  auto session = model->CreateSession(
      static_cast<std::uint32_t>(prompt + scored + 8), &error);
  if (session == nullptr) {
    std::cerr << error << "\n";
    return 1;
  }
  tokenization::NemoChonkChatOptions chat;
  chat.chat.add_generation_prompt = true;
  chat.chat.reasoning_effort = tokenization::QwenReasoningEffort::kLow;
  const std::vector<tokenization::ChatMessage> ask{
      {tokenization::ChatRole::kUser, "Write a long, detailed text."}};
  auto frame = tokenization::NemoChonkRenderAndTokenize(*tokenizer, ask, {},
                                                        chat, &error);
  if (!frame) {
    std::cerr << error << "\n";
    return 1;
  }
  for (const auto id : tokenization::NemoChonkEmptyThinkPrefill())
    frame->push_back(id);
  std::stringstream arms(argv[6]);
  for (std::string arm; std::getline(arms, arm, ',');) {
    const auto c1 = arm.find(':'), c2 = arm.find(':', c1 + 1);
    const std::size_t chunk = std::stoul(arm);
    const float margin = std::stof(arm.substr(c1 + 1));
    std::FILE* each = std::fopen(arm.c_str() + c2 + 1, "wb");
    std::cout << "ARM chunk " << chunk << " margin " << margin << std::endl;
    PplRef ref;
    ref.writing = std::string(argv[8]) == "write";
    ref.f = std::fopen(argv[7], ref.writing ? "wb" : "rb");
    if (ref.f == nullptr || each == nullptr) {
      std::cerr << "no reference file\n";
      return 1;
    }
    const std::size_t body = prompt + scored - frame->size();
    for (int a = 9; a < argc; ++a) {
      std::ifstream in(argv[a]);
      const std::string text((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
      const auto ids = tokenizer->Encode(text);
      double nll = 0.0, pass_ms = 0.0, prompt_ms = 0.0;
      std::size_t n = 0, passes = 0, bad = 0, done = 0;
      for (std::size_t w = first; w < first + windows; ++w) {
        if ((w + 1) * body > ids.size()) {
          std::cout << "text ends at window " << w << "\n";
          break;
        }
        std::vector<std::uint32_t> row(frame->begin(), frame->end());
        for (std::size_t i = 0; i < body; ++i)
          row.push_back(static_cast<std::uint32_t>(ids[w * body + i]));
        session->Reset();
        ForwardOutput out;
        auto t = std::chrono::steady_clock::now();
        for (std::size_t at = 0; at < prompt; at += chunk)
          if (!session->Forward(
                  std::span(row).subspan(at, std::min(chunk, prompt - at)),
                  &out, false, &error)) {
            std::cerr << error << "\n";
            return 1;
          }
        prompt_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t)
                         .count();
        const std::size_t vocab = out.logits.size();
        // Row r of `logits` predicts row[at + r].
        // Scored on the CPU while the next pass runs: the tokens are known.
        struct Each {
          float loss;
          std::uint32_t best;
          float best_logp;
          std::uint32_t truth;
        };
        struct Result {
          double loss;
          PplRef::Record record;
          PplRef::Shift shift;
          Each each;
        };
        std::vector<std::future<Result>> jobs;
        const auto drain = [&] {
          for (auto& job : jobs) {
            const Result x = job.get();
            nll += x.loss;
            ++n;
            bad += std::isfinite(x.loss) ? 0 : 1;
            if (each)
              std::fwrite(&x.each, sizeof(x.each), 1, each);
            if (ref.writing)
              ref.Write(std::span(&x.record, 1));
            else
              ref.Take(x.shift);
          }
          jobs.clear();
        };
        const auto score = [&](std::vector<float> values, std::size_t at,
                               std::size_t rows) {
          drain();
          const auto logits =
              std::make_shared<const std::vector<float>>(std::move(values));
          std::vector<PplRef::Record> want(rows);
          if (!ref.writing)
            want = ref.Read(rows);
          for (std::size_t r = 0; r < rows; ++r)
            jobs.push_back(std::async(
                std::launch::async, [logits, vocab, r, id = row[at + r],
                                     record = want[r], writing = ref.writing] {
                  const std::span<const float> v(logits->data() + r * vocab,
                                                 vocab);
                  Result x{};
                  const double norm = PplRef::LogSumExp(v);
                  x.loss = norm - static_cast<double>(v[id]);
                  const auto best = static_cast<std::uint32_t>(
                      std::max_element(v.begin(), v.end()) - v.begin());
                  x.each = {
                      static_cast<float>(x.loss), best,
                      static_cast<float>(static_cast<double>(v[best]) - norm),
                      id};
                  if (writing)
                    x.record = PplRef::MakeRecord(v, x.loss);
                  else
                    x.shift = PplRef::Compare(v, x.loss, record);
                  return x;
                }));
        };
        score(out.logits, prompt, 1);
        for (std::size_t feed = prompt; feed + 1 < row.size();) {
          const std::size_t width = std::min<std::size_t>(
              passes % 2 == 0 ? 3 : 2, row.size() - 1 - feed);
          VerifyOutput pass;
          t = std::chrono::steady_clock::now();
          if (!session->Verify(std::span(row).subspan(feed, width), &pass,
                               &error, true, false, margin) ||
              !session->CommitVerify(static_cast<std::uint32_t>(width - 1),
                                     &error)) {
            std::cerr << error << "\n";
            return 1;
          }
          pass_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t)
                         .count();
          ++passes;
          score(std::move(pass.logits), feed + 1, width);
          feed += width;
        }
        drain();
        ++done;
      }
      std::string name = argv[a];
      name = name.substr(name.find_last_of('/') + 1);
      std::printf(
          "NLL %s windows %zu positions %zu mean %.6f perplexity %.4f not "
          "finite %zu | %.2f ms a check pass, prompt %.0f ms\n",
          name.c_str(), done, n, nll / n, std::exp(nll / n), bad,
          pass_ms / passes, prompt_ms / done);
      std::fflush(stdout);
      ref.Summary();
    }
    std::fclose(each);
    std::fclose(ref.f);
  }
}
