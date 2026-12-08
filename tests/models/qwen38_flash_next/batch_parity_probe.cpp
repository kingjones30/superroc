// Batch parity probe: a cohort of sessions decodes one cycle at a time,
// once alone (DecodeStep, priced at the cohort width) and once together
// (DecodeBatch), from the same restored state. Greedy and sampled members,
// two of them past the sparse-attention budget, so the drafter catch-up,
// chain steps and their selection all run in both paths. Reports every
// member and cycle whose tokens, sampler state, drafted or accepted counts
// differ. A member whose tokens diverge is not compared after that cycle.
// The greedy members' final snapshots are compared byte for byte; the
// sampled member only keeps the cohort unplanned and is reported, not
// judged. DOC, a plain text file, supplies prompts that prompt lookup
// cannot copy from; without it the prompts repeat one sentence.
// With `ar` the cohort instead advances one argmax token per cycle (Evaluate
// alone against EvaluateBatch): no verification and no draft is involved,
// only the drafter catch-up, so the logits and the snapshots (which hold
// the drafter's cache) isolate the catch-up path.
// Exit 0 when every greedy comparison matches, 1 otherwise.
// PROBE_MAX_DRAFT (1..7, default 7) caps the drafts per cycle; PROBE_MEMBERS
// (2..4, default 4) sets the cohort size.
//   batch_parity_probe --model FIRST.gguf --mtp-model MTP.gguf [CYCLES]
//                      [DOC] [ar]
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace sampling = superroc::sampling;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: batch_parity_probe --model FIRST.gguf --mtp-model "
                 "MTP.gguf [CYCLES]\n";
    return 77;
  }
  try {
    const unsigned cycles =
        argc > 5 ? static_cast<unsigned>(std::strtoul(argv[5], nullptr, 10))
                 : 24;
    std::string doc;
    if (argc > 6) {
      std::ifstream in(argv[6]);
      std::stringstream text;
      text << in.rdbuf();
      doc = text.str();
      Require(doc.size() > 60000, "DOC must hold at least 60000 characters");
    }
    std::uint32_t max_draft = 7;
    if (const char* v = std::getenv("PROBE_MAX_DRAFT"))
      max_draft = std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)), 1, 7);
    std::string error;
    auto model = qfn::Model::Load(argv[2],
                                  {.max_context = 6145,
                                   .mtp_model_path = argv[4],
                                   .max_draft_tokens = max_draft,
                                   .decode_concurrency = 8},
                                  &error);
    Require(model != nullptr, error);
    Require(model->HasMtp(), "the probe needs a drafter");
    // PROBE_MEMBERS (2..4, default 4) keeps the first members of the cohort.
    std::size_t members = 4;
    if (const char* v = std::getenv("PROBE_MEMBERS"))
      members = std::clamp<std::size_t>(std::strtoul(v, nullptr, 10), 2, 4);
    // Prompt lengths: two short, two past the 2048-token selection budget.
    const std::size_t lengths[4] = {0, 4095, 0, 2600};
    std::vector<std::unique_ptr<qfn::Session>> serial, batched;
    std::vector<sampling::SamplerState> serial_samplers, batch_samplers;
    for (std::size_t i = 0; i < members; ++i) {
      serial.push_back(model->CreateSession(
          superroc::core::SessionMode::kSpeculative, 6145, &error));
      batched.push_back(model->CreateSession(
          superroc::core::SessionMode::kSpeculative, 6145, &error));
      Require(serial.back() && batched.back(), error);
      std::vector<std::int32_t> prompt;
      if (!doc.empty()) {
        // Distinct passages; the short members keep their first 300 tokens.
        prompt = model->Tokenize(doc.substr(i * 15000, 45000));
        prompt.resize(std::min<std::size_t>(
            prompt.size(), lengths[i] != 0 ? lengths[i] : 300));
      } else {
        prompt = model->Tokenize(
            "Request " + std::to_string(i) +
            ": the committee reviewed the bridge inspection report, listed "
            "the cracked bearings, scheduled repairs for spring, and asked "
            "for a cost estimate before the next meeting. Continue the "
            "minutes:");
        if (lengths[i] > prompt.size()) {
          const auto pattern = prompt;
          prompt.resize(lengths[i]);
          for (std::size_t t = pattern.size(); t < prompt.size(); ++t)
            prompt[t] = pattern[t % pattern.size()];
        }
      }
      Require(serial.back()->Sync(prompt, &error), error);
      auto snapshot = serial.back()->SaveSnapshot(&error);
      Require(snapshot && batched.back()->RestoreSnapshot(*snapshot, &error),
              error);
      std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
      sampling::SamplingConfig config;
      config.seed = static_cast<std::int64_t>(11 + i);
      if (i == 2) {
        // One sampled member keeps the cohort unplanned, as in serving.
        config.temperature = 0.8F;
        config.top_k = 40;
      }
      serial_samplers.emplace_back(config, history);
      batch_samplers.emplace_back(config, history);
    }
    const bool ar = argc > 7 && std::string_view(argv[7]) == "ar";
    if (ar) {
      std::size_t logit_mismatch = 0;
      for (unsigned cycle = 0; cycle < cycles; ++cycle) {
        std::vector<qfn::Session::AdvanceRequest> advances;
        for (std::size_t i = 0; i < members; ++i) {
          const auto logits = serial[i]->Logits();
          const auto token = static_cast<std::int32_t>(
              std::max_element(logits.begin(), logits.end()) - logits.begin());
          Require(serial[i]->Evaluate(token, &error), error);
          advances.push_back({batched[i].get(), token});
        }
        Require(qfn::Session::EvaluateBatch(advances, &error), error);
        for (std::size_t i = 0; i < members; ++i) {
          const auto a = serial[i]->Logits();
          const auto b = batched[i]->Logits();
          if (a.size() != b.size() ||
              std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
            ++logit_mismatch;
        }
      }
      std::size_t snapshot_mismatch = 0;
      for (std::size_t i = 0; i < members; ++i) {
        const auto a = serial[i]->SaveSnapshot(&error);
        const auto b = batched[i]->SaveSnapshot(&error);
        Require(a && b, error);
        const bool same = std::equal(a->bytes().begin(), a->bytes().end(),
                                     b->bytes().begin(), b->bytes().end());
        snapshot_mismatch += same ? 0 : 1;
        std::cout << "AR member=" << i << " position=" << serial[i]->Position()
                  << " snapshot_equal=" << (same ? 1 : 0) << "\n";
      }
      std::cout << "ARPARITY members=" << members << " cycles=" << cycles
                << " logit_mismatch=" << logit_mismatch
                << " snapshot_mismatch=" << snapshot_mismatch << "\n";
      return logit_mismatch == 0 && snapshot_mismatch == 0 ? 0 : 1;
    }
    std::size_t token_mismatch = 0;
    std::size_t stat_mismatch = 0;
    std::vector<bool> diverged(members, false);
    constexpr std::size_t kSampled = 2;
    std::uint64_t serial_drafted = 0, serial_accepted = 0;
    std::uint64_t batch_drafted = 0, batch_accepted = 0;
    for (unsigned cycle = 0; cycle < cycles; ++cycle) {
      std::vector<qfn::Session::DecodeResult> expected(members),
          actual(members);
      std::vector<qfn::Session::DecodeRequest> requests;
      std::vector<qfn::Session::SpeculativeStats> serial_before, batch_before;
      for (std::size_t i = 0; i < members; ++i) {
        const std::size_t budget = 1 + (i * 3 + cycle * 5 + 7) % 8;
        serial_before.push_back(serial[i]->Statistics());
        batch_before.push_back(batched[i]->Statistics());
        Require(serial[i]->DecodeStep(budget, serial_samplers[i], &expected[i],
                                      &error, false, members),
                error);
        requests.push_back(
            {batched[i].get(), budget, &batch_samplers[i], &actual[i], false});
      }
      Require(qfn::Session::DecodeBatch(requests, &error), error);
      for (std::size_t i = 0; i < members; ++i) {
        if (diverged[i])
          continue;
        const auto& a = serial[i]->Statistics();
        const auto& b = batched[i]->Statistics();
        const auto ad = a.drafted - serial_before[i].drafted;
        const auto aa = a.accepted - serial_before[i].accepted;
        const auto bd = b.drafted - batch_before[i].drafted;
        const auto ba = b.accepted - batch_before[i].accepted;
        if (i != kSampled) {
          serial_drafted += ad;
          serial_accepted += aa;
          batch_drafted += bd;
          batch_accepted += ba;
        }
        const bool same_tokens = expected[i].tokens == actual[i].tokens;
        const bool same_rng =
            serial_samplers[i].rng_state() == batch_samplers[i].rng_state();
        const bool tokens = same_tokens && same_rng;
        const bool stats = ad == bd && aa == ba;
        diverged[i] = !tokens;
        if (i != kSampled) {
          token_mismatch += tokens ? 0 : 1;
          stat_mismatch += stats ? 0 : 1;
        }
        if (!tokens || !stats) {
          std::cout << "MISMATCH cycle=" << cycle << " member=" << i
                    << " position=" << serial[i]->Position()
                    << " serial_drafted=" << ad << " serial_accepted=" << aa
                    << " batch_drafted=" << bd << " batch_accepted=" << ba
                    << " tokens_equal=" << (same_tokens ? 1 : 0)
                    << " rng_equal=" << (same_rng ? 1 : 0)
                    << " serial_tokens=" << expected[i].tokens.size()
                    << " batch_tokens=" << actual[i].tokens.size() << "\n";
        }
      }
    }
    std::size_t snapshot_mismatch = 0;
    for (std::size_t i = 0; i < members; ++i) {
      if (i == kSampled || diverged[i])
        continue;
      const auto a = serial[i]->SaveSnapshot(&error);
      const auto b = batched[i]->SaveSnapshot(&error);
      Require(a && b, error);
      if (!std::equal(a->bytes().begin(), a->bytes().end(), b->bytes().begin(),
                      b->bytes().end()))
        ++snapshot_mismatch;
    }
    std::cout << "PARITY members=" << members << " cycles=" << cycles
              << " token_mismatch=" << token_mismatch
              << " stat_mismatch=" << stat_mismatch
              << " snapshot_mismatch=" << snapshot_mismatch
              << " serial_drafted=" << serial_drafted
              << " serial_accepted=" << serial_accepted
              << " batch_drafted=" << batch_drafted
              << " batch_accepted=" << batch_accepted << "\n";
    return token_mismatch == 0 && stat_mismatch == 0 && snapshot_mismatch == 0
               ? 0
               : 1;
  } catch (const std::exception& e) {
    std::cerr << "batch_parity_probe: " << e.what() << "\n";
    return 2;
  }
}
