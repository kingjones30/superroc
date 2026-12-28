#include "src/models/qwen/hip/dflash.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/dflash_weights.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

constexpr int kSkipped = 77;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

void TestLengthController() {
  using superroc::speculative::DFlashDraftPolicy;
  using superroc::speculative::DFlashLengthController;
  DFlashLengthController fixed(DFlashDraftPolicy::kFixed, 7);
  fixed.Observe(0, 7);
  Expect(fixed.Choose(100) == 7 && fixed.Choose(3) == 3 && fixed.Choose(0) == 0,
         "fixed blocks obey only the configured and remaining budgets");
  Expect(fixed.Choose(7, 131072) == 7,
         "context cost does not change the fixed comparison policy");
  for (const auto users : {2U, 3U, 4U, 5U, 6U, 7U, 8U})
    Expect(fixed.Choose(3, 131072, users) == 3,
           "batched verification cannot change a fixed block");
  for (const bool q8_target : {false, true}) {
    DFlashLengthController adaptive(DFlashDraftPolicy::kAdaptive, 7, q8_target);
    for (int round = 0; round < 32; ++round)
      adaptive.Observe(0, adaptive.Choose(7));
    Expect(adaptive.Choose(7) == 1, "rejections reduce wasted verification");
    // A short context drafts the whole limit once acceptance is not near zero.
    DFlashLengthController wide(DFlashDraftPolicy::kAdaptive, 7, false, true);
    DFlashLengthController kquant(DFlashDraftPolicy::kAdaptive, 7);
    for (int round = 0; round < 8; ++round)
      wide.Observe(1, wide.Choose(7, 4096)),
          kquant.Observe(1, kquant.Choose(7));
    const auto narrow = wide.Choose(7, 4096);
    Expect(wide.Choose(7, 4095) == 7 && wide.Choose(3, 0) == 3,
           "one request in a short context drafts the limit");
    Expect(narrow < 7, "past 4096 the running mean decides");
    Expect(wide.Choose(7, 0, 2) < 7, "the floor is for one request");
    Expect(kquant.Choose(7) < 7,
           "the floor is for a target with flat verify rows");
    for (int round = 0; round < 32; ++round) {
      const auto drafted = adaptive.Choose(7);
      adaptive.Observe(drafted, drafted);
    }
    Expect(adaptive.Choose(7) == 7,
           "censored full acceptance probes upward instead of getting stuck");
    for (const auto position : {2048U, 32768U, 65536U, 131072U, 262144U}) {
      Expect(adaptive.Choose(7, position) == 7,
             "sustained full acceptance probes the wider profitable block");
      for (const auto users : {2U, 3U, 4U, 5U, 6U, 7U, 8U})
        Expect(adaptive.Choose(7, position, users) == 7,
               "batched full acceptance retains the full block at every depth");
    }
    const auto saved = adaptive.State();
    const auto saved_full_width = adaptive.LastFullWidth();
    adaptive.Reset();
    Expect(adaptive.State() != saved, "new requests reset learned acceptance");
    adaptive.Restore(saved, saved_full_width);
    Expect(adaptive.Choose(7) == 7 && adaptive.Choose(2) == 2,
           "restored decisions retain history and obey the output budget");
    for (const float invalid : {-1.0F, 8.0F, INFINITY, NAN}) {
      bool rejected = false;
      try {
        adaptive.Restore(invalid);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      Expect(rejected && adaptive.State() == saved &&
                 adaptive.LastFullWidth() == saved_full_width,
             "malformed controller state cannot mutate the decision history");
    }
    bool rejected = false;
    try {
      adaptive.Restore(saved, 8);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected && adaptive.LastFullWidth() == saved_full_width,
           "restored full-block history must fit the configured draft limit");
  }
  DFlashLengthController shallow(DFlashDraftPolicy::kAdaptive, 7);
  const auto learned = shallow.State();
  Expect(
      shallow.Choose(7, 2048) > 3 && shallow.Choose(7, 2048, 2) == 3 &&
          shallow.Choose(7, 2048, 3) == 3 && shallow.Choose(7, 2048, 4) == 3 &&
          shallow.Choose(7, 2048, 5) == 1 && shallow.Choose(7, 2048, 6) == 1 &&
          shallow.Choose(7, 2048, 7) == 1 && shallow.Choose(7, 2048, 8) == 1,
      "batched costs avoid the projection cliffs above eight/sixteen rows");
  Expect(shallow.Choose(7, 32768) < shallow.Choose(7, 2048),
         "long-context attention cost reduces speculative overwork");
  for (const auto position : {0U, 2048U, 32768U, 65536U, 131072U}) {
    for (const auto budget : {0U, 1U, 2U, 7U}) {
      DFlashLengthController replay(DFlashDraftPolicy::kAdaptive, 7);
      replay.Restore(learned);
      const auto expected = shallow.Choose(budget, position);
      Expect(replay.Choose(budget, position) == expected && expected <= budget,
             "restored history and position reproduce bounded decisions");
      for (const auto users : {2U, 3U, 4U, 5U, 6U, 7U, 8U})
        Expect(replay.Choose(budget, position, users) ==
                       shallow.Choose(budget, position, users) &&
                   replay.Choose(budget, position, users) <= budget,
               "batched decisions preserve restored history and budgets");
      Expect(shallow.State() == learned,
             "cost evaluation does not mutate acceptance history");
    }
  }
  // A drafter with blocks of 16 tokens: 15 proposals for one request, and what
  // the tables were measured at for several.
  DFlashLengthController blocks(DFlashDraftPolicy::kAdaptive, 20, false, true);
  Expect(blocks.Choose(100) == 7 && blocks.Choose(5) == 5,
         "a request starts with half a block of 16");
  blocks.Observe(7, 7);
  Expect(blocks.Choose(100) == 15 && blocks.Choose(9) == 9,
         "one request in a short context drafts the whole block once most "
         "proposals are taken");
  for (int round = 0; round < 32; ++round) {
    const auto drafted = blocks.Choose(100, 65536);
    blocks.Observe(drafted, drafted);
  }
  Expect(blocks.Choose(100, 65536) == 15,
         "sustained full acceptance reaches the whole block at depth");
  for (const auto users : {2U, 3U, 4U, 5U, 6U, 7U, 8U})
    Expect(blocks.Choose(100, 2048, users) == 7,
           "several requests stay within the measured widths");
  for (int round = 0; round < 32; ++round)
    blocks.Observe(2, blocks.Choose(100, 65536));
  Expect(blocks.Choose(100, 65536) < 7,
         "rows beyond the measured widths cost no less than those before");
  DFlashLengthController q8(DFlashDraftPolicy::kAdaptive, 7, true);
  Expect(q8.Choose(7, 131072) == q8.Choose(7, 2048),
         "Q4 context calibration leaves the Q8 policy unchanged");
  for (const auto users : {2U, 6U, 8U})
    Expect(q8.Choose(7, 131072, users) == q8.Choose(7, 131072),
           "C4 Q8 calibration leaves other Q8 cohorts unchanged");
  Expect(q8.Choose(7, 2048, 4) == 3 &&
             q8.Choose(7, 131072, 4) < q8.Choose(7, 2048, 4),
         "Q8 C4 accounts for separate verification launches and attention");
  for (const auto position : {0U, 32768U, 131072U}) {
    DFlashLengthController replay(DFlashDraftPolicy::kAdaptive, 7, true);
    replay.Restore(q8.State());
    for (const auto budget : {0U, 1U, 3U, 7U})
      Expect(replay.Choose(budget, position, 4) ==
                     q8.Choose(budget, position, 4) &&
                 replay.Choose(budget, position, 4) <= budget,
             "Q8 C4 replay preserves history and remaining budgets");
  }
  for (const std::size_t users : {2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
    std::array<DFlashLengthController, 8> cohort{q8, q8, q8, q8,
                                                 q8, q8, q8, q8};
    std::array<const DFlashLengthController*, 8> controllers{};
    for (std::size_t index = 0; index < users; ++index)
      controllers[index] = &cohort[index];
    std::array<std::uint32_t, 8> budgets{7, 7, 7, 7, 7, 7, 7, 7};
    const std::array<std::uint32_t, 8> positions{2048, 2048, 2048, 2048,
                                                 2048, 2048, 2048, 2048};
    const auto choose_cohort = [&] {
      return DFlashLengthController::ChooseGreedyBatch(
          std::span(controllers).first(users), std::span(budgets).first(users),
          std::span(positions).first(users));
    };
    const auto initial = choose_cohort();
    Expect(initial == (users == 2                 ? 7U
                       : users == 5 || users == 6 ? 1U
                                                  : 3U),
           "Q8 cohort chooses an efficient target tile");
    // Start the probe check below saturation, including C2 where a fresh
    // history already makes a full block profitable.
    if (users == 2)
      for (auto& controller : cohort)
        controller.Restore(1.0F);
    const auto probe_width = users <= 4 ? 3U : 1U;
    Expect(choose_cohort() != 7, "probe fixture starts with a short block");
    cohort[0].Observe(probe_width, probe_width);
    Expect(choose_cohort() != 7, "one full block cannot force a cohort probe");
    for (std::size_t index = 1; index < users; ++index)
      cohort[index].Observe(probe_width, probe_width);
    const auto saved_mean = cohort[0].State();
    const auto saved_width = cohort[0].LastFullWidth();
    cohort[0].Reset();
    cohort[0].Restore(saved_mean, saved_width);
    Expect(choose_cohort() == 7,
           "restoration retains the shared full-block probe");
    budgets[1] = 2;
    Expect(choose_cohort() == 2, "a shared block obeys every remaining budget");
    budgets[1] = 0;
    Expect(!choose_cohort(), "an exhausted row falls back to private choices");
    budgets[1] = 7;
    DFlashLengthController q8_fixed(DFlashDraftPolicy::kFixed, 7, true);
    controllers[1] = &q8_fixed;
    Expect(!choose_cohort(), "a fixed request keeps its own requested width");
    controllers[1] = &shallow;
    Expect(!choose_cohort(), "Q4 does not use the Q8 cost model");
    controllers[1] = &cohort[1];
    cohort[0].Observe(0, 7);
    Expect(choose_cohort() != 7,
           "a rejected probe resumes cost-based selection");
    for (auto& controller : cohort)
      controller.Reset();
    Expect(choose_cohort() == initial,
           "new requests cannot inherit a cohort probe");
    if (users % 2 != 0) {
      cohort[0].Observe(3, 3);
      Expect(choose_cohort() != 7,
             "one fully accepted history cannot carry neutral peers");
      cohort[1].Observe(3, 3);
      Expect(choose_cohort() != 7,
             "isolated short successes do not justify a growing-cohort probe");
      cohort[0].Observe(3, 3);
      cohort[1].Observe(3, 3);
      Expect(choose_cohort() == 7,
             "growing cohorts retain an established full-acceptance probe");
      cohort[2].Observe(0, 7);
      Expect(choose_cohort() != 7,
             "a rejecting peer prevents the growing-cohort probe");
      for (auto& controller : cohort)
        controller.Reset();
    }
    if (users >= 5) {
      for (auto& controller : cohort)
        controller.Observe(0, 3);
      Expect(choose_cohort() == 1,
             "wide Q8 cohorts avoid overwork when acceptance falls");
      for (auto& controller : cohort)
        controller.Observe(1, 1);
      Expect(choose_cohort() == 7,
             "wide Q8 cohorts can probe from a fully accepted short tile");
    }
  }

  // Enumerate every outcome of a censored geometric run. At the true mean,
  // expected feedback must have zero drift regardless of the chosen width.
  // These means stay below the saturation cap for every possible update.
  for (const float mean : {0.5F, 1.0F, 3.0F, 4.0F}) {
    const double probability = mean / (static_cast<double>(mean) + 1.0);
    for (std::uint32_t width = 1; width <= 7; ++width) {
      double expected = 0.0;
      double survival = 1.0;
      for (std::uint32_t accepted = 0; accepted <= width; ++accepted) {
        DFlashLengthController estimate(DFlashDraftPolicy::kAdaptive, 7);
        estimate.Restore(mean);
        estimate.Observe(accepted, width);
        const double mass =
            survival * (accepted < width ? 1.0 - probability : 1.0);
        expected += mass * estimate.State();
        survival *= probability;
      }
      Expect(std::abs(expected - mean) < 1e-6,
             "censored feedback must not depend on speculative block width");
    }
  }
}

void TestConcurrentBlocks(
    const std::shared_ptr<const superroc::hip::QwenGpuModel>& target_model,
    const std::shared_ptr<const superroc::hip::QwenDFlashGpuModel>&
        draft_model) {
  using namespace superroc::hip;
  using superroc::speculative::DraftProposal;
  using Token = superroc::tokenization::TokenId;
  std::string error;
  auto target = QwenGpuExecutor::Create(target_model, &error, 128);
  Expect(target != nullptr, error);
  const auto& config = draft_model->GetDFlashConfig();
  target->SetPromptHiddenCapture(true, config.target_layer_ids);
  auto prompt = target->GetTokenizer().Encode(
      "Virtual memory gives every process a separate address space. The "
      "operating system maps virtual pages to physical memory, handles page "
      "faults, and keeps unrelated processes from changing each other's data.");
  Expect(prompt.size() >= 25, "concurrent draft reference prompt");
  prompt.resize(25);
  (void)target->ForwardPromptBatch(prompt);
  const auto captured = target->GetPromptHiddenStates();
  const std::vector<float> features(captured.begin(), captured.end());
  const auto feature_width =
      config.target_layer_ids.size() * target_model->GetConfig().hidden_size;
  target.reset();
  std::array<std::unique_ptr<QwenDFlashGpuExecutor>, 8> executors;
  std::array<std::map<std::string, std::vector<float>>, 8> context_traces;
  std::array<std::vector<std::uint8_t>, 8> context_payloads;
  const auto context_payload = [](const QwenDFlashGpuExecutor& executor) {
    const auto snapshot = executor.SaveSnapshot();
    std::vector<std::uint8_t> bytes(snapshot->PersistentPayloadBytes());
    Expect(snapshot->SerializePersistent(bytes) == bytes.size(),
           "concurrent context snapshot size");
    return bytes;
  };
  std::array<std::uint32_t, 8> positions{};
  std::array<std::array<float, 7>, 8> uniforms{};
  const std::array<float, 8> temperatures{0.0F, 0.2F, 0.8F, 1.3F,
                                          2.0F, 0.0F, 0.7F, 1.0F};
  const auto serial_memory =
      QwenDFlashGpuExecutor::EstimateMemoryUsage(*draft_model, 128);
  const auto batch_memory =
      QwenDFlashGpuExecutor::EstimateMemoryUsage(*draft_model, 128, 8);
  // The estimate holds room for the tail rows of a trimmed draft head, which
  // these executors do not have.
  const std::size_t tail = std::size_t{config.block_size} *
                           draft_model->GetConfig().vocab_size * sizeof(float);
  for (std::size_t index = 0; index < executors.size(); ++index) {
    executors[index] = QwenDFlashGpuExecutor::Create(draft_model, 128, &error);
    Expect(executors[index] != nullptr, error);
    const auto memory = executors[index]->GetMemoryUsage();
    if (index == 0) {
      std::cout << "draft memory: allocated state "
                << memory.request_state_bytes << " scratch "
                << memory.temporary_scratch_bytes << ", estimate state "
                << serial_memory.request_state_bytes << " scratch "
                << serial_memory.temporary_scratch_bytes << "\n";
    }
    Expect(memory.request_state_bytes == serial_memory.request_state_bytes &&
               memory.temporary_scratch_bytes + tail ==
                   serial_memory.temporary_scratch_bytes,
           "draft memory estimate matches allocated state and scalar scratch"
           " (state " +
               std::to_string(memory.request_state_bytes) + " vs " +
               std::to_string(serial_memory.request_state_bytes) +
               ", scratch " + std::to_string(memory.temporary_scratch_bytes) +
               " vs " + std::to_string(serial_memory.temporary_scratch_bytes) +
               ")");
    positions[index] = 3U * static_cast<std::uint32_t>(index + 1U);
    Expect(
        executors[index]->InjectTargetContext(
            std::span(features).first(positions[index] * feature_width), 0,
            positions[index],
            [&, index](std::string_view name, std::span<const float> values) {
              context_traces[index].emplace(
                  std::string(name),
                  std::vector<float>(values.begin(), values.end()));
            }),
        "independent concurrent draft context");
    context_payloads[index] = context_payload(*executors[index]);
    for (std::size_t row = 0; row < uniforms[index].size(); ++row)
      uniforms[index][row] =
          (static_cast<float>((index * 13U + row * 7U) % 101U) + 0.5F) / 101.0F;
  }
  const auto exact = [](std::span<const float> actual,
                        std::span<const float> expected) {
    return actual.size() == expected.size() &&
           (actual.empty() || std::memcmp(actual.data(), expected.data(),
                                          actual.size_bytes()) == 0);
  };
  for (const std::size_t width : {2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
    std::vector<QwenDFlashContextRequest> contexts;
    std::array<std::set<std::string>, 8> visited;
    std::vector<std::size_t> order;
    for (std::size_t row = 0; row < width; ++row) {
      const auto index = (row + width / 2U) % executors.size();
      order.push_back(index);
      executors[index]->Reset();
      contexts.push_back(
          {executors[index].get(),
           std::span(features).first(positions[index] * feature_width), 0,
           [&, index](std::string_view name, std::span<const float> values) {
             const auto found = context_traces[index].find(std::string(name));
             Expect(found != context_traces[index].end() &&
                        exact(values, found->second),
                    "shared context differs at " + std::string(name) +
                        " request " + std::to_string(index));
             visited[index].insert(std::string(name));
           }});
    }
    QwenDFlashGpuExecutor::InjectTargetContextBatch(contexts);
    for (const auto index : order) {
      Expect(visited[index].size() == context_traces[index].size(),
             "every context normalization and K/V projection was checked");
      Expect(context_payload(*executors[index]) == context_payloads[index],
             "shared context preserves each complete private KV cache");
      Expect(executors[index]->GetMemoryUsage().TotalBytes() + tail ==
                 serial_memory.TotalBytes(),
             "shared context reuses existing scalar scratch");
    }
  }
  for (const bool full_block : {false, true}) {
    std::array<DraftProposal, 8> expected;
    std::array<std::map<std::string, std::vector<float>>, 8> traces;
    std::array<std::uint32_t, 8> counts{};
    for (std::size_t index = 0; index < executors.size(); ++index) {
      counts[index] =
          full_block ? 7U : 1U + static_cast<std::uint32_t>(index % 7U);
      auto& proposal = expected[index];
      proposal.start_pos = positions[index];
      proposal.candidates_per_token =
          temperatures[index] > 0.0F ? config.selector_top_k : 0;
      const DFlashTrace trace = [&](std::string_view name,
                                    std::span<const float> values) {
        traces[index].emplace(std::string(name),
                              std::vector<float>(values.begin(), values.end()));
      };
      proposal.tokens = executors[index]->ForwardBlock(
          prompt[positions[index]], positions[index], counts[index],
          temperatures[index], uniforms[index], nullptr,
          temperatures[index] > 0.0F ? &proposal.candidate_ids : nullptr,
          temperatures[index] > 0.0F ? &proposal.candidate_probabilities
                                     : nullptr,
          trace);
    }
    for (const std::size_t width : {2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
      std::vector<QwenDFlashBlockRequest> requests;
      std::vector<std::size_t> order;
      std::array<std::set<std::string>, 8> visited;
      for (std::size_t row = 0; row < width; ++row) {
        const auto index = (row + width / 2U) % executors.size();
        order.push_back(index);
        requests.push_back(
            {executors[index].get(), prompt[positions[index]], positions[index],
             counts[index], temperatures[index], uniforms[index],
             [&, index](std::string_view name, std::span<const float> values) {
               const auto found = traces[index].find(std::string(name));
               Expect(
                   found != traces[index].end(),
                   "concurrent draft trace stage exists in scalar reference");
               Expect(exact(values, found->second),
                      "concurrent draft differs at " + std::string(name) +
                          " request " + std::to_string(index) + " width " +
                          std::to_string(width));
               visited[index].insert(std::string(name));
             }});
      }
      const auto actual = QwenDFlashGpuExecutor::ForwardBlockBatch(requests);
      Expect(actual.size() == width, "concurrent draft result count");
      const auto memory = requests.front().executor->GetMemoryUsage();
      Expect(
          memory.request_state_bytes == serial_memory.request_state_bytes &&
              memory.temporary_scratch_bytes + tail >
                  serial_memory.temporary_scratch_bytes &&
              memory.temporary_scratch_bytes <=
                  batch_memory.temporary_scratch_bytes,
          "concurrent draft workspace is counted within its admission bound");
      if (full_block && width == 8)
        Expect(memory.TotalBytes() + tail == batch_memory.TotalBytes(),
               "full concurrent draft memory matches its admission estimate");
      for (std::size_t row = 0; row < width; ++row) {
        const auto index = order[row];
        Expect(visited[index].size() == traces[index].size(),
               "every scalar draft stage was checked in the batch");
        const auto& reference = expected[index];
        Expect(actual[row].start_pos == reference.start_pos &&
                   actual[row].tokens == reference.tokens &&
                   actual[row].candidate_ids == reference.candidate_ids &&
                   actual[row].candidates_per_token ==
                       reference.candidates_per_token &&
                   exact(actual[row].candidate_probabilities,
                         reference.candidate_probabilities),
               "concurrent draft tokens and actual selector distributions");
        Expect(executors[index]->GetInjectedContextLength() == positions[index],
               "drafting cannot commit another request's context");
      }
    }
  }
  std::cout << "DFlash2 C2-C8: exact layers, logits, selector probabilities; "
               "ragged/full blocks, distinct positions/temperatures/draws\n";
  for (auto& executor : executors)
    executor.reset();
  std::array<std::unique_ptr<QwenDFlashGpuDraftBackend>, 8> backends;
  std::array<std::vector<Token>, 8> sequences;
  std::array<std::uint64_t, 8> rng{};
  for (std::size_t index = 0; index < backends.size(); ++index) {
    const QwenDFlashGpuDraftConfig policy{
        .max_context = 128,
        .max_draft_tokens = 7,
        .policy = index % 2 == 0
                      ? superroc::speculative::DFlashDraftPolicy::kAdaptive
                      : superroc::speculative::DFlashDraftPolicy::kFixed};
    backends[index] =
        QwenDFlashGpuDraftBackend::Create(draft_model, policy, &error);
    Expect(backends[index] != nullptr, error);
    Expect(backends[index]->PrimeTargetContext(
               {std::span(prompt).first(positions[index]),
                std::span(features).first(positions[index] * feature_width),
                feature_width, prompt[positions[index]]}),
           "concurrent backend prime");
    sequences[index].assign(prompt.begin(),
                            prompt.begin() + positions[index] + 1U);
    rng[index] = 191U + 31U * index;
  }
  const auto payload = [](const QwenDFlashGpuDraftBackend& backend) {
    auto snapshot = backend.Snapshot();
    Expect(snapshot->PayloadBytes() == backend.SnapshotPayloadBytes(),
           "snapshot admission includes all controller state");
    std::vector<std::uint8_t> bytes(snapshot->PersistentPayloadBytes());
    Expect(snapshot->SerializePersistent(bytes) == bytes.size(),
           "concurrent backend snapshot size");
    return bytes;
  };
  for (std::size_t round = 0; round < 2; ++round) {
    std::array<DraftProposal, 8> expected;
    std::array<std::vector<std::uint8_t>, 8> expected_state;
    std::array<std::unique_ptr<superroc::speculative::IDraftBackendSnapshot>, 8>
        initial_state;
    const auto initial_rng = rng;
    auto expected_rng = rng;
    std::vector<superroc::speculative::DraftProposalRequest> requests;
    std::array<std::size_t, 8> accepted{};
    for (std::size_t index = 0; index < backends.size(); ++index) {
      auto& backend = *backends[index];
      initial_state[index] = backend.Snapshot();
      // The cohort probes need a budget at which the cost models choose
      // different lengths; a tiny cap would conceal accidental policy changes.
      const auto limit =
          index < 5 ? 7U : 1U + static_cast<std::uint32_t>(index % 7U);
      expected[index] =
          temperatures[index] > 0.0F
              ? backend.ProposeSampled(sequences[index], positions[index],
                                       limit, temperatures[index],
                                       &expected_rng[index])
              : backend.Propose(sequences[index], positions[index], limit);
      accepted[index] = std::min(index % 4U, expected[index].tokens.size());
      backend.AcceptFeedback(
          std::span(expected[index].tokens).first(accepted[index]), 4);
      expected_state[index] = payload(backend);
      backend.RestoreSnapshot(*initial_state[index]);
      requests.push_back({&backend, sequences[index], positions[index], limit,
                          temperatures[index],
                          temperatures[index] > 0.0F ? &rng[index] : nullptr});
    }
    // Both sampled and mixed greedy/sampled cohorts must retain their
    // private proposal lengths, selector probabilities and random draws.
    for (const std::size_t width : {2U, 3U, 4U, 5U, 6U, 7U}) {
      for (const std::size_t first : {0U, 1U}) {
        const auto cohort = std::span(requests).subspan(first, width);
        const auto batch = cohort.front().backend->ProposeBatch(cohort);
        Expect(batch.size() == width, "sampled cohort result count");
        for (std::size_t row = 0; row < batch.size(); ++row) {
          const auto index = first + row;
          Expect(
              batch[row].tokens == expected[index].tokens &&
                  batch[row].candidate_ids == expected[index].candidate_ids &&
                  exact(batch[row].candidate_probabilities,
                        expected[index].candidate_probabilities) &&
                  rng[index] == expected_rng[index],
              "batch cost cannot alter sampled or mixed-cohort replay");
          backends[index]->RestoreSnapshot(*initial_state[index]);
          rng[index] = initial_rng[index];
        }
      }
    }
    const auto actual = backends.front()->ProposeBatch(requests);
    Expect(rng == expected_rng,
           "batched proposals preserve every request's RNG");
    Expect(actual.size() == backends.size(), "batched backend result count");
    for (std::size_t index = 0; index < actual.size(); ++index) {
      Expect(
          actual[index].start_pos == expected[index].start_pos &&
              actual[index].tokens == expected[index].tokens &&
              actual[index].candidate_ids == expected[index].candidate_ids &&
              actual[index].candidates_per_token ==
                  expected[index].candidates_per_token &&
              exact(actual[index].candidate_probabilities,
                    expected[index].candidate_probabilities),
          "batched backend preserves independent proposals and probabilities");
      auto& backend = *backends[index];
      backend.AcceptFeedback(
          std::span(actual[index].tokens).first(accepted[index]), 4);
      Expect(payload(backend) == expected_state[index],
             "batched feedback preserves each controller, cache and pending "
             "history");
      for (std::size_t row = 0; row <= accepted[index]; ++row) {
        const auto feature_row = (positions[index] + row) % prompt.size();
        backend.UpdateTargetHidden(std::span(features).subspan(
            feature_row * feature_width, feature_width));
      }
      sequences[index].insert(sequences[index].end(),
                              actual[index].tokens.begin(),
                              actual[index].tokens.begin() + accepted[index]);
      sequences[index].push_back(4);
      positions[index] += static_cast<std::uint32_t>(accepted[index] + 1U);
    }
  }
  std::cout
      << "DFlash2 batched backends: exact RNG, private fixed/adaptive policy, "
         "pending feature injection and persistent state\n";
}

void CaptureReferenceTrace(
    const std::shared_ptr<const superroc::hip::QwenGpuModel>& target_model,
    const std::shared_ptr<const superroc::hip::QwenDFlashGpuModel>& draft_model,
    const std::filesystem::path& directory) {
  Expect(std::filesystem::create_directories(directory),
         "trace destination must be new");
  const superroc::hip::DFlashTrace write = [&](std::string_view name,
                                               std::span<const float> data) {
    std::ofstream file(directory / (std::string(name) + ".f32"),
                       std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size_bytes()));
    Expect(file.good(), "write draft trace");
  };
  std::string error;
  auto target =
      superroc::hip::QwenGpuExecutor::Create(target_model, &error, 128);
  Expect(target != nullptr, error);
  const auto& config = draft_model->GetDFlashConfig();
  auto tokens = target->GetTokenizer().Encode(
      "Virtual memory gives each process its own address space. The operating "
      "system maps virtual pages to physical memory and handles page faults.");
  tokens.resize(std::min<std::size_t>(tokens.size(), 24));
  target->SetPromptHiddenCapture(true, config.target_layer_ids);
  const auto anchor = target->ForwardPromptBatch(tokens);
  const auto features = target->GetPromptHiddenStates();
  write("target_features", features);
  auto draft =
      superroc::hip::QwenDFlashGpuExecutor::Create(draft_model, 128, &error);
  Expect(draft != nullptr, error);
  Expect(draft->InjectTargetContext(features, 0, tokens.size(), write),
         "inject real target features");
  std::vector<float> probabilities, confidences;
  std::vector<superroc::tokenization::TokenId> candidates;
  const std::array<float, 7> uniforms{0.13F, 0.37F, 0.71F, 0.21F,
                                      0.59F, 0.83F, 0.43F};
  const auto proposed =
      draft->ForwardBlock(anchor, tokens.size(), 7, 0.8F, uniforms,
                          &confidences, &candidates, &probabilities, write);
  write("probabilities", probabilities);
  write("selected_probabilities", confidences);
  write("uniforms", uniforms);
  auto metadata = superroc::json::Value::object();
  const auto array = [&](const char* key, const auto& values) {
    auto& result = metadata[key];
    result = superroc::json::Value::array();
    for (const auto value : values)
      result.push_back(static_cast<double>(value));
  };
  array("prompt_tokens", tokens);
  array("target_layer_ids", config.target_layer_ids);
  array("proposed", proposed);
  array("candidates", candidates);
  metadata["anchor"] = static_cast<double>(anchor);
  metadata["position"] = tokens.size();
  metadata["draft_count"] = proposed.size();
  metadata["temperature"] = 0.8;
  metadata["block_activation_dtype"] = "fp32";
  metadata["head_type"] =
      static_cast<double>(draft_model->GetWeights().output.type);
  std::ofstream file(directory / "trace.json");
  file << metadata.dump() << '\n';
  Expect(file.good(), "write trace manifest");
  std::cout << "DFlash reference trace: " << directory << '\n';
}

void CaptureAcceptanceTrace(
    const std::shared_ptr<const superroc::hip::QwenGpuModel>& target_model,
    const std::shared_ptr<const superroc::hip::QwenDFlashGpuModel>& draft_model,
    const char* input_path, const char* output_path) {
  using superroc::json::Value;
  using Token = superroc::tokenization::TokenId;
  std::ifstream input(input_path);
  Expect(input.good(), "open acceptance trace request");
  const auto request = superroc::json::parse(
      std::string(std::istreambuf_iterator<char>(input), {}));
  const auto text = request.member_str("prompt");
  const auto limit = request.member_size("max_tokens", 128);
  Expect(!text.empty() && limit > 0 && limit <= 256,
         "acceptance trace requires a prompt and 1..256 output tokens");
  std::string rendered = text;
  if (const auto* raw = request.find("raw");
      raw == nullptr || !raw->as_bool()) {
    const std::vector<superroc::tokenization::ChatMessage> messages{
        {superroc::tokenization::ChatRole::kSystem,
         "You are a helpful, respectful, and honest assistant.", "", ""},
        {superroc::tokenization::ChatRole::kUser, text, "", ""},
    };
    const auto chat = superroc::tokenization::QwenChatTemplate::Render(
        messages, {.add_generation_prompt = true, .enable_thinking = false});
    Expect(chat.has_value(), "render acceptance trace prompt");
    rendered = *chat;
  }
  const auto& tokenizer = target_model->GetTokenizer();
  const auto prompt = tokenizer.Encode(rendered);
  Expect(prompt.size() + limit < 2048, "bounded acceptance trace context");
  std::string error;
  auto executor =
      superroc::hip::QwenGpuExecutor::Create(target_model, &error, 2048);
  Expect(executor != nullptr, error);
  superroc::models::GenerationOptions generation;
  generation.max_new_tokens = limit;
  const auto reference = executor->Generate(prompt, generation);
  Expect(!reference.empty(),
         "acceptance trace needs a nonempty AR continuation");
  auto backend = superroc::hip::QwenDFlashGpuDraftBackend::Create(
      draft_model, {.max_context = 2048, .max_draft_tokens = 7}, &error);
  Expect(backend != nullptr, error);
  auto* inspect = backend.get();
  superroc::speculative::SpeculativeVerifier verifier(
      *executor, std::move(backend),
      {.max_draft_tokens = 7,
       .initial_draft_tokens = 7,
       .enable_adaptive_draft_length = false,
       .use_batched_verification = true});
  Token current = verifier.Prime(prompt);
  auto sequence = prompt;
  sequence.push_back(current);
  std::vector<Token> output{current};
  auto rows = Value::array();
  while (output.size() < limit) {
    const auto budget = static_cast<std::uint32_t>(limit - output.size());
    // Observe the exact next proposal without advancing its logical state.
    const auto saved = inspect->Snapshot();
    const auto proposed = inspect->Propose(
        sequence, static_cast<std::uint32_t>(sequence.size() - 1),
        std::min(7U, budget - 1));
    inspect->RestoreSnapshot(*saved);
    const auto step = verifier.VerifyStep(
        sequence, static_cast<std::uint32_t>(sequence.size() - 1), current,
        tokenizer.GetEosTokenId(), budget);
    Expect(step.draft_count == proposed.tokens.size(), "trace proposal replay");
    auto row = Value::object();
    row["offset"] = output.size();
    row["drafted"] = step.draft_count;
    row["accepted"] = step.accepted_count;
    row["proposed"] = tokenizer.Decode(proposed.tokens);
    row["emitted"] = tokenizer.Decode(step.emitted_tokens);
    if (step.accepted_count < proposed.tokens.size()) {
      row["rejected"] = tokenizer.Decode(
          std::span(proposed.tokens).subspan(step.accepted_count, 1));
      row["correction"] = tokenizer.Decode(
          std::span(step.emitted_tokens).subspan(step.accepted_count, 1));
    }
    rows.push_back(std::move(row));
    for (std::size_t index = 0; index < step.emitted_tokens.size(); ++index) {
      if (step.hit_eos && index + 1 == step.emitted_tokens.size())
        break;
      const auto token = step.emitted_tokens[index];
      output.push_back(token);
      sequence.push_back(token);
    }
    if (step.hit_eos)
      break;
    current = step.next_token;
  }
  Expect(output == reference, "acceptance trace must reproduce every AR ID");
  auto document = Value::object();
  document["request"] = request;
  document["completion"] = tokenizer.Decode(output);
  document["tokens"] = output.size();
  document["exact_ar"] = true;
  document["steps"] = std::move(rows);
  std::ofstream file(output_path);
  file << document.dump() << '\n';
  Expect(file.good(), "write acceptance trace");
}

// Prints the drafter's memory claim beside the device memory it takes, for
// one session at an 8K context, and for snapshots of several sizes the
// device bytes they hold beside their payload (async injection on where the
// backend turns it on). Report only: no expectation.
void ReportDrafterMemory(
    const std::shared_ptr<const superroc::hip::QwenDFlashGpuModel>&
        draft_model) {
  using superroc::hip::QwenDFlashGpuExecutor;
  constexpr std::uint32_t kContext = 8192;
  const auto free_bytes = [] {
    (void)hipDeviceSynchronize();
    std::size_t free = 0;
    std::size_t total = 0;
    (void)hipMemGetInfo(&free, &total);
    return static_cast<long long>(free);
  };
  const bool async = QwenDFlashGpuExecutor::UsesAsyncInjection(*draft_model);
  const auto estimate =
      QwenDFlashGpuExecutor::EstimateMemoryUsage(*draft_model, kContext);
  std::string error;
  const auto before = free_bytes();
  auto executor = QwenDFlashGpuExecutor::Create(draft_model, kContext, &error);
  Expect(executor != nullptr, error);
  if (async)
    executor->EnableAsyncInjection();
  const auto after = free_bytes();
  const auto usage = executor->GetMemoryUsage();
  std::cout << "memory-report async=" << async << " context=" << kContext
            << " estimate_state=" << estimate.request_state_bytes
            << " estimate_scratch=" << estimate.temporary_scratch_bytes
            << " estimate_total="
            << estimate.request_state_bytes + estimate.temporary_scratch_bytes
            << " measured_state=" << usage.request_state_bytes
            << " measured_scratch=" << usage.temporary_scratch_bytes
            << " device_taken=" << before - after << "\n";
  const auto width = executor->GetTargetFeaturesSize();
  const auto window = draft_model->GetDFlashConfig().sliding_window;
  executor.reset();
  for (const std::uint32_t rows :
       {window / 4, window / 2, window / 2 + 512, window - 1, window}) {
    auto session = QwenDFlashGpuExecutor::Create(draft_model, kContext, &error);
    Expect(session != nullptr, error);
    if (async)
      session->EnableAsyncInjection();
    const std::vector<float> features(static_cast<std::size_t>(rows) * width,
                                      0.01F);
    for (std::uint32_t at = 0; at < rows; at += 256) {
      const auto count = std::min<std::uint32_t>(256, rows - at);
      Expect(session->InjectTargetContext(
                 std::span(features).subspan(
                     static_cast<std::size_t>(at) * width,
                     static_cast<std::size_t>(count) * width),
                 at, count),
             "memory report injection");
    }
    const auto pre = free_bytes();
    auto snapshot = session->SaveSnapshot();
    (void)free_bytes();
    // The spare pair is refilled from a background thread.
    std::this_thread::sleep_for(std::chrono::seconds(2));
    const auto post = free_bytes();
    std::cout << "memory-report snapshot rows=" << rows
              << " payload=" << snapshot->PayloadBytes()
              << " device_taken=" << pre - post << "\n";
  }
}

}  // namespace

int main(int argc, const char* const* argv) {
  try {
    TestLengthController();
    const char* base_path =
        argc > 1 ? argv[1] : ::superroc::core::GetEnv("SUPERROC_QWEN27B_MODEL");
    const char* draft_path =
        argc > 2 ? argv[2]
                 : ::superroc::core::GetEnv("SUPERROC_QWEN27B_DFLASH_MODEL");
    if (base_path == nullptr || draft_path == nullptr) {
      std::cout << "qwen_dflash_gpu_test: skipped "
                   "(pass base and DFlash GGUF paths)\n";
      return kSkipped;
    }

    std::string error;
    auto base_owner = superroc::core::GgufReader::OpenFile(base_path, &error);
    Expect(base_owner != nullptr, error);
    auto dflash_owner =
        superroc::core::GgufReader::OpenFile(draft_path, &error);
    Expect(dflash_owner != nullptr, error);

    std::shared_ptr<const superroc::core::GgufReader> base_reader(
        std::move(base_owner));
    std::shared_ptr<const superroc::core::GgufReader> dflash_reader(
        std::move(dflash_owner));

    auto target_model =
        superroc::hip::QwenGpuModel::CreateFromGguf(base_reader, &error);
    Expect(target_model != nullptr, error);

    auto dflash_model = superroc::hip::QwenDFlashGpuModel::Create(
        dflash_reader, target_model, &error);
    Expect(dflash_model != nullptr, error);

    if (argc == 5 && std::string_view(argv[3]) == "--trace") {
      CaptureReferenceTrace(target_model, dflash_model, argv[4]);
      return 0;
    }
    if (argc == 6 && std::string_view(argv[3]) == "--acceptance-trace") {
      CaptureAcceptanceTrace(target_model, dflash_model, argv[4], argv[5]);
      return 0;
    }
    if (argc == 4 && std::string_view(argv[3]) == "--memory-report") {
      ReportDrafterMemory(dflash_model);
      return 0;
    }
    TestConcurrentBlocks(target_model, dflash_model);
    if (argc == 4 && std::string_view(argv[3]) == "--concurrency-only")
      return 0;

    superroc::hip::QwenDFlashGpuDraftConfig config{
        .max_context = 512,
        .max_draft_tokens = 8,
        .policy = superroc::speculative::DFlashDraftPolicy::kAdaptive,
    };
    auto backend = superroc::hip::QwenDFlashGpuDraftBackend::Create(
        dflash_model, config, &error);
    Expect(backend != nullptr, error);

    Expect(backend->RequiresTargetHiddenStates(), "RequiresTargetHiddenStates");
    Expect(backend->Name() == "QwenDFlashGpuDraftBackend", "Name matches");

    const std::size_t feature_width =
        dflash_model->GetDFlashConfig().target_layer_ids.size() *
        target_model->GetConfig().hidden_size;
    Expect(feature_width > 0, "DFlash target feature width");
    const std::vector<superroc::tokenization::TokenId> prompt = {1, 2, 3};
    std::vector<float> prompt_features(prompt.size() * feature_width);
    for (std::size_t index = 0; index < prompt_features.size(); ++index) {
      prompt_features[index] =
          static_cast<float>(static_cast<int>(index % 31U) - 15) / 128.0F;
    }
    Expect(backend->PrimeTargetContext({
               .prompt_tokens = prompt,
               .prompt_hidden_states = prompt_features,
               .hidden_size = feature_width,
               .first_token = 4,
           }),
           "DFlash persistent source prime");
    std::vector<float> pending_features(feature_width);
    for (std::size_t index = 0; index < pending_features.size(); ++index) {
      pending_features[index] =
          static_cast<float>(static_cast<int>(index % 17U) - 8) / 64.0F;
    }
    backend->UpdateTargetHidden(pending_features);

    auto snapshot = backend->Snapshot();
    const std::size_t persistent_bytes = snapshot->PersistentPayloadBytes();
    std::vector<std::uint8_t> payload(persistent_bytes, 0xA5);
    Expect(snapshot->SerializePersistent(payload) == persistent_bytes,
           "DFlash persistent serializer byte count");
    std::vector<std::uint8_t> overwritten(persistent_bytes, 0x5A);
    Expect(snapshot->SerializePersistent(overwritten) == persistent_bytes &&
               overwritten == payload,
           "DFlash persistent snapshot depends on previous destination bytes");

    auto corrupt_backend = superroc::hip::QwenDFlashGpuDraftBackend::Create(
        dflash_model, config, &error);
    Expect(corrupt_backend != nullptr, error);
    auto corrupt_payload = payload;
    corrupt_payload.front() ^= 0xFFU;
    bool rejected_corruption = false;
    try {
      corrupt_backend->RestorePersistentSnapshot(corrupt_payload);
    } catch (const std::invalid_argument&) {
      rejected_corruption = true;
    }
    Expect(rejected_corruption,
           "DFlash persistent restore rejects a malformed header");

    auto restored = superroc::hip::QwenDFlashGpuDraftBackend::Create(
        dflash_model, config, &error);
    Expect(restored != nullptr, error);
    restored->RestorePersistentSnapshot(payload);

    const std::vector<superroc::tokenization::TokenId> continued_prompt = {
        1, 2, 3, 4};
    const auto uninterrupted =
        backend->Propose(continued_prompt, continued_prompt.size(), 4);
    const auto restarted =
        restored->Propose(continued_prompt, continued_prompt.size(), 4);
    Expect(restarted.tokens == uninterrupted.tokens,
           "DFlash persistent restore preserves exact draft proposals");

    // A copied round hands over its rows in one append. A cancelled request
    // drops them like those of a drafted round and drafts as if they had never
    // come.
    auto copied = superroc::hip::QwenDFlashGpuDraftBackend::Create(
        dflash_model, config, &error);
    Expect(copied != nullptr, error);
    copied->RestorePersistentSnapshot(payload);
    const std::vector<superroc::tokenization::TokenId> copied_tokens{4, 5};
    std::vector<float> copied_features(pending_features);
    copied_features.insert(copied_features.end(), pending_features.rbegin(),
                           pending_features.rend());
    Expect(copied->AppendTargetContext({.prompt_tokens = copied_tokens,
                                        .prompt_hidden_states = copied_features,
                                        .hidden_size = feature_width,
                                        .first_token = 6,
                                        .verified_rows = true},
                                       4),
           "append the rows of a copied round");
    Expect(copied->TargetContextPosition() == 6,
           "the rows of a copied round count as history");
    copied->DiscardPendingTargetContext(4);
    Expect(
        copied->Propose(continued_prompt, continued_prompt.size(), 4).tokens ==
            uninterrupted.tokens,
        "a cancelled copied round leaves the draft where it was");

    // A round of its own drafts, and in the same pass a token that a grammar
    // fixed after them: a cancelled request drops the rows of both.
    const auto one_round = [&](bool fixed_token) {
      auto drafter = superroc::hip::QwenDFlashGpuDraftBackend::Create(
          dflash_model, config, &error);
      Expect(drafter != nullptr, error);
      drafter->RestorePersistentSnapshot(payload);
      const auto drafts =
          drafter->Propose(continued_prompt, continued_prompt.size(), 4).tokens;
      Expect(!drafts.empty(), "the round has a draft to accept");
      drafter->UpdateTargetHidden(pending_features);
      drafter->UpdateTargetHidden(pending_features);
      drafter->AcceptFeedback(std::span(drafts).first(1), 7);
      if (fixed_token) {
        const std::vector<superroc::tokenization::TokenId> fixed{7};
        Expect(drafter->AppendTargetContext(
                   {.prompt_tokens = fixed,
                    .prompt_hidden_states = pending_features,
                    .hidden_size = feature_width,
                    .first_token = 8,
                    .verified_rows = true,
                    .same_pass = true},
                   6),
               "append the row of a fixed token");
        Expect(drafter->TargetContextPosition() == 7,
               "the row of a fixed token counts as history");
      }
      drafter->DiscardPendingTargetContext(4);
      return drafter->Propose(continued_prompt, continued_prompt.size(), 4)
          .tokens;
    };
    Expect(
        one_round(true) == one_round(false),
        "a cancelled round leaves the draft where it was, fixed text or not");
    backend->AcceptFeedback(
        {}, uninterrupted.tokens.empty() ? 0 : uninterrupted.tokens.front());
    restored->AcceptFeedback(
        {}, restarted.tokens.empty() ? 0 : restarted.tokens.front());

    // Learn from another rejection, then compare both snapshot forms with a
    // sampled continuation. A reset-on-restore bug would change the block size,
    // the proposal distribution and the RNG frontier.
    backend->UpdateTargetHidden(pending_features);
    const std::vector<superroc::tokenization::TokenId> next_prompt{1, 2, 3, 4,
                                                                   5};
    const auto rejected = backend->Propose(next_prompt, next_prompt.size(), 7);
    Expect(!rejected.tokens.empty(), "adaptive controller continues drafting");
    backend->AcceptFeedback({}, 6);
    backend->UpdateTargetHidden(pending_features);
    const auto learned = backend->Snapshot();
    std::vector<std::uint8_t> learned_payload(
        learned->PersistentPayloadBytes());
    Expect(
        learned->SerializePersistent(learned_payload) == learned_payload.size(),
        "serialize learned controller state");
    const auto persistent_bytes_for =
        [](const superroc::hip::QwenDFlashGpuDraftBackend& source) {
          const auto saved = source.Snapshot();
          std::vector<std::uint8_t> bytes(saved->PersistentPayloadBytes());
          Expect(saved->SerializePersistent(bytes) == bytes.size(),
                 "serialize complete controller snapshot");
          return bytes;
        };
    const std::vector<superroc::tokenization::TokenId> final_prompt{1, 2, 3,
                                                                    4, 5, 6};
    std::uint64_t source_rng = 73;
    const auto expected = backend->ProposeSampled(
        final_prompt, final_prompt.size(), 7, 0.8F, &source_rng);
    Expect(!expected.tokens.empty(),
           "learned adaptive controller continues sampled drafting");
    for (const bool persistent : {false, true}) {
      if (persistent)
        restored->RestorePersistentSnapshot(learned_payload);
      else
        restored->RestoreSnapshot(*learned);
      Expect(persistent_bytes_for(*restored) == learned_payload,
             "both snapshot forms preserve every controller state byte");
      std::uint64_t replay_rng = 73;
      const auto replayed = restored->ProposeSampled(
          final_prompt, final_prompt.size(), 7, 0.8F, &replay_rng);
      Expect(replayed.tokens == expected.tokens &&
                 replayed.candidate_ids == expected.candidate_ids &&
                 replayed.candidate_probabilities ==
                     expected.candidate_probabilities &&
                 replay_rng == source_rng,
             "controller snapshots preserve sampled proposals and RNG state");
      restored->AcceptFeedback({}, 7);
    }

    restored->RestoreSnapshot(*learned);
    restored->BeginRequest();
    std::uint64_t reused_rng = 73;
    const auto reused = restored->ProposeSampled(
        final_prompt, final_prompt.size(), 7, 0.8F, &reused_rng);
    auto cold = superroc::hip::QwenDFlashGpuDraftBackend::Create(
        dflash_model, config, &error);
    Expect(cold != nullptr, error);
    auto complete_features = prompt_features;
    for (int row = 0; row < 3; ++row)
      complete_features.insert(complete_features.end(),
                               pending_features.begin(),
                               pending_features.end());
    Expect(cold->PrimeTargetContext({
               .prompt_tokens = final_prompt,
               .prompt_hidden_states = complete_features,
               .hidden_size = feature_width,
               .first_token = 7,
           }),
           "prime cold reference for reused request");
    std::uint64_t cold_rng = 73;
    const auto cold_proposal = cold->ProposeSampled(
        final_prompt, final_prompt.size(), 7, 0.8F, &cold_rng);
    Expect(reused.tokens == cold_proposal.tokens &&
               reused.candidate_ids == cold_proposal.candidate_ids &&
               reused.candidate_probabilities ==
                   cold_proposal.candidate_probabilities &&
               reused_rng == cold_rng,
           "new cached requests reproduce cold proposals and RNG state");
    restored->AcceptFeedback({}, 7);
    cold->AcceptFeedback({}, 7);
    Expect(persistent_bytes_for(*restored) == persistent_bytes_for(*cold),
           "new cached requests retain the same future policy and model state");

    // A large logical context must not reserve or serialize expired history.
    // Restore at the window boundary, overwrite wrapped slots, and replay.
    const auto window = dflash_model->GetDFlashConfig().sliding_window;
    const auto capacity = std::min<std::uint32_t>(
        262144, dflash_model->GetConfig().context_length);
    auto executor = superroc::hip::QwenDFlashGpuExecutor::Create(
        dflash_model, capacity, &error);
    Expect(executor != nullptr, error);
    const auto& draft_config = dflash_model->GetConfig();
    const std::size_t expected_history_bytes =
        2ULL * dflash_model->GetDFlashConfig().num_layers * window *
        draft_config.num_key_value_heads * draft_config.head_dim *
        sizeof(float);
    Expect(executor->StateBytes() == expected_history_bytes,
           "draft history allocation is bounded by its attention window");
    // A full scratch chunk expires, with an uneven final chunk.
    const auto tail_tokens = 263U;
    const auto context_tokens = window + tail_tokens;
    std::vector<float> features(context_tokens * feature_width);
    for (std::size_t index = 0; index < features.size(); ++index) {
      features[index] =
          static_cast<float>(static_cast<int>(index % 37U) - 18) / 128.0F;
    }
    const std::span<const float> rows(features);
    Expect(executor->InjectTargetContext(rows.first(window * feature_width), 0,
                                         window),
           "inject through window boundary");
    auto boundary = executor->SaveSnapshot();
    Expect(executor->InjectTargetContext(rows.subspan(window * feature_width),
                                         window, tail_tokens),
           "inject across ring wrap");
    auto wrapped = executor->SaveSnapshot();
    Expect(wrapped->PayloadBytes() == expected_history_bytes,
           "snapshot excludes expired history");
    std::vector<std::uint8_t> wrapped_payload(
        wrapped->PersistentPayloadBytes());
    Expect(
        wrapped->SerializePersistent(wrapped_payload) == wrapped_payload.size(),
        "serialize wrapped history");
    std::vector<float> confidences;
    const auto wrapped_proposal =
        executor->ForwardBlock(4, context_tokens, 4, 0.0F, {}, &confidences);
    executor->RestoreSnapshot(*boundary);
    Expect(executor->InjectTargetContext(rows.subspan(window * feature_width),
                                         window, tail_tokens),
           "replay after in-memory restore");
    auto replay = executor->SaveSnapshot();
    std::vector<std::uint8_t> replay_payload(replay->PersistentPayloadBytes());
    Expect(replay->SerializePersistent(replay_payload) == replay_payload.size(),
           "serialize replayed history");
    Expect(replay_payload == wrapped_payload,
           "wrapped KV replay is byte exact");
    executor->Reset();
    Expect(executor->InjectTargetContext(rows, 0, context_tokens),
           "inject a prompt with expired chunks");
    auto complete = executor->SaveSnapshot();
    std::vector<std::uint8_t> complete_payload(
        complete->PersistentPayloadBytes());
    Expect(
        complete->SerializePersistent(complete_payload) ==
                complete_payload.size() &&
            complete_payload == wrapped_payload,
        "skipping expired chunks preserves the complete history byte for byte");
    // Shared projection must preserve each ring when a chunk crosses its end.
    auto peer = superroc::hip::QwenDFlashGpuExecutor::Create(dflash_model,
                                                             capacity, &error);
    Expect(peer != nullptr, error);
    const auto crossing_position = window - 3U;
    executor->Reset();
    Expect(executor->InjectTargetContext(
               rows.first(crossing_position * feature_width), 0,
               crossing_position),
           "prime a context immediately before ring wrap");
    const auto crossing = executor->SaveSnapshot();
    peer->RestoreSnapshot(*crossing);
    const std::array<superroc::hip::QwenDFlashContextRequest, 2>
        crossing_requests{{{executor.get(),
                            rows.subspan(crossing_position * feature_width,
                                         10U * feature_width),
                            crossing_position,
                            {}},
                           {peer.get(),
                            rows.subspan(crossing_position * feature_width,
                                         13U * feature_width),
                            crossing_position,
                            {}}}};
    const auto serialize =
        [](const superroc::hip::QwenDFlashGpuExecutor& value) {
          const auto snapshot = value.SaveSnapshot();
          std::vector<std::uint8_t> bytes(snapshot->PersistentPayloadBytes());
          Expect(snapshot->SerializePersistent(bytes) == bytes.size(),
                 "serialize shared ring history");
          return bytes;
        };
    std::array<std::vector<std::uint8_t>, 2> crossing_payloads;
    for (std::size_t index = 0; index < crossing_requests.size(); ++index) {
      const auto& request = crossing_requests[index];
      Expect(request.executor->InjectTargetContext(
                 request.features, request.position,
                 request.features.size() / feature_width),
             "scalar reference across ring wrap");
      crossing_payloads[index] = serialize(*request.executor);
      request.executor->RestoreSnapshot(*crossing);
    }
    superroc::hip::QwenDFlashGpuExecutor::InjectTargetContextBatch(
        crossing_requests);
    for (std::size_t index = 0; index < crossing_requests.size(); ++index) {
      Expect(serialize(*crossing_requests[index].executor) ==
                 crossing_payloads[index],
             "shared context is byte exact across private ring boundaries");
    }
    executor->Reset();
    executor->RestorePersistentSnapshot(wrapped_payload);
    std::vector<float> replay_confidences;
    Expect(executor->ForwardBlock(4, context_tokens, 4, 0.0F, {},
                                  &replay_confidences) == wrapped_proposal &&
               confidences == replay_confidences,
           "persistent ring restore preserves proposals and confidence");
    // Asking for a whole block of drafts yields at most block_size - 1: the
    // last slot would land on the first confidence.
    const auto block_size = dflash_model->GetDFlashConfig().block_size;
    std::vector<float> capped_confidences;
    const auto capped = executor->ForwardBlock(4, context_tokens, block_size,
                                               0.0F, {}, &capped_confidences);
    Expect(capped.size() < block_size &&
               capped_confidences.size() == capped.size() &&
               std::all_of(capped_confidences.begin(), capped_confidences.end(),
                           [&](float value) {
                             // A greedy pick has at least 1 / vocab mass.
                             return std::isfinite(value) &&
                                    value * static_cast<float>(
                                                draft_config.vocab_size) >=
                                        1.0F;
                           }),
           "a full-block request drafts at most block_size - 1 tokens with "
           "intact confidences");
    Expect(!executor->InjectTargetContext({}, capacity + 1, 0),
           "reject out-of-range injection");
    std::cout << "draft context=" << capacity
              << " history_bytes=" << executor->StateBytes()
              << " snapshot_bytes=" << wrapped->PayloadBytes() << '\n';

    std::cout << "qwen_dflash_gpu_test: ALL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "DFlash GPU test exception: " << ex.what() << '\n';
    return 1;
  }
}
