// raon1_dflash_bench -- DFlash speculative decoding on the Raon-1 mini GPU
// engine.
//
// For every prompt of a JSON-lines file ({"id", "messages"}) this runs two
// greedy continuations of --max-tokens tokens on the same resident target:
//   plain   the batched prompt pass (Model::Prefill) then the decode step;
//   dflash  SpeculativeVerifier with Raon1GpuSpeculativeTarget and the Q8_0
//           DFlash drafter (QwenDFlashGpuDraftBackend), block 8: up to three
//           drafted tokens per round, greedy.
// It reports the texts/ids, decode tokens/s of both, the acceptance rate and
// the per-round verification cost against one plain decode step, and (last,
// once the measured runs are over) the first round's drafted ids on --probe.
//
// Usage:
//   raon1_dflash_bench <model.gguf> --draft FILE --prompts FILE --tag TAG
//                      --out DIR [--max-tokens 256] [--context-pad TOKENS]
//                      [--probe 2]
//
// --context-pad repeats the question up to a context length. That is for the
// cost of a step or a check at that length, not for the drafter's gain.
//
// Needs the GPU: build with ENGINE_ENABLE_HIP and run it on a free GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"
#include "src/models/raon1/engine.hpp"
#include "src/models/raon1/raon1_spec_target.hpp"

namespace raon1 = superroc::models::raon1;
namespace chat = superroc::models::raon1::chat;
namespace hip = superroc::hip;
namespace sampling = superroc::sampling;
namespace spec = superroc::speculative;
namespace tok = superroc::tokenization;

namespace {

int Fail(const std::string& what) {
  std::fprintf(stderr, "raon1_dflash_bench: %s\n", what.c_str());
  return 1;
}

double NowSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string ReadFileText(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  std::string out((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>());
  return in.bad() ? std::string() : out;
}

struct Prompt {
  int id{0};
  std::string text;
};

bool LoadPrompts(const std::string& path, std::vector<Prompt>* out) {
  const std::string text = ReadFileText(path);
  if (text.empty()) {
    return false;
  }
  std::size_t begin = 0;
  while (begin < text.size()) {
    std::size_t end = text.find('\n', begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    std::string line = text.substr(begin, end - begin);
    begin = end + 1;
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const superroc::json::Value v = superroc::json::parse(line);
    Prompt p;
    p.id = static_cast<int>(v.member_size("id", 0));
    const auto* msgs = v.find("messages");
    if (msgs == nullptr || !msgs->is_array()) {
      return false;
    }
    for (std::size_t i = msgs->items().size(); i-- > 0;) {
      const superroc::json::Value& m = msgs->items()[i];
      const auto* content = m.find("content");
      if (content == nullptr || !content->is_string()) {
        continue;
      }
      const std::string role = m.member_str("role");
      if (!role.empty() && role != "user") {
        continue;
      }
      p.text = content->str();
      break;
    }
    if (p.text.empty()) {
      return false;
    }
    out->push_back(p);
  }
  return !out->empty();
}

std::string IdList(const std::vector<tok::TokenId>& ids) {
  std::string out;
  for (const auto id : ids) {
    out += std::to_string(id);
    out += ' ';
  }
  if (!out.empty()) {
    out.pop_back();
  }
  return out;
}

std::string DecodeAll(const tok::QwenTokenizer& tokenizer,
                      const std::vector<tok::TokenId>& ids) {
  return tokenizer.Decode(ids);
}

bool WriteText(const std::string& path, const std::string& text) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    return false;
  }
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  return std::fclose(f) == 0 && ok;
}

bool WriteIds(const std::string& path, const std::vector<tok::TokenId>& ids) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (f == nullptr) {
    return false;
  }
  for (const auto id : ids) {
    std::fprintf(f, "%u\n", static_cast<unsigned>(id));
  }
  return std::fclose(f) == 0;
}

/// One greedy continuation.
struct StreamResult {
  std::vector<tok::TokenId> ids;
  std::string text;
  bool stopped{false};
  bool failed{false};
  /// Decode wall time (every plain step / every speculative round; the
  /// prompt pass and Prime are reported apart).
  double seconds{0.0};
  double prompt_seconds{0.0};
  std::uint64_t steps{0};
  std::uint64_t rounds{0};
};

/// Plain greedy: the batched prompt pass, then one decode step per token.
StreamResult RunPlain(superroc::models::raon1::Session& session,
                      const std::vector<tok::TokenId>& prompt,
                      std::uint32_t max_tokens,
                      const tok::QwenTokenizer& tokenizer, tok::TokenId eos,
                      std::string* error) {
  StreamResult r;
  session.Reset();
  const std::vector<std::int32_t> prompt_ids(prompt.begin(), prompt.end());
  const double prompt_start = NowSeconds();
  if (!session.EvaluateBatch(prompt_ids, error)) {
    r.failed = true;
    return r;
  }
  r.prompt_seconds = NowSeconds() - prompt_start;
  // Stop-token and length handling mirrors SpeculativeVerifier::Generate: a
  // stop token is never appended, and nothing is decoded after the last
  // emitted token, so both continuations feed the target the same rows.
  for (std::uint32_t n = 0; n < max_tokens; ++n) {
    const tok::TokenId id = static_cast<tok::TokenId>(session.Argmax());
    if (id == eos || tokenizer.IsStopToken(id)) {
      r.stopped = true;
      break;
    }
    r.ids.push_back(id);
    if (r.ids.size() >= max_tokens) {
      break;
    }
    const double step_start = NowSeconds();
    if (!session.Evaluate(static_cast<std::int32_t>(id), error)) {
      r.failed = true;
      return r;
    }
    r.seconds += NowSeconds() - step_start;
    ++r.steps;
  }
  r.text = DecodeAll(tokenizer, r.ids);
  return r;
}

struct DflashRun {
  StreamResult stream;
  double prime_seconds{0.0};
  std::size_t drafted{0};
  std::size_t accepted{0};
  std::size_t rounds{0};
  /// Rounds whose proposal the confidence gate emptied (a plain decode step).
  std::size_t empty_rounds{0};
};

/// Greedy speculative generation: Prime, then VerifyStep rounds. Mirrors
/// SpeculativeVerifier::Generate's loop so the per-round cost is visible.
DflashRun RunDflash(spec::SpeculativeVerifier& verifier,
                    raon1::Raon1GpuSpeculativeTarget& target,
                    const std::vector<tok::TokenId>& prompt,
                    std::uint32_t max_tokens,
                    const tok::QwenTokenizer& tokenizer, tok::TokenId eos,
                    std::string* error) {
  DflashRun run;
  StreamResult& r = run.stream;
  const double prime_start = NowSeconds();
  tok::TokenId first = 0;
  try {
    first = verifier.Prime(prompt);
  } catch (const std::exception& ex) {
    *error = ex.what();
    r.failed = true;
    return run;
  }
  run.prime_seconds = NowSeconds() - prime_start;
  sampling::SamplingConfig config;  // temperature 0: raw argmax
  sampling::SamplerState sampler(config, prompt);
  try {
    if (!sampler.CanSelectArgmax(first)) {
      first = target.SampleLastLogits(sampler);
    }
  } catch (const std::exception& ex) {
    *error = ex.what();
    r.failed = true;
    return run;
  }
  if (max_tokens == 0 || first == eos || tokenizer.IsStopToken(first)) {
    return run;
  }
  std::vector<tok::TokenId> seq(prompt.begin(), prompt.end());
  seq.push_back(first);
  std::uint32_t cur_pos = static_cast<std::uint32_t>(prompt.size());
  tok::TokenId next = first;
  r.ids.push_back(first);
  sampler.Accept(first);
  while (r.ids.size() < max_tokens) {
    const std::size_t remaining = max_tokens - r.ids.size();
    const auto budget = static_cast<std::uint32_t>(
        std::min<std::size_t>(remaining, 0xFFFFFFFFU));
    spec::SpeculativeVerifier::StepResult step;
    const double round_start = NowSeconds();
    try {
      step = verifier.VerifyStep(seq, cur_pos, next, eos, budget, sampler);
    } catch (const std::exception& ex) {
      *error = ex.what();
      r.failed = true;
      return run;
    }
    r.seconds += NowSeconds() - round_start;
    ++r.rounds;
    // A confidence-gated proposal can be empty: that round is one plain step.
    if (step.draft_count == 0U) {
      ++run.empty_rounds;
    }
    bool stop = false;
    for (const auto token : step.emitted_tokens) {
      if (token == eos || tokenizer.IsStopToken(token)) {
        stop = true;
        break;
      }
      r.ids.push_back(token);
      sampler.Accept(token);
      seq.push_back(token);
      ++cur_pos;
      if (r.ids.size() >= max_tokens) {
        stop = true;
        break;
      }
    }
    if (stop || step.hit_eos) {
      break;
    }
    next = step.next_token;
  }
  const auto& stats = verifier.GetStats();
  run.drafted = stats.total_draft_tokens;
  run.accepted = stats.total_accepted_tokens;
  run.rounds = stats.total_verification_steps;
  r.text = DecodeAll(tokenizer, r.ids);
  return run;
}

std::string FirstDiff(const std::vector<tok::TokenId>& left,
                      const std::vector<tok::TokenId>& right) {
  const std::size_t n = std::min(left.size(), right.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (left[i] != right[i]) {
      return "token " + std::to_string(i) + ": plain " +
             std::to_string(left[i]) + " dflash " + std::to_string(right[i]);
    }
  }
  if (left.size() != right.size()) {
    return "length " + std::to_string(left.size()) + " vs " +
           std::to_string(right.size());
  }
  return "none";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: raon1_dflash_bench <model.gguf> --draft FILE "
                 "--prompts FILE --tag TAG --out DIR [--max-tokens 256] "
                 "[--max-draft 3] [--max-ctx 4096] "
                 "[--section-profile CONTEXT_TOKENS] "
                 "[--context-pad TOKENS] [--probe 2]\n");
    return 2;
  }
  const std::string model_path = argv[1];
  std::string draft_path;
  std::string prompts_file;
  std::string tag = "run";
  std::string out_dir;
  std::uint32_t max_tokens = 256;
  std::uint32_t max_draft = 3;
  std::uint32_t section_profile = 0;
  std::uint32_t context_pad = 0;
  std::uint32_t max_ctx = 4096;
  int probe_id = 2;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "raon1_dflash_bench: %s needs a value\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--draft") {
      draft_path = next("--draft");
    } else if (arg == "--prompts") {
      prompts_file = next("--prompts");
    } else if (arg == "--tag") {
      tag = next("--tag");
    } else if (arg == "--out") {
      out_dir = next("--out");
    } else if (arg == "--max-tokens") {
      max_tokens = static_cast<std::uint32_t>(
          std::strtoul(next("--max-tokens").c_str(), nullptr, 10));
    } else if (arg == "--max-draft") {
      max_draft = static_cast<std::uint32_t>(
          std::strtoul(next("--max-draft").c_str(), nullptr, 10));
    } else if (arg == "--max-ctx") {
      max_ctx = static_cast<std::uint32_t>(
          std::strtoul(next("--max-ctx").c_str(), nullptr, 10));
    } else if (arg == "--section-profile") {
      section_profile = static_cast<std::uint32_t>(
          std::strtoul(next("--section-profile").c_str(), nullptr, 10));
    } else if (arg == "--context-pad") {
      context_pad = static_cast<std::uint32_t>(
          std::strtoul(next("--context-pad").c_str(), nullptr, 10));
    } else if (arg == "--probe") {
      probe_id =
          static_cast<int>(std::strtol(next("--probe").c_str(), nullptr, 10));
    } else {
      std::fprintf(stderr, "raon1_dflash_bench: unknown option %s\n",
                   arg.c_str());
      return 2;
    }
  }
  if (draft_path.empty() || prompts_file.empty() || out_dir.empty()) {
    return Fail("--draft, --prompts and --out are required");
  }
  // The plain prompt pass is the same batched walk the target's Prime runs.
  ::setenv("SUPERROC_RAON_BATCHED_PREFILL", "1", 1);

  std::vector<Prompt> prompts;
  if (!LoadPrompts(prompts_file, &prompts)) {
    return Fail("cannot read prompts from " + prompts_file);
  }

  std::string error;
  auto target_reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (!target_reader) {
    return Fail("cannot open " + model_path + ": " + error);
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*target_reader, &error);
  if (!tokenizer) {
    return Fail("cannot build the tokenizer: " + error);
  }
  tok::TokenizerOptions topt;
  topt.parse_special_tokens = true;
  const tok::TokenId eos = tokenizer->GetEosTokenId();

  const double load_start = NowSeconds();
  raon1::ModelOptions mopts;
  mopts.backend = raon1::BackendKind::kRocm;
  auto model = raon1::Model::Load(model_path, mopts, &error);
  if (!model) {
    return Fail(error);
  }
  auto session = model->CreateSession(
      superroc::core::SessionMode::kAutoregressive, max_ctx, &error);
  if (!session) {
    return Fail(error);
  }

  auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (!draft_reader) {
    return Fail("cannot open " + draft_path + ": " + error);
  }
  std::shared_ptr<const superroc::core::GgufReader> draft_reader_shared(
      std::move(draft_reader));
  std::shared_ptr<const superroc::core::GgufReader> target_reader_shared(
      std::move(target_reader));
  auto draft_model = hip::QwenDFlashGpuModel::CreateWithSharedTarget(
      std::move(draft_reader_shared), std::move(target_reader_shared), &error);
  if (!draft_model) {
    return Fail("cannot load the DFlash drafter: " + error);
  }
  hip::QwenDFlashGpuDraftConfig draft_config;
  draft_config.max_context = max_ctx;
  // The fork's greedy default: --spec-draft-n-max 3, block size 8. The bench
  // caps this through --max-draft; the block stays 8.
  draft_config.max_draft_tokens = max_draft;
  draft_config.policy = spec::DFlashDraftPolicy::kAdaptive;
  draft_config.flat_verify = false;
  auto draft =
      hip::QwenDFlashGpuDraftBackend::Create(draft_model, draft_config, &error);
  if (!draft) {
    return Fail("cannot build the DFlash draft backend: " + error);
  }
  spec::IDraftBackend* draft_ptr = draft.get();

  auto target = raon1::Raon1GpuSpeculativeTarget::Create(
      model, max_ctx, tokenizer.get(), &error);
  if (!target) {
    return Fail(error);
  }
  spec::SpeculativeOptions options;
  options.max_draft_tokens = max_draft;
  options.min_draft_tokens = 1;
  options.initial_draft_tokens = max_draft;
  options.enable_adaptive_draft_length = false;
  options.use_batched_verification = true;
  options.dflash_policy = spec::DFlashDraftPolicy::kAdaptive;
  spec::SpeculativeVerifier verifier(*target, std::move(draft), options);
  const double load_s = NowSeconds() - load_start;

  std::printf(
      "DFLASH_LOAD sec %.3f resident_bytes %zu state_bytes %zu drafter_bytes "
      "%zu max_tokens %u max_draft %u batched_verification 1\n",
      load_s, model->ResidentBytes(), session->AllocatedBytes(),
      draft_model->GetPackedWeightBytes(), max_tokens, max_draft);

  if (section_profile != 0) {
    // Device-synced section times of one ForwardVerificationChunk at
    // m = 2, 4, 8 rows on a 2K context (--section-profile 2048). Prompt 2's
    // ids are cycled to the requested length; the state is saved at that
    // frontier and restored before every m, so each chunk starts from the
    // same position. The engine prints one VERIFY_PROFILE line per chunk
    // (SUPERROC_RAON1_VERIFY_PROFILE=1 is set only around these calls).
    const std::string* source_text = &prompts.front().text;
    for (const auto& prompt : prompts) {
      if (prompt.id == probe_id) {
        source_text = &prompt.text;
        break;
      }
    }
    std::vector<chat::Message> messages{{"user", *source_text, ""}};
    chat::RenderOptions ropts;
    ropts.add_generation_prompt = true;
    ropts.enable_thinking = true;
    std::string chat_error;
    const auto rendered = chat::RenderChat(messages, ropts, &chat_error);
    if (!rendered.has_value()) {
      return Fail("chat template: " + chat_error);
    }
    const std::vector<tok::TokenId> base_ids =
        tokenizer->Encode(*rendered, topt);
    if (base_ids.empty()) {
      return Fail("section profile: empty prompt");
    }
    std::vector<tok::TokenId> context(section_profile);
    for (std::size_t i = 0; i < context.size(); ++i) {
      context[i] = base_ids[i % base_ids.size()];
    }
    const auto capture_layers = draft_model->GetDFlashConfig().target_layer_ids;
    try {
      target->SetPromptHiddenCapture(true, capture_layers);
      target->Reset();
      const double prime_start = NowSeconds();
      const tok::TokenId first = target->ForwardPromptBatch(context);
      const double prime_s = NowSeconds() - prime_start;
      std::printf(
          "SECTION_PROFILE context %u first %u prime_s %.3f layers %zu\n",
          section_profile, static_cast<unsigned>(first), prime_s,
          capture_layers.size());
      target->SaveState(section_profile);
      // Warm the attention scratch to the widest measured row count (8) so
      // the first measured chunk does not pay the one-time grow.
      {
        std::vector<tok::TokenId> warm(8);
        for (std::uint32_t j = 0; j < 8; ++j) {
          warm[j] = base_ids[j % base_ids.size()];
        }
        (void)target->ForwardVerificationChunk(warm, section_profile, true,
                                               false);
        target->RestoreState();
      }
      const std::uint32_t rows[3] = {2, 4, 8};
      for (const std::uint32_t m : rows) {
        target->RestoreState();
        std::vector<tok::TokenId> candidates(m);
        for (std::uint32_t j = 0; j < m; ++j) {
          candidates[j] = base_ids[(section_profile + j) % base_ids.size()];
        }
        ::setenv("SUPERROC_RAON1_VERIFY_PROFILE", "1", 1);
        const auto chunk = target->ForwardVerificationChunk(
            candidates, section_profile, true, false);
        ::unsetenv("SUPERROC_RAON1_VERIFY_PROFILE");
        std::printf("SECTION_M m %u predictions", m);
        for (const auto prediction : chunk.predictions) {
          std::printf(" %u", static_cast<unsigned>(prediction));
        }
        std::printf("\n");
        std::fflush(stdout);
        // The same chunk with no per-mark stream syncs, twice: the wall time
        // the profile's syncs inflate (one sync per mark dominates a section
        // with many small launches). The A/B verdict uses these; the
        // VERIFY_PROFILE split above only attributes it.
        for (int rep = 0; rep < 2; ++rep) {
          target->RestoreState();
          const double t0 = NowSeconds();
          (void)target->ForwardVerificationChunk(candidates, section_profile,
                                                 true, false);
          std::printf("CHUNK_MS m %u ms %.3f\n", m,
                      (NowSeconds() - t0) * 1000.0);
        }
        target->RestoreState();
        std::fflush(stdout);
      }
      // One decode step's section split (the same SUPERROC_RAON1_VERIFY_PROFILE
      // marks, added to Model::Step): three steps from the same
      // frontier, each printed as STEP_PROFILE for the per-row comparison
      // against the verify chunks above.
      const tok::TokenId step_token =
          base_ids[section_profile % base_ids.size()];
      for (int r = 0; r < 3; ++r) {
        target->RestoreState();
        ::setenv("SUPERROC_RAON1_VERIFY_PROFILE", "1", 1);
        (void)target->ForwardToken(step_token, section_profile, false);
        ::unsetenv("SUPERROC_RAON1_VERIFY_PROFILE");
      }
      // The same steps unprofiled: the true per-token cost at this context.
      for (int r = 0; r < 3; ++r) {
        target->RestoreState();
        const double t0 = NowSeconds();
        (void)target->ForwardToken(step_token, section_profile, false);
        std::printf("STEP_MS ms %.3f\n", (NowSeconds() - t0) * 1000.0);
      }
      target->FinishVerification();
    } catch (const std::exception& ex) {
      return Fail(std::string("section profile: ") + ex.what());
    }
    return 0;
  }

  std::vector<std::vector<tok::TokenId>> prompt_ids(prompts.size());
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    std::vector<chat::Message> messages{{"user", prompts[i].text, ""}};
    chat::RenderOptions ropts;
    ropts.add_generation_prompt = true;
    ropts.enable_thinking = true;
    std::string chat_error;
    const auto rendered = chat::RenderChat(messages, ropts, &chat_error);
    if (!rendered.has_value()) {
      return Fail("chat template: " + chat_error);
    }
    prompt_ids[i] = tokenizer->Encode(*rendered, topt);
  }

  // --context-pad N: the measured continuations start at an N-token context
  // (the prompt's own ids cycled in front of the real prompt, deterministic).
  // The round-1 probe below keeps the real prompt, so its drafted ids stay the
  // reference gate. Both legs see the same padded context, so the text and id
  // equality gates compare like with like.
  std::vector<std::vector<tok::TokenId>> measured_ids(prompt_ids);
  if (context_pad > 0) {
    for (auto& ids : measured_ids) {
      if (ids.empty() || ids.size() >= context_pad) {
        continue;
      }
      std::vector<tok::TokenId> padded;
      padded.reserve(context_pad);
      const std::size_t fill = context_pad - ids.size();
      for (std::size_t j = 0; j < fill; ++j) {
        padded.push_back(ids[j % ids.size()]);
      }
      padded.insert(padded.end(), ids.begin(), ids.end());
      ids = std::move(padded);
    }
    std::printf("CONTEXT_PAD tokens %u\n", context_pad);
    std::printf(
        "WARNING the context repeats the question, which is easy to draft: the "
        "drafted speed and acceptance of this run do not hold for real "
        "prompts. Give real documents in --prompts instead.\n");
    std::fflush(stdout);
  }

  std::size_t plain_tokens = 0;
  std::size_t dflash_tokens = 0;
  double plain_s = 0.0;
  double dflash_s = 0.0;
  double plain_prompt_s = 0.0;
  double prime_s = 0.0;
  std::uint64_t plain_steps = 0;
  std::uint64_t rounds = 0;
  std::size_t empty_rounds = 0;
  std::size_t drafted = 0;
  std::size_t accepted = 0;
  std::size_t texts_equal = 0;
  std::size_t ids_equal = 0;
  std::string details;
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    const int id = prompts[i].id;
    StreamResult plain = RunPlain(*session, measured_ids[i], max_tokens,
                                  *tokenizer, eos, &error);
    if (plain.failed) {
      return Fail("plain prompt " + std::to_string(id) + ": " + error);
    }
    DflashRun dflash = RunDflash(verifier, *target, measured_ids[i], max_tokens,
                                 *tokenizer, eos, &error);
    if (dflash.stream.failed) {
      return Fail("dflash prompt " + std::to_string(id) + ": " + error);
    }
    const std::string base = out_dir + "/" + tag + "-p" + std::to_string(id);
    if (!WriteIds(base + "-plain.ids", plain.ids) ||
        !WriteText(base + "-plain.txt", plain.text) ||
        !WriteIds(base + "-dflash.ids", dflash.stream.ids) ||
        !WriteText(base + "-dflash.txt", dflash.stream.text)) {
      return Fail("cannot write the outputs under " + out_dir);
    }
    const bool text_same = plain.text == dflash.stream.text;
    const bool ids_same = plain.ids == dflash.stream.ids;
    texts_equal += text_same ? 1 : 0;
    ids_equal += ids_same ? 1 : 0;
    plain_tokens += plain.ids.size();
    dflash_tokens += dflash.stream.ids.size();
    plain_s += plain.seconds;
    dflash_s += dflash.stream.seconds;
    plain_prompt_s += plain.prompt_seconds;
    prime_s += dflash.prime_seconds;
    plain_steps += plain.steps;
    rounds += dflash.rounds;
    empty_rounds += dflash.empty_rounds;
    drafted += dflash.drafted;
    accepted += dflash.accepted;
    std::string line =
        "PROMPT p" + std::to_string(id) + " prompt_tokens " +
        std::to_string(measured_ids[i].size()) + " plain_tokens " +
        std::to_string(plain.ids.size()) + " plain_s " +
        std::to_string(plain.seconds) + " dflash_tokens " +
        std::to_string(dflash.stream.ids.size()) + " dflash_s " +
        std::to_string(dflash.stream.seconds) + " prime_s " +
        std::to_string(dflash.prime_seconds) + " rounds " +
        std::to_string(dflash.rounds) + " drafted " +
        std::to_string(dflash.drafted) + " accepted " +
        std::to_string(dflash.accepted) + " texts_equal " +
        (text_same ? "1" : "0") + " ids_equal " + (ids_same ? "1" : "0");
    if (!ids_same) {
      line += " first_diff (" + FirstDiff(plain.ids, dflash.stream.ids) + ")";
      details += "p" + std::to_string(id) + " " +
                 FirstDiff(plain.ids, dflash.stream.ids) + "; ";
    }
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
  }

  const double plain_tok_s =
      plain_s > 0.0 ? static_cast<double>(plain_tokens) / plain_s : 0.0;
  const double dflash_tok_s =
      dflash_s > 0.0 ? static_cast<double>(dflash_tokens) / dflash_s : 0.0;
  const double speedup =
      plain_tok_s > 0.0 ? (dflash_tok_s - plain_tok_s) / plain_tok_s * 100.0
                        : 0.0;
  const double accept_pct =
      drafted > 0
          ? 100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)
          : 0.0;
  const double accepted_per_round =
      rounds > 0 ? static_cast<double>(accepted) / static_cast<double>(rounds)
                 : 0.0;
  const double drafted_per_round =
      rounds > 0 ? static_cast<double>(drafted) / static_cast<double>(rounds)
                 : 0.0;
  const double plain_step_ms =
      plain_steps > 0 ? plain_s * 1000.0 / static_cast<double>(plain_steps)
                      : 0.0;
  const auto& timings = target->timings();
  const double verify_ms =
      timings.verify_calls > 0
          ? timings.verify_ms / static_cast<double>(timings.verify_calls)
          : 0.0;
  const double commit_ms =
      timings.commit_calls > 0
          ? timings.commit_ms / static_cast<double>(timings.commit_calls)
          : 0.0;
  // Mean verification-chunk rows per round that verified (1 + drafted; an
  // empty proposal verifies nothing and is counted apart).
  const double rows_per_round =
      timings.verify_calls > 0 ? static_cast<double>(timings.verify_rows) /
                                     static_cast<double>(timings.verify_calls)
                               : 0.0;
  const double empty_pct = rounds > 0
                               ? 100.0 * static_cast<double>(empty_rounds) /
                                     static_cast<double>(rounds)
                               : 0.0;
  std::printf(
      "DFLASH_SUMMARY texts %zu/%zu ids %zu/%zu plain_tok_s %.3f "
      "dflash_tok_s %.3f speedup_pct %.1f accept_pct %.1f accepted_per_round "
      "%.2f drafted_per_round %.2f rounds %llu drafted %zu accepted %zu "
      "verify_ms %.3f commit_ms %.3f plain_step_ms %.3f plain_prompt_s %.3f "
      "prime_s %.3f plain_tokens %zu dflash_tokens %zu "
      "verify_rows %llu rows_per_round %.3f empty_rounds %zu empty_pct %.1f\n",
      texts_equal, prompts.size(), ids_equal, prompts.size(), plain_tok_s,
      dflash_tok_s, speedup, accept_pct, accepted_per_round, drafted_per_round,
      static_cast<unsigned long long>(rounds), drafted, accepted, verify_ms,
      commit_ms, plain_step_ms, plain_prompt_s, prime_s, plain_tokens,
      dflash_tokens, static_cast<unsigned long long>(timings.verify_rows),
      rows_per_round, empty_rounds, empty_pct);
  if (!details.empty()) {
    std::printf("DFLASH_DIFFS %s\n", details.c_str());
  }
  std::fflush(stdout);

  // The first round's drafted ids, after the measured runs: Prime the probe
  // prompt from a fresh verifier state, then ask the drafter exactly what the
  // first verification round asks (three blocks at the prompt frontier).
  bool probe_ok = false;
  std::vector<tok::TokenId> probe_ids;
  std::string probe_line;
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    if (prompts[i].id != probe_id) {
      continue;
    }
    try {
      verifier.Reset();
      const tok::TokenId probe_first = verifier.Prime(prompt_ids[i]);
      std::vector<tok::TokenId> probe_seq(prompt_ids[i].begin(),
                                          prompt_ids[i].end());
      probe_seq.push_back(probe_first);
      const auto proposal = draft_ptr->Propose(
          probe_seq, static_cast<std::uint32_t>(prompt_ids[i].size()), 3);
      probe_ids = proposal.tokens;
      probe_ok = true;
      probe_line = "ROUND1 prompt " + std::to_string(prompts[i].id) +
                   " first " + std::to_string(probe_first) + " drafted " +
                   IdList(probe_ids);
    } catch (const std::exception& ex) {
      probe_line = std::string("ROUND1_FAILED ") + ex.what();
    }
    break;
  }
  if (probe_line.empty()) {
    probe_line = "ROUND1_MISSING prompt " + std::to_string(probe_id);
  }
  std::printf("%s\n", probe_line.c_str());

  const std::string result =
      "RESULT dflash: texts " + std::to_string(texts_equal) + "/" +
      std::to_string(prompts.size()) + " (ids " + std::to_string(ids_equal) +
      "/" + std::to_string(prompts.size()) +
      (details.empty() ? " identical)" : ")") + "; round-1 ids " +
      (probe_ok ? IdList(probe_ids) : "n/a") + "; tok/s plain " +
      std::to_string(plain_tok_s) + " dflash " + std::to_string(dflash_tok_s) +
      " (+" + std::to_string(speedup) + "%)" + "; accept " +
      std::to_string(accept_pct) + " % (" + std::to_string(accepted_per_round) +
      "/round)" + "; rows/round " + std::to_string(rows_per_round) + " empty " +
      std::to_string(empty_rounds) + " (" + std::to_string(empty_pct) + "%)" +
      "; verify " + std::to_string(verify_ms) + " ms vs step " +
      std::to_string(plain_step_ms) + "; files " + out_dir;
  std::printf("%s\n", result.c_str());
  std::fflush(stdout);
  WriteText(out_dir + "/summary.txt", result + "\n" + probe_line + "\n");
  return details.empty() && probe_ok ? 0 : 1;
}
