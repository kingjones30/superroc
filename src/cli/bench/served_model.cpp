#include "src/cli/bench/bench.hpp"
#include "src/cli/bench/served_bench.hpp"
#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace superroc::cli {

std::shared_ptr<server::TextGenerationBackend> LoadServedBenchModel(
    const BenchOptions& options, std::uint32_t max_context,
    std::string* error) {
  using Backend = server::TextSpeculativeBackend;
  if (!options.verbose)
    server::Logger::SetLevel(server::LogLevel::kWarn);

  server::TextSpeculativeConfig drafts;
  const std::string& mode = options.speculative_backend;
  if (mode == "mtp") {
    drafts.backend = Backend::kMtp;
    drafts.draft_model_path = options.mtp_model_path;
  } else if (mode == "dspark") {
    drafts.backend = Backend::kDSpark;
    drafts.draft_model_path = options.dspark_model_path;
  } else if (mode == "dflash2") {
    drafts.backend = Backend::kDFlash;
    drafts.draft_model_path = options.dflash_model_path;
  } else if (mode == "dflash2+mtp") {
    drafts.backend = Backend::kDFlash2Mtp;
    drafts.draft_model_path = options.dflash_model_path;
    drafts.second_draft_model_path = options.mtp_model_path;
  }
  drafts.max_draft_tokens = options.draft_tokens;
  drafts.default_draft_tokens = !options.draft_tokens_given;
  drafts.min_draft_tokens = options.min_draft_tokens;
  if (!options.draft_policy.empty())
    drafts.dflash_policy =
        speculative::ParseDFlashDraftPolicy(options.draft_policy);

  auto backend = std::make_shared<server::InferenceBackend>();
  if (!backend->load(options.model_path, error, max_context,
                     /*session_count=*/1, {}, {}, drafts)) {
    return nullptr;
  }
  return backend;
}

}  // namespace superroc::cli
