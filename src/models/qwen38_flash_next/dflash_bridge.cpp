#include "src/models/qwen38_flash_next/dflash_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/draft77.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/prefix_price.hpp"

namespace superroc::models::qwen38_flash_next {
namespace {
bool Project77(unsigned op, const models::QwenTensorRef& w,
               const models::QwenTensorRef* up, const float* in, float* out,
               std::size_t rows, std::size_t m, std::size_t k, void* scratch,
               std::size_t bytes, hipStream_t stream) {
  using T = core::GgmlType;
  if (!scratch || !w.data || w.num_elements < m * k ||
      (up && (!up->data || up->type != w.type || up->num_elements < m * k)) ||
      !Q4Draft77Shape(op, rows, m, k, w.type == T::kQ4_K, w.type == T::kQ6_K,
                      up != nullptr))
    return false;
  const auto n = static_cast<int>(rows);
  const auto width = static_cast<int>(k);
  const auto qbytes = qfn_mmq_q8_1_bytes(n, width);
  if (!qbytes || qbytes > bytes || (up && bytes - qbytes < 512))
    return false;
  if (qfn_mmq_quantize_q8_1(in, scratch, n, width, stream))
    throw std::runtime_error("Q4_DRAFT77 quantization failed");
  const int rc = up ? qfn_mmq_draft77_gate(
                          w.data, up->data, scratch, out, n,
                          reinterpret_cast<std::int32_t*>(
                              static_cast<unsigned char*>(scratch) + qbytes),
                          bytes - qbytes, stream)
                    : qfn_mmq_kquant_dense_vec_preq(
                          static_cast<int>(w.type), w.data, scratch, out,
                          static_cast<int>(m), n, width, stream);
  if (rc)
    throw std::runtime_error("Q4_DRAFT77 projection failed");
  return true;
}

bool Fail(std::string* error, const char* reason) {
  if (error != nullptr)
    *error = reason;
  return false;
}
}  // namespace

DFlashBridge::DFlashBridge(Weights weights,
                           std::unique_ptr<hip::QwenDFlashGpuExecutor> executor)
    : weights_(std::move(weights)), executor_(std::move(executor)) {}

DFlashBridge::~DFlashBridge() = default;

std::unique_ptr<DFlashBridge> DFlashBridge::Open(
    const char* path, std::shared_ptr<const core::GgufReader> target,
    std::uint32_t max_context, std::string* error) {
  if (path == nullptr || *path == '\0' || !target || max_context == 0) {
    Fail(error, "DFlash needs a sidecar, a target and a positive context");
    return nullptr;
  }
  try {
    // Validate qwen4exp. The trunk layer count excludes any MTP block.
    const auto trunk = Config::FromGguf(*target, true, error);
    if (!trunk)
      return nullptr;
    const auto* embedding = target->FindTensor("token_embd.weight");
    if (!embedding || embedding->dimensions.size() != 2 ||
        embedding->dimensions[0] != trunk->hidden_size) {
      Fail(error, "DFlash requires a target embedding of the trunk width");
      return nullptr;
    }
    const auto vocab = embedding->dimensions[1];
    if (vocab == 0 || vocab > std::numeric_limits<std::int32_t>::max()) {
      Fail(error, "DFlash target vocabulary exceeds the engine token range");
      return nullptr;
    }
    std::shared_ptr<const core::GgufReader> sidecar =
        core::GgufReader::OpenFile(path, error,
                                   core::GgufReader::FileRole::kSidecar);
    if (!sidecar)
      return nullptr;
    const unsigned mode77 = Q4Draft77Mode(core::GetEnv("SUPERROC_Q4_DRAFT77"));
    if (mode77 && (mode77 > 7 || target->GetMetadataString(
                                     "general.architecture") != "qwen4exp")) {
      Fail(error, "Q4_DRAFT77 requires mode 0..7 and Qwen4");
      return nullptr;
    }
    auto model = hip::QwenDFlashGpuModel::CreateWithSharedTarget(
        std::move(sidecar), std::move(target), error);
    if (!model)
      return nullptr;
    const auto& config = model->GetConfig();
    const auto& draft = model->GetDFlashConfig();
    if (!draft.has_selector || draft.block_size < 2 ||
        config.hidden_size != trunk->hidden_size ||
        config.vocab_size != vocab || draft.mask_token_id >= vocab ||
        draft.target_layer_ids.empty() ||
        draft.EncoderInputWidth(config.hidden_size) !=
            draft.target_layer_ids.size() * trunk->hidden_size ||
        std::ranges::any_of(
            draft.target_layer_ids,
            [&](std::uint32_t layer) { return layer >= trunk->num_layers; })) {
      Fail(error,
           "DFlash-2 selector, target dimensions or taps are incompatible");
      return nullptr;
    }
    return OpenShared(std::move(model), max_context, error);
  } catch (const std::exception& ex) {
    Fail(error, ex.what());
    return nullptr;
  }
}

std::unique_ptr<DFlashBridge> DFlashBridge::OpenShared(
    Weights model, std::uint32_t max_context, std::string* error) {
  if (!model || max_context == 0) {
    Fail(error, "DFlash needs validated weights and a positive context");
    return nullptr;
  }
  try {
    const auto& config = model->GetConfig();
    const auto& draft = model->GetDFlashConfig();
    const unsigned mode77 = Q4Draft77Mode(core::GetEnv("SUPERROC_Q4_DRAFT77"));
    if (mode77 && (mode77 > 7 || config.hidden_size != 2048 ||
                   config.vocab_size != 248320 ||
                   config.intermediate_size != 6144 || draft.block_size != 8 ||
                   draft.num_layers != 5 || draft.selector_top_k != 16)) {
      Fail(error, "Q4_DRAFT77 unsupported draft shape");
      return nullptr;
    }
    // A server may allow longer MTP requests than this sidecar supports.
    // Keep KV, streams, mutable vocabulary state and scratch executor-local.
    const auto capacity = std::min(max_context, config.context_length);
    auto executor = hip::QwenDFlashGpuExecutor::Create(model, capacity, error);
    if (!executor)
      return nullptr;
    if (mode77) {
      executor->SetDraft77(mode77, Project77);
      std::fprintf(stderr, "Q4_DRAFT77 mode=%u q8_1=1\n", mode77);
    }
    return std::unique_ptr<DFlashBridge>(
        new DFlashBridge(std::move(model), std::move(executor)));
  } catch (const std::exception& ex) {
    Fail(error, ex.what());
    return nullptr;
  }
}

std::span<const std::uint32_t> DFlashBridge::Layers() const noexcept {
  // The GGUF loader converts layer inputs to zero-based output taps.
  return executor_->GetModel().GetDFlashConfig().target_layer_ids;
}

bool DFlashBridge::Append(std::span<const float> features,
                          std::uint32_t position, std::uint32_t rows,
                          std::string* error) {
  try {
    // Checks committed position and feature width; projected before the next
    // proposal.
    if (position >= origin_ &&
        executor_->StageDeviceRows(features, position - origin_, rows))
      return true;
    return Fail(error, "DFlash target rows are out of sync or the wrong size");
  } catch (const std::exception& ex) {
    return Fail(error, ex.what());
  }
}

bool DFlashBridge::AppendBatch(std::span<const BatchAppendRow> rows,
                               std::string* error) {
  if (rows.empty() || rows.size() > 8)
    return Fail(error, "DFlash append batch needs one to eight sessions");
  try {
    std::array<hip::QwenDFlashContextRequest, 8> requests{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (!row.bridge || !row.rows || !row.features.data() ||
          row.features.size() !=
              std::size_t{row.rows} *
                  row.bridge->executor_->GetTargetFeaturesSize())
        return Fail(error, "DFlash append batch has an invalid feature span");
      if (row.position < row.bridge->origin_ ||
          !row.bridge->executor_->FlushStagedRows())
        return Fail(error, "DFlash staged rows are out of sync");
      requests[i] = {row.bridge->executor_.get(),
                     row.features,
                     row.position - row.bridge->origin_,
                     {}};
    }
    hip::QwenDFlashGpuExecutor::InjectDeviceRowsBatch(
        std::span(requests).first(rows.size()));
    return true;
  } catch (const std::exception& ex) {
    return Fail(error, ex.what());
  }
}

bool DFlashBridge::Propose(std::int32_t anchor, std::uint32_t position,
                           std::uint32_t limit,
                           std::vector<std::int32_t>* drafts, unsigned price,
                           std::string* error, bool path_share,
                           const Q4Price75* state, unsigned mode75,
                           std::span<const std::uint32_t> seen, float bias) {
  if (!drafts)
    return Fail(error, "DFlash proposal needs an output vector");
  drafts->clear();
  try {
    if (!executor_->FlushStagedRows())
      return Fail(error, "DFlash staged rows are out of sync");
    if (anchor < 0 || position != Committed())
      return Fail(error, "DFlash anchor or committed position is invalid");
    // ForwardBlock caps the requested width at both block_size - 1 and
    // remaining context - 1. Its return vector already excludes the anchor.
    if (const char* cap = core::GetEnv("SUPERROC_FN_DFLASH_DEPTH")) {
      if (cap[0] < '1' || cap[0] > '7' || cap[1] != '\0')
        return Fail(error, "DFlash depth must be in [1,7]");
      limit = std::min(limit, static_cast<std::uint32_t>(cap[0] - '0'));
    }
    // Only the selector readback changes. The noncausal attention block
    // still runs at full width so its earlier positions see the same masks.
    std::vector<float> confidence;
    if (price)
      executor_->SetGreedySlotProbabilities(true);
    executor_->SetGreedyPathShare(path_share);
    executor_->SetBias84(seen, bias);
    auto ids = executor_->ForwardBlock(
        static_cast<std::uint32_t>(anchor), position - origin_, limit, 0.F, {},
        (price || path_share) ? &confidence : nullptr);
    if (path_share && confidence.size() == ids.size()) {
      const auto keep = mode75 && state ? state->Select(confidence, mode75)
                                        : Q4Dfa70Keep(confidence);
      if (keep < ids.size()) {
        static const bool logged = [&] {
          std::fprintf(stderr, "Q4_DFA70 trimmed=%zu kept=%zu\n",
                       ids.size() - keep, keep);
          return true;
        }();
        (void)logged;
        ids.resize(keep);
      }
    }
    if (price && confidence.size() == ids.size()) {
      const auto keep = PricedPrefix(confidence, price);
      if (keep < ids.size()) {
        static const bool logged = [&] {
          std::fprintf(stderr, "FN_PREFIX price=%u proposed=%zu kept=%zu\n",
                       price, ids.size(), keep);
          return true;
        }();
        (void)logged;
        ids.resize(keep);
      }
    }
    const auto vocab = executor_->GetModel().GetConfig().vocab_size;
    if (std::ranges::any_of(ids, [vocab](auto id) {
          return static_cast<std::uint32_t>(id) >= vocab;
        }))
      return Fail(error, "DFlash proposal contains an invalid token");
    drafts->assign(ids.begin(), ids.end());
    return true;
  } catch (const std::exception& ex) {
    return Fail(error, ex.what());
  }
}

bool DFlashBridge::ProposeBatch(std::span<const BatchRow> rows,
                                std::string* error) {
  if (rows.size() < 2 || rows.size() > 8 || !rows.front().bridge)
    return Fail(error, "DFlash proposal batch needs two to eight sessions");
  try {
    const auto& model = rows.front().bridge->weights_;
    const auto vocab = model->GetConfig().vocab_size;
    std::uint32_t limit = model->GetDFlashConfig().block_size - 1U;
    if (const char* cap = core::GetEnv("SUPERROC_FN_DFLASH_DEPTH")) {
      if (cap[0] < '1' || cap[0] > '7' || cap[1] != '\0')
        return Fail(error, "DFlash depth must be in [1,7]");
      limit = std::min(limit, static_cast<std::uint32_t>(cap[0] - '0'));
    }
    std::array<hip::QwenDFlashBlockRequest, 8> requests{};
    std::array<std::vector<float>, 8> confidence;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (!row.bridge || row.bridge->weights_ != model || !row.drafts ||
          !row.limit || row.anchor < 0 ||
          static_cast<std::uint32_t>(row.anchor) >= vocab ||
          !row.bridge->executor_->FlushStagedRows() ||
          row.position != row.bridge->Committed())
        return Fail(error, "DFlash batch row has an invalid model or position");
      for (std::size_t j = 0; j < i; ++j) {
        if (row.bridge == rows[j].bridge || row.drafts == rows[j].drafts)
          return Fail(error, "DFlash batch repeats a session or output");
      }
      auto& request = requests[i];
      request.executor = row.bridge->executor_.get();
      request.anchor = static_cast<std::uint32_t>(row.anchor);
      request.position = row.position - row.bridge->origin_;
      request.draft_count = std::min(row.limit, limit);
      request.compact_greedy = true;
      request.path_shares = row.path_share ? &confidence[i] : nullptr;
      // Keep the scalar fallback in ForwardBlockBatch on the same selector.
      request.executor->SetGreedyPathShare(row.path_share);
      request.executor->SetBias84({}, 0.F);
    }
    auto proposals = hip::QwenDFlashGpuExecutor::ForwardBlockBatch(
        std::span(requests).first(rows.size()));
    if (proposals.size() != rows.size())
      return Fail(error, "DFlash batch returned a different number of rows");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& proposal = proposals[i];
      if (proposal.start_pos != rows[i].position - rows[i].bridge->origin_ ||
          proposal.tokens.size() > requests[i].draft_count ||
          (rows[i].path_share &&
           confidence[i].size() != proposal.tokens.size()) ||
          std::ranges::any_of(proposal.tokens, [vocab](auto id) {
            return static_cast<std::uint32_t>(id) >= vocab;
          }))
        return Fail(error, "DFlash batch returned an invalid draft");
    }
    // Publish only after every output allocation and validation has succeeded.
    std::array<std::vector<std::int32_t>, 8> staged;
    for (std::size_t i = 0; i < rows.size(); ++i)
      staged[i].assign(proposals[i].tokens.begin(), proposals[i].tokens.end());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (row.path_share && !confidence[i].empty()) {
        const auto keep = row.mode75 && row.state
                              ? row.state->Select(confidence[i], row.mode75)
                              : Q4Dfa70Keep(confidence[i]);
        if (keep < staged[i].size())
          staged[i].resize(keep);
      }
      row.drafts->swap(staged[i]);
    }
    return true;
  } catch (const std::exception& ex) {
    return Fail(error, ex.what());
  }
}

void DFlashBridge::ConfigureDraftVocab(
    const std::vector<std::uint32_t>& special_ids) {
  executor_->ConfigureDraftVocab(special_ids);
}

void DFlashBridge::Reset() noexcept {
  executor_->Reset();
  origin_ = 0;
}

void DFlashBridge::StartAt(std::uint32_t position) noexcept {
  executor_->Reset();
  origin_ = position;
}

std::uint32_t DFlashBridge::Committed() const noexcept {
  return origin_ + executor_->GetInjectedContextLength();
}

}  // namespace superroc::models::qwen38_flash_next
