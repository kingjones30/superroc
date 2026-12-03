// raon1_spec_target.cpp — the Raon-1 mini GPU engine as a speculative target.
// See raon1_spec_target.hpp.

#include "src/models/raon1/raon1_spec_target.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace superroc::models::raon1 {
namespace {

double NowMilliseconds() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

Raon1GpuSpeculativeTarget::Raon1GpuSpeculativeTarget(
    std::shared_ptr<Model> model, void* state, std::uint32_t max_context,
    std::uint32_t vocab_size, const tokenization::QwenTokenizer* tokenizer)
    : model_(std::move(model)),
      state_(state),
      max_context_(max_context),
      vocab_size_(vocab_size),
      tokenizer_(tokenizer) {}

Raon1GpuSpeculativeTarget::~Raon1GpuSpeculativeTarget() {
  if (model_ && state_ != nullptr) {
    model_->DestroyState(state_);
  }
}

std::unique_ptr<Raon1GpuSpeculativeTarget> Raon1GpuSpeculativeTarget::Create(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    const tokenization::QwenTokenizer* tokenizer, std::string* error_msg) {
  if (model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1 target: no model";
    }
    return nullptr;
  }
  if (tokenizer == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1 target: no tokenizer";
    }
    return nullptr;
  }
  if (max_context == 0) {
    if (error_msg != nullptr) {
      *error_msg = "raon1 target: zero context";
    }
    return nullptr;
  }
  std::string error;
  void* state = model->NewState(max_context, &error);
  if (state == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "raon1 target: " + error;
    }
    return nullptr;
  }
  // Read the vocabulary before the shared_ptr is moved into the ctor: the
  // arguments of one call are only indeterminately sequenced.
  const std::uint32_t vocab_size = model->config().vocab_size;
  return std::unique_ptr<Raon1GpuSpeculativeTarget>(
      new Raon1GpuSpeculativeTarget(std::move(model), state, max_context,
                                    vocab_size, tokenizer));
}

void Raon1GpuSpeculativeTarget::Reset() noexcept {
  if (model_ && state_ != nullptr) {
    model_->ResetState(state_);
    model_->SetHiddenCapture(state_, capture_layers_, hidden_capture_);
  }
  position_ = 0;
  saved_position_ = 0;
  last_logits_.clear();
  last_hidden_.clear();
  verification_logits_.clear();
  verification_width_ = 0;
}

std::vector<std::int32_t> Raon1GpuSpeculativeTarget::Narrow(
    std::span<const tokenization::TokenId> tokens) const {
  std::vector<std::int32_t> ids;
  ids.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token >= vocab_size_) {
      throw std::invalid_argument("raon1 target: token id out of vocabulary");
    }
    ids.push_back(static_cast<std::int32_t>(token));
  }
  return ids;
}

tokenization::TokenId Raon1GpuSpeculativeTarget::Argmax(
    std::span<const float> logits) const noexcept {
  if (logits.empty()) {
    return 0;
  }
  std::size_t best = 0;
  for (std::size_t index = 1; index < logits.size(); ++index) {
    if (logits[index] > logits[best]) {
      best = index;
    }
  }
  return static_cast<tokenization::TokenId>(best);
}

void Raon1GpuSpeculativeTarget::RunPrefill(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    std::string_view what) {
  if (tokens.empty()) {
    throw std::invalid_argument(std::string(what) + ": no tokens");
  }
  if (position != position_) {
    throw std::logic_error(std::string(what) + ": position mismatch");
  }
  const auto ids = Narrow(tokens);
  if (last_logits_.size() != vocab_size_) {
    last_logits_.assign(vocab_size_, 0.0F);
  }
  std::string error;
  if (!model_->Prefill(ids, state_, last_logits_, {}, &error, true)) {
    throw std::runtime_error(std::string(what) + ": " + error);
  }
  position_ += static_cast<std::uint32_t>(tokens.size());
}

void Raon1GpuSpeculativeTarget::CaptureLastRow() {
  if (!hidden_capture_) {
    last_hidden_.clear();
    return;
  }
  std::uint32_t width = 0;
  const auto hidden = model_->GetHiddenCapture(state_, &width);
  if (hidden.empty() || width == 0 || hidden.size() < width) {
    last_hidden_.clear();
    return;
  }
  const auto row = hidden.last(width);
  last_hidden_.assign(row.begin(), row.end());
}

tokenization::TokenId Raon1GpuSpeculativeTarget::ForwardPromptBatch(
    std::span<const tokenization::TokenId> prompt_tokens) {
  return ForwardPromptSuffix(prompt_tokens, 0, true);
}

tokenization::TokenId Raon1GpuSpeculativeTarget::ForwardPromptSuffix(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    bool compute_logits) {
  (void)compute_logits;
  RunPrefill(tokens, position, "raon1 target prompt");
  return Argmax(last_logits_);
}

tokenization::TokenId Raon1GpuSpeculativeTarget::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  (void)compute_logits;
  if (pos != position_) {
    throw std::logic_error("raon1 target step: position mismatch");
  }
  if (token_id >= vocab_size_) {
    throw std::invalid_argument("raon1 target: token id out of vocabulary");
  }
  if (last_logits_.size() != vocab_size_) {
    last_logits_.assign(vocab_size_, 0.0F);
  }
  std::string error;
  if (!model_->Step(static_cast<std::int32_t>(token_id), state_, last_logits_,
                    &error)) {
    throw std::runtime_error("raon1 target step: " + error);
  }
  ++position_;
  CaptureLastRow();
  return Argmax(last_logits_);
}

void Raon1GpuSpeculativeTarget::SaveState(std::uint32_t valid_context) {
  if (valid_context != position_) {
    throw std::logic_error("raon1 target: save at a stale position");
  }
  std::string error;
  if (!model_->SaveState(state_, &error)) {
    throw std::runtime_error("raon1 target: " + error);
  }
  saved_position_ = position_;
}

void Raon1GpuSpeculativeTarget::RestoreState() {
  std::string error;
  if (!model_->RestoreState(state_, &error)) {
    throw std::runtime_error("raon1 target: " + error);
  }
  position_ = saved_position_;
}

void Raon1GpuSpeculativeTarget::SetPromptHiddenCapture(
    bool enabled, std::span<const std::uint32_t> target_layer_ids,
    std::uint32_t first_row) {
  hidden_capture_ = enabled;
  capture_first_row_ = enabled ? first_row : 0;
  capture_layers_.assign(target_layer_ids.begin(), target_layer_ids.end());
  if (model_ && state_ != nullptr) {
    model_->SetHiddenCapture(state_, capture_layers_, enabled);
  }
}

std::span<const float> Raon1GpuSpeculativeTarget::GetPromptHiddenStates()
    const noexcept {
  if (!model_ || state_ == nullptr) {
    return {};
  }
  std::uint32_t width = 0;
  const std::span<const float> rows = model_->GetHiddenCapture(state_, &width);
  // The caller asked only for the rows from capture_first_row_ on.
  const std::size_t skip = static_cast<std::size_t>(capture_first_row_) * width;
  return skip >= rows.size() ? std::span<const float>{} : rows.subspan(skip);
}

std::span<const float> Raon1GpuSpeculativeTarget::CopyLastHidden() {
  return std::span<const float>(last_hidden_);
}

std::span<const float> Raon1GpuSpeculativeTarget::CopyLastLogits() {
  return std::span<const float>(last_logits_);
}

std::span<const float> Raon1GpuSpeculativeTarget::CopyVerificationLogits(
    std::size_t row) {
  if (verification_width_ == 0 ||
      (row + 1) * static_cast<std::size_t>(verification_width_) >
          verification_logits_.size()) {
    return {};
  }
  return std::span<const float>(
      verification_logits_.data() + row * verification_width_,
      verification_width_);
}

speculative::VerificationChunkResult
Raon1GpuSpeculativeTarget::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
  const double start = NowMilliseconds();
  if (candidate_tokens.empty()) {
    throw std::invalid_argument("raon1 target verification: no rows");
  }
  if (start_pos != position_) {
    throw std::logic_error("raon1 target verification: position mismatch");
  }
  const auto ids = Narrow(candidate_tokens);
  const std::size_t rows = ids.size();
  const std::size_t vocab = vocab_size_;
  verification_logits_.assign(rows * vocab, 0.0F);
  last_logits_.assign(vocab, 0.0F);
  std::string error;
  if (!model_->Prefill(ids, state_, last_logits_, verification_logits_, &error,
                       false)) {
    throw std::runtime_error("raon1 target verification: " + error);
  }
  position_ += static_cast<std::uint32_t>(rows);

  speculative::VerificationChunkResult result;
  result.vocab_size = vocab;
  result.predictions.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    result.predictions.push_back(Argmax(std::span<const float>(
        verification_logits_.data() + row * vocab, vocab)));
  }
  // The engine scores the chunk's last row through the decode head as well
  // ("so a greedy continuation starts from the decode step's own numbers"),
  // and that row is the continuation's correction token. Prefer it, exactly
  // as ForwardPromptBatch and the plain decode step do, so the speculative
  // continuation cannot diverge at the head from the plain one.
  result.predictions.back() = Argmax(last_logits_);
  if (capture_hidden) {
    std::uint32_t width = 0;
    const auto hidden = model_->GetHiddenCapture(state_, &width);
    if (width == 0 || hidden.size() != rows * width) {
      throw std::runtime_error(
          "raon1 target verification: incomplete hidden states");
    }
    result.hidden_width = width;
    result.hidden_states.assign(hidden.begin(), hidden.end());
  }
  // The sampled path reads every row from the result; the greedy path keeps
  // them here for a banned row's host-side selection.
  if (capture_logits) {
    verification_width_ = 0;
    result.logits = std::move(verification_logits_);
  } else {
    verification_width_ = static_cast<std::uint32_t>(vocab);
  }
  timings_.verify_ms += NowMilliseconds() - start;
  ++timings_.verify_calls;
  timings_.verify_rows += rows;
  return result;
}

void Raon1GpuSpeculativeTarget::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  const double start = NowMilliseconds();
  if (committed_tokens.empty()) {
    throw std::invalid_argument("raon1 target commit: no tokens");
  }
  if (start_pos != position_) {
    throw std::logic_error("raon1 target commit: position mismatch");
  }
  const auto ids = Narrow(committed_tokens);
  last_logits_.assign(vocab_size_, 0.0F);
  if (hidden_capture_) {
    model_->SetHiddenCapture(state_, {}, false);
  }
  std::string error;
  const bool ok = model_->Prefill(ids, state_, last_logits_, {}, &error, false);
  if (hidden_capture_) {
    model_->SetHiddenCapture(state_, capture_layers_, true);
  }
  if (!ok) {
    throw std::runtime_error("raon1 target commit: " + error);
  }
  position_ += static_cast<std::uint32_t>(committed_tokens.size());
  timings_.commit_ms += NowMilliseconds() - start;
  ++timings_.commit_calls;
}

tokenization::TokenId Raon1GpuSpeculativeTarget::GetEosTokenId()
    const noexcept {
  return tokenizer_ != nullptr ? tokenizer_->GetEosTokenId() : 0;
}

bool Raon1GpuSpeculativeTarget::IsStopToken(
    tokenization::TokenId token) const noexcept {
  return tokenizer_ != nullptr && tokenizer_->IsStopToken(token);
}

std::size_t Raon1GpuSpeculativeTarget::VocabularySize() const noexcept {
  return vocab_size_;
}

std::string_view Raon1GpuSpeculativeTarget::DecodeToken(
    tokenization::TokenId token_id) const noexcept {
  if (tokenizer_ == nullptr) {
    return {};
  }
  try {
    piece_ = tokenizer_->DecodeTokenCopy(token_id);
  } catch (const std::exception&) {
    piece_.clear();
  }
  return piece_;
}

}  // namespace superroc::models::raon1
