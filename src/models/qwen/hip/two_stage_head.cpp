#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/detail/two_stage_head.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/core/env.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::hip::detail {
namespace {

/// On by default where a served pair showed the same replies at least 1 %
/// sooner; SUPERROC_QWEN_SPLIT_HEAD=1 or 0 decides for any model.
bool Wanted(const ::superroc::core::ModelConfig& config) {
  const char* value = ::superroc::core::GetEnv("SUPERROC_QWEN_SPLIT_HEAD");
  if (value != nullptr)
    return std::strcmp(value, "1") == 0;
  return !(config.attention_only || config.lfm2 || config.llama ||
           config.minicpm5 || config.cohere2moe);
}

}  // namespace

void KeptHeadRows::Reserve(std::size_t rows, std::size_t width) {
  if (capacity_ >= rows && width_ == width)
    return;
  const std::size_t capacity = std::max(rows, capacity_);
  void* memory = nullptr;
  HIP_CHECK(hipHostMalloc(&memory, capacity * width * sizeof(float)));
  input_.reset(static_cast<float*>(memory));
  capacity_ = capacity;
  width_ = width;
}

void KeptHeadRows::Take(const KeptHeadRows& from, std::size_t row) {
  Clear();
  if (!from.Has(row))
    return;
  Reserve(1, from.width_);
  std::ranges::copy(from.Input(row), input_.get());
  rows_.assign(1, from.rows_[row]);
  whole_.assign(1, 0);
}

std::unique_ptr<QwenTwoStageHead> QwenTwoStageHead::Create(
    const models::QwenModelWeights& weights, std::size_t beside,
    hipStream_t stream) {
  const auto& config = weights.config;
  if (!Wanted(config))
    return nullptr;
  std::unique_ptr<QwenTwoStageHead> made(new QwenTwoStageHead);
  made->vocab_ = config.vocab_size;
  made->width_ = config.hidden_size;
  made->head_rows_ = config.inkling2 && config.vocab_size_unpadded != 0
                         ? config.vocab_size_unpadded
                         : made->vocab_;
  std::string log;
  std::unique_ptr<split_head::Rows> code;
  if (config.inkling2) {
    code = Inkling2SplitHeadRows(weights.output.data, weights.output.type,
                                 made->head_rows_, made->width_,
                                 config.final_softcap);
  } else if (config.attention_only) {
    // Same bend as the step runs, so kept values stay the same.
    code = GlimmerSplitHeadRows(weights.output.data, weights.output.type,
                                made->head_rows_, made->width_,
                                config.logit_scale, config.final_softcap);
  } else {
    code = GemvSplitHeadRows(weights.output.data, weights.output.type,
                             made->head_rows_, made->width_);
  }
  made->head_ = split_head::Head::Create(std::move(code), weights.output.data,
                                         weights.output.type, made->head_rows_,
                                         made->width_,
                                         {.name = "output head",
                                          .beside = beside,
                                          .inputs = static_cast<int>(kMaxRows)},
                                         stream, &log);
  if (!log.empty())
    std::fprintf(stderr, "%s\n", log.c_str());
  if (made->head_ == nullptr)
    return nullptr;
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&made->staged_input_),
                          made->width_ * sizeof(float)));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&made->staged_logits_),
                          made->head_rows_ * sizeof(float)));
  return made;
}

QwenTwoStageHead::~QwenTwoStageHead() {
  if (staged_input_ != nullptr)
    (void)hipHostFree(staged_input_);
  if (staged_logits_ != nullptr)
    (void)hipHostFree(staged_logits_);
}

bool QwenTwoStageHead::Run(const float* inputs, float slack,
                           std::span<const Part> parts,
                           std::span<tokenization::TokenId> tokens,
                           hipStream_t stream, std::size_t longest) {
  if (tokens.empty() || tokens.size() > longest)
    return false;
  const std::lock_guard lock(mutex_);
  std::size_t first = 0;
  for (const auto& part : parts) {
    auto& kept = *part.kept;
    kept.Clear();
    kept.Reserve(part.rows, width_);
    HIP_CHECK(hipMemcpyAsync(kept.input_.get(), inputs + first * width_,
                             part.rows * width_ * sizeof(float),
                             hipMemcpyDeviceToHost, stream));
    first += part.rows;
  }
  if (first != tokens.size())
    throw std::logic_error("two-stage head: parts do not cover the pass");
  // A single row may be sampled after the pass, a greedy one too: then its best
  // token has to be in the list, or the whole head runs for nothing.
  const bool keep = slack > 0 || tokens.size() == 1;
  for (const auto& part : parts) {
    part.kept->rows_.resize(part.rows);
    part.kept->whole_.assign(part.rows, 0);
  }
  const auto undecided = [&] {
    for (const auto& part : parts)
      part.kept->Clear();
    return false;
  };
  auto part = parts.begin();
  std::size_t part_row = 0;
  // A result is read before the next launch overwrites it.
  for (std::size_t begin = 0; begin < tokens.size(); begin += kMaxRows) {
    const std::size_t rows = std::min(tokens.size() - begin, kMaxRows);
    if (!head_->Launch(inputs + begin * width_, static_cast<int>(rows), slack,
                       keep, nullptr, stream))
      throw std::runtime_error("two-stage head: launch failed");
    HIP_CHECK(hipStreamSynchronize(stream));
    if (head_->open())
      return undecided();
    for (std::size_t row = 0; row < rows; ++row, ++part_row) {
      const auto best = head_->Best(static_cast<int>(row));
      if (!best || *best >= vocab_)
        return undecided();
      tokens[begin + row] = *best;
      while (part_row == part->rows) {
        ++part;
        part_row = 0;
      }
      auto& kept = part->kept->rows_[part_row];
      kept.complete = false;
      if (keep)
        head_->Read(static_cast<int>(row), vocab_, &kept);
    }
  }
  return true;
}

void QwenTwoStageHead::Whole(const float* input, float* logits,
                             hipStream_t stream, std::size_t rows) {
  const std::lock_guard lock(mutex_);
  if (rows < 1 || rows > split_head::kInputs ||
      !head_->Full(input, logits, static_cast<int>(rows), stream))
    throw std::runtime_error("two-stage head: whole row failed");
}

void QwenTwoStageHead::Whole(std::span<const float> input,
                             std::span<float> logits, hipStream_t stream) {
  if (input.size() != width_ || logits.size() != vocab_)
    throw std::invalid_argument("two-stage head: wrong row size");
  const std::lock_guard lock(mutex_);
  std::memcpy(staged_input_, input.data(), input.size_bytes());
  if (!head_->Full(staged_input_, staged_logits_, 1, stream))
    throw std::runtime_error("two-stage head: whole row failed");
  HIP_CHECK(hipStreamSynchronize(stream));
  std::memcpy(logits.data(), staged_logits_, head_rows_ * sizeof(float));
  // No sampler may pick a padding id.
  std::fill(logits.begin() + static_cast<std::ptrdiff_t>(head_rows_),
            logits.end(), -std::numeric_limits<float>::infinity());
}

}  // namespace superroc::hip::detail
#endif  // defined(ENGINE_ENABLE_HIP)
