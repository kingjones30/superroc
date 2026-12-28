#ifndef SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_HPP_

#include <coroutine>
#include <cstdint>
#include <exception>
#include <utility>

#include "src/models/qwen/tokenizer.hpp"

namespace superroc::hip::detail {

/// One pass over a piece of the prompt. A pass on its own runs from start to
/// end. A pass that is one of two neighbours stops once in every layer, when
/// the input of the feed-forward block is written, so that the other piece can
/// put its work into the GPU's queue before this one goes on.
class PromptPass {
public:
  struct promise_type {
    PromptPass get_return_object() {
      return PromptPass(
          std::coroutine_handle<promise_type>::from_promise(*this));
    }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    std::suspend_always yield_value(std::uint32_t) noexcept { return {}; }
    void return_value(tokenization::TokenId token) noexcept { result = token; }
    void unhandled_exception() noexcept { failure = std::current_exception(); }

    tokenization::TokenId result{};
    std::exception_ptr failure;
  };

  PromptPass(PromptPass&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  PromptPass(const PromptPass&) = delete;
  PromptPass& operator=(const PromptPass&) = delete;
  PromptPass& operator=(PromptPass&&) = delete;
  ~PromptPass() {
    if (handle_ != nullptr)
      handle_.destroy();
  }

  /// Goes on to the next stop. Returns false once the pass has ended; rethrows
  /// what the pass threw.
  bool Resume() {
    if (handle_.done())
      return false;
    handle_.resume();
    if (handle_.promise().failure != nullptr)
      std::rethrow_exception(std::exchange(handle_.promise().failure, nullptr));
    return !handle_.done();
  }

  /// Runs the rest of the pass and returns its token.
  tokenization::TokenId Finish() {
    while (Resume()) {
    }
    return handle_.promise().result;
  }

private:
  explicit PromptPass(std::coroutine_handle<promise_type> handle) noexcept
      : handle_(handle) {}
  std::coroutine_handle<promise_type> handle_;
};

/// Advances two neighbouring pieces of a prompt layer by layer: the first piece
/// is always one stop ahead, because the second reads the keys, values and
/// recurrent state that the first leaves in the same layer. `select` is called
/// with 0 or 1 before a piece runs. Returns the token of the second piece.
template<typename Select>
tokenization::TokenId RunPromptPair(PromptPass& first, PromptPass& second,
                                    const Select& select) {
  bool more_first = true;
  bool more_second = true;
  while (more_first || more_second) {
    if (more_first) {
      select(0);
      more_first = first.Resume();
    }
    if (more_second) {
      select(1);
      more_second = second.Resume();
    }
  }
  return second.Finish();
}

}  // namespace superroc::hip::detail

#endif  // SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_HPP_
