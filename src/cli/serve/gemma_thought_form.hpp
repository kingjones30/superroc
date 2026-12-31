#ifndef SUPERROC_SERVER_GEMMA_THOUGHT_FORM_HPP_
#define SUPERROC_SERVER_GEMMA_THOUGHT_FORM_HPP_

#include <optional>

#include "src/cli/serve/text_model_runner.hpp"

namespace superroc::server {

// The three tokens that open a thought: the channel mark, the word behind
// it, and the line break behind the word.
struct GemmaThoughtForm {
  TextRunnerToken open{0};
  TextRunnerToken word{0};
  TextRunnerToken line_break{0};
};

// Behind `<|channel>thought` only the line break may stand: what was chosen
// there becomes the line break of the form.
inline TextRunnerToken KeepThoughtForm(
    const std::optional<GemmaThoughtForm>& form, TextRunnerToken before,
    TextRunnerToken last, TextRunnerToken token) {
  if (form.has_value() && before == form->open && last == form->word) {
    return form->line_break;
  }
  return token;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GEMMA_THOUGHT_FORM_HPP_
