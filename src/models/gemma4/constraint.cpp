#include "src/models/gemma4/constraint.hpp"

#include <string>

namespace superroc::models::gemma4 {

sampling::ConstraintVocabulary::Piece ConstraintPiece(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t token) {
  const bool stop = tokenizer.IsStopToken(token);
  if (!tokenizer.IsSpecialToken(token)) {
    return {tokenizer.DecodeTokenCopy(token), stop};
  }
  // The file types the template's markers control or user-defined, and the
  // loader registers them by name: the turn framing, the tool markers and the
  // image / audio / video ones. Their spelling stays out of the grammar's
  // trie, or a schema could be satisfied by a control token's text. The two
  // channel markers stay: the reply opens and closes its thought with them,
  // and the end-of-turn stops (among the specials) keep their flag so a
  // complete reply can stop.
  const auto text = tokenizer.DecodeTokenCopy(token);
  const bool channel =
      text == kConstraintChannelOpen || text == kConstraintChannelClose;
  return {channel ? text : std::string{}, stop};
}

}  // namespace superroc::models::gemma4
