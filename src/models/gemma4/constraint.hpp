#ifndef SUPERROC_MODELS_GEMMA4_CONSTRAINT_HPP_
#define SUPERROC_MODELS_GEMMA4_CONSTRAINT_HPP_

#include <cstdint>
#include <string_view>

#include "src/core/json_constraint.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::models::gemma4 {

/// The thought channel the template opens and closes. These two are the only
/// control tokens a constrained reply may still write: the server's grammar
/// admits the header the model writes itself and holds the JSON behind the
/// end, and a token whose spelling is not in the vocabulary can never be
/// matched (src/core/json_constraint.cpp builds its trie from piece text).
inline constexpr std::string_view kConstraintChannelOpen = "<|channel>";
inline constexpr std::string_view kConstraintChannelClose = "<channel|>";

/// The constraint-vocabulary piece of one Gemma 4 token: the text the reply
/// would show (the tokenizer's decode, so the word mark U+2581 stands as a
/// space and a `<0xNN>` byte token as its byte), and whether it ends the turn.
/// A control or image token carries no text, so a grammar can never match its
/// spelling, except for the thought channel above; the end-of-turn stops keep
/// their flag, so a complete reply can still stop.
[[nodiscard]] sampling::ConstraintVocabulary::Piece ConstraintPiece(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t token);

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_CONSTRAINT_HPP_
