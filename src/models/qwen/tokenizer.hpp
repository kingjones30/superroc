#ifndef SUPERROC_TOKENIZATION_QWEN_TOKENIZER_HPP_
#define SUPERROC_TOKENIZATION_QWEN_TOKENIZER_HPP_

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace superroc::core {
class GgufReader;
}

#include "src/models/qwen/token_memo.hpp"

namespace superroc::tokenization {

using TokenId = std::uint32_t;

constexpr TokenId kInvalidTokenId = 0xFFFFFFFFU;

/// Configuration options for the tokenizer encoding pass.
struct TokenizerOptions {
  bool add_bos{false};
  bool add_eos{false};
  bool parse_special_tokens{true};
};

struct VocabularyLoadOptions {
  bool eager_decoded_tokens{true};
};

/// Deterministic, zero-allocation-on-query Qwen BPE Tokenizer.
class QwenTokenizer {
public:
  ~QwenTokenizer() = default;

  QwenTokenizer(const QwenTokenizer&) = delete;
  QwenTokenizer& operator=(const QwenTokenizer&) = delete;
  QwenTokenizer(QwenTokenizer&& other) noexcept = default;
  QwenTokenizer& operator=(QwenTokenizer&& other) noexcept = default;

  /// Creates a tokenizer by extracting vocabulary and merges from GGUF
  /// metadata.
  [[nodiscard]] static std::unique_ptr<QwenTokenizer> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Creates a tokenizer directly from token and merge lists (useful for tests
  /// and custom models).
  [[nodiscard]] static std::unique_ptr<QwenTokenizer> CreateFromVocabulary(
      std::span<const std::string> tokens, std::span<const std::string> merges,
      const std::unordered_map<std::string, TokenId>& special_tokens = {},
      std::string* error_msg = nullptr,
      VocabularyLoadOptions load_options = {});

  /// Encodes a UTF-8 text string into token IDs.
  [[nodiscard]] std::vector<TokenId> Encode(
      std::string_view text, const TokenizerOptions& options = {}) const;

  /// Decodes a sequence of token IDs into a UTF-8 string.
  [[nodiscard]] std::string Decode(std::span<const TokenId> tokens) const;

  /// Decodes a single token ID into its string representation.
  [[nodiscard]] std::string_view DecodeToken(TokenId token_id) const noexcept;
  /// Decodes a single token by value. This remains exact when eager decoded
  /// token construction was disabled at load time.
  [[nodiscard]] std::string DecodeTokenCopy(TokenId token_id) const;

  [[nodiscard]] std::size_t GetVocabSize() const noexcept {
    return id_to_token_.size();
  }

  [[nodiscard]] TokenId GetEosTokenId() const noexcept { return eos_token_id_; }
  [[nodiscard]] TokenId GetBosTokenId() const noexcept { return bos_token_id_; }
  [[nodiscard]] TokenId GetPadTokenId() const noexcept { return pad_token_id_; }
  [[nodiscard]] bool IsStopToken(TokenId token) const noexcept {
    if (token == kInvalidTokenId) {
      return false;
    }
    if (token == eos_token_id_ || token == endoftext_token_id_ ||
        token == speech_end_token_id_) {
      return true;
    }
    if (pre_tokenizer_ == PreTokenizer::kFlint) {
      for (TokenId id : flint_stop_ids_) {
        if (token == id) {
          return true;
        }
      }
    }
    if (pre_tokenizer_ == PreTokenizer::kMiniCpm5) {
      for (TokenId id : minicpm5_stop_ids_) {
        if (token == id) {
          return true;
        }
      }
    }
    if (pre_tokenizer_ == PreTokenizer::kGemma4) {
      for (TokenId id : gemma4_stop_ids_) {
        if (token == id) {
          return true;
        }
      }
    }
    // <|eot|> ends a Muse Glimmer turn. <|eom|> is only a channel boundary.
    // Its files name the same splitter "llama4" or "inkling2"; Inkling 2's own
    // end of turn is its eos. Qwen pre-tokenizers do not consult eot_token_id_.
    return (pre_tokenizer_ == PreTokenizer::kLlama4 ||
            pre_tokenizer_ == PreTokenizer::kInkling2) &&
           token == eot_token_id_;
  }

  [[nodiscard]] std::optional<TokenId> FindSpecialToken(
      std::string_view token_str) const noexcept;
  /// Whole-vocabulary lookup by exact piece text, any token type.
  [[nodiscard]] std::optional<TokenId> FindVocabToken(
      std::string_view text) const;
  [[nodiscard]] bool IsSpecialToken(TokenId id) const noexcept;

  // GLIMMER: tokenizer.ggml.pre == "llama4" is the GPT-4o splitter.
  [[nodiscard]] bool UsesLlama4PreTokenizer() const noexcept {
    return pre_tokenizer_ == PreTokenizer::kLlama4;
  }
  /// Inkling 2: the same GPT-4o splitter under the "inkling2" pre name.
  [[nodiscard]] bool UsesInkling2PreTokenizer() const noexcept {
    return pre_tokenizer_ == PreTokenizer::kInkling2;
  }
  /// Qwen4: same Unicode split as qwen35, with ignore_merges=true and no NFC.
  [[nodiscard]] bool UsesQwen4PreTokenizer() const noexcept {
    return pre_tokenizer_ == PreTokenizer::kQwen4;
  }
  /// Gemma 4: SPM-style BPE on raw UTF-8 (spaces escaped to U+2581, split on
  /// newline runs, `<0xXX>` byte fallback).
  [[nodiscard]] bool UsesGemma4PreTokenizer() const noexcept {
    return pre_tokenizer_ == PreTokenizer::kGemma4;
  }
  [[nodiscard]] bool AddBosToken() const noexcept { return add_bos_token_; }
  /// The BOS id a RAW prompt (no chat template) has to start with, or nullopt
  /// when this tokenizer does not ask for one: the GGUF
  /// tokenizer.ggml.add_bos_token flag together with a BOS id inside the
  /// vocabulary. Encode() stays flag-blind, so raw-prompt callers prepend
  /// RawPromptBos() themselves and chat renders keep their own framing.
  [[nodiscard]] std::optional<TokenId> RawPromptBos() const noexcept {
    if (!add_bos_token_ || bos_token_id_ == kInvalidTokenId ||
        bos_token_id_ >= id_to_token_.size()) {
      return std::nullopt;
    }
    return bos_token_id_;
  }
  /// Pieces before BPE. Round-trip alone does not prove the splitter.
  [[nodiscard]] std::vector<std::string> PreTokenizePieces(
      std::string_view text) const;
  /// Whether text[begin, end) shares a byte with the spelling of a special
  /// token anywhere in `text`, also one that begins before or ends behind it.
  [[nodiscard]] bool SpecialOverlaps(std::string_view text, std::size_t begin,
                                     std::size_t end) const;
  /// Vocabulary entries the tokenizer matches before BPE. Text that spells one
  /// of these is a control token only where the server itself writes it.
  [[nodiscard]] const std::vector<std::pair<std::string, TokenId>>&
  SpecialTokens() const noexcept {
    return special_token_list_;
  }

private:
  enum class PreTokenizer : std::uint8_t {
    kNone,
    kQwen35,
    // Qwen4: same Unicode split pattern as kQwen35, with ignore_merges=true
    // and without NFC normalization (matching llama.cpp qwen4).
    kQwen4,
    kLlama4,  // GLIMMER
    kLlama3,
    kFlint,  // numbers 1-3, CJK/kana isolated, then GPT-4o / kLlama4
    // MiniCPM5 (tokenizer.ggml.pre "minicpm5"): \p{N}{1,3}, then the GPT-2
    // regex, BPE with ignore_merges. Stops are <|im_end|> and </s>.
    kMiniCpm5,
    // North Mini Code (tokenizer.ggml.pre "cohere2moe"): digits grouped by
    // three from the right, then the TINY_AYA letter/punct/space split,
    // plain BPE per piece (no ignore_merges, no space cleaning).
    kCohere2Moe,
    // Inkling 2: the same GPT-4o split as kLlama4 (tokenizer.ggml.pre
    // "inkling2"), but no BOS and no space cleaning.
    kInkling2,
    // Raon-1 mini (tokenizer.ggml.pre "raon"): NFC, CJK runs apart, letter runs
    // that may span one space, digits in groups of three from the right.
    kRaon,
    // Tekken (tokenizer.ggml.pre "tekken-num3"): case-split words over every
    // letter or mark, digits in right-aligned groups of three, punctuation
    // and whitespace runs. No NFC, plain BPE per piece.
    kTekkenNum3,
    // Gemma 4 (tokenizer.ggml.model "gemma4"): SPM-style BPE. Every ASCII
    // space becomes U+2581, the normalized text is split only on newline
    // runs, merging starts from UTF-8 code points, and an unmatched symbol
    // falls back to its `<0xXX>` tokens.
    kGemma4,
    kHy4,  ///< Hy4.1 Flash: digits by three, CJK runs, then words and signs.
  };

  struct PairHash {
    std::size_t operator()(
        const std::pair<TokenId, TokenId>& p) const noexcept {
      return (static_cast<std::size_t>(p.first) << 32) ^
             static_cast<std::size_t>(p.second);
    }
  };

  /// Merge table entry: the rank that orders merges, and the token the pair
  /// merges into (kInvalidTokenId when the vocabulary has no such token).
  struct Merge {
    std::uint32_t rank;
    TokenId token;
  };

  QwenTokenizer() = default;
  // SUPERROC_TOKEN_MEMO_MB: memory for the tokens of long stretches of text
  // that come back with every turn. 32 by default, 0 keeps nothing.
  [[nodiscard]] static std::size_t MemoBytes();

  void InitializeByteTokens(bool eager_decoded_tokens = true);
  std::optional<TokenId> TryIgnoreMergesToken(std::string_view piece) const;
  std::vector<TokenId> BpeMergeChunk(std::string_view chunk) const;
  /// Gemma 4: merge one already-escaped, newline-free piece from its UTF-8
  /// code points and fall back to `<0xXX>` for a symbol the vocabulary lacks.
  std::vector<TokenId> BpeMergeGemma4Piece(std::string_view piece) const;
  std::vector<TokenId> BpeEncodeGemma4(std::string_view text) const;
  // Through the memo; EncodeStretch does the work.
  std::vector<TokenId> BpeEncodeText(std::string_view text) const;
  std::vector<TokenId> EncodeStretch(std::string_view text) const;

  std::vector<std::string> id_to_token_;
  std::vector<std::string> id_to_decoded_token_;
  std::unordered_map<std::string, TokenId> token_to_id_;
  std::unordered_map<std::pair<TokenId, TokenId>, Merge, PairHash> merge_ranks_;
  std::unordered_map<std::string, TokenId> special_token_to_id_;
  /// Special tokens in one contiguous list, scanned per Encode call.
  std::vector<std::pair<std::string, TokenId>> special_token_list_;
  // By first byte, longest first: the lengths of the special tokens and the
  // bytes they end with. Text that fits none of them needs no look-up.
  struct SpecialShape {
    std::size_t length{};
    std::bitset<256> last;
  };
  std::array<std::vector<SpecialShape>, 256> special_shapes_;
  std::size_t longest_special_{0};
  // Null in a tokenizer that was moved from.
  std::unique_ptr<TokenMemo> memo_{std::make_unique<TokenMemo>(MemoBytes())};
  struct SpecialMatch {
    std::size_t pos{std::string_view::npos};
    std::size_t length{};
    TokenId id{kInvalidTokenId};
  };
  // The longest special token that starts at `pos`; length 0 when none does.
  [[nodiscard]] SpecialMatch SpecialAt(std::string_view text,
                                       std::size_t pos) const;
  // The first special token at or after `pos`, the longest where two start
  // together; pos == npos when there is none.
  [[nodiscard]] SpecialMatch NextSpecial(std::string_view text,
                                         std::size_t pos) const;
  std::unordered_map<TokenId, bool> is_special_token_;

  std::array<TokenId, 256> byte_tokens_{};
  /// Gemma 4 only: byte token id -> byte value, for Decode.
  std::unordered_map<TokenId, std::uint8_t> byte_token_values_;
  TokenId bos_token_id_{kInvalidTokenId};
  TokenId eos_token_id_{kInvalidTokenId};
  TokenId eot_token_id_{kInvalidTokenId};  // tokenizer.ggml.eot_token_id
  /// <|tts_eos|> of MiniCPM-o: ends a reply meant to be spoken.
  TokenId speech_end_token_id_{kInvalidTokenId};
  TokenId endoftext_token_id_{kInvalidTokenId};
  TokenId pad_token_id_{kInvalidTokenId};
  bool add_bos_token_{false};  // GLIMMER: metadata flag, not Encode's default
  PreTokenizer pre_tokenizer_{PreTokenizer::kNone};
  bool ignore_merges_{false};
  // Flint generation_config eos extras: <|user|> <|observation|> <|developer|>.
  std::array<TokenId, 3> flint_stop_ids_{kInvalidTokenId, kInvalidTokenId,
                                         kInvalidTokenId};
  // MiniCPM5 eos list: <|im_end|> and </s>.
  std::array<TokenId, 2> minicpm5_stop_ids_{kInvalidTokenId, kInvalidTokenId};
  // Gemma 4 stops on <eos> and <turn|>, looked up when the file is read.
  std::array<TokenId, 2> gemma4_stop_ids_{kInvalidTokenId, kInvalidTokenId};
};

}  // namespace superroc::tokenization

#endif  // SUPERROC_TOKENIZATION_QWEN_TOKENIZER_HPP_
