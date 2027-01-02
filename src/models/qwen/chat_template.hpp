#ifndef SUPERROC_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_
#define SUPERROC_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/reasoning.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::tokenization {

/// Chat message roles supported by the Qwen chat template.
enum class ChatRole : std::uint8_t {
  kSystem = 0,
  kDeveloper = 1,
  kUser = 2,
  kAssistant = 3,
  kTool = 4,
};

[[nodiscard]] constexpr std::string_view ToString(ChatRole role) noexcept {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      return "system";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "user";
}

/// A structured input message for chat formatting.
struct ChatMessage {
  ChatMessage() = default;
  ChatMessage(ChatRole message_role, std::string message_content,
              std::string message_name = {}, std::string message_thought = {})
      : role(message_role),
        content(std::move(message_content)),
        name(std::move(message_name)),
        thought(std::move(message_thought)) {}

  ChatRole role{ChatRole::kUser};
  std::string content;
  /// Server-built instructions following system/developer content. They are
  /// template framing (their tool-call delimiters must stay control tokens),
  /// except the byte ranges in framing_client_ranges: those hold client text
  /// (a response-format description, schema JSON) and are encoded as text.
  std::string framing_suffix;
  /// {offset, size} ranges of framing_suffix that hold client text, sorted.
  std::vector<std::pair<std::size_t, std::size_t>> framing_client_ranges;
  std::string name;     ///< Optional function/tool name
  std::string thought;  ///< Optional thinking/reasoning prefix
  std::string tool_call_id;
  bool tool_error{false};  ///< Anthropic tool_result metadata, never rendered.
  struct ImagePart {
    /// Insert an image before this byte of content. Equal offsets preserve
    /// input order; image-only messages use offset zero.
    std::size_t offset{0};
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
    /// The request asked for detail "low". Families with one image size
    /// ignore it.
    bool low_detail{false};
    // Audio shares the ordered media offsets. Exactly one payload is set.
    std::shared_ptr<const std::vector<float>> pcm{};
  };
  std::vector<ImagePart> images;

  struct ToolArgument {
    std::string name;
    std::string value;
    bool is_string{true};
  };

  struct ToolCall {
    std::string id;
    std::string name;
    std::vector<ToolArgument> arguments;
  };

  std::vector<ToolCall> tool_calls;
};

/// The text of a message and the server's instructions behind it, for a
/// renderer that writes both as plain text. Without the instructions the model
/// never sees the schema that its answer is held to.
[[nodiscard]] inline std::string TextWithInstructions(
    const ChatMessage& message) {
  return message.content + message.framing_suffix;
}

struct ChatTool {
  std::string name;
  std::string description;
  std::string parameters_json{"{}"};
  /// Complete validated HTTP tool object, preserving field order/extensions.
  std::string definition_json;
  /// 1.5 template namespace tool: groups member functions behind tool_search.
  /// Empty `namespace_tools` with is_namespace false is a plain function tool.
  /// 1.5 template namespace tool: groups member functions behind tool_search.
  /// False with empty `namespace_tools` is a plain function tool.
  bool is_namespace{false};
  /// 1.5 template defer_loading: nullopt absent, false explicitly eager, true
  /// deferred (plain tools, namespace tools, and namespace members).
  std::optional<bool> defer_loading;
  /// Member function tools of a namespace tool. A member's own defer_loading
  /// flag overrides the namespace's for schema rendering.
  std::vector<ChatTool> namespace_tools;
};

/// The literals that frame a native Qwen tool call. QwenChatTemplate renders
/// historical calls with these, and ScanQwenToolCall reads the same bytes
/// back, so the wire format cannot change in one direction only (#290).
struct QwenToolSyntax {
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kFunctionOpen = "<function=";
  static constexpr std::string_view kFunctionClose = "</function>";
  static constexpr std::string_view kParameterOpen = "<parameter=";
  static constexpr std::string_view kParameterClose = "</parameter>";
  /// The exact canonical opener the renderer writes. Requests constrained to
  /// the native dialect admit this spelling as an implicit reasoning boundary.
  static constexpr std::string_view kNativeCallOpen = "<tool_call>\n<function=";
};

/// One parameter exactly as the model wrote it, before the API surface decides
/// whether it is a string or JSON.
struct QwenToolCallParameter {
  std::string name;    ///< Spelled between "<parameter=" and ">".
  std::string value;   ///< Canonical framing newlines removed; all else kept.
  bool framed{false};  ///< The opening newline frame was present.
  /// Bytes of the scanned text consumed through this parameter. Recovery
  /// resumes here when the API surface rejects this parameter.
  std::size_t progress{0};
};

/// One call exactly as written, before schema interpretation.
struct QwenToolCallSyntax {
  std::string name;
  std::vector<QwenToolCallParameter> parameters;
  /// The parameter whose value ran to the end of the scan without a closing
  /// delimiter. `value` holds back a possible partial closing delimiter.
  std::optional<QwenToolCallParameter> unfinished;
  /// False for the "<tool_call>{json}</tool_call>" compatibility form.
  bool native{true};
  /// Payload of a JSON-form call whose closing envelope was found.
  std::string json_payload;
  /// Opened as the canonical QwenToolSyntax::kNativeCallOpen form.
  bool canonical_header{false};
  /// Both closing tags and every parameter delimiter were present.
  bool complete{false};
};

/// One scan step over a response. The caller keeps quote state and schema
/// interpretation; this result carries only the dialect bytes.
struct QwenToolCallScan {
  bool matched{false};  ///< `text` begins with QwenToolSyntax::kCallOpen.
  /// Bytes of `text` consumed before scanning resumes when the call is not
  /// accepted into the API output.
  std::size_t progress{0};
  /// Bytes of `text` belonging to a complete envelope.
  std::size_t end{0};
  /// The block is closed and the text ends there: only the line `</tool_call>`
  /// is not written (yet).
  bool lacks_last_line{false};
  std::optional<QwenToolCallSyntax> call;  ///< Absent when nothing parsed.
};

/// Scans the Qwen call beginning at `text[0]`, if any. Schema interpretation,
/// argument coercion and OpenAI shaping stay with the API surface.
[[nodiscard]] QwenToolCallScan ScanQwenToolCall(std::string_view text);

/// What a thought says that the prompt closes for a model that opens one itself
/// (Flint, the small LFM2.5 models). Such a model decides in its thought
/// whether to call a tool. Behind an empty one it leaves calls out or thinks in
/// the answer. The words count: with these Flint calls as if it had thought,
/// with "Simple request. Just answer." it left out every second call.
inline constexpr std::string_view kClosedThought = "No thinking needed.";

/// Formatting options for rendering a conversation into a text prompt.
struct ChatTemplateOptions {
  bool add_generation_prompt{true};
  /// The last message is an assistant's text that the model goes on with: its
  /// turn stays open behind the text, and no new one is opened.
  bool continue_final_message{false};
  bool enable_thinking{true};
  /// FLINT: the prompt opens the thought instead of leaving that to the model.
  bool open_thinking{false};
  /// The level, as a word of the maker's table (src/core/maker_profile.hpp).
  /// Empty for the template's own default.
  std::string reasoning_strength;
  /// False for a file whose own template has no levels: the prompt says
  /// nothing about one.
  bool names_level{true};
  /// GLIMMER: pinned template's `current_date`. Empty uses the system date;
  /// tests pin a fixed date for byte-identical renders.
  std::string current_date;
  /// 1.5 template response_format json_schema.schema, already in the
  /// template's tojson spelling. Empty means no response format.
  std::string json_schema_json;
  bool preserve_thinking{true};
  /// Every reply before the last question gets an empty thought.
  bool closes_old_thoughts{false};
  bool add_vision_id{false};
  bool require_tool_call{false};
  std::size_t max_output_bytes{1024ULL * 1024ULL};  ///< 1 MiB upper bound
  /// Tokens that the pictures of a prompt may take together. Counted from the
  /// headers of the files, before the first one is decoded.
  std::size_t max_image_tokens{std::numeric_limits<std::size_t>::max()};
  bool tool_cycle_reminder{false};
};

/// Why a prompt with more picture tokens than its limit is refused.
inline constexpr std::string_view kTooManyImageTokens =
    "image tokens exceed model context";

inline constexpr std::string_view kToolCycleReminder =
    "The same tool calls returned the same results three times. Try a "
    "different approach or report the blocker. Do not assume success.";

/// A byte span of the rendered prompt that came from a message. Content is
/// tokenized as text, never as framing: a `<|im_end|>` a client sends is the
/// character string the client wrote, not a turn end inside the prompt (#383).
struct ContentSpan {
  std::size_t offset{0};
  std::size_t size{0};
};

/// Takes the end of the last turn off a rendered chat again
/// (ChatTemplateOptions::continue_final_message).
inline void LeaveTurnOpen(std::string* rendered, std::string_view turn_end) {
  if (rendered->ends_with(turn_end))
    rendered->resize(rendered->size() - turn_end.size());
}

/// Longest Qwen3.8 vocabulary entry in bytes (Flash-Next GGUF, 248,320
/// tokens). A prompt of N tokens cannot render to more than N times this.
inline constexpr std::size_t kMaxRenderedBytesPerToken = 128;

/// Rendered-prompt bound for a session of `context_tokens`: any prompt that
/// fits the context passes, never below the 1 MiB default.
[[nodiscard]] std::size_t RenderedPromptBoundBytes(
    std::uint32_t context_tokens) noexcept;

/// Suffix opened for a new assistant turn, outside the stable conversation.
[[nodiscard]] std::string_view GenerationPrompt(bool enable_thinking);

/// The options for a model: what its maker's table makes of the settings.
[[nodiscard]] ChatTemplateOptions ResolveChatOptions(
    const MakerProfile& maker, const ReasoningOptions& reasoning,
    bool add_vision_id = false);

/// Put each run of tool results in the order of the calls they answer. Most
/// templates write a result without its id, so the model matches results to
/// calls by position, and clients that run tools in parallel send them in the
/// order they finish. A run with a result that answers none of the calls stays
/// as it was sent.
void OrderToolResults(std::vector<ChatMessage>* messages);

/// Deterministic, bounded Qwen ChatML formatter.
class QwenChatTemplate {
public:
  enum class Profile : std::uint8_t {
    kLegacyChatMl,
    kQwen38Reasoning,
    kQwen4,
    kMuseGlimmer,  // GLIMMER
    kLfm2,
    kMiniCpm5,
    kFlint,
    kNorth,
  };

  ~QwenChatTemplate() = default;

  QwenChatTemplate(const QwenChatTemplate&) = delete;
  QwenChatTemplate& operator=(const QwenChatTemplate&) = delete;
  QwenChatTemplate(QwenChatTemplate&&) noexcept = default;
  QwenChatTemplate& operator=(QwenChatTemplate&&) noexcept = default;

  /// Creates a chat template by extracting the template string from GGUF
  /// metadata.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Validates that a Qwen3.8 artifact carries a recognized, pinned chat
  /// template. Other Qwen model revisions retain their legacy formatter.
  [[nodiscard]] static bool ValidateGgufTemplate(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Creates a default Qwen ChatML template formatter.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateDefault(
      std::string_view raw_template = "");

  [[nodiscard]] std::string_view GetTemplateString() const noexcept {
    return template_string_;
  }
  [[nodiscard]] std::string_view GetTemplateSha256() const noexcept {
    return template_sha256_;
  }
  [[nodiscard]] Profile GetProfile() const noexcept { return profile_; }

  /// The formatter for a model file that this class renders.
  [[nodiscard]] static Profile ProfileFor(const core::GgufReader& reader);

  /// Agent Venus 35B carries the Qwen4 tokenizer and its own template.
  [[nodiscard]] static bool IsAgentVenusTemplate(std::string_view text);
  [[nodiscard]] std::string_view GetTemplateId() const noexcept;

  [[nodiscard]] static constexpr std::string_view
  OfficialTemplateSha256() noexcept {
    return "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
  }

  [[nodiscard]] static constexpr std::string_view
  UnslothArtifactTemplateSha256() noexcept {
    return "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce";
  }

  // Qwen4: Qwen4-35B-A3B GGUF chat template (11,670 chars).
  [[nodiscard]] static constexpr std::string_view
  Qwen4TemplateSha256() noexcept {
    return "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f";
  }

  // Its older form (11,373 chars): same text for every request, only the way it
  // writes the empty thought and a comment differ.
  [[nodiscard]] static constexpr std::string_view
  Qwen4TemplateSha256Older() noexcept {
    return "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78";
  }

  // GLIMMER: both muse-glimmer GGUFs carry this template.
  [[nodiscard]] static constexpr std::string_view
  MuseGlimmerTemplateSha256() noexcept {
    return "114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e";
  }

  // Same template, pretty-printed; renders byte-identical.
  [[nodiscard]] static constexpr std::string_view
  MuseGlimmerTemplateSha256Pretty() noexcept {
    return "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678";
  }

  // LFM2: the LFM2.5 GGUFs carry this template.
  [[nodiscard]] static constexpr std::string_view
  Lfm2TemplateSha256() noexcept {
    return "ea663864491de7ade391839479860ca95541f892f72665c73251fbd4643b1bef";
  }

  [[nodiscard]] static constexpr std::string_view
  MiniCpm5TemplateSha256() noexcept {
    return "cc945752db555d60949b16989df4ccfeb52a313d6b4b5c5229dd786e2e9fcf1c";
  }

  [[nodiscard]] static constexpr std::string_view
  FlintTemplateSha256() noexcept {
    return "7940f4ffa3275c36caa4a582f845aaad79da11018b3961e8fbcad6ae29733466";
  }

  // North Mini Code: the publisher template (stock file) and the seat
  // file's none-guard variant; both render the same bytes.
  [[nodiscard]] static constexpr std::string_view
  NorthTemplateSha256() noexcept {
    return "d8366efb9f07c571da620ce6a924594fc52c80273a0fbb46a38b643972df95fd";
  }

  [[nodiscard]] static constexpr std::string_view
  NorthSeatTemplateSha256() noexcept {
    return "f7287caba6e436a1b2471b07d048d38a72f0eaca13d05d200380ef9e58baf579";
  }

  /// Formats a list of messages into a deterministic UTF-8 prompt string.
  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
      const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
      std::vector<std::size_t>* image_offsets = nullptr,
      std::size_t* stable_prefix_bytes = nullptr,
      std::vector<ContentSpan>* content_spans = nullptr);

  /// Formats a list of messages using an explicit template profile.
  [[nodiscard]] static std::optional<std::string> RenderForProfile(
      Profile profile, std::span<const ChatMessage> messages,
      std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr,
      std::vector<std::size_t>* image_offsets = nullptr,
      std::size_t* stable_prefix_bytes = nullptr,
      std::vector<ContentSpan>* content_spans = nullptr);

  /// Formats messages and tokenizes the rendered prompt with the given
  /// tokenizer.
  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  [[nodiscard]] static std::optional<std::vector<TokenId>>
  RenderAndTokenizeForProfile(Profile profile, const QwenTokenizer& tokenizer,
                              std::span<const ChatMessage> messages,
                              std::span<const ChatTool> tools,
                              const ChatTemplateOptions& options = {},
                              std::string* error_msg = nullptr);

  /// The rendered prompt's bytes from `begin` to `end` as tokens: message
  /// content is read as text and everything else as framing (#383), so a
  /// control token a client spelled stays the characters it wrote. `begin` must
  /// fall on a token boundary. A slice that spells no vocabulary token gets the
  /// plain framing reading, which is what ordinary prompts get.
  [[nodiscard]] static std::vector<TokenId> EncodeRendered(
      const QwenTokenizer& tokenizer, std::string_view rendered,
      std::size_t begin, std::size_t end,
      std::span<const ContentSpan> content_spans,
      const TokenizerOptions& options);

private:
  QwenChatTemplate(std::string template_str, std::string template_sha256,
                   Profile profile)
      : template_string_(std::move(template_str)),
        template_sha256_(std::move(template_sha256)),
        profile_(profile) {}

  std::string template_string_;
  std::string template_sha256_;
  Profile profile_{Profile::kLegacyChatMl};
};

/// Suffix opened for a new assistant turn for a specific template profile.
[[nodiscard]] std::string_view GenerationPrompt(
    bool enable_thinking, QwenChatTemplate::Profile profile) noexcept;

/// The same for Qwen4 (`profile` kQwen4) or Qwen3.8.
[[nodiscard]] ChatTemplateOptions ResolveQwenChatOptions(
    const ReasoningOptions& reasoning, bool add_vision_id = false,
    QwenChatTemplate::Profile profile =
        QwenChatTemplate::Profile::kQwen38Reasoning);

}  // namespace superroc::tokenization

#endif  // SUPERROC_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_
