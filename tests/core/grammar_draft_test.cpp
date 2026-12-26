#include "src/core/grammar_draft.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/sampling.hpp"

using superroc::json::parse;
using namespace superroc::sampling;

namespace {

// A reply read so far: the grammar state and its JSON layout.
struct Reply {
  explicit Reply(std::shared_ptr<const JsonConstraint> rules)
      : grammar(std::move(rules)), state(grammar->Start()) {}
  Reply& Read(std::string_view text) {
    for (const unsigned char byte : text) {
      state = layout.Follow(*grammar, state, byte);
      assert(!state.empty());
    }
    return *this;
  }
  [[nodiscard]] std::string Forced(std::size_t limit = 64) const {
    return ForcedText(*grammar, state, limit);
  }
  [[nodiscard]] ExpectedText Expected(std::size_t limit = 64) const {
    auto next = state;
    auto style = layout;
    return LikelyText(*grammar, &next, &style, limit);
  }
  [[nodiscard]] std::string Likely(std::size_t limit = 64) const {
    return Expected(limit).text;
  }
  std::shared_ptr<const JsonConstraint> grammar;
  JsonConstraint::State state;
  JsonLayout layout;
};

Reply Json(std::string_view schema, bool strict = true) {
  return Reply(JsonConstraint::Compile(parse(schema), strict));
}

constexpr std::string_view kPerson = R"({"type":"object","properties":{
  "name":{"type":"string"},"age":{"type":"integer"},
  "active":{"type":"boolean"},
  "level":{"type":"string","enum":["beginner","expert"]}},
  "required":["name","age","active","level"],"additionalProperties":false})";

void TestForcedText() {
  auto reply = Json(kPerson);
  // Whitespace may come first, so nothing is certain yet.
  assert(reply.Forced().empty());
  // A key that has begun has one spelling; the gap after it is open again.
  assert(reply.Read("{\"").Forced() == "name\"");
  assert(reply.Read("na").Forced() == "me\"");
  assert(reply.Forced(2) == "me");
  assert(reply.Forced(0).empty());
  // Inside a string and between number digits there is always a choice.
  assert(reply.Read("me\": \"Ada").Forced().empty());
  assert(reply.Read("\", \"age\": 3").Forced().empty());
  // One letter settles a boolean and an enumeration.
  assert(reply.Read("6, \"active\": t").Forced() == "rue");
  assert(reply.Read("rue, \"level\": \"").Forced().empty());
  assert(reply.Read("e").Forced() == "xpert\"");
  assert(reply.Read("xpert\"").Forced().empty());
  // The reply may end here.
  assert(reply.Read("}").Forced().empty());

  // Values that share a prefix stop where they part.
  const auto choice = [](std::string_view values) {
    auto rules = Json(R"({"type":"object","properties":{"v":{"type":"string",
      "enum":)" + std::string(values) +
                      R"(}},"required":["v"],"additionalProperties":false})");
    return rules.Read("{\"v\":\"");
  };
  assert(choice(R"(["north-east","north-west"])").Forced() == "north-");
  // Bytes, not characters: these two differ in the last byte of a character
  // and agree on its first one.
  assert(choice("[\"caf\xc3\xa9\",\"caf\xc3\xa8\"]").Forced() == "caf\xc3");
  assert(choice("[\"\xce\xb1\xce\xb2\xce\xb3\"]").Forced() ==
         "\xce\xb1\xce\xb2\xce\xb3\"");
  // A grammar without any text: the empty object still has open whitespace.
  assert(Json(R"({"type":"object","properties":{},
    "additionalProperties":false})")
             .Forced()
             .empty());
  // Nothing follows a state that no longer matches.
  assert(ForcedText(*reply.grammar, {}, 64).empty());
}

void TestLikelyText() {
  auto reply = Json(kPerson);
  assert(reply.Likely() == "{\"name\": \"");
  assert(reply.Read("{").Likely() == "\"name\": \"");
  assert(reply.Read("\"name\"").Likely() == ": \"");
  // The gap in front of an open value, as far as it goes.
  assert(reply.Read(": \"Ada\",").Likely() == " \"age\": ");
  // Digits and the comma are both legal.
  assert(reply.Read(" \"age\": 36").Likely().empty());
  assert(reply.Read(",").Likely() == " \"active\": ");
  assert(reply.Read(" \"active\": f").Likely() == "alse, \"level\": \"");
  assert(reply.Read("alse, \"level\": \"b").Likely() == "eginner\"}");
  assert(reply.Read("eginner\"}").Likely().empty());

  // The reply sets the style: here no whitespace at all.
  auto compact = Json(kPerson);
  compact.Read("{\"name\":\"Ada\",");
  assert(compact.Likely() == " \"age\":");
  assert(compact.Read("\"age\":36,").Likely() == "\"active\":");

  // One member per line, first with the usual two spaces, then with the
  // indentation the reply uses.
  constexpr std::string_view nested = R"({"type":"object","properties":{
    "id":{"type":"integer"},
    "place":{"type":"object","properties":{
      "city":{"type":"string"},"zip":{"type":"string"}},
      "required":["city","zip"],"additionalProperties":false},
    "tags":{"type":"array","items":{"type":"string"},"minItems":2,
      "maxItems":2}},
    "required":["id","place","tags"],"additionalProperties":false})";
  auto lines = Json(nested);
  assert(lines.Read("{\n").Likely() == "  \"id\": ");
  // A tokenizer keeps the last space for the word that follows.
  assert(lines.Read("   ").Likely() == " \"id\": ");
  assert(lines.Read(" \"id\": 7,").Likely() ==
         "\n    \"place\": {\n        \"city\": \"");
  assert(
      lines.Read("\n    \"place\": {\n        \"city\": \"Rome\",").Likely() ==
      "\n        \"zip\": \"");
  assert(lines.Read("\n        \"zip\": \"1\"").Likely() ==
         "\n    },\n    \"tags\": [\n        \"");
  // An array on one line does not change the object around it.
  assert(lines.Read("\n    },\n    \"tags\": [\"a\"").Likely() == ", \"");
  assert(lines.Read(", \"b\"").Likely() == "]\n}");
  // Spaces at the end of a line are a style too, once the reply shows them.
  auto trailing = Json(kPerson);
  trailing.Read("{\n  \"name\": \"Ada\",");
  assert(trailing.Likely() == "\n  \"age\": ");
  assert(trailing.Read("  ").Likely().empty());
  assert(trailing.Read("\n").Likely() == "  \"age\": ");
  assert(trailing.Read("  \"age\": 36,").Likely() == "  \n  \"active\": ");
  assert(trailing.Read("\n").Likely() == "  \"active\": ");
  // Blank lines are none: such a reply is only filling space.
  assert(trailing.Read("\n").Likely().empty());
  assert(trailing.Read("\n    ").Likely().empty());
  assert(trailing.Read("\"active\": t").Likely() == "rue,  \n  \"level\": \"");
  assert(trailing.Read("rue  \n").Likely().empty());
  // Braces and commas inside a string are not structure.
  auto quoted = Json(kPerson);
  quoted.Read("{\"name\": \"{,: }\",");
  assert(quoted.Likely() == " \"age\": ");

  // Optional members: the comma is a choice, the quote after it is not.
  auto optional = Json(R"({"type":"object","properties":{
    "a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}},
    "required":["a"],"additionalProperties":false})",
                       false);
  assert(optional.Read("{\"a\": 1").Likely().empty());
  assert(optional.Read(",").Likely() == " \"");
  assert(optional.Read(" \"b").Likely() == "\": ");
  // The limit is a byte count.
  assert(Json(kPerson).Likely(5) == "{\"nam");
}

void TestNativeTools() {
  using Format = JsonConstraint::ToolFormat;
  const auto schema = parse(R"({"type":"object","properties":{
    "city":{"type":"string"},"days":{"type":"integer"},
    "unit":{"type":"string","enum":["celsius","fahrenheit"]}},
    "required":["city","days","unit"],"additionalProperties":false})");
  const auto other = parse(R"({"type":"object","properties":{
    "zone":{"type":"string"}},"required":["zone"],
    "additionalProperties":false})");
  const auto call = [&](Format format, bool two) {
    std::vector<JsonConstraint::Tool> tools{
        {"get_weather", JsonConstraint::ToolParameters(schema, true, format)}};
    if (two)
      tools.push_back(
          {"get_time", JsonConstraint::ToolParameters(other, true, format)});
    return Reply(
        JsonConstraint::WithTools(nullptr, tools, true, false, format));
  };
  // Padding may come before a required call, so nothing is certain there.
  // One tool: everything up to the first choice of a parameter is expected.
  auto qwen = call(Format::kQwen, false);
  assert(qwen.Forced(256).empty());
  assert(qwen.Likely(256) ==
         "<tool_call>\n<function=get_weather>\n<parameter=");
  assert(qwen.Read("<").Forced(256) ==
         "tool_call>\n<function=get_weather>\n<parameter=");
  // Two tools: up to where their names part.
  auto two = call(Format::kQwen, true);
  assert(two.Likely(256) == "<tool_call>\n<function=get_");
  two.Read("<tool_call>\n<function=get_t");
  // The value may begin on the line of its tag, but the template breaks it.
  assert(two.Forced(256) == "ime>\n<parameter=zone>");
  assert(two.Likely(256) == "ime>\n<parameter=zone>\n");
  two.Read("ime>\n<parameter=zone>\nCET\n");
  // The value could go on, so its end is not certain, only likely.
  assert(two.Forced().empty() && two.Likely().empty());
  assert(two.Read("</").Forced().empty());
  assert(two.Likely(256) == "parameter>\n</function>\n</tool_call>");
  assert(two.Read("parameter>\n</").Forced(256) == "function>\n</tool_call>");
  auto line = call(Format::kQwen, true);
  line.Read("<tool_call>\n<function=get_time>\n<parameter=zone>CET");
  assert(line.Likely().empty());
  assert(line.Read("</").Likely() == "parameter>");
  // The tags of a call are fixed, and so is the line break of its template; the
  // end of a value is a guess, and with it all that follows.
  auto tags = call(Format::kQwen, true);
  tags.Read("<tool_call>\n<function=get_t");
  assert(tags.Expected(256).fixed == tags.Likely(256).size());
  tags.Read("ime>\n<parameter=zone>\nCET\n</");
  assert(tags.Expected(256).fixed == 0 && !tags.Likely(256).empty());
  tags.Read("parameter>\n</");
  assert(tags.Expected(256).fixed == tags.Likely(256).size());
  // A value that closes a tag of its own costs one proposal, never the reply:
  // from there on this value gets no more guesses.
  auto html = call(Format::kQwen, false);
  html.Read("<tool_call>\n<function=get_weather>\n<parameter=city>\n<p>");
  // The template ends a value with a tag at the start of a line.
  assert(html.Read("<b>x</").Likely().empty());
  assert(html.Read("b>\n</").Likely().starts_with("parameter>"));
  assert(html.Read("p>\n<p>y\n</").Likely().empty());
  assert(html.Read("p>\n</").Likely().empty());
  // The next value starts over.
  html.Read("parameter>\n<parameter=days>\n2\n</parameter>\n");
  assert(html.Likely(256).starts_with("<parameter=unit>\n"));
  auto two_texts = Reply(JsonConstraint::WithTools(
      nullptr,
      {{"write",
        JsonConstraint::ToolParameters(
            parse(R"({"type":"object","properties":{"page":{"type":"string"},
              "title":{"type":"string"}},"required":["page","title"],
              "additionalProperties":false})"),
            true, Format::kQwen)}},
      true, false, Format::kQwen));
  two_texts.Read(
      "<tool_call>\n<function=write>\n<parameter=page>\n<p>x\n</p>\n"
      "</parameter>\n<parameter=title>\nx\n</");
  assert(two_texts.Likely().starts_with("parameter>"));

  assert(call(Format::kDeepSeek, false)
             .Likely(256)
             .starts_with("<｜DSML｜tool_calls>\n<｜DSML｜invoke "
                          "name=\"get_weather\">\n"));
  assert(call(Format::kFlint, false)
             .Likely(256)
             .starts_with("<tool_call>get_weather<arg_key>"));
  auto json = call(Format::kJson, false);
  assert(json.Forced(256).starts_with(
      "<tool_call>{\"name\":\"get_weather\",\"arguments\":"));

  const auto lfm = JsonConstraint::Lfm2RequiredCall(
      {{"get_weather", schema}, {"set_alarm", other}}, false);
  Reply python(lfm);
  assert(python.Forced(64) == "[");
  assert(python.Read("[g").Forced(64) == "et_weather(");
  assert(python.Read("et_weather(c").Forced(64) == "ity=");
}

// Splits like a word tokenizer: quotes and punctuation keep a space in front,
// words do not cross them.
struct Words {
  std::vector<std::string> pieces{
      "",       "{\"", "name", "\":", " \"",      "age",   " ",      "4",
      "2",      ",",   "\",",  "Ada", "active",   " true", "true",   "}",
      " false", "\"",  "{",    "na",  "me",       "level", "expert", "\"}",
      "e",      "x",   "\n",   "BAD", "beginner", "{\"na", " f"};
  [[nodiscard]] std::uint32_t Id(std::string_view text) const {
    for (std::uint32_t id = 0; id < pieces.size(); ++id)
      if (pieces[id] == text)
        return id;
    assert(false && "unknown piece");
    return 0;
  }
  [[nodiscard]] std::vector<std::uint32_t> Ids(
      std::initializer_list<std::string_view> texts) const {
    std::vector<std::uint32_t> ids;
    for (const auto text : texts)
      ids.push_back(Id(text));
    return ids;
  }
};

std::shared_ptr<TokenConstraint> Bind(const Words& words, bool encoder) {
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = JsonConstraint::Compile(parse(kPerson), true);
  constraint->vocabulary = std::make_shared<ConstraintVocabulary>(
      static_cast<std::uint32_t>(words.pieces.size()), [&](std::uint32_t id) {
        return ConstraintVocabulary::Piece{words.pieces[id], id == 0};
      });
  if (encoder)
    constraint->encode = [words](std::string_view text) {
      // The tokenizer never writes "{\"na"; " true" and " false" are words.
      std::vector<std::uint32_t> ids;
      while (!text.empty()) {
        std::uint32_t best = UINT32_MAX;
        for (std::uint32_t id = 1; id < words.pieces.size(); ++id)
          if (words.pieces[id] != "{\"na" &&
              text.starts_with(words.pieces[id]) &&
              (best == UINT32_MAX ||
               words.pieces[id].size() > words.pieces[best].size()))
            best = id;
        if (best == UINT32_MAX)
          break;
        ids.push_back(best);
        text.remove_prefix(words.pieces[best].size());
      }
      return ids;
    };
  return constraint;
}

void TestTokens() {
  const Words words;
  const auto constraint = Bind(words, true);
  SamplerState sampler({.constraint = constraint});
  using Ids = std::vector<std::uint32_t>;
  const Ids none;
  // The tokenizer's split, up to the first open byte.
  assert(sampler.GrammarDraft({}, 8).tokens ==
         words.Ids({"{\"", "name", "\":", " \""}));
  assert(sampler.GrammarDraft({}, 2).tokens == words.Ids({"{\"", "name"}));
  assert(sampler.GrammarDraft({}, 0).tokens.empty());
  sampler.Accept(words.Ids({"{\"", "name", "\":", " \"", "Ada"}));
  assert(sampler.GrammarDraft({}, 8).tokens.empty());
  // After the drafter's own tokens.
  auto proposal = sampler.GrammarDraft(words.Ids({"\","}), 8);
  assert(proposal.legal == 1);
  assert(proposal.tokens == words.Ids({" \"", "age", "\":", " "}));
  // The first token the grammar refuses ends the drafted part; the expected
  // text goes on from the last one it admits.
  proposal = sampler.GrammarDraft(words.Ids({"\",", " \"", "BAD", "age"}), 8);
  assert(proposal.legal == 2);
  assert(proposal.tokens == words.Ids({"age", "\":", " "}));
  // The space of ` true` is not a token of its own.
  sampler.Accept(words.Ids({"\",", " \"", "age", "\":", " ", "4", "2", ","}));
  assert(sampler.GrammarDraft({}, 8).tokens ==
         words.Ids({" \"", "active", "\":"}));
  sampler.Accept(words.Ids({" \"", "active", "\":", " true", ",", " \"",
                            "level", "\":", " \"", "expert"}));
  // The end of the reply is left to the target.
  assert(sampler.GrammarDraft({}, 8).tokens == words.Ids({"\"}"}));
  proposal = sampler.GrammarDraft(words.Ids({"\"}"}), 8);
  assert(proposal.legal == 1 && proposal.tokens.empty());
  proposal = sampler.GrammarDraft(Ids{words.Id("\"}"), 0}, 8);
  assert(proposal.legal == 2 && proposal.tokens.empty());
  // Ids past the vocabulary are refused, not read.
  assert(sampler.GrammarDraft(Ids{99999}, 8).legal == 0);

  // A copy carries the layout; a new request starts without one.
  SamplerState compact({.constraint = constraint});
  compact.Accept(
      words.Ids({"{", "\n", " ", " ", " ", " ", "\"", "name", "\":"}));
  const auto copy = compact;
  assert(copy.GrammarDraft({}, 8).tokens == words.Ids({" \""}));
  auto lines = copy;
  lines.Accept(words.Ids({" \"", "Ada", "\","}));
  assert(lines.GrammarDraft({}, 3).tokens == words.Ids({"\n", " ", " "}));
  lines.ResetHistory({});
  assert(lines.GrammarDraft({}, 2).tokens == words.Ids({"{\"", "name"}));

  // Without a tokenizer: the longest tokens from the left, and none that a
  // longer token would replace.
  SamplerState longest({.constraint = Bind(words, false)});
  assert(longest.GrammarDraft({}, 8).tokens ==
         words.Ids({"{\"na", "me", "\":", " \""}));
  longest.Accept(words.Ids({"{\"", "name", "\":", " \"", "Ada", "\",", " \"",
                            "age", "\":", " ", "4", ","}));
  assert(longest.GrammarDraft({}, 8).tokens ==
         words.Ids({" \"", "active", "\":"}));

  // So does an encoder that starts every text with a token of its own.
  auto marked = Bind(words, true);
  marked->encode = [encode = marked->encode](std::string_view text) {
    auto ids = encode(text);
    ids.insert(ids.begin(), 0);
    return ids;
  };
  assert(SamplerState({.constraint = marked}).GrammarDraft({}, 8).tokens ==
         words.Ids({"{\"na", "me", "\":", " \""}));

  // Of the expected tokens, those in front of the first guess are fixed.
  auto bytes = std::make_shared<TokenConstraint>();
  bytes->grammar = JsonConstraint::WithTools(
      nullptr,
      {{"say", JsonConstraint::ToolParameters(
                   parse(R"({"type":"object","properties":{
                     "text":{"type":"string"}},"required":["text"],
                     "additionalProperties":false})"),
                   true, JsonConstraint::ToolFormat::kQwen)}},
      true, false, JsonConstraint::ToolFormat::kQwen);
  bytes->vocabulary =
      std::make_shared<ConstraintVocabulary>(257, [](std::uint32_t id) {
        return ConstraintVocabulary::Piece{
            id < 256 ? std::string(1, static_cast<char>(id)) : "", id == 256};
      });
  SamplerState call({.constraint = bytes});
  const auto read = [&](std::string_view text) {
    for (const unsigned char byte : text)
      call.Accept(byte);
  };
  read("<tool_call>\n<function=s");
  proposal = call.GrammarDraft({}, 8);
  assert(proposal.tokens.size() == 8 && proposal.fixed == 8);
  read("ay>\n<parameter=text>\nhi\n<");
  proposal = call.GrammarDraft(Ids{'/'}, 8);
  assert(proposal.legal == 1 && proposal.tokens.size() == 8 &&
         proposal.fixed == 0);

  // No constraint, no proposal; drafted tokens are none of its business.
  const SamplerState free;
  proposal = free.GrammarDraft(words.Ids({"BAD"}), 8);
  assert(proposal.legal == 1 && proposal.tokens.empty());
}

// Greedy replies under a schema take the model's best token as it is when the
// schema admits it: the masked choice would be the same one.
void TestLegalArgmax() {
  const Words words;
  const auto constraint = Bind(words, true);
  SamplerState sampler({.constraint = constraint});
  const auto reply =
      words.Ids({"{\"", "name",  "\":",    " \"", "Ada",    "\",",
                 " \"", "age",   "\":",    " ",   "4",      "2",
                 ",",   " \"",   "active", "\":", " true",  ",",
                 " \"", "level", "\":",    " \"", "expert", "\"}"});
  auto state = constraint->grammar->Start();
  std::vector<float> logits(words.pieces.size());
  for (const auto token : reply) {
    const auto mask = constraint->Allowed(state);
    const auto first_legal = static_cast<std::uint32_t>(
        std::ranges::find(*mask, std::uint8_t{1}) - mask->begin());
    for (std::uint32_t id = 0; id < words.pieces.size(); ++id) {
      const bool legal = (*mask)[id] != 0;
      std::ranges::fill(logits, 0.0F);
      logits[id] = 5;
      auto drawing = sampler;
      assert(sampler.CanSelectArgmax(id) == legal);
      assert(drawing.Sample(logits) == (legal ? id : first_legal));
    }
    state = constraint->vocabulary->Accept(*constraint->grammar, state, token);
    sampler.Accept(token);
  }
  // A complete reply can only stop.
  for (std::uint32_t id = 0; id < words.pieces.size(); ++id)
    assert(sampler.CanSelectArgmax(id) == (id == 0));

  // A reply whose best tokens the schema admits builds no mask, whichever way
  // its tokens are drawn.
  const auto fresh = Bind(words, true);
  SamplerState own({.constraint = fresh});
  std::vector<std::uint32_t> ids(words.pieces.size());
  std::iota(ids.begin(), ids.end(), 0U);
  for (std::size_t i = 0; i < reply.size(); ++i) {
    std::ranges::fill(logits, 0.0F);
    logits[reply[i]] = 5;
    // Greedy asks the grammar about its best token alone, so the upper part of
    // the row is enough.
    assert(own.NeedsConstraintMask() && own.PartialLogitSlack());
    if (i % 3 == 0) {
      own.DeferSample(reply[i]);
      assert(own.Sample(logits) == reply[i]);
    } else if (i % 3 == 1) {
      assert(own.Sample(PartialLogits{ids, logits, 0.0F, logits.size()}) ==
             reply[i]);
    } else {
      assert(own.Sample(logits) == reply[i]);
    }
    own.Accept(reply[i]);
  }
  assert(fresh->kept_masks() == 0);
  SamplerState astray({.constraint = fresh});
  std::ranges::fill(logits, 0.0F);
  logits[words.Id("BAD")] = 5;
  assert(astray.Sample(logits) != words.Id("BAD"));
  assert(fresh->kept_masks() == 1);
}

}  // namespace

/// A round of fixed tokens only replaces a draft of the head when it is no
/// shorter, or long enough to be the cheaper round anyway.
void TestAlone() {
  static_assert(GrammarAloneNeeds(0, 4) == 1);  // No head this round.
  static_assert(GrammarAloneNeeds(1, 4) == 1);
  static_assert(GrammarAloneNeeds(2, 4) == 2);
  static_assert(GrammarAloneNeeds(3, 4) == 3);
  static_assert(GrammarAloneNeeds(7, 4) == 4);
  static_assert(GrammarAloneNeeds(7, 2) == 2);
}

int main() {
  assert(GrammarDraftEnabled());
  TestForcedText();
  TestLikelyText();
  TestNativeTools();
  TestTokens();
  TestLegalArgmax();
  TestAlone();
  std::cout << "grammar drafts: forced text, layout, tools and tokens passed\n";
}
