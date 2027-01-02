#include "src/core/thought_quotes.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

namespace {

using superroc::sampling::ThoughtQuotes;
using superroc::sampling::ThoughtTags;

struct Case {
  std::string_view text;
  int quoted;  // ends that the thought only quotes
  bool ends;   // the real end is found
};

// Thoughts as models write them. The first group writes the end right behind
// the last sentence, the second on a line of its own, also inside strings.
const Case kCases[] = {
    {"Fine. It is 391.</think>The answer", 0, true},
    {"Fine.\n</think>\n\nThe answer", 0, true},
    {"the tag is `</think>` and the byte is 91. Done.</think>The tag", 1, true},
    {"ways to strip stray ``</think>`` tags. Ok.</think>x", 1, true},
    {"Code:\n```python\n    tag = \"</think>\"\n    idx = "
     "s.find(tag)\n```\nGood.</think>x",
     1, true},
    {"Code:\n```\n</think>\n```\n", 1, false},
    {"the text is:\n\n```\n</think>thought part A </think> thought part "
     "B</think>\n```\nSo first the end.</think>x",
     3, true},
    {"So the format is likely:\n\n```\n<some thought text>\n</think>\n\n"
     "<answer text>\n```\n\nSo we split.\n</think>\n\nx",
     1, true},
    {"like \"blah blah</think>Here is the\" text. Done.</think>x", 1, true},
    {"A log line reads: 'parser saw </think> at byte 91'. It's clear.</think>x",
     1, true},
    {"don't know if it's the user's or the users' tag.</think>x", 0, true},
    {"use re.sub(r'<think>.*?</think>', '', s) here. Ok.</think>x", 1, true},
    {"use re.sub(r\"^.*?\\</think>\", \"\", s, flags) here. Ok.</think>x", 1,
     true},
    {"The regex <think>.*?</think> is lazy. So done.</think>x", 1, true},
    {"a 5\" pipe and a 3' ladder.</think>x", 0, true},
    {"I use a stray ` here.\n\nNext paragraph, done.</think>x", 0, true},
    {"He said \"hello\" and \"bye\".</think>x", 0, true},
    {"Uses `foo`</think>x", 0, true},
    {"```\ncode\n```</think>x", 0, true},
    {" text is:\n\n```</think>I should explain```\nDone.</think>x", 1, true},
    {"prefix `</think>`, `<think>`, `answer`. Two sentences.</think>It", 1,
     true},
    {"- item\n  ```js\n  a.split('</think>')\n  ```\nok.</think>x", 1, true},
    {"</think>x", 0, true},
    {"nothing at all", 0, false},
    {"only quoted `</think>` here", 1, false},
    {"**bold** _it's_ \"it's 'nested' ok\" fine.</think>x", 0, true},
    {"f(\"a\\\"b</think>\") ok.</think>x", 1, true},
    {"a log line: 'parser saw </think> at byte 91'. So byte 91, tag is "
     "</think>. One sentence.\n</think>\n\nThe parser",
     2, true},
    {"Python can use \"\n</think>\". Function: marker = \"\n</think>\"\n idx. "
     "Code? likely.\n</think>\n\n```python",
     2, true},
    {"mention `\n</think>`? Actually re.sub(r'\n</think>', '', s) "
     "works.\n</think>\n\nIt",
     2, true},
    {"ughts mention </think>, and what is <think>... mention </think> ... "
     "actual closing </think>, regex.\n</think>\n\nIt",
     3, true},
    {"German: \"Das Tag </think> beendet den "
     "Denkteil.\"\nGood.\n</think>\n\nDas",
     1, true},
    {"Answer: \"It is 391.\"\n</think>\n\n\"It is 391.\"", 0, true},
    {"Use the code `x`\n</think>\n\nx", 0, true},
    // A string of code goes on behind the line break in it.
    {"assert split_reply(\"Reasoning\n</think>Answer\") == (\"Reasoning\", "
     "\"Answer\"). Good.\n</think>\n\nHere",
     1, true},
    {"If s = '\n</think>\n' it returns ['\n</think>', '\n']. If s = "
     "'\n</think>' too. Fine.\n</think>\n\nIt",
     3, true},
    {"It is a closing tag (</think>), and <i/> is none. Ok.\n</think>\n\nIt", 1,
     true},
    // Quotations that nobody closed, and letters in the plural.
    {"We need to answer user: \"What is the capital of Australia? Simple. Then "
     "the final answer.</think>x",
     0, true},
    {"We need to answer user: \"What is the capital of Australia? Simple. Then "
     "the final answer.\n</think>\n\nx",
     0, true},
    {"s t r a w b e r r y has 3 r's. Final.</think>x", 0, true},
    {"b e r r y has two r's\n</think>\n\nx", 0, true},
};

void Fail(const Case& test, std::size_t step, int quoted, bool ends) {
  std::cerr << "FAILED in pieces of " << step << ": " << quoted
            << " quoted, end " << ends << ", wanted " << test.quoted << ", "
            << test.ends << ": " << test.text << "\n";
  std::exit(1);
}

}  // namespace

int main() {
  const auto tags = std::make_shared<ThoughtTags>(
      ThoughtTags{.start = "<think>", .end = "</think>", .texts = nullptr});
  const auto mark = ThoughtQuotes::Marked(tags->end);
  for (const auto& test : kCases) {
    for (const std::size_t step :
         std::array<std::size_t, 4>{1, 3, 7, std::string_view::npos}) {
      ThoughtQuotes quotes(tags);
      std::string read;
      auto rest = test.text;
      while (!rest.empty() && quotes.inside()) {
        const auto piece = rest.substr(0, step);
        const auto marked = quotes.Read(piece);
        read += marked ? std::string_view(*marked) : piece;
        rest.remove_prefix(piece.size());
      }
      int quoted = 0;
      for (std::size_t at = 0; (at = read.find(mark, at)) != std::string::npos;
           ++at)
        ++quoted;
      if (quoted != test.quoted || quotes.inside() == test.ends)
        Fail(test, step, quoted, !quotes.inside());
      // Without the marks the text is the model's own.
      for (std::size_t at = 0; (at = read.find(mark, at)) != std::string::npos;)
        read.replace(at, mark.size(), tags->end);
      if (!test.text.starts_with(read))
        Fail(test, step, quoted, !quotes.inside());
    }
  }
  // A thought that the sampler cuts ends where it is cut.
  for (const std::string_view open :
       {"so print(\"Hel", "```python\nx = 1", "the tag `", "(see "}) {
    for (const bool cut : {false, true}) {
      ThoughtQuotes quotes(tags);
      if (quotes.Read(open))
        Fail(kCases[0], 0, 0, false);
      const bool marked = quotes.Read("\n</think>\n\n", cut).has_value();
      if (cut && (marked || quotes.inside()))
        Fail(Case{open, 0, true}, 0, marked, !quotes.inside());
    }
  }
  // An opener of a call that the thought spells with other tokens only shows
  // how a call looks. The one token opens a call, and behind it stand its
  // arguments.
  {
    auto calling = *tags;
    calling.calls = {"<tool_call>"};
    const auto read = [](const ThoughtTags& with,
                         std::initializer_list<std::string_view> pieces) {
      ThoughtQuotes quotes(std::make_shared<ThoughtTags>(with));
      std::string text;
      for (const auto piece : pieces) {
        const auto marked =
            quotes.inside() ? quotes.Read(piece) : std::optional<std::string>();
        text += marked ? std::string_view(*marked) : piece;
      }
      return text + (quotes.opened() ? "|" : "-") +
             (quotes.inside() ? "open" : "over");
    };
    const auto shown = ThoughtQuotes::Marked("<tool_call>");
    const auto expect = [](const std::string& got, const std::string& wanted) {
      if (got == wanted)
        return;
      std::cerr << "read " << got << "\nwanted " << wanted << "\n";
      std::exit(1);
    };
    expect(read(calling, {"It is\n\n<", "tool", "_call", ">\n<f", "</think>"}),
           "It is\n\n" + shown + "\n<f</think>|over");
    expect(read(calling, {"Now.\n", "<tool_call>", "a<tool", "_call> b"}),
           "Now.\n<tool_call>a<tool_call> b|open");
    expect(read(*tags, {"It is <", "tool", "_call", ">."}),
           "It is <tool_call>.|open");
    // The model opens the thought: only then is anything marked, and the first
    // end counts.
    calling.model_opens = true;
    calling.quotes_end = false;
    expect(read(calling, {"\n<think>", "a <tool", "_call> `", "</think>", "`"}),
           "\n<think>a " + shown + " `</think>`|over");
    expect(read(calling, {"<", "thi", "nk>a <tool_call", ">"}),
           "<think>a " + shown + "|open");
    expect(read(calling, {"<tool", "_call>"}), "<tool_call>-over");
    expect(read(calling, {"Yes: <tool", "_call>"}), "Yes: <tool_call>-over");
  }
  // Without tags nothing is read.
  ThoughtQuotes off;
  if (off.inside() || off.Read("`</think>`"))
    Fail(kCases[0], 0, 0, false);
  std::cout << "thought_quotes_test passed\n";
  return 0;
}
