// The tekken-num3 pre-tokenizer and BPE, checked against token ids produced
// by the official tokenizer for six strings. Reads the model file and the
// golden JSON named on the command line; skips (77) without them.
#include "src/models/qwen/tokenizer.hpp"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

std::string Join(const std::vector<superroc::tokenization::TokenId>& ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += std::to_string(ids[i]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::core::GgufReader;
  using superroc::json::Value;
  using superroc::tokenization::QwenTokenizer;
  using superroc::tokenization::TokenId;

  if (argc < 3) {
    std::cerr << "usage: tokenizer_test <model.gguf> <tokenizer_golden.json>\n";
    return 77;
  }

  std::string error;
  const auto reader = GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::cerr << "open failed: " << error << '\n';
    return EXIT_FAILURE;
  }
  const auto tokenizer = QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "tokenizer failed: " << error << '\n';
    return EXIT_FAILURE;
  }

  std::ifstream golden_file(argv[2]);
  if (!golden_file) {
    std::cerr << "cannot read golden file " << argv[2] << '\n';
    return EXIT_FAILURE;
  }
  std::ostringstream buffer;
  buffer << golden_file.rdbuf();
  Value golden;
  try {
    golden = superroc::json::parse(buffer.str());
  } catch (const std::exception& exc) {
    std::cerr << "golden parse failed: " << exc.what() << '\n';
    return EXIT_FAILURE;
  }
  const Value* cases = golden.find("cases");
  Check(cases != nullptr && cases->is_array() && !cases->empty(),
        "golden holds a non-empty cases array");
  if (cases == nullptr || !cases->is_array()) {
    return EXIT_FAILURE;
  }

  std::size_t checked = 0;
  for (const Value& item : cases->items()) {
    const std::string text = item.member_str("text");
    const Value* expected = item.find("ids");
    if (!expected || !expected->is_array()) {
      Check(false, "case has an ids array: " + text);
      continue;
    }
    std::vector<TokenId> want;
    want.reserve(expected->items().size());
    for (const Value& id : expected->items()) {
      want.push_back(static_cast<TokenId>(id.as_size()));
    }
    const std::vector<TokenId> got = tokenizer->Encode(text);
    Check(got == want,
          "'" + text + "': got [" + Join(got) + "], want [" + Join(want) + "]");
    if (got == want) {
      ++checked;
    }
    Check(tokenizer->Decode(got) == text,
          "'" + text + "' decodes back to its text");
  }

  // Each word starts with its own space. Splitting at these boundaries
  // lets us compare a long memoized span to independent short encodings.
  std::string joined;
  std::vector<TokenId> independent;
  for (int i = 0; i < 600; ++i) {
    std::string word = i % 3 == 0 ? " café" : " label" + std::to_string(i);
    joined += word;
    const auto ids = tokenizer->Encode(word);
    independent.insert(independent.end(), ids.begin(), ids.end());
  }
  Check(tokenizer->Encode(joined) == independent,
        "repeated pieces changed ids");

  Check(checked == cases->size(), "every golden case matched");
  Check(tokenizer->GetVocabSize() == 262144, "vocabulary size 262144");

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "tokenizer_test: ALL OK (" << checked << "/" << cases->size()
            << " golden strings)\n";
  return EXIT_SUCCESS;
}
