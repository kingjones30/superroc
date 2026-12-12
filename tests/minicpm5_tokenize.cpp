// MiniCPM5: one line of token ids per input line, with BOS when the
// tokenizer asks for it.
// Usage: minicpm5_tokenize <gguf> [file]
// A missing file reads stdin. The newline that ends a line is not part of
// the text. A carriage return before that newline is stripped.

#include <fstream>
#include <iostream>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: minicpm5_tokenize <gguf> [file]\n";
    return 2;
  }

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::cerr << "gguf: " << error << "\n";
    return 1;
  }
  auto tok =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tok) {
    std::cerr << "tokenizer: " << error << "\n";
    return 1;
  }

  std::ifstream file;
  std::istream* in = &std::cin;
  if (argc == 3) {
    file.open(argv[2], std::ios::binary);
    if (!file) {
      std::cerr << "cannot open " << argv[2] << "\n";
      return 1;
    }
    in = &file;
  }

  superroc::tokenization::TokenizerOptions options;
  options.add_bos = tok->AddBosToken();

  std::string line;
  while (std::getline(*in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const auto ids = tok->Encode(line, options);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (i != 0) {
        std::cout << ' ';
      }
      std::cout << ids[i];
    }
    std::cout << '\n';
  }
  if (in->bad()) {
    std::cerr << "read failed\n";
    return 1;
  }
  return 0;
}
