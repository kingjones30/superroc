// North Mini Code: tokenizer dump and detokenize check.
// Usage: north_tokenize <gguf> encode [file]
//        north_tokenize <gguf> decode [file]
// encode: one line of token ids per input line (BOS when the tokenizer
// asks for it). The newline that ends a line is not part of the text; a
// carriage return before it is kept, so CRLF lines stay exact.
// decode: input lines of space-separated token ids; the decoded bytes of
// each line go to stdout followed by a newline.

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "usage: north_tokenize <gguf> encode|decode [file]\n";
    return 2;
  }
  const std::string mode = argv[2];
  if (mode != "encode" && mode != "decode") {
    std::cerr << "mode must be encode or decode\n";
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
  if (argc == 4) {
    file.open(argv[3], std::ios::binary);
    if (!file) {
      std::cerr << "cannot open " << argv[3] << "\n";
      return 1;
    }
    in = &file;
  }

  if (mode == "encode") {
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = tok->AddBosToken();
    std::string line;
    while (std::getline(*in, line)) {
      const auto ids = tok->Encode(line, options);
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) {
          std::cout << ' ';
        }
        std::cout << ids[i];
      }
      std::cout << '\n';
    }
  } else {
    std::string line;
    while (std::getline(*in, line)) {
      std::stringstream stream(line);
      std::vector<superroc::tokenization::TokenId> ids;
      std::string word;
      while (stream >> word) {
        ids.push_back(
            static_cast<superroc::tokenization::TokenId>(std::stoul(word)));
      }
      const std::string text = tok->Decode(ids);
      std::cout.write(text.data(), static_cast<std::streamsize>(text.size()));
      std::cout << '\n';
    }
  }
  if (in->bad()) {
    std::cerr << "read failed\n";
    return 1;
  }
  return 0;
}
