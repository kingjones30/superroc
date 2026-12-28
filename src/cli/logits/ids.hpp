#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace superroc::cli::logits {

struct Text {
  std::int64_t w = 0;
  std::vector<std::int32_t> ids;
};

// Reads both input forms. `vocab` is the model's token count; every id must
// be in [0, vocab). On failure `error` names the 1-based line and the
// function returns false.
bool ParseIds(std::istream& in, std::size_t vocab, std::vector<Text>* texts,
              std::string* error);

}  // namespace superroc::cli::logits
