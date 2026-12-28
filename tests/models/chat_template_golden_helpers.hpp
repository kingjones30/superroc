#pragma once
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/env.hpp"
#include "src/core/json.hpp"
namespace superroc::testing::chat_goldens {

/// The recorded templates and tokens. A program that runs away from the
/// machine that built it finds them in the directory its driver names.
inline std::ifstream OpenGoldens() {
  const char* directory = ::superroc::core::GetEnv("SUPERROC_TEST_FIXTURES");
  return std::ifstream(
      directory != nullptr && directory[0] != '\0'
          ? std::string(directory) + "/chat_template_hf_goldens.json"
          : std::string(SUPERROC_CHAT_TEMPLATE_HF_GOLDENS),
      std::ios::binary);
}
namespace json = superroc::json;
inline void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

inline const json::Value& Required(const json::Value& object,
                                   std::string_view key) {
  const json::Value* value = object.find(std::string(key));
  Expect(value != nullptr, "Golden fixture is missing a required field");
  return *value;
}

inline const json::Value& GoldenCase(const json::Value& fixture,
                                     std::string_view model,
                                     std::string_view case_name) {
  return Required(Required(Required(fixture, model), "cases"), case_name);
}

inline std::string Sha256(std::string_view value) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(value.data());
  return superroc::crypto::Sha256Hex({data, value.size()});
}

template<typename Token>
std::string TokenSha256(std::span<const Token> tokens) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(tokens.size() * sizeof(std::uint32_t));
  for (const Token token : tokens) {
    const auto value = static_cast<std::uint32_t>(token);
    bytes.push_back(static_cast<std::uint8_t>(value));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8U));
    bytes.push_back(static_cast<std::uint8_t>(value >> 16U));
    bytes.push_back(static_cast<std::uint8_t>(value >> 24U));
  }
  return superroc::crypto::Sha256Hex(bytes);
}

}  // namespace superroc::testing::chat_goldens
