// ling3_tokenizer_nfc_test.cpp -- tokenizer.ggml.normalizer.nfc on the Ling
// tokenizer. CPU only: compiles the tokenizer and the GGUF reader directly, no
// engine, no GPU. Reads the vocabulary and nothing else.
//
//   superroc_ling3_tokenizer_nfc_test <gguf> [--expect-nfc 0|1]
//
// Checks, in order:
//   1. the tokenizer reports the file's key ( LingTokenizer::nfc() ), and the
//      value matches --expect-nfc when given;
//   2. with nfc on, decomposed (NFD) and composed (NFC) spellings of the same
//      text encode to the SAME ids -- accented Latin, the emoji + accent mix,
//      and a special marker on either side of accented text;
//   3. with nfc off (the 3.0 files), Encode is unchanged: ASCII input encodes
//      identically with and without normalization, and the NFD / NFC pair is
//      reported (not gated) so the 3.0 behaviour is on record;
//   4. pure ASCII input encodes to the same ids either way, so the gate prompts
//      and the 3.0 path are untouched by the feature.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/ling3/tokenizer.hpp"

namespace l3 = ::superroc::models::ling3;

namespace {

int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, (msg));      \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

std::string Ids(const std::vector<std::int32_t>& v) {
  std::string s;
  char buf[16];
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i) s += ',';
    std::snprintf(buf, sizeof buf, "%d", v[i]);
    s += buf;
  }
  return s;
}

// UTF-8 escapes for the test strings, so the source stays ASCII.
std::string U8(const char* hex_bytes) {
  std::string out;
  for (const char* p = hex_bytes; *p;) {
    while (*p == ' ') ++p;
    if (!*p) break;
    out.push_back(static_cast<char>(std::strtol(p, nullptr, 16)));
    while (*p && *p != ' ') ++p;
  }
  return out;
}

struct Pair {
  const char* what;
  std::string nfc;
  std::string nfd;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <gguf> [--expect-nfc 0|1]\n", argv[0]);
    return 64;
  }
  int expect = -1;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--expect-nfc") == 0) {
      expect = std::atoi(argv[i + 1]);
    }
  }

  std::string err;
  auto reader = superroc::core::GgufReader::OpenFile(argv[1], &err);
  if (!reader) {
    std::fprintf(stderr, "FAIL open %s: %s\n", argv[1], err.c_str());
    return 2;
  }
  auto tok_opt = l3::LingTokenizer::FromGguf(*reader, &err);
  if (!tok_opt) {
    std::fprintf(stderr, "FAIL tokenizer: %s\n", err.c_str());
    return 2;
  }
  const l3::LingTokenizer& tok = *tok_opt;
  const auto key = reader->GetMetadataBool("tokenizer.ggml.normalizer.nfc");
  std::printf("file=%s\n  tokenizer.ggml.normalizer.nfc=%s  tokenizer.nfc()=%d  vocab=%u\n",
              argv[1], key.has_value() ? (*key ? "true" : "false") : "absent",
              tok.nfc() ? 1 : 0, tok.Size());
  CHECK(tok.nfc() == key.value_or(false), "tokenizer.nfc() disagrees with the metadata key");
  if (expect >= 0) {
    CHECK((tok.nfc() ? 1 : 0) == expect, "--expect-nfc disagrees with the file");
  }

  // The NFD spelling of "café" is "e" + U+0301; of "école" is "e" + U+0301 + "cole";
  // of "naïve" is "i" + U+0308; of "Ångström" is "A" + U+030A ... "o" + U+0308.
  // The emoji (U+1F600) is unaffected by NFC and must pass through untouched.
  const Pair pairs[] = {
      {"café", U8("63 61 66 c3 a9"), U8("63 61 66 65 cc 81")},
      {"école", U8("c3 a9 63 6f 6c 65"), U8("65 cc 81 63 6f 6c 65")},
      {"naïve", U8("6e 61 c3 af 76 65"), U8("6e 61 69 cc 88 76 65")},
      {"Ångström", U8("c3 85 6e 67 73 74 72 c3 b6 6d"), U8("41 cc 8a 6e 67 73 74 72 6f cc 88 6d")},
      {"😀 café", U8("f0 9f 98 80 20 63 61 66 c3 a9"), U8("f0 9f 98 80 20 63 61 66 65 cc 81")},
      {"<|role_end|> café", U8("3c 7c 72 6f 6c 65 5f 65 6e 64 7c 3e 20 63 61 66 c3 a9"),
       U8("3c 7c 72 6f 6c 65 5f 65 6e 64 7c 3e 20 63 61 66 65 cc 81")},
  };
  int same = 0;
  for (const Pair& p : pairs) {
    const auto a = tok.Encode(p.nfc);
    const auto b = tok.Encode(p.nfd);
    const bool eq = a == b;
    same += eq ? 1 : 0;
    std::printf("  %-18s nfc=%zu ids  nfd=%zu ids  %s\n", p.what, a.size(), b.size(),
                eq ? "same" : "DIFFERENT");
    if (!eq) {
      std::printf("    nfc: %s\n    nfd: %s\n", Ids(a).c_str(), Ids(b).c_str());
    }
    if (tok.nfc()) {
      CHECK(eq, "nfc on: NFD and NFC spellings must encode to the same ids");
    }
    // NFC of an already-NFC string is a fixed point.
    CHECK(tok.NfcNormalize(p.nfc) == p.nfc, "NfcNormalize is not a fixed point on NFC input");
  }
  if (tok.nfc()) {
    CHECK(tok.NfcNormalize(pairs[0].nfd) == pairs[0].nfc, "NfcNormalize does not compose e + U+0301");
  }

  // ASCII is untouched by construction, whichever way the key is set.
  const std::string ascii = "A train leaves at 9:15 and travels 210 km at 84 km/h. When does it arrive?";
  CHECK(tok.NfcNormalize(ascii) == ascii, "NfcNormalize changed pure ASCII");
  const auto ids_ascii = tok.Encode(ascii);
  std::printf("  ascii prompt: %zu ids (NfcNormalize is the identity on it)\n", ids_ascii.size());
  const auto ids_ascii2 = tok.Encode(l3::LingTokenizer::NfcNormalize(ascii));
  CHECK(ids_ascii == ids_ascii2, "Encode differs after normalizing ASCII input");

  if (failures != 0) {
    std::printf("FAIL: %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS: nfc=%d, %d/%d NFD/NFC pairs agree, ASCII unchanged\n", tok.nfc() ? 1 : 0,
              same, (int) (sizeof(pairs) / sizeof(pairs[0])));
  return 0;
}
