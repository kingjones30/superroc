#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "src/cli/logits/ids.hpp"
#include "src/cli/logits/rows.hpp"
#include "src/cli/logits/write.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::cli::RowSink;
using superroc::cli::RowSource;
using superroc::cli::logits::ParseIds;
using superroc::cli::logits::Text;

void Fail(const std::string& why) {
  throw std::runtime_error(why);
}

void Check(bool ok, const std::string& why) {
  if (!ok)
    Fail(why);
}

class FakeRows final : public RowSource {
public:
  explicit FakeRows(std::size_t vocab, bool finite = true, bool sink_ok = true)
      : vocab_(vocab), finite_(finite), sink_ok_(sink_ok) {}

  std::size_t vocab() const override { return vocab_; }

  bool Run(std::span<const std::int32_t> ids, bool, const RowSink& sink,
           std::string* error) override {
    last_feed_ = ids.size();
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> row(vocab_);
      for (std::size_t v = 0; v < vocab_; ++v) {
        row[v] = static_cast<float>(ids[i] * 10 + static_cast<int>(v));
      }
      if (!finite_ && i == 0) {
        row[0] = std::numeric_limits<float>::quiet_NaN();
      }
      if (!sink_ok_) {
        *error = "write failed";
        return false;
      }
      if (!sink(row)) {
        return false;
      }
    }
    return true;
  }

  std::size_t last_feed_ = 0;

private:
  std::size_t vocab_;
  bool finite_;
  bool sink_ok_;
};

std::filesystem::path TempDir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

void ExpectParseFail(const std::string& input, std::size_t vocab,
                     const std::string& needle) {
  std::istringstream in(input);
  std::vector<Text> texts;
  std::string error;
  Check(!ParseIds(in, vocab, &texts, &error), "expected parse failure");
  Check(error.find(needle) != std::string::npos,
        "error '" + error + "' missing '" + needle + "'");
}

}  // namespace

int main() try {
  {
    std::istringstream in(
        "{\"ids\":[1,2,3],\"w\":7,\"positions\":[1]}\n"
        "{\"ids\":[0,1]}\n");
    std::vector<Text> texts;
    std::string error;
    Check(ParseIds(in, 8, &texts, &error), error);
    Check(texts.size() == 2 && texts[0].w == 7 && texts[0].ids.size() == 3 &&
              texts[1].w == 1 && texts[1].ids[1] == 1,
          "json lines");
  }
  {
    std::istringstream in("3 1 2 3\n2 0 1\n");
    std::vector<Text> texts;
    std::string error;
    Check(ParseIds(in, 8, &texts, &error), error);
    Check(texts.size() == 2 && texts[0].w == 0 && texts[1].w == 1 &&
              texts[1].ids[0] == 0,
          "plain lines");
  }

  ExpectParseFail("{\"ids\":[1]}\n{\"ids\":[99]}\n", 8, "line 2");
  ExpectParseFail("2 1\n", 8, "line 1");
  ExpectParseFail("2 1 2 3\n", 8, "line 1");
  ExpectParseFail("1 9\n", 8, "line 1");
  ExpectParseFail("{\"ids\":[1],\"w\":0}\n{\"ids\":[2],\"w\":0}\n", 8,
                  "line 2");
  ExpectParseFail("{\"w\":1}\n", 8, "line 1");
  ExpectParseFail("\n", 8, "line 1");
  ExpectParseFail("1 -1\n", 8, "line 1");

  const auto dir = TempDir("superroc-logits-test");
  std::vector<Text> texts(1);
  texts[0].w = 3;
  texts[0].ids = {1, 2, 4};
  FakeRows source(4);
  superroc::cli::logits::ManifestInfo info;
  info.version = "test";
  info.vocabulary = 4;
  info.path = "prompt";
  info.recipe = "tuned";
  std::string error;
  Check(superroc::cli::logits::PrepareOutDir(dir, texts, &error) == 0, error);
  std::ostringstream err;
  Check(superroc::cli::logits::WriteLogits(dir, texts, false, &source, info,
                                           err, &error) == 0,
        error);
  Check(source.last_feed_ == 2, "default feeds ids-1");
  const std::string bin = ReadAll(dir / "window-3.bin");
  Check(bin.size() == 2 * 4 * 4, "two rows of four floats");
  auto load = [&](std::size_t at) {
    float value = 0;
    std::uint32_t bits = static_cast<unsigned char>(bin[at]) |
                         (static_cast<unsigned char>(bin[at + 1]) << 8) |
                         (static_cast<unsigned char>(bin[at + 2]) << 16) |
                         (static_cast<unsigned char>(bin[at + 3]) << 24);
    std::memcpy(&value, &bits, 4);
    return value;
  };
  Check(load(0) == 10.F && load(4) == 11.F && load(16) == 20.F &&
            load(28) == 23.F,
        "exact little-endian bytes");
  Check(ReadAll(dir / "window-3.ids.json") == "[1,2,4]\n", "ids json");
  Check(std::filesystem::exists(dir / "manifest.json"), "manifest written");
  const auto manifest = superroc::json::parse(ReadAll(dir / "manifest.json"));
  Check(manifest.find("texts")->items()[0].find("sha256")->str() ==
            superroc::crypto::Sha256FileHex(dir / "window-3.bin"),
        "manifest sha256");

  const auto dir_all = TempDir("superroc-logits-all");
  FakeRows source_all(4);
  Check(superroc::cli::logits::PrepareOutDir(dir_all, texts, &error) == 0,
        error);
  Check(superroc::cli::logits::WriteLogits(dir_all, texts, true, &source_all,
                                           info, err, &error) == 0,
        error);
  Check(source_all.last_feed_ == 3, "all-rows feeds every id");
  Check(ReadAll(dir_all / "window-3.bin").size() == 3 * 4 * 4,
        "all-rows file size");

  Check(superroc::cli::logits::PrepareOutDir(dir, texts, &error) == 2,
        "refuse existing files");

  const auto dir_nan = TempDir("superroc-logits-nan");
  FakeRows nan_source(4, false, true);
  Check(superroc::cli::logits::PrepareOutDir(dir_nan, texts, &error) == 0,
        error);
  Check(superroc::cli::logits::WriteLogits(dir_nan, texts, false, &nan_source,
                                           info, err, &error) == 1,
        "non-finite row");
  Check(error.find("text 3") != std::string::npos &&
            error.find("row 0") != std::string::npos,
        error);
  Check(!std::filesystem::exists(dir_nan / "manifest.json"),
        "no manifest after a bad row");

  const auto dir_fail = TempDir("superroc-logits-fail");
  FakeRows fail_source(4, true, false);
  Check(superroc::cli::logits::PrepareOutDir(dir_fail, texts, &error) == 0,
        error);
  Check(superroc::cli::logits::WriteLogits(dir_fail, texts, false, &fail_source,
                                           info, err, &error) == 1,
        "failing sink");
  Check(!std::filesystem::exists(dir_fail / "manifest.json"),
        "no manifest when the sink fails");

  {
    struct FailBuf : std::streambuf {
      int overflow(int) override { return traits_type::eof(); }
      std::streamsize xsputn(const char*, std::streamsize) override {
        return 0;
      }
    } buf;
    std::ostream out(&buf);
    const float row[2] = {1.F, 2.F};
    Check(!superroc::cli::logits::WriteRowBytes(out, row), "failing stream");
  }

  std::filesystem::remove_all(dir);
  std::filesystem::remove_all(dir_all);
  std::filesystem::remove_all(dir_nan);
  std::filesystem::remove_all(dir_fail);
  std::cout << "PASS logits command\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
