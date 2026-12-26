// Unit tests for the reader of the int4 prefill route weights file
// (SUPERROC_INT4_WEIGHTS). The file comes with a model download, so every
// field of it is checked before use. CPU only. Plain main, PASS/FAIL lines,
// nonzero exit on any failure.

#include "src/models/qwen/hip/detail/int4_route_file.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using superroc::hip::detail::Int4RouteLine;
using superroc::hip::detail::Int4RouteTables;
using superroc::hip::detail::Int4RouteUse;
using superroc::hip::detail::Int4SigmaFitsModel;
using superroc::hip::detail::Int4SigmaScales;
using superroc::hip::detail::Int4TensorExtent;
using superroc::hip::detail::Int4WeightsHeader;
using superroc::hip::detail::kInt4GemmFormDefault;
using superroc::hip::detail::kInt4Sets;
using superroc::hip::detail::kInt4TensorKinds;
using superroc::hip::detail::ParseInt4Clip;
using superroc::hip::detail::ParseInt4Fine;
using superroc::hip::detail::ParseInt4Form;
using superroc::hip::detail::ParseInt4PackLds;
using superroc::hip::detail::ReadInt4RouteTables;
using superroc::hip::detail::ReadInt4SigmaScales;

int failures = 0;

void Check(bool condition, const std::string& message) {
  std::cout << (condition ? "PASS " : "FAIL ") << message << "\n";
  if (!condition) {
    ++failures;
  }
}

// A route file in memory: the header, the two tables, then `tail` bytes.
struct RouteImage {
  Int4WeightsHeader head;
  std::vector<std::uint64_t> offsets;
  std::vector<float> sigma;
  std::size_t tail = 0;

  RouteImage(std::uint32_t layers, std::uint32_t columns) {
    std::memcpy(head.magic, "A4W3", 4);
    head.layers = layers;
    head.columns = columns;
    head.fine_columns = columns / 2;
    head.clip = 3.F;
    offsets.assign(std::size_t{layers} * kInt4TensorKinds, 0);
    sigma.assign(std::size_t{kInt4Sets} * layers * columns, 0.5F);
  }
  [[nodiscard]] std::uint64_t TablesEnd() const {
    return sizeof(head) + offsets.size() * 8 + sigma.size() * sizeof(float);
  }
  [[nodiscard]] std::string Bytes() const {
    std::string out(reinterpret_cast<const char*>(&head), sizeof(head));
    out.append(reinterpret_cast<const char*>(offsets.data()),
               offsets.size() * 8);
    out.append(reinterpret_cast<const char*>(sigma.data()),
               sigma.size() * sizeof(float));
    out.append(tail, '\0');
    return out;
  }
};

std::filesystem::path temp_dir;

// Writes `bytes` to a file and runs the reader on it.
const char* Read(const std::string& bytes, Int4RouteTables& tables) {
  const auto path = temp_dir / "route.a4w";
  std::FILE* out = std::fopen(path.c_str(), "wb");
  if (out == nullptr ||
      std::fwrite(bytes.data(), 1, bytes.size(), out) != bytes.size()) {
    std::cout << "FAIL cannot write the test file\n";
    ++failures;
  }
  if (out != nullptr) {
    std::fclose(out);
  }
  std::FILE* in = std::fopen(path.c_str(), "rb");
  const char* wrong = ReadInt4RouteTables(in, tables);
  if (in != nullptr) {
    std::fclose(in);
  }
  return wrong;
}

bool Refused(const std::string& bytes, std::string_view message) {
  Int4RouteTables tables;
  const char* wrong = Read(bytes, tables);
  return wrong != nullptr &&
         std::string_view(wrong).find(message) != std::string_view::npos;
}

void TestGoodFile() {
  RouteImage image(2, 8);
  image.tail = 96;
  image.offsets[0] = image.TablesEnd();
  image.offsets[1] = image.TablesEnd() + 40;
  image.offsets[7] = image.TablesEnd() + 64;
  Int4RouteTables tables;
  const char* wrong = Read(image.Bytes(), tables);
  Check(wrong == nullptr, std::string("a well-formed file is read: ") +
                              (wrong != nullptr ? wrong : "ok"));
  Check(tables.head.layers == 2 && tables.head.columns == 8 &&
            tables.head.fine_columns == 4 && tables.head.clip == 3.F,
        "the header fields are returned");
  Check(tables.weights_offset.size() == 10 && tables.sigma.size() == 32,
        "the tables have the header's sizes");
  Check(tables.file_bytes == image.TablesEnd() + 96,
        "the file size is returned");
  Check(Int4TensorExtent(tables.weights_offset, tables.file_bytes,
                         image.offsets[0]) == 40,
        "a tensor ends where the next one starts");
  Check(Int4TensorExtent(tables.weights_offset, tables.file_bytes,
                         image.offsets[1]) == 24,
        "the next tensor is the nearest larger offset, in any table order");
  Check(Int4TensorExtent(tables.weights_offset, tables.file_bytes,
                         image.offsets[7]) == 32,
        "the last tensor ends at the end of the file");
  Check(Int4TensorExtent(tables.weights_offset, tables.file_bytes,
                         tables.file_bytes + 8) == 0,
        "an offset past the file has no bytes");
}

void TestHeader() {
  const auto with = [](auto change) {
    RouteImage image(2, 8);
    change(image);
    return image.Bytes();
  };
  const std::string_view not_route = "is not a route weights file";
  Check(Refused(with([](RouteImage& i) { i.head.magic[3] = '2'; }), not_route),
        "another magic is refused");
  Check(Refused(with([](RouteImage& i) { i.head.layers = 0; }), not_route),
        "zero layers are refused");
  Check(Refused(with([](RouteImage& i) { i.head.columns = 0; }), not_route),
        "zero columns are refused");
  Check(Refused(with([](RouteImage& i) { i.head.columns = 65537; }), not_route),
        "more than 65536 columns are refused");
  Check(
      Refused(with([](RouteImage& i) { i.head.fine_columns = 9; }), not_route),
      "more fine columns than columns are refused");
  for (const float clip : {std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(), 0.F, -3.F}) {
    Check(
        Refused(with([clip](RouteImage& i) { i.head.clip = clip; }), not_route),
        "a clip of " + std::to_string(clip) + " is refused");
  }
  Check(Refused(std::string("A4W3"), not_route),
        "a file shorter than the header is refused");
  Int4RouteTables tables;
  Check(ReadInt4RouteTables(nullptr, tables) != nullptr,
        "a file that did not open is refused");
}

void TestTablesMustFit() {
  const auto header_only = [](std::uint32_t layers, std::uint32_t columns) {
    RouteImage image(1, 1);
    image.head.layers = layers;
    image.head.columns = columns;
    image.head.fine_columns = 64;
    std::string bytes(reinterpret_cast<const char*>(&image.head),
                      sizeof(image.head));
    bytes.append(64, '\0');
    return bytes;
  };
  // 4 billion layers of 65536 columns would be petabytes of tables, and 4096
  // layers 2 GiB: both are over the limit for tables, whatever the file holds.
  Check(Refused(header_only(0xFFFFFFFFU, 65536), "is not a route weights file"),
        "a header that asks for petabytes of tables is refused");
  Check(Refused(header_only(4096, 65536), "is not a route weights file"),
        "tables over the size limit are refused");
  // A real model's shape on an 88-byte file: refused before anything is sized.
  Check(Refused(header_only(64, 5120), "is short"),
        "tables larger than the file are refused before they are sized");
  RouteImage cut(2, 8);
  std::string short_bytes = cut.Bytes();
  short_bytes.resize(short_bytes.size() - 1);
  Check(Refused(short_bytes, "is short"), "tables one byte short are refused");
}

void TestScales() {
  for (const float scale : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), -1.F}) {
    RouteImage image(2, 8);
    image.sigma[17] = scale;
    Check(Refused(image.Bytes(), "not a finite, non-negative number"),
          "an input scale of " + std::to_string(scale) + " is refused");
  }
  RouteImage zero(2, 8);
  zero.sigma[3] = 0.F;
  Int4RouteTables tables;
  Check(Read(zero.Bytes(), tables) == nullptr,
        "an input scale of zero is accepted");
}

void TestOffsets() {
  const std::string_view outside = "names weights outside the file";
  RouteImage past(2, 8);
  past.tail = 64;
  past.offsets[4] = past.TablesEnd() + 64;
  Check(Refused(past.Bytes(), outside),
        "an offset at the end of the file is refused");
  past.offsets[4] = past.TablesEnd() + (std::uint64_t{1} << 40);
  Check(Refused(past.Bytes(), outside), "an offset far past the file");
  RouteImage inside(2, 8);
  inside.tail = 64;
  inside.offsets[9] = sizeof(Int4WeightsHeader);
  Check(Refused(inside.Bytes(), outside),
        "an offset inside the tables is refused");
  inside.offsets[9] = inside.TablesEnd() - 1;
  Check(Refused(inside.Bytes(), outside),
        "an offset one byte before the end of the tables is refused");
  inside.offsets[9] = inside.TablesEnd();
  Int4RouteTables tables;
  Check(Read(inside.Bytes(), tables) == nullptr,
        "an offset right after the tables is accepted");
}

// A scale file in memory: magic A4S2, u32 layers, u32 columns, then 2 x
// layers x columns float32 input scales.
struct SigmaImage {
  char magic[4] = {'A', '4', 'S', '2'};
  std::uint32_t layers = 2;
  std::uint32_t columns = 8;
  std::vector<float> sigma;

  SigmaImage() {
    sigma.assign(std::size_t{kInt4Sets} * layers * columns, 0.5F);
  }
  [[nodiscard]] std::uint64_t Want() const {
    return 12 + std::uint64_t{kInt4Sets} * layers * columns * sizeof(float);
  }
  [[nodiscard]] std::string Bytes() const {
    std::string out(magic, 4);
    out.append(reinterpret_cast<const char*>(&layers), 4);
    out.append(reinterpret_cast<const char*>(&columns), 4);
    out.append(reinterpret_cast<const char*>(sigma.data()),
               sigma.size() * sizeof(float));
    return out;
  }
  void ResizeScales() {
    sigma.assign(std::size_t{kInt4Sets} * layers * columns, 0.5F);
  }
};

// Writes `bytes` to a file and runs the scale reader on it.
const char* ReadSigma(const std::string& bytes, Int4SigmaScales& scales) {
  const auto path = temp_dir / "scale.a4s";
  std::FILE* out = std::fopen(path.c_str(), "wb");
  if (out == nullptr ||
      std::fwrite(bytes.data(), 1, bytes.size(), out) != bytes.size()) {
    std::cout << "FAIL cannot write the test file\n";
    ++failures;
  }
  if (out != nullptr) {
    std::fclose(out);
  }
  std::FILE* in = std::fopen(path.c_str(), "rb");
  const char* wrong = ReadInt4SigmaScales(in, scales);
  if (in != nullptr) {
    std::fclose(in);
  }
  return wrong;
}

bool SigmaRefused(const std::string& bytes, std::string_view message) {
  Int4SigmaScales scales;
  const char* wrong = ReadSigma(bytes, scales);
  return wrong != nullptr &&
         std::string_view(wrong).find(message) != std::string_view::npos;
}

void TestSigmaGoodFile() {
  SigmaImage image;
  image.sigma[3] = 1.25F;
  image.sigma[31] = 0.F;
  Int4SigmaScales scales;
  const char* wrong = ReadSigma(image.Bytes(), scales);
  Check(wrong == nullptr, std::string("a well-formed scale file is read: ") +
                              (wrong != nullptr ? wrong : "ok"));
  Check(scales.layers == 2 && scales.columns == 8,
        "the scale header fields are returned");
  Check(scales.sigma.size() == 32, "the scales have the header's sizes");
  Check(scales.sigma[3] == 1.25F && scales.sigma[31] == 0.F,
        "the scale values are returned, zero included");
  Check(image.Bytes().size() == image.Want(),
        "the good file holds exactly 12 + 2 x layers x columns floats");
}

void TestSigmaHeader() {
  const std::string_view not_scale = "is not a column scale file";
  SigmaImage image;
  Check(SigmaRefused(
            [&] {
              SigmaImage bad = image;
              bad.magic[3] = '1';
              return bad.Bytes();
            }(),
            not_scale),
        "another magic is refused");
  Check(SigmaRefused(
            [&] {
              SigmaImage bad = image;
              bad.layers = 0;
              bad.ResizeScales();
              return bad.Bytes();
            }(),
            not_scale),
        "zero layers are refused");
  Check(SigmaRefused(
            [&] {
              SigmaImage bad = image;
              bad.columns = 0;
              bad.ResizeScales();
              return bad.Bytes();
            }(),
            not_scale),
        "zero columns are refused");
  Check(SigmaRefused(
            [&] {
              SigmaImage bad = image;
              bad.columns = 65537;
              bad.ResizeScales();
              return bad.Bytes();
            }(),
            not_scale),
        "more than 65536 columns are refused");
  Check(SigmaRefused(std::string("A4S2"), not_scale),
        "a file shorter than the header is refused");
  Int4SigmaScales scales;
  Check(ReadSigma(std::string(), scales) != nullptr,
        "an empty file is refused");
  Check(ReadInt4SigmaScales(nullptr, scales) != nullptr,
        "a file that did not open is refused");
}

void TestSigmaSize() {
  SigmaImage image;
  std::string short_bytes = image.Bytes();
  short_bytes.resize(short_bytes.size() - 1);
  Check(SigmaRefused(short_bytes, "is short"),
        "scales one byte short are refused");
  // A real model's shape on an 88-byte file: refused before anything is sized.
  SigmaImage model;
  model.layers = 64;
  model.columns = 5120;
  std::string header_only(model.Bytes().data(), 12 + 64);
  Check(SigmaRefused(header_only, "is short"),
        "scales larger than the file are refused before they are sized");
  Check(SigmaRefused(image.Bytes() + std::string(1, '\0'), "holds more than"),
        "a trailing byte past the scales is refused");
  SigmaImage huge;
  huge.layers = 0xFFFFFFFFU;
  huge.columns = 65536;
  std::string huge_head(huge.Bytes().data(), 12 + 64);
  Check(SigmaRefused(huge_head, "is not a column scale file"),
        "a header that asks for petabytes of scales is refused");
}

void TestSigmaScales() {
  for (const float scale : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), -1.F}) {
    SigmaImage image;
    image.sigma[17] = scale;
    Check(SigmaRefused(image.Bytes(), "not a finite, non-negative number"),
          "an input scale of " + std::to_string(scale) + " is refused");
  }
}

void TestSigmaFitsModel() {
  Check(Int4SigmaFitsModel(2, 8, 2, 8),
        "a scale file with the model's dims fits the model");
  Check(!Int4SigmaFitsModel(4, 8, 2, 8),
        "a scale file with more layers does not fit the model");
  Check(!Int4SigmaFitsModel(1, 8, 2, 8),
        "a scale file with fewer layers does not fit the model");
  Check(!Int4SigmaFitsModel(2, 16, 2, 8),
        "a scale file with other columns does not fit the model");
}

void TestParseClip() {
  float out = 0.F;
  Check(ParseInt4Clip(nullptr, 3.F, &out) == nullptr && out == 3.F,
        "an unset clip keeps the default");
  Check(ParseInt4Clip("", 3.F, &out) == nullptr && out == 3.F,
        "an empty clip keeps the default");
  Check(ParseInt4Clip("3", 3.F, &out) == nullptr && out == 3.F,
        "a clip of 3 is read");
  Check(ParseInt4Clip("2.5", 3.F, &out) == nullptr && out == 2.5F,
        "a clip of 2.5 is read");
  for (const char* bad : {"0", "-1", "abc", "3junk", "nan", "inf"}) {
    float rejected = 7.F;
    Check(ParseInt4Clip(bad, 3.F, &rejected) != nullptr,
          std::string("a clip of '") + bad + "' is refused");
  }
}

void TestParseForm() {
  int out = 7;
  Check(ParseInt4Form(nullptr, &out) == nullptr && out == kInt4GemmFormDefault,
        "an unset form keeps the tree default");
  Check(ParseInt4Form("", &out) == nullptr && out == kInt4GemmFormDefault,
        "an empty form keeps the tree default");
  Check(ParseInt4Form("0", &out) == nullptr && out == 0, "a form of 0 is read");
  Check(ParseInt4Form("1", &out) == nullptr && out == 1, "a form of 1 is read");
  Check(ParseInt4Form("2", &out) == nullptr && out == 2, "a form of 2 is read");
  Check(ParseInt4Form("3", &out) == nullptr && out == 3, "a form of 3 is read");
  for (const char* bad : {"4", "00", "0 ", " 0", "a", "10", "-1", "1x"}) {
    int rejected = 7;
    Check(ParseInt4Form(bad, &rejected) != nullptr,
          std::string("a form of '") + bad + "' is refused");
  }
}

void TestParsePackLds() {
  int out = 7;
  Check(ParseInt4PackLds(nullptr, &out) == nullptr && out == 0,
        "an unset pack-lds keeps the tree pack");
  Check(ParseInt4PackLds("", &out) == nullptr && out == 0,
        "an empty pack-lds keeps the tree pack");
  Check(ParseInt4PackLds("0", &out) == nullptr && out == 0,
        "a pack-lds of 0 keeps the tree pack");
  Check(ParseInt4PackLds("1", &out) == nullptr && out == 1,
        "a pack-lds of 1 is read");
  for (const char* bad : {"2", "01", "1 ", " 1", "true", "-1", "on"}) {
    int rejected = 7;
    Check(ParseInt4PackLds(bad, &rejected) != nullptr,
          std::string("a pack-lds of '") + bad + "' is refused");
  }
}

void TestParseFine() {
  std::size_t out = 0;
  Check(ParseInt4Fine(nullptr, 64, &out) == nullptr && out == 64,
        "an unset fine keeps the default");
  Check(ParseInt4Fine("", 64, &out) == nullptr && out == 64,
        "an empty fine keeps the default");
  Check(ParseInt4Fine("64", 64, &out) == nullptr && out == 64,
        "a fine of 64 is read");
  Check(ParseInt4Fine("0", 64, &out) == nullptr && out == 0,
        "a fine of 0 is read");
  Check(ParseInt4Fine("65536", 64, &out) == nullptr && out == 65536,
        "a fine of 65536 is read");
  for (const char* bad : {"65537", "-1", "6x", "1.5"}) {
    std::size_t rejected = 64;
    Check(ParseInt4Fine(bad, 64, &rejected) != nullptr,
          std::string("a fine of '") + bad + "' is refused");
  }
}

// The engine says "on" only when a product of a prompt pass takes the route. A
// file that opens for a model whose weights it cannot use is not "on". The
// words up to the count are the older line's, which other tools look for.
void TestRouteLine() {
  const auto says = [](const Int4RouteUse& use, std::string_view text) {
    return Int4RouteLine(use).find(text) != std::string::npos;
  };
  Int4RouteUse use;
  use.layers = 64;
  use.columns = 5120;
  use.fine_columns = 64;
  use.weights_file = true;
  use.products = 240;
  Check(Int4RouteLine(use) ==
            "prefill int4: on, 64 layers, 5120 columns, 64 fine, 240 products "
            "of every long prompt pass",
        "the line counts the routed products");
  use.weights_file = false;
  Check(says(use, "64 fine, scale file, 240 products"),
        "a scale file is named beside the count");
  use.products = 0;
  use.refused_type = "Q5_K";
  Check(says(use, "prefill int4: off") && says(use, "Q5_K") &&
            says(use, "SUPERROC_INT4_SIGMA"),
        "a scale file beside weights it cannot round is off, with their type");
  use.refused_type.clear();
  Check(says(use, "prefill int4: off") && says(use, "SUPERROC_INT4_SIGMA"),
        "a scale file for another model is off");
  use.weights_file = true;
  Check(says(use, "prefill int4: off") && says(use, "SUPERROC_INT4_WEIGHTS"),
        "a route file without a tensor of the model is off");
  use.products = 240;
  use.half_precision_pass = false;
  Check(says(use, "prefill int4: off"),
        "without a half-precision prompt pass the route is off");
}

}  // namespace

int main() {
  temp_dir =
      std::filesystem::temp_directory_path() /
      ("superroc-int4-route-" + std::to_string(static_cast<long>(getpid())));
  std::filesystem::create_directories(temp_dir);
  TestGoodFile();
  TestHeader();
  TestTablesMustFit();
  TestScales();
  TestOffsets();
  TestSigmaGoodFile();
  TestSigmaHeader();
  TestSigmaSize();
  TestSigmaScales();
  TestSigmaFitsModel();
  TestParseClip();
  TestParseFine();
  TestParseForm();
  TestParsePackLds();
  TestRouteLine();
  std::filesystem::remove_all(temp_dir);
  if (failures != 0) {
    std::cout << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "all int4 route file checks passed\n";
  return 0;
}
