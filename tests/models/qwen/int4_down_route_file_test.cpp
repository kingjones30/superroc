// Unit tests for the reader of the rotated FFN down weights file
// (SUPERROC_INT4_DOWN_WEIGHTS) and for the host Hadamard helpers. CPU only.
// Plain main, PASS/FAIL lines, nonzero exit on any failure.

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/hip/detail/int4_route_file.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

using superroc::hip::detail::FwhtBlock;
using superroc::hip::detail::Int4RotFitsModel;
using superroc::hip::detail::Int4RotHeader;
using superroc::hip::detail::Int4RotTables;
using superroc::hip::detail::IsInt4RotBlock;
using superroc::hip::detail::ParseInt4DownRot;
using superroc::hip::detail::ReadInt4RotWeights;
using superroc::hip::detail::RotateRow;

int failures = 0;

void Check(bool condition, const std::string& message) {
  std::cout << (condition ? "PASS " : "FAIL ") << message << "\n";
  if (!condition) {
    ++failures;
  }
}

// A rotated down weights file in memory.
struct RotImage {
  Int4RotHeader head;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint32_t> kout;
  std::vector<float> sigma;
  std::vector<float> smooth;
  std::vector<std::uint8_t> payload;
  bool smoothed = false;
  std::size_t trailing = 0;

  RotImage(const char* magic, std::uint32_t layers, std::uint32_t columns,
           std::uint32_t rows, std::uint32_t block) {
    std::memcpy(head.magic, magic, 4);
    head.layers = layers;
    head.columns = columns;
    head.rows = rows;
    head.fine_columns = columns / 2;
    head.clip = 3.F;
    head.block = block;
    head.reserved = 0;
    smoothed = std::memcmp(magic, "A4R2", 4) == 0;
    offsets.assign(layers, 0);
    kout.assign(layers, 64);
    sigma.assign(std::size_t{layers} * columns, 0.5F);
    if (smoothed) {
      smooth.assign(std::size_t{layers} * columns, 1.25F);
    }
    const std::size_t one =
        std::size_t{rows} * (64 / 2) + std::size_t{rows} * sizeof(float);
    payload.assign(one * layers, 1);
    const std::uint64_t start = TablesEnd();
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
      offsets[layer] = start + std::uint64_t{layer} * one;
    }
  }
  [[nodiscard]] std::uint64_t TablesEnd() const {
    std::uint64_t end = sizeof(head) + offsets.size() * 8 + kout.size() * 4 +
                        sigma.size() * sizeof(float);
    if (smoothed) {
      end += smooth.size() * sizeof(float);
    }
    return end;
  }
  [[nodiscard]] std::string Bytes() const {
    std::string out(reinterpret_cast<const char*>(&head), sizeof(head));
    out.append(reinterpret_cast<const char*>(offsets.data()),
               offsets.size() * 8);
    out.append(reinterpret_cast<const char*>(kout.data()), kout.size() * 4);
    out.append(reinterpret_cast<const char*>(sigma.data()),
               sigma.size() * sizeof(float));
    if (smoothed) {
      out.append(reinterpret_cast<const char*>(smooth.data()),
                 smooth.size() * sizeof(float));
    }
    out.append(reinterpret_cast<const char*>(payload.data()), payload.size());
    out.append(trailing, '\0');
    return out;
  }
};

std::filesystem::path temp_dir;

const char* Read(const std::string& bytes, Int4RotTables& tables,
                 std::size_t want_rot = 0) {
  const auto path = temp_dir / "down.a4r";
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
  const char* wrong = ReadInt4RotWeights(in, tables, want_rot);
  if (in != nullptr) {
    std::fclose(in);
  }
  return wrong;
}

bool Refused(const std::string& bytes, std::string_view message,
             std::size_t want_rot = 0) {
  Int4RotTables tables;
  tables.head.layers = 99;
  const char* wrong = Read(bytes, tables, want_rot);
  const bool refused =
      wrong != nullptr &&
      std::string_view(wrong).find(message) != std::string_view::npos;
  if (refused && tables.head.layers != 99) {
    return false;
  }
  return refused;
}

void TestGoodFile(const char* magic) {
  RotImage image(magic, 2, 256, 4, 256);
  image.sigma[3] = 1.25F;
  image.sigma[7] = 0.F;
  Int4RotTables tables;
  const char* wrong = Read(image.Bytes(), tables);
  Check(wrong == nullptr,
        std::string("a well-formed ") + magic +
            " file is read: " + (wrong != nullptr ? wrong : "ok"));
  Check(tables.head.layers == 2 && tables.head.columns == 256 &&
            tables.head.rows == 4 && tables.head.fine_columns == 128 &&
            tables.head.clip == 3.F && tables.head.block == 256,
        std::string(magic) + " header fields are returned");
  Check(tables.weights_offset.size() == 2 && tables.weights_kout.size() == 2 &&
            tables.sigma.size() == 512,
        std::string(magic) + " tables have the header's sizes");
  Check(tables.sigma[3] == 1.25F && tables.sigma[7] == 0.F,
        std::string(magic) + " input scales are returned, zero included");
  if (std::memcmp(magic, "A4R2", 4) == 0) {
    Check(tables.smooth.size() == 512 && tables.smooth[0] == 1.25F,
          "A4R2 smoothing scales are returned");
  } else {
    Check(tables.smooth.empty(), "A4R1 leaves the smoothing scales empty");
  }
  Check(tables.file_bytes == image.Bytes().size(),
        std::string(magic) + " file size is returned");
  Check(Read(image.Bytes(), tables, 256) == nullptr,
        std::string(magic) +
            " accepts SUPERROC_INT4_DOWN_ROT equal to the block");
}

void TestHeader() {
  const auto with = [](auto change) {
    RotImage image("A4R1", 2, 256, 4, 256);
    change(image);
    return image.Bytes();
  };
  const std::string_view not_rot = "is not a rotated int4 weights file";
  Check(Refused(with([](RotImage& i) { i.head.magic[3] = '3'; }), not_rot),
        "another magic is refused");
  Check(Refused(with([](RotImage& i) { i.head.layers = 0; }), not_rot),
        "zero layers are refused");
  Check(Refused(with([](RotImage& i) { i.head.columns = 0; }), not_rot),
        "zero columns are refused");
  Check(Refused(with([](RotImage& i) { i.head.columns = 65537; }), not_rot),
        "more than 65536 columns are refused");
  Check(Refused(with([](RotImage& i) { i.head.rows = 0; }), not_rot),
        "zero rows are refused");
  Check(Refused(with([](RotImage& i) { i.head.fine_columns = 257; }), not_rot),
        "more fine columns than columns are refused");
  for (const float clip : {std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(), 0.F, -3.F}) {
    Check(Refused(with([clip](RotImage& i) { i.head.clip = clip; }), not_rot),
          "a clip of " + std::to_string(clip) + " is refused");
  }
  Check(Refused(with([](RotImage& i) { i.head.block = 64; }), not_rot),
        "a block other than 128 or 256 is refused");
  Check(Refused(with([](RotImage& i) {
                  i.head.block = 128;
                  i.head.columns = 192;
                  i.sigma.assign(std::size_t{i.head.layers} * i.head.columns,
                                 0.5F);
                }),
                not_rot),
        "columns that the block does not divide are refused");
  Check(Refused(with([](RotImage& i) { i.head.reserved = 1; }), not_rot),
        "a nonzero reserved field is refused");
  Check(Refused(std::string("A4R1"), not_rot),
        "a file shorter than the header is refused");
  Int4RotTables tables;
  Check(ReadInt4RotWeights(nullptr, tables, 0) != nullptr,
        "a file that did not open is refused");
  Check(IsInt4RotBlock(128) && IsInt4RotBlock(256) && !IsInt4RotBlock(64) &&
            !IsInt4RotBlock(0),
        "IsInt4RotBlock accepts 128 and 256");
}

void TestShortAndTrailing() {
  RotImage image("A4R1", 2, 256, 4, 256);
  std::string short_bytes = image.Bytes();
  short_bytes.resize(short_bytes.size() - 1);
  Check(Refused(short_bytes, "does not match its packed width") ||
            Refused(short_bytes, "is short"),
        "a file one byte short is refused");
  std::string header_only(reinterpret_cast<const char*>(&image.head),
                          sizeof(image.head));
  Check(Refused(header_only, "is short"),
        "tables larger than the file are refused");
  RotImage trail("A4R1", 2, 256, 4, 256);
  trail.trailing = 1;
  Check(Refused(trail.Bytes(), "holds more than"),
        "a trailing byte past the tensors is refused");
  RotImage huge("A4R1", 1, 256, 4, 256);
  huge.head.layers = 0xFFFFFFFFU;
  huge.head.columns = 65536;
  std::string huge_head(reinterpret_cast<const char*>(&huge.head),
                        sizeof(huge.head));
  huge_head.append(64, '\0');
  Check(Refused(huge_head, "is not a rotated int4 weights file"),
        "a header that asks for petabytes of tables is refused");
}

void TestScales() {
  for (const float scale : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), -1.F}) {
    RotImage image("A4R1", 2, 256, 4, 256);
    image.sigma[17] = scale;
    Check(Refused(image.Bytes(), "not a finite, non-negative number"),
          "an input scale of " + std::to_string(scale) + " is refused");
  }
  for (const float scale :
       {std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(), 0.F, -1.F}) {
    RotImage image("A4R2", 2, 256, 4, 256);
    image.smooth[5] = scale;
    Check(Refused(image.Bytes(), "smoothing scales are short or bad"),
          "a smoothing scale of " + std::to_string(scale) + " is refused");
  }
}

void TestOffsets() {
  RotImage past("A4R1", 2, 256, 4, 256);
  past.offsets[1] = past.TablesEnd() + past.payload.size();
  Check(Refused(past.Bytes(), "outside the file") ||
            Refused(past.Bytes(), "is short") ||
            Refused(past.Bytes(), "does not match"),
        "an offset at the end of the file is refused");
  RotImage inside("A4R1", 2, 256, 4, 256);
  inside.offsets[0] = sizeof(Int4RotHeader);
  Check(Refused(inside.Bytes(), "outside the file"),
        "an offset inside the tables is refused");
}

void TestModelAndBlock() {
  Check(Int4RotFitsModel(2, 256, 4, 2, 256, 4),
        "a rotated file with the model's sizes fits the model");
  Check(!Int4RotFitsModel(4, 256, 4, 2, 256, 4),
        "a rotated file with more layers does not fit the model");
  Check(!Int4RotFitsModel(1, 256, 4, 2, 256, 4),
        "a rotated file with fewer layers does not fit the model");
  Check(!Int4RotFitsModel(2, 128, 4, 2, 256, 4),
        "a rotated file with other columns does not fit the model");
  Check(!Int4RotFitsModel(2, 256, 8, 2, 256, 4),
        "a rotated file with other rows does not fit the model");
  RotImage image("A4R1", 2, 256, 4, 256);
  Check(Refused(image.Bytes(), "does not match the rotated weights file", 128),
        "SUPERROC_INT4_DOWN_ROT that differs from the file's block is refused");
  Int4RotTables rot0;
  Check(Read(image.Bytes(), rot0, 0) == nullptr,
        "SUPERROC_INT4_DOWN_ROT of 0 accepts the file's block");
  RotImage block128("A4R1", 2, 256, 4, 128);
  Int4RotTables tables;
  Check(Read(block128.Bytes(), tables, 128) == nullptr,
        "a block of 128 that matches SUPERROC_INT4_DOWN_ROT is read");
}

void TestParseRot() {
  std::size_t out = 7;
  Check(ParseInt4DownRot(nullptr, &out) == nullptr && out == 0,
        "an unset rotation keeps 0");
  Check(ParseInt4DownRot("", &out) == nullptr && out == 0,
        "an empty rotation keeps 0");
  Check(ParseInt4DownRot("0", &out) == nullptr && out == 0,
        "a rotation of 0 is read");
  Check(ParseInt4DownRot("128", &out) == nullptr && out == 128,
        "a rotation of 128 is read");
  Check(ParseInt4DownRot("256", &out) == nullptr && out == 256,
        "a rotation of 256 is read");
  for (const char* bad : {"64", "1", "128abc", "12.8", "-1", "abc", " 128"}) {
    std::size_t rejected = 7;
    Check(ParseInt4DownRot(bad, &rejected) != nullptr,
          std::string("a rotation of '") + bad + "' is refused");
  }
}

void TestRotation() {
  for (const std::size_t block : {std::size_t{128}, std::size_t{256}}) {
    std::vector<float> orig(block * 2), row(block * 2);
    for (std::size_t c = 0; c < orig.size(); ++c) {
      orig[c] = static_cast<float>(c % 17) * 0.25F - 1.5F;
      row[c] = orig[c];
    }
    RotateRow(row.data(), row.size(), block);
    double n0 = 0.0, n1 = 0.0;
    for (std::size_t c = 0; c < row.size(); ++c) {
      n0 += static_cast<double>(orig[c]) * orig[c];
      n1 += static_cast<double>(row[c]) * row[c];
    }
    RotateRow(row.data(), row.size(), block);
    double worst = 0.0;
    for (std::size_t c = 0; c < row.size(); ++c) {
      worst = std::max(worst,
                       OrInf(std::fabs(static_cast<double>(row[c]) - orig[c])));
    }
    Check(worst < 1e-5, "H^2 restores the row for block " +
                            std::to_string(block) + ", worst " +
                            std::to_string(worst));
    Check(std::fabs(std::sqrt(n1 / n0) - 1.0) < 1e-5,
          "the rotation preserves the norm for block " + std::to_string(block));
    std::vector<float> twice(block);
    for (std::size_t c = 0; c < block; ++c) {
      twice[c] = orig[c];
    }
    FwhtBlock(twice.data(), block);
    FwhtBlock(twice.data(), block);
    double worst_block = 0.0;
    for (std::size_t c = 0; c < block; ++c) {
      worst_block =
          std::max(worst_block,
                   OrInf(std::fabs(static_cast<double>(twice[c]) - orig[c])));
    }
    Check(worst_block < 1e-5,
          "a block transformed twice restores the input for block " +
              std::to_string(block));
  }
}

}  // namespace

int main() {
  temp_dir =
      std::filesystem::temp_directory_path() /
      ("superroc-int4-down-" + std::to_string(static_cast<long>(getpid())));
  std::filesystem::create_directories(temp_dir);
  TestGoodFile("A4R1");
  TestGoodFile("A4R2");
  TestHeader();
  TestShortAndTrailing();
  TestScales();
  TestOffsets();
  TestModelAndBlock();
  TestParseRot();
  TestRotation();
  std::filesystem::remove_all(temp_dir);
  if (failures != 0) {
    std::cout << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "all int4 down route file checks passed\n";
  return 0;
}
