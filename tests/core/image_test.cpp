#include "src/core/image.hpp"

#include "src/models/qwen_image_21/model.hpp"

// jpeglib.h needs FILE and size_t.
#include <jpeglib.h>
#include <sys/resource.h>
#include <zlib.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using superroc::core::DecodeImage;
using superroc::core::ReadImageSize;
using Bytes = std::vector<std::uint8_t>;

void Check(bool ok, std::string_view what) {
  if (ok)
    return;
  std::cerr << "FAILED: " << what << '\n';
  std::exit(1);
}

// What the decoder says about a file; empty when it takes it.
std::string Refusal(const Bytes& file) {
  try {
    (void)DecodeImage(file);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return {};
}

Bytes EncodeJpeg(unsigned width, unsigned height, bool colour,
                 bool progressive) {
  jpeg_compress_struct encoder{};
  jpeg_error_mgr errors{};
  encoder.err = jpeg_std_error(&errors);
  jpeg_create_compress(&encoder);
  unsigned char* output = nullptr;
  unsigned long size = 0;
  jpeg_mem_dest(&encoder, &output, &size);
  const unsigned channels = colour ? 3 : 1;
  encoder.image_width = width;
  encoder.image_height = height;
  encoder.input_components = static_cast<int>(channels);
  encoder.in_color_space = colour ? JCS_RGB : JCS_GRAYSCALE;
  jpeg_set_defaults(&encoder);
  encoder.comp_info[0].h_samp_factor = 1;
  encoder.comp_info[0].v_samp_factor = 1;
  if (progressive)
    jpeg_simple_progression(&encoder);
  jpeg_start_compress(&encoder, TRUE);
  Bytes row(std::size_t{width} * channels);
  while (encoder.next_scanline < height) {
    for (std::size_t x = 0; x < row.size(); ++x)
      row[x] = static_cast<std::uint8_t>((x + encoder.next_scanline) >> 3);
    JSAMPROW pointer = row.data();
    (void)jpeg_write_scanlines(&encoder, &pointer, 1);
  }
  jpeg_finish_compress(&encoder);
  Bytes file(output, output + size);
  jpeg_destroy_compress(&encoder);
  std::free(output);
  return file;
}

// A grey picture of 8192 x 8192 pixels in `scans` scans; `damaged` ones do not
// follow each other as they should.
Bytes ManyScans(std::size_t scans, bool damaged) {
  Bytes file{0xff, 0xd8};
  const auto segment = [&](std::uint8_t marker, const Bytes& data) {
    const std::size_t length = data.size() + 2;
    file.insert(file.end(),
                {0xff, marker, static_cast<std::uint8_t>(length >> 8),
                 static_cast<std::uint8_t>(length)});
    file.insert(file.end(), data.begin(), data.end());
  };
  Bytes quantizer(65, 1);
  quantizer[0] = 0;
  segment(0xdb, quantizer);
  segment(0xc2, {8, 0x20, 0, 0x20, 0, 1, 1, 0x11, 0});
  for (const std::uint8_t table : {0x00, 0x10}) {
    Bytes code(17, 0);
    code[0] = table;
    code[1] = 1;
    code.push_back(table == 0 ? 0 : 0xe0);
    segment(0xc4, code);
  }
  constexpr std::size_t kBlocks = std::size_t{1024} * 1024;
  segment(0xda, {1, 1, 0, 0, 0, 0x0a});
  file.insert(file.end(), kBlocks / 8, 0);
  for (std::size_t i = 0; i < scans; ++i) {
    const auto position = static_cast<std::uint8_t>(damaged ? 1 : 1 + i % 63);
    const auto low = static_cast<std::uint8_t>(damaged ? 1 : 10 - i / 63);
    const auto high =
        static_cast<std::uint8_t>(damaged || i < 63 ? 0 : low + 1);
    segment(0xda, {1, 1, 0, position, position,
                   static_cast<std::uint8_t>(high << 4 | low)});
    file.insert(file.end(), kBlocks / 16384 * 15 / 8, 0);
  }
  file.insert(file.end(), {0xff, 0xd9});
  return file;
}

void TestProgressiveJpeg() {
  for (const bool colour : {false, true}) {
    const auto plain = DecodeImage(EncodeJpeg(1023, 769, colour, false));
    const auto progressive = DecodeImage(EncodeJpeg(1023, 769, colour, true));
    Check(plain.width == 1023 && plain.height == 769 &&
              plain.pixels == progressive.pixels,
          "a progressive picture decodes like a baseline one");
  }
  Check(DecodeImage(EncodeJpeg(4096, 4096, true, true)).width == 4096,
        "a large progressive picture is read");
  Check(Refusal(ManyScans(40, false)).empty(),
        "a picture of the largest size may have many scans");
}

void TestTimeOfJpegScans() {
  Check(Refusal(ManyScans(600, false)).find("too many scans") !=
            std::string::npos,
        "the scans of a picture have a limit together");
  const auto start = std::chrono::steady_clock::now();
  const Bytes file = ManyScans(400, true);
  Check(ReadImageSize(file).width == 8192, "the size comes from the header");
  Check(Refusal(file).find("corrupt") != std::string::npos,
        "a damaged picture is refused");
  Check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1),
        "a damaged picture is refused at its first damage");
}

void AddChunk(Bytes* file, std::string_view type, const Bytes& data) {
  const auto number = [&](std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8)
      file->push_back(static_cast<std::uint8_t>(value >> shift));
  };
  number(static_cast<std::uint32_t>(data.size()));
  const std::size_t begin = file->size();
  file->insert(file->end(), type.begin(), type.end());
  file->insert(file->end(), data.begin(), data.end());
  number(static_cast<std::uint32_t>(::crc32(
      0, file->data() + begin, static_cast<uInt>(file->size() - begin))));
}

Bytes Packed(const Bytes& data) {
  uLongf size = ::compressBound(data.size());
  Bytes packed(size);
  Check(::compress(packed.data(), &size, data.data(), data.size()) == Z_OK,
        "the test packs its data");
  packed.resize(size);
  return packed;
}

// Two pixels, behind `notes` chunks of `type` that unpack to `length` bytes.
Bytes PngWithNotes(std::string_view type, int notes, std::size_t length) {
  Bytes file{0x89, 'P', 'N', 'G', 13, 10, 26, 10};
  AddChunk(&file, "IHDR", {0, 0, 0, 2, 0, 0, 0, 1, 8, 2, 0, 0, 0});
  Bytes note{'n', 0};
  if (type == "zTXt" || type == "iCCP")
    note.push_back(0);
  if (type == "iTXt")
    note.insert(note.end(), {1, 0, 0, 0});
  const Bytes text = Packed(Bytes(length, 'a'));
  note.insert(note.end(), text.begin(), text.end());
  for (int i = 0; i < notes; ++i)
    AddChunk(&file, type, note);
  AddChunk(&file, "IDAT", Packed({0, 1, 2, 3, 4, 5, 6}));
  AddChunk(&file, "IEND", {});
  return file;
}

void TestPngNotes() {
  const auto peak_mebibytes = [] {
    rusage usage{};
    ::getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024;
  };
  for (const std::string_view type : {"zTXt", "iTXt", "iCCP"}) {
    const Bytes file = PngWithNotes(type, type == "iCCP" ? 1 : 40, 7000000);
    const auto before = peak_mebibytes();
    Check(ReadImageSize(file).width == 2, "the size of a picture with notes");
    Check(DecodeImage(file).pixels == Bytes{1, 2, 3, 4, 5, 6},
          "the notes of a picture change nothing");
    const auto rgba = superroc::models::qwen_image_21::DecodeImage(file);
    Check(rgba.rgba == Bytes{1, 2, 3, 255, 4, 5, 6, 255},
          "the picture to edit has its pixels");
    Check(peak_mebibytes() - before < 100, "notes are not unpacked");
  }
}

// Changed and shortened files are refused or read, with nothing in between.
void TestDamagedFiles() {
  std::mt19937 random(7);
  for (const Bytes& file :
       {EncodeJpeg(61, 47, true, false), EncodeJpeg(61, 47, true, true),
        PngWithNotes("tEXt", 3, 40), PngWithNotes("iTXt", 3, 40)}) {
    for (int round = 0; round < 800; ++round) {
      Bytes damaged = file;
      for (unsigned i = 0; i <= random() % 4; ++i)
        damaged[random() % damaged.size()] =
            static_cast<std::uint8_t>(random());
      if (round % 3 == 0)
        damaged.resize(random() % damaged.size());
      try {
        const auto image = DecodeImage(damaged);
        Check(
            image.pixels.size() == std::size_t{image.width} * image.height * 3,
            "a picture has all its pixels");
        const auto size = ReadImageSize(damaged);
        Check(size.width == image.width && size.height == image.height,
              "the header says the size that the decoder returns");
      } catch (const std::invalid_argument&) {
        // Refused.
      }
    }
  }
}

}  // namespace

int main() {
  TestPngNotes();  // First: it reads the peak memory of the process.
  TestProgressiveJpeg();
  TestTimeOfJpegScans();
  TestDamagedFiles();
  std::cout << "image checks passed\n";
}
