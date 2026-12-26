// Small PNG files made in memory, so the picture tests need no files.

#ifndef SUPERROC_TESTS_MODELS_NEMOCHONK_VISION_PICTURES_HPP_
#define SUPERROC_TESTS_MODELS_NEMOCHONK_VISION_PICTURES_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace vision_pictures {

using File = std::vector<std::uint8_t>;

inline void AppendNumber(File& file, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8)
    file.push_back(static_cast<std::uint8_t>(value >> shift));
}

inline void AppendChunk(File& file, std::string_view kind,
                        std::span<const std::uint8_t> data) {
  AppendNumber(file, static_cast<std::uint32_t>(data.size()));
  const std::size_t begin = file.size();
  file.insert(file.end(), kind.begin(), kind.end());
  file.insert(file.end(), data.begin(), data.end());
  std::uint32_t crc = 0xffffffffU;
  for (std::size_t i = begin; i < file.size(); ++i) {
    crc ^= file[i];
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ ((crc & 1U) != 0 ? 0xedb88320U : 0U);
  }
  AppendNumber(file, ~crc);
}

/// An RGB file around `data`, the compressed pixels. `orientation` is the
/// EXIF value (1 to 8), 0 writes none.
inline File Png(std::uint32_t width, std::uint32_t height,
                std::span<const std::uint8_t> data, unsigned orientation = 0) {
  File file{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  File head;
  AppendNumber(head, width);
  AppendNumber(head, height);
  head.insert(head.end(), {8, 2, 0, 0, 0});
  AppendChunk(file, "IHDR", head);
  if (orientation != 0) {
    const File exif{'I',
                    'I',
                    42,
                    0,
                    8,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0x12,
                    0x01,
                    3,
                    0,
                    1,
                    0,
                    0,
                    0,
                    static_cast<std::uint8_t>(orientation),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0};
    AppendChunk(file, "eXIf", exif);
  }
  AppendChunk(file, "IDAT", data);
  AppendChunk(file, "IEND", {});
  return file;
}

/// A picture whose pixels depend on `seed`, stored without compression.
inline std::shared_ptr<const File> Drawn(std::uint32_t width,
                                         std::uint32_t height, unsigned seed,
                                         unsigned orientation = 0) {
  File raw;
  for (std::uint32_t y = 0; y < height; ++y) {
    raw.push_back(0);
    for (std::uint32_t x = 0; x < width; ++x) {
      raw.push_back(static_cast<std::uint8_t>(x * 3 + seed * 40));
      raw.push_back(static_cast<std::uint8_t>(y * 5 + seed * 7));
      raw.push_back(static_cast<std::uint8_t>((x / 8 + y / 8) % 2 * 255));
    }
  }
  constexpr std::size_t kBlock = 65535;
  File data{0x78, 0x01};
  std::uint32_t a = 1;
  std::uint32_t b = 0;
  for (std::size_t at = 0; at < raw.size(); at += kBlock) {
    const std::size_t size = std::min(kBlock, raw.size() - at);
    data.push_back(at + size == raw.size() ? 1 : 0);
    for (const std::size_t value : {size, ~size}) {
      data.push_back(static_cast<std::uint8_t>(value));
      data.push_back(static_cast<std::uint8_t>(value >> 8));
    }
    for (std::size_t i = at; i < at + size; ++i) {
      data.push_back(raw[i]);
      a = (a + raw[i]) % 65521;
      b = (b + a) % 65521;
    }
  }
  AppendNumber(data, (b << 16) | a);
  return std::make_shared<const File>(Png(width, height, data, orientation));
}

/// A complete file that names a size but holds no usable pixels: code that
/// decodes it fails.
inline std::shared_ptr<const File> Undecodable(std::uint32_t width,
                                               std::uint32_t height,
                                               unsigned seed = 0) {
  const File data{0xde,
                  0xad,
                  static_cast<std::uint8_t>(seed),
                  static_cast<std::uint8_t>(seed >> 8),
                  0xbe,
                  0xef};
  return std::make_shared<const File>(Png(width, height, data));
}

}  // namespace vision_pictures

#endif  // SUPERROC_TESTS_MODELS_NEMOCHONK_VISION_PICTURES_HPP_
