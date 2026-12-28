#include "src/core/image.hpp"

#include <curl/curl.h>
#include <jpeglib.h>
#include <netinet/in.h>
#include <png.h>
#include <sys/socket.h>
#include <webp/decode.h>

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace superroc::core {
namespace {

void ValidateDimensions(std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0)
    throw std::invalid_argument("the image has no pixels");
  if (std::uint64_t{width} * height > kMaxImagePixels) {
    throw std::invalid_argument(
        "the image has " + std::to_string(width) + " x " +
        std::to_string(height) + " pixels, over the decoded pixel limit of " +
        std::to_string(kMaxImagePixels) + "; send a smaller picture");
  }
}

// RGBA rows over a white background, with the 8-bit blend (c * a + 255 *
// (255 - a)) / 255 rounded to nearest. In place: a large picture is not held
// twice.
std::vector<std::uint8_t> OverWhite(std::vector<std::uint8_t> pixels) {
  std::size_t o = 0;
  for (std::size_t i = 0; i < pixels.size(); i += 4, o += 3) {
    const unsigned alpha = pixels[i + 3];
    for (std::size_t c = 0; c < 3; ++c) {
      const unsigned value =
          pixels[i + c] * alpha + 255U * (255U - alpha) + 128U;
      pixels[o + c] = static_cast<std::uint8_t>((value + (value >> 8)) >> 8);
    }
  }
  pixels.resize(o);
  return pixels;
}

// How many times a file with several scans may read a block of 8 x 8 values,
// all scans together. An ordinary progressive picture of kMaxImagePixels reads
// about 13 million blocks.
constexpr std::uint64_t kMaxJpegBlockReads = 128 * 1024 * 1024;

struct JpegError {
  jpeg_error_mgr manager{};
  std::jmp_buf jump;
  // Stop at the first damage instead of reading on: the file is refused.
  bool stop_at_damage{false};
};

struct JpegWork {
  jpeg_progress_mgr manager{};
  std::uint64_t blocks{0};
};

// Called before each row of a scan that is only collected, not shown yet.
void CountJpegWork(j_common_ptr common) {
  const auto& decoder = *reinterpret_cast<j_decompress_ptr>(common);
  auto& work = *reinterpret_cast<JpegWork*>(common->progress);
  std::uint64_t blocks = std::uint64_t{decoder.MCUs_per_row} *
                         static_cast<unsigned>(decoder.blocks_in_MCU);
  if (decoder.comps_in_scan == 1)
    blocks *= static_cast<unsigned>(decoder.cur_comp_info[0]->v_samp_factor);
  // This code takes time for every value of a block, also for those that the
  // file leaves out.
  if (decoder.arith_code)
    blocks *= 1 + static_cast<unsigned>(
                      std::clamp(decoder.Se - decoder.Ss + 1, 0, 64)) /
                      8;
  work.blocks += blocks;
  if (work.blocks > kMaxJpegBlockReads)
    std::longjmp(reinterpret_cast<JpegError*>(common->err)->jump, 1);
}

struct JpegDecoder {
  jpeg_decompress_struct decoder{};
  JpegError error;
  JpegWork work;
  Image image;
  std::vector<std::uint8_t> cmyk_row;
  bool created{false};
  ~JpegDecoder() {
    if (created)
      jpeg_destroy_decompress(&decoder);
  }
};

// With `header_only` just the size is filled in.
Image DecodeJpeg(std::span<const std::uint8_t> bytes,
                 bool header_only = false) {
  // Keep every modified C++ object on the heap, outside libjpeg's longjmp.
  auto state = std::make_unique<JpegDecoder>();
  state->decoder.err = jpeg_std_error(&state->error.manager);
  state->error.manager.error_exit = [](j_common_ptr common) {
    std::longjmp(reinterpret_cast<JpegError*>(common->err)->jump, 1);
  };
  state->error.manager.output_message = [](j_common_ptr) {};
  state->error.manager.emit_message = [](j_common_ptr common, int level) {
    if (level >= 0)
      return;
    ++common->err->num_warnings;
    if (reinterpret_cast<JpegError*>(common->err)->stop_at_damage)
      std::longjmp(reinterpret_cast<JpegError*>(common->err)->jump, 1);
  };
  if (setjmp(state->error.jump) != 0) {
    if (state->work.blocks > kMaxJpegBlockReads)
      throw std::invalid_argument(
          "the JPEG image has too many scans for its size; save it again as an "
          "ordinary JPEG");
    if (state->error.stop_at_damage && state->error.manager.num_warnings != 0)
      throw std::invalid_argument("corrupt or truncated JPEG image");
    throw std::invalid_argument("invalid JPEG image");
  }
  jpeg_create_decompress(&state->decoder);
  state->created = true;
  jpeg_mem_src(&state->decoder, bytes.data(), bytes.size());
  if (jpeg_read_header(&state->decoder, TRUE) != JPEG_HEADER_OK) {
    throw std::invalid_argument("invalid JPEG header");
  }
  ValidateDimensions(state->decoder.image_width, state->decoder.image_height);
  if (header_only)
    return {state->decoder.image_width, state->decoder.image_height, {}};
  const bool cmyk = state->decoder.jpeg_color_space == JCS_CMYK ||
                    state->decoder.jpeg_color_space == JCS_YCCK;
  state->decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
  if (state->error.manager.num_warnings != 0)
    throw std::invalid_argument("corrupt or truncated JPEG image");
  state->error.stop_at_damage = true;
  // Reads every scan of a progressive picture.
  state->work.manager.progress_monitor = CountJpegWork;
  state->decoder.progress = &state->work.manager;
  jpeg_start_decompress(&state->decoder);
  state->decoder.progress = nullptr;
  state->image.width = state->decoder.output_width;
  state->image.height = state->decoder.output_height;
  state->image.pixels.resize(std::size_t{state->image.width} *
                             state->image.height * 3);
  if (cmyk)
    state->cmyk_row.resize(std::size_t{state->image.width} * 4);
  while (state->decoder.output_scanline < state->decoder.output_height) {
    auto* rgb =
        state->image.pixels.data() +
        std::size_t{state->decoder.output_scanline} * state->image.width * 3;
    JSAMPROW row = cmyk ? state->cmyk_row.data() : rgb;
    if (jpeg_read_scanlines(&state->decoder, &row, 1) != 1) {
      throw std::invalid_argument("truncated JPEG image");
    }
    if (cmyk) {
      // Pillow decodes JPEG CMYK with inverted channels, then converts to RGB.
      for (std::size_t x = 0; x < state->image.width; ++x) {
        for (std::size_t c = 0; c < 3; ++c) {
          const unsigned product =
              unsigned{row[x * 4 + c]} * row[x * 4 + 3] + 128;
          rgb[x * 3 + c] =
              static_cast<std::uint8_t>((product + (product >> 8)) >> 8);
        }
      }
    }
  }
  jpeg_finish_decompress(&state->decoder);
  return std::move(state->image);
}

struct PngDecoder {
  png_structp png{nullptr};
  png_infop info{nullptr};
  std::span<const std::uint8_t> encoded;
  std::size_t offset{0};
  Image image;
  std::vector<std::uint8_t> grayscale16;
  std::vector<std::uint8_t> rgba;
  std::vector<png_bytep> rows;
  ~PngDecoder() {
    if (png)
      png_destroy_read_struct(&png, &info, nullptr);
  }
};

// With `header_only` just the size is filled in.
Image DecodePng(std::span<const std::uint8_t> bytes, AlphaMode alpha,
                bool header_only = false) {
  auto state = std::make_unique<PngDecoder>();
  state->encoded = bytes;
  state->png = png_create_read_struct(
      PNG_LIBPNG_VER_STRING, nullptr,
      [](png_structp png, png_const_charp) { png_longjmp(png, 1); },
      [](png_structp, png_const_charp) {});
  if (!state->png)
    throw std::runtime_error("cannot initialize PNG decoder");
  state->info = png_create_info_struct(state->png);
  if (!state->info)
    throw std::runtime_error("cannot initialize PNG metadata");
  if (setjmp(png_jmpbuf(state->png)) != 0)
    throw std::invalid_argument("invalid PNG image");
  // Texts, colour profiles and suggested palettes are passed over: nothing
  // reads them, and a few of their bytes can unpack to megabytes.
  static constexpr png_byte kPassedOver[] = "iCCP\0iTXt\0sPLT\0tEXt\0zTXt";
  png_set_keep_unknown_chunks(state->png, PNG_HANDLE_CHUNK_NEVER, kPassedOver,
                              sizeof(kPassedOver) / 5);
  png_set_read_fn(
      state->png, state.get(),
      [](png_structp png, png_bytep output, png_size_t count) {
        auto& input = *static_cast<PngDecoder*>(png_get_io_ptr(png));
        if (count > input.encoded.size() - input.offset)
          png_error(png, "truncated PNG");
        std::memcpy(output, input.encoded.data() + input.offset, count);
        input.offset += count;
      });
  png_read_info(state->png, state->info);
  const auto width = png_get_image_width(state->png, state->info);
  const auto height = png_get_image_height(state->png, state->info);
  ValidateDimensions(width, height);
  if (header_only)
    return {width, height, {}};
  const int depth = png_get_bit_depth(state->png, state->info);
  const int color = png_get_color_type(state->png, state->info);
  const bool gray16 = color == PNG_COLOR_TYPE_GRAY && depth == 16;
  // A transparent palette or gray level counts as alpha; the transparent
  // colour of an RGB file does not (the references ignore it too).
  const bool blend =
      alpha == AlphaMode::kWhite && !gray16 &&
      ((color & PNG_COLOR_MASK_ALPHA) != 0 ||
       (color != PNG_COLOR_TYPE_RGB &&
        png_get_valid(state->png, state->info, PNG_INFO_tRNS) != 0));
  // PIL.convert("RGB") ignores gamma/ICC metadata and drops alpha without
  // compositing. The simplified libpng API applies gamma, so use explicit
  // transforms.
  if (color == PNG_COLOR_TYPE_PALETTE)
    png_set_palette_to_rgb(state->png);
  if (color == PNG_COLOR_TYPE_GRAY && depth < 8)
    png_set_expand_gray_1_2_4_to_8(state->png);
  if (depth == 16 && !gray16)
    png_set_strip_16(state->png);
  if ((color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) &&
      !gray16)
    png_set_gray_to_rgb(state->png);
  if (blend)
    png_set_tRNS_to_alpha(state->png);
  else
    png_set_strip_alpha(state->png);
  (void)png_set_interlace_handling(state->png);
  png_read_update_info(state->png, state->info);
  const std::size_t row_bytes =
      std::size_t{width} * (gray16 ? 2 : (blend ? 4 : 3));
  if (png_get_rowbytes(state->png, state->info) != row_bytes) {
    throw std::invalid_argument("unsupported PNG pixel layout");
  }
  state->image = {width, height, {}};
  if (!blend)
    state->image.pixels.resize(std::size_t{width} * height * 3);
  if (gray16)
    state->grayscale16.resize(row_bytes * height);
  if (blend)
    state->rgba.resize(row_bytes * height);
  auto* pixels = gray16  ? state->grayscale16.data()
                 : blend ? state->rgba.data()
                         : state->image.pixels.data();
  state->rows.resize(height);
  for (std::size_t y = 0; y < height; ++y)
    state->rows[y] = pixels + y * row_bytes;
  png_read_image(state->png, state->rows.data());
  png_read_end(state->png, state->info);
  if (gray16) {
    // Pillow's 16-bit grayscale mode converts to RGB by saturating the integer
    // sample, unlike 16-bit RGB's high-byte conversion.
    for (std::size_t i = 0; i < std::size_t{width} * height; ++i) {
      const auto value =
          std::min(255U, (unsigned{pixels[i * 2]} << 8) | pixels[i * 2 + 1]);
      std::fill_n(state->image.pixels.data() + i * 3, 3,
                  static_cast<std::uint8_t>(value));
    }
  }
  if (blend)
    state->image.pixels = OverWhite(std::move(state->rgba));
  return std::move(state->image);
}

// Bounds-checked TIFF orientation; shared by JPEG APP1, PNG eXIf and WebP EXIF.
unsigned TiffOrientation(std::span<const std::uint8_t> data) {
  if (data.size() < 8)
    return 1;
  const bool little = data[0] == 'I' && data[1] == 'I';
  if (!little && !(data[0] == 'M' && data[1] == 'M'))
    return 1;
  const auto read = [&](std::size_t pos, std::size_t size) -> std::uint32_t {
    if (pos > data.size() || size > data.size() - pos)
      return 0;
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < size; ++i) {
      value |= std::uint32_t{data[pos + i]}
               << (8 * (little ? i : size - 1 - i));
    }
    return value;
  };
  if (read(2, 2) != 42)
    return 1;
  const std::size_t ifd = read(4, 4);
  if (ifd > data.size() || data.size() - ifd < 2)
    return 1;
  const std::size_t count = read(ifd, 2);
  if (count > (data.size() - ifd - 2) / 12)
    return 1;
  for (std::size_t i = 0; i < count; ++i) {
    const auto p = ifd + 2 + i * 12;
    if (read(p, 2) == 0x112 && read(p + 2, 2) == 3 && read(p + 4, 4) == 1) {
      const unsigned value = read(p + 8, 2);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

unsigned JpegOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 2; offset < bytes.size();) {
    if (bytes[offset] != 0xff)
      break;
    // JPEG permits repeated FF fill bytes before a marker.
    while (offset < bytes.size() && bytes[offset] == 0xff)
      ++offset;
    if (offset == bytes.size())
      break;
    const auto marker = bytes[offset++];
    if (marker == 0xda || marker == 0xd9)
      break;
    if (marker == 0x01 || marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd7))
      continue;
    if (bytes.size() - offset < 2)
      break;
    const std::size_t length =
        (unsigned{bytes[offset]} << 8) | bytes[offset + 1];
    if (length < 2 || length > bytes.size() - offset)
      break;
    const auto data = bytes.subspan(offset + 2, length - 2);
    if (marker == 0xe1 && data.size() >= 14 &&
        std::memcmp(data.data(), "Exif\0\0", 6) == 0) {
      return TiffOrientation(data.subspan(6));
    }
    offset += length;
  }
  return 1;
}

unsigned PngOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 8; offset + 12 <= bytes.size();) {
    const std::size_t length = (std::uint32_t{bytes[offset]} << 24) |
                               (std::uint32_t{bytes[offset + 1]} << 16) |
                               (std::uint32_t{bytes[offset + 2]} << 8) |
                               bytes[offset + 3];
    if (length > bytes.size() - offset - 12)
      break;
    if (std::memcmp(bytes.data() + offset + 4, "eXIf", 4) == 0) {
      return TiffOrientation(bytes.subspan(offset + 8, length));
    }
    offset += length + 12;
  }
  return 1;
}

unsigned WebpOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 12; offset + 8 <= bytes.size();) {
    const std::size_t length = bytes[offset + 4] |
                               (std::uint32_t{bytes[offset + 5]} << 8) |
                               (std::uint32_t{bytes[offset + 6]} << 16) |
                               (std::uint32_t{bytes[offset + 7]} << 24);
    if (length > bytes.size() - offset - 8)
      break;
    if (std::memcmp(bytes.data() + offset, "EXIF", 4) == 0) {
      auto data = bytes.subspan(offset + 8, length);
      // Some writers keep the marker of the JPEG segment in front.
      if (data.size() >= 6 && std::memcmp(data.data(), "Exif\0\0", 6) == 0)
        data = data.subspan(6);
      return TiffOrientation(data);
    }
    offset += 8 + length + (length & 1);
  }
  return 1;
}

Image Orient(Image image, unsigned orientation) {
  if (orientation == 1)
    return image;
  const bool transpose = orientation >= 5;
  Image result{transpose ? image.height : image.width,
               transpose ? image.width : image.height,
               std::vector<std::uint8_t>(image.pixels.size())};
  for (std::uint32_t y = 0; y < result.height; ++y) {
    for (std::uint32_t x = 0; x < result.width; ++x) {
      std::uint32_t sx = x;
      std::uint32_t sy = y;
      switch (orientation) {
        case 2:
          sx = image.width - 1 - x;
          break;
        case 3:
          sx = image.width - 1 - x;
          sy = image.height - 1 - y;
          break;
        case 4:
          sy = image.height - 1 - y;
          break;
        case 5:
          sx = y;
          sy = x;
          break;
        case 6:
          sx = y;
          sy = image.height - 1 - x;
          break;
        case 7:
          sx = image.width - 1 - y;
          sy = image.height - 1 - x;
          break;
        case 8:
          sx = image.width - 1 - y;
          sy = x;
          break;
        default:
          break;
      }
      std::copy_n(
          image.pixels.data() + (std::size_t{sy} * image.width + sx) * 3, 3,
          result.pixels.data() + (std::size_t{y} * result.width + x) * 3);
    }
  }
  return result;
}

constexpr std::string_view kBase64 =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::vector<std::uint8_t> DecodeBase64(std::string_view input) {
  if (input.empty() || input.size() % 4 != 0 ||
      input.size() > ((kMaxEncodedImageBytes + 2) / 3) * 4) {
    throw std::invalid_argument("invalid or oversized base64 image");
  }
  std::vector<std::uint8_t> output;
  output.reserve(input.size() / 4 * 3);
  for (std::size_t i = 0; i < input.size(); i += 4) {
    std::uint32_t bits = 0;
    unsigned padding = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const char c = input[i + j];
      if (c == '=') {
        if (j < 2 || i + 4 != input.size()) {
          throw std::invalid_argument("invalid base64 image padding");
        }
        ++padding;
        bits <<= 6;
      } else {
        const auto digit = kBase64.find(c);
        if (digit == std::string_view::npos || padding != 0) {
          throw std::invalid_argument("invalid base64 image character");
        }
        bits = (bits << 6) | static_cast<std::uint32_t>(digit);
      }
    }
    if ((padding == 1 && (bits & 0xff) != 0) ||
        (padding == 2 && (bits & 0xffff) != 0)) {
      throw std::invalid_argument("noncanonical base64 image");
    }
    output.push_back(static_cast<std::uint8_t>(bits >> 16));
    if (padding < 2)
      output.push_back(static_cast<std::uint8_t>(bits >> 8));
    if (padding == 0)
      output.push_back(static_cast<std::uint8_t>(bits));
  }
  if (output.size() > kMaxEncodedImageBytes) {
    throw std::invalid_argument("image exceeds encoded byte limit");
  }
  return output;
}

ImageSize WebpSize(std::span<const std::uint8_t> bytes) {
  // An extended file names its features first; the decoder has no animation.
  constexpr std::uint8_t kAnimation = 2;
  if (bytes.size() > 20 && std::memcmp(bytes.data() + 12, "VP8X", 4) == 0 &&
      (bytes[20] & kAnimation) != 0)
    throw std::invalid_argument("animated WebP images are not supported");
  int width = 0;
  int height = 0;
  if (WebPGetInfo(bytes.data(), bytes.size(), &width, &height) == 0)
    throw std::invalid_argument("invalid WebP image");
  const ImageSize size{static_cast<std::uint32_t>(width),
                       static_cast<std::uint32_t>(height)};
  ValidateDimensions(size.width, size.height);
  return size;
}

// WebP, lossy or lossless; like PNG, alpha is dropped unless the caller asks
// for the blend over white.
Image DecodeWebp(std::span<const std::uint8_t> bytes, AlphaMode alpha) {
  const ImageSize size = WebpSize(bytes);
  Image image{size.width, size.height, {}};
  if (alpha == AlphaMode::kWhite) {
    // An opaque picture decodes to alpha 255, which the blend leaves alone.
    std::vector<std::uint8_t> rgba(std::size_t{image.width} * image.height * 4);
    if (WebPDecodeRGBAInto(bytes.data(), bytes.size(), rgba.data(), rgba.size(),
                           static_cast<int>(image.width) * 4) == nullptr)
      throw std::invalid_argument("invalid WebP image");
    image.pixels = OverWhite(std::move(rgba));
    return image;
  }
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  if (WebPDecodeRGBInto(bytes.data(), bytes.size(), image.pixels.data(),
                        image.pixels.size(),
                        static_cast<int>(image.width) * 3) == nullptr)
    throw std::invalid_argument("invalid WebP image");
  return image;
}

enum class Format : std::uint8_t { kPng, kJpeg, kWebp };

Format DetectFormat(std::span<const std::uint8_t> bytes) {
  if (bytes.empty() || bytes.size() > kMaxEncodedImageBytes)
    throw std::invalid_argument("image exceeds encoded byte limit or is empty");
  if (bytes.size() >= 8 && png_sig_cmp(bytes.data(), 0, 8) == 0)
    return Format::kPng;
  if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8)
    return Format::kJpeg;
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WEBP", 4) == 0)
    return Format::kWebp;
  throw std::invalid_argument("image must be PNG, JPEG or WebP");
}

// The mark every complete file ends with, or the length it states.
bool IsComplete(std::span<const std::uint8_t> bytes, Format format) {
  if (format == Format::kPng) {
    for (std::size_t offset = 8; bytes.size() - offset >= 12;) {
      const std::size_t length = (std::uint32_t{bytes[offset]} << 24) |
                                 (std::uint32_t{bytes[offset + 1]} << 16) |
                                 (std::uint32_t{bytes[offset + 2]} << 8) |
                                 bytes[offset + 3];
      if (length > bytes.size() - offset - 12)
        return false;
      if (std::memcmp(bytes.data() + offset + 4, "IEND", 4) == 0)
        return true;
      offset += length + 12;
    }
    return false;
  }
  if (format == Format::kJpeg) {
    for (std::size_t end = bytes.size(); end >= 4; --end) {
      if (bytes[end - 2] == 0xff && bytes[end - 1] == 0xd9)
        return true;
    }
    return false;
  }
  const std::size_t length = bytes[4] | (std::uint32_t{bytes[5]} << 8) |
                             (std::uint32_t{bytes[6]} << 16) |
                             (std::uint32_t{bytes[7]} << 24);
  return length <= bytes.size() - 8;
}

}  // namespace

Image DecodeImage(std::span<const std::uint8_t> bytes, AlphaMode alpha) {
  switch (DetectFormat(bytes)) {
    case Format::kPng:
      return Orient(DecodePng(bytes, alpha), PngOrientation(bytes));
    case Format::kJpeg:
      return Orient(DecodeJpeg(bytes), JpegOrientation(bytes));
    case Format::kWebp:
      break;
  }
  return Orient(DecodeWebp(bytes, alpha), WebpOrientation(bytes));
}

ImageSize ReadImageSize(std::span<const std::uint8_t> bytes) {
  const Format format = DetectFormat(bytes);
  ImageSize size;
  unsigned orientation = 1;
  if (format == Format::kWebp) {
    size = WebpSize(bytes);
    orientation = WebpOrientation(bytes);
  } else {
    const bool png = format == Format::kPng;
    const Image image = png ? DecodePng(bytes, AlphaMode::kDrop, true)
                            : DecodeJpeg(bytes, true);
    size = {image.width, image.height};
    orientation = png ? PngOrientation(bytes) : JpegOrientation(bytes);
  }
  if (!IsComplete(bytes, format))
    throw std::invalid_argument("the image file is cut off");
  // Orientations 5 to 8 turn the picture by a quarter.
  if (orientation >= 5)
    std::swap(size.width, size.height);
  return size;
}

std::vector<std::uint8_t> ReadImageFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::invalid_argument("cannot open image file");
  const auto length = input.tellg();
  if (length <= 0 ||
      length > static_cast<std::streamoff>(kMaxEncodedImageBytes)) {
    throw std::invalid_argument(
        "image file exceeds encoded byte limit or is empty");
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), length)) {
    throw std::invalid_argument("cannot read image file");
  }
  return bytes;
}

std::vector<std::uint8_t> ReadImageUrl(std::string_view url) {
  ImageReadBudget budget;
  return ReadImageUrl(url, budget);
}

bool IsPublicImageAddress(std::span<const std::uint8_t> address) noexcept {
  if (address.size() == 4) {
    const auto a = address[0], b = address[1], c = address[2];
    return a != 0 && a != 10 && a != 127 && a < 224 &&
           !(a == 100 && b >= 64 && b <= 127) && !(a == 169 && b == 254) &&
           !(a == 172 && b >= 16 && b <= 31) &&
           !(a == 192 && (b == 168 || (b == 0 && (c == 0 || c == 2)) ||
                          (b == 88 && c == 99))) &&
           !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100))) &&
           !(a == 203 && b == 0 && c == 113);
  }
  if (address.size() != 16 || (address[0] & 0xe0) != 0x20)
    return false;
  // Only native global unicast; no mapped IPv4, NAT64, Teredo or 6to4
  // tunnelling, which could otherwise reach an embedded private IPv4 address.
  if (address[0] == 0x20 &&
      ((address[1] == 0x01 &&
        (address[2] < 2 || (address[2] == 0x0d && address[3] == 0xb8))) ||
       address[1] == 0x02))
    return false;
  return !(address[0] == 0x3f && address[1] == 0xff &&
           (address[2] & 0xf0) == 0);
}

std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  if (!budget.accepts_images)
    throw std::invalid_argument("model does not support image input");
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count();
  if (budget.remaining_bytes == 0 || remaining_ms <= 0)
    throw std::invalid_argument("request image byte or time budget exceeded");
  if (url.starts_with("data:")) {
    const auto comma = url.find(',');
    if (comma == std::string_view::npos || comma > 256)
      throw std::invalid_argument("image data URL has no data");
    // A media type, parameters and ";base64", case-insensitive (RFC 2397).
    // Clients differ in case, "image/jpg" and parameters such as a file
    // name; the decoder tells the formats apart by their bytes anyway.
    std::string header(url.substr(5, comma - 5));
    std::ranges::transform(header, header.begin(), [](unsigned char c) {
      return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    if (!header.ends_with(";base64"))
      throw std::invalid_argument("image data URL must be base64-encoded");
    const std::string media = header.substr(0, header.find(';'));
    if (media != "image/png" && media != "image/jpeg" && media != "image/jpg" &&
        media != "image/webp")
      throw std::invalid_argument("image data URL type \"" + media +
                                  "\" is not supported; use PNG, JPEG or WebP");
    const auto encoded = url.substr(comma + 1);
    // Check the decoded size before allocating, including base64 padding.
    const auto padding = encoded.ends_with("==")  ? 2U
                         : encoded.ends_with("=") ? 1U
                                                  : 0U;
    if (encoded.size() / 4 * 3 < padding ||
        encoded.size() / 4 * 3 - padding > budget.remaining_bytes)
      throw std::invalid_argument("request image byte budget exceeded");
    auto bytes = DecodeBase64(encoded);
    budget.remaining_bytes -= bytes.size();
    return bytes;
  }
  if (!url.starts_with("https://") || url.size() > 8192) {
    throw std::invalid_argument(
        "image URL must use HTTPS or a base64 data URL");
  }
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl)
    throw std::runtime_error("cannot initialize image download");
  std::vector<std::uint8_t> bytes;
  const std::string address(url);
  const auto set = [&](CURLoption option, auto value) {
    if (curl_easy_setopt(curl.get(), option, value) != CURLE_OK)
      throw std::runtime_error("cannot configure image download");
  };
  set(CURLOPT_URL, address.c_str());
  set(CURLOPT_PROTOCOLS_STR, "https");
  set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
  set(CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
  // A proxy would hide the destination address from our socket callback.
  set(CURLOPT_PROXY, "");
  set(CURLOPT_FOLLOWLOCATION, 1L);
  set(CURLOPT_MAXREDIRS, 3L);
  set(CURLOPT_TIMEOUT_MS, static_cast<long>(remaining_ms));
  set(CURLOPT_CONNECTTIMEOUT_MS,
      std::min(5000L, static_cast<long>(remaining_ms)));
  set(CURLOPT_NOSIGNAL, 1L);
  set(CURLOPT_FAILONERROR, 1L);
  set(CURLOPT_MAXFILESIZE_LARGE,
      static_cast<curl_off_t>(budget.remaining_bytes));
  set(
      CURLOPT_OPENSOCKETFUNCTION,
      +[](void*, curlsocktype purpose,
          curl_sockaddr* endpoint) -> curl_socket_t {
        if (purpose != CURLSOCKTYPE_IPCXN)
          return CURL_SOCKET_BAD;
        std::span<const std::uint8_t> ip;
        if (endpoint->family == AF_INET &&
            endpoint->addrlen >= sizeof(sockaddr_in)) {
          const auto* v4 =
              reinterpret_cast<const sockaddr_in*>(&endpoint->addr);
          ip = {reinterpret_cast<const std::uint8_t*>(&v4->sin_addr), 4};
        } else if (endpoint->family == AF_INET6 &&
                   endpoint->addrlen >= sizeof(sockaddr_in6)) {
          const auto* v6 =
              reinterpret_cast<const sockaddr_in6*>(&endpoint->addr);
          if (v6->sin6_scope_id != 0)
            return CURL_SOCKET_BAD;
          ip = {reinterpret_cast<const std::uint8_t*>(&v6->sin6_addr), 16};
        }
        if (!IsPublicImageAddress(ip))
          return CURL_SOCKET_BAD;
        return ::socket(endpoint->family, endpoint->socktype | SOCK_CLOEXEC,
                        endpoint->protocol);
      });
  struct Download {
    std::vector<std::uint8_t>& bytes;
    ImageReadBudget& budget;
  } download{bytes, budget};
  set(CURLOPT_WRITEDATA, &download);
  set(
      CURLOPT_WRITEFUNCTION,
      +[](char* data, std::size_t size, std::size_t count,
          void* opaque) -> std::size_t {
        auto& state = *static_cast<Download*>(opaque);
        auto& output = state.bytes;
        if (size != 0 && count > state.budget.remaining_bytes / size) {
          return 0;
        }
        const std::size_t length = size * count;
        state.budget.remaining_bytes -= length;
        try {
          output.insert(output.end(), data, data + length);
        } catch (...) {
          return 0;
        }
        return length;
      });
  if (curl_easy_perform(curl.get()) != CURLE_OK || bytes.empty()) {
    throw std::invalid_argument(
        "cannot download image within size/time limits");
  }
  return bytes;
}

}  // namespace superroc::core
