#ifndef SUPERROC_CORE_IMAGE_HPP_
#define SUPERROC_CORE_IMAGE_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace superroc::core {

inline constexpr std::size_t kMaxEncodedImageBytes = 20 * 1024 * 1024;
inline constexpr std::size_t kMaxImagePixels = 64 * 1024 * 1024;

struct Image {
  std::uint32_t width{0};
  std::uint32_t height{0};
  /// Packed, unpremultiplied RGB8, in display orientation.
  std::vector<std::uint8_t> pixels;
};

struct ImageSize {
  std::uint32_t width{0};
  std::uint32_t height{0};
};

/// The size DecodeImage returns, read from the headers of the file. No pixel
/// is decompressed, so a small file cannot cost memory or time beyond its own
/// bytes. Refuses another format, too many pixels and a file that was cut
/// off; damage inside the compressed data shows only when it is decoded.
[[nodiscard]] ImageSize ReadImageSize(std::span<const std::uint8_t> bytes);

/// What becomes of a transparent PNG or WebP. Each vision family follows its
/// own reference: the colour under a transparent pixel is either used as it
/// is, or blended over white with 8-bit rounding.
enum class AlphaMode : std::uint8_t { kDrop, kWhite };

/// PNG, JPEG and WebP. Decoding checks dimensions before allocating pixels.
[[nodiscard]] Image DecodeImage(std::span<const std::uint8_t> bytes,
                                AlphaMode alpha = AlphaMode::kDrop);
[[nodiscard]] std::vector<std::uint8_t> ReadImageFile(
    const std::filesystem::path& path);
/// Shared across all messages of one HTTP request.
struct ImageReadBudget {
  /// False when the loaded model takes no image input; reading is refused
  /// before any data URL is decoded or any URL is fetched.
  bool accepts_images{true};
  bool accepts_audio{false};
  bool join_parts_with_newlines{false};
  std::size_t remaining_bytes{kMaxEncodedImageBytes};
  std::chrono::steady_clock::time_point deadline{
      std::chrono::steady_clock::now() + std::chrono::seconds(15)};
};

/// Network-order IPv4/IPv6 address; excludes local and special-use ranges.
[[nodiscard]] bool IsPublicImageAddress(
    std::span<const std::uint8_t> address) noexcept;
/// Base64 data URLs or public HTTPS destinations. DNS results and every
/// redirect's actual socket address are checked before connecting.
[[nodiscard]] std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                                     ImageReadBudget& budget);
[[nodiscard]] std::vector<std::uint8_t> ReadImageUrl(std::string_view url);

}  // namespace superroc::core
#endif
