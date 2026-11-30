// Wall time of Encoder::Encode for the test image and a
// 1024x1024 image, on the Q8_0 projector and the F16 projector. The first
// call of each size warms the device; the second call is the reported time.
// Exit 0 when both sizes come back with the tower's token count. Exit 77
// when a projector or the test image is absent.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/inkling2/vision/encoder.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_vision_time built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;
using superroc::models::inkling2::vision::Encoder;

namespace {

std::string EnvOr(const char* key, const char* fallback) {
  const char* value = std::getenv(key);
  if (value != nullptr && value[0] != '\0')
    return value;
  return fallback;
}

struct Timed {
  double warmup_ms = 0;
  double encode_ms = 0;
  int n_tokens = 0;
  int width = 0;
  double sum = 0;
};

Timed TimeEncode(Encoder& encoder, const superroc::core::Image& image,
                 int expect_tokens) {
  std::string error;
  const auto once = [&]() {
    const auto t0 = std::chrono::steady_clock::now();
    Encoder::Output output = encoder.Encode(image, &error);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return std::pair<Encoder::Output, double>{std::move(output), ms};
  };
  auto warmup = once();
  auto measured = once();
  if (warmup.first.data.empty() || measured.first.data.empty())
    throw std::runtime_error(error.empty() ? "encode failed" : error);
  if (measured.first.n_tokens != expect_tokens ||
      measured.first.width != 2304 ||
      measured.first.data.size() !=
          static_cast<std::size_t>(expect_tokens) * 2304 ||
      encoder.TokensFor(static_cast<int>(image.height),
                        static_cast<int>(image.width)) != expect_tokens) {
    throw std::runtime_error("shape " + std::to_string(image.width) + "x" +
                             std::to_string(image.height) + " -> " +
                             std::to_string(measured.first.n_tokens) + "x" +
                             std::to_string(measured.first.width));
  }
  double sum = 0;
  for (float value : measured.first.data)
    sum += static_cast<double>(value);
  if (!std::isfinite(sum))
    throw std::runtime_error("encode sum is not finite");
  return {warmup.second, measured.second, measured.first.n_tokens,
          measured.first.width, sum};
}

}  // namespace

int main() {
  try {
    const fs::path q8 = EnvOr("SUPERROC_INK_MMPROJ", "");
    const fs::path f16 = EnvOr("SUPERROC_INK_MMPROJ_F16", "");
    const fs::path image_path = EnvOr("SUPERROC_INK_IMAGE", "");
    for (const fs::path& path : {q8, f16, image_path}) {
      if (!fs::is_regular_file(path)) {
        std::cout << "SKIP missing " << path << "\n";
        return 77;
      }
    }

    const auto test_image =
        superroc::core::DecodeImage(superroc::core::ReadImageFile(image_path));
    if (test_image.width != 448 || test_image.height != 448)
      throw std::runtime_error("test image is not 448x448");
    superroc::core::Image square;
    square.width = 1024;
    square.height = 1024;
    square.pixels.assign(static_cast<std::size_t>(1024) * 1024 * 3, 128);

    std::cout.setf(std::ios::fixed);
    std::cout.precision(3);
    const char* prof = std::getenv("SUPERROC_INK_VIS_PROFILE");
    if (prof != nullptr && prof[0] != '\0' && prof[0] != '0') {
      std::string error;
      const auto encoder = Encoder::Open(f16, &error);
      if (!encoder)
        throw std::runtime_error("open " + f16.string() + ": " + error);
      const Timed big = TimeEncode(*encoder, square, 676);
      std::cout << "INKVIS-PROF-WALL f16 image_1024 warmup_ms=" << big.warmup_ms
                << " encode_ms=" << big.encode_ms
                << " n_tokens=" << big.n_tokens << " width=" << big.width
                << " sum=" << big.sum << "\n";
      std::cout << "PASS\n";
      return 0;
    }
    const auto report = [&](const char* name, const fs::path& path) {
      std::string error;
      const auto encoder = Encoder::Open(path, &error);
      if (!encoder)
        throw std::runtime_error("open " + path.string() + ": " + error);
      const Timed test = TimeEncode(*encoder, test_image, 144);
      const Timed big = TimeEncode(*encoder, square, 676);
      std::cout << "INKVIS " << name
                << " test_image warmup_ms=" << test.warmup_ms
                << " encode_ms=" << test.encode_ms
                << " n_tokens=" << test.n_tokens << " width=" << test.width
                << " sum=" << test.sum << "\n";
      std::cout << "INKVIS " << name
                << " image_1024 warmup_ms=" << big.warmup_ms
                << " encode_ms=" << big.encode_ms
                << " n_tokens=" << big.n_tokens << " width=" << big.width
                << " sum=" << big.sum << "\n";
    };
    report("q8", q8);
    report("f16", f16);
    std::cout << "PASS\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}

#endif
