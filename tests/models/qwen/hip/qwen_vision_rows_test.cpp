// The Qwen image encoder on a real image file. With SUPERROC_TEST_QWEN_MMPROJ
// and SUPERROC_TEST_QWEN_IMAGE set it encodes the picture twice and expects the
// same finite rows both times. SUPERROC_TEST_QWEN_ROWS names a file for the
// rows (32-bit floats, one row after the other), so that they can be compared
// with another implementation. Exit 77 without the two files.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/image.hpp"
#include "src/models/qwen/vision/encoder.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace vision = superroc::models::qwen::vision;

namespace {
std::vector<float> Rows(vision::Encoder& encoder,
                        const superroc::core::Image& image) {
  const auto rows = encoder.Encode(image);
  if (rows == nullptr)
    return {};
  std::vector<float> host(std::size_t{rows->rows()} * rows->width());
  if (hipMemcpy(host.data(), rows->data(), host.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return {};
  return host;
}
}  // namespace

int main() {
  const char* sidecar = std::getenv("SUPERROC_TEST_QWEN_MMPROJ");
  const char* picture = std::getenv("SUPERROC_TEST_QWEN_IMAGE");
  if (sidecar == nullptr || picture == nullptr) {
    std::cout << "SKIP: no image file and picture given\n";
    return 77;
  }
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(
      sidecar, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (!reader) {
    std::cerr << "FAIL " << error << "\n";
    return 1;
  }
  const auto width = static_cast<std::uint32_t>(
      reader->GetMetadataUint64("clip.vision.projection_dim").value_or(0));
  vision::Encoder encoder(sidecar, width);
  const auto image = vision::ResizeImage(
      superroc::core::DecodeImage(superroc::core::ReadImageFile(picture)));
  const auto first = Rows(encoder, image);
  const auto second = Rows(encoder, image);
  const std::size_t expected =
      std::size_t{image.width / 32} * (image.height / 32) * width;
  if (first.size() != expected || first != second ||
      !std::ranges::all_of(first, [](float x) { return std::isfinite(x); })) {
    std::cerr << "FAIL rows: " << first.size() << " values, expected "
              << expected << ", repeated run "
              << (first == second ? "equal" : "different") << "\n";
    return 1;
  }
  if (const char* out = std::getenv("SUPERROC_TEST_QWEN_ROWS")) {
    std::ofstream file(out, std::ios::binary);
    file.write(reinterpret_cast<const char*>(first.data()),
               static_cast<std::streamsize>(first.size() * sizeof(float)));
    if (!file) {
      std::cerr << "FAIL cannot write " << out << "\n";
      return 1;
    }
  }
  std::cout << "PASS " << image.width << "x" << image.height << ", "
            << expected / width << " rows of " << width << "\n";
  return 0;
}
