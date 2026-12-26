// The image tower against rows computed from its definition in 32 bits.
//
//   nemochonk_vision_rows_test PROJECTOR DIR [NAME...]
//
// DIR holds, per picture, NAME.png (or .jpg, .webp), NAME.pixels.npy (channel,
// row, column; normalized) and NAME.rows.npy (cell, width); all of them when no
// name is given. Every picture runs twice: the second time checks that a run
// repeats and gives the time without first-use costs. Skips (77) without files
// or GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/preprocess.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace fs = std::filesystem;
namespace vision = superroc::models::nemochonk::vision;

constexpr double kMinimumCosine = 0.999;
constexpr double kPixelLimit = 2e-5;  // Of a normalized value.

std::vector<std::uint8_t> ReadFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

/// The values of a version 1 .npy file of little-endian 32-bit floats.
std::vector<float> ReadArray(const fs::path& path) {
  const auto bytes = ReadFile(path);
  if (bytes.size() < 10 || bytes[0] != 0x93 || bytes[6] != 1)
    throw std::runtime_error(path.string() + " is not a version 1 array file");
  const std::size_t start = 10 + bytes[8] + (std::size_t{bytes[9]} << 8);
  const std::string header(bytes.begin() + 10,
                           bytes.begin() + std::min(start, bytes.size()));
  if (header.find("<f4") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error(path.string() + " does not hold 32-bit floats");
  std::vector<float> values((bytes.size() - start) / sizeof(float));
  std::copy_n(bytes.begin() + static_cast<std::ptrdiff_t>(start),
              values.size() * sizeof(float),
              reinterpret_cast<std::uint8_t*>(values.data()));
  return values;
}

fs::path PictureFile(const fs::path& directory, const std::string& name) {
  for (const char* extension : {".png", ".jpg", ".webp"}) {
    if (const auto path = directory / (name + extension); fs::exists(path))
      return path;
  }
  return {};
}

/// Largest difference between our normalized pixels and the reference.
double PixelDifference(const vision::PreparedImage& image,
                       std::span<const float> reference) {
  const std::size_t area = image.pixels.size() / 3;
  if (reference.size() != image.pixels.size())
    throw std::runtime_error("the reference picture has another size");
  double largest = 0;
  for (std::size_t channel = 0; channel < 3; ++channel) {
    for (std::size_t i = 0; i < area; ++i) {
      const double value = (image.pixels[i * 3 + channel] / 255.0F -
                            vision::kImageMean[channel]) /
                           vision::kImageStd[channel];
      largest = std::max(
          largest, OrInf(std::fabs(value - reference[channel * area + i])));
    }
  }
  return largest;
}

bool CheckPicture(vision::Encoder& encoder, const fs::path& directory,
                  const std::string& name) {
  const auto image = vision::PrepareImage(
      vision::ReadPicture(std::make_shared<const std::vector<std::uint8_t>>(
                              ReadFile(PictureFile(directory, name))),
                          vision::kFullEdge));
  const double pixels =
      PixelDifference(image, ReadArray(directory / (name + ".pixels.npy")));
  const auto expected = ReadArray(directory / (name + ".rows.npy"));
  double seconds[2]{};
  std::vector<float> rows[2];
  for (int run = 0; run < 2; ++run) {
    const auto begin = std::chrono::steady_clock::now();
    // An observer makes the tower run again instead of using its store.
    (void)encoder.Encode(image, {},
                         [&](std::string_view stage, std::span<const float> v) {
                           if (stage == "rows")
                             rows[run].assign(v.begin(), v.end());
                         });
    seconds[run] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
  }
  if (rows[0].size() != expected.size())
    throw std::runtime_error("the reference has another number of rows");
  const std::size_t count = image.grid.Rows();
  const std::size_t width = expected.size() / count;
  std::vector<double> cosines(count);
  double largest = 0;
  for (std::size_t row = 0; row < count; ++row) {
    double both = 0;
    double ours = 0;
    double theirs = 0;
    for (std::size_t i = row * width; i < (row + 1) * width; ++i) {
      both += double{rows[0][i]} * expected[i];
      ours += double{rows[0][i]} * rows[0][i];
      theirs += double{expected[i]} * expected[i];
      largest = std::max(largest, std::fabs(double{rows[0][i]} - expected[i]));
    }
    cosines[row] = both / std::sqrt(ours * theirs);
  }
  const auto worst = std::ranges::min_element(cosines) - cosines.begin();
  const double lowest = cosines[worst];
  const auto below = std::ranges::count_if(
      cosines, [](double value) { return !(value >= kMinimumCosine); });
  std::ranges::sort(cosines);
  const bool repeats = rows[0] == rows[1];
  const bool ok = below == 0 && pixels < kPixelLimit && repeats;
  std::printf(
      "%s %-13s %3u x %2u cells | cosine lowest %.6f (row %td) median %.7f, "
      "below %.3f: %td of %zu | largest difference %.4f | pixels %.1e | "
      "%.3f s, first %.3f s%s\n",
      ok ? "ok  " : "FAIL", name.c_str(), image.grid.width, image.grid.height,
      lowest, worst, cosines[count / 2], kMinimumCosine, below, count, largest,
      pixels, seconds[1], seconds[0], repeats ? "" : " | runs differ");
  std::fflush(stdout);
  return ok;
}

}  // namespace

int main(int argc, char** argv) try {
  int devices = 0;
  if (argc < 3 || !fs::exists(argv[1]) || !fs::is_directory(argv[2]) ||
      hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: needs a projector, a reference folder and a GPU\n");
    return 77;
  }
  const fs::path directory = argv[2];
  std::vector<std::string> names(argv + 3, argv + argc);
  if (names.empty()) {
    constexpr std::string_view kEnding = ".rows.npy";
    for (const auto& entry : fs::directory_iterator(directory)) {
      const auto file = entry.path().filename().string();
      if (file.ends_with(kEnding))
        names.push_back(file.substr(0, file.size() - kEnding.size()));
    }
    std::ranges::sort(names);
  }
  if (names.empty()) {
    std::printf("SKIP: no reference rows in %s\n", argv[2]);
    return 77;
  }
  vision::Encoder encoder(argv[1], 3072);
  encoder.Upload();
  std::printf("tower on the GPU: %.1f MiB\n",
              static_cast<double>(encoder.ResidentBytes()) / (1 << 20));
  int failures = 0;
  for (const auto& name : names)
    failures += CheckPicture(encoder, directory, name) ? 0 : 1;
  std::printf(failures == 0 ? "PASS\n" : "%d pictures failed\n", failures);
  return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
