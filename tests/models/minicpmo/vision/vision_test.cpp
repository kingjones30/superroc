#include <hip/hip_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/minicpmo/vision/encoder.hpp"
#include "tests/testing/or_inf.hpp"

namespace vision = superroc::models::minicpmo::vision;
namespace fs = std::filesystem;

namespace {

// np.save writes these small, C-contiguous headers in format 1.0.
template<class T>
struct Array {
  std::vector<std::size_t> shape;
  std::vector<T> data;
};

template<class T>
Array<T> Read(const fs::path& path, std::string dtype, std::size_t limit) {
  std::ifstream file(path, std::ios::binary);
  auto invalid = [&] {
    return std::runtime_error("Missing or invalid array " + path.string());
  };
  unsigned char start[10];
  if (!file.read(reinterpret_cast<char*>(start), sizeof(start)) ||
      std::string_view(reinterpret_cast<char*>(start), 8) !=
          std::string_view("\x93NUMPY\x01\x00", 8))
    throw invalid();
  std::string header(start[8] + start[9] * 256, ' ');
  if (!file.read(header.data(), header.size()) ||
      header.find("'descr': '" + dtype + "'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    throw invalid();
  const auto begin = header.find('(');
  const auto end = header.find(')');
  if (begin == std::string::npos || end == std::string::npos || end <= begin)
    throw invalid();
  auto* cursor = header.c_str() + begin + 1;
  auto* stop = header.c_str() + end;
  Array<T> array;
  std::size_t count = 1;
  while (cursor < stop) {
    if (*cursor == ' ' || *cursor == ',') {
      ++cursor;
      continue;
    }
    std::size_t dim = 0;
    const auto parsed = std::from_chars(cursor, stop, dim);
    if (parsed.ec != std::errc{} || !dim || dim > limit / count)
      throw invalid();
    count *= dim;
    array.shape.push_back(dim);
    cursor = parsed.ptr;
  }
  array.data.resize(count);
  if (!file.read(reinterpret_cast<char*>(array.data.data()),
                 count * sizeof(T)) ||
      file.peek() != EOF)
    throw invalid();
  return array;
}

struct Metrics {
  double dot = 0, ref2 = 0, got2 = 0, diff2 = 0;
  double max_ref = 0, max_diff = 0;
  void Compare(std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size())
      throw std::runtime_error("Mismatched stage size");
    for (std::size_t i = 0; i < actual.size(); ++i) {
      const double x = actual[i], y = expected[i], error = x - y;
      if (!std::isfinite(error))
        throw std::runtime_error("Non-finite stage data");
      ref2 += y * y;
      got2 += x * x;
      dot += x * y;
      diff2 += error * error;
      max_ref = std::max(max_ref, std::abs(y));
      max_diff = std::max(max_diff, superroc::test::OrInf(std::abs(error)));
    }
  }

  bool Report(const std::string& name) const {
    if (ref2 == 0 || got2 == 0)
      throw std::runtime_error("Zero norm " + name);
    const double cosine = dot / std::sqrt(ref2 * got2);
    const double rms = std::sqrt(diff2 / ref2);
    const double peak = max_diff / max_ref;
    std::cout << std::setprecision(10) << name << " cosine=" << cosine
              << " max_relative=" << peak << " rms_relative=" << rms << '\n';
    // The maker's own BF16 run is 2.2 to 3.8 % from its float32 run on these
    // pictures, the largest value 2 to 6 %.
    return cosine > 0.9998 && rms < 2e-2 && peak < 4e-2;
  }
};

bool Run(vision::Encoder& encoder, const fs::path& folder) {
  using superroc::core::kMaxImagePixels;
  auto rgb = Read<std::uint8_t>(folder / "rgb.npy", "|u1", kMaxImagePixels * 3);
  if (rgb.shape.size() != 3 || rgb.shape.back() != 3)
    throw std::runtime_error("Expected HWC RGB8 input");
  superroc::core::Image image{static_cast<unsigned>(rgb.shape[1]),
                              static_cast<unsigned>(rgb.shape[0]),
                              std::move(rgb.data)};
  const auto layout = vision::Plan({image.width, image.height});
  const unsigned tiles = layout.slices() + 1;
  auto sizes = Read<std::int32_t>(folder / "sizes.npy", "<i4", tiles * 2);
  if (sizes.shape != std::vector<std::size_t>{tiles, 2})
    throw std::runtime_error("Unexpected tile count");
  for (unsigned i = 0; i < tiles; ++i) {
    const auto tile = i ? layout.slice : layout.overview;
    if (sizes.data[i * 2] != static_cast<int>(tile.grid_h()) ||
        sizes.data[i * 2 + 1] != static_cast<int>(tile.grid_w()))
      throw std::runtime_error("Wrong tile grid at " + std::to_string(i));
  }

  struct Stage {
    Array<float> reference;
    Metrics metrics;
    unsigned calls = 0;
    std::size_t offset = 0;
  };
  std::map<std::string, Stage> stages;
  constexpr const char* names[] = {"input",  "patch",   "layer1", "layer7",
                                   "window", "layer27", "post",   "output"};
  auto row_count = [](std::string_view name, unsigned rows) {
    if (name == "output")
      return rows;
    if (name == "window" || name == "layer27" || name == "post")
      return rows * 4;
    return rows * 16;
  };
  for (const std::string name : names) {
    const auto rows = row_count(name, layout.rows());
    const unsigned width = name == "input"    ? vision::kPatchValues
                           : name == "output" ? vision::Encoder::kWidth
                                              : 1152;
    auto& stage = stages[name];
    stage.reference =
        Read<float>(folder / (name + ".npy"), "<f4", std::size_t(rows) * width);
    if (stage.reference.shape != std::vector<std::size_t>{rows, width})
      throw std::runtime_error("Wrong reference shape for " + name);
  }
  const auto result = encoder.Encode(
      image, [&](std::string_view name, std::span<const float> data) {
        auto& s = stages.at(std::string(name));
        const auto tile = s.calls ? layout.slice : layout.overview;
        if (s.calls >= tiles ||
            data.size() != row_count(name, tile.rows()) * s.reference.shape[1])
          throw std::runtime_error("Wrong tile stage " + std::string(name));
        s.metrics.Compare(
            data, std::span(s.reference.data).subspan(s.offset, data.size()));
        s.offset += data.size();
        ++s.calls;
      });
  bool pass = true;
  std::cout << folder.filename() << " rows=" << result->rows() << '\n';
  for (const auto* name : names) {
    const auto& s = stages.at(name);
    if (s.calls != tiles || s.offset != s.reference.data.size())
      throw std::runtime_error("Incomplete stage " + std::string(name));
    const bool ok = s.metrics.Report(name);
    if (std::string_view(name) == "output")
      pass = pass && ok;
    if (std::string_view(name) == "input" && s.metrics.max_diff != 0)
      pass = false;
  }
  if (result->rows() != layout.rows() ||
      result->width() != vision::Encoder::kWidth)
    throw std::runtime_error("Wrong embedding shape");
  std::vector<float> host(std::size_t(result->rows()) * result->width());
  const auto status =
      hipMemcpy(host.data(), result->data(), host.size() * sizeof(float),
                hipMemcpyDeviceToHost);
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
  Metrics returned;
  returned.Compare(host, stages.at("output").reference.data);
  return returned.Report("returned") && pass;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) {
    std::cerr << "Usage: minicpmo_vision_test VISION.gguf REF_DIRECTORY\n";
    return argc == 1 ? 77 : 1;
  }
  vision::Encoder encoder(argv[1]);
  bool ok = true;
  for (auto name : {"example1", "example2", "highway", "fossil"})
    ok = Run(encoder, fs::path(argv[2]) / name) && ok;
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "MiniCPM-o vision test failed: " << e.what() << '\n';
  return 1;
}
