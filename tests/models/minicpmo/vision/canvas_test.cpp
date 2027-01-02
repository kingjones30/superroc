#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "src/models/minicpmo/canvas_positions.hpp"

namespace mo = superroc::models::minicpmo;

int main(int argc, char** argv) try {
  const bool full = argc > 1;
  const auto path =
      full ? std::filesystem::path(argv[1])
           : std::filesystem::path(__FILE__).parent_path() / "canvas.txt";
  std::ifstream in(path);
  if (!in && !full && !std::filesystem::exists(path)) {
    std::cout << "SKIP missing maker canvas.txt, pass ref/canvas.txt for the "
                 "full set\n";
    return 77;
  }
  in.exceptions(std::ios::badbit | std::ios::failbit);
  const unsigned cases = full ? 200 : 20;
  for (unsigned i = 0; i < cases; ++i) {
    unsigned length, count;
    std::int64_t batch, stream;
    in >> length >> count >> batch >> stream;
    if (count > 4 || length > superroc::core::kMaxImagePixels)
      throw std::runtime_error("Invalid canvas case header");
    std::vector<mo::vision::Layout> images(count);
    for (auto& image : images) {
      unsigned th, tw, sh, sw;
      in >> th >> tw >> image.lines >> image.columns >> sh >> sw;
      image.overview = {th * 56, tw * 56};
      image.slice = {sh * 56, sw * 56};
    }
    std::vector<std::int32_t> tokens(length);
    for (auto& id : tokens)
      in >> id;
    for (auto mode : {mo::CanvasMode::kBatch, mo::CanvasMode::kStream}) {
      auto result = mo::CanvasPositions(tokens, images, {1, 2, 3, 4, 5}, mode);
      if (result.next != (mode == mo::CanvasMode::kBatch ? batch : stream)) {
        std::cerr << "Next position mismatch in case " << i << '\n';
        return 1;
      }
      for (unsigned axis = 0; axis < result.axes.size(); ++axis) {
        for (unsigned j = 0; j < length; ++j) {
          std::int64_t expected;
          in >> expected;
          if (expected != result.axes[axis][j]) {
            std::cerr << "Mismatch case " << i << " axis " << axis << " token "
                      << j << " expected " << expected << " got "
                      << result.axes[axis][j] << '\n';
            return 1;
          }
        }
      }
    }
  }
  std::cout << cases << " canvas prompts passed\n";
} catch (const std::exception& e) {
  std::cerr << "Canvas test failed: " << e.what() << '\n';
  return 1;
}
