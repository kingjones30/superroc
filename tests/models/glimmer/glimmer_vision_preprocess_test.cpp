// Muse-Glimmer vision preprocessor: the host-side graph inputs of one image
// (patch grid, bicubic resize, planar normalised pixels, sparse-window
// permutation, 2D-RoPE positions, window mask, merge permutation) against
// expectations derived independently from the reference host code. CPU only.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/glimmer/vision/preprocess.hpp"
#include "tests/models/glimmer/glimmer_vision_preprocess_fixture.hpp"

namespace vision = superroc::models::glimmer::vision;
using superroc::core::Image;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL " << what << '\n';
  }
}

Image Solid(std::uint32_t width, std::uint32_t height, std::uint8_t r,
            std::uint8_t g, std::uint8_t b) {
  Image image;
  image.width = width;
  image.height = height;
  image.pixels.resize(std::size_t{width} * height * 3);
  for (std::size_t i = 0; i < image.pixels.size(); i += 3) {
    image.pixels[i] = r;
    image.pixels[i + 1] = g;
    image.pixels[i + 2] = b;
  }
  return image;
}

bool Same(const std::vector<std::int32_t>& got, const std::int32_t* expected,
          std::size_t count) {
  return got.size() == count &&
         std::memcmp(got.data(), expected, count * 4) == 0;
}

}  // namespace

int main() {
  // An 896x224 image is already a whole number of 28-pixel cells: a 64x16
  // patch grid in two sparse windows, 256 merged tokens.
  {
    const auto prepared = vision::PreprocessImage(Solid(896, 224, 200, 10, 30));
    Check(prepared.width == 896 && prepared.height == 224, "896x224 size");
    Check(prepared.grid_w == 64 && prepared.grid_h == 16, "896x224 grid");
    Check(prepared.tokens() == 1024 && prepared.output_tokens() == 256,
          "896x224 token counts");
    Check(Same(prepared.sp_perm, kFixtureSpPerm, kFixtureTokens), "sp_perm");
    Check(Same(prepared.inv_perm, kFixtureInvPerm, kFixtureTokens), "inv_perm");
    Check(Same(prepared.ds_perm, kFixtureDsPerm, kFixtureTokens), "ds_perm");
    Check(Same(prepared.pos_w, kFixturePosW, kFixtureTokens), "pos_w");
    Check(Same(prepared.pos_h, kFixturePosH, kFixtureTokens), "pos_h");
    // A solid image resamples to itself: every pixel of a plane is the
    // normalised channel value.
    const std::uint8_t channels[3] = {200, 10, 30};
    const std::size_t plane = std::size_t{896} * 224;
    bool pixels_ok = prepared.pixels.size() == 3 * plane;
    for (std::uint32_t c = 0; pixels_ok && c < 3; ++c) {
      const float expected =
          (static_cast<float>(channels[c]) / 255.0F - 0.5F) / 0.5F;
      for (std::size_t i = 0; i < plane; ++i) {
        if (prepared.pixels[c * plane + i] != expected) {
          pixels_ok = false;
          break;
        }
      }
    }
    Check(pixels_ok, "solid image pixels");
    // Block-diagonal window mask: zero inside a window's block, -inf outside.
    const std::vector<float> mask = vision::WindowMask(prepared);
    Check(mask.size() == std::size_t{1024} * 1024, "mask size");
    bool mask_ok = true;
    std::size_t offset = 0;
    for (std::size_t w = 0; w < kFixtureWindowCount; ++w) {
      const std::size_t length =
          static_cast<std::size_t>(kFixtureWindowSizes[w]);
      for (std::size_t a = 0; a < length; ++a) {
        for (std::size_t b = 0; b < 1024; ++b) {
          const float value = mask[(offset + a) * 1024 + b];
          const bool inside = b >= offset && b < offset + length;
          if (inside ? value != 0.0F : !std::isinf(value) || value > 0.0F) {
            mask_ok = false;
          }
        }
      }
      offset += length;
    }
    Check(mask_ok && offset == 1024, "window mask");
  }
  // A square image keeps the aspect ratio: 300x300 -> 11x11 aspect cells
  // (the floor/ceil candidates tie on |nph/npw - 1| and the tie-break takes
  // the larger token count), resized to 308x308, a 22x22 patch grid, one
  // window, identity permutation, raster positions, no masked pair.
  {
    const auto prepared = vision::PreprocessImage(Solid(300, 300, 0, 0, 0));
    Check(prepared.width == 308 && prepared.height == 308, "square size");
    Check(prepared.grid_w == 22 && prepared.grid_h == 22, "square grid");
    Check(prepared.tokens() == 484 && prepared.output_tokens() == 121,
          "square token counts");
    bool identity = true;
    for (std::uint32_t i = 0; i < 484; ++i) {
      identity = identity &&
                 prepared.sp_perm[i] == static_cast<std::int32_t>(i) &&
                 prepared.inv_perm[i] == static_cast<std::int32_t>(i) &&
                 prepared.pos_w[i] == static_cast<std::int32_t>(i % 22 + 1) &&
                 prepared.pos_h[i] == static_cast<std::int32_t>(i / 22 + 1);
    }
    Check(identity, "square identity permutation and raster positions");
    bool unmasked = true;
    for (const float value : vision::WindowMask(prepared)) {
      unmasked = unmasked && value == 0.0F;
    }
    Check(unmasked, "square single window has no masked pair");
    // Merge order: cells raster, then row-major inside the 2x2 cell.
    bool merge_ok = true;
    for (std::uint32_t o = 0; o < 121; ++o) {
      const std::uint32_t oy = o / 11, ox = o % 11;
      merge_ok = merge_ok &&
                 prepared.ds_perm[4 * o + 0] ==
                     static_cast<std::int32_t>((oy * 2) * 22 + ox * 2) &&
                 prepared.ds_perm[4 * o + 1] ==
                     static_cast<std::int32_t>((oy * 2) * 22 + ox * 2 + 1) &&
                 prepared.ds_perm[4 * o + 2] ==
                     static_cast<std::int32_t>((oy * 2 + 1) * 22 + ox * 2) &&
                 prepared.ds_perm[4 * o + 3] ==
                     static_cast<std::int32_t>((oy * 2 + 1) * 22 + ox * 2 + 1);
    }
    Check(merge_ok, "square merge permutation");
  }
  // Refusals.
  {
    bool threw = false;
    try {
      (void)vision::PreprocessImage(Image{});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw, "empty image refused");
    // A square 2000x2000 image clamps to the 64x64-cell cap: 128x128
    // patches merge to exactly 4096 tokens, which the cap admits.
    const auto capped = vision::PreprocessImage(Solid(2000, 2000, 0, 0, 0));
    Check(capped.output_tokens() == 4096 && capped.grid_w == 128 &&
              capped.grid_h == 128,
          "oversized square clamps to the token cap");
    // The clamp keeps the aspect ratio, so only a clamped aspect whose
    // rounded cell counts still land over the cap is refused: 1000000x10
    // has no candidate under 4096 tokens and the fallback exceeds it.
    threw = false;
    try {
      (void)vision::PreprocessImage(Solid(1000000, 10, 0, 0, 0));
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw, "image over the token cap refused");
  }
  if (failures != 0) {
    std::cout << "FAIL glimmer_vision_preprocess_test (" << failures << ")\n";
    return 1;
  }
  std::cout << "PASS glimmer_vision_preprocess_test\n";
  return 0;
}
