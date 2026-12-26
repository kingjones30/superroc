// Picture sizes, colours, resize, prompt layout and cache identity of the
// NemoChonk image path, on the CPU and without a model file. The numbers in
// vision_reference.hpp come from the publisher's own code.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/nemochonk/vision/preprocess.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"
#include "tests/models/nemochonk/vision_pictures.hpp"
#include "tests/models/nemochonk/vision_reference.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace core = superroc::core;
namespace vision = superroc::models::nemochonk::vision;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::NemoChonkImageMarker;
using superroc::tokenization::TokenId;

/// 40 x 20 pixels, orientation 6: shown as 20 x 40.
constexpr std::uint8_t kTurnedJpeg[] = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01,
    0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xe1, 0x00, 0x22,
    0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x4d, 0x4d, 0x00, 0x2a, 0x00, 0x00,
    0x00, 0x08, 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43,
    0x00, 0x1b, 0x12, 0x14, 0x17, 0x14, 0x11, 0x1b, 0x17, 0x16, 0x17, 0x1e,
    0x1c, 0x1b, 0x20, 0x28, 0x42, 0x2b, 0x28, 0x25, 0x25, 0x28, 0x51, 0x3a,
    0x3d, 0x30, 0x42, 0x60, 0x55, 0x65, 0x64, 0x5f, 0x55, 0x5d, 0x5b, 0x6a,
    0x78, 0x99, 0x81, 0x6a, 0x71, 0x90, 0x73, 0x5b, 0x5d, 0x85, 0xb5, 0x86,
    0x90, 0x9e, 0xa3, 0xab, 0xad, 0xab, 0x67, 0x80, 0xbc, 0xc9, 0xba, 0xa6,
    0xc7, 0x99, 0xa8, 0xab, 0xa4, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x1c, 0x1e,
    0x1e, 0x28, 0x23, 0x28, 0x4e, 0x2b, 0x2b, 0x4e, 0xa4, 0x6e, 0x5d, 0x6e,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x14, 0x00, 0x28, 0x03,
    0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00,
    0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0xff, 0xc4, 0x00, 0x14,
    0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xc4, 0x00, 0x16, 0x01, 0x01,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x05, 0xff, 0xc4, 0x00, 0x14, 0x11, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02,
    0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0x84, 0x04, 0xed, 0x80, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x7f, 0xff, 0xd9};

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAILED: %s\n", what.c_str());
  }
}

template<class Error, class Call>
void CheckThrows(Call&& call, const std::string& part,
                 const std::string& what) {
  try {
    call();
  } catch (const Error& e) {
    Check(std::string(e.what()).find(part) != std::string::npos,
          what + ": message is '" + e.what() + "'");
    return;
  } catch (const std::exception& e) {
    Check(false, what + ": wrong exception '" + e.what() + "'");
    return;
  }
  Check(false, what + ": no exception");
}

std::shared_ptr<const std::vector<std::uint8_t>> Bytes(
    std::span<const std::uint8_t> bytes) {
  return std::make_shared<const std::vector<std::uint8_t>>(bytes.begin(),
                                                           bytes.end());
}

void TestGrids() {
  for (const auto& row : vision_reference::kGrids) {
    const std::string name =
        std::to_string(row[0]) + "x" + std::to_string(row[1]);
    Check(vision::ImageGrid(row[0], row[1]) == vision::Grid{row[2], row[3]},
          "full-detail grid of " + name);
    Check(vision::ImageGrid(row[0], row[1], vision::kLowEdge) ==
              vision::Grid{row[4], row[5]},
          "low-detail grid of " + name);
  }
  CheckThrows<std::invalid_argument>([] { (void)vision::ImageGrid(0, 4); },
                                     "no pixels", "empty picture");
}

void TestResize(std::span<const std::uint8_t> source, std::uint32_t width,
                std::uint32_t height, std::span<const float> expected,
                std::uint32_t to_width, std::uint32_t to_height) {
  const core::Image image{width, height, {source.begin(), source.end()}};
  const auto got = vision::ResizeCubic(image, to_width, to_height);
  Check(got.size() == expected.size(), "resized size");
  float largest = 0.0F;
  for (std::size_t i = 0; i < std::min(got.size(), expected.size()); ++i)
    largest = std::max(largest, OrInf(std::fabs(got[i] - expected[i])));
  std::printf("resize %ux%u to %ux%u: largest difference %.6f of 255\n", width,
              height, to_width, to_height, largest);
  Check(largest < 5e-4F, "resized values");
  // The same size is the picture itself.
  const auto same = vision::ResizeCubic(image, width, height);
  Check(std::ranges::equal(same, source,
                           [](float a, std::uint8_t b) { return a == b; }),
        "resize to the same size");
}

void TestColours(const char* name, std::span<const std::uint8_t> file,
                 std::span<const std::uint8_t> colours) {
  const auto image = core::DecodeImage(file, core::AlphaMode::kWhite);
  Check(std::ranges::equal(image.pixels, colours),
        std::string(name) + ": colours over white");
  // Dropping the alpha stays the default for the other families.
  Check(core::DecodeImage(file).pixels.size() == colours.size(),
        std::string(name) + ": default decode");
}

void TestLayout() {
  const std::vector<TokenId> expected{10, 10, 10, 12, 10, 10, 10, 13};
  Check(vision::ImageTokens({3, 2}) == expected, "3 x 2 cells");
  Check(vision::ImageTokens({1, 1}) == std::vector<TokenId>{10, 13},
        "one cell");
  Check(vision::Grid{55, 55}.PromptTokens() == 3080, "largest picture");
}

void TestPrompt() {
  // 4 x 3 pixels: one cell. The RGBA file is 3 x 2 pixels: one cell too.
  ChatMessage::ImagePart first{0, Bytes(vision_reference::kPngRgba)};
  ChatMessage::ImagePart second{0, Bytes(vision_reference::kPngRgb)};
  const std::vector<TokenId> tokens{1, 3, 500, 10, 501, 10, 4};
  const std::vector<NemoChonkImageMarker> markers{{3, &first}, {5, &second}};
  const auto prompt = vision::ExpandImages(tokens, markers, "projector", 100);
  const std::vector<TokenId> expected{1, 3, 500, 10, 13, 501, 10, 13, 4};
  Check(prompt.tokens == expected, "expanded tokens");
  Check(prompt.images.size() == 2 && prompt.images[0].offset == 3 &&
            prompt.images[1].offset == 6,
        "picture offsets");
  Check(prompt.identities.size() == 2 &&
            prompt.identities[0] != prompt.identities[1],
        "one identity per picture");

  // A later request that adds a picture keeps the identity of the first.
  const std::vector<TokenId> short_tokens{1, 3, 500, 10, 501};
  const auto shorter = vision::ExpandImages(
      short_tokens, std::span(markers).first(1), "projector", 100);
  Check(shorter.identities.back() == prompt.identities.front(),
        "a conversation that grows keeps its identity");
  Check(vision::CountTokens(tokens, markers) == prompt.tokens.size() &&
            vision::CountTokens(short_tokens, std::span(markers).first(1)) ==
                shorter.tokens.size(),
        "the count is the length of the prompt");

  // Same layout, other picture; same picture, other projector or place.
  const std::vector<NemoChonkImageMarker> other{{3, &second}};
  const auto changed =
      vision::ExpandImages(short_tokens, other, "projector", 100);
  Check(changed.tokens == shorter.tokens &&
            changed.identities.back() != shorter.identities.back(),
        "a changed picture changes the identity");
  Check(vision::ExpandImages(short_tokens, std::span(markers).first(1),
                             "other projector", 100)
                .identities.back() != shorter.identities.back(),
        "the projector is part of the identity");

  // A copy of the same file is the same picture; low detail is another.
  ChatMessage::ImagePart copy{0, Bytes(vision_reference::kPngRgba)};
  const std::vector<NemoChonkImageMarker> copied{{3, &copy}};
  Check(vision::ExpandImages(short_tokens, copied, "projector", 100)
                .identities.back() == shorter.identities.back(),
        "the same file has the same identity");
  copy.low_detail = true;
  const auto low = vision::ExpandImages(short_tokens, copied, "projector", 100);
  Check(low.identities.back() != shorter.identities.back(),
        "low detail is another input");

  // Limits and unusable input.
  Check(
      vision::ExpandImages(tokens, markers, "projector", 9).tokens.size() == 9,
      "a prompt that fills the context");
  CheckThrows<std::length_error>(
      [&] { (void)vision::ExpandImages(tokens, markers, "projector", 8); },
      "2 images take 4 tokens beside 5 tokens of text",
      "pictures past the context");
  // The text alone is too long: no advice about pictures.
  CheckThrows<std::length_error>(
      [&] { (void)vision::ExpandImages(tokens, markers, "projector", 4); },
      "prompt has 5 text tokens but the context is 4; increase --context",
      "text past the context");
  const std::vector<std::uint8_t> text{'h', 'e', 'l', 'l', 'o', ' ', 'y',
                                       'o', 'u', ' ', 'a', 'l', 'l'};
  ChatMessage::ImagePart broken{0, Bytes(text)};
  const std::vector<NemoChonkImageMarker> bad{{3, &broken}};
  CheckThrows<std::invalid_argument>(
      [&] { (void)vision::ExpandImages(short_tokens, bad, "projector", 100); },
      "PNG, JPEG or WebP", "a file that is no picture");
  const std::vector<NemoChonkImageMarker> misplaced{{2, &first}};
  CheckThrows<std::logic_error>(
      [&] {
        (void)vision::ExpandImages(short_tokens, misplaced, "projector", 100);
      },
      "markers", "a marker without its image token");
}

void TestSizes() {
  namespace ref = vision_reference;
  const auto turned = [](unsigned orientation) {
    return vision_pictures::Drawn(5, 3, 1, orientation);
  };
  std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> files{
      Bytes(ref::kPngRgba),    Bytes(ref::kWebpRgba), Bytes(ref::kPngGrayAlpha),
      Bytes(ref::kPngPalette), Bytes(ref::kPngRgb),   Bytes(kTurnedJpeg)};
  for (unsigned orientation = 1; orientation <= 8; ++orientation)
    files.push_back(turned(orientation));
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string name = "file " + std::to_string(i);
    const auto size = core::ReadImageSize(*files[i]);
    const auto image = core::DecodeImage(*files[i]);
    Check(size.width == image.width && size.height == image.height,
          name + ": the header gives the size of the decoded picture");
    // Half a file and a file without its end.
    for (const std::size_t kept : {files[i]->size() / 2, files[i]->size() - 2})
      CheckThrows<std::invalid_argument>(
          [&] { (void)core::ReadImageSize(std::span(*files[i]).first(kept)); },
          "", name + " cut to " + std::to_string(kept) + " bytes");
  }
  const auto jpeg = core::ReadImageSize(kTurnedJpeg);
  Check(jpeg.width == 20 && jpeg.height == 40, "a photo taken upright");
  CheckThrows<std::invalid_argument>(
      [] {
        (void)core::ReadImageSize(*vision_pictures::Undecodable(10000, 7000));
      },
      "10000 x 7000 pixels, over the decoded pixel limit", "70 megapixels");
}

/// A request pays for the headers of its pictures only: these files have no
/// usable pixels, so anything that decodes one fails.
void TestNothingIsDecoded() {
  constexpr std::size_t kPictures = 1400;
  std::vector<ChatMessage::ImagePart> parts;
  parts.reserve(kPictures);
  std::vector<NemoChonkImageMarker> markers;
  std::vector<TokenId> tokens{1};
  for (std::size_t i = 0; i < kPictures; ++i) {
    parts.push_back({0, vision_pictures::Undecodable(1540, 1540, i)});
    markers.push_back({tokens.size(), &parts.back()});
    tokens.push_back(vision::kImageToken);
  }
  Check(vision::CountTokens(tokens, markers) == 1 + kPictures * 3080,
        "1,400 full-size pictures are counted");
  CheckThrows<std::length_error>(
      [&] { (void)vision::ExpandImages(tokens, markers, "projector", 65536); },
      "1400 images take 4312000 tokens", "too many pictures");
  const auto prompt =
      vision::ExpandImages(std::span(tokens).first(2),
                           std::span(markers).first(1), "projector", 65536);
  Check(prompt.tokens.size() == 3081, "a prompt with one full-size picture");
  CheckThrows<std::invalid_argument>(
      [&] { (void)vision::PrepareImage(*prompt.images[0].image); },
      "invalid PNG image", "damaged pixels show when the tower takes them");
}

void TestPasses() {
  // Text, a picture of 6 positions, text, two pictures side by side, text.
  const auto wide = vision_pictures::Drawn(56, 56, 1);
  ChatMessage::ImagePart part{0, wide};
  const std::vector<TokenId> tokens{1, 500, 10, 501, 10, 10, 502, 503};
  const std::vector<NemoChonkImageMarker> markers{
      {2, &part}, {4, &part}, {5, &part}};
  const auto prompt = vision::ExpandImages(tokens, markers, "projector", 100);
  Check(prompt.tokens.size() == 23 && prompt.images[1].offset == 9 &&
            prompt.images[2].offset == 15,
        "places of three pictures");
  std::vector<std::size_t> cuts;
  for (std::size_t at = 0; at < prompt.tokens.size();) {
    at += vision::PassTokens(prompt, at, prompt.tokens.size() - at);
    cuts.push_back(at);
  }
  Check(cuts == std::vector<std::size_t>{9, 15, 23},
        "a pass ends where a second picture begins");
  // Shorter steps and a start inside a picture.
  Check(vision::PassTokens(prompt, 0, 4) == 4 &&
            vision::PassTokens(prompt, 5, 18) == 4 &&
            vision::PassTokens(prompt, 8, 15) == 7 &&
            vision::PassTokens(prompt, 21, 2) == 2,
        "steps that begin anywhere");
  Check(vision::PassTokens({}, 0, 7) == 7, "a prompt without pictures");
}

}  // namespace

int main() {
  namespace ref = vision_reference;
  TestGrids();
  TestResize(ref::kUpSource, 4, 3, ref::kUpTarget, 7, 5);
  TestResize(ref::kDownSource, 9, 7, ref::kDownTarget, 4, 3);
  TestColours("PNG RGBA", ref::kPngRgba, ref::kPngRgbaColours);
  TestColours("WebP RGBA", ref::kWebpRgba, ref::kWebpRgbaColours);
  TestColours("PNG gray + alpha", ref::kPngGrayAlpha,
              ref::kPngGrayAlphaColours);
  TestColours("PNG palette", ref::kPngPalette, ref::kPngPaletteColours);
  TestColours("PNG RGB", ref::kPngRgb, ref::kPngRgbColours);
  TestLayout();
  TestPrompt();
  TestSizes();
  TestNothingIsDecoded();
  TestPasses();
  std::printf(failures == 0 ? "PASS\n" : "%d checks failed\n", failures);
  return failures == 0 ? 0 : 1;
}
