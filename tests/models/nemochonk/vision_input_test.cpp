// The image tower as a server uses it: in slices, for several prompts at once,
// and with a picture that fails.
//
//   nemochonk_vision_input_test PROJECTOR
//
// The pictures are made here and small; vision_rows_test.cpp checks the values
// against the reference. Skips (77) without the projector or a GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk/vision/device_input.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"
#include "tests/models/nemochonk/vision_pictures.hpp"

namespace {

namespace vision = superroc::models::nemochonk::vision;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::NemoChonkImageMarker;
using superroc::tokenization::TokenId;

constexpr std::uint32_t kWidth = 3072;
constexpr std::chrono::milliseconds kOneBlock{0};
constexpr float kUntouched = -7.0F;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  failures += ok ? 0 : 1;
}

vision::Picture Picture(std::uint32_t width, std::uint32_t height,
                        unsigned seed) {
  return vision::ReadPicture(vision_pictures::Drawn(width, height, seed),
                             vision::kFullEdge);
}

std::vector<float> Download(const float* data, std::size_t count) {
  std::vector<float> host(count);
  if (hipMemcpy(host.data(), data, count * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("reading the rows failed");
  return host;
}

std::vector<float> Rows(const vision::Encoder::Embedding& rows) {
  return Download(rows.data(), std::size_t{rows.rows()} * rows.width());
}

/// One text token, then the pictures side by side, then one text token.
std::shared_ptr<const vision::Prompt> MakePrompt(
    std::span<const std::shared_ptr<const vision_pictures::File>> files) {
  std::vector<ChatMessage::ImagePart> parts;
  for (const auto& file : files)
    parts.push_back({0, file});
  std::vector<NemoChonkImageMarker> markers;
  std::vector<TokenId> tokens{500};
  for (const auto& part : parts) {
    markers.push_back({tokens.size(), &part});
    tokens.push_back(vision::kImageToken);
  }
  tokens.push_back(501);
  return std::make_shared<const vision::Prompt>(
      vision::ExpandImages(tokens, markers, "projector", 4096));
}

/// A prompt on its way through the model, a few positions per pass.
struct Reader {
  std::shared_ptr<const vision::Prompt> prompt;
  vision::DeviceInput input;
  std::uint32_t position{0};
  std::vector<float> hidden;  ///< what the passes read, per position

  Reader(std::shared_ptr<const vision::Prompt> pictures,
         std::shared_ptr<vision::Encoder> encoder)
      : prompt(std::move(pictures)) {
    input.Configure(prompt, std::move(encoder));
  }
  [[nodiscard]] bool Done() const { return position == prompt->tokens.size(); }
  /// One turn of the scheduler: a slice of the tower or a prompt pass.
  void Turn(float* device, std::uint32_t pass) {
    if (input.Prepare(position, kOneBlock))
      return;
    const auto count = static_cast<std::uint32_t>(input.PassTokens(
        position,
        std::min<std::size_t>(pass, prompt->tokens.size() - position)));
    const std::vector<float> before(std::size_t{count} * kWidth, kUntouched);
    if (hipMemcpy(device, before.data(), before.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("writing the positions failed");
    input.Inject(device, position, count, kWidth, 1, nullptr);
    const auto after = Download(device, before.size());
    hidden.insert(hidden.end(), after.begin(), after.end());
    position += count;
  }
};

/// Every cell holds the row of its own picture and nothing else changed.
bool Placed(const Reader& reader, vision::Encoder& encoder) {
  std::vector<float> expected(reader.prompt->tokens.size() * kWidth,
                              kUntouched);
  for (const auto& image : reader.prompt->images) {
    std::vector<float> rows;
    (void)encoder.Encode(vision::PrepareImage(*image.image), {},
                         [&](std::string_view stage, std::span<const float> v) {
                           if (stage == "rows")
                             rows.assign(v.begin(), v.end());
                         });
    const vision::Grid& grid = image.image->grid;
    for (std::uint32_t row = 0; row < grid.height; ++row) {
      std::copy_n(
          rows.begin() + std::size_t{row} * grid.width * kWidth,
          std::size_t{grid.width} * kWidth,
          expected.begin() +
              (image.offset + std::size_t{row} * (grid.width + 1)) * kWidth);
    }
  }
  return reader.hidden == expected;
}

/// The first picture of this process runs out of memory in the middle of the
/// tower (SUPERROC_NEMO_VISION_TEST_FAIL=1), while another request moves it on.
void TestFailure(vision::Encoder& encoder) {
  const auto bad = Picture(280, 224, 1);
  const auto good = Picture(224, 280, 2);
  std::shared_ptr<vision::Encoder::Run> first;
  std::shared_ptr<vision::Encoder::Run> second;
  Check(encoder.Advance(bad, first, kOneBlock) == nullptr && first != nullptr,
        "a picture starts");
  (void)hipGetLastError();
  std::shared_ptr<const vision::Encoder::Embedding> rows;
  std::string other = "none";
  int clean = 0;
  int turns = 0;
  try {
    for (; rows == nullptr && turns < 200; ++turns) {
      rows = encoder.Advance(good, second, kOneBlock);
      clean += hipGetLastError() == hipSuccess ? 1 : 0;
    }
  } catch (const std::exception& e) {
    other = e.what();
  }
  Check(rows != nullptr && other == "none",
        "the request behind the failed picture gets its rows; error: " + other);
  Check(clean == turns, "no turn leaves a GPU error behind for the next one");
  std::string own;
  try {
    (void)encoder.Advance(bad, first, kOneBlock);
  } catch (const std::exception& e) {
    own = e.what();
  }
  Check(own.find("image tower: ") == 0,
        "the failed picture fails its own request: " + own);
  Check(hipGetLastError() == hipSuccess, "and only that one");
  Check(encoder.Encode(vision::PrepareImage(bad)) != nullptr,
        "the same picture works the next time");
}

void TestSlices(vision::Encoder& encoder) {
  const auto picture = Picture(700, 420, 3);
  std::vector<float> whole;
  (void)encoder.Encode(vision::PrepareImage(picture), {},
                       [&](std::string_view stage, std::span<const float> v) {
                         if (stage == "rows")
                           whole.assign(v.begin(), v.end());
                       });
  std::shared_ptr<vision::Encoder::Run> run;
  std::shared_ptr<const vision::Encoder::Embedding> rows;
  int calls = 0;
  std::chrono::duration<double, std::milli> longest{0};
  while (rows == nullptr) {
    const auto begin = std::chrono::steady_clock::now();
    rows = encoder.Advance(picture, run, kOneBlock);
    longest = std::max<std::chrono::duration<double, std::milli>>(
        longest, std::chrono::steady_clock::now() - begin);
    ++calls;
  }
  std::printf("%d slices, the longest %.0f ms\n", calls, longest.count());
  Check(calls == 31 && Rows(*rows) == whole,
        "31 slices give the rows of one run, bit for bit");
  const auto before = encoder.EncodedImages();
  Check(encoder.Advance(picture, run, kOneBlock) == rows &&
            encoder.EncodedImages() == before,
        "a known picture comes from the store");
}

/// Two prompts read in turns while the store has room for one picture only. A
/// picture takes more turns to place (45 positions or more, one per turn) than
/// the next one takes to encode (31), so it leaves the store half-read.
void TestTurns(const char* projector) {
  const auto encoder = std::make_shared<vision::Encoder>(projector, kWidth, 1);
  void* device = nullptr;
  if (hipMalloc(&device, std::size_t{64} * kWidth * sizeof(float)) !=
      hipSuccess)
    throw std::runtime_error("no memory for the positions");
  const std::shared_ptr<const vision_pictures::File> files[] = {
      vision_pictures::Drawn(196, 168, 4), vision_pictures::Drawn(168, 196, 5),
      vision_pictures::Drawn(224, 140, 6), vision_pictures::Drawn(140, 224, 7)};
  const auto read = [&](std::span<Reader*> readers) {
    for (int turn = 0; turn < 2000; ++turn) {
      bool done = true;
      for (Reader* reader : readers) {
        if (reader->Done())
          continue;
        reader->Turn(static_cast<float*>(device), 1);
        done = false;
      }
      if (done)
        return true;
    }
    return false;
  };
  {
    Reader a(MakePrompt(std::span(files).first(2)), encoder);
    Reader b(MakePrompt(std::span(files).last(2)), encoder);
    Reader* readers[] = {&a, &b};
    const bool done = read(readers);
    const auto encoded = encoder->EncodedImages();
    Check(done && encoded == 4,
          "two prompts with two pictures each run the tower " +
              std::to_string(encoded) + " times");
    Check(Placed(a, *encoder) && Placed(b, *encoder),
          "every cell holds the row of its own picture");
  }
  {
    const auto before = encoder->EncodedImages();
    Reader a(MakePrompt(std::span(files).first(1)), encoder);
    Reader b(MakePrompt(std::span(files).first(1)), encoder);
    Reader* readers[] = {&a, &b};
    const bool done = read(readers);
    Check(done && encoder->EncodedImages() - before <= 1,
          "two prompts with the same picture run the tower once");
  }
  {
    // A request that ends early lets go of the tower.
    Reader gone(MakePrompt(std::span(files).subspan(1, 1)), encoder);
    gone.Turn(static_cast<float*>(device), 7);
    gone.input.Configure(nullptr, nullptr);
    const auto before = encoder->EncodedImages();
    Reader next(MakePrompt(std::span(files).subspan(2, 1)), encoder);
    Reader* readers[] = {&next};
    const bool done = read(readers);
    Check(done && encoder->EncodedImages() - before == 1,
          "a picture nobody waits for is given up");
  }
  (void)hipFree(device);
}

}  // namespace

int main(int argc, char** argv) try {
  int devices = 0;
  if (argc < 2 || !std::filesystem::exists(argv[1]) ||
      hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: needs a projector and a GPU\n");
    return 77;
  }
  ::setenv("SUPERROC_NEMO_VISION_TEST_FAIL", "1", 1);
  {
    vision::Encoder encoder(argv[1], kWidth);
    TestFailure(encoder);
    TestSlices(encoder);
  }
  ::unsetenv("SUPERROC_NEMO_VISION_TEST_FAIL");
  TestTurns(argv[1]);
  std::printf(failures == 0 ? "PASS\n" : "%d checks failed\n", failures);
  return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
