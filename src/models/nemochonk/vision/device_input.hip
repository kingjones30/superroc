#include "src/models/nemochonk/vision/device_input.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace superroc::models::nemochonk::vision {
namespace {

/// How often an encode inside a prompt pass looks for a cancellation.
constexpr std::chrono::milliseconds kInlineSlice{250};

// Position p of the picture (counted from its first cell) is row
// p / (cells + 1) and column p % (cells + 1); the last column is the break
// token, whose embedding stays.
__global__ void InjectCells(float* hidden, const float* rows,
                            std::uint32_t first, std::uint32_t count,
                            std::uint32_t cells, std::uint32_t width,
                            std::uint32_t copies) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t position_values = std::size_t{width} * copies;
  if (i >= count * position_values)
    return;
  const auto at = first + static_cast<std::uint32_t>(i / position_values);
  const std::uint32_t row = at / (cells + 1);
  const std::uint32_t column = at % (cells + 1);
  if (column == cells)
    return;
  hidden[i] = rows[(std::size_t{row} * cells + column) * width + i % width];
}

}  // namespace

void DeviceInput::Configure(std::shared_ptr<const Prompt> prompt,
                            std::shared_ptr<Encoder> encoder) {
  rows_.clear();
  run_.reset();
  if (prompt == nullptr || prompt->images.empty()) {
    prompt_.reset();
    encoder_.reset();
    return;
  }
  if (encoder == nullptr)
    throw std::invalid_argument("image input has no projector");
  prompt_ = std::move(prompt);
  encoder_ = std::move(encoder);
  rows_.resize(prompt_->images.size());
}

void DeviceInput::Release(std::uint32_t position) {
  for (std::size_t i = 0; i < rows_.size(); ++i) {
    const PromptImage& image = prompt_->images[i];
    if (image.offset + image.image->grid.PromptTokens() <= position)
      rows_[i].reset();
  }
}

bool DeviceInput::Prepare(std::uint32_t position,
                          std::chrono::milliseconds slice) {
  if (prompt_ == nullptr)
    return false;
  Release(position);
  for (std::size_t i = 0; i < rows_.size(); ++i) {
    const PromptImage& image = prompt_->images[i];
    if (image.offset + image.image->grid.PromptTokens() <= position)
      continue;
    if (rows_[i] == nullptr && run_ == nullptr)
      rows_[i] = encoder_->Find(image.image->key);
    if (rows_[i] != nullptr)
      return false;
    rows_[i] = encoder_->Advance(*image.image, run_, slice);
    // A completed small image can enter prefill in this same turn.
    // Still yield for pending work, large images and cancellation.
    return !rows_[i] || image.image->grid.Rows() > 256 ||
           (is_cancelled_ && is_cancelled_());
  }
  return false;
}

void DeviceInput::Inject(float* hidden, std::uint32_t position,
                         std::uint32_t count, std::uint32_t width,
                         std::uint32_t copies, hipStream_t stream) {
  if (prompt_ == nullptr)
    return;
  Release(position);
  for (std::size_t i = 0; i < rows_.size(); ++i) {
    const PromptImage& image = prompt_->images[i];
    const Grid& grid = image.image->grid;
    const std::uint32_t begin = std::max(position, image.offset);
    const std::uint32_t end =
        std::min(position + count, image.offset + grid.PromptTokens());
    if (begin >= end)
      continue;
    while (rows_[i] == nullptr) {
      if (is_cancelled_ && is_cancelled_())
        throw std::runtime_error("vision encoding cancelled");
      rows_[i] = encoder_->Advance(*image.image, run_, kInlineSlice);
    }
    const auto& rows = rows_[i];
    if (rows->width() != width || rows->rows() != grid.Rows())
      throw std::logic_error("picture rows do not match the language model");
    const std::size_t values = std::size_t{end - begin} * width * copies;
    InjectCells<<<static_cast<std::uint32_t>((values + 255) / 256), 256, 0,
                  stream>>>(
        hidden + std::size_t{begin - position} * width * copies, rows->data(),
        begin - image.offset, end - begin, grid.width, width, copies);
    if (const hipError_t status = hipGetLastError(); status != hipSuccess)
      throw std::runtime_error(std::string("placing the picture rows: ") +
                               hipGetErrorString(status));
    // The rows may be gone before this stream runs.
    if (hipStreamSynchronize(stream) != hipSuccess) {
      (void)hipGetLastError();  // reported here, not to the next request too
      throw std::runtime_error("placing the picture rows failed");
    }
  }
}

}  // namespace superroc::models::nemochonk::vision
