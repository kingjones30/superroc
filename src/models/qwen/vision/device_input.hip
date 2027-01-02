#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/models/minicpmo/media.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace superroc::models::qwen::vision {
namespace {
void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

__global__ void InjectRows(float* hidden, const float* embedding,
                           std::uint32_t rows, std::uint32_t width,
                           std::uint32_t hc) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width * hc)
    return;
  const auto row = i / (width * hc);
  hidden[i] = embedding[row * width + i % width];
}
}  // namespace

DeviceInput::~DeviceInput() {
  if (descriptor_ != nullptr)
    (void)hipFree(descriptor_);
  if (positions_ != nullptr)
    (void)hipFree(positions_);
}

void DeviceInput::Configure(std::shared_ptr<const Prompt> prompt,
                            std::shared_ptr<Encoder> encoder,
                            hipStream_t stream) {
  const bool media = prompt && !prompt->images.empty() &&
                     prompt->images.front().media;
  if (prompt && !prompt->images.empty() && !media && !encoder) {
    throw std::invalid_argument("image input has no vision encoder");
  }
  const bool reuse = prompt_ && prompt && !prompt->cache_identity.empty() &&
                     (!media || (prompt->images.front().media->cache &&
                                 !prompt_->images.empty() &&
                                 prompt_->images.front().media &&
                                 prompt_->images.front().media->cache)) &&
                     encoder_ == encoder &&
                     prompt_->cache_identity == prompt->cache_identity;
  prompt_ = std::move(prompt);
  encoder_ = std::move(encoder);
  if (!reuse) {
    embeddings_.clear();
    media_rows_.clear();
  }
  if (media)
    media_rows_.resize(prompt_->images.size());
  if (prompt_)
    embeddings_.resize(prompt_->images.size());
  RestoreLayout(prompt_ ? prompt_->rope : RopeLayout{}, stream);
}

void DeviceInput::RestoreLayout(const RopeLayout& layout, hipStream_t stream) {
  layout.Validate(std::numeric_limits<std::int32_t>::max());
  if (layout == layout_ && (descriptor_ != nullptr || layout.images.empty()))
    return;
  const auto length = layout.PrefixLength();
  if (length > capacity_) {
    Check(hipStreamSynchronize(stream));
    // The descriptor on the GPU names the positions, and an equal layout is
    // not written again: without memory for the new ones nothing may remain.
    capacity_ = 0;
    layout_ = {};
    Check(hipFree(std::exchange(descriptor_, nullptr)));
    Check(hipFree(std::exchange(positions_, nullptr)));
    Check(
        hipMalloc(&positions_, std::size_t{length} * 3 * sizeof(std::int32_t)));
    capacity_ = length;
  }
  if (descriptor_ == nullptr)
    Check(hipMalloc(&descriptor_, sizeof(DeviceRope)));
  std::vector<std::array<std::int32_t, 3>> positions(length);
  for (std::uint32_t token = 0; token < length; ++token)
    positions[token] = layout.Position(token);
  if (length != 0) {
    Check(hipMemcpyAsync(positions_, positions.data(),
                         positions.size() * sizeof(positions[0]),
                         hipMemcpyHostToDevice, stream));
  }
  const DeviceRope descriptor{positions_, length, layout.Delta()};
  Check(hipMemcpyAsync(descriptor_, &descriptor, sizeof(descriptor),
                       hipMemcpyHostToDevice, stream));
  Check(hipStreamSynchronize(stream));
  layout_ = layout;
}

void DeviceInput::Inject(float* hidden, std::uint32_t position,
                         std::uint32_t count, std::uint32_t width,
                         std::uint32_t hc, hipStream_t stream) {
  if (!prompt_)
    return;
  for (std::size_t index = 0; index < prompt_->images.size(); ++index) {
    const auto& image = prompt_->images[index];
    const auto image_end =
        image.grid.offset + image.grid.height * image.grid.width;
    const auto begin = std::max(position, image.grid.offset);
    const auto end = std::min(position + count, image_end);
    if (begin >= end)
      continue;
    const float* data = nullptr;
    if (image.media) {
      auto& rows = media_rows_.at(index);
      if (width != minicpmo::vision::Encoder::kWidth ||
          image.source + image.grid.width > image.media->rows)
        throw std::logic_error("MiniCPM-o rows do not match language input");
      if (!rows) {
        rows = image.media->encoders->Encode(*image.media, is_cancelled_);
        // All tiles of this picture share one encoder result.
        for (auto j = index + 1; j < prompt_->images.size() &&
             prompt_->images[j].media == image.media; ++j)
          media_rows_[j] = rows;
      }
      data = rows.get() + std::size_t{image.source} * width;
    } else {
      if (!embeddings_[index])
        embeddings_[index] = encoder_->Encode(*image.pixels, {}, is_cancelled_);
      const auto& embedding = *embeddings_[index];
      if (embedding.width() != width ||
          embedding.rows() != image.grid.height * image.grid.width)
        throw std::logic_error("vision embedding does not match language input");
      data = embedding.data();
    }
    const auto rows = end - begin;
    InjectRows<<<(rows * width * hc + 255) / 256, 256, 0, stream>>>(
        hidden + std::size_t{begin - position} * width * hc,
        data + std::size_t{begin - image.grid.offset} * width, rows,
        width, hc);
    Check(hipGetLastError());
  }
}
}  // namespace superroc::models::qwen::vision
