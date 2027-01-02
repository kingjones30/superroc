#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "src/models/glimmer/vision/device_input.hpp"

namespace superroc::models::glimmer::vision {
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

void DeviceInput::Configure(std::shared_ptr<const Prompt> prompt,
                            std::shared_ptr<Encoder> encoder) {
  if (prompt && !prompt->images.empty() && !encoder) {
    throw std::invalid_argument("image input has no vision encoder");
  }
  if (prompt_ != prompt || encoder_ != encoder)
    embeddings_.clear();
  prompt_ = std::move(prompt);
  encoder_ = std::move(encoder);
  if (prompt_)
    embeddings_.resize(prompt_->images.size());
}

bool DeviceInput::Overlaps(std::uint32_t position,
                           std::uint32_t count) const {
  if (prompt_ == nullptr || count == 0)
    return false;
  for (const auto& image : prompt_->images) {
    const auto end = image.offset + image.prepared->output_tokens();
    if (position < end && position + count > image.offset)
      return true;
  }
  return false;
}

void DeviceInput::Inject(float* hidden, std::uint32_t position,
                         std::uint32_t count, std::uint32_t width,
                         std::uint32_t hc, hipStream_t stream) {
  if (prompt_ == nullptr)
    return;
  for (std::size_t index = 0; index < prompt_->images.size(); ++index) {
    const auto& image = prompt_->images[index];
    const auto* prepared = image.prepared.get();
    if (prepared == nullptr)
      throw std::logic_error("glimmer image has no prepared inputs");
    const auto image_end = image.offset + prepared->output_tokens();
    const auto begin = std::max(position, image.offset);
    const auto end = std::min(position + count, image_end);
    if (begin >= end)
      continue;
    if (!embeddings_[index]) {
      const auto started = std::chrono::steady_clock::now();
      const std::vector<float> positions =
          encoder_->PositionEmbeddings(prepared->grid_w, prepared->grid_h);
      // The mask of a photo is a gigabyte: only the old way needs it.
      const std::vector<float> mask =
          UseFusedVision() ? std::vector<float>{} : WindowMask(*prepared);
      EncodeInputs inputs;
      inputs.pixels = prepared->pixels;
      inputs.width = prepared->width;
      inputs.height = prepared->height;
      inputs.sp_perm = prepared->sp_perm;
      inputs.inv_perm = prepared->inv_perm;
      inputs.ds_perm = prepared->ds_perm;
      inputs.pos_w = prepared->pos_w;
      inputs.pos_h = prepared->pos_h;
      inputs.sp_mask = mask;
      inputs.windows = prepared->windows;
      inputs.pos_embd = positions;
      inputs.preprocess_ms = prepared->preprocess_ms;
      embeddings_[index] =
          encoder_->Encode(inputs, {}, is_cancelled_);
      const double encode_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started)
              .count();
      std::fprintf(stderr,
                   "[glimmer-vision] encode_ms=%.3f grid=%ux%u tokens=%u "
                   "merged=%u\n",
                   encode_ms, prepared->grid_w, prepared->grid_h,
                   prepared->tokens(), prepared->output_tokens());
      std::fflush(stderr);
    }
    const auto& embedding = *embeddings_[index];
    if (embedding.width() != width ||
        embedding.rows() != prepared->output_tokens()) {
      throw std::logic_error("vision embedding does not match language input");
    }
    const auto rows = end - begin;
    InjectRows<<<(rows * width * hc + 255) / 256, 256, 0, stream>>>(
        hidden + std::size_t{begin - position} * width * hc,
        embedding.data() +
            std::size_t{begin - image.offset} * width,
        rows, width, hc);
    Check(hipGetLastError());
  }
}

std::size_t DeviceInput::Bytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& embedding : embeddings_) {
    if (embedding)
      bytes +=
          std::size_t{embedding->rows()} * embedding->width() * sizeof(float);
  }
  return bytes;
}

}  // namespace superroc::models::glimmer::vision
