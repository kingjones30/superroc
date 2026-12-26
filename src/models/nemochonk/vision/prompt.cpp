#include "src/models/nemochonk/vision/prompt.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "src/core/crypto/sha256.hpp"

namespace superroc::models::nemochonk::vision {
namespace {

void Update(crypto::Sha256Hasher& hash, std::string_view text) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

void Update(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

std::uint32_t LongestEdge(const tokenization::NemoChonkImageMarker& marker) {
  return marker.image->low_detail ? kLowEdge : kFullEdge;
}

/// The grid of every picture, from the file headers.
std::vector<Grid> ReadGrids(
    std::span<const tokenization::TokenId> tokens,
    std::span<const tokenization::NemoChonkImageMarker> markers) {
  std::vector<Grid> grids;
  grids.reserve(markers.size());
  std::size_t cursor = 0;
  for (const auto& marker : markers) {
    if (marker.token_index < cursor || marker.token_index >= tokens.size() ||
        tokens[marker.token_index] != kImageToken || marker.image == nullptr)
      throw std::logic_error("image markers do not match the prompt tokens");
    if (!marker.image->bytes)
      throw std::invalid_argument("image input has no data");
    grids.push_back(PictureGrid(*marker.image->bytes, LongestEdge(marker)));
    cursor = marker.token_index + 1;
  }
  return grids;
}

std::size_t PictureTokens(std::span<const Grid> grids) {
  std::size_t tokens = 0;
  for (const Grid& grid : grids)
    tokens += grid.PromptTokens();
  return tokens;
}

}  // namespace

std::vector<tokenization::TokenId> ImageTokens(const Grid& grid) {
  std::vector<tokenization::TokenId> tokens(grid.PromptTokens(), kImageToken);
  for (std::uint32_t row = 0; row < grid.height; ++row)
    tokens[(row + 1) * std::size_t{grid.width + 1} - 1] = kImageBreakToken;
  if (!tokens.empty())
    tokens.back() = kImageEndToken;
  return tokens;
}

std::size_t CountTokens(
    std::span<const tokenization::TokenId> tokens,
    std::span<const tokenization::NemoChonkImageMarker> markers) {
  const auto grids = ReadGrids(tokens, markers);
  return tokens.size() - markers.size() + PictureTokens(grids);
}

Prompt ExpandImages(std::span<const tokenization::TokenId> tokens,
                    std::span<const tokenization::NemoChonkImageMarker> markers,
                    std::string_view projector_identity,
                    std::size_t max_context) {
  const auto grids = ReadGrids(tokens, markers);
  const std::size_t text = tokens.size() - markers.size();
  const std::size_t pictures = PictureTokens(grids);
  if (text > max_context) {
    // No picture is to blame: the advice of a text prompt.
    throw std::length_error("prompt has " + std::to_string(text) +
                            " text tokens but the context is " +
                            std::to_string(max_context) +
                            "; increase --context or shorten the conversation");
  }
  if (text + pictures > max_context) {
    throw std::length_error(
        "the images do not fit into the " + std::to_string(max_context) +
        "-token context: " + std::to_string(markers.size()) +
        (markers.size() == 1 ? " image takes " : " images take ") +
        std::to_string(pictures) + " tokens beside " + std::to_string(text) +
        " tokens of text; send fewer or smaller images, or detail \"low\"");
  }
  Prompt prompt;
  prompt.tokens.reserve(text + pictures);
  crypto::Sha256Hasher identity;
  Update(identity, kVisionIdentityVersion);
  Update(identity, projector_identity);
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < markers.size(); ++i) {
    const auto& marker = markers[i];
    prompt.tokens.insert(prompt.tokens.end(), tokens.begin() + cursor,
                         tokens.begin() + marker.token_index);
    cursor = marker.token_index + 1;
    auto picture = std::make_shared<const Picture>(
        ReadPicture(marker.image->bytes, LongestEdge(marker)));
    const auto layout = ImageTokens(picture->grid);
    const auto offset = static_cast<std::uint32_t>(prompt.tokens.size());
    prompt.tokens.insert(prompt.tokens.end(), layout.begin(), layout.end());
    Update(identity, offset);
    Update(identity, picture->grid.width);
    Update(identity, picture->grid.height);
    Update(identity, picture->key);
    prompt.images.push_back({offset, std::move(picture)});
    prompt.identities.push_back(identity.Digest());
  }
  prompt.tokens.insert(prompt.tokens.end(), tokens.begin() + cursor,
                       tokens.end());
  return prompt;
}

std::size_t PassTokens(const Prompt& prompt, std::size_t offset,
                       std::size_t tokens) {
  bool first = true;
  for (const PromptImage& image : prompt.images) {
    if (image.offset + image.image->grid.PromptTokens() <= offset)
      continue;
    if (image.offset >= offset + tokens)
      break;
    if (!first)
      return image.offset - offset;
    first = false;
  }
  return tokens;
}

}  // namespace superroc::models::nemochonk::vision
