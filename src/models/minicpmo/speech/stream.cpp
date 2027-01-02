#include "src/models/minicpmo/speech/arithmetic.hpp"
#include "src/models/minicpmo/speech/token2wav.hpp"

namespace superroc::models::minicpmo::speech {

std::vector<Piece> CodeStream::Push(std::span<const Id> codes, bool last) {
  if (closed_)
    throw std::runtime_error("This speech stream has already been flushed.");
  detail::CheckCodes(codes);
  buffer_.insert(buffer_.end(), codes.begin(), codes.end());
  std::vector<Piece> pieces;
  if (last) {
    if (!buffer_.empty())
      pieces.push_back({std::move(buffer_), true});
    closed_ = true;
    return pieces;
  }
  const auto advance = advance_;
  constexpr std::size_t lookahead = 3;
  std::size_t offset = 0;
  while (buffer_.size() - offset >= lookahead &&
         buffer_.size() - offset - lookahead >= advance) {
    auto first = buffer_.begin() + offset;
    pieces.push_back({{first, first + advance + lookahead}, false});
    offset += advance;
  }
  buffer_.erase(buffer_.begin(), buffer_.begin() + offset);
  return pieces;
}

DuplexTurn::DuplexTurn(unsigned lookahead)
    : buffer_(3, 4218), lookahead_(lookahead) {
  if (lookahead >= 10)
    throw std::runtime_error(
        "Duplex lookahead must be below the first flush size.");
}

std::vector<Piece> DuplexTurn::Split(std::span<const Id> codes, bool final,
                                     bool force,
                                     std::span<const Id> terminators) {
  if (closed_)
    throw std::runtime_error("This duplex turn has already ended.");
  detail::CheckCodes(codes);
  buffer_.insert(buffer_.end(), codes.begin(), codes.end());
  const bool early =
      force ||
      std::find_first_of(codes.begin(), codes.end(), terminators.begin(),
                         terminators.end()) != codes.end();
  const std::size_t full = 25 + lookahead_;
  std::size_t start = 0;
  std::vector<Piece> pieces;
  while (buffer_.size() - start >= (early ? 10 : full)) {
    auto n = std::min(full, buffer_.size() - start);
    auto first = buffer_.begin() + start;
    pieces.push_back({{first, first + n}, false});
    start += n - lookahead_;
    flushed_ = true;
  }
  buffer_.erase(buffer_.begin(), buffer_.begin() + start);
  if (final) {
    if (!flushed_ && buffer_.size() < 8)
      buffer_.resize(8, 4218);
    pieces.push_back({std::move(buffer_), true});
    closed_ = true;
  }
  return pieces;
}

std::vector<float> DuplexTurn::Pcm(std::span<const std::uint8_t> bytes,
                                   bool final) {
  if (bytes.size() % 2)
    throw std::runtime_error("Incomplete duplex PCM16 sample.");
  if (bytes.empty())
    return {};
  auto samples = bytes.size() / 2;
  std::vector<float> out(final ? samples
                               : std::max<std::size_t>(samples, 24000));
  for (std::size_t i = 0; i < samples; ++i) {
    int value = bytes[i * 2] | (int(bytes[i * 2 + 1]) << 8);
    if (value >= 32768)
      value -= 2 * 32768;
    out[out.size() - samples + i] = value / 32768.F;
  }
  return out;
}

std::vector<float> DuplexTurn::Push(std::span<const Id> codes, bool final,
                                    const Renderer& render, bool force,
                                    std::span<const Id> terminators) {
  if (!render)
    throw std::runtime_error(
        "Duplex PCM requires a Token2wav stream renderer.");
  std::vector<std::uint8_t> bytes;
  for (auto& piece : Split(codes, final, force, terminators)) {
    auto chunk = render(piece, prefix_);
    bytes.insert(bytes.end(), chunk.begin(), chunk.end());
  }
  return Pcm(bytes, final);
}

}  // namespace superroc::models::minicpmo::speech
