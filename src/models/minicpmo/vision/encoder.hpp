#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/models/minicpmo/vision/slices.hpp"

namespace superroc::models::minicpmo::vision {

class Encoder {
public:
  static constexpr unsigned kWidth = 2048;
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    const float* data() const noexcept { return data_; }  // device
    unsigned rows() const noexcept { return layout_.rows(); }
    unsigned width() const noexcept { return kWidth; }
    const Layout& layout() const noexcept { return layout_; }

  private:
    friend class Encoder;
    Embedding() = default;
    Layout layout_;
    float* data_ = nullptr;
  };

  // One callback per stage per tile, in layout order, with host values.
  using Observer =
      std::function<void(std::string_view, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;
  explicit Encoder(const std::filesystem::path& path, unsigned width = kWidth);
  static std::shared_ptr<Encoder> Open(
      const std::filesystem::path& target,
      const std::filesystem::path& sidecar = {}, unsigned width = kWidth);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  const std::string& identity() const;
  std::size_t ResidentBytes() const noexcept;
  void Upload();
  // Serialized by the caller. The input is the original RGB8 picture.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const core::Image& image, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::minicpmo::vision
