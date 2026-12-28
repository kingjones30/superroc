#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace superroc::cli {

using RowSink = std::function<bool(std::span<const float> logits)>;

class RowSource {
public:
  virtual ~RowSource() = default;
  virtual std::size_t vocab() const = 0;
  virtual bool Run(std::span<const std::int32_t> ids, bool reply_path,
                   const RowSink&, std::string* error) = 0;
};

std::unique_ptr<RowSource> OpenRowSource(const std::string& model,
                                         const std::string& arch,
                                         std::uint32_t context,
                                         std::string* error);

}  // namespace superroc::cli
