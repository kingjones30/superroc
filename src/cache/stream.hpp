#ifndef SUPERROC_CACHE_STREAM_HPP_
#define SUPERROC_CACHE_STREAM_HPP_

#include "src/cache/completion.hpp"

namespace superroc::cache {

// The cache owns streams. Adapters may reject an incompatible stream type.
// Transfers on one stream are FIFO; different streams have no implicit order.
// Synchronize settles all submitted work and reports any failure it drains.
// Device-backed implementations live outside this package (card 08).
class Stream {
public:
  Stream() = default;
  virtual ~Stream() = default;
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&&) = delete;
  Stream& operator=(Stream&&) = delete;
  [[nodiscard]] virtual TransferResult Synchronize() noexcept = 0;
  virtual void BeginGather() {}
  [[nodiscard]] virtual bool EndGather() { return true; }
};

}  // namespace superroc::cache

#endif
