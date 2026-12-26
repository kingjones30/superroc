#ifndef SUPERROC_CORE_HIP_WEIGHT_UPLOAD_HPP_
#define SUPERROC_CORE_HIP_WEIGHT_UPLOAD_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "src/core/gguf_reader.hpp"

namespace superroc::hip {

/// Bounded disk-to-device pipeline. Copy queues a tensor without waiting for
/// its upload; destinations must remain alive until Finish or destruction.
/// The mapped GGUF payloads are never touched.
class WeightUpload {
public:
  /// `keep_cached` reads through the page cache and leaves the pages there,
  /// so that the next load takes them from memory. Without it the load reads
  /// past the cache where it can and drops what it read where it cannot.
  static std::unique_ptr<WeightUpload> Create(
      std::span<const core::GgufMappedRegion> shards, std::string* error,
      bool keep_cached = false);
  ~WeightUpload();
  WeightUpload(const WeightUpload&) = delete;
  WeightUpload& operator=(const WeightUpload&) = delete;

  bool Copy(std::uint32_t shard, std::uint64_t offset, std::size_t size,
            void* device, std::string* error);
  /// Queues bytes that the host works out: a reader thread calls `fill` with
  /// room for `size` bytes and uploads them, so packed copies are made side by
  /// side and beside the reads. `fill` returns an error text, empty when it
  /// worked; what it reads must stay valid until Finish or destruction.
  using Fill = std::function<std::string(std::uint8_t* bytes)>;
  bool Build(std::size_t size, void* device, Fill fill, std::string* error);
  /// Waits for every queued copy, including on failure.
  bool Finish(std::string* error);

private:
  struct State;
  WeightUpload();
  std::unique_ptr<State> state_;
};

}  // namespace superroc::hip

#endif
