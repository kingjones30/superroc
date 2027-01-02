#ifndef SUPERROC_MODELS_HY4_FLASH_ENGRAM_TABLE_HPP_
#define SUPERROC_MODELS_HY4_FLASH_ENGRAM_TABLE_HPP_

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::hy4_flash {

// Rows of one token in the Engram table: 16 rows per layer over the four
// layers of ple.layers (blocks 1, 11, 21, 31), 64 rows in all.
inline constexpr std::size_t kEngramRowsPerToken = 64;
// Width of one table row.
inline constexpr std::size_t kEngramRowDim = 96;
// Rows the table keeps decoded: the 65,536 rows read last.
inline constexpr std::size_t kEngramCacheRows = 65536;
// Reader threads for one large gather; small gathers stay on the caller.
// A gather of fewer than 2,048 unique rows keeps its present path.
inline constexpr std::size_t kEngramMaxThreads = 64;
// Unique rows below this count stay on the caller; at or above, the pool
// serves the gather so no thread starts per call.
inline constexpr std::size_t kEngramPoolThreshold = 2048;

// The table's E4M3 storage type (GGML number 43): one byte an element,
// sign, 4 exponent bits with bias 7, 3 fraction bits. Exponent 0 is
// subnormal; 0x7f and 0xff are not a number and decode as 0.
inline constexpr core::GgmlType kEngramE4M3 = static_cast<core::GgmlType>(43);

// Decodes one E4M3 byte to float (0x7f/0xff decode as 0).
[[nodiscard]] float DecodeE4M3(std::uint8_t byte) noexcept;

// Reads the Engram table (per_layer_token_embd) from the GGUF file with
// positional reads. Rows are decoded to F32; the table is never mapped.
class EngramTable {
public:
  // One asynchronous gather. The caller keeps `rows` and `out` alive until
  // Wait returns; Wait must be called before the buffers are reused. A
  // failed read makes Wait return false.
  struct Ticket {
    Ticket() = default;
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    std::mutex mu;
    std::condition_variable cv;
    std::size_t pending = 0;
    bool ok = true;
    bool done = true;
    std::vector<std::uint32_t> order;
    std::vector<std::size_t> unique;
    const std::uint32_t* rows = nullptr;
    float* out = nullptr;
  };

  ~EngramTable();
  EngramTable(const EngramTable&) = delete;
  EngramTable& operator=(const EngramTable&) = delete;

  // Opens the table at `file_offset` of the file behind `fd` (dup'ed:
  // the caller keeps its own descriptor). `rows` is the table length,
  // `row_dim` is 96, `type` one of the five file types. Fails closed on a
  // bad geometry or an unsupported type.
  [[nodiscard]] static std::unique_ptr<EngramTable> Open(
      int file_descriptor, std::uint64_t file_offset, std::uint64_t rows,
      std::uint32_t row_dim, core::GgmlType type,
      std::string* error_msg = nullptr);

  // The 64 table rows of one token by the contract's formula (uint64
  // products over the mapped ids c0, c1, c2 and the file's multipliers,
  // offsets and sizes). `multipliers` holds ple.layer_multipliers (12),
  // `offsets` ple.head_offsets (64) and `sizes` ple.head_vocab_sizes (64).
  static void RowsOf(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2,
                     std::span<const std::uint64_t> multipliers,
                     std::span<const std::uint64_t> offsets,
                     std::span<const std::uint64_t> sizes,
                     std::span<std::uint32_t, kEngramRowsPerToken> out);

  // Gathers `rows.size()` rows into `out` ([rows][row_dim] floats).
  // Duplicate ids are read once. Returns false on a failed read.
  [[nodiscard]] bool Read(std::span<const std::uint32_t> rows,
                          std::span<float> out);

  // Starts the same gather without holding the caller: the pool threads
  // serve gathers of at least kEngramPoolThreshold unique rows, while
  // smaller gathers run on the caller as Read does. Returns false when the
  // request itself is bad; a read that fails on the device makes Wait
  // return false instead.
  bool ReadAsync(std::span<const std::uint32_t> rows, std::span<float> out,
                 Ticket* ticket);
  // Waits for the gather started by ReadAsync and reports its result.
  [[nodiscard]] bool Wait(Ticket* ticket);

  // Test hook: when set, the first pool shard of the next large gather
  // skips its share so Wait must fail. Production leaves it off.
  void SetTestSkipOne(bool skip) noexcept {
    test_skip_one_.store(skip, std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint32_t RowDim() const noexcept { return row_dim_; }
  [[nodiscard]] std::uint64_t Rows() const noexcept { return rows_; }
  [[nodiscard]] std::size_t RowBytes() const noexcept { return row_bytes_; }
  [[nodiscard]] core::GgmlType Type() const noexcept { return type_; }

private:
  EngramTable() = default;

  void DecodeRow(const std::uint8_t* src, float* dst) const;
  bool ReadCached(std::uint32_t row, float* dst);
  bool ReadUncached(std::uint32_t row, float* dst,
                    std::vector<std::uint8_t>& scratch);
  void FillCache(std::uint32_t row, const float* decoded);
  // Reads the unique row `u` of a sorted request and writes all its copies.
  bool GatherOne(const std::uint32_t* rows, float* out,
                 std::span<const std::uint32_t> order,
                 std::span<const std::size_t> unique, std::size_t u,
                 std::vector<float>& decoded,
                 std::vector<std::uint8_t>& scratch);
  void EnsurePool();
  void WorkerLoop();
  bool CheckArgs(std::span<const std::uint32_t> rows,
                 std::span<float> out) const;

  int fd_{-1};
  std::uint64_t base_offset_{0};
  std::uint64_t rows_{0};
  std::uint32_t row_dim_{0};
  std::size_t row_bytes_{0};
  core::GgmlType type_{core::GgmlType::kF32};

  // Direct-mapped cache of the last rows read: one decoded row a slot.
  // Guarded by cache_mu_ so overlapping gathers share it safely.
  mutable std::mutex cache_mu_;
  std::vector<std::uint32_t> cache_ids_;
  std::vector<std::uint8_t> cache_valid_;
  std::vector<float> cache_rows_;

  // Pool of kEngramMaxThreads workers behind a job queue, started at the
  // first large gather and joined in the destructor.
  mutable std::mutex pool_mu_;
  mutable std::condition_variable pool_cv_;
  std::queue<std::function<void()>> jobs_;
  std::vector<std::thread> workers_;
  bool pool_started_ = false;
  bool pool_stop_ = false;
  std::atomic<bool> test_skip_one_{false};
};

}  // namespace superroc::models::hy4_flash

#endif  // SUPERROC_MODELS_HY4_FLASH_ENGRAM_TABLE_HPP_
