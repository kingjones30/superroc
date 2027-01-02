#include "src/models/hy4_flash/engram_table.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::hy4_flash {
namespace {

float Bf16ToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float out = 0.0F;
  std::memcpy(&out, &wide, sizeof(out));
  return out;
}

// `order` sorts the requests by row; `unique` holds the places in `order`
// where a new row begins, so the copies of one row stand side by side.
void BuildOrderUnique(std::span<const std::uint32_t> rows,
                      std::vector<std::uint32_t>& order,
                      std::vector<std::size_t>& unique) {
  order.resize(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    order[i] = static_cast<std::uint32_t>(i);
  }
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return rows[a] < rows[b];
  });
  unique.clear();
  unique.reserve(rows.size());
  for (std::size_t p = 0; p < order.size(); ++p) {
    if (p == 0 || rows[order[p]] != rows[order[p - 1]]) {
      unique.push_back(p);
    }
  }
}

}  // namespace

float DecodeE4M3(std::uint8_t byte) noexcept {
  if (byte == 0x7f || byte == 0xff) {
    return 0.0F;
  }
  const std::uint32_t sign = (byte >> 7) & 1U;
  const std::uint32_t exp = (byte >> 3) & 0xFU;
  const std::uint32_t frac = byte & 7U;
  float magnitude = 0.0F;
  if (exp == 0) {
    // Subnormal: 2^-6 times the fraction over 8.
    magnitude = static_cast<float>(frac) * (1.0F / 8.0F) * (1.0F / 64.0F);
  } else {
    // Normal: 2^(exp - 7) times 1 plus the fraction over 8.
    magnitude = std::ldexp(1.0F + static_cast<float>(frac) * (1.0F / 8.0F),
                           static_cast<int>(exp) - 7);
  }
  return sign != 0 ? -magnitude : magnitude;
}

void EngramTable::RowsOf(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2,
                         std::span<const std::uint64_t> multipliers,
                         std::span<const std::uint64_t> offsets,
                         std::span<const std::uint64_t> sizes,
                         std::span<std::uint32_t, kEngramRowsPerToken> out) {
  for (std::size_t k = 0; k < 4; ++k) {
    const std::uint64_t m0 = multipliers[3 * k];
    const std::uint64_t m1 = multipliers[3 * k + 1];
    const std::uint64_t m2 = multipliers[3 * k + 2];
    // Products are uint64: overflow wraps.
    const std::uint64_t two = (static_cast<std::uint64_t>(c0) * m0) ^
                              (static_cast<std::uint64_t>(c1) * m1);
    const std::uint64_t three = two ^ (static_cast<std::uint64_t>(c2) * m2);
    for (std::size_t h = 0; h < 16; ++h) {
      const std::uint64_t mixed = h < 8 ? two : three;
      out[16 * k + h] = static_cast<std::uint32_t>(offsets[16 * k + h] +
                                                   mixed % sizes[16 * k + h]);
    }
  }
}

EngramTable::~EngramTable() {
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    pool_stop_ = true;
  }
  pool_cv_.notify_all();
  for (auto& th : workers_) {
    if (th.joinable()) {
      th.join();
    }
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

std::unique_ptr<EngramTable> EngramTable::Open(
    int file_descriptor, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::GgmlType type, std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr) {
      *error_msg = message;
    }
    return std::unique_ptr<EngramTable>{};
  };
  if (file_descriptor < 0) {
    return fail("engram table: no file behind the reader");
  }
  if (rows == 0 || row_dim == 0) {
    return fail("engram table: empty table");
  }
  const bool e4m3 = type == kEngramE4M3;
  if (!e4m3 && type != core::GgmlType::kIQ4_NL &&
      type != core::GgmlType::kQ8_0 && type != core::GgmlType::kF16 &&
      type != core::GgmlType::kBF16) {
    return fail("engram table: unsupported type " +
                std::string(core::ToString(type)));
  }
  std::size_t row_bytes = 0;
  if (e4m3) {
    row_bytes = row_dim;
  } else if (type == core::GgmlType::kF16 || type == core::GgmlType::kBF16) {
    row_bytes = static_cast<std::size_t>(row_dim) * 2;
  } else {
    row_bytes = superroc::quant::EncodedSizeBytes(
        type, static_cast<std::size_t>(row_dim));
    if (row_bytes == 0) {
      return fail("engram table: row width is not block aligned");
    }
  }
  const int duped = ::dup(file_descriptor);
  if (duped < 0) {
    return fail(std::string("engram table: cannot dup descriptor: ") +
                std::strerror(errno));
  }
  std::unique_ptr<EngramTable> table(new EngramTable());
  table->fd_ = duped;
  table->base_offset_ = file_offset;
  table->rows_ = rows;
  table->row_dim_ = row_dim;
  table->row_bytes_ = row_bytes;
  table->type_ = type;
  table->cache_ids_.assign(kEngramCacheRows,
                           std::numeric_limits<std::uint32_t>::max());
  table->cache_valid_.assign(kEngramCacheRows, 0);
  table->cache_rows_.assign(kEngramCacheRows * row_dim, 0.0F);
  return table;
}

void EngramTable::DecodeRow(const std::uint8_t* src, float* dst) const {
  if (type_ == kEngramE4M3) {
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      dst[i] = DecodeE4M3(src[i]);
    }
  } else if (type_ == core::GgmlType::kIQ4_NL) {
    superroc::quant::DequantizeIQ4_NL(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kQ8_0) {
    superroc::quant::DequantizeQ8_0(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kF16) {
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      dst[i] = superroc::quant::Fp16ToFloat(bits);
    }
  } else {
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      dst[i] = Bf16ToFloat(bits);
    }
  }
}

bool EngramTable::ReadCached(std::uint32_t row, float* dst) {
  const std::size_t slot = row % kEngramCacheRows;
  if (cache_valid_[slot] != 0 && cache_ids_[slot] == row) {
    const float* src = cache_rows_.data() + slot * row_dim_;
    std::memcpy(dst, src, static_cast<std::size_t>(row_dim_) * sizeof(float));
    return true;
  }
  return false;
}

bool EngramTable::ReadUncached(std::uint32_t row, float* dst,
                               std::vector<std::uint8_t>& scratch) {
  if (row >= rows_) {
    return false;
  }
  if (scratch.size() < row_bytes_) {
    scratch.resize(row_bytes_);
  }
  const std::uint64_t offset = base_offset_ + row * row_bytes_;
  std::size_t got = 0;
  while (got < row_bytes_) {
    const ssize_t n = ::pread(fd_, scratch.data() + got, row_bytes_ - got,
                              static_cast<off_t>(offset + got));
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return false;
    }
    got += static_cast<std::size_t>(n);
  }
  DecodeRow(scratch.data(), dst);
  return true;
}

void EngramTable::FillCache(std::uint32_t row, const float* decoded) {
  const std::size_t slot = row % kEngramCacheRows;
  float* cached = cache_rows_.data() + slot * row_dim_;
  std::memcpy(cached, decoded,
              static_cast<std::size_t>(row_dim_) * sizeof(float));
  cache_ids_[slot] = row;
  cache_valid_[slot] = 1;
}

bool EngramTable::CheckArgs(std::span<const std::uint32_t> rows,
                            std::span<float> out) const {
  if (rows.size() > out.size() / row_dim_) {
    return false;
  }
  for (const std::uint32_t row : rows) {
    if (row >= rows_) {
      return false;
    }
  }
  return true;
}

void EngramTable::EnsurePool() {
  std::lock_guard<std::mutex> lock(pool_mu_);
  if (pool_started_) {
    return;
  }
  pool_started_ = true;
  workers_.reserve(kEngramMaxThreads);
  for (std::size_t i = 0; i < kEngramMaxThreads; ++i) {
    workers_.emplace_back([this] { WorkerLoop(); });
  }
}

void EngramTable::WorkerLoop() {
  while (true) {
    std::function<void()> job;
    {
      std::unique_lock<std::mutex> lock(pool_mu_);
      pool_cv_.wait(lock, [this] { return pool_stop_ || !jobs_.empty(); });
      if (pool_stop_ && jobs_.empty()) {
        return;
      }
      job = std::move(jobs_.front());
      jobs_.pop();
    }
    job();
  }
}

bool EngramTable::GatherOne(const std::uint32_t* rows, float* out,
                            std::span<const std::uint32_t> order,
                            std::span<const std::size_t> unique, std::size_t u,
                            std::vector<float>& decoded,
                            std::vector<std::uint8_t>& scratch) {
  const std::size_t first = unique[u];
  const std::size_t end = u + 1 < unique.size() ? unique[u + 1] : order.size();
  const std::uint32_t row = rows[order[first]];
  bool cached = false;
  {
    const std::lock_guard<std::mutex> lock(cache_mu_);
    cached = ReadCached(row, decoded.data());
  }
  if (!cached) {
    if (!ReadUncached(row, decoded.data(), scratch)) {
      return false;
    }
    const std::lock_guard<std::mutex> lock(cache_mu_);
    FillCache(row, decoded.data());
  }
  for (std::size_t p = first; p < end; ++p) {
    std::memcpy(out + static_cast<std::size_t>(order[p]) * row_dim_,
                decoded.data(),
                static_cast<std::size_t>(row_dim_) * sizeof(float));
  }
  return true;
}

// One read per unique row; every copy shares it. Offsets grow with the row, so
// the sorted order reads the file in order. Small gathers stay on the caller;
// large ones ride the pool, so no thread starts here.
bool EngramTable::Read(std::span<const std::uint32_t> rows,
                       std::span<float> out) {
  Ticket ticket;
  return ReadAsync(rows, out, &ticket) && Wait(&ticket);
}

bool EngramTable::ReadAsync(std::span<const std::uint32_t> rows,
                            std::span<float> out, Ticket* ticket) {
  if (ticket == nullptr || !CheckArgs(rows, out)) {
    return false;
  }
  BuildOrderUnique(rows, ticket->order, ticket->unique);
  const std::size_t count = ticket->unique.size();
  const bool pooled = count >= kEngramPoolThreshold;
  const std::size_t shards =
      pooled ? std::min<std::size_t>(kEngramMaxThreads, count) : 0;
  {
    const std::lock_guard<std::mutex> lock(ticket->mu);
    ticket->rows = rows.data();
    ticket->out = out.data();
    ticket->pending = shards;
    ticket->ok = true;
    ticket->done = !pooled;
  }
  if (!pooled) {
    std::vector<std::uint8_t> scratch;
    std::vector<float> decoded(row_dim_);
    for (std::size_t u = 0; u < count; ++u) {
      if (!GatherOne(rows.data(), out.data(), ticket->order, ticket->unique, u,
                     decoded, scratch)) {
        ticket->ok = false;
        return false;
      }
    }
    return true;
  }
  EnsurePool();
  const bool skip_one =
      test_skip_one_.exchange(false, std::memory_order_relaxed);
  for (std::size_t s = 0; s < shards; ++s) {
    auto job = [this, ticket, s, shards, skip_one] {
      std::vector<std::uint8_t> scratch;
      std::vector<float> decoded(row_dim_);
      bool shard_ok = !(skip_one && s == 0);
      for (std::size_t u = s; shard_ok && u < ticket->unique.size();
           u += shards) {
        shard_ok = GatherOne(ticket->rows, ticket->out, ticket->order,
                             ticket->unique, u, decoded, scratch);
      }
      const std::lock_guard<std::mutex> lock(ticket->mu);
      ticket->ok = ticket->ok && shard_ok;
      if (--ticket->pending == 0) {
        ticket->done = true;
        ticket->cv.notify_all();
      }
    };
    {
      const std::lock_guard<std::mutex> lock(pool_mu_);
      jobs_.push(std::move(job));
    }
    pool_cv_.notify_one();
  }
  return true;
}

bool EngramTable::Wait(Ticket* ticket) {
  if (ticket == nullptr) {
    return false;
  }
  std::unique_lock<std::mutex> lock(ticket->mu);
  ticket->cv.wait(lock, [ticket] { return ticket->done; });
  return ticket->ok;
}

}  // namespace superroc::models::hy4_flash
