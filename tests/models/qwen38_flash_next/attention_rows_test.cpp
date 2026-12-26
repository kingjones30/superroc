// Sparse prompt attention that keeps each row in one wave, against the older
// kernel on the same caches and selections: every output must be the same bits.
//
// Without arguments it checks shapes that cut the block sizes. With arguments
// it times both:
//   attention_rows_test ROWS,... START,... REPS
// The two take turns, and each line gives the median and the fastest call.
//
// SUPERROC_TEST_SOAK=ROUNDS adds a soak to the check: every round runs the row
// kernel 32 times, eight launches of one shape behind each other, and compares
// every output with one of the older kernel. A round takes about a third of a
// second.
#include "src/models/qwen38_flash_next/kernels/rocm/attention_rows.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace q = superroc::models::qwen38_flash_next::rocm;

constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kSelected = 512;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

std::vector<float> Floats(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> host(count);
  for (auto& v : host)
    v = scale * (static_cast<float>(Next(&seed) >> 8) / 8388608.0F - 1.0F);
  return host;
}

// FP16 values of both signs with magnitudes from 1/64 to below 1.
std::vector<__half> Halves(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint16_t> bits(count);
  for (auto& b : bits) {
    const std::uint32_t x = Next(&seed);
    const std::uint32_t exponent = 9U + (x & 3U) + ((x >> 2) & 2U);
    b = static_cast<std::uint16_t>((x & 0x8000U) | exponent << 10U |
                                   ((x >> 4) & 0x3ffU));
  }
  std::vector<__half> host(count);
  std::memcpy(host.data(), bits.data(), count * sizeof(__half));
  return host;
}

// Selections of complete blocks: 16 queries share a base, each query changes a
// fifth of it. Every seventh query selects nothing when `gaps` is set.
std::vector<std::uint32_t> Mask(std::uint32_t start, std::uint32_t rows,
                                std::uint32_t words, std::uint32_t selected,
                                bool gaps) {
  std::vector<std::uint32_t> mask(std::size_t{rows} * words);
  std::vector<std::uint32_t> base;
  std::uint32_t s = 0xDEADBEEFU;
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::uint32_t complete = (start + t + 1) / kRatio;
    if (complete == 0)
      continue;
    if (t % 16 == 0) {
      base.clear();
      for (std::uint32_t j = 0; j < selected; ++j)
        base.push_back(Next(&s) % complete);
    }
    if (gaps && t % 7 == 3)
      continue;
    std::uint32_t* row = mask.data() + std::size_t{t} * words;
    for (std::uint32_t b : base) {
      if (Next(&s) % 5 == 0)
        b = Next(&s) % complete;
      row[b / 32] |= 1U << (b % 32);
    }
  }
  return mask;
}

struct Planes {
  std::uint32_t heads;
  std::size_t width;
  float *q, *gate, *out;
  __half *k, *v;
  std::size_t out_count;

  // The caches hold values past the last position too: they must not matter.
  Planes(std::uint32_t heads_, std::uint32_t context, std::uint32_t batch)
      : heads(heads_), width(std::size_t{heads_} * kDim) {
    const std::size_t cache = std::size_t{context + 64} * kKvHeads * kDim;
    out_count = std::size_t{batch} * width;
    q = Upload(Floats(out_count, 0x1234567U, 8.0F));
    gate = Upload(Floats(out_count, 0x7654321U, 3.0F));
    out = Upload(std::vector<float>(out_count));
    k = Upload(Halves(cache, 0x2468aceU));
    v = Upload(Halves(cache, 0x13579bdU));
  }
  ~Planes() {
    for (void* p : {static_cast<void*>(q), static_cast<void*>(gate),
                    static_cast<void*>(out), static_cast<void*>(k),
                    static_cast<void*>(v)})
      (void)hipFree(p);
  }

  void Run(const std::uint32_t* mask, std::uint32_t words, std::uint32_t rows,
           std::uint32_t start, bool last, bool row_kernel) const {
    if (row_kernel) {
      if (!q::SparseRowsAttentionFits(heads, kKvHeads, kSelected))
        throw std::runtime_error("the row kernel refused the geometry");
      q::LaunchSparseRowsAttention(q, gate, k, v, mask, words, out, rows, start,
                                   last ? (rows - 1) / 4 : 0, nullptr);
      CheckHip(hipGetLastError(), "launch");
      return;
    }
    if (!q::WmmaCausalAttention(q, gate, k, v, mask, words, out, rows, start,
                                heads, kKvHeads, kDim, kRatio, nullptr, last,
                                kSelected))
      throw std::runtime_error("attention refused the geometry");
  }
  void Poison() const {
    CheckHip(hipMemsetD32(out, 0x7fc00000, out_count), "hipMemsetD32");
  }
  std::vector<float> Read() const {
    std::vector<float> host(out_count);
    CheckHip(hipMemcpy(host.data(), out, out_count * sizeof(float),
                       hipMemcpyDeviceToHost),
             "hipMemcpy");
    return host;
  }
};

// Values that differ in any bit; says where the first one is.
std::size_t Differ(const std::vector<float>& want,
                   const std::vector<float>& got, std::size_t width,
                   const char* what) {
  std::size_t count = 0, first = 0;
  float worst = 0.0F;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (std::memcmp(&want[i], &got[i], sizeof(float)) == 0)
      continue;
    if (count++ == 0)
      first = i;
    worst = std::max(worst, OrInf(std::abs(want[i] - got[i])));
  }
  if (count != 0)
    std::printf(
        "  %s: %zu of %zu differ, first row %zu head %zu dim %zu: %g for %g, "
        "worst %g\n",
        what, count, want.size(), first / width, first % width / kDim,
        first % kDim, got[first], want[first], worst);
  return count;
}

int Check() {
  int cases = 0, failed = 0;
  constexpr std::uint32_t heads = kHeads;
  constexpr std::uint32_t kBatch = 256;
  const Planes planes(heads, 40000 + kBatch, kBatch);
  for (const std::uint32_t start : {1U, 14U, 2048U, 4099U, 40000U}) {
    for (const std::uint32_t rows : {1U, 3U, 4U, 5U, 17U, 64U, 130U, 256U}) {
      for (const std::uint32_t selected : {kSelected, 9U}) {
        for (const bool last : {false, true}) {
          const std::uint32_t words =
              ((start + rows + kRatio - 1) / kRatio + 31) / 32 + 3;
          std::uint32_t* mask =
              Upload(Mask(start, rows, words, selected, selected == 9U));
          planes.Poison();
          planes.Run(mask, words, rows, start, last, false);
          const auto want = planes.Read();
          planes.Poison();
          planes.Run(mask, words, rows, start, last, true);
          const auto got = planes.Read();
          CheckHip(hipFree(mask), "hipFree");
          char what[96];
          std::snprintf(what, sizeof(what), "%u heads start %u rows %u%s",
                        heads, start, rows, last ? " last" : "");
          failed += Differ(want, got, planes.width, what) != 0;
          failed += std::isnan(got[(rows - 1) * planes.width]);
          ++cases;
        }
      }
    }
  }
  std::printf("%d cases, %d failed\n", cases, failed);
  return failed == 0 ? 0 : 1;
}

int Soak(int rounds) {
  constexpr int kLaunches = 8;  // behind each other, each to its own output
  constexpr std::uint32_t kBatch = 4096, kContext = 40000 + kBatch;
  Planes planes(kHeads, kContext, kBatch);
  struct Shape {
    std::uint32_t start, rows, words;
    std::uint32_t* mask;
    std::vector<float> want;
  };
  std::vector<Shape> shapes;
  for (const std::uint32_t start : {4099U, 40000U}) {
    for (const std::uint32_t rows : {256U, kBatch}) {
      Shape s{start, rows, ((start + rows + kRatio - 1) / kRatio + 31) / 32,
              nullptr, std::vector<float>(rows * planes.width)};
      s.mask = Upload(Mask(start, rows, s.words, kSelected, false));
      planes.Run(s.mask, s.words, rows, start, false, false);
      CheckHip(hipMemcpy(s.want.data(), planes.out,
                         s.want.size() * sizeof(float), hipMemcpyDeviceToHost),
               "hipMemcpy");
      shapes.push_back(std::move(s));
    }
  }
  float* const own = planes.out;
  float* outs = nullptr;
  float* host = nullptr;
  CheckHip(hipMalloc(&outs, kLaunches * planes.out_count * sizeof(float)),
           "hipMalloc");
  CheckHip(hipHostMalloc(&host, planes.out_count * sizeof(float), 0),
           "hipHostMalloc");
  const auto begin = std::chrono::steady_clock::now();
  const auto seconds = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         begin)
        .count();
  };
  int failed = 0, launches = 0, round = 0;
  double next_line = 60.0;
  // Ten wrong outputs say enough.
  for (; round < rounds && failed < 10; ++round) {
    for (const Shape& s : shapes) {
      CheckHip(hipMemsetD32(outs, 0x7fc00000, kLaunches * planes.out_count),
               "hipMemsetD32");
      for (int n = 0; n < kLaunches; ++n) {
        planes.out = outs + n * planes.out_count;
        planes.Run(s.mask, s.words, s.rows, s.start, false, true);
      }
      for (int n = 0; n < kLaunches; ++n, ++launches) {
        CheckHip(
            hipMemcpy(host, outs + n * planes.out_count,
                      s.want.size() * sizeof(float), hipMemcpyDeviceToHost),
            "hipMemcpy");
        if (std::memcmp(host, s.want.data(), s.want.size() * sizeof(float)) ==
            0)
          continue;
        char what[96];
        std::snprintf(what, sizeof(what), "soak round %d launch %d start %u",
                      round, n, s.start);
        Differ(s.want, {host, host + s.want.size()}, planes.width, what);
        ++failed;
      }
    }
    if (seconds() > next_line) {
      std::printf("soak: %d of %d rounds, %d launches, %d wrong, %.0f s\n",
                  round + 1, rounds, launches, failed, seconds());
      std::fflush(stdout);
      next_line += 60.0;
    }
  }
  std::printf("soak done: %d rounds, %d launches, %d wrong, %.0f s\n", round,
              launches, failed, seconds());
  planes.out = own;
  for (const Shape& s : shapes)
    (void)hipFree(s.mask);
  (void)hipFree(outs);
  (void)hipHostFree(host);
  return failed == 0 ? 0 : 1;
}

std::vector<int> List(const char* text) {
  std::vector<int> values;
  for (const char* p = text; *p != '\0';) {
    char* end = nullptr;
    values.push_back(static_cast<int>(std::strtol(p, &end, 10)));
    p = *end == ',' ? end + 1 : end;
    if (end == p && *p != '\0')
      throw std::runtime_error(std::string("not a list: ") + text);
  }
  return values;
}

int Time(char** argv) {
  constexpr std::uint32_t heads = kHeads;
  const auto batches = List(argv[1]);
  const auto starts = List(argv[2]);
  const int reps = std::atoi(argv[3]);
  const auto max_rows = static_cast<std::uint32_t>(
      *std::max_element(batches.begin(), batches.end()));
  const auto max_start = static_cast<std::uint32_t>(
      *std::max_element(starts.begin(), starts.end()));
  const Planes planes(heads, max_start + max_rows, max_rows);
  hipEvent_t begin, end;
  CheckHip(hipEventCreate(&begin), "hipEventCreate");
  CheckHip(hipEventCreate(&end), "hipEventCreate");
  int differ = 0;
  for (const int start_ : starts) {
    for (const int rows_ : batches) {
      const auto start = static_cast<std::uint32_t>(start_);
      const auto rows = static_cast<std::uint32_t>(rows_);
      const std::uint32_t words =
          ((start + rows + kRatio - 1) / kRatio + 31) / 32;
      std::uint32_t* mask = Upload(Mask(start, rows, words, kSelected, false));
      std::vector<float> ms[2], want;
      for (int rep = -1; rep < reps; ++rep) {
        for (const bool row_kernel : {false, true}) {
          CheckHip(hipEventRecord(begin, nullptr), "hipEventRecord");
          planes.Run(mask, words, rows, start, false, row_kernel);
          CheckHip(hipEventRecord(end, nullptr), "hipEventRecord");
          CheckHip(hipEventSynchronize(end), "hipEventSynchronize");
          float t = 0.0F;
          CheckHip(hipEventElapsedTime(&t, begin, end), "hipEventElapsedTime");
          if (rep >= 0) {
            ms[row_kernel].push_back(t);
          } else if (!row_kernel) {
            want = planes.Read();
          } else {
            differ +=
                Differ(want, planes.Read(), planes.width, "row kernel") != 0;
          }
        }
      }
      CheckHip(hipFree(mask), "hipFree");
      for (int k = 0; k < 2; ++k)
        std::sort(ms[k].begin(), ms[k].end());
      std::printf(
          "%u heads start %6u rows %5u: old %8.3f ms (fastest %8.3f), new "
          "%8.3f "
          "ms (fastest %8.3f), %.2fx %s\n",
          heads, start, rows, ms[0][reps / 2], ms[0][0], ms[1][reps / 2],
          ms[1][0], ms[0][reps / 2] / ms[1][reps / 2],
          differ == 0 ? "same bits" : "DIFFERS");
    }
  }
  return differ == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc == 1) {
    const char* soak = std::getenv("SUPERROC_TEST_SOAK");
    const int rounds = soak != nullptr ? std::atoi(soak) : 0;
    const int failed = Check();
    return failed != 0 || rounds <= 0 ? failed : Soak(rounds);
  }
  if (argc != 4 || std::atoi(argv[3]) < 1)
    throw std::runtime_error("ROWS,... START,... REPS expected");
  return Time(argv);
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
