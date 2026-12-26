// Prompt attention that keeps each row in one wave, against the older matrix
// kernel on the same packed planes: every output must be the same bits.
//
// Without arguments it checks shapes that cut the block sizes. With arguments
// it times both:
//   prompt_rows_test HEADSxKVxDIM ROWS,... START,... REPS
// The two take turns, and each line gives the median and the fastest call.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen/hip/detail/attention_prompt_rows.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

using superroc::hip::LaunchPackedWmmaAttention;
using superroc::hip::LaunchPromptRowsAttention;
using superroc::hip::LaunchPromptRowsCacheAttention;
using superroc::hip::PromptRowsArgs;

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
std::vector<std::uint16_t> Halves(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint16_t> host(count);
  for (std::size_t i = 0; i < count; i += 2) {
    const std::uint32_t r = Next(&seed);
    for (std::size_t j = 0; j < 2 && i + j < count; ++j) {
      const std::uint32_t x = r >> (16 * j);
      const std::uint32_t exponent = 9U + (x & 3U) + ((x >> 2) & 2U);
      host[i + j] = static_cast<std::uint16_t>((x & 0x8000U) | exponent << 10U |
                                               ((x >> 4) & 0x3ffU));
    }
  }
  return host;
}

struct Layout {
  std::uint32_t heads, kv_heads, dim;
};

struct Planes {
  Layout layout;
  std::uint32_t rows, max_batch;
  float *q, *gate, *out, *sinks;
  std::uint16_t *k, *v;

  Planes(Layout l, std::uint32_t context, std::uint32_t batch)
      : layout(l), rows((context + 15U) & ~15U), max_batch(batch) {
    const std::size_t width = std::size_t{l.heads} * l.dim;
    const std::size_t plane = std::size_t{rows} * l.kv_heads * l.dim;
    q = Upload(Floats(batch * width, 0x1234567U, 8.0F));
    gate = Upload(Floats(batch * width, 0x7654321U, 3.0F));
    out = Upload(std::vector<float>(batch * width));
    sinks = Upload(Floats(l.heads, 0x55555U, 4.0F));
    k = Upload(Halves(plane, 0x2468aceU));
    v = Upload(Halves(plane, 0x13579bdU));
  }
  ~Planes() {
    for (void* p : {static_cast<void*>(q), static_cast<void*>(gate),
                    static_cast<void*>(out), static_cast<void*>(sinks),
                    static_cast<void*>(k), static_cast<void*>(v)})
      (void)hipFree(p);
  }

  PromptRowsArgs Args(std::uint32_t start, std::uint32_t batch) const {
    PromptRowsArgs a;
    a.q = q;
    a.gate = layout.dim == 256 ? gate : nullptr;
    a.sinks = layout.dim == 128 && layout.kv_heads == 4 ? sinks : nullptr;
    a.k_packed = k;
    a.v_packed = v;
    a.out = out;
    a.start_pos = start;
    a.batch = batch;
    a.key_rows = rows;
    a.value_rows = rows;
    a.kv_heads = layout.kv_heads;
    a.heads = layout.heads;
    a.model_kv_heads = layout.kv_heads;
    a.head_dim = layout.dim;
    return a;
  }

  std::vector<float> Read(std::uint32_t batch) const {
    std::vector<float> host(std::size_t{batch} * layout.heads * layout.dim);
    CheckHip(hipMemcpy(host.data(), out, host.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "hipMemcpy");
    return host;
  }
};

bool Launch(const PromptRowsArgs& args, int form) {
  return form < 0 ? LaunchPackedWmmaAttention(args, nullptr)
                  : LaunchPromptRowsAttention(args, nullptr);
}

// Values that differ in any bit; says where the first one is.
std::size_t Differ(const std::vector<float>& want,
                   const std::vector<float>& got, const Layout& l,
                   const char* what) {
  std::size_t count = 0, first = 0, usable = 0;
  float worst = 0.0F;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (std::isfinite(want[i]) && want[i] != 0.0F)
      ++usable;
    if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0) {
      if (count++ == 0)
        first = i;
      worst = std::max(worst, OrInf(std::fabs(want[i] - got[i])));
    }
  }
  if (usable * 10 < want.size() * 9)
    throw std::runtime_error("the reference output is not finite and non-zero");
  if (count != 0)
    std::printf(
        "  %s: %zu of %zu values differ, first row %zu head %zu dim "
        "%zu: %.9g against %.9g, largest gap %.3g\n",
        what, count, want.size(), first / (l.heads * l.dim),
        first / l.dim % l.heads, first % l.dim, got[first], want[first], worst);
  return count;
}

std::uint64_t Hash(const std::vector<float>& host) {
  std::uint64_t h = 1469598103934665603ULL;
  for (float f : host) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    h = (h ^ bits) * 1099511628211ULL;
  }
  return h;
}

std::vector<int> List(const char* text) {
  std::vector<int> values;
  for (const char* p = text; *p != '\0';) {
    char* end = nullptr;
    values.push_back(static_cast<int>(std::strtol(p, &end, 10)));
    p = *end == ',' ? end + 1 : end;
  }
  return values;
}

int Time(int argc, char** argv) {
  Layout l{};
  if (argc < 5 ||
      std::sscanf(argv[1], "%ux%ux%u", &l.heads, &l.kv_heads, &l.dim) != 3)
    throw std::runtime_error("HEADSxKVxDIM ROWS,... START,... REPS expected");
  const auto batches = List(argv[2]), starts = List(argv[3]);
  const int reps = std::atoi(argv[4]);
  const std::vector<int> forms = {-1, 0};
  const auto batch_max = *std::max_element(batches.begin(), batches.end());
  const auto start_max = *std::max_element(starts.begin(), starts.end());
  const Planes planes(l, start_max + batch_max, batch_max);
  hipEvent_t begin = nullptr, end = nullptr;
  CheckHip(hipEventCreate(&begin), "hipEventCreate");
  CheckHip(hipEventCreate(&end), "hipEventCreate");
  int failed = 0;
  for (int start : starts) {
    for (int batch : batches) {
      const auto args = planes.Args(start, batch);
      std::vector<std::vector<float>> ms(forms.size());
      std::vector<std::uint64_t> hashes(forms.size());
      std::vector<float> want;
      std::vector<std::size_t> differ(forms.size());
      for (int rep = 0; rep <= reps; ++rep) {
        for (std::size_t n = 0; n < forms.size(); ++n) {
          // Turn the order around on every second round.
          const std::size_t f = rep % 2 == 0 ? n : forms.size() - 1 - n;
          CheckHip(hipEventRecord(begin), "hipEventRecord");
          if (!Launch(args, forms[f]))
            throw std::runtime_error("launch refused");
          CheckHip(hipEventRecord(end), "hipEventRecord");
          CheckHip(hipEventSynchronize(end), "hipEventSynchronize");
          float t = 0.0F;
          CheckHip(hipEventElapsedTime(&t, begin, end), "hipEventElapsedTime");
          if (rep != 0) {
            ms[f].push_back(t);
            continue;
          }
          const auto got = planes.Read(batch);
          hashes[f] = Hash(got);
          if (n == 0)
            want = got;
          else
            differ[f] = Differ(want, got, l, "new kernel");
          failed += differ[f] != 0;
        }
      }
      const double flop =
          4.0 * l.dim * l.heads * batch * (start + (batch + 1) / 2.0);
      for (std::size_t f = 0; f < forms.size(); ++f) {
        std::sort(ms[f].begin(), ms[f].end());
        const float mid = ms[f][ms[f].size() / 2];
        std::printf(
            "%ux%ux%u rows %5d start %6d %s: median %9.3f ms (%5.1f "
            "TFLOP/s) fastest %9.3f ms, hash %016llx %s\n",
            l.heads, l.kv_heads, l.dim, batch, start, f == 0 ? "old" : "new",
            mid, flop / mid * 1e-9, ms[f][0],
            static_cast<unsigned long long>(hashes[f]),
            f == 0           ? ""
            : differ[f] == 0 ? "same bits"
                             : "DIFFERS");
      }
      std::fflush(stdout);
    }
  }
  return failed == 0 ? 0 : 1;
}

// The form that reads the cache itself, against the older kernel on packed
// copies of the same keys and values.
int CheckCache(int* cases) {
  constexpr std::uint32_t kKv = 4, kDim = 128, kRows = 4096 + 640;
  const Layout l{32, kKv, kDim};
  const Planes planes(l, kRows, 640);
  const auto k = Halves(std::size_t{kRows} * kKv * kDim, 0x35791bdU);
  const auto v = Halves(std::size_t{kRows} * kKv * kDim, 0x1bd3579U);
  std::uint16_t* const k_cache = Upload(k);
  std::uint16_t* const v_cache = Upload(v);
  int failed = 0;
  for (const std::uint32_t start : {0U, 1U, 15U, 16U, 31U, 1000U, 4096U}) {
    for (const std::uint32_t batch :
         {1U, 15U, 17U, 32U, 33U, 63U, 64U, 65U, 100U, 640U}) {
      // Packing leaves zeros after the last key.
      std::vector<std::uint16_t> k_packed(k.size()), v_packed(v.size());
      for (std::size_t head = 0; head < kKv; ++head)
        for (std::size_t key = 0; key < start + batch; ++key)
          for (std::size_t d = 0; d < kDim; ++d) {
            const std::size_t from = (key * kKv + head) * kDim + d;
            const std::size_t plane = head * kRows * kDim;
            k_packed[plane + key * kDim + d] = k[from];
            v_packed[plane + key / 16 * 16 * kDim + d * 16 + key % 16] =
                v[from];
          }
      CheckHip(hipMemcpy(planes.k, k_packed.data(), k_packed.size() * 2,
                         hipMemcpyHostToDevice),
               "hipMemcpy");
      CheckHip(hipMemcpy(planes.v, v_packed.data(), v_packed.size() * 2,
                         hipMemcpyHostToDevice),
               "hipMemcpy");
      auto args = planes.Args(start, batch);
      args.fast_edge = true;
      args.sinks = batch % 2 == 0 ? planes.sinks : nullptr;
      if (!Launch(args, -1))
        throw std::runtime_error("launch refused");
      const auto want = planes.Read(batch);
      CheckHip(hipMemsetD32(planes.out, 0x7fc00000,
                            std::size_t{640} * l.heads * l.dim),
               "hipMemsetD32");
      if (!LaunchPromptRowsCacheAttention(planes.q, k_cache, v_cache,
                                          planes.out, args.sinks, start, batch,
                                          nullptr))
        throw std::runtime_error("launch refused");
      char what[96];
      std::snprintf(what, sizeof(what), "cache start %u rows %u", start, batch);
      const auto all = planes.Read(640);
      failed +=
          Differ(want, {all.begin(), all.begin() + want.size()}, l, what) != 0;
      ++*cases;
      if (!std::all_of(all.begin() + want.size(), all.end(),
                       [](float x) { return std::isnan(x); })) {
        std::printf("  %s: wrote past the last row\n", what);
        ++failed;
      }
    }
  }
  (void)hipFree(k_cache);
  (void)hipFree(v_cache);
  return failed;
}

int Check() {
  int failed = 0, cases = 0;
  for (const Layout l : {Layout{24, 4, 256}, Layout{16, 2, 256},
                         Layout{32, 2, 128}, Layout{32, 4, 128}}) {
    const Planes planes(l, 4096 + 640, 640);
    for (const std::uint32_t start : {0U, 1U, 15U, 16U, 1000U, 4096U}) {
      for (const std::uint32_t batch :
           {1U, 15U, 16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 100U, 640U}) {
        for (const bool fast_edge : {false, true}) {
          auto args = planes.Args(start, batch);
          args.fast_edge = fast_edge;
          if (!Launch(args, -1))
            throw std::runtime_error("launch refused");
          const auto want = planes.Read(batch);
          // The rows after the last one must stay as they are.
          CheckHip(hipMemsetD32(planes.out, 0x7fc00000,
                                std::size_t{640} * l.heads * l.dim),
                   "hipMemsetD32");
          if (!Launch(args, 0))
            throw std::runtime_error("launch refused");
          char what[96];
          std::snprintf(what, sizeof(what), "%ux%ux%u start %u rows %u%s",
                        l.heads, l.kv_heads, l.dim, start, batch,
                        fast_edge ? " fast edge" : "");
          const auto all = planes.Read(640);
          failed += Differ(want, {all.begin(), all.begin() + want.size()}, l,
                           what) != 0;
          ++cases;
          if (!std::all_of(all.begin() + want.size(), all.end(),
                           [](float x) { return std::isnan(x); })) {
            std::printf("  %s: wrote past the last row\n", what);
            ++failed;
          }
        }
      }
    }
  }
  failed += CheckCache(&cases);
  // 256-wide heads: batches that leave the last turn of blocks half empty stay
  // with the older kernel; long ones never do.
  const auto faster = superroc::hip::PromptRowsAttentionIsFaster;
  for (const std::uint32_t batch : {64U, 192U, 512U, 2048U, 4096U})
    failed += !faster(24, 4, 256, batch) ||
              !faster(16, 2, 256, batch == 192U ? 256U : batch);
  for (const std::uint32_t batch : {128U, 256U, 448U})
    failed += faster(24, 4, 256, batch);
  for (const std::uint32_t batch : {224U, 384U, 448U})
    failed += faster(16, 2, 256, batch);
  failed += !faster(32, 2, 128, 8) || !faster(32, 4, 128, 256) ||
            faster(16, 4, 256, 4096);
  std::printf("%d cases, %d failed\n", cases, failed);
  return failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) try {
  return argc > 1 ? Time(argc, argv) : Check();
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
