// The routed F16 expert path (LaunchQwenMoeRoutedF16) must give the same
// output, bit for bit, every time it runs on the same inputs. Two input sets
// alternate over many launches on the same scratch, as a server's prompt
// passes do, and every output is compared with that set's first output.
//
// Usage: test [launches] [mode] [tokens]
//   mode full (default): the whole routed path, as above.
//   Debug modes (diagnosing output that depends on other GPU work):
//   gated    the gated gate/up F16 GEMM alone, on one fixed set of inputs
//   plain    the plain routed F16 GEMM (down projection) alone
//   dense    one dense F16 GEMM (Q8_0 weights)
//   fp4      one FP4 GEMM (ROCmFP4 weights, F32 activations)
//   trivial  a kernel that writes f(thread id) through LDS and a barrier
//   pipeN    the routed path's steps one by one, two input sets, checking
//            counts, block map and outputs per launch; N: 0 as the engine,
//            1 sync after the map upload, 2 map from pageable memory,
//            3 maps uploaded once, 4 sync before the GEMMs, 5 sync after
//            the compaction, 6 as 0 plus a check of the compaction itself,
//            7 / 8 the compaction's kernels compiled here with / without a
//            sync between them
//   inkdown  the Inkling prompt pass's down GEMM over 128-row tiles: the
//            256-row register-weight form (SUPERROC_INK_MOE_DOWN_REG) must
//            equal the default 128-row form word for word, both repeating,
//            two input sets alternating
//   inkgate  the Inkling gate/up + SITU GEMM over a merged gate/up stack and
//            128-row tiles: the 256-row form (SUPERROC_INK_MOE_GATE256)
//            must equal the 128-row form word for word, both repeating
//   selectmark  the sparse-attention block selection marks (SelectBlocks at
//            64 rows and at 2 rows, SelectBlocksBounded at 4 rows): every
//            launch's visibility mask must equal the first, on a mask
//            poisoned before each launch; the marks are stored plainly and
//            then set with atomics by other waves. Each shape runs on random
//            queries and on zero queries (every score ties, so every mark
//            past the clear ones goes through the atomic tie path)
//   gather   the draft logits gather (GatherDraftLogits) rewrites rows of a
//            logits buffer in place, row prefix + i from row table[i]; here
//            every table entry names a row that another thread rewrites, so
//            a load that runs after a neighbour's store reads the new value.
//            Each launch runs on a restored buffer and is compared with the
//            answer computed on the host
//   order    the gated GEMM with the bucket rows in other orders, against
//            a CPU reference (`launches` = number of orders)
//   handoff / handoffsync / storeatomic  data written by one kernel and
//            read (or incremented) by the next on the same stream
//   bwhog / aluhog / cpuhog  load generators for `launches` seconds
//   (GPU memory copies / GPU arithmetic only / CPU memory copies)
// Run a check mode beside `bwhog` (or a second copy) to test the shared-GPU
// case: the compaction once read back global stores across a barrier that
// orders LDS only, and failed only under such load.
// Every check mode prints, for each launch that differs from the first, how
// many elements differ, the largest absolute, relative and last-place
// difference, and where they fall (rows, tiles, waves); it fails at the end.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemm.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/step_set.hpp"

namespace {

namespace fn_rocm = superroc::models::qwen38_flash_next::rocm;

constexpr int kUsed = 6;
constexpr int kExperts = 256;
constexpr int kHidden = 2048;
constexpr int kFf = 512;

void Expect(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error(std::string(message));
}

// A fixed pseudo-random byte stream.
struct Stream {
  std::uint64_t state;
  std::uint32_t Next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state >> 33);
  }
};

// One ROCmFP4 (type 100) tensor of `rows` rows of `k` elements: 18 bytes
// per 32 elements, 16 code bytes then two small half-scale bytes.
std::vector<std::uint8_t> Fp4Tensor(std::size_t rows, std::size_t k,
                                    std::uint64_t seed) {
  Stream random{seed};
  const std::size_t blocks = rows * (k / 32);
  std::vector<std::uint8_t> bytes(blocks * 18 + SUPERROC_FP4_TAIL_PAD);
  for (std::size_t b = 0; b < blocks; ++b) {
    for (int i = 0; i < 16; ++i)
      bytes[b * 18 + i] = static_cast<std::uint8_t>(random.Next());
    bytes[b * 18 + 16] = static_cast<std::uint8_t>(0x18 + random.Next() % 8);
    bytes[b * 18 + 17] = static_cast<std::uint8_t>(0x18 + random.Next() % 8);
  }
  return bytes;
}

// One Q8_0 tensor: per 32 elements an F16 scale then 32 signed codes.
std::vector<std::uint8_t> Q8Tensor(std::size_t rows, std::size_t k,
                                   std::uint64_t seed) {
  Stream random{seed};
  const std::size_t blocks = rows * (k / 32);
  std::vector<std::uint8_t> bytes(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(1e-3F * (1 + random.Next() % 8));
    std::memcpy(&bytes[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      bytes[b * 34 + 2 + i] = static_cast<std::uint8_t>(random.Next());
  }
  return bytes;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  HIP_CHECK(hipMalloc(&device, host.size() * sizeof(T)));
  HIP_CHECK(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                      hipMemcpyHostToDevice));
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  HIP_CHECK(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
  return host;
}

struct Inputs {
  float* x;
  int* ids;
  float* weights;
};

Inputs MakeInputs(int tokens, int used, int experts, int hidden,
                  std::uint64_t seed) {
  Stream random{seed};
  std::vector<float> x(static_cast<std::size_t>(tokens) * hidden +
                       SUPERROC_FP4_TAIL_PAD);
  for (auto& v : x)
    v = (static_cast<float>(random.Next() % 2001) - 1000.0F) * 2e-5F;
  std::vector<int> ids(static_cast<std::size_t>(tokens) * used);
  std::vector<float> weights(ids.size(), 1.0F / static_cast<float>(used));
  for (int t = 0; t < tokens; ++t) {
    // Distinct experts per token, skewed so some buckets hold many rows.
    int chosen = 0;
    while (chosen < used) {
      const int e = static_cast<int>((random.Next() % 1000) *
                                     (random.Next() % 1000) % experts);
      bool seen = false;
      for (int i = 0; i < chosen; ++i)
        seen = seen || ids[static_cast<std::size_t>(t) * used + i] == e;
      if (!seen)
        ids[static_cast<std::size_t>(t) * used + chosen++] = e;
    }
  }
  return {Upload(x), Upload(ids), Upload(weights)};
}

// Where an output element was computed: a label per element (its row tile,
// token tile and wave inside the launch), or empty when not known.
using Locate = std::string (*)(std::size_t row, std::size_t col,
                               const void* ctx);

// Difference report of one launch against the reference, for F32 or F16
// outputs stored as [rows][cols]. Returns the number of differing elements.
template<typename T>
std::size_t Report(const char* mode, int launch, const std::vector<T>& ref,
                   const std::vector<T>& got, std::size_t cols, Locate locate,
                   const void* ctx, int& printed) {
  std::size_t n_diff = 0;
  double max_abs = 0.0;
  double max_rel = 0.0;
  long long max_ulp = 0;
  int nonfinite = 0;
  std::set<std::size_t> rows;
  std::map<std::string, std::size_t> where;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (std::memcmp(&ref[i], &got[i], sizeof(T)) == 0)
      continue;
    ++n_diff;
    double a;
    double b;
    long long ulp;
    if constexpr (sizeof(T) == 2) {
      a = __half2float(ref[i]);
      b = __half2float(got[i]);
      std::int16_t ia;
      std::int16_t ib;
      std::memcpy(&ia, &ref[i], 2);
      std::memcpy(&ib, &got[i], 2);
      ulp = std::llabs(static_cast<long long>(ia) - ib);
    } else {
      a = ref[i];
      b = got[i];
      std::int32_t ia;
      std::int32_t ib;
      std::memcpy(&ia, &ref[i], 4);
      std::memcpy(&ib, &got[i], 4);
      ulp = std::llabs(static_cast<long long>(ia) - ib);
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
      ++nonfinite;
      continue;
    }
    const double d = std::fabs(a - b);
    max_abs = std::max(max_abs, d);
    const double scale = std::max(std::fabs(a), std::fabs(b));
    if (scale > 0)
      max_rel = std::max(max_rel, OrInf(d / scale));
    max_ulp = std::max(max_ulp, OrInf(ulp));
    rows.insert(i / cols);
    if (locate != nullptr)
      ++where[locate(i / cols, i % cols, ctx)];
  }
  if (n_diff == 0 || printed >= 40)
    return n_diff;
  ++printed;
  std::cout << "mismatch mode=" << mode << " launch=" << launch
            << " n_diff=" << n_diff << " of " << ref.size()
            << " rows=" << rows.size() << " of " << ref.size() / cols
            << " max_abs=" << max_abs << " max_rel=" << max_rel
            << " max_ulp=" << max_ulp << " nonfinite=" << nonfinite
            << " row_ids=";
  int listed = 0;
  for (const std::size_t row : rows) {
    if (listed++ == 8)
      break;
    std::cout << row << ",";
  }
  if (!where.empty()) {
    std::cout << " places=" << where.size() << " [";
    int shown = 0;
    for (const auto& [label, count] : where) {
      if (shown++ == 12) {
        std::cout << " ...";
        break;
      }
      std::cout << " " << label << ":" << count;
    }
    std::cout << " ]";
  }
  std::cout << "\n";
  return n_diff;
}

// Host copy of the compacted routing, to place an output row in its block.
struct Routing {
  std::vector<std::int32_t> bounds;  // experts + 1
  std::vector<std::int32_t> rows;    // compacted slot per position
  std::vector<int> expert_of;        // per slot
  std::vector<int> pos_of;           // per slot: position in its bucket
  int tok_tile = 128;                // token rows per block
  int row_tile = 64;                 // output columns per block
  int wave_cols = 8;                 // output columns per wave
};

std::string LocateRouted(std::size_t row, std::size_t col, const void* ctx) {
  const auto& r = *static_cast<const Routing*>(ctx);
  const int e = r.expert_of[row];
  const int p = r.pos_of[row];
  const int c = static_cast<int>(col);
  // e / token tile / 16-row token tile / row tile / wave
  return "e" + std::to_string(e) + "/t" + std::to_string(p / r.tok_tile) +
         "/j" + std::to_string((p % r.tok_tile) / 16) + "/r" +
         std::to_string(c / r.row_tile) + "/w" +
         std::to_string((c % r.row_tile) / r.wave_cols);
}

std::string LocateDense(std::size_t row, std::size_t col, const void*) {
  return "t" + std::to_string(row / 128) + "/r" + std::to_string(col / 64);
}

// The routed F16 path's device state for one input set, built the way
// LaunchQwenMoeRoutedF16 builds it.
struct RoutedSetup {
  std::int32_t* bounds = nullptr;
  std::int32_t* cursors = nullptr;
  std::int32_t* rows_token = nullptr;
  std::int32_t* rows_slot = nullptr;
  std::int32_t* blocks = nullptr;
  std::uint32_t* counts = nullptr;
  __half* x_half = nullptr;
  __half* up_half = nullptr;
  __half* down_half = nullptr;
  std::uint32_t down_blocks = 0;
  std::uint32_t pair_offset = 0;
  std::uint32_t pair_blocks = 0;
  Routing routing;
};

// The block map builder of qwen_moe_prefill.hip (AppendF16Blocks), copied.
std::uint32_t AppendBlocks(const std::vector<std::uint32_t>& counts,
                           std::uint32_t tile_rows, std::uint32_t row_tiles,
                           std::vector<std::int32_t>& tiles) {
  const std::uint32_t experts = static_cast<std::uint32_t>(counts.size());
  const std::size_t begin = tiles.size();
  std::uint32_t full = 0;
  std::uint32_t light = 0;
  for (std::uint32_t e = 0; e < experts; ++e) {
    full += counts[e] / tile_rows;
    light += counts[e] % tile_rows != 0 ? 1U : 0U;
  }
  std::uint32_t e_full = 0;
  std::uint32_t j_full = 0;
  std::uint32_t e_light = 0;
  std::uint32_t done_full = 0;
  std::uint32_t done_light = 0;
  for (std::uint32_t t = 0; t < full + light; ++t) {
    const bool take_full =
        done_light == light ||
        (done_full < full && static_cast<std::uint64_t>(done_full) * light <=
                                 static_cast<std::uint64_t>(done_light) * full);
    std::uint32_t tile;
    if (take_full) {
      while (e_full < experts && j_full >= counts[e_full] / tile_rows) {
        ++e_full;
        j_full = 0;
      }
      tile = e_full | ((j_full++) << 16);
      ++done_full;
    } else {
      while (e_light < experts && counts[e_light] % tile_rows == 0)
        ++e_light;
      tile = e_light | ((counts[e_light] / tile_rows) << 16);
      ++e_light;
      ++done_light;
    }
    for (std::uint32_t r = 0; r < row_tiles; ++r) {
      tiles.push_back(static_cast<std::int32_t>((tile & 0x3FFU) | (r << 10) |
                                                (tile & 0xFFFF0000U)));
    }
  }
  return static_cast<std::uint32_t>(tiles.size() - begin);
}

RoutedSetup SetUpRouted(const Inputs& in, int tokens, hipStream_t stream) {
  RoutedSetup s;
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const std::size_t compact = fn_rocm::RoutedCompactRows(slots, kExperts);
  HIP_CHECK(hipMalloc(&s.counts, kExperts * sizeof(std::uint32_t)));
  HIP_CHECK(hipMalloc(&s.bounds, (kExperts + 1) * sizeof(std::int32_t)));
  HIP_CHECK(hipMalloc(&s.cursors, kExperts * sizeof(std::int32_t)));
  HIP_CHECK(hipMalloc(&s.rows_token, compact * sizeof(std::int32_t)));
  HIP_CHECK(hipMalloc(&s.rows_slot, compact * sizeof(std::int32_t)));
  HIP_CHECK(hipMalloc(
      &s.x_half, static_cast<std::size_t>(tokens) * kHidden * sizeof(__half)));
  HIP_CHECK(hipMalloc(&s.up_half, slots * kFf * sizeof(__half)));
  HIP_CHECK(hipMalloc(&s.down_half, slots * kHidden * sizeof(__half)));
  fn_rocm::ExpertCounts(in.ids, s.counts, static_cast<std::uint32_t>(tokens),
                        kExperts, kUsed, stream);
  HIP_CHECK(hipStreamSynchronize(stream));
  const auto counts = Download(s.counts, kExperts);
  std::vector<std::int32_t> blocks;
  s.down_blocks = AppendBlocks(counts, 64, (kHidden + 127) / 128, blocks);
  s.pair_offset = static_cast<std::uint32_t>(blocks.size());
  s.pair_blocks = AppendBlocks(counts, 128, (kFf + 63) / 64, blocks);
  s.blocks = Upload(blocks);
  fn_rocm::RoutedCompact(in.ids, s.counts, s.bounds, s.cursors, s.rows_token,
                         s.rows_slot, static_cast<std::uint32_t>(tokens), kUsed,
                         kExperts, stream);
  fn_rocm::NarrowActivations(in.x, s.x_half, false,
                             static_cast<std::size_t>(tokens) * kHidden,
                             stream);
  HIP_CHECK(hipStreamSynchronize(stream));
  Routing& r = s.routing;
  r.bounds = Download(s.bounds, kExperts + 1);
  r.rows = Download(s.rows_slot, compact);
  r.expert_of.assign(slots, -1);
  r.pos_of.assign(slots, -1);
  for (int e = 0; e < kExperts; ++e) {
    for (int p = r.bounds[e]; p < r.bounds[e + 1]; ++p) {
      const int slot = r.rows[p];
      if (slot >= 0) {
        r.expert_of[slot] = e;
        r.pos_of[slot] = p - r.bounds[e];
      }
    }
  }
  return s;
}

// For each differing output row: its slot, bucket and position, the first
// values, and whether it equals the reference row of another slot.
void Detail(const std::vector<__half>& ref, const std::vector<__half>& got,
            std::size_t cols, const Routing& r) {
  const std::size_t rows = ref.size() / cols;
  int shown = 0;
  for (std::size_t row = 0; row < rows && shown < 4; ++row) {
    const auto* a = &ref[row * cols];
    const auto* b = &got[row * cols];
    if (std::memcmp(a, b, cols * sizeof(__half)) == 0)
      continue;
    ++shown;
    const int e = r.expert_of[row];
    long long same = -1;
    for (std::size_t o = 0; o < rows && same < 0; ++o) {
      if (std::memcmp(&ref[o * cols], b, cols * sizeof(__half)) == 0)
        same = static_cast<long long>(o);
    }
    std::size_t first = 0;
    while (std::memcmp(&a[first], &b[first], sizeof(__half)) == 0)
      ++first;
    std::cout << "  row slot=" << row << " token=" << row / kUsed
              << " expert=" << e << " pos=" << r.pos_of[row] << " bucket=["
              << r.bounds[e] << "," << r.bounds[e + 1]
              << ") end=" << r.bounds[kExperts] << " equals_ref_row=" << same
              << " first_col=" << first << " ref=" << __half2float(a[first])
              << "," << __half2float(a[first + 1])
              << " got=" << __half2float(b[first]) << ","
              << __half2float(b[first + 1]) << "\n";
  }
}

int RunFull(int tokens, int launches, int& printed) {
  const auto gate =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 11);
  const auto up =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 12);
  const auto down =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden, kFf, 13);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  const Inputs sets[2] = {MakeInputs(tokens, kUsed, kExperts, kHidden, 21),
                          MakeInputs(tokens, kUsed, kExperts, kHidden, 22)};
  const std::size_t y_floats = static_cast<std::size_t>(tokens) * kHidden;
  float* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_y, y_floats * sizeof(float)));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::vector<std::vector<float>> reference(2);
  std::vector<float> y(y_floats);
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    const auto& in = sets[launch % 2];
    const int rc = LaunchQwenMoeRoutedF16(
        SUPERROC_FP4_Q4_0_ROCMFP4, d_gate, d_up, d_down, in.x, in.ids,
        in.weights, tokens, kUsed, kExperts, kHidden, kFf, d_y, stream);
    Expect(rc == SUPERROC_FP4_OK, "routed F16 experts not taken");
    HIP_CHECK(hipMemcpyAsync(y.data(), d_y, y_floats * sizeof(float),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    auto& ref = reference[launch % 2];
    if (ref.empty()) {
      ref = y;
    } else if (std::memcmp(ref.data(), y.data(), y_floats * sizeof(float)) !=
               0) {
      ++mismatches;
      Report("full", launch, ref, y, kHidden, nullptr, nullptr, printed);
    }
  }
  // A hash of each set's first output, to compare builds bit for bit.
  for (int i = 0; i < 2; ++i) {
    std::uint64_t h = 1469598103934665603ULL;
    const auto* bytes =
        reinterpret_cast<const unsigned char*>(reference[i].data());
    for (std::size_t b = 0; b < reference[i].size() * sizeof(float); ++b)
      h = (h ^ bytes[b]) * 1099511628211ULL;
    std::cout << "output_hash tokens=" << tokens << " set=" << i << " "
              << std::hex << h << std::dec << "\n";
  }
  for (const auto& in : sets) {
    HIP_CHECK(hipFree(in.x));
    HIP_CHECK(hipFree(in.ids));
    HIP_CHECK(hipFree(in.weights));
  }
  HIP_CHECK(hipFree(d_y));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_up));
  HIP_CHECK(hipFree(d_down));
  HIP_CHECK(hipStreamDestroy(stream));
  return mismatches;
}

// The gated (pair) or the plain routed F16 GEMM alone, on fixed inputs.
int RunRouted(bool gated, int tokens, int launches, int& printed) {
  const auto gate =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 11);
  const auto up =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 12);
  const auto down =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden, kFf, 13);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const Inputs in = MakeInputs(tokens, kUsed, kExperts, kHidden, 21);
  RoutedSetup s = SetUpRouted(in, tokens, stream);
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const auto wt = fn_rocm::WeightType::kQ4_0_ROCMFP4;
  const char* env = std::getenv("SUPERROC_MOE_F16_SHIFT");
  const int shift = env != nullptr ? std::atoi(env) : 4;
  // The plain GEMM reads the gated GEMM's output: produce it once.
  Expect(fn_rocm::RoutedMappedGatedF16Gemm(
             d_gate, d_up, wt, s.x_half, s.blocks + s.pair_offset,
             s.pair_blocks, s.bounds, s.rows_token, s.rows_slot, s.up_half, kFf,
             kHidden, stream, 1, shift),
         "gated launch");
  HIP_CHECK(hipStreamSynchronize(stream));
  __half* out = gated ? s.up_half : s.down_half;
  const std::size_t cols = gated ? kFf : kHidden;
  const std::size_t count = slots * cols;
  if (gated)
    s.routing.tok_tile = 128, s.routing.row_tile = 64, s.routing.wave_cols = 8;
  else
    s.routing.tok_tile = 64, s.routing.row_tile = 128, s.routing.wave_cols = 16;
  // Gated launches write the input of the plain one; keep a fixed copy.
  __half* up_fixed = nullptr;
  HIP_CHECK(hipMalloc(&up_fixed, slots * kFf * sizeof(__half)));
  HIP_CHECK(hipMemcpy(up_fixed, s.up_half, slots * kFf * sizeof(__half),
                      hipMemcpyDeviceToDevice));
  const std::vector<std::uint16_t> up0 =
      Download(reinterpret_cast<const std::uint16_t*>(up_fixed), slots * kFf);
  std::vector<__half> ref;
  std::vector<__half> got(count);
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    // Poison the output so a launch that skips an element shows.
    HIP_CHECK(hipMemsetAsync(out, 0xFF, count * sizeof(__half), stream));
    if (gated) {
      Expect(fn_rocm::RoutedMappedGatedF16Gemm(
                 d_gate, d_up, wt, s.x_half, s.blocks + s.pair_offset,
                 s.pair_blocks, s.bounds, s.rows_token, s.rows_slot, out, kFf,
                 kHidden, stream, 1, shift),
             "gated launch");
    } else {
      Expect(fn_rocm::RoutedMappedF16Gemm(
                 d_down, wt, up_fixed, s.blocks, s.down_blocks, s.bounds,
                 s.rows_slot, s.rows_slot, out, kHidden, kFf, stream),
             "plain launch");
    }
    HIP_CHECK(hipMemcpyAsync(got.data(), out, count * sizeof(__half),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    if (ref.empty()) {
      ref = got;
    } else if (std::memcmp(ref.data(), got.data(), count * sizeof(__half)) !=
               0) {
      ++mismatches;
      if (Report(gated ? "gated" : "plain", launch, ref, got, cols,
                 LocateRouted, &s.routing, printed) != 0 &&
          printed <= 4)
        Detail(ref, got, cols, s.routing);
    }
  }
  // The inputs must not have changed under the launches.
  const auto& r = s.routing;
  std::cout << "inputs unchanged: bounds="
            << (Download(s.bounds, kExperts + 1) == r.bounds)
            << " rows_slot=" << (Download(s.rows_slot, r.rows.size()) == r.rows)
            << " up_fixed="
            << (Download(reinterpret_cast<const std::uint16_t*>(up_fixed),
                         slots * kFf) == up0)
            << "\n";
  return mismatches;
}

int RunDense(bool fp4, int tokens, int launches, int& printed) {
  constexpr int kM = kFf;
  constexpr int kK = kHidden;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const Inputs in = MakeInputs(tokens, kUsed, kExperts, kHidden, 21);
  const std::size_t count = static_cast<std::size_t>(tokens) * kM;
  float* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_y, count * sizeof(float)));
  std::uint8_t* d_w = nullptr;
  __half* x_half = nullptr;
  if (fp4) {
    d_w = Upload(Fp4Tensor(kM, kK, 31));
  } else {
    d_w = Upload(Q8Tensor(kM, kK, 32));
    HIP_CHECK(hipMalloc(
        &x_half, static_cast<std::size_t>(tokens) * kK * sizeof(__half)));
    fn_rocm::NarrowActivations(in.x, x_half, false,
                               static_cast<std::size_t>(tokens) * kK, stream);
  }
  std::vector<float> ref;
  std::vector<float> got(count);
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    if (fp4) {
      // The FP4 entry point runs on the null stream.
      HIP_CHECK(hipStreamSynchronize(stream));
      HIP_CHECK(hipMemset(d_y, 0xFF, count * sizeof(float)));
      Expect(superroc_fp4_gemm_fast(SUPERROC_FP4_Q4_0_ROCMFP4, d_w, in.x, d_y,
                                    kK, kM, tokens) == SUPERROC_FP4_OK,
             "fp4 launch");
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(got.data(), d_y, count * sizeof(float),
                          hipMemcpyDeviceToHost));
    } else {
      HIP_CHECK(hipMemsetAsync(d_y, 0xFF, count * sizeof(float), stream));
      Expect(fn_rocm::DenseF16Gemm(d_w, x_half, d_y, tokens, kM, kK, stream),
             "dense launch");
      HIP_CHECK(hipMemcpyAsync(got.data(), d_y, count * sizeof(float),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    if (ref.empty()) {
      ref = got;
    } else if (std::memcmp(ref.data(), got.data(), count * sizeof(float)) !=
               0) {
      ++mismatches;
      Report(fp4 ? "fp4" : "dense", launch, ref, got, kM, LocateDense, nullptr,
             printed);
    }
  }
  return mismatches;
}

// Copies of the compaction's two kernels (RoutedPadBoundsKernel,
// RoutedScatterKernel) as they were before the fix, so a launch can be split
// by a host sync. This file uses the full __syncthreads, so these copies do
// not show the fault; they are the control for variants 7 and 8.
__global__ void PadBoundsCopy(const std::uint32_t* __restrict__ counts,
                              std::int32_t* __restrict__ pad_bounds,
                              std::int32_t* __restrict__ cursors,
                              std::int32_t* __restrict__ rows_token,
                              std::int32_t* __restrict__ rows_slot,
                              std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

__global__ void ScatterCopy(const std::int32_t* __restrict__ ids,
                            const std::int32_t* __restrict__ pad_bounds,
                            std::int32_t* __restrict__ cursors,
                            std::int32_t* __restrict__ rows_token,
                            std::int32_t* __restrict__ rows_slot,
                            std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots)
    return;
  const std::int32_t e = ids[slot];
  if (e < 0)
    return;
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

// Checks one compaction against the routing ids: every slot once, in its
// expert's bucket, rows_token = slot / k, padding -1, cursors = counts.
std::string CheckCompaction(const std::vector<int>& ids,
                            const std::vector<std::uint32_t>& counts,
                            const std::vector<std::int32_t>& bounds,
                            const std::vector<std::int32_t>& cursors,
                            const std::vector<std::int32_t>& rows_token,
                            const std::vector<std::int32_t>& rows_slot) {
  std::string bad;
  std::vector<int> seen(ids.size(), 0);
  for (int e = 0; e < kExperts; ++e) {
    if (cursors[e] != static_cast<int>(counts[e]) && bad.size() < 300)
      bad += " cursor[e" + std::to_string(e) +
             "]=" + std::to_string(cursors[e]) + "/" +
             std::to_string(counts[e]);
    for (int p = bounds[e]; p < bounds[e + 1]; ++p) {
      const int i = p - bounds[e];
      const int slot = rows_slot[p];
      if (i >= static_cast<int>(counts[e])) {
        if ((slot != -1 || rows_token[p] != -1) && bad.size() < 300)
          bad += " pad[e" + std::to_string(e) + " p" + std::to_string(i) +
                 "]=" + std::to_string(slot);
        continue;
      }
      if (slot < 0 || slot >= static_cast<int>(ids.size()) || ids[slot] != e ||
          rows_token[p] != slot / kUsed) {
        if (bad.size() < 300)
          bad += " row[e" + std::to_string(e) + " p" + std::to_string(i) +
                 "]=" + std::to_string(slot);
        continue;
      }
      ++seen[slot];
    }
  }
  int missing = 0;
  int twice = 0;
  for (const int n : seen) {
    missing += n == 0 ? 1 : 0;
    twice += n > 1 ? 1 : 0;
  }
  if (missing != 0 || twice != 0)
    bad += " missing=" + std::to_string(missing) +
           " twice=" + std::to_string(twice);
  return bad;
}

// One kernel zeroes counters with plain stores; the next kernel on the
// stream increments them with atomics and keeps the values it got back.
// Every first increment must return 0.
__global__ void ZeroKernel(unsigned* counters, unsigned n) {
  for (unsigned i = blockIdx.x * 256U + threadIdx.x; i < n;
       i += gridDim.x * 256U)
    counters[i] = 0;
}

__global__ void BumpKernel(unsigned* counters, unsigned n,
                           unsigned* __restrict__ bad) {
  const unsigned i = blockIdx.x * 256U + threadIdx.x;
  if (i >= n)
    return;
  const unsigned got = atomicAdd(&counters[i], 1U);
  if (got != 0)
    atomicAdd(bad, 1U);
}

int RunStoreAtomic(int launches, int& printed) {
  // Few counters, like the compaction's per-expert cursors.
  constexpr unsigned kN = 256;
  unsigned* counters = nullptr;
  unsigned* bad = nullptr;
  HIP_CHECK(hipMalloc(&counters, kN * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&bad, sizeof(unsigned)));
  HIP_CHECK(hipMemset(counters, 0, kN * sizeof(unsigned)));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  unsigned host = 0;
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    HIP_CHECK(hipMemsetAsync(bad, 0, sizeof(unsigned), stream));
    // Leave the counters non-zero, then zero them and bump them.
    BumpKernel<<<1, kN, 0, stream>>>(counters, kN, bad);
    BumpKernel<<<1, kN, 0, stream>>>(counters, kN, bad);
    HIP_CHECK(hipMemsetAsync(bad, 0, sizeof(unsigned), stream));
    ZeroKernel<<<1, 1024, 0, stream>>>(counters, kN);
    BumpKernel<<<1, kN, 0, stream>>>(counters, kN, bad);
    HIP_CHECK(hipMemcpyAsync(&host, bad, sizeof(host), hipMemcpyDeviceToHost,
                             stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    if (host != 0) {
      ++mismatches;
      if (printed++ < 40)
        std::cout << "storeatomic launch=" << launch
                  << " stale_counters=" << host << "\n";
    }
  }
  return mismatches;
}

// The routed path's steps, as LaunchQwenMoeRoutedF16 issues them, with two
// input sets alternating, checking each step's result per launch.
// variant 0: as the engine (pinned host buffers, asynchronous copies);
// 1: synchronize after the block map upload; 2: upload the block map from
// pageable memory; 3: no per-launch map, each set's map uploaded once.
int RunPipe(int tokens, int launches, int variant, int& printed) {
  const auto gate =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 11);
  const auto up =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 12);
  const auto down =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden, kFf, 13);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const Inputs sets[2] = {MakeInputs(tokens, kUsed, kExperts, kHidden, 21),
                          MakeInputs(tokens, kUsed, kExperts, kHidden, 22)};
  // Each set's own routing and outputs, built once with full syncs.
  RoutedSetup own[2] = {SetUpRouted(sets[0], tokens, stream),
                        SetUpRouted(sets[1], tokens, stream)};
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const std::size_t compact = fn_rocm::RoutedCompactRows(slots, kExperts);
  const auto wt = fn_rocm::WeightType::kQ4_0_ROCMFP4;
  const int shift = 4;
  std::vector<std::uint32_t> want_counts[2];
  std::vector<std::int32_t> want_blocks[2];
  std::uint32_t want_down[2];
  for (int i = 0; i < 2; ++i) {
    want_counts[i] = Download(own[i].counts, kExperts);
    want_down[i] = own[i].down_blocks;
    want_blocks[i] =
        Download(own[i].blocks, static_cast<std::size_t>(own[i].down_blocks) +
                                    own[i].pair_blocks);
  }
  // The shared scratch, as the engine keeps it.
  std::uint32_t* counts = nullptr;
  std::int32_t* bounds = nullptr;
  std::int32_t* cursors = nullptr;
  std::int32_t* rows_token = nullptr;
  std::int32_t* rows_slot = nullptr;
  std::int32_t* blocks = nullptr;
  __half* x_half = nullptr;
  __half* up_half = nullptr;
  __half* down_half = nullptr;
  const std::size_t cap = 32 * ((slots + kExperts * 15) / 16 + kExperts + 1);
  HIP_CHECK(hipMalloc(&counts, kExperts * 4));
  HIP_CHECK(hipMalloc(&bounds, (kExperts + 1) * 4));
  HIP_CHECK(hipMalloc(&cursors, kExperts * 4));
  HIP_CHECK(hipMalloc(&rows_token, compact * 4));
  HIP_CHECK(hipMalloc(&rows_slot, compact * 4));
  HIP_CHECK(hipMalloc(&blocks, cap * 4));
  HIP_CHECK(hipMalloc(
      &x_half, static_cast<std::size_t>(tokens) * kHidden * sizeof(__half)));
  HIP_CHECK(hipMalloc(&up_half, slots * kFf * sizeof(__half)));
  HIP_CHECK(hipMalloc(&down_half, slots * kHidden * sizeof(__half)));
  std::uint32_t* counts_host = nullptr;
  std::int32_t* blocks_host = nullptr;
  HIP_CHECK(
      hipHostMalloc(reinterpret_cast<void**>(&counts_host), kExperts * 4));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&blocks_host), cap * 4));
  std::vector<std::int32_t> blocks_pageable(cap);
  std::int32_t* fixed_blocks[2] = {own[0].blocks, own[1].blocks};
  std::vector<__half> ref_up[2];
  std::vector<__half> ref_down[2];
  std::vector<__half> got_up(slots * kFf);
  std::vector<__half> got_down(slots * kHidden);
  int bad_counts = 0;
  int bad_compaction = 0;
  std::vector<int> host_ids[2] = {Download(sets[0].ids, slots),
                                  Download(sets[1].ids, slots)};
  int bad_map = 0;
  int bad_up = 0;
  int bad_down = 0;
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    const int set = launch % 2;
    const Inputs& in = sets[set];
    fn_rocm::ExpertCounts(in.ids, counts, static_cast<std::uint32_t>(tokens),
                          kExperts, kUsed, stream);
    HIP_CHECK(hipMemcpyAsync(counts_host, counts, kExperts * 4,
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::vector<std::uint32_t> seen(counts_host, counts_host + kExperts);
    const bool counts_ok = seen == want_counts[set];
    bad_counts += counts_ok ? 0 : 1;
    std::vector<std::int32_t> map;
    const std::uint32_t down_blocks =
        AppendBlocks(seen, 64, (kHidden + 127) / 128, map);
    const std::uint32_t pair_offset = static_cast<std::uint32_t>(map.size());
    const std::uint32_t pair_blocks =
        AppendBlocks(seen, 128, (kFf + 63) / 64, map);
    const std::int32_t* d_map = blocks;
    if (variant == 3) {
      d_map = fixed_blocks[set];
    } else if (variant == 2) {
      std::copy(map.begin(), map.end(), blocks_pageable.begin());
      HIP_CHECK(hipMemcpyAsync(blocks, blocks_pageable.data(), map.size() * 4,
                               hipMemcpyHostToDevice, stream));
    } else {
      std::copy(map.begin(), map.end(), blocks_host);
      HIP_CHECK(hipMemcpyAsync(blocks, blocks_host, map.size() * 4,
                               hipMemcpyHostToDevice, stream));
      if (variant == 1)
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    if (variant == 7 || variant == 8) {
      PadBoundsCopy<<<1, 1024, 0, stream>>>(counts, bounds, cursors, rows_token,
                                            rows_slot, kExperts);
      if (variant == 7)
        HIP_CHECK(hipStreamSynchronize(stream));
      ScatterCopy<<<static_cast<unsigned>((slots + 255) / 256), 256, 0,
                    stream>>>(in.ids, bounds, cursors, rows_token, rows_slot,
                              static_cast<std::uint32_t>(slots), kUsed);
    } else {
      fn_rocm::RoutedCompact(in.ids, counts, bounds, cursors, rows_token,
                             rows_slot, static_cast<std::uint32_t>(tokens),
                             kUsed, kExperts, stream);
    }
    if (variant == 5)
      HIP_CHECK(hipStreamSynchronize(stream));
    fn_rocm::NarrowActivations(in.x, x_half, false,
                               static_cast<std::size_t>(tokens) * kHidden,
                               stream);
    if (variant == 4)
      HIP_CHECK(hipStreamSynchronize(stream));
    Expect(
        fn_rocm::RoutedMappedGatedF16Gemm(
            d_gate, d_up, wt, x_half, d_map + pair_offset, pair_blocks, bounds,
            rows_token, rows_slot, up_half, kFf, kHidden, stream, 1, shift),
        "gated launch");
    Expect(fn_rocm::RoutedMappedF16Gemm(d_down, wt, up_half, d_map, down_blocks,
                                        bounds, rows_slot, rows_slot, down_half,
                                        kHidden, kFf, stream),
           "plain launch");
    HIP_CHECK(hipMemcpyAsync(got_up.data(), up_half,
                             got_up.size() * sizeof(__half),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(got_down.data(), down_half,
                             got_down.size() * sizeof(__half),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    std::string compaction;
    if (variant >= 6) {
      compaction = CheckCompaction(
          host_ids[set], seen, Download(bounds, kExperts + 1),
          Download(cursors, kExperts), Download(rows_token, compact),
          Download(rows_slot, compact));
      bad_compaction += compaction.empty() ? 0 : 1;
    }
    const bool map_ok =
        map == want_blocks[set] && down_blocks == want_down[set];
    bad_map += map_ok ? 0 : 1;
    if (ref_up[set].empty()) {
      ref_up[set] = got_up;
      ref_down[set] = got_down;
      continue;
    }
    const bool up_ok = std::memcmp(ref_up[set].data(), got_up.data(),
                                   got_up.size() * sizeof(__half)) == 0;
    const bool down_ok = std::memcmp(ref_down[set].data(), got_down.data(),
                                     got_down.size() * sizeof(__half)) == 0;
    bad_up += up_ok ? 0 : 1;
    bad_down += down_ok ? 0 : 1;
    if (!up_ok || !down_ok || !counts_ok || !map_ok || !compaction.empty()) {
      ++mismatches;
      if (printed < 40) {
        std::cout << "pipe launch=" << launch << " set=" << set
                  << " counts_ok=" << counts_ok << " map_ok=" << map_ok
                  << " up_ok=" << up_ok << " down_ok=" << down_ok
                  << " compaction:" << (compaction.empty() ? " ok" : compaction)
                  << "\n";
      }
      if (!up_ok) {
        own[set].routing.tok_tile = 128;
        own[set].routing.row_tile = 64;
        own[set].routing.wave_cols = 8;
        if (Report("pipe-up", launch, ref_up[set], got_up, kFf, LocateRouted,
                   &own[set].routing, printed) != 0 &&
            printed <= 6) {
          Detail(ref_up[set], got_up, kFf, own[set].routing);
          // Does the bad row hold the other set's value?
          std::size_t from_other = 0;
          std::size_t differ = 0;
          for (std::size_t i = 0; i < got_up.size(); ++i) {
            if (std::memcmp(&got_up[i], &ref_up[set][i], 2) == 0)
              continue;
            ++differ;
            if (!ref_up[1 - set].empty() &&
                std::memcmp(&got_up[i], &ref_up[1 - set][i], 2) == 0)
              ++from_other;
          }
          std::cout << "  differing up values equal to the other set's: "
                    << from_other << " of " << differ << "\n";
        }
      }
    }
  }
  std::cout << "pipe variant=" << variant << " tokens=" << tokens
            << " bad_counts=" << bad_counts
            << " bad_compaction=" << bad_compaction << " bad_map=" << bad_map
            << " bad_up=" << bad_up << " bad_down=" << bad_down << "\n";
  return mismatches;
}

// f(thread id) through LDS and a barrier, plus a few dependent steps.
__global__ void TrivialKernel(float* out) {
  __shared__ float s[256];
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned g = blockIdx.x * 256U + static_cast<unsigned>(tid);
  s[tid] = static_cast<float>((g * 2654435761U) >> 16) * 1e-3F;
  __syncthreads();
  float v = s[(tid * 7 + 3) & 255] + s[255 - tid];
  for (int i = 0; i < 64; ++i)
    v = v * 0.999F + s[(tid + i) & 255] * 1e-3F;
  __syncthreads();
  s[tid] = v;
  __syncthreads();
  out[g] = v + s[tid ^ 1];
}

int RunTrivial(int launches, int& printed) {
  constexpr unsigned kBlocks = 8192;
  const std::size_t count = kBlocks * 256U;
  float* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_y, count * sizeof(float)));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::vector<float> ref;
  std::vector<float> got(count);
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    HIP_CHECK(hipMemsetAsync(d_y, 0xFF, count * sizeof(float), stream));
    TrivialKernel<<<kBlocks, 256, 0, stream>>>(d_y);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpyAsync(got.data(), d_y, count * sizeof(float),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    if (ref.empty()) {
      ref = got;
    } else if (std::memcmp(ref.data(), got.data(), count * sizeof(float)) !=
               0) {
      ++mismatches;
      Report("trivial", launch, ref, got, 256, nullptr, nullptr, printed);
    }
  }
  return mismatches;
}

// The gated GEMM on one input set, alone, with the rows of every bucket in
// different orders (as the compaction's atomics may place them), against
// a CPU reference of every output and against the first order.
int RunOrder(int tokens, int orders, int& printed) {
  const auto gate =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 11);
  const auto up =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf, kHidden, 12);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const Inputs in = MakeInputs(tokens, kUsed, kExperts, kHidden, 21);
  RoutedSetup s = SetUpRouted(in, tokens, stream);
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const std::size_t compact = fn_rocm::RoutedCompactRows(slots, kExperts);
  const auto counts = Download(s.counts, kExperts);
  const auto rows_token0 = Download(s.rows_token, compact);
  const auto rows_slot0 = Download(s.rows_slot, compact);
  const auto x_bits = Download(reinterpret_cast<const std::uint16_t*>(s.x_half),
                               static_cast<std::size_t>(tokens) * kHidden);
  std::vector<float> x(x_bits.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    __half h;
    std::memcpy(&h, &x_bits[i], 2);
    x[i] = __half2float(h);
  }
  // CPU reference: silu-gated product of the two F32 dot products, shifted
  // by 2^-4 as the launch below.
  const std::size_t row_bytes = (kHidden / 32) * 18;
  std::vector<float> ref(slots * kFf, 0.0F);
  std::vector<float> wg(static_cast<std::size_t>(kFf) * kHidden);
  std::vector<float> wu(wg.size());
  const auto& bounds = s.routing.bounds;
  for (int e = 0; e < kExperts; ++e) {
    if (counts[e] == 0)
      continue;
    for (int r = 0; r < kFf; ++r) {
      const std::size_t row = static_cast<std::size_t>(e) * kFf + r;
      superroc_fp4_dequant_row(SUPERROC_FP4_Q4_0_ROCMFP4,
                               &gate[row * row_bytes], &wg[r * kHidden],
                               kHidden);
      superroc_fp4_dequant_row(SUPERROC_FP4_Q4_0_ROCMFP4, &up[row * row_bytes],
                               &wu[r * kHidden], kHidden);
    }
    for (int p = bounds[e]; p < bounds[e] + static_cast<int>(counts[e]); ++p) {
      const int slot = rows_slot0[p];
      const int token = rows_token0[p];
      const float* xr = &x[static_cast<std::size_t>(token) * kHidden];
      for (int r = 0; r < kFf; ++r) {
        double g = 0;
        double u = 0;
        for (int i = 0; i < kHidden; ++i) {
          g += static_cast<double>(wg[r * kHidden + i]) * xr[i];
          u += static_cast<double>(wu[r * kHidden + i]) * xr[i];
        }
        const double v = u * g / (1.0 + std::exp(-g)) / 16.0;
        ref[static_cast<std::size_t>(slot) * kFf + r] = static_cast<float>(v);
      }
    }
  }
  std::vector<std::uint16_t> first;
  std::vector<std::uint16_t> got(slots * kFf);
  Stream random{77};
  int failed = 0;
  for (int order = 0; order < orders; ++order) {
    auto rt = rows_token0;
    auto rs = rows_slot0;
    for (int e = 0; e < kExperts; ++e) {
      const int b = bounds[e];
      const int n = static_cast<int>(counts[e]);
      std::vector<int> idx(n);
      for (int i = 0; i < n; ++i)
        idx[i] = i;
      if (order == 1) {
        std::reverse(idx.begin(), idx.end());
      } else if (order > 1) {
        for (int i = n - 1; i > 0; --i)
          std::swap(idx[i], idx[random.Next() % (i + 1)]);
      }
      for (int i = 0; i < n; ++i) {
        rt[b + i] = rows_token0[b + idx[i]];
        rs[b + i] = rows_slot0[b + idx[i]];
      }
    }
    HIP_CHECK(
        hipMemcpy(s.rows_token, rt.data(), compact * 4, hipMemcpyHostToDevice));
    HIP_CHECK(
        hipMemcpy(s.rows_slot, rs.data(), compact * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(s.up_half, 0xFF, slots * kFf * 2));
    Expect(fn_rocm::RoutedMappedGatedF16Gemm(
               d_gate, d_up, fn_rocm::WeightType::kQ4_0_ROCMFP4, s.x_half,
               s.blocks + s.pair_offset, s.pair_blocks, s.bounds, s.rows_token,
               s.rows_slot, s.up_half, kFf, kHidden, stream, 1, 4),
           "gated launch");
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(got.data(), s.up_half, got.size() * 2,
                        hipMemcpyDeviceToHost));
    // Rows far from the reference, and rows that differ from order 0.
    int bad_rows = 0;
    int moved_rows = 0;
    std::string where;
    std::vector<int> pos_of(slots, -1);
    for (int e = 0; e < kExperts; ++e)
      for (int i = 0; i < static_cast<int>(counts[e]); ++i)
        pos_of[rs[bounds[e] + i]] = i;
    for (std::size_t slot = 0; slot < slots; ++slot) {
      double err = 0;
      double mag = 0;
      for (int r = 0; r < kFf; ++r) {
        __half h;
        std::memcpy(&h, &got[slot * kFf + r], 2);
        const double a = ref[slot * kFf + r];
        const double b = __half2float(h);
        err = std::max(err, OrInf(std::isfinite(b) ? std::fabs(a - b) : 1e9));
        mag = std::max(mag, std::fabs(a));
      }
      const bool bad = err > 0.05 * mag + 1e-6;
      bad_rows += bad ? 1 : 0;
      const bool moved =
          !first.empty() &&
          std::memcmp(&first[slot * kFf], &got[slot * kFf], kFf * 2) != 0;
      moved_rows += moved ? 1 : 0;
      if ((bad || moved) && where.size() < 400) {
        const int e = s.routing.expert_of[slot];
        where += " s" + std::to_string(slot) + "(e" + std::to_string(e) + " n" +
                 std::to_string(counts[e]) + " p" +
                 std::to_string(pos_of[slot]) + (bad ? " bad" : "") +
                 (moved ? " moved" : "") + ")";
      }
    }
    if (first.empty())
      first = got;
    if (bad_rows != 0 || moved_rows != 0)
      ++failed;
    if (printed++ < 40)
      std::cout << "order=" << order << " rows_off_reference=" << bad_rows
                << " rows_changed_vs_order0=" << moved_rows << where << "\n";
  }
  return failed;
}

// One kernel writes a pattern that changes every launch; the next kernel on
// the same stream reads it right away (uniform loads, which use the scalar
// cache, and per-thread loads) and counts the values that are not the new
// pattern.
__device__ __forceinline__ int Pattern(unsigned i, int launch) {
  return static_cast<int>((i * 2654435761U) ^ static_cast<unsigned>(launch));
}

__global__ void ProduceKernel(int* buf, unsigned n, int launch) {
  for (unsigned i = blockIdx.x * 256U + threadIdx.x; i < n;
       i += gridDim.x * 256U)
    buf[i] = Pattern(i, launch);
}

__global__ void ConsumeKernel(const int* __restrict__ buf, unsigned n,
                              int launch, unsigned* __restrict__ bad) {
  // Uniform: the same element for the whole block.
  const unsigned u = (blockIdx.x * 977U) % n;
  const int scalar = buf[u];
  unsigned wrong_s = scalar != Pattern(u, launch) ? 1U : 0U;
  unsigned wrong_v = 0;
  for (unsigned i = blockIdx.x * 256U + threadIdx.x; i < n;
       i += gridDim.x * 256U)
    wrong_v += buf[i] != Pattern(i, launch) ? 1U : 0U;
  if (wrong_v != 0)
    atomicAdd(&bad[1], wrong_v);
  if (threadIdx.x == 0 && wrong_s != 0)
    atomicAdd(&bad[0], wrong_s);
}

int RunHandoff(int launches, bool sync_between, int& printed) {
  constexpr unsigned kN = 4U << 20;
  int* buf = nullptr;
  unsigned* bad = nullptr;
  HIP_CHECK(hipMalloc(&buf, kN * sizeof(int)));
  HIP_CHECK(hipMalloc(&bad, 2 * sizeof(unsigned)));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  unsigned host[2];
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    HIP_CHECK(hipMemsetAsync(bad, 0, 2 * sizeof(unsigned), stream));
    ProduceKernel<<<1024, 256, 0, stream>>>(buf, kN, launch);
    if (sync_between)
      HIP_CHECK(hipStreamSynchronize(stream));
    ConsumeKernel<<<1024, 256, 0, stream>>>(buf, kN, launch, bad);
    HIP_CHECK(
        hipMemcpyAsync(host, bad, sizeof(host), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    if (host[0] != 0 || host[1] != 0) {
      ++mismatches;
      if (printed++ < 40)
        std::cout << "handoff launch=" << launch << " stale_uniform=" << host[0]
                  << " stale_vector=" << host[1] << "\n";
    }
  }
  return mismatches;
}

__global__ void CopyKernel(const uint4* src, uint4* dst, std::size_t n) {
  for (std::size_t i = blockIdx.x * 256U + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * 256U)
    dst[i] = src[i];
}

__global__ void AluKernel(float* out, int steps) {
  float v = static_cast<float>(threadIdx.x);
  for (int i = 0; i < steps; ++i)
    v = v * 1.0000001F + 0.5F;
  if (v == 12345.0F)
    out[0] = v;
}

// Load generators: run for `seconds`.
void RunHog(const std::string& mode, int seconds) {
  const auto end =
      std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  long long rounds = 0;
  if (mode == "cpuhog") {
    constexpr std::size_t kBytes = std::size_t{256} << 20;
    std::atomic<long long> total{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&] {
        std::vector<char> a(kBytes, 1);
        std::vector<char> b(kBytes, 2);
        long long n = 0;
        while (std::chrono::steady_clock::now() < end) {
          std::memcpy(b.data(), a.data(), kBytes);
          std::memcpy(a.data(), b.data(), kBytes);
          ++n;
        }
        total += n;
      });
    }
    for (auto& t : threads)
      t.join();
    rounds = total;
  } else {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    constexpr std::size_t kBytes = std::size_t{512} << 20;
    uint4* a = nullptr;
    uint4* b = nullptr;
    float* f = nullptr;
    HIP_CHECK(hipMalloc(&a, kBytes));
    HIP_CHECK(hipMalloc(&b, kBytes));
    HIP_CHECK(hipMalloc(&f, sizeof(float)));
    while (std::chrono::steady_clock::now() < end) {
      for (int i = 0; i < 8; ++i) {
        if (mode == "bwhog")
          CopyKernel<<<2048, 256, 0, stream>>>(a, b, kBytes / 16);
        else
          AluKernel<<<512, 256, 0, stream>>>(f, 200000);
      }
      HIP_CHECK(hipStreamSynchronize(stream));
      ++rounds;
    }
  }
  std::cout << "mode=" << mode << " seconds=" << seconds << " rounds=" << rounds
            << "\n";
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

// The host tile map of the Inkling F16 pipeline: expert ascending, then j.
std::vector<std::int32_t> HostTiles(const std::vector<std::uint32_t>& counts,
                                    std::uint32_t tile_rows) {
  std::vector<std::int32_t> tiles;
  for (std::uint32_t e = 0; e < counts.size(); ++e) {
    for (std::uint32_t j = 0; j < (counts[e] + tile_rows - 1) / tile_rows;
         ++j) {
      tiles.push_back(static_cast<std::int32_t>(e) |
                      (static_cast<std::int32_t>(j) << 16));
    }
  }
  return tiles;
}

int RunInkDown(int tokens, int launches, int& printed) {
  constexpr std::uint32_t kTr = 128;
  const auto down =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden, kFf, 13);
  auto* d_down = Upload(down);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const auto wt = fn_rocm::WeightType::kQ4_0_ROCMFP4;
  struct Set {
    RoutedSetup s;
    std::int32_t* tiles = nullptr;
    std::uint32_t n_tiles = 0;
    __half* h16 = nullptr;
  };
  Set sets[2];
  for (int i = 0; i < 2; ++i) {
    const Inputs in = MakeInputs(tokens, kUsed, kExperts, kHidden, 21 + i);
    sets[i].s = SetUpRouted(in, tokens, stream);
    const auto tl = HostTiles(Download(sets[i].s.counts, kExperts), kTr);
    sets[i].tiles = Upload(tl);
    sets[i].n_tiles = static_cast<std::uint32_t>(tl.size());
    // A fixed F16 input per set: the slot rows of a deterministic pattern.
    std::vector<__half> h(slots * kFf);
    Stream random{static_cast<std::uint64_t>(31 + i)};
    for (auto& v : h) {
      v = __float2half((static_cast<float>(random.Next() % 2001) - 1000.0F) *
                       1e-3F);
    }
    sets[i].h16 = Upload(h);
  }
  __half* out = nullptr;
  HIP_CHECK(hipMalloc(&out, slots * kHidden * sizeof(__half)));
  const std::size_t count = slots * kHidden;
  auto run = [&](const Set& st, bool reg) {
    HIP_CHECK(hipMemsetAsync(out, 0xFF, count * sizeof(__half), stream));
    Expect(fn_rocm::RoutedF16Gemm(d_down, wt, st.h16, st.tiles, st.n_tiles, kTr,
                                  st.s.bounds, st.s.rows_slot, st.s.rows_slot,
                                  nullptr, nullptr, out, kHidden, kFf, stream,
                                  1, reg ? 256 : 128, reg),
           "down launch");
    std::vector<__half> got(count);
    HIP_CHECK(hipMemcpyAsync(got.data(), out, count * sizeof(__half),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return got;
  };
  int mismatches = 0;
  std::vector<__half> ref[2];
  for (int i = 0; i < 2; ++i) {
    ref[i] = run(sets[i], false);
    const auto reg = run(sets[i], true);
    const bool same =
        std::memcmp(ref[i].data(), reg.data(), count * sizeof(__half)) == 0;
    std::cout << "inkdown set=" << i << " tiles=" << sets[i].n_tiles
              << " 256-row register form " << (same ? "equal" : "DIFFERENT")
              << "\n";
    if (!same) {
      ++mismatches;
      Report("inkdown-form", 0, ref[i], reg, kHidden, nullptr, nullptr,
             printed);
    }
  }
  for (int launch = 0; launch < launches; ++launch) {
    const int i = launch & 1;
    const auto got = run(sets[i], (launch >> 1) & 1);
    if (std::memcmp(ref[i].data(), got.data(), count * sizeof(__half)) != 0) {
      ++mismatches;
      Report("inkdown", launch, ref[i], got, kHidden, nullptr, nullptr,
             printed);
    }
  }
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipStreamDestroy(stream));
  return mismatches;
}

int RunInkGate(int tokens, int launches, int& printed) {
  constexpr std::uint32_t kTr = 128;
  // Merged stack: per expert kFf gate rows then kFf up rows.
  const auto stack =
      Fp4Tensor(static_cast<std::size_t>(kExperts) * 2 * kFf, kHidden, 11);
  auto* d_stack = Upload(stack);
  const std::size_t rb = static_cast<std::size_t>(kHidden) / 32 * 18;
  const void* d_up =
      static_cast<const std::uint8_t*>(static_cast<const void*>(d_stack)) +
      static_cast<std::size_t>(kFf) * rb;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  const std::size_t slots = static_cast<std::size_t>(tokens) * kUsed;
  const auto wt = fn_rocm::WeightType::kQ4_0_ROCMFP4;
  struct Set {
    RoutedSetup s;
    std::int32_t* tiles = nullptr;
    std::uint32_t n_tiles = 0;
  };
  Set sets[2];
  for (int i = 0; i < 2; ++i) {
    const Inputs in = MakeInputs(tokens, kUsed, kExperts, kHidden, 21 + i);
    sets[i].s = SetUpRouted(in, tokens, stream);
    const auto tl = HostTiles(Download(sets[i].s.counts, kExperts), kTr);
    sets[i].tiles = Upload(tl);
    sets[i].n_tiles = static_cast<std::uint32_t>(tl.size());
  }
  __half* out = nullptr;
  const std::size_t count = slots * kFf;
  HIP_CHECK(hipMalloc(&out, count * sizeof(__half)));
  auto run = [&](const Set& st, int bm) {
    HIP_CHECK(hipMemsetAsync(out, 0xFF, count * sizeof(__half), stream));
    Expect(fn_rocm::RoutedGatedF16Gemm(
               d_stack, d_up, wt, st.s.x_half, st.tiles, st.n_tiles,
               st.s.bounds, st.s.rows_token, st.s.rows_slot, out, kFf, kHidden,
               stream, 1, static_cast<int>(kTr), true, 1.25F, 0.5F,
               2 * static_cast<std::size_t>(kFf), bm),
           "gate/up launch");
    std::vector<__half> got(count);
    HIP_CHECK(hipMemcpyAsync(got.data(), out, count * sizeof(__half),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return got;
  };
  int mismatches = 0;
  std::vector<__half> ref[2];
  for (int i = 0; i < 2; ++i) {
    ref[i] = run(sets[i], 128);
    const auto wide = run(sets[i], 256);
    const bool same =
        std::memcmp(ref[i].data(), wide.data(), count * sizeof(__half)) == 0;
    std::cout << "inkgate set=" << i << " tiles=" << sets[i].n_tiles
              << " 256-row form " << (same ? "equal" : "DIFFERENT") << "\n";
    if (!same) {
      ++mismatches;
      Report("inkgate-form", 0, ref[i], wide, kFf, nullptr, nullptr, printed);
    }
  }
  for (int launch = 0; launch < launches; ++launch) {
    const int i = launch & 1;
    const auto got = run(sets[i], (launch >> 1) & 1 ? 256 : 128);
    if (std::memcmp(ref[i].data(), got.data(), count * sizeof(__half)) != 0) {
      ++mismatches;
      Report("inkgate", launch, ref[i], got, kFf, nullptr, nullptr, printed);
    }
  }
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipStreamDestroy(stream));
  return mismatches;
}

// The block selection marks: each query row's mask words are stored plainly
// by one thread and later set with atomicOr by others in the same block.
int RunSelectMark(int launches, int& printed) {
  constexpr std::uint32_t kHeads = 4, kDim = 128, kRatio = 4;
  constexpr std::uint32_t kBudget = 2048 / kRatio, kStart = 16384;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  int mismatches = 0;
  for (const std::uint32_t shape : {0U, 1U, 2U, 3U, 4U, 5U}) {
    const std::uint32_t n_tokens = shape % 3 == 0   ? 64U
                                   : shape % 3 == 1 ? 2U
                                                    : 4U;
    const bool bounded = n_tokens == 4;
    const bool ties = shape >= 3;
    const std::uint32_t blocks_needed = (kStart + n_tokens + 64) / kRatio;
    const std::uint32_t mask_words = (blocks_needed + 31) / 32;
    const std::uint32_t max_blocks = blocks_needed;
    Stream random{0x5e1ec7ULL + n_tokens};
    const auto value = [&] {
      return static_cast<float>(static_cast<int>(random.Next() & 0xFFFFU) -
                                32768) /
             32768.0F;
    };
    std::vector<float> q(static_cast<std::size_t>(n_tokens) * kHeads * kDim);
    for (auto& v : q)
      v = ties ? 0.0F : value();
    std::vector<__half> blocks(static_cast<std::size_t>(max_blocks) * kDim);
    for (auto& v : blocks)
      v = __float2half_rn(value());
    auto* d_q = Upload(q);
    auto* d_blocks = Upload(blocks);
    auto* d_pos = Upload(std::vector<std::uint32_t>{kStart});
    const std::size_t words = std::size_t{n_tokens} * mask_words;
    std::uint32_t* d_mask = nullptr;
    float* d_scores = nullptr;
    HIP_CHECK(hipMalloc(&d_mask, words * sizeof(std::uint32_t)));
    HIP_CHECK(hipMalloc(&d_scores,
                        std::size_t{n_tokens} * max_blocks * sizeof(float)));
    std::int8_t* d_shadow = nullptr;
    float* d_meta = nullptr;
    __half* d_upper = nullptr;
    std::uint32_t* d_hist = nullptr;
    float* d_tau = nullptr;
    std::uint32_t* d_counts = nullptr;
    uint2* d_list = nullptr;
    int* d_q8 = nullptr;
    float* d_qmeta = nullptr;
    if (bounded) {
      HIP_CHECK(hipMalloc(&d_q8, 4 * 128 * sizeof(int)));
      HIP_CHECK(hipMalloc(&d_qmeta, 4 * 12 * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_shadow, std::size_t{max_blocks} * kDim));
      HIP_CHECK(hipMalloc(&d_meta, std::size_t{max_blocks} * 3 * 4));
      HIP_CHECK(hipMalloc(&d_upper, std::size_t{n_tokens} * max_blocks * 2));
      HIP_CHECK(hipMalloc(&d_list,
                          std::size_t{n_tokens} * max_blocks * sizeof(uint2)));
      HIP_CHECK(hipMalloc(&d_hist, std::size_t{n_tokens} * 4096 * 4));
      HIP_CHECK(hipMalloc(&d_tau, std::size_t{n_tokens} * sizeof(float)));
      HIP_CHECK(hipMalloc(&d_counts, 4 * sizeof(std::uint32_t)));
      HIP_CHECK(hipMemset(d_counts, 0, 4 * 4));
      HIP_CHECK(hipMemset(d_hist, 0, std::size_t{n_tokens} * 4096 * 4));
      fn_rocm::ShadowBlocks(d_blocks, d_shadow, d_meta, nullptr, nullptr, 0,
                            kRatio, blocks_needed, 0, blocks_needed, stream);
    }
    auto run = [&] {
      HIP_CHECK(hipMemsetAsync(d_mask, 0xA5, words * 4, stream));
      if (bounded)
        Expect(
            fn_rocm::SelectBlocksBounded(
                d_q, d_blocks, d_shadow, d_meta, d_mask, d_q8, d_qmeta, d_upper,
                d_hist, d_tau, d_counts, d_list, nullptr, n_tokens, d_pos, 0,
                kHeads, kDim, kRatio, kBudget, mask_words, max_blocks, stream),
            "bounded selection launch");
      else
        fn_rocm::SelectBlocks(d_q, d_blocks, d_mask, d_scores, n_tokens, d_pos,
                              0, kHeads, kDim, kRatio, kBudget, mask_words,
                              max_blocks, stream);
      std::vector<std::uint32_t> got(words);
      HIP_CHECK(hipMemcpyAsync(got.data(), d_mask, words * 4,
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      return got;
    };
    const auto ref = run();
    int bad = 0;
    for (int launch = 0; launch < launches; ++launch) {
      const auto got = run();
      if (got != ref) {
        ++bad;
        if (printed < 20) {
          ++printed;
          std::size_t first = 0;
          while (got[first] == ref[first])
            ++first;
          std::cout << "mismatch mode=selectmark rows=" << n_tokens
                    << (bounded ? " bounded" : "") << (ties ? " ties" : "")
                    << " launch=" << launch << " word=" << first << " (row "
                    << first / mask_words << ") ref=" << std::hex << ref[first]
                    << " got=" << got[first] << std::dec << "\n";
        }
      }
    }
    std::cout << "selectmark rows=" << n_tokens << (bounded ? " bounded" : "")
              << (ties ? " ties" : "") << " launches=" << launches
              << " differing masks=" << bad << "\n";
    mismatches += bad;
    for (void* ptr :
         {static_cast<void*>(d_q), static_cast<void*>(d_blocks),
          static_cast<void*>(d_pos), static_cast<void*>(d_mask),
          static_cast<void*>(d_scores), static_cast<void*>(d_shadow),
          static_cast<void*>(d_meta), static_cast<void*>(d_upper),
          static_cast<void*>(d_hist), static_cast<void*>(d_tau),
          static_cast<void*>(d_counts), static_cast<void*>(d_list),
          static_cast<void*>(d_q8), static_cast<void*>(d_qmeta)})
      if (ptr != nullptr)
        HIP_CHECK(hipFree(ptr));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  return mismatches;
}

// The draft logits gather, in place, with every source row inside the
// rewritten range (see the mode list at the top).
int RunGather(int launches, int& printed) {
  constexpr std::uint32_t kPrefix = 8192, kRows = 1024;
  std::vector<float> fresh(kPrefix + kRows);
  for (std::size_t i = 0; i < fresh.size(); ++i)
    fresh[i] = static_cast<float>(i) * 0.5F - 1000.0F;
  // 389 is odd, so this is a permutation of the rewritten rows, and it
  // sends most rows to a source that another wave rewrites.
  std::vector<std::int32_t> table(kRows);
  for (std::uint32_t i = 0; i < kRows; ++i)
    table[i] = static_cast<std::int32_t>(kPrefix + (i * 389U + 7U) % kRows);
  std::vector<float> want = fresh;
  for (std::uint32_t i = 0; i < kRows; ++i)
    want[kPrefix + i] = fresh[static_cast<std::size_t>(table[i])];
  float* d_fresh = Upload(fresh);
  std::int32_t* d_table = Upload(table);
  float* d_logits = nullptr;
  const std::size_t bytes = fresh.size() * sizeof(float);
  HIP_CHECK(hipMalloc(&d_logits, bytes));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::vector<float> got(fresh.size());
  int mismatches = 0;
  for (int launch = 0; launch < launches; ++launch) {
    HIP_CHECK(hipMemcpyAsync(d_logits, d_fresh, bytes, hipMemcpyDeviceToDevice,
                             stream));
    fn_rocm::GatherDraftLogits(d_logits, d_table, kPrefix, kRows, stream);
    HIP_CHECK(hipMemcpyAsync(got.data(), d_logits, bytes, hipMemcpyDeviceToHost,
                             stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    if (std::memcmp(got.data(), want.data(), bytes) == 0)
      continue;
    ++mismatches;
    if (printed < 20) {
      ++printed;
      std::size_t first = 0, count = 0;
      for (std::size_t i = fresh.size(); i-- > 0;)
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
          first = i;
          ++count;
        }
      std::cout << "mismatch mode=gather launch=" << launch
                << " rows differing=" << count << " first row=" << first
                << " want=" << want[first] << " got=" << got[first] << "\n";
    }
  }
  std::cout << "gather launches=" << launches
            << " differing buffers=" << mismatches << "\n";
  HIP_CHECK(hipFree(d_fresh));
  HIP_CHECK(hipFree(d_table));
  HIP_CHECK(hipFree(d_logits));
  HIP_CHECK(hipStreamDestroy(stream));
  return mismatches;
}

int main(int argc, char** argv) {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
#if defined(ENGINE_ENABLE_HIP)
  // The serving recipe's shift for these experts; read once per process.
  setenv("SUPERROC_MOE_F16_SHIFT", "4", 0);
  const int device_status = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "routed F16 experts repeat test");
  if (device_status != 0)
    return device_status;
  const int launches = argc > 1 ? std::atoi(argv[1]) : 2000;
  const std::string mode = argc > 2 ? argv[2] : "full";
  const int only_tokens = argc > 3 ? std::atoi(argv[3]) : 0;
  if (mode == "cpuhog" || mode == "bwhog" || mode == "aluhog") {
    RunHog(mode, launches);
    return 0;
  }
  int printed = 0;
  int failed = 0;
  for (const int tokens : {150, 181, 300}) {
    if (only_tokens != 0 && tokens != only_tokens)
      continue;
    int mismatches = 0;
    if (mode == "full")
      mismatches = RunFull(tokens, launches, printed);
    else if (mode == "gated" || mode == "plain")
      mismatches = RunRouted(mode == "gated", tokens, launches, printed);
    else if (mode == "dense" || mode == "fp4")
      mismatches = RunDense(mode == "fp4", tokens, launches, printed);
    else if (mode.rfind("pipe", 0) == 0)
      mismatches = RunPipe(tokens, launches,
                           mode.size() > 4 ? mode[4] - '0' : 0, printed);
    else if (mode == "trivial")
      mismatches = RunTrivial(launches, printed);
    else if (mode == "storeatomic")
      mismatches = RunStoreAtomic(launches, printed);
    else if (mode == "selectmark")
      mismatches = RunSelectMark(launches, printed);
    else if (mode == "gather")
      mismatches = RunGather(launches, printed);
    else if (mode == "order")
      mismatches = RunOrder(tokens, launches, printed);
    else if (mode == "inkdown")
      mismatches = RunInkDown(tokens, launches, printed);
    else if (mode == "inkgate")
      mismatches = RunInkGate(tokens, launches, printed);
    else if (mode == "handoff" || mode == "handoffsync")
      mismatches = RunHandoff(launches, mode == "handoffsync", printed);
    else
      throw std::runtime_error("unknown mode " + mode);
    std::cout << "mode=" << mode << " tokens=" << tokens
              << " launches=" << launches
              << " mismatching outputs=" << mismatches << std::endl;
    failed += mismatches;
    if (mode == "trivial" || mode.rfind("handoff", 0) == 0 ||
        mode == "storeatomic" || mode == "selectmark" || mode == "gather")
      break;
  }
  Expect(failed == 0,
         "routed F16 experts gave different outputs for the same inputs");
  std::cout << "Routed F16 experts repeat test passed." << std::endl;
#else
  (void)argc;
  (void)argv;
#endif
  return 0;
}
