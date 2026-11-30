// Read-bandwidth ceiling bench (measurement only).
// Read-only kernel: 16-byte (float4) loads, register sum, one float per
// block out. Grid = 4 x CUs blocks x {64,128,256} threads (best of 3).
// (a) one contiguous buffer of the gate_up launch size; (b) 8 separate
// buffers of one expert each (the scattered case); (c) rot1g: a rotating
// set of 32 buffers of 32 MiB each (1 GiB total), every buffer read exactly
// once per pass, so the set does not fit in the 32 MiB on-die cache and the
// number is DRAM, not cache. 200 reps per run, 5 runs, median GB/s.
// Usage: read_bandwidth_bench <contig_bytes> <per_expert_bytes>. Sizes are
// rounded up to 16 bytes. No model files needed. SKIP 77 without the two
// sizes (bare ctest).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define RB_REQUIRE_HIP(e)                                             \
  do {                                                                \
    const hipError_t _e = (e);                                        \
    if (_e != hipSuccess) {                                           \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(_e));                            \
      return 1;                                                       \
    }                                                                 \
  } while (0)

// Grid-stride float4 read over n4 vectors; one partial sum per block.
__global__ void kReadContig(const float4* __restrict__ buf, std::uint64_t n4,
                            float* __restrict__ out) {
  float acc = 0.0f;
  const std::uint64_t nthreads =
      (std::uint64_t)blockDim.x * (std::uint64_t)gridDim.x;
  const std::uint64_t tid =
      (std::uint64_t)blockIdx.x * (std::uint64_t)blockDim.x +
      (std::uint64_t)threadIdx.x;
  for (std::uint64_t i = tid; i < n4; i += nthreads) {
    const float4 v = buf[i];
    acc += v.x + v.y + v.z + v.w;
  }
  __shared__ float sh[256];
  const int li = threadIdx.x;
  sh[li] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (li < s)
      sh[li] += sh[li + s];
    __syncthreads();
  }
  if (li == 0)
    out[blockIdx.x] = sh[0];
}

// Same, but block b reads buffer (b % 8): the 8-scattered case.
__global__ void kReadSplit(
    const float4* __restrict__ b0, const float4* __restrict__ b1,
    const float4* __restrict__ b2, const float4* __restrict__ b3,
    const float4* __restrict__ b4, const float4* __restrict__ b5,
    const float4* __restrict__ b6, const float4* __restrict__ b7,
    std::uint64_t n4, float* __restrict__ out) {
  const float4* buf = b0;
  switch (blockIdx.x & 7) {
    case 0:
      buf = b0;
      break;
    case 1:
      buf = b1;
      break;
    case 2:
      buf = b2;
      break;
    case 3:
      buf = b3;
      break;
    case 4:
      buf = b4;
      break;
    case 5:
      buf = b5;
      break;
    case 6:
      buf = b6;
      break;
    default:
      buf = b7;
      break;
  }
  // One eighth of the blocks reads each buffer; shard the grid so the eight
  // buffers are each read exactly once in aggregate.
  float acc = 0.0f;
  const std::uint64_t nthreads =
      ((std::uint64_t)blockDim.x * (std::uint64_t)gridDim.x) >> 3;
  const std::uint64_t tid =
      (((std::uint64_t)blockIdx.x * (std::uint64_t)blockDim.x +
        (std::uint64_t)threadIdx.x) >>
       3);
  for (std::uint64_t i = tid; i < n4; i += nthreads) {
    const float4 v = buf[i];
    acc += v.x + v.y + v.z + v.w;
  }
  __shared__ float sh[256];
  const int li = threadIdx.x;
  sh[li] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (li < s)
      sh[li] += sh[li + s];
    __syncthreads();
  }
  if (li == 0)
    out[blockIdx.x] = sh[0];
}

// One launch reads the whole rotating set (each buffer exactly
// once), so one pass = 1 GiB from DRAM. bufs are device pointers, nbuf of
// them, n4_per_buf float4s each.
__global__ void kReadRot(const float4* const* __restrict__ bufs, int nbuf,
                         std::uint64_t n4_per_buf, float* __restrict__ out) {
  float acc = 0.0f;
  const std::uint64_t total = (std::uint64_t)nbuf * n4_per_buf;
  const std::uint64_t nthreads =
      (std::uint64_t)blockDim.x * (std::uint64_t)gridDim.x;
  const std::uint64_t tid =
      (std::uint64_t)blockIdx.x * (std::uint64_t)blockDim.x +
      (std::uint64_t)threadIdx.x;
  for (std::uint64_t i = tid; i < total; i += nthreads) {
    const float4 v = bufs[i / n4_per_buf][i % n4_per_buf];
    acc += v.x + v.y + v.z + v.w;
  }
  __shared__ float sh[256];
  const int li = threadIdx.x;
  sh[li] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (li < s)
      sh[li] += sh[li + s];
    __syncthreads();
  }
  if (li == 0)
    out[blockIdx.x] = sh[0];
}

int TimeRot(const char* name, std::uint64_t bytes_per_rep, int blocks,
            const std::vector<int>& thread_cfgs, const float4* const* bufs,
            int nbuf, std::uint64_t n4_per_buf, float* d_out) {
  double best = 0.0;
  for (int threads : thread_cfgs) {
    for (int i = 0; i < 5; ++i) {
      kReadRot<<<blocks, threads>>>(bufs, nbuf, n4_per_buf, d_out);
    }
    RB_REQUIRE_HIP(hipDeviceSynchronize());
    hipEvent_t start = nullptr, stop = nullptr;
    RB_REQUIRE_HIP(hipEventCreate(&start));
    RB_REQUIRE_HIP(hipEventCreate(&stop));
    std::vector<double> gbps;
    for (int run = 0; run < 5; ++run) {
      RB_REQUIRE_HIP(hipEventRecord(start, nullptr));
      for (int i = 0; i < 200; ++i) {
        kReadRot<<<blocks, threads>>>(bufs, nbuf, n4_per_buf, d_out);
      }
      RB_REQUIRE_HIP(hipEventRecord(stop, nullptr));
      RB_REQUIRE_HIP(hipEventSynchronize(stop));
      float ms = 0.0f;
      RB_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
      gbps.push_back((double)bytes_per_rep * 200.0 / ((double)ms / 1000.0) /
                     1e9);
    }
    RB_REQUIRE_HIP(hipEventDestroy(start));
    RB_REQUIRE_HIP(hipEventDestroy(stop));
    std::sort(gbps.begin(), gbps.end());
    const double med = gbps[2];
    if (med > best)
      best = med;
    std::printf(
        "READBW case=%s blocks=%d threads=%d reps=200 runs=5 "
        "gbps_med=%.1f gbps_min=%.1f gbps_max=%.1f\n",
        name, blocks, threads, med, gbps.front(), gbps.back());
    std::fflush(stdout);
  }
  std::printf("READBW-BEST case=%s gbps=%.1f\n", name, best);
  std::fflush(stdout);
  return 0;
}

int TimeCase(const char* name, std::uint64_t bytes_per_rep, int blocks,
             const std::vector<int>& thread_cfgs,
             void* launch_fn_ctx,  // opaque: 0 = contig, 1 = split
             const float4* cbuf, std::uint64_t c_n4, const float4** sbufs,
             std::uint64_t s_n4, float* d_out) {
  (void)launch_fn_ctx;
  double best = 0.0;
  for (int threads : thread_cfgs) {
    // Warmup.
    for (int i = 0; i < 5; ++i) {
      if (cbuf != nullptr) {
        kReadContig<<<blocks, threads>>>(cbuf, c_n4, d_out);
      } else {
        kReadSplit<<<blocks, threads>>>(sbufs[0], sbufs[1], sbufs[2], sbufs[3],
                                        sbufs[4], sbufs[5], sbufs[6], sbufs[7],
                                        s_n4, d_out);
      }
    }
    RB_REQUIRE_HIP(hipDeviceSynchronize());
    hipEvent_t start = nullptr, stop = nullptr;
    RB_REQUIRE_HIP(hipEventCreate(&start));
    RB_REQUIRE_HIP(hipEventCreate(&stop));
    std::vector<double> gbps;
    for (int run = 0; run < 5; ++run) {
      RB_REQUIRE_HIP(hipEventRecord(start, nullptr));
      for (int i = 0; i < 200; ++i) {
        if (cbuf != nullptr) {
          kReadContig<<<blocks, threads>>>(cbuf, c_n4, d_out);
        } else {
          kReadSplit<<<blocks, threads>>>(sbufs[0], sbufs[1], sbufs[2],
                                          sbufs[3], sbufs[4], sbufs[5],
                                          sbufs[6], sbufs[7], s_n4, d_out);
        }
      }
      RB_REQUIRE_HIP(hipEventRecord(stop, nullptr));
      RB_REQUIRE_HIP(hipEventSynchronize(stop));
      float ms = 0.0f;
      RB_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
      gbps.push_back((double)bytes_per_rep * 200.0 / ((double)ms / 1000.0) /
                     1e9);
    }
    RB_REQUIRE_HIP(hipEventDestroy(start));
    RB_REQUIRE_HIP(hipEventDestroy(stop));
    std::sort(gbps.begin(), gbps.end());
    const double med = gbps[2];
    if (med > best)
      best = med;
    std::printf(
        "READBW case=%s blocks=%d threads=%d reps=200 runs=5 "
        "gbps_med=%.1f gbps_min=%.1f gbps_max=%.1f\n",
        name, blocks, threads, med, gbps.front(), gbps.back());
    std::fflush(stdout);
  }
  std::printf("READBW-BEST case=%s gbps=%.1f\n", name, best);
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, const char* const* argv) {
  if (argc != 3) {
    std::fprintf(stderr,
                 "usage: read_bandwidth_bench <contig_bytes> "
                 "<per_expert_bytes>\n");
    std::printf(
        "SKIP: read_bandwidth_bench needs <contig_bytes> "
        "<per_expert_bytes>\n");
    return 77;
  }
  std::uint64_t contig = std::strtoull(argv[1], nullptr, 10);
  std::uint64_t per_expert = std::strtoull(argv[2], nullptr, 10);
  if (contig < 16 || per_expert < 16) {
    std::fprintf(stderr, "FAIL read_bandwidth_bench: sizes too small\n");
    return 1;
  }
  contig = (contig + 15) & ~15ULL;
  per_expert = (per_expert + 15) & ~15ULL;

  int cus = 0;
  RB_REQUIRE_HIP(
      hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
  char name[256] = {0};
  hipDevice_t dev = 0;
  RB_REQUIRE_HIP(hipDeviceGet(&dev, 0));
  RB_REQUIRE_HIP(hipDeviceGetName(name, (int)sizeof(name) - 1, dev));
  const int blocks = 4 * cus;
  std::printf(
      "READBW-CFG device=%s cus=%d blocks=%d contig_bytes=%llu "
      "per_expert_bytes=%llu split_total=%llu\n",
      name, cus, blocks, (unsigned long long)contig,
      (unsigned long long)per_expert, (unsigned long long)per_expert * 8ULL);
  std::fflush(stdout);

  void* cbuf = nullptr;
  RB_REQUIRE_HIP(hipMalloc(&cbuf, (std::size_t)contig));
  RB_REQUIRE_HIP(hipMemset(cbuf, 0xAB, (std::size_t)contig));
  void* sbuf[8] = {nullptr};
  for (int i = 0; i < 8; ++i) {
    RB_REQUIRE_HIP(hipMalloc(&sbuf[i], (std::size_t)per_expert));
    RB_REQUIRE_HIP(hipMemset(sbuf[i], 0xAB, (std::size_t)per_expert));
  }
  float* d_out = nullptr;
  RB_REQUIRE_HIP(hipMalloc(&d_out, (std::size_t)blocks * sizeof(float)));

  // Rotating 1 GiB set (32 x 32 MiB), each buffer read once per
  // pass. Same 3 grid shapes as the cases.
  constexpr std::uint64_t kRotTotal = 1024ULL * 1024ULL * 1024ULL;
  constexpr int kRotN = 32;
  constexpr std::uint64_t kRotEach = kRotTotal / kRotN;
  void* rbuf[kRotN] = {nullptr};
  for (int i = 0; i < kRotN; ++i) {
    RB_REQUIRE_HIP(hipMalloc(&rbuf[i], (std::size_t)kRotEach));
    RB_REQUIRE_HIP(hipMemset(rbuf[i], 0xAB + i, (std::size_t)kRotEach));
  }
  const float4* rbufs[kRotN];
  for (int i = 0; i < kRotN; ++i)
    rbufs[i] = static_cast<const float4*>(rbuf[i]);
  const float4** d_rbufs = nullptr;
  RB_REQUIRE_HIP(
      hipMalloc(&d_rbufs, (std::size_t)kRotN * sizeof(const float4*)));
  RB_REQUIRE_HIP(hipMemcpy(d_rbufs, rbufs,
                           (std::size_t)kRotN * sizeof(const float4*),
                           hipMemcpyHostToDevice));
  const std::vector<int> cfgs = {64, 128, 256};
  const std::uint64_t c_n4 = contig / 16;
  if (TimeCase("contig", contig, blocks, cfgs, nullptr,
               static_cast<const float4*>(cbuf), c_n4, nullptr, 0,
               d_out) != 0) {
    return 1;
  }
  const float4* sp[8];
  for (int i = 0; i < 8; ++i)
    sp[i] = static_cast<const float4*>(sbuf[i]);
  const std::uint64_t s_n4 = per_expert / 16;
  if (TimeCase("split8", per_expert * 8, blocks, cfgs, (void*)1, nullptr, 0, sp,
               s_n4, d_out) != 0) {
    return 1;
  }
  if (TimeRot("rot1g", kRotTotal, blocks, cfgs, d_rbufs, kRotN, kRotEach / 16,
              d_out) != 0) {
    return 1;
  }

  std::vector<float> out(blocks);
  RB_REQUIRE_HIP(hipMemcpy(out.data(), d_out, out.size() * sizeof(float),
                           hipMemcpyDeviceToHost));
  double sum = 0.0;
  for (float v : out)
    sum += v;
  std::printf("READBW-CHECKSUM sum=%.6f blocks=%d\n", sum, blocks);
  std::printf("READBW-DONE\n");
  return 0;
}
