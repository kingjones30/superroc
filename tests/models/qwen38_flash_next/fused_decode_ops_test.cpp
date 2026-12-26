#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4mix62_api.hpp"
#include "tests/testing/step_set.hpp"

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

template<typename T>
struct Buf {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Buf(std::size_t count) : n(count) {
    void* a = nullptr;
    CheckHip(hipMalloc(&a, count * sizeof(T)), "hipMalloc");
    p = static_cast<T*>(a);
  }
  ~Buf() {
    if (p)
      hipFree(p);
  }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  std::size_t bytes() const { return n * sizeof(T); }
};

template<typename T>
void Up(Buf<T>& d, const std::vector<T>& h) {
  CheckHip(
      hipMemcpy(d.p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
      "upload");
}
template<typename T>
std::vector<T> Down(Buf<T>& d, std::size_t count) {
  std::vector<T> h(count);
  CheckHip(hipMemcpy(h.data(), d.p, count * sizeof(T), hipMemcpyDeviceToHost),
           "download");
  return h;
}
template<typename T>
bool Same(Buf<T>& a, Buf<T>& b, std::size_t count) {
  auto x = Down(a, count);
  auto y = Down(b, count);
  return std::memcmp(x.data(), y.data(), count * sizeof(T)) == 0;
}
template<typename T>
void Fill(Buf<T>& d, int byte = 0xA5) {
  CheckHip(hipMemset(d.p, byte, d.bytes()), "memset");
}

std::vector<float> Rand(std::size_t count, std::uint32_t seed, float lo,
                        float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (auto& x : v)
    x = dist(rng);
  return v;
}

// ---- F3 geometry ----
constexpr std::uint32_t kKH = 16, kVH = 32, kD = 128, kChan = 8192;
constexpr float kEps = 1e-6f;

struct GdnIo {
  Buf<float> conv_state{3 * kChan}, scratch{(8 + 4) * kChan}, qn{8 * kKH * kD},
      kn{8 * kKH * kD}, raw{8 * kVH * kD}, state{kVH * kD * kD},
      state_out{kVH * kD * kD}, out{8 * kVH * kD};
  Buf<std::uint8_t> out_q8{(8 * kVH * kD / 32) * 36};
  Buf<unsigned> arrivals{32};
  std::vector<Buf<float>*> conv_snaps, state_snaps;
  std::vector<std::unique_ptr<Buf<float>>> snap_store;
  q::RollbackRows conv_rows{}, state_rows{};
  GdnIo() {
    CheckHip(hipMemset(arrivals.p, 0, arrivals.bytes()), "arrivals zero");
    constexpr std::size_t conv_row = 3 * kChan;
    const std::size_t state_row = q::GdnRollbackRowFloats(0, kKH, kVH, kD);
    for (int i = 0; i < 7; ++i) {
      auto c = std::make_unique<Buf<float>>(conv_row);
      auto s = std::make_unique<Buf<float>>(state_row);
      conv_rows.rows[i] = c->p;
      state_rows.rows[i] = s->p;
      snap_store.push_back(std::move(c));
      snap_store.push_back(std::move(s));
    }
  }
  void Reset(const std::vector<float>& conv0, const std::vector<float>& st0) {
    Up(conv_state, conv0);
    Up(state, st0);
    Fill(scratch);
    Fill(qn);
    Fill(kn);
    Fill(raw);
    Fill(state_out);
    Fill(out);
    Fill(out_q8);
    for (auto& up : snap_store)
      Fill(*up);
  }
};

int GdnCases(int* total) {
  int fails = 0;
  *total = 0;
  Buf<float> qkv{8 * kChan}, z{8 * kVH * kD}, ab{8 * 2 * kVH}, cw{kChan * 4},
      a{kVH}, dt{kVH}, nw{kD};
  GdnIo old_io, new_io, one_io;
  for (std::uint32_t seed = 1; seed <= 20; ++seed) {
    for (std::uint32_t n = 1; n <= 8; ++n) {
      const std::uint32_t s = seed * 131 + n;
      Up(qkv, Rand(8 * kChan, s + 1, -1, 1));
      Up(z, Rand(8 * kVH * kD, s + 2, -2, 2));
      Up(ab, Rand(8 * 2 * kVH, s + 3, -2, 2));
      Up(cw, Rand(kChan * 4, s + 4, -0.5f, 0.5f));
      Up(a, Rand(kVH, s + 5, -2, -0.1f));
      Up(dt, Rand(kVH, s + 6, 0, 1));
      Up(nw, Rand(kD, s + 7, 0.5f, 1.5f));
      const auto conv0 = Rand(3 * kChan, s + 8, -1, 1);
      const auto st0 = Rand(kVH * kD * kD, s + 9, -0.1f, 0.1f);
      auto run_old = [&] {
        old_io.Reset(conv0, st0);
        q::GatedDeltaNet(qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p,
                         nw.p, old_io.conv_state.p, old_io.scratch.p,
                         old_io.qn.p, old_io.kn.p, old_io.raw.p, old_io.state.p,
                         old_io.out.p, nullptr, old_io.state_rows,
                         old_io.conv_rows, n, kKH, kVH, kD, 4, false, false,
                         kEps, nullptr, nullptr, {}, 0, old_io.out_q8.p, {},
                         nullptr, nullptr, old_io.state_out.p);
        CheckHip(hipDeviceSynchronize(), "old gdn");
      };
      auto run_new = [&](GdnIo& io, bool one) {
        io.Reset(conv0, st0);
        const bool ok =
            one ? q::GatedDeltaNetFusedDecodeOneLaunch(
                      qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p, nw.p,
                      io.conv_state.p, io.state.p, io.out.p, io.out_q8.p,
                      io.state_rows, io.conv_rows, n, kEps, nullptr,
                      io.state_out.p)
                : q::GatedDeltaNetFusedDecode(
                      qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p, nw.p,
                      io.conv_state.p, io.scratch.p, io.qn.p, io.kn.p, io.raw.p,
                      io.state.p, io.out.p, io.out_q8.p, io.state_rows,
                      io.conv_rows, n, kEps, nullptr, io.arrivals.p,
                      io.state_out.p);
        if (!ok)
          throw std::runtime_error("fused gdn declined");
        CheckHip(hipDeviceSynchronize(), "new gdn");
      };
      auto compare = [&](GdnIo& x, const char* tag, bool one = false) {
        ++*total;
        bool ok = Same(old_io.out, x.out, n * kVH * kD) &&
                  Same(old_io.out_q8, x.out_q8, (n * kVH * kD / 32) * 36) &&
                  // One launch keeps the intermediate rows to itself.
                  (one || (Same(old_io.scratch, x.scratch, n * kChan) &&
                           Same(old_io.qn, x.qn, n * kKH * kD) &&
                           Same(old_io.kn, x.kn, n * kKH * kD) &&
                           Same(old_io.raw, x.raw, n * kVH * kD))) &&
                  Same(old_io.conv_state, x.conv_state, 3 * kChan) &&
                  Same(old_io.state, x.state, kVH * kD * kD) &&
                  Same(old_io.state_out, x.state_out, kVH * kD * kD);
        for (std::size_t i = 0; i + 1 < n; ++i) {
          // snap_store interleaves conv/state buffers per prefix row.
          ok = ok &&
               Same(*old_io.snap_store[2 * i], *x.snap_store[2 * i],
                    3 * kChan) &&
               Same(*old_io.snap_store[2 * i + 1], *x.snap_store[2 * i + 1],
                    q::GdnRollbackRowFloats(0, kKH, kVH, kD));
        }
        if (!ok) {
          ++fails;
          std::fprintf(stderr, "F3 %s mismatch seed=%u rows=%u\n", tag, seed,
                       n);
        }
      };
      run_old();
      run_new(new_io, false);
      compare(new_io, "two-launch");
      run_new(one_io, true);
      compare(one_io, "one-launch", true);
    }
  }
  return fails;
}

// ---- F4 geometry ----
constexpr std::uint32_t kHidden = 2048, kStreams = 4, kGateStride = 257;

struct MoeIo {
  Buf<float> res{8 * kStreams * kHidden}, xn{8 * kStreams * kHidden},
      block{8 * kHidden};
  Buf<std::uint8_t> q8{(8 * kStreams * kHidden / 32) * 36};
  void Reset(const std::vector<float>& r0) {
    Up(res, r0);
    Fill(xn);
    Fill(block);
    Fill(q8);
  }
};

int MoeCases(int* total) {
  int fails = 0;
  *total = 0;
  Buf<float> down{8 * 8 * kHidden}, weights{8 * 8}, shared{8 * kHidden},
      gate{8 * kGateStride}, inject{8 * kStreams * 8},
      gamma{kStreams * kHidden};
  MoeIo norm_old, norm_new, hc_old, hc_new;
  for (std::uint32_t seed = 1; seed <= 20; ++seed) {
    for (std::uint32_t n = 1; n <= 8; ++n) {
      const std::uint32_t s = seed * 197 + n;
      Up(down, Rand(8 * 8 * kHidden, s + 1, -1, 1));
      Up(weights, Rand(8 * 8, s + 2, 0, 1));
      Up(shared, Rand(8 * kHidden, s + 3, -1, 1));
      Up(gate, Rand(8 * kGateStride, s + 4, -3, 3));
      Up(inject, Rand(8 * kStreams * 8, s + 5, -0.5f, 0.5f));
      Up(gamma, Rand(kStreams * kHidden, s + 6, 0.5f, 1.5f));
      const auto r0 = Rand(8 * kStreams * kHidden, s + 7, -1, 1);
      auto epilogue = [&](MoeIo& io) {
        q::MoeEpilogue(down.p, weights.p, shared.p, gate.p + 256, kGateStride,
                       io.block.p, n, 8, kHidden, nullptr);
      };
      // Norm62 route: MoeEpilogue -> Q4Norm62(moe=false).
      norm_old.Reset(r0);
      norm_new.Reset(r0);
      epilogue(norm_old);
      if (!q::Q4Norm62(norm_old.res.p, norm_old.block.p, inject.p, gamma.p,
                       norm_old.xn.p, norm_old.q8.p, kEps, nullptr, nullptr,
                       false, n, nullptr))
        throw std::runtime_error("old Q4Norm62 declined");
      if (!q::Q4Norm62Moe8(norm_new.res.p, down.p, weights.p, inject.p, gamma.p,
                           norm_new.xn.p, norm_new.q8.p, kEps, shared.p,
                           gate.p + 256, kGateStride, n, nullptr))
        throw std::runtime_error("Q4Norm62Moe8 declined");
      CheckHip(hipDeviceSynchronize(), "moe norm");
      ++*total;
      if (!Same(norm_old.res, norm_new.res, n * kStreams * kHidden) ||
          !Same(norm_old.xn, norm_new.xn, n * kStreams * kHidden) ||
          !Same(norm_old.q8, norm_new.q8, (n * kStreams * kHidden / 32) * 36)) {
        ++fails;
        std::fprintf(stderr, "F4 norm mismatch seed=%u rows=%u\n", seed, n);
      }
      // HcCombine route: MoeEpilogue -> HcCombineQ8_1.
      hc_old.Reset(r0);
      hc_new.Reset(r0);
      epilogue(hc_old);
      if (!q::HcCombineQ8_1(hc_old.res.p, hc_old.block.p, inject.p, 8, gamma.p,
                            hc_old.xn.p, hc_old.q8.p, n, kHidden, kStreams,
                            kEps, nullptr))
        throw std::runtime_error("old HcCombineQ8_1 declined");
      q::HcCombineMoe8Q8_1(hc_new.res.p, down.p, weights.p, shared.p,
                           gate.p + 256, kGateStride, inject.p, 8, gamma.p,
                           hc_new.xn.p, hc_new.q8.p, n, kHidden, kStreams, kEps,
                           nullptr);
      CheckHip(hipDeviceSynchronize(), "moe hc");
      ++*total;
      if (!Same(hc_old.res, hc_new.res, n * kStreams * kHidden) ||
          !Same(hc_old.xn, hc_new.xn, n * kStreams * kHidden) ||
          !Same(hc_old.q8, hc_new.q8, (n * kStreams * kHidden / 32) * 36)) {
        ++fails;
        std::fprintf(stderr, "F4 hc mismatch seed=%u rows=%u\n", seed, n);
      }
    }
  }
  return fails;
}

struct Graph {
  hipGraphExec_t exec = nullptr;
  hipStream_t stream = nullptr;
  template<typename F>
  void Capture(F&& body) {
    CheckHip(hipStreamCreate(&stream), "bench stream");
    CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
             "begin capture");
    body(stream);
    hipGraph_t g = nullptr;
    CheckHip(hipStreamEndCapture(stream, &g), "end capture");
    CheckHip(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
    CheckHip(hipGraphDestroy(g), "graph destroy");
  }
  double MedianUs(int launches) {
    std::vector<double> times;
    for (int i = 0; i < 3; ++i)
      CheckHip(hipGraphLaunch(exec, stream), "warm");
    CheckHip(hipStreamSynchronize(stream), "warm sync");
    for (int i = 0; i < launches; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      CheckHip(hipGraphLaunch(exec, stream), "graph launch");
      CheckHip(hipStreamSynchronize(stream), "graph sync");
      const auto t1 = std::chrono::steady_clock::now();
      times.push_back(
          std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
  }
  ~Graph() {
    if (exec)
      hipGraphExecDestroy(exec);
    if (stream)
      hipStreamDestroy(stream);
  }
};

int Bench() {
  Buf<float> qkv{8 * kChan}, z{8 * kVH * kD}, ab{8 * 2 * kVH}, cw{kChan * 4},
      a{kVH}, dt{kVH}, nw{kD};
  Up(qkv, Rand(8 * kChan, 11, -1, 1));
  Up(z, Rand(8 * kVH * kD, 12, -2, 2));
  Up(ab, Rand(8 * 2 * kVH, 13, -2, 2));
  Up(cw, Rand(kChan * 4, 14, -0.5f, 0.5f));
  Up(a, Rand(kVH, 15, -2, -0.1f));
  Up(dt, Rand(kVH, 16, 0, 1));
  Up(nw, Rand(kD, 17, 0.5f, 1.5f));
  GdnIo io;
  Up(io.conv_state, Rand(3 * kChan, 18, -1, 1));
  Up(io.state, Rand(kVH * kD * kD, 19, -0.1f, 0.1f));
  Buf<float> down{8 * 8 * kHidden}, weights{8 * 8}, shared{8 * kHidden},
      gate{8 * kGateStride}, inject{8 * kStreams * 8},
      gamma{kStreams * kHidden};
  Up(down, Rand(8 * 8 * kHidden, 21, -1, 1));
  Up(weights, Rand(64, 22, 0, 1));
  Up(shared, Rand(8 * kHidden, 23, -1, 1));
  Up(gate, Rand(8 * kGateStride, 24, -3, 3));
  Up(inject, Rand(8 * kStreams * 8, 25, -0.5f, 0.5f));
  Up(gamma, Rand(kStreams * kHidden, 26, 0.5f, 1.5f));
  MoeIo mio;
  Up(mio.res, Rand(8 * kStreams * kHidden, 27, -1, 1));
  for (std::uint32_t n : {1u, 2u, 4u, 8u}) {
    Graph gold, gnew, gone;
    gold.Capture([&](hipStream_t st) {
      q::GatedDeltaNet(qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p, nw.p,
                       io.conv_state.p, io.scratch.p, io.qn.p, io.kn.p,
                       io.raw.p, io.state.p, io.out.p, nullptr, {}, {}, n, kKH,
                       kVH, kD, 4, false, false, kEps, st, nullptr, {}, 0,
                       io.out_q8.p);
    });
    gnew.Capture([&](hipStream_t st) {
      q::GatedDeltaNetFusedDecode(
          qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p, nw.p,
          io.conv_state.p, io.scratch.p, io.qn.p, io.kn.p, io.raw.p, io.state.p,
          io.out.p, io.out_q8.p, {}, {}, n, kEps, st, io.arrivals.p);
    });
    gone.Capture([&](hipStream_t st) {
      q::GatedDeltaNetFusedDecodeOneLaunch(
          qkv.p, kChan, z.p, kVH * kD, ab.p, cw.p, a.p, dt.p, nw.p,
          io.conv_state.p, io.state.p, io.out.p, io.out_q8.p, {}, {}, n, kEps,
          st);
    });
    std::printf("F3 bench rows=%u old=%.3f new2=%.3f new1=%.3f us\n", n,
                gold.MedianUs(200), gnew.MedianUs(200), gone.MedianUs(200));
    Graph mold, mnew, hold, hnew;
    mold.Capture([&](hipStream_t st) {
      q::MoeEpilogue(down.p, weights.p, shared.p, gate.p + 256, kGateStride,
                     mio.block.p, n, 8, kHidden, st);
      q::Q4Norm62(mio.res.p, mio.block.p, inject.p, gamma.p, mio.xn.p, mio.q8.p,
                  kEps, nullptr, nullptr, false, n, st);
    });
    mnew.Capture([&](hipStream_t st) {
      q::Q4Norm62Moe8(mio.res.p, down.p, weights.p, inject.p, gamma.p, mio.xn.p,
                      mio.q8.p, kEps, shared.p, gate.p + 256, kGateStride, n,
                      st);
    });
    hold.Capture([&](hipStream_t st) {
      q::MoeEpilogue(down.p, weights.p, shared.p, gate.p + 256, kGateStride,
                     mio.block.p, n, 8, kHidden, st);
      q::HcCombineQ8_1(mio.res.p, mio.block.p, inject.p, 8, gamma.p, mio.xn.p,
                       mio.q8.p, n, kHidden, kStreams, kEps, st);
    });
    hnew.Capture([&](hipStream_t st) {
      q::HcCombineMoe8Q8_1(mio.res.p, down.p, weights.p, shared.p, gate.p + 256,
                           kGateStride, inject.p, 8, gamma.p, mio.xn.p,
                           mio.q8.p, n, kHidden, kStreams, kEps, st);
    });
    std::printf(
        "F4 bench rows=%u norm_old=%.3f norm_new=%.3f hc_old=%.3f "
        "hc_new=%.3f us\n",
        n, mold.MedianUs(200), mnew.MedianUs(200), hold.MedianUs(200),
        hnew.MedianUs(200));
  }
  return 0;
}

// ---- Soak ----
// Two inputs take turns on the same output buffers for many launches, so a
// launch that reads a neighbour's result too early finds the other input's.
struct Part {
  const void* p;
  std::size_t bytes;
};

template<typename Launch>
int Soak(const char* name, int rounds, const std::vector<Part>& parts,
         Launch&& launch) {
  constexpr int kRing = 64;
  std::size_t bytes = 0;
  for (const Part& part : parts)
    bytes += part.bytes;
  Buf<std::uint8_t> ring(bytes * kRing);
  std::vector<std::uint8_t> want[2], host;
  const auto run = [&](int which, int slot) {
    launch(which);
    std::size_t at = bytes * slot;
    for (const Part& part : parts) {
      CheckHip(hipMemcpyAsync(ring.p + at, part.p, part.bytes,
                              hipMemcpyDeviceToDevice, nullptr),
               "ring copy");
      at += part.bytes;
    }
  };
  for (int which = 0; which < 2; ++which) {
    run(which, 0);
    CheckHip(hipDeviceSynchronize(), "soak reference");
    want[which] = Down(ring, bytes);
  }
  int bad = 0;
  for (int r = 0; r < rounds; ++r) {
    for (int i = 0; i < kRing; ++i)
      run(i & 1, i);
    CheckHip(hipDeviceSynchronize(), "soak");
    host = Down(ring, bytes * kRing);
    for (int i = 0; i < kRing; ++i) {
      const auto* got = host.data() + bytes * i;
      const auto& ref = want[i & 1];
      if (std::memcmp(got, ref.data(), bytes) == 0)
        continue;
      std::size_t at = 0, count = 0, first = bytes;
      for (std::size_t b = 0; b < bytes; b += 4)
        if (std::memcmp(got + b, ref.data() + b, 4) != 0) {
          first = std::min(first, b);
          ++count;
        }
      std::size_t part = 0;
      for (at = first; at >= parts[part].bytes; ++part)
        at -= parts[part].bytes;
      if (++bad <= 6)
        std::printf("  %s launch %d: %zu words differ, part %zu word %zu\n",
                    name, r * kRing + i, count, part, at / 4);
    }
  }
  std::printf("soak %-22s %7d launches %d wrong\n", name, rounds * kRing, bad);
  std::fflush(stdout);
  return bad;
}

/// `only`: "" for every form, or the form to run.
int SoakAll(int rounds, const std::string& only) {
  int bad = 0;
  std::vector<std::unique_ptr<Buf<float>>> store;
  const auto in = [&](std::size_t count, std::uint32_t seed, float lo,
                      float hi) {
    store.push_back(std::make_unique<Buf<float>>(count));
    Up(*store.back(), Rand(count, seed, lo, hi));
    return store.back()->p;
  };
  float *qkv[2], *z[2], *ab[2], *conv0[2], *st0[2], *down[2], *res0[2];
  for (int w = 0; w < 2; ++w) {
    const std::uint32_t s = 900 + 50 * w;
    qkv[w] = in(8 * kChan, s, -1, 1);
    z[w] = in(8 * kVH * kD, s + 1, -2, 2);
    ab[w] = in(8 * 2 * kVH, s + 2, -2, 2);
    conv0[w] = in(3 * kChan, s + 3, -1, 1);
    st0[w] = in(kVH * kD * kD, s + 4, -0.1f, 0.1f);
    down[w] = in(8 * 8 * kHidden, s + 5, -1, 1);
    res0[w] = in(8 * kStreams * kHidden, s + 6, -1, 1);
  }
  float* cw = in(kChan * 4, 31, -0.5f, 0.5f);
  float* a = in(kVH, 32, -2, -0.1f);
  float* dt = in(kVH, 33, 0, 1);
  float* nw = in(kD, 34, 0.5f, 1.5f);
  float* weights = in(64, 35, 0, 1);
  float* shared = in(8 * kHidden, 36, -1, 1);
  float* gate = in(8 * kGateStride, 37, -3, 3);
  float* inject = in(8 * kStreams * 8, 38, -0.5f, 0.5f);
  float* gamma = in(kStreams * kHidden, 39, 0.5f, 1.5f);
  const auto copy = [](float* to, const float* from, std::size_t count) {
    CheckHip(hipMemcpyAsync(to, from, count * sizeof(float),
                            hipMemcpyDeviceToDevice, nullptr),
             "reset copy");
  };
  GdnIo io;
  MoeIo mio;
  for (const std::uint32_t n : {1U, 2U, 3U, 4U, 5U, 6U, 8U}) {
    const std::vector<Part> gdn{
        {io.out.p, n * kVH * kD * sizeof(float)},
        {io.out_q8.p, (n * kVH * kD / 32) * std::size_t{36}},
        {io.conv_state.p, 3 * kChan * sizeof(float)},
        {io.state_out.p, kVH * kD * kD * sizeof(float)}};
    const auto run = [&](int form, int w) {
      copy(io.conv_state.p, conv0[w], 3 * kChan);
      if (form == 0)
        q::GatedDeltaNet(qkv[w], kChan, z[w], kVH * kD, ab[w], cw, a, dt, nw,
                         io.conv_state.p, io.scratch.p, io.qn.p, io.kn.p,
                         io.raw.p, st0[w], io.out.p, nullptr, io.state_rows,
                         io.conv_rows, n, kKH, kVH, kD, 4, false, false, kEps,
                         nullptr, nullptr, {}, 0, io.out_q8.p, {}, nullptr,
                         nullptr, io.state_out.p);
      else if (form == 1)
        q::GatedDeltaNetFusedDecodeOneLaunch(
            qkv[w], kChan, z[w], kVH * kD, ab[w], cw, a, dt, nw,
            io.conv_state.p, st0[w], io.out.p, io.out_q8.p, io.state_rows,
            io.conv_rows, n, kEps, nullptr, io.state_out.p);
      else
        q::GatedDeltaNetFusedDecode(
            qkv[w], kChan, z[w], kVH * kD, ab[w], cw, a, dt, nw,
            io.conv_state.p, io.scratch.p, io.qn.p, io.kn.p, io.raw.p, st0[w],
            io.out.p, io.out_q8.p, io.state_rows, io.conv_rows, n, kEps,
            nullptr, io.arrivals.p, io.state_out.p);
    };
    const std::string rows = " rows " + std::to_string(n);
    const char* const forms[] = {"separate", "one launch", "two launches"};
    for (int form = 0; form < 3; ++form)
      if (only.empty() || only == forms[form])
        bad += Soak((forms[form] + rows).c_str(), rounds, gdn,
                    [&](int w) { run(form, w); });
    if (!only.empty() && only != "combine")
      continue;
    const std::vector<Part> moe{
        {mio.res.p, n * kStreams * kHidden * sizeof(float)},
        {mio.xn.p, n * kStreams * kHidden * sizeof(float)},
        {mio.q8.p, (n * kStreams * kHidden / 32) * std::size_t{36}}};
    bad += Soak(("combine" + rows).c_str(), rounds, moe, [&](int w) {
      copy(mio.res.p, res0[w], n * kStreams * kHidden);
      q::Q4Norm62Moe8(mio.res.p, down[w], weights, inject, gamma, mio.xn.p,
                      mio.q8.p, kEps, shared, gate + 256, kGateStride, n,
                      nullptr);
    });
  }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    // The plain decode launches are the reference here; recipe-only fused
    // routes that GatedDeltaNet might otherwise select stay off, and the
    // Norm62 combine route is on for its old launch.
    unsetenv("SUPERROC_Q4_SHORT82");
    unsetenv("SUPERROC_FN_FUSE30");
    unsetenv("SUPERROC_Q4_GDN76");
    setenv("SUPERROC_Q4_MIX62", "2", 1);
    if (argc > 1 && std::string(argv[1]) == "bench")
      return Bench();
    if (argc > 1 && std::string(argv[1]) == "soak")
      return SoakAll(argc > 2 ? std::atoi(argv[2]) : 100,
                     argc > 3 ? argv[3] : "") == 0
                 ? 0
                 : 1;
    int total3 = 0, total4 = 0;
    const int f3 = GdnCases(&total3);
    const int f4 = MoeCases(&total4);
    std::printf("F3 bit-equal %d/%d cases\n", total3 - f3, total3);
    std::printf("F4 bit-equal %d/%d cases\n", total4 - f4, total4);
    return (f3 || f4) ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
