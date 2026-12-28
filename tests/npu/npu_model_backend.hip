// A stand-in for the NPU, loaded in its place with SUPERROC_NPU_PLUGIN. It
// opens no device. Every run takes its buffers in the NPU's own number format
// and order, so everything around the NPU is the code that a real one uses.
//
//   SUPERROC_NPU_MODEL_COMPUTE=1   compute the product on the GPU, with the
//                                  error the NPU was measured to have
//   SUPERROC_NPU_MODEL_RATE=X      a run lasts as long as at X million million
//                                  products per second (0 = no wait)
//   SUPERROC_NPU_MODEL_TRAFFIC=1   four CPU threads move as many bytes as a run
//                                  reads and writes, at the pace of the runs
//   SUPERROC_NPU_MODEL_FAIL=N      submission N fails
//
// Without COMPUTE a result is all zeros: right for measuring time, wrong for
// anything else.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/npu/level_blocks.hpp"
#include "src/npu/npu_backend.hpp"
#include "src/npu/qwen_codecs.hpp"
#include "tests/npu/npu_model_traffic.hpp"

namespace {

using superroc::npu::CodecIndex;
using superroc::npu::LevelRun;
using superroc::npu::NpuRun;
using superroc::npu::RunStatus;

constexpr std::size_t kColumns = 1024;

// The NPU works on 512 rows at a time and reads all weights for each of them.
constexpr std::size_t kRowsAtOnce = 512;

// What the traffic threads read, far larger than the caches.
constexpr int kTrafficThreads = 4;
constexpr std::size_t kTrafficBytes = std::size_t{512} << 20;

__device__ __forceinline__ void DecodeGroup(const std::uint8_t* in,
                                            float* out) {
  const float scale = ldexpf(1.0F, static_cast<int>(in[0]) - 127) / 64.0F;
  for (int i = 0; i < 8; ++i)
    out[i] = static_cast<float>(static_cast<std::int8_t>(in[1 + i])) * scale;
}

__global__ void DecodeInput(const std::uint8_t* groups, float* rows,
                            std::size_t count, std::size_t k, bool weights) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count)
    return;
  const CodecIndex at = weights ? superroc::npu::WeightGroupSource(g, k)
                                : superroc::npu::ActivationGroupSource(g, k);
  // A weight group is eight input values of one output column.
  DecodeGroup(groups + 9 * g, weights ? rows + at.column * k + at.row
                                      : rows + at.row * k + at.column);
}

// The measured error of a run is 0.0100 of the result; one rounding to eight
// bits with a shared exponent is 0.0061 of it. The rest is added here as noise
// that is even over 1.3 steps of the group.
__device__ __forceinline__ float Noise(std::size_t seed) {
  std::uint32_t x = static_cast<std::uint32_t>(seed * 2654435761U + 12345U);
  x ^= x >> 16;
  x *= 0x45D9F3BU;
  x ^= x >> 16;
  return 1.3F * (static_cast<float>(x >> 8) / 16777216.0F - 0.5F);
}

__global__ void EncodeOutput(const float* rows, std::uint8_t* groups,
                             std::size_t count, std::size_t valid_rows,
                             std::uint32_t seed) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count)
    return;
  const CodecIndex at = superroc::npu::OutputGroupSource(g, kColumns);
  std::uint8_t* out = groups + 9 * g;
  if (at.row >= valid_rows) {
    for (int i = 0; i < 9; ++i)
      out[i] = 0;
    return;
  }
  const float* v = rows + at.row * kColumns + at.column;
  std::uint32_t top = 0;
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t e =
        (__builtin_bit_cast(std::uint32_t, v[i]) >> 23) & 0xFFU;
    top = e > top ? e : top;
  }
  const float inverse =
      top >= 7 ? ldexpf(1.0F, 133 - static_cast<int>(top)) : 0.0F;
  out[0] = static_cast<std::uint8_t>(top);
  for (int i = 0; i < 8; ++i) {
    const float q = nearbyintf(v[i] * inverse + Noise(8 * g + i + seed));
    out[1 + i] = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(fminf(fmaxf(q, -128.0F), 127.0F)));
  }
}

// The formats of a run with 4-bit weights (level_stream.hpp). The error of the
// real program is not measured yet: this one has the roundings of its formats.
__device__ __forceinline__ void EncodeTileRow(const float* v,
                                              std::uint8_t* out) {
  std::uint32_t top = 0;
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t e =
        (__builtin_bit_cast(std::uint32_t, v[i]) >> 23) & 0xFFU;
    top = e > top ? e : top;
  }
  const float inverse =
      top >= 7 ? ldexpf(1.0F, 133 - static_cast<int>(top)) : 0.0F;
  out[0] = static_cast<std::uint8_t>(top);
  for (int i = 0; i < 8; ++i)
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
        fminf(fmaxf(nearbyintf(v[i] * inverse), -128.0F), 127.0F)));
}

__device__ __forceinline__ std::size_t TileRow(std::size_t row,
                                               std::size_t column8,
                                               std::size_t columns,
                                               bool joined) {
  return (joined ? superroc::npu::JoinedTileOffset(row / 8, column8, columns)
                 : (row / 8 * (columns / 8) + column8) * 72) +
         row % 8 * 9;
}

__global__ void DecodeLevelInput(const std::uint8_t* tiles, float* rows,
                                 std::size_t count, std::size_t columns,
                                 bool joined) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g < count)
    DecodeGroup(
        tiles + TileRow(g / (columns / 8), g % (columns / 8), columns, joined),
        rows + 8 * g);
}

__global__ void DecodeLevelWeights(const std::uint8_t* blocks, float* rows,
                                   std::size_t count, std::size_t columns) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count)
    return;
  const std::size_t row = g / (columns / 8);
  const std::size_t column = g % (columns / 8) * 8;
  const std::uint8_t* block = blocks + (row / 64 * (columns / 256) * 2 +
                                        column / 256 * 2 + row / 32 % 2) *
                                           superroc::npu::kLevelBlockBytes;
  const std::size_t r = row % 32;
  const std::size_t c = column % 256;
  std::uint16_t scale = 0;
  __builtin_memcpy(&scale, block + (c / 32 * 32 + r) * 2, 2);
  const std::size_t lane = ((c / 8 * 4 + r / 8) * 8 + r % 8) * 8;
  float v[8];
  for (int i = 0; i < 8; ++i) {
    const int code = (block[512 + (lane + i) / 2] >> (4 * (i % 2))) & 15;
    const int bend = (code < 11 ? code : 11) - 3;
    v[i] = static_cast<float>(2 * code - (bend > 0 ? bend : 0) - 10) *
           __builtin_bit_cast(float, static_cast<std::uint32_t>(scale) << 16);
  }
  std::uint8_t group[9];
  EncodeTileRow(v, group);
  DecodeGroup(group, rows + 8 * g);
}

__global__ void WriteLevelRows(const float* rows, std::uint16_t* out,
                               std::size_t count, std::size_t columns,
                               std::size_t pitch) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, rows[i]);
  out[i / columns * pitch + i % columns] =
      static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// silu(gate) * up: 512 columns of up, the same 512 of gate, and so on.
__global__ void WriteLevelJoined(const float* rows, std::uint8_t* tiles,
                                 std::size_t count, std::size_t channels,
                                 std::size_t layout) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count)
    return;
  const std::size_t row = g / (channels / 8);
  const std::size_t channel = g % (channels / 8) * 8;
  const float* up =
      rows + row * 2 * channels + channel / 512 * 1024 + channel % 512;
  float v[8];
  for (int i = 0; i < 8; ++i)
    v[i] = up[i] * up[512 + i] / (1.0F + expf(-up[512 + i]));
  EncodeTileRow(v, tiles + TileRow(row, channel / 8, layout, true));
}

class ModelBackend final : public superroc::npu::NpuBackend {
public:
  ModelBackend() {
    const char* compute = std::getenv("SUPERROC_NPU_MODEL_COMPUTE");
    const char* rate = std::getenv("SUPERROC_NPU_MODEL_RATE");
    const char* traffic = std::getenv("SUPERROC_NPU_MODEL_TRAFFIC");
    compute_ = compute != nullptr && std::strcmp(compute, "1") == 0;
    rate_ = rate != nullptr ? std::atof(rate) : 0.0;
    if (const char* fail = std::getenv("SUPERROC_NPU_MODEL_FAIL"))
      fail_at_ = std::strtoull(fail, nullptr, 10);
    traffic_ = traffic != nullptr && std::strcmp(traffic, "1") == 0;
  }

  ~ModelBackend() override {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    changed_.notify_all();
    if (worker_.joinable())
      worker_.join();
    if (traffic_runs_ != 0)
      std::fprintf(stderr, "stand-in traffic: %.0f MB a run, %zu of %zu late\n",
                   static_cast<double>(moved_) / 1e6 /
                       static_cast<double>(traffic_runs_),
                   late_, traffic_runs_);
    std::free(lines_);
    for (const Buffer& b : buffers_)
      if (b.host != nullptr)
        (void)hipHostFree(b.host);
    for (float* p : {a_, b_, c_})
      (void)hipFree(p);
    for (float* p : outgrown_)
      (void)hipFree(p);
    if (blas_ != nullptr)
      (void)hipblasDestroy(blas_);
    if (stream_ != nullptr)
      (void)hipStreamDestroy(stream_);
  }

  bool OpensDevice() const override { return false; }
  void SetRunTimeout(std::uint32_t) override {}

  bool Open(const std::string&, const std::string& insts,
            std::string* error) override {
    if (!insts.empty() && AddProgram(insts, error) < 0)
      return false;
    // A queue of its own, also when the process may have only one per priority:
    // the engine's queue stands still while it waits for a run.
    if (compute_ &&
        (hipStreamCreateWithPriority(&stream_, 0, -1) != hipSuccess ||
         hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS ||
         hipblasSetStream(blas_, stream_) != HIPBLAS_STATUS_SUCCESS)) {
      *error = "no GPU queue for the stand-in";
      return false;
    }
    std::fprintf(
        stderr,
        "NPU: a stand-in, no device (compute %d, rate %.1f, traffic %d)\n",
        compute_ ? 1 : 0, rate_, traffic_ ? 1 : 0);
    if (traffic_) {
      lines_ = static_cast<char*>(std::aligned_alloc(4096, kTrafficBytes));
      if (lines_ == nullptr) {
        *error = "no memory for the stand-in's traffic";
        return false;
      }
      std::memset(lines_, 1, kTrafficBytes);
    }
    worker_ = std::thread([this] { Loop(); });
    return true;
  }

  int AddProgram(const std::string& insts, std::string* error) override {
    const std::string name = insts.substr(insts.find_last_of('/') + 1);
    Program p;
    if (std::sscanf(name.c_str(), "gemm-%zux%zu.insts", &p.rows, &p.k) != 2) {
      if (error != nullptr)
        *error = "not the name of an instruction stream: " + name;
      return -1;
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    programs_.push_back(p);
    return static_cast<int>(programs_.size()) - 1;
  }

  int AddProgram(const LevelRun& run, std::string* error) override {
    if (superroc::npu::LevelStream(run).empty()) {
      *error = "the NPU has no run of this shape";
      return -1;
    }
    Program p;
    p.rows = run.rows;
    p.k = run.columns;
    p.level = run;
    const std::lock_guard<std::mutex> lock(mutex_);
    programs_.push_back(p);
    return static_cast<int>(programs_.size()) - 1;
  }

  int NewBuffer(std::size_t bytes, std::string* error) override {
    Buffer b;
    if (hipHostMalloc(&b.host, bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(&b.device, b.host, 0) != hipSuccess) {
      if (error != nullptr)
        *error = "no pinned memory";
      return -1;
    }
    std::memset(b.host, 0, bytes);
    const std::lock_guard<std::mutex> lock(mutex_);
    buffers_.push_back(b);
    return static_cast<int>(buffers_.size()) - 1;
  }

  void* Host(int id) const override { return At(id).host; }
  void* Device(int id) const override { return At(id).device; }
  bool FinalizeWeights(int) override { return true; }
  void FreeBuffer(int id) override {
    const std::lock_guard<std::mutex> lock(mutex_);
    Buffer& b = buffers_.at(static_cast<std::size_t>(id));
    if (b.host != nullptr)
      (void)hipHostFree(b.host);
    b = Buffer{};
  }

  bool Submit(void* stream, const NpuRun* runs, int count) override {
    auto* call = new Call{this, {runs, runs + count}, {}};
    ++submitted_;
    return hipLaunchHostFunc(
               static_cast<hipStream_t>(stream),
               [](void* data) {
                 std::unique_ptr<Call> call(static_cast<Call*>(data));
                 ModelBackend& self = *call->self;
                 {
                   const std::lock_guard<std::mutex> lock(self.mutex_);
                   self.queue_.push_back(std::move(*call));
                 }
                 self.changed_.notify_all();
               },
               call) == hipSuccess;
  }

  RunStatus Wait(std::uint64_t ticket, std::uint32_t timeout_ms) override {
    std::unique_lock<std::mutex> lock(mutex_);
    const bool done =
        changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                          [&] { return failed_ || completed_ >= ticket; });
    return failed_ ? RunStatus::Failed
           : done  ? RunStatus::Completed
                   : RunStatus::TimedOut;
  }

  std::uint64_t Ticket() const override { return submitted_; }
  double BusySeconds() const override { return busy_; }

private:
  struct Program {
    std::size_t rows = 0;
    std::size_t k = 0;
    LevelRun level;  // rows 0 = a run with 8-bit weights

    bool Levels() const { return level.rows != 0; }
    // Input values that take part, 1024 weight rows at a time.
    std::size_t Inputs() const {
      return !Levels()          ? k
             : level.steps != 0 ? level.steps * 256
                                : k - level.first_step * 256;
    }
    std::size_t Rounds() const {
      return Levels() ? (level.weight_rows + kColumns - 1) / kColumns : 1;
    }
    double Products() const {
      return static_cast<double>(rows * Inputs()) *
             static_cast<double>(Rounds() * kColumns);
    }
    // Every 512 rows, what a run reads and writes for them.
    std::size_t Blocks() const {
      return (rows + kRowsAtOnce - 1) / kRowsAtOnce;
    }
    std::size_t Read() const {
      const std::size_t input = rows / Blocks() * Inputs() / 8 * 9;
      return Levels() ? Rounds() * (input + superroc::npu::LevelBlocksBytes(
                                                kColumns, Inputs()))
                      : input + kColumns * k / 8 * 9;
    }
    std::size_t Written() const {
      if (!Levels() || level.join)
        return rows / Blocks() * (Levels() ? level.weight_rows / 2 : kColumns) /
               8 * 9;
      return rows / Blocks() * level.weight_rows * 2;
    }
  };
  struct Buffer {
    void* host = nullptr;
    void* device = nullptr;
  };
  struct Call {
    ModelBackend* self;
    std::vector<NpuRun> runs;
    std::vector<Program> programs;
  };

  Buffer At(int id) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return buffers_.at(static_cast<std::size_t>(id));
  }

  void Loop() {
    for (;;) {
      Call call;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty())
          return;
        call = std::move(queue_.front());
        queue_.pop_front();
        for (const NpuRun& run : call.runs)
          call.programs.push_back(
              programs_.at(static_cast<std::size_t>(run.program)));
      }
      const auto start = std::chrono::steady_clock::now();
      const bool ok = Run(call);
      busy_ = busy_ + std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start)
                          .count();
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++completed_;
        failed_ = failed_ || !ok || completed_ == fail_at_;
      }
      changed_.notify_all();
    }
  }

  bool Run(const Call& call) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; compute_ && i < call.runs.size(); ++i)
      if (!(call.programs[i].Levels()
                ? ComputeLevels(call.runs[i], call.programs[i])
                : Compute(call.runs[i], call.programs[i])))
        return false;
    if (rate_ <= 0.0)
      return true;
    // When each run ends.
    std::vector<std::chrono::steady_clock::time_point> ends;
    double seconds = 0;
    for (const Program& p : call.programs) {
      seconds += p.Products() / (rate_ * 1e12);
      ends.push_back(
          start +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(seconds)));
    }
    if (traffic_) {
      std::vector<std::thread> threads;
      threads.reserve(kTrafficThreads);
      for (int t = 0; t < kTrafficThreads; ++t)
        threads.emplace_back([&, t] { Traffic(call, start, ends, t); });
      for (std::thread& t : threads)
        t.join();
      traffic_runs_ += call.runs.size();
    }
    // Asleep until shortly before the end, then awake: a sleep alone ends up to
    // a tenth of a millisecond late.
    std::this_thread::sleep_until(ends.back() - std::chrono::microseconds(150));
    while (std::chrono::steady_clock::now() < ends.back())
      std::this_thread::yield();
    return true;
  }

  // One thread's part of the bytes of every run, each block of rows not before
  // its turn.
  void Traffic(const Call& call, std::chrono::steady_clock::time_point start,
               const std::vector<std::chrono::steady_clock::time_point>& ends,
               int thread) {
    const auto lines = [](std::size_t bytes) {
      return bytes / kTrafficThreads / 64 * 64;
    };
    const std::size_t room = kTrafficBytes / kTrafficThreads;
    std::size_t at = 0;
    std::size_t late = 0;
    std::size_t moved = 0;
    for (std::size_t i = 0; i < call.runs.size(); ++i) {
      const Program& p = call.programs[i];
      const std::size_t blocks = p.Blocks();
      const std::size_t written = lines(p.Written());
      const auto begin = i == 0 ? start : ends[i - 1];
      char* c = static_cast<char*>(At(call.runs[i].result).host) +
                static_cast<std::size_t>(thread) * blocks * written;
      for (std::size_t block = 0; block < blocks; ++block) {
        const auto turn = begin + (ends[i] - begin) * static_cast<int>(block) /
                                      static_cast<int>(blocks);
        while (std::chrono::steady_clock::now() < turn)
          std::this_thread::yield();
        for (std::size_t left = lines(p.Read()); left != 0;) {
          const std::size_t part = std::min(left, room - at);
          superroc::npu::test::ReadLines(
              lines_ + static_cast<std::size_t>(thread) * room + at, part);
          at = (at + part) % room;
          left -= part;
        }
        if (!compute_)
          superroc::npu::test::WriteLines(c + block * written, written);
      }
      moved += blocks * (lines(p.Read()) + written);
      late += std::chrono::steady_clock::now() > ends[i];
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    moved_ += moved;
    if (thread == 0)
      late_ += late;
  }

  // Larger buffers when a run needs them. The old ones stay until the end:
  // hipFree waits for the whole GPU, and the engine's queue waits for this run.
  bool Reserve(std::size_t a_values, std::size_t b_values,
               std::size_t c_values) {
    const auto grow = [this](float** p, std::size_t* size, std::size_t values) {
      if (values <= *size)
        return true;
      if (*p != nullptr)
        outgrown_.push_back(*p);
      *p = nullptr;
      *size = values;
      return hipMalloc(p, values * sizeof(float)) == hipSuccess;
    };
    return grow(&a_, &a_size_, a_values) && grow(&b_, &b_size_, b_values) &&
           grow(&c_, &c_size_, c_values);
  }

  static dim3 Blocks256(std::size_t threads) {
    return dim3(static_cast<unsigned>((threads + 255) / 256));
  }

  // c_ = a_ x b_: `inputs` values from `first` on of rows of `k`.
  bool Multiply(std::size_t rows, std::size_t outputs, std::size_t k,
                std::size_t first, std::size_t inputs) {
    const float one = 1.0F;
    const float zero = 0.0F;
    const int n = static_cast<int>(outputs);
    const int stride = static_cast<int>(k);
    return hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, n,
                        static_cast<int>(rows), static_cast<int>(inputs), &one,
                        b_ + first, stride, a_ + first, stride, &zero, c_,
                        n) == HIPBLAS_STATUS_SUCCESS;
  }

  bool ComputeLevels(const NpuRun& run, const Program& p) {
    const LevelRun& l = p.level;
    const std::size_t a_values = l.rows * l.columns;
    const std::size_t b_values = l.weight_rows * l.columns;
    const std::size_t c_values = l.rows * l.weight_rows;
    if (!Reserve(a_values, b_values, c_values))
      return false;
    DecodeLevelInput<<<Blocks256(a_values / 8), 256, 0, stream_>>>(
        static_cast<const std::uint8_t*>(At(run.input).device), a_,
        a_values / 8, l.columns, l.joined_input);
    DecodeLevelWeights<<<Blocks256(b_values / 8), 256, 0, stream_>>>(
        static_cast<const std::uint8_t*>(At(run.weights).device) +
            l.weight_offset,
        b_, b_values / 8, l.columns);
    if (!Multiply(l.rows, l.weight_rows, l.columns, l.first_step * 256,
                  p.Inputs()))
      return false;
    void* result = At(run.result).device;
    if (l.join) {
      WriteLevelJoined<<<Blocks256(c_values / 16), 256, 0, stream_>>>(
          c_, static_cast<std::uint8_t*>(result), c_values / 16,
          l.weight_rows / 2,
          l.result_pitch == 0 ? l.weight_rows / 2 : l.result_pitch);
    } else {
      WriteLevelRows<<<Blocks256(c_values), 256, 0, stream_>>>(
          c_, static_cast<std::uint16_t*>(result), c_values, l.weight_rows,
          l.result_pitch == 0 ? l.weight_rows : l.result_pitch);
    }
    return hipStreamSynchronize(stream_) == hipSuccess &&
           hipGetLastError() == hipSuccess;
  }

  bool Compute(const NpuRun& run, const Program& p) {
    const std::size_t a_values = p.rows * p.k;
    const std::size_t b_values = kColumns * p.k;
    const std::size_t c_values = p.rows * kColumns;
    if (!Reserve(a_values, b_values, c_values))
      return false;
    DecodeInput<<<Blocks256(a_values / 8), 256, 0, stream_>>>(
        static_cast<const std::uint8_t*>(At(run.input).device), a_,
        a_values / 8, p.k, false);
    DecodeInput<<<Blocks256(b_values / 8), 256, 0, stream_>>>(
        static_cast<const std::uint8_t*>(At(run.weights).device), b_,
        b_values / 8, p.k, true);
    if (!Multiply(p.rows, kColumns, p.k, 0, p.k))
      return false;
    const std::size_t c_groups =
        superroc::npu::EncodedOutputRows(p.rows) * kColumns / 8;
    EncodeOutput<<<Blocks256(c_groups), 256, 0, stream_>>>(
        c_, static_cast<std::uint8_t*>(At(run.result).device), c_groups, p.rows,
        static_cast<std::uint32_t>(run.result) * 7919U);
    return hipStreamSynchronize(stream_) == hipSuccess &&
           hipGetLastError() == hipSuccess;
  }

  bool compute_ = false;
  bool traffic_ = false;
  char* lines_ = nullptr;
  std::size_t traffic_runs_ = 0;
  std::size_t moved_ = 0;
  std::size_t late_ = 0;
  double rate_ = 0.0;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Call> queue_;
  std::vector<Program> programs_;
  std::vector<Buffer> buffers_;
  std::atomic<std::uint64_t> submitted_{0};
  std::atomic<double> busy_{0.0};
  std::uint64_t completed_ = 0;
  std::uint64_t fail_at_ = 0;
  bool stop_ = false;
  bool failed_ = false;
  std::thread worker_;
  hipStream_t stream_ = nullptr;
  hipblasHandle_t blas_ = nullptr;
  float* a_ = nullptr;
  float* b_ = nullptr;
  float* c_ = nullptr;
  std::size_t a_size_ = 0;
  std::size_t b_size_ = 0;
  std::size_t c_size_ = 0;
  std::vector<float*> outgrown_;
};

}  // namespace

extern "C" __attribute__((visibility("default"))) int
superroc_npu_plugin_abi() {
  return superroc::npu::kNpuPluginAbi;
}

extern "C" __attribute__((visibility("default"))) superroc::npu::NpuBackend*
superroc_npu_create_backend(int abi) {
  return abi == superroc::npu::kNpuPluginAbi ? new ModelBackend() : nullptr;
}
