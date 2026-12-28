#include <dlfcn.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/detail/direct_queue.hpp"
#include "src/core/hip/direct_step.hpp"

namespace superroc::hip {
namespace step_detail {

/// Small copy: `words` 32-bit words between device pointers.
__global__ void StepCopyKernel(uint32_t* __restrict__ dst,
                               const uint32_t* __restrict__ src,
                               uint64_t words) {
  const uint64_t stride = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
       i += stride)
    dst[i] = src[i];
}

/// Small fill: `words` 32-bit words of one value.
__global__ void StepFillKernel(uint32_t* __restrict__ dst, uint32_t value,
                               uint64_t words) {
  const uint64_t stride = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
       i += stride)
    dst[i] = value;
}

/// Host copy: `bytes` bytes from the argument ring to a device pointer.
__global__ void StepBytesKernel(uint8_t* __restrict__ dst,
                                const uint8_t* __restrict__ src,
                                uint64_t bytes) {
  const uint64_t stride = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < bytes;
       i += stride)
    dst[i] = src[i];
}

constexpr std::size_t kArgRingBytes = 4u << 20;
constexpr std::size_t kListRingBytes = 2u << 20;
constexpr std::size_t kAlign = 64;
constexpr unsigned kCopyBlock = 256;

unsigned CopyBlocks(std::uint64_t words) {
  return static_cast<unsigned>(
      std::clamp<std::uint64_t>((words + kCopyBlock - 1) / kCopyBlock, 1, 512));
}

template<typename T>
T Real(const char* name) {
  return reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
}

using LaunchFn = hipError_t (*)(const void*, dim3, dim3, void**, std::size_t,
                                hipStream_t);
LaunchFn RealLaunch() {
  static const LaunchFn real = Real<LaunchFn>("hipLaunchKernel");
  return real;
}
hipError_t CallRealLaunch(const void* function, dim3 blocks, dim3 block,
                          void** args, std::size_t shared, hipStream_t stream) {
  const auto real = RealLaunch();
  return real != nullptr ? real(function, blocks, block, args, shared, stream)
                         : hipErrorInitializationError;
}

// The library's other calls are resolved the same way at each use site.
template<typename T>
T Load(const char* name) {
  return reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
}

bool StepEnabled() {
  const char* text = core::GetEnv("SUPERROC_DIRECT_STEP");
  return text != nullptr && text[0] == '1' && text[1] == '\0';
}
bool TraceEnabled() {
  const char* text = core::GetEnv("SUPERROC_DIRECT_STEP_TRACE");
  return text != nullptr && text[0] == '1' && text[1] == '\0';
}

/// Rings and kernel cache kept for the thread's lifetime.
struct ThreadRings {
  std::uint8_t* args{nullptr};
  std::uint32_t* list{nullptr};
  detail::Signal signal{};
  bool tried{false};
  bool ok{false};
  bool kernels_tried{false};
  detail::Kernel copy_kernel{};
  detail::Kernel fill_kernel{};
  detail::Kernel bytes_kernel{};
  bool kernels_ok{false};
  /// A list of this thread did not finish: its results must not be read.
  bool failed{false};
  std::unordered_map<const void*, detail::Kernel> kernels;
  std::unordered_set<const void*> unlistable;
  /// Lookups that found no code object yet, by kernel.
  std::unordered_map<const void*, int> missing;

  ~ThreadRings() {
    detail::PoolFree(args);
    detail::PoolFree(list);
    detail::DestroySignal(signal);
  }
  bool Ensure() {
    if (tried)
      return ok;
    tried = true;
    args = static_cast<std::uint8_t*>(detail::PoolAlloc(kArgRingBytes, 0));
    list = static_cast<std::uint32_t*>(
        detail::PoolAlloc(kListRingBytes, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG));
    signal = detail::CreateSignal();
    ok = args != nullptr && list != nullptr && signal.handle != 0;
    return ok;
  }
  // Loads the copy and fill kernels once so a step can list them.
  void EnsureKernels(hipStream_t stream) {
    if (kernels_tried)
      return;
    kernels_tried = true;
    StepCopyKernel<<<1, kCopyBlock, 0, stream>>>(nullptr, nullptr, 0);
    StepFillKernel<<<1, kCopyBlock, 0, stream>>>(nullptr, 0, 0);
    StepBytesKernel<<<1, kCopyBlock, 0, stream>>>(nullptr, nullptr, 0);
    std::string why;
    const auto load = [&](auto* function, detail::Kernel* out) {
      const auto symbol =
          detail::KernelSymbol(reinterpret_cast<const void*>(function), stream);
      return !symbol.empty() && detail::CopyKernel(symbol, out, &why);
    };
    kernels_ok = load(StepCopyKernel, &copy_kernel) &&
                 load(StepFillKernel, &fill_kernel) &&
                 load(StepBytesKernel, &bytes_kernel);
  }
};

thread_local ThreadRings rings;
struct StepState;
thread_local StepState* current_step = nullptr;

struct StepState {
  hipStream_t stream{nullptr};
  bool needs_sync{true};  ///< library work must finish before listing
  bool stream_used{true};
  bool capturing{false};
  bool failed{false};
  detail::ListWriter writer;
  std::size_t arg_at{0};
  std::size_t list_at{0};
  std::size_t piece_launches{0};
  std::size_t next_piece_at{16};
  bool submitted_unwaited{false};
  // Launches of the open piece, kept only to replay on a failed submit.
  struct Record {
    const detail::Kernel* kernel;
    const void* function;
    dim3 blocks;
    dim3 block;
    std::uint32_t shared;
    std::size_t arg_offset;
  };
  std::vector<Record> records;
  // Trace counts.
  std::size_t listed{0};
  std::size_t library{0};
  std::vector<std::string> library_names;
  std::size_t flush_waits{0};
  std::map<std::string, std::size_t> flush_reasons;
  long long encode_us{0};

  void BeginPiece() {
    writer = detail::ListWriter{};
    writer.AcquireSystem();
    piece_launches = 0;
  }
};

hipError_t RealSync(hipStream_t stream) {
  using Fn = hipError_t (*)(hipStream_t);
  static const Fn real = Load<Fn>("hipStreamSynchronize");
  return real != nullptr ? real(stream) : hipErrorInitializationError;
}

/// True while the step's stream is being captured (then every call must
/// go to the library so the graph records it); clears the flag once the
/// capture has ended.
bool StillCapturing(StepState* step) {
  if (!step->capturing)
    return false;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(step->stream, &status) == hipSuccess &&
      status != hipStreamCaptureStatusNone)
    return true;
  step->capturing = false;
  return false;
}

/// Waits until every submitted piece has finished, via a marker piece
/// (pieces carry no completion signal unless their flush waits).
bool WaitSubmitted(StepState* step) {
  if (!step->submitted_unwaited)
    return true;
  detail::ListWriter marker;
  marker.WaitFlush();
  marker.AcquireSystem();
  if (step->list_at + marker.words.size() + 16 >
      kListRingBytes / sizeof(std::uint32_t)) {
    return false;  // cannot happen: pieces keep 16 dwords in reserve
  }
  auto* at = rings.list + step->list_at;
  std::memcpy(at, marker.words.data(),
              marker.words.size() * sizeof(std::uint32_t));
  std::uint8_t packet[64];
  std::uint32_t header = 0;
  detail::ResetSignal(rings.signal);
  detail::BuildVendorPacket(at, marker.words.size(), rings.signal.handle,
                            packet, &header);
  std::string error;
  if (!detail::SubmitVendor(packet, header, &error))
    return false;
  step->list_at += marker.words.size();
  if (!detail::WaitSignal(rings.signal, &error))
    return false;
  step->submitted_unwaited = false;
  return true;
}

/// Replays the open piece through the library after a failed submit;
/// the argument values are already in the ring.
void ReplayPiece(StepState* step) {
  for (const auto& record : step->records) {
    std::vector<void*> params;
    for (const auto& argument : record.kernel->arguments) {
      if (argument.kind.starts_with("hidden_"))
        continue;
      params.push_back(rings.args + record.arg_offset + argument.offset);
    }
    (void)CallRealLaunch(record.function, record.blocks, record.block,
                         params.empty() ? nullptr : params.data(),
                         record.shared, step->stream);
  }
  step->records.clear();
}

/// Copies the open piece into the list ring and starts it with one
/// vendor packet (barrier set, signal only when `wait`).
bool SubmitPiece(StepState* step, bool wait) {
  if (step->piece_launches == 0)
    return true;
  step->writer.WaitFlush();
  // Whoever waits may read the results without the GPU's second-level cache.
  if (wait)
    step->writer.AcquireSystem();
  const std::size_t dwords = kListRingBytes / sizeof(std::uint32_t);
  if (step->list_at + step->writer.words.size() + 16 > dwords) {
    if (!WaitSubmitted(step))
      return false;
    step->list_at = 0;
  }
  auto* at = rings.list + step->list_at;
  std::memcpy(at, step->writer.words.data(),
              step->writer.words.size() * sizeof(std::uint32_t));
  std::uint8_t packet[64];
  std::uint32_t header = 0;
  if (wait)
    detail::ResetSignal(rings.signal);
  detail::BuildVendorPacket(at, step->writer.words.size(),
                            wait ? rings.signal.handle : 0, packet, &header);
  std::string error;
  if (!detail::SubmitVendor(packet, header, &error)) {
    ReplayPiece(step);
    step->BeginPiece();
    step->submitted_unwaited = false;
    return false;
  }
  step->list_at += step->writer.words.size();
  step->records.clear();
  step->BeginPiece();
  if (wait) {
    if (!detail::WaitSignal(rings.signal, &error))
      return false;
    step->submitted_unwaited = false;
  } else {
    step->submitted_unwaited = true;
  }
  return true;
}

/// Submits the open piece; with `wait` also blocks until it is done.
bool Flush(StepState* step, bool wait, const char* reason) {
  bool waited = false;
  if (step->piece_launches != 0) {
    if (!SubmitPiece(step, wait)) {
      step->failed = true;
      rings.failed = true;
      return false;
    }
    waited = wait;
  } else if (wait && step->submitted_unwaited) {
    if (!WaitSubmitted(step)) {
      step->failed = true;
      rings.failed = true;
      return false;
    }
    waited = true;
  }
  if (waited) {
    ++step->flush_waits;
    ++step->flush_reasons[reason];
  }
  return true;
}

/// Encodes one launch into the open piece. `arg_offset` is the launch's
/// argument segment in the ring (already filled by the caller when
/// `pre_filled`), or the segment is filled from `params` here.
bool EncodeLaunch(StepState* step, const detail::Kernel* kernel,
                  const void* function, dim3 blocks, dim3 block,
                  std::uint32_t shared, void* const* params,
                  std::size_t arg_offset, bool pre_filled, bool overlap) {
  const auto began = std::chrono::steady_clock::now();
  const auto saved_words = step->writer.words.size();
  detail::Command command;
  command.kernel = kernel;
  command.blocks = blocks;
  command.block = block;
  command.shared = shared;
  std::string why;
  if (!pre_filled &&
      !detail::WriteArguments(*kernel, blocks, block, shared, params,
                              rings.args + arg_offset, &why)) {
    step->encode_us += std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - began)
                           .count();
    return false;
  }
  if (!overlap && step->piece_launches != 0)
    step->writer.WaitCache();
  const auto kernarg = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(rings.args + arg_offset));
  if (!detail::Listable(command, kernarg, &step->writer)) {
    // Listable's checks run before it writes any register.
    step->writer.words.resize(saved_words);
    step->encode_us += std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - began)
                           .count();
    return false;
  }
  step->records.push_back(
      {kernel, function, blocks, block, shared, arg_offset});
  ++step->piece_launches;
  ++step->listed;
  step->encode_us += std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - began)
                         .count();
  if (step->piece_launches >= step->next_piece_at) {
    step->next_piece_at = 64;
    if (!SubmitPiece(step, false)) {
      step->failed = true;
      rings.failed = true;
    }
  }
  return true;
}

/// Prepares the ring and stream for one listed launch.
bool PrepareListed(StepState* step, std::size_t kernarg_bytes,
                   std::size_t extra_bytes, std::size_t* arg_offset) {
  if (step->failed)
    return false;
  if (step->needs_sync) {
    if (RealSync(step->stream) != hipSuccess)
      return false;
    step->needs_sync = false;
    step->stream_used = false;
  }
  const std::size_t need = (kernarg_bytes + kAlign - 1) / kAlign * kAlign +
                           (extra_bytes + kAlign - 1) / kAlign * kAlign;
  if (need > kArgRingBytes)
    return false;
  if (step->arg_at + need > kArgRingBytes) {
    // Full: everything encoded so far must finish before reuse.
    if (!Flush(step, true, "ring"))
      return false;
    step->arg_at = 0;
    step->list_at = 0;
  }
  *arg_offset = step->arg_at;
  step->arg_at += need;
  return true;
}

/// Lists one launch; false means the caller runs it through the library.
bool AppendListed(StepState* step, const detail::Kernel* kernel,
                  const void* function, dim3 blocks, dim3 block,
                  std::uint32_t shared, void* const* params, bool overlap) {
  std::size_t arg_offset = 0;
  if (!PrepareListed(step, kernel->kernarg, 0, &arg_offset))
    return false;
  if (!EncodeLaunch(step, kernel, function, blocks, block, shared, params,
                    arg_offset, false, overlap)) {
    step->arg_at = arg_offset;  // the segment stays unused
    return false;
  }
  return true;
}

const detail::Kernel* LookupKernel(StepState* step, const void* function,
                                   std::string* name) {
  if (rings.unlistable.contains(function))
    return nullptr;
  const auto it = rings.kernels.find(function);
  if (it != rings.kernels.end()) {
    *name = it->second.symbol;
    return &it->second;
  }
  const auto symbol = detail::KernelSymbol(function, step->stream);
  *name = symbol;
  detail::Kernel kernel;
  std::string why;
  if (symbol.empty() || !detail::CopyKernel(symbol, &kernel, &why)) {
    if (TraceEnabled())
      std::fprintf(stderr, "DIRECT_STEP_LIBRARY %s: %s\n",
                   symbol.empty() ? "no symbol" : symbol.c_str(), why.c_str());
    // HIP loads a code object with the first launch of one of its kernels. The
    // library runs this launch, and the next one finds the kernel.
    constexpr int kLookups = 3;
    if (symbol.empty() || ++rings.missing[function] >= kLookups)
      rings.unlistable.insert(function);
    return nullptr;
  }
  const auto [placed, unused] =
      rings.kernels.emplace(function, std::move(kernel));
  return &placed->second;
}

/// Runs one launch through the library and counts it.
hipError_t LibraryLaunch(StepState* step, const void* function, dim3 blocks,
                         dim3 block, void** args, std::size_t shared,
                         const std::string& name) {
  if (!Flush(step, true, "library"))
    return hipErrorLaunchFailure;
  step->needs_sync = true;
  step->stream_used = true;
  ++step->library;
  if (step->library_names.size() < 3)
    step->library_names.push_back(name);
  return CallRealLaunch(function, blocks, block, args, shared, step->stream);
}

/// Lists a device-to-device word copy; false takes the library path.
bool AppendCopy(StepState* step, void* dst, const void* src,
                std::size_t bytes) {
  if (!rings.kernels_ok)
    return false;
  const std::uint64_t words = bytes / sizeof(std::uint32_t);
  void* dst_arg = dst;
  const void* src_arg = src;
  std::uint64_t words_arg = words;
  void* params[] = {&dst_arg, &src_arg, &words_arg};
  return AppendListed(
      step, &rings.copy_kernel, reinterpret_cast<const void*>(StepCopyKernel),
      dim3(CopyBlocks(words)), dim3(kCopyBlock), 0, params, false);
}

/// Lists a word fill; false takes the library path.
bool AppendFill(StepState* step, void* dst, std::uint32_t value,
                std::size_t bytes) {
  if (!rings.kernels_ok)
    return false;
  const std::uint64_t words = bytes / sizeof(std::uint32_t);
  void* dst_arg = dst;
  std::uint32_t value_arg = value;
  std::uint64_t words_arg = words;
  void* params[] = {&dst_arg, &value_arg, &words_arg};
  return AppendListed(
      step, &rings.fill_kernel, reinterpret_cast<const void*>(StepFillKernel),
      dim3(CopyBlocks(words)), dim3(kCopyBlock), 0, params, false);
}

/// Lists a host-to-device copy of up to 4 KB; the bytes travel in the
/// argument ring and the copy kernel reads them there.
bool AppendHostCopy(StepState* step, void* dst, const void* src,
                    std::size_t bytes) {
  if (!rings.kernels_ok)
    return false;
  const auto& kernel = rings.bytes_kernel;
  std::size_t arg_offset = 0;
  if (!PrepareListed(step, kernel.kernarg, bytes, &arg_offset))
    return false;
  const std::size_t kernarg_offset =
      arg_offset + (bytes + kAlign - 1) / kAlign * kAlign;
  if (bytes != 0)
    std::memcpy(rings.args + arg_offset, src, bytes);
  void* dst_arg = dst;
  const void* src_arg = rings.args + arg_offset;
  std::uint64_t bytes_arg = bytes;
  void* params[] = {&dst_arg, &src_arg, &bytes_arg};
  if (!EncodeLaunch(step, &kernel,
                    reinterpret_cast<const void*>(StepBytesKernel),
                    dim3(CopyBlocks((bytes + 3) / 4)), dim3(kCopyBlock), 0,
                    params, kernarg_offset, false, false)) {
    step->arg_at = arg_offset;
    return false;
  }
  return true;
}

/// Shared tail of a library stream call on the step's stream.
template<typename F>
hipError_t AfterFlush(StepState* step, const char* reason, F&& call) {
  if (!Flush(step, true, reason))
    return hipErrorLaunchFailure;
  step->needs_sync = true;
  step->stream_used = true;
  return call();
}

}  // namespace step_detail

DirectStep::DirectStep(hipStream_t stream) : state_(nullptr) {
  if (step_detail::current_step != nullptr || step_detail::rings.failed ||
      !step_detail::StepEnabled())
    return;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
      status != hipStreamCaptureStatusNone)
    return;
  std::string why;
  if (!detail::QueueAvailable(&why) || !step_detail::rings.Ensure())
    return;
  step_detail::rings.EnsureKernels(stream);
  auto* step = new step_detail::StepState{};
  step->stream = stream;
  step->BeginPiece();
  state_ = step;
  step_detail::current_step = step;
}

DirectStep::~DirectStep() {
  auto* step = static_cast<step_detail::StepState*>(state_);
  if (step == nullptr)
    return;
  (void)step_detail::Flush(step, true, "end");
  if (step_detail::TraceEnabled()) {
    std::string names;
    for (const auto& name : step->library_names) {
      if (!names.empty())
        names += ",";
      names += name;
    }
    std::string reasons;
    for (const auto& [reason, count] : step->flush_reasons) {
      if (!reasons.empty())
        reasons += ",";
      reasons += reason + ":" + std::to_string(count);
    }
    std::fprintf(stderr,
                 "DIRECT_STEP_TRACE listed=%zu library=%zu names=%s "
                 "flush_waits=%zu reasons=%s host_encode_us=%lld\n",
                 step->listed, step->library, names.c_str(), step->flush_waits,
                 reasons.c_str(), step->encode_us);
  }
  step_detail::current_step = nullptr;
  delete step;
}

void DirectStepYield() {
  auto* step = step_detail::current_step;
  if (step == nullptr)
    return;
  (void)step_detail::Flush(step, true, "yield");
  step->needs_sync = true;
  step->stream_used = true;
}

}  // namespace superroc::hip

namespace ds = superroc::hip::step_detail;

extern "C" {

hipError_t hipLaunchKernel(const void* function, dim3 blocks, dim3 block,
                           void** args, std::size_t shared,
                           hipStream_t stream) {
  auto* step = ds::current_step;
  if (step == nullptr) {
    (void)superroc::hip::detail::TakeStepOverlap();
    return ds::CallRealLaunch(function, blocks, block, args, shared, stream);
  }
  if (stream != step->stream) {
    // Open or already-submitted listed work must finish first.
    if (!ds::Flush(step, true, "other-stream"))
      return hipErrorLaunchFailure;
    step->needs_sync = true;
    return ds::CallRealLaunch(function, blocks, block, args, shared, stream);
  }
  if (step->capturing) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) == hipSuccess &&
        status != hipStreamCaptureStatusNone) {
      (void)superroc::hip::detail::TakeStepOverlap();
      return ds::CallRealLaunch(function, blocks, block, args, shared, stream);
    }
    step->capturing = false;
  }
  const bool overlap = superroc::hip::detail::TakeStepOverlap();
  std::string name;
  const auto* kernel = ds::LookupKernel(step, function, &name);
  if (kernel == nullptr) {
    return ds::LibraryLaunch(step, function, blocks, block, args, shared, name);
  }
  if (ds::AppendListed(step, kernel, function, blocks, block,
                       static_cast<std::uint32_t>(shared), args, overlap)) {
    return hipSuccess;
  }
  if (step->failed)
    return hipErrorLaunchFailure;
  if (ds::TraceEnabled())
    std::fprintf(stderr,
                 "DIRECT_STEP_LIBRARY %s: scratch %u, private %u, properties "
                 "0x%x, preload %u, rsrc2 0x%x, arguments %zu\n",
                 name.c_str(), static_cast<unsigned>(kernel->scratch),
                 static_cast<unsigned>(kernel->kd_private), kernel->props,
                 kernel->preload, kernel->rsrc2, kernel->arguments.size());
  ds::rings.unlistable.insert(function);
  return ds::LibraryLaunch(step, function, blocks, block, args, shared, name);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t count,
                          hipMemcpyKind kind, hipStream_t stream) {
  using Fn = hipError_t (*)(void*, const void*, std::size_t, hipMemcpyKind,
                            hipStream_t);
  static const Fn real = ds::Load<Fn>("hipMemcpyAsync");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, src, count, kind, stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "other-stream",
                          [&] { return real(dst, src, count, kind, stream); });
  if (ds::StillCapturing(step))
    return real(dst, src, count, kind, stream);
  if (kind == hipMemcpyDeviceToDevice && count != 0 && count <= (1u << 20) &&
      count % 4 == 0 && reinterpret_cast<std::uintptr_t>(dst) % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(src) % 4 == 0 &&
      ds::AppendCopy(step, dst, src, count)) {
    return hipSuccess;
  }
  if (kind == hipMemcpyHostToDevice && count != 0 && count <= 4096 &&
      ds::AppendHostCopy(step, dst, src, count)) {
    return hipSuccess;
  }
  return ds::AfterFlush(step, "copy",
                        [&] { return real(dst, src, count, kind, stream); });
}

hipError_t hipMemcpy2DAsync(void* dst, std::size_t dpitch, const void* src,
                            std::size_t spitch, std::size_t width,
                            std::size_t height, hipMemcpyKind kind,
                            hipStream_t stream) {
  using Fn =
      hipError_t (*)(void*, std::size_t, const void*, std::size_t, std::size_t,
                     std::size_t, hipMemcpyKind, hipStream_t);
  static const Fn real = ds::Load<Fn>("hipMemcpy2DAsync");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, dpitch, src, spitch, width, height, kind, stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "other-stream", [&] {
      return real(dst, dpitch, src, spitch, width, height, kind, stream);
    });
  if (ds::StillCapturing(step))
    return real(dst, dpitch, src, spitch, width, height, kind, stream);
  const std::size_t bytes = width * height;
  if (kind == hipMemcpyDeviceToDevice && dpitch == width && spitch == width &&
      bytes != 0 && bytes <= (1u << 20) && bytes % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(src) % 4 == 0 &&
      ds::AppendCopy(step, dst, src, bytes)) {
    return hipSuccess;
  }
  return ds::AfterFlush(step, "copy", [&] {
    return real(dst, dpitch, src, spitch, width, height, kind, stream);
  });
}

hipError_t hipMemsetAsync(void* dst, int value, std::size_t count,
                          hipStream_t stream) {
  using Fn = hipError_t (*)(void*, int, std::size_t, hipStream_t);
  static const Fn real = ds::Load<Fn>("hipMemsetAsync");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, value, count, stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "other-stream",
                          [&] { return real(dst, value, count, stream); });
  if (ds::StillCapturing(step))
    return real(dst, value, count, stream);
  const std::uint32_t byte = static_cast<std::uint32_t>(value) & 0xffu;
  const std::uint32_t pattern = byte * 0x01010101u;
  if (count != 0 && count <= (1u << 20) && count % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % 4 == 0 &&
      ds::AppendFill(step, dst, pattern, count)) {
    return hipSuccess;
  }
  return ds::AfterFlush(step, "memset",
                        [&] { return real(dst, value, count, stream); });
}

hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, std::size_t count,
                             hipStream_t stream) {
  using Fn = hipError_t (*)(hipDeviceptr_t, int, std::size_t, hipStream_t);
  static const Fn real = ds::Load<Fn>("hipMemsetD32Async");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, value, count, stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "other-stream",
                          [&] { return real(dst, value, count, stream); });
  if (ds::StillCapturing(step))
    return real(dst, value, count, stream);
  const std::size_t bytes = count * sizeof(std::uint32_t);
  if (count != 0 && bytes <= (1u << 20) &&
      reinterpret_cast<std::uintptr_t>(dst) % 4 == 0 &&
      ds::AppendFill(step, dst, static_cast<std::uint32_t>(value), bytes)) {
    return hipSuccess;
  }
  return ds::AfterFlush(step, "memset",
                        [&] { return real(dst, value, count, stream); });
}

hipError_t hipMemcpy(void* dst, const void* src, std::size_t count,
                     hipMemcpyKind kind) {
  using Fn = hipError_t (*)(void*, const void*, std::size_t, hipMemcpyKind);
  static const Fn real = ds::Load<Fn>("hipMemcpy");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, src, count, kind);
  return ds::AfterFlush(step, "copy",
                        [&] { return real(dst, src, count, kind); });
}

hipError_t hipMemcpyWithStream(void* dst, const void* src, std::size_t count,
                               hipMemcpyKind kind, hipStream_t stream) {
  using Fn = hipError_t (*)(void*, const void*, std::size_t, hipMemcpyKind,
                            hipStream_t);
  static const Fn real = ds::Load<Fn>("hipMemcpyWithStream");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real(dst, src, count, kind, stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "other-stream",
                          [&] { return real(dst, src, count, kind, stream); });
  return ds::AfterFlush(step, "copy",
                        [&] { return real(dst, src, count, kind, stream); });
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  using Fn = hipError_t (*)(hipEvent_t, hipStream_t);
  static const Fn real = ds::Load<Fn>("hipEventRecord");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(event, stream);
  return ds::AfterFlush(step, "event", [&] { return real(event, stream); });
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                              unsigned int flags) {
  using Fn = hipError_t (*)(hipStream_t, hipEvent_t, unsigned int);
  static const Fn real = ds::Load<Fn>("hipStreamWaitEvent");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(stream, event, flags);
  return ds::AfterFlush(step, "event",
                        [&] { return real(stream, event, flags); });
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  auto* step = ds::current_step;
  if (step == nullptr)
    return ds::rings.failed ? hipErrorLaunchFailure : ds::RealSync(stream);
  if (stream != step->stream)
    return ds::AfterFlush(step, "sync", [&] { return ds::RealSync(stream); });
  if (!ds::Flush(step, true, "sync"))
    return hipErrorLaunchFailure;
  if (!step->stream_used)
    return hipSuccess;
  const auto result = ds::RealSync(stream);
  step->stream_used = false;
  step->needs_sync = false;
  return result;
}

hipError_t hipDeviceSynchronize() {
  using Fn = hipError_t (*)();
  static const Fn real = ds::Load<Fn>("hipDeviceSynchronize");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr)
    return real();
  if (!ds::Flush(step, true, "sync"))
    return hipErrorLaunchFailure;
  step->needs_sync = true;
  step->stream_used = true;
  return real();
}

hipError_t hipStreamBeginCapture(hipStream_t stream,
                                 hipStreamCaptureMode mode) {
  using Fn = hipError_t (*)(hipStream_t, hipStreamCaptureMode);
  static const Fn real = ds::Load<Fn>("hipStreamBeginCapture");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(stream, mode);
  const auto result =
      ds::AfterFlush(step, "capture", [&] { return real(stream, mode); });
  if (result == hipSuccess)
    step->capturing = true;
  return result;
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph) {
  using Fn = hipError_t (*)(hipStream_t, hipGraph_t*);
  static const Fn real = ds::Load<Fn>("hipStreamEndCapture");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(stream, graph);
  const auto result = real(stream, graph);
  step->capturing = false;
  step->needs_sync = true;
  step->stream_used = true;
  return result;
}

hipError_t hipGraphLaunch(hipGraphExec_t graph, hipStream_t stream) {
  using Fn = hipError_t (*)(hipGraphExec_t, hipStream_t);
  static const Fn real = ds::Load<Fn>("hipGraphLaunch");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(graph, stream);
  return ds::AfterFlush(step, "graph", [&] { return real(graph, stream); });
}

hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t function,
                             void* user_data) {
  using Fn = hipError_t (*)(hipStream_t, hipHostFn_t, void*);
  static const Fn real = ds::Load<Fn>("hipLaunchHostFunc");
  if (real == nullptr)
    return hipErrorInitializationError;
  auto* step = ds::current_step;
  if (step == nullptr || stream != step->stream)
    return real(stream, function, user_data);
  return ds::AfterFlush(step, "host-func",
                        [&] { return real(stream, function, user_data); });
}

// Calls without a stream of their own, or that take memory away, which a step
// must not overtake: the open launches end first.
#define SUPERROC_STEP_ENDS_FIRST(name, reason, parameters, arguments)    \
  hipError_t name parameters {                                           \
    using Fn = hipError_t(*) parameters;                                 \
    static const Fn real = ds::Load<Fn>(#name);                          \
    if (real == nullptr)                                                 \
      return hipErrorInitializationError;                                \
    auto* step = ds::current_step;                                       \
    if (step == nullptr)                                                 \
      return real arguments;                                             \
    return ds::AfterFlush(step, reason, [&] { return real arguments; }); \
  }
SUPERROC_STEP_ENDS_FIRST(hipFree, "free", (void* ptr), (ptr))
SUPERROC_STEP_ENDS_FIRST(hipHostFree, "free", (void* ptr), (ptr))
SUPERROC_STEP_ENDS_FIRST(hipFreeHost, "free", (void* ptr), (ptr))
SUPERROC_STEP_ENDS_FIRST(hipHostUnregister, "free", (void* ptr), (ptr))
SUPERROC_STEP_ENDS_FIRST(hipFreeAsync, "free", (void* ptr, hipStream_t stream),
                         (ptr, stream))
SUPERROC_STEP_ENDS_FIRST(hipMemset, "memset",
                         (void* dst, int value, std::size_t bytes),
                         (dst, value, bytes))
SUPERROC_STEP_ENDS_FIRST(hipMemset2DAsync, "memset",
                         (void* dst, std::size_t pitch, int value,
                          std::size_t width, std::size_t height,
                          hipStream_t stream),
                         (dst, pitch, value, width, height, stream))
SUPERROC_STEP_ENDS_FIRST(hipMemcpy2D, "copy",
                         (void* dst, std::size_t dpitch, const void* src,
                          std::size_t spitch, std::size_t width,
                          std::size_t height, hipMemcpyKind kind),
                         (dst, dpitch, src, spitch, width, height, kind))
SUPERROC_STEP_ENDS_FIRST(hipMemcpyFromSymbol, "copy",
                         (void* dst, const void* symbol, std::size_t bytes,
                          std::size_t offset, hipMemcpyKind kind),
                         (dst, symbol, bytes, offset, kind))
SUPERROC_STEP_ENDS_FIRST(hipMemcpyToSymbol, "copy",
                         (const void* symbol, const void* src,
                          std::size_t bytes, std::size_t offset,
                          hipMemcpyKind kind),
                         (symbol, src, bytes, offset, kind))
SUPERROC_STEP_ENDS_FIRST(hipMemcpyDtoDAsync, "copy",
                         (hipDeviceptr_t dst, hipDeviceptr_t src,
                          std::size_t bytes, hipStream_t stream),
                         (dst, src, bytes, stream))
SUPERROC_STEP_ENDS_FIRST(hipStreamDestroy, "stream", (hipStream_t stream),
                         (stream))
SUPERROC_STEP_ENDS_FIRST(hipLaunchCooperativeKernel, "library",
                         (const void* function, dim3 blocks, dim3 block,
                          void** args, unsigned int shared, hipStream_t stream),
                         (function, blocks, block, args, shared, stream))
#undef SUPERROC_STEP_ENDS_FIRST

}  // extern "C"
