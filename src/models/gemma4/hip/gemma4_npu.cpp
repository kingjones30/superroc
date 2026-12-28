#include "src/models/gemma4/hip/gemma4_npu.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <utility>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/npu/level_blocks.hpp"
#include "src/npu/level_stream.hpp"
#include "src/npu/npu_config.hpp"
#include "src/npu/npu_gemm.hpp"
#include "src/npu/npu_request.hpp"
#include "src/npu/npu_stage.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

namespace fp4w = ::superroc::models::qwen38_flash_next::rocm;
using ::superroc::npu::LevelRun;

// The array works on this many rows and hidden channels at a time.
constexpr std::size_t kBlock = 512;

// A shorter piece keeps the GPU busy for less time than a run takes.
constexpr std::size_t kMinRows = 1024;

// Bytes of a matrix row in our 4-bit format: 17 for 32 weights.
constexpr std::size_t RowBytes(std::size_t values) {
  return values / 32 * 17;
}

// Tiles of one run's input: rows * width / 8 * 9 bytes.
std::size_t InputTiles(std::size_t rows, std::size_t width) {
  return rows * width / 8 * 9;
}

__global__ void MergeSplitKernel(const __half* npu, const float* gpu,
                                 float* out, std::size_t rows,
                                 std::size_t pitch, std::size_t used,
                                 std::size_t rest) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = rows * pitch;
  if (i >= n) {
    return;
  }
  const std::size_t r = i / pitch;
  const std::size_t c = i % pitch;
  if (c < used) {
    out[i] = __half2float(npu[r * pitch + c]);
  } else {
    out[i] = gpu[r * rest + (c - used)];
  }
}

__global__ void NpuGeluKernel(const float* gate, const float* up, float* h,
                              std::size_t n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    const float c = 0.79788456080286535587989211986876F;
    const float a = 0.044715F;
    const float t = tanhf(c * g * (1.0F + a * g * g));
    h[i] = 0.5F * g * (1.0F + t) * up[i];
  }
}

bool RunMerge(const __half* npu, const float* gpu, float* out, std::size_t rows,
              std::size_t pitch, std::size_t used, std::size_t rest,
              hipStream_t stream) {
  const std::size_t n = rows * pitch;
  const std::size_t blocks = (n + 255) / 256;
  MergeSplitKernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      npu, gpu, out, rows, pitch, used, rest);
  return hipGetLastError() == hipSuccess;
}

LevelRun PlainRun(std::size_t rows, std::size_t width, std::size_t used,
                  std::size_t pitch, std::size_t weight_offset) {
  LevelRun run;
  run.rows = rows;
  run.columns = width;
  run.weight_rows = used;
  run.join = false;
  run.result_pitch = pitch;
  run.weight_offset = weight_offset;
  return run;
}

}  // namespace

bool Gemma4GeluRows(const float* gate, const float* up, float* h, std::size_t n,
                    hipStream_t stream) {
  if (gate == nullptr || up == nullptr || h == nullptr || n == 0) {
    return false;
  }
  const std::size_t blocks = (n + 255) / 256;
  NpuGeluKernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(gate, up, h,
                                                                   n);
  return hipGetLastError() == hipSuccess;
}

Gemma4Npu::~Gemma4Npu() {
  (void)hipStreamSynchronize(stream_);
  if (input_f16_ != nullptr) {
    (void)hipFree(input_f16_);
  }
  if (gpu_gate_ != nullptr) {
    (void)hipFree(gpu_gate_);
  }
  if (gpu_up_ != nullptr) {
    (void)hipFree(gpu_up_);
  }
}

// The NPU's copy holds gate and up only; down stays on the GPU.
// A share of down is a second step, not built here.
std::unique_ptr<Gemma4Npu> Gemma4Npu::Create(
    const Config& config, const std::vector<Gemma4NpuLayer>& layers,
    std::uint32_t max_batch, hipStream_t stream, std::string* why) {
  const auto refuse = [why](std::string text) {
    *why = std::move(text);
    return std::unique_ptr<Gemma4Npu>();
  };
  const auto request = ::superroc::npu::ReadNpuRequest(why);
  if (!request) {
    return nullptr;
  }
  const std::size_t width = config.hidden_size;
  const std::size_t hidden = config.feed_forward_length;
  for (const auto& l : layers) {
    if (l.gate == nullptr || l.up == nullptr ||
        !::superroc::npu::HasLevelBlocks(l.gate_type) ||
        !::superroc::npu::HasLevelBlocks(l.up_type)) {
      return refuse("not prepared for this file's weight types");
    }
  }
  if (layers.empty() || hidden < 2048 || width % 256 != 0 || hidden % 32 != 0 ||
      width % 32 != 0) {
    return refuse("not prepared for this model");
  }
  const auto blocks = static_cast<std::uint32_t>(hidden / kBlock);
  if (blocks < 4) {
    return refuse("not prepared for this model");
  }
  const std::uint32_t high = blocks / 2;
  const std::uint32_t wanted = ::superroc::npu::NumberFromEnv(
      "SUPERROC_NPU_FFN_SLICES", std::max<std::uint32_t>(2, blocks / 4), 2,
      high);
  if (wanted == 0) {
    return refuse("SUPERROC_NPU_FFN_SLICES must be 2 to " +
                  std::to_string(high));
  }
  const std::size_t channels = wanted * kBlock;
  if (channels + kBlock > hidden) {
    return refuse("not prepared for this model");
  }
  // Plain runs: rows of input, outputs are the first channels.
  if (::superroc::npu::LevelStream(PlainRun(kBlock, width, channels, hidden, 0))
          .empty()) {
    return refuse("not prepared for this model");
  }

  const auto files = ::superroc::npu::LevelFilesFor(request->programs);
  std::string error;
  if (!::superroc::npu::VerifyImage(files, &error)) {
    return refuse(error);
  }
  auto npu = std::unique_ptr<Gemma4Npu>(new Gemma4Npu());
  npu->config_ = config;
  npu->layers_ = layers;
  npu->width_ = width;
  npu->hidden_ff_ = hidden;
  npu->max_rows_ = (max_batch + kBlock - 1) / kBlock * kBlock;
  npu->stream_ = stream;
  ::superroc::npu::NpuGemm::Config cfg;
  cfg.xclbin = files.xclbin;
  cfg.tokens = static_cast<std::uint32_t>(npu->max_rows_);
  npu->gemm_ = ::superroc::npu::NpuGemm::Create(cfg, request->facts, &error);
  if (npu->gemm_ == nullptr) {
    return refuse(error);
  }

  const std::size_t tiles = InputTiles(npu->max_rows_, width);
  const std::size_t result = npu->max_rows_ * hidden * 2;
  const std::size_t fixed = tiles + 2 * result;
  const std::size_t per_slice =
      layers.size() * 2 * ::superroc::npu::LevelBlocksBytes(kBlock, width);
  const std::size_t available = ::superroc::npu::AvailableMemory();
  const std::uint32_t fitting = ::superroc::npu::SlicesThatFit(
      wanted, per_slice, fixed, available, request->keep_free);
  if (fitting < 2) {
    return refuse("the NPU's copy of the weights needs " +
                  ::superroc::npu::Gib(2 * per_slice + fixed) +
                  " or more, of the free " + ::superroc::npu::Gib(available) +
                  " " + ::superroc::npu::Gib(request->keep_free) +
                  " stay free");
  }
  npu->used_ = fitting * kBlock;
  const auto buffer = [&](std::size_t bytes, int* id) {
    *id = npu->gemm_->NewBuffer(bytes, &error);
    return *id >= 0 && npu->gemm_->Device(*id) != nullptr;
  };
  if (!buffer(tiles, &npu->tiles_) || !buffer(result, &npu->result_gate_) ||
      !buffer(result, &npu->result_up_)) {
    return refuse("no memory for the NPU: " + error);
  }
  const auto gpu_alloc = [&](void** p, std::size_t bytes) {
    return hipMalloc(p, bytes) == hipSuccess;
  };
  if (!gpu_alloc(reinterpret_cast<void**>(&npu->input_f16_),
                 npu->max_rows_ * width * 2) ||
      !gpu_alloc(reinterpret_cast<void**>(&npu->gpu_gate_),
                 npu->max_rows_ * hidden * 4) ||
      !gpu_alloc(reinterpret_cast<void**>(&npu->gpu_up_),
                 npu->max_rows_ * hidden * 4)) {
    return refuse("no memory for the NPU: device alloc failed");
  }
  npu->packed_.resize(layers.size(), -1);
  const std::size_t one = ::superroc::npu::LevelBlocksBytes(npu->used_, width);
  for (std::size_t l = 0; l < layers.size(); ++l) {
    std::vector<std::uint8_t> host_gate(npu->used_ * RowBytes(width));
    std::vector<std::uint8_t> host_up(npu->used_ * RowBytes(width));
    if (hipMemcpy(host_gate.data(), layers[l].gate, host_gate.size(),
                  hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(host_up.data(), layers[l].up, host_up.size(),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return refuse("the weights could not be read back");
    }
    if (!buffer(2 * one, &npu->packed_[l])) {
      return refuse("no memory for the NPU: " + error);
    }
    auto* out = static_cast<std::uint8_t*>(npu->gemm_->Host(npu->packed_[l]));
    if (!::superroc::npu::PackLevelBlocks(layers[l].gate_type, host_gate.data(),
                                          RowBytes(width), npu->used_, width,
                                          out) ||
        !::superroc::npu::PackLevelBlocks(layers[l].up_type, host_up.data(),
                                          RowBytes(width), npu->used_, width,
                                          out + one) ||
        !npu->gemm_->FinalizeWeights(npu->packed_[l])) {
      return refuse("the weights could not be prepared");
    }
  }
  std::fprintf(stderr,
               "superroc: npu prefill on: %zu of %zu feed-forward "
               "channels of %zu layers%s, %s of memory\n",
               npu->used_, hidden, layers.size(),
               fitting < wanted ? " (what the free memory allows)" : "",
               ::superroc::npu::Gib(fitting * per_slice + fixed).c_str());
  return npu;
}

bool Gemma4Npu::GateUp(std::size_t layer, const float* input, float* gate_out,
                       float* up_out, std::size_t rows) {
  if (rows < kMinRows || rows > max_rows_ || !healthy_ || !gemm_->Healthy() ||
      layer >= layers_.size() || input == nullptr || gate_out == nullptr ||
      up_out == nullptr) {
    return false;
  }
  const std::size_t run_rows = (rows + kBlock - 1) / kBlock * kBlock;
  std::string error;
  const std::size_t one = ::superroc::npu::LevelBlocksBytes(used_, width_);
  const int gated = gemm_->LevelProgram(
      PlainRun(run_rows, width_, used_, hidden_ff_, 0), &error);
  const int up_prog = gemm_->LevelProgram(
      PlainRun(run_rows, width_, used_, hidden_ff_, one), &error);
  if (gated < 0 || up_prog < 0) {
    return false;
  }
  healthy_ = false;
  try {
    ::superroc::hip::LaunchFloatToFp16(input, input_f16_, rows * width_,
                                       stream_);
  } catch (const std::exception&) {
    return false;
  }
  if (!::superroc::npu::LaunchNpuLevelInput(
          input_f16_, static_cast<std::uint8_t*>(gemm_->Device(tiles_)), rows,
          run_rows, width_, stream_)) {
    return false;
  }
  const int weights = packed_[layer];
  std::array<::superroc::npu::NpuRun, 2> runs;
  runs[0] = {tiles_, weights, result_gate_, gated};
  runs[1] = {tiles_, weights, result_up_, up_prog};
  if (!gemm_->Submit(stream_, runs)) {
    return false;
  }
  const std::uint64_t ticket = gemm_->Ticket();
  open_ticket_ = ticket;
  open_ = true;

  const std::size_t rest = hidden_ff_ - used_;
  const std::size_t skipped = used_ * RowBytes(width_);
  const auto* gate_w =
      static_cast<const std::uint8_t*>(layers_[layer].gate) + skipped;
  const auto* up_w =
      static_cast<const std::uint8_t*>(layers_[layer].up) + skipped;
  healthy_ = fp4w::Fp4DenseF16Gemm(gate_w, input_f16_, gpu_gate_, rows, rest,
                                   width_, true, stream_) &&
             fp4w::Fp4DenseF16Gemm(up_w, input_f16_, gpu_up_, rows, rest,
                                   width_, true, stream_) &&
             gemm_->Wait(stream_, ticket);
  open_ = !healthy_;
  healthy_ =
      healthy_ &&
      RunMerge(static_cast<const __half*>(gemm_->Device(result_gate_)),
               gpu_gate_, gate_out, rows, hidden_ff_, used_, rest, stream_) &&
      RunMerge(static_cast<const __half*>(gemm_->Device(result_up_)), gpu_up_,
               up_out, rows, hidden_ff_, used_, rest, stream_);
  ++pass_layers_;
  return true;
}

void Gemma4Npu::ResetPass() {
  if (open_) {
    try {
      (void)gemm_->Wait(stream_, open_ticket_);
    } catch (const std::exception&) {
    }
    (void)hipStreamSynchronize(stream_);
    open_ = false;
  }
  pass_layers_ = 0;
}

bool Gemma4Npu::EndPass(std::size_t rows) {
  (void)rows;
  if (pass_layers_ == 0) {
    return true;
  }
  if (hipStreamSynchronize(stream_) != hipSuccess || !healthy_ ||
      !gemm_->Healthy()) {
    healthy_ = false;
    std::fprintf(stderr, "superroc: npu prefill off: %s\n",
                 gemm_->LastError().c_str());
    return false;
  }
  return true;
}

}  // namespace superroc::models::gemma4::gpu

#endif  // defined(ENGINE_ENABLE_HIP)
