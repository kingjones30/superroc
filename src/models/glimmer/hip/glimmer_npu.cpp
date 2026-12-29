#include "src/models/glimmer/hip/glimmer_npu.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <utility>

#include "src/core/env.hpp"
#include "src/core/model_config.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen/state.hpp"
#include "src/npu/level_blocks.hpp"
#include "src/npu/npu_config.hpp"
#include "src/npu/npu_request.hpp"
#include "src/npu/npu_stage.hpp"

namespace superroc::hip {
namespace {

namespace fp4w = ::superroc::models::qwen38_flash_next::rocm;
using ::superroc::npu::Gib;
using ::superroc::npu::LevelFfn;

// The array works on this many rows and hidden channels at a time.
constexpr std::size_t kBlock = 512;

// A shorter piece keeps the GPU busy for less time than a run takes to start.
constexpr std::size_t kMinRows = 1024;
// Without a partner a piece of 1,078 rows takes 5 % longer than on the GPU
// alone, one of 2,087 rows 10 % less.
constexpr std::size_t kMinRowsAlone = 1536;

// The split moves after each of the first long passes, then it stays, so that
// the same prompt gives the same reply.
constexpr int kMeasured = 3;
constexpr std::size_t kLongRows = 2048;

// Bytes of a matrix row in our 4-bit format: 17 for 32 weights.
constexpr std::size_t RowBytes(std::size_t values) {
  return values / 32 * 17;
}

}  // namespace

GlimmerNpu::~GlimmerNpu() {
  // Waits in the queue still use what goes away here.
  (void)hipStreamSynchronize(stream_);
}

std::unique_ptr<GlimmerNpu> GlimmerNpu::Create(
    const models::QwenModelWeights& weights, std::uint32_t max_batch,
    hipStream_t stream, std::string* why) {
  const auto refuse = [why](std::string text) {
    *why = std::move(text);
    return std::unique_ptr<GlimmerNpu>();
  };
  const auto request = ::superroc::npu::ReadNpuRequest(why);
  if (!request) {
    return nullptr;
  }
  const std::size_t width = weights.config.hidden_size;
  const std::size_t channels = weights.config.intermediate_size;
  for (const auto& layer : weights.layers) {
    for (const models::QwenTensorRef* tensor :
         {&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      if (tensor->empty() || !::superroc::npu::HasLevelBlocks(tensor->type)) {
        return refuse("not prepared for this file's weight types");
      }
    }
    if (layer.attn_output.type == core::GgmlType::kQ5_0_ROCMFP5) {
      return refuse("not prepared for this file's weight types");
    }
  }
  // Half of the channels is what the NPU gets done at most while the GPU
  // computes the others.
  const auto blocks = static_cast<std::uint32_t>(channels / kBlock);
  const std::uint32_t wanted =
      2 * ::superroc::npu::NumberFromEnv("SUPERROC_NPU_FFN_SLICES", blocks / 4,
                                         1, (blocks - 1) / 2);
  if (wanted == 0) {
    return refuse("SUPERROC_NPU_FFN_SLICES must be 1 to " +
                  std::to_string((blocks - 1) / 2));
  }
  LevelFfn ffn{width, wanted * kBlock};
  if (weights.layers.empty() || channels % 32 != 0 || !ffn.Valid()) {
    return refuse("not prepared for this model");
  }

  const auto files = ::superroc::npu::LevelFilesFor(request->programs);
  std::string error;
  if (!::superroc::npu::VerifyImage(files, &error)) {
    return refuse(error);
  }
  auto npu = std::unique_ptr<GlimmerNpu>(new GlimmerNpu(weights));
  npu->max_rows_ = (max_batch + kBlock - 1) / kBlock * kBlock;
  npu->stream_ = stream;
  ::superroc::npu::NpuGemm::Config config;
  config.xclbin = files.xclbin;
  config.tokens = static_cast<std::uint32_t>(npu->max_rows_);
  npu->gemm_ = ::superroc::npu::NpuGemm::Create(config, request->facts, &error);
  if (npu->gemm_ == nullptr) {
    return refuse(error);
  }

  // The NPU's copy of the weights comes on top of the model. It may take only
  // what is left after a reserve for the conversations and the drafter.
  const std::size_t layers = weights.layers.size();
  const LevelFfn one{width, kBlock};
  const std::size_t per_block =
      layers * one.WeightBytes() + one.HiddenBytes(npu->max_rows_);
  const std::size_t fixed =
      ffn.InputBytes(npu->max_rows_) + ffn.ResultBytes(npu->max_rows_);
  const std::size_t available = ::superroc::npu::AvailableMemory();
  const std::uint32_t fitting = ::superroc::npu::SlicesThatFit(
      wanted, per_block, fixed, available, request->keep_free);
  if (fitting == 0) {
    return refuse("the NPU's copy of the weights needs " +
                  Gib(per_block + fixed) + " or more, of the free " +
                  Gib(available) + " " + Gib(request->keep_free) +
                  " stay free");
  }
  ffn.channels = fitting * kBlock;
  npu->ffn_ = ffn;
  npu->used_ = ffn.channels;
  npu->to_measure_ =
      ::superroc::core::GetEnv("SUPERROC_NPU_FFN_SLICES") == nullptr ? kMeasured
                                                                     : 0;
  const auto buffer = [&](std::size_t bytes, int* id) {
    *id = npu->gemm_->NewBuffer(bytes, &error);
    return *id >= 0 && npu->gemm_->Device(*id) != nullptr;
  };
  if (!buffer(ffn.InputBytes(npu->max_rows_), &npu->slots_[0].input) ||
      !buffer(ffn.HiddenBytes(npu->max_rows_), &npu->slots_[0].hidden) ||
      !buffer(ffn.ResultBytes(npu->max_rows_), &npu->slots_[0].result)) {
    return refuse("no memory for the NPU: " + error);
  }
  // A second half's buffers, when they fit: without them every pass stays
  // on the one slot, exactly as before.
  {
    Slot& slot = npu->slots_[1];
    if (!buffer(ffn.InputBytes(npu->max_rows_), &slot.input) ||
        !buffer(ffn.HiddenBytes(npu->max_rows_), &slot.hidden) ||
        !buffer(ffn.ResultBytes(npu->max_rows_), &slot.result)) {
      for (int* id : {&slot.input, &slot.hidden, &slot.result}) {
        if (*id >= 0) {
          npu->gemm_->FreeBuffer(*id);
          *id = -1;
        }
      }
    }
  }
  // Layer by layer, so that one layer's tensors at most are on the host.
  npu->packed_.resize(layers);
  for (std::size_t l = 0; l < layers; ++l) {
    const auto& layer = weights.layers[l];
    std::array<std::vector<std::uint8_t>, 3> host;
    const std::array<const void*, 3> from = {
        layer.ffn_up.data, layer.ffn_gate.data, layer.ffn_down.data};
    for (std::size_t i = 0; i < host.size(); ++i) {
      host[i].resize(i < 2 ? ffn.channels * RowBytes(width)
                           : width * RowBytes(channels));
      if (hipMemcpy(host[i].data(), from[i], host[i].size(),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return refuse("the weights could not be read back");
      }
    }
    if (!buffer(ffn.WeightBytes(), &npu->packed_[l])) {
      return refuse("no memory for the NPU: " + error);
    }
    if (!::superroc::npu::PackLevelFfn(
            ffn,
            {layer.ffn_up.type, host[0].data(), host[1].data(), host[2].data(),
             channels},
            static_cast<std::uint8_t*>(npu->gemm_->Host(npu->packed_[l]))) ||
        !npu->gemm_->FinalizeWeights(npu->packed_[l])) {
      return refuse("the weights could not be prepared");
    }
  }
  std::fprintf(stderr,
               "superroc: npu prefill on: %zu of %zu feed-forward channels of "
               "%zu layers%s, %s of memory\n",
               ffn.channels, channels, layers,
               fitting < wanted ? " (what the free memory allows)" : "",
               Gib(fitting * per_block + fixed).c_str());
  return npu;
}

bool GlimmerNpu::Begin(int half, bool paired, std::size_t layer,
                       const void* input, float* gate, void* act, float* out,
                       std::size_t rows) {
  if (half < 0 || half > 1) {
    return false;
  }
  Slot& slot = slots_[half];
  if (rows < (paired ? kMinRows : kMinRowsAlone) || rows > max_rows_ ||
      slot.input < 0 || slot.open || !healthy_ || !gemm_->Healthy()) {
    return false;
  }
  // One run takes the whole piece: rows past its end are encoded as zeros.
  const std::size_t run_rows = (rows + kBlock - 1) / kBlock * kBlock;
  std::string error;
  const int gated = gemm_->LevelProgram(ffn_.Gated(run_rows, used_), &error);
  const int down = gemm_->LevelProgram(ffn_.Down(run_rows, used_), &error);
  if (gated < 0 || down < 0) {
    return false;
  }
  const int weights = packed_[layer];
  const std::array<::superroc::npu::NpuRun, 2> runs = {
      {{slot.input, weights, slot.hidden, gated},
       {slot.hidden, weights, slot.result, down}}};
  // Off until the last launch is made: a block that stops in the middle leaves
  // a run behind that nothing waits for.
  healthy_ = false;
  if (!::superroc::npu::LaunchNpuLevelInput(
          input, static_cast<std::uint8_t*>(gemm_->Device(slot.input)), rows,
          run_rows, ffn_.width, stream_) ||
      !gemm_->Submit(stream_, runs)) {
    return false;
  }
  // From here a run of this block is going, and nothing waits for it until
  // Finish queues the wait: a layer that stops in the middle leaves it open,
  // and ResetPass waits for it then.
  slot.ticket = gemm_->Ticket();
  slot.open = true;

  const auto& tensors = weights_.layers[layer];
  const std::size_t channels = weights_.config.intermediate_size;
  const std::size_t rest = channels - used_;
  const auto after = [](const models::QwenTensorRef& tensor,
                        std::size_t bytes) {
    return static_cast<const std::uint8_t*>(tensor.data) + bytes;
  };
  const auto* x = static_cast<const __half*>(input);
  auto* a = static_cast<__half*>(act);
  // The order in which the tiles of the whole matrices run best.
  const std::uint32_t order = rows >= 2048 ? 6U : 8U;
  const std::size_t skipped = used_ * RowBytes(ffn_.width);
  slot.gpu_ok =
      fp4w::Fp4RegWF16Gemm(after(tensors.ffn_gate, skipped), x, gate, rows,
                           rest, ffn_.width, true, stream_, order) &&
      fp4w::Fp4RegWUpSwiGLUGemm(after(tensors.ffn_up, skipped), x, gate, a,
                                rows, rest, ffn_.width, true, stream_, order) &&
      fp4w::Fp4RegWF16GemmPart(after(tensors.ffn_down, RowBytes(used_)),
                               channels, a, out, rows, ffn_.width, rest, true,
                               stream_);
  healthy_ = slot.gpu_ok;
  pass_paired_ = pass_paired_ || paired;
  ++pass_layers_;
  return true;
}

bool GlimmerNpu::Finish(int half, float* out, std::size_t rows) {
  if (half < 0 || half > 1) {
    return false;
  }
  Slot& slot = slots_[half];
  if (!slot.open) {
    return false;
  }
  if (!slot.gpu_ok) {
    // The GPU's part stopped in the middle, so the wait was never queued:
    // the run stays open for ResetPass, as in FeedForward.
    healthy_ = false;
    return true;
  }
  // Only the passes that find the best share need the length of the waits; the
  // others wait without the host.
  const bool waited = to_measure_ > 0 ? gemm_->Wait(stream_, slot.ticket)
                                      : gemm_->QueueWait(stream_, slot.ticket);
  last_ticket_ = slot.ticket;
  // The wait is queued, so the run is no longer one that nothing waits for.
  slot.open = !waited;
  healthy_ =
      waited && ::superroc::npu::LaunchNpuAddResult(
                    gemm_->Device(slot.result), out, rows, ffn_.width, stream_);
  return true;
}

bool GlimmerNpu::FeedForward(std::size_t layer, const void* input, float* gate,
                             void* act, float* out, std::size_t rows) {
  return Begin(0, false, layer, input, gate, act, out, rows) &&
         Finish(0, out, rows);
}

void GlimmerNpu::ResetPass() {
  // A pass that threw can leave a run behind that nothing waits for, and it
  // still reads the input and the hidden buffers. Wait for it the way
  // FeedForward does, then for the queue, before they are filled again;
  // nothing here may throw.
  bool any_open = false;
  for (Slot& slot : slots_) {
    if (!slot.open) {
      continue;
    }
    any_open = true;
    try {
      (void)gemm_->Wait(stream_, slot.ticket);
    } catch (const std::exception&) {
      // The wait could not be queued; the sync below still holds the GPU.
    }
    slot.open = false;
  }
  if (any_open) {
    (void)hipStreamSynchronize(stream_);
  }
  pass_layers_ = 0;
  pass_paired_ = false;
  pass_start_ = std::chrono::steady_clock::now();
  pass_busy_ = gemm_->BusySeconds();
  pass_waited_ = gemm_->WaitedSeconds();
}

bool GlimmerNpu::EndPass(std::size_t rows) {
  if (pass_layers_ == 0) {
    return true;
  }
  if (hipStreamSynchronize(stream_) != hipSuccess || !healthy_ ||
      !gemm_->Settled(last_ticket_) || !gemm_->Healthy()) {
    healthy_ = false;
    std::fprintf(stderr, "superroc: npu prefill off: %s\n",
                 gemm_->LastError().c_str());
    return false;
  }
  const double busy = gemm_->BusySeconds() - pass_busy_;
  const double waited = gemm_->WaitedSeconds() - pass_waited_;
  if (::superroc::npu::TraceOn()) {
    const double all = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - pass_start_)
                           .count();
    std::fprintf(stderr,
                 "npu-trace: rows=%zu layers=%u channels=%zu ms=%.1f npu=%.1f "
                 "gpu-waits=%.1f\n",
                 rows, pass_layers_, used_, 1e3 * all, 1e3 * busy,
                 1e3 * waited);
  }
  if (to_measure_ > 0 && rows >= kLongRows) {
    --to_measure_;
    if (pass_paired_ && waited <= 0.0 && used_ < ffn_.channels) {
      // No wait at all: the partner's attention kept the GPU busy past the
      // NPU's runs, so the NPU takes one more block, up to what was packed.
      used_ = std::min(ffn_.channels, used_ + kBlock);
    } else {
      used_ = kBlock * ::superroc::npu::ShareWithoutWaits(
                           static_cast<std::uint32_t>(used_ / kBlock),
                           static_cast<std::uint32_t>(
                               weights_.config.intermediate_size / kBlock),
                           busy, waited);
    }
  }
  return true;
}

std::size_t GlimmerNpu::WeightCopyBytes() const noexcept {
  return packed_.size() * ffn_.WeightBytes();
}

std::size_t GlimmerNpuWeightCopyCeilingBytes(
    const models::QwenModelWeights& weights) {
  // The family a Create takes: Glimmer, LFM2 and Llama, not the dense stack.
  if (weights.layers.empty() ||
      !(weights.config.attention_only || weights.config.lfm2 ||
        weights.config.llama)) {
    return 0;
  }
  const ::superroc::npu::LevelFfn all{weights.config.hidden_size,
                                      weights.config.intermediate_size};
  if (weights.config.intermediate_size % 32 != 0 || !all.Valid()) {
    return 0;
  }
  for (const auto& layer : weights.layers) {
    for (const models::QwenTensorRef* tensor :
         {&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      if (tensor->empty() || !::superroc::npu::HasLevelBlocks(tensor->type)) {
        return 0;
      }
    }
    if (layer.attn_output.type == core::GgmlType::kQ5_0_ROCMFP5) {
      return 0;
    }
  }
  std::string why;
  if (!::superroc::npu::ReadNpuRequest(&why).has_value()) {
    return 0;
  }
  // Every feed-forward channel of every layer in the NPU's own rows: more
  // than any split holds, and what Create asks for when the memory allows it.
  return weights.layers.size() * all.WeightBytes();
}

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
