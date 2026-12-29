#include "src/models/qwen/hip/qw_npu.hpp"

#include "src/models/qwen/hip/dense_fp5.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <exception>

#include "src/core/env.hpp"
#include "src/core/model_config.hpp"
#include "src/models/qwen/state.hpp"
#include "src/npu/npu_config.hpp"
#include "src/npu/npu_request.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/npu_users.hpp"
#include "src/npu/qwen_codecs.hpp"
#include "src/npu/weight_prep.hpp"
#include "src/npu/weight_rows.hpp"

namespace superroc::hip {
namespace {

using ::superroc::core::GetEnv;
using ::superroc::npu::AvailableMemory;
using ::superroc::npu::Gib;
using ::superroc::npu::kProgramRows;
using ::superroc::npu::kSliceColumns;
using ::superroc::npu::NumberFromEnv;

// The GPU computes its columns, the first ones, in tiles of this many. Where
// the width is no multiple of the NPU's 1,024, what is left over is the GPU's
// too.
constexpr std::uint32_t kGpuTile = 128;

// The shortest piece that gets a run: one of a pair has a program from here on,
// and a piece on its own gains only when its GPU columns take long enough.
constexpr std::uint32_t kMinRowsPaired = ::superroc::npu::kProgramRowsMin;
constexpr std::uint32_t kMinRowsAlone = 1536;

// The split of a pair moves after each of the first long pairs, then it stays,
// so that the same prompt gives the same reply.
constexpr int kMeasured = 3;

std::atomic<std::uint32_t> prompt_rows{0};
// Who uses prompt_rows: another session's executor is still on it when one of
// them goes away.
::superroc::npu::UserCount users;

}  // namespace

std::uint32_t QwenNpuPromptRows() {
  return prompt_rows.load(std::memory_order_relaxed);
}

QwNpu::~QwNpu() {
  // Waits in the queue still use what goes away here.
  (void)hipStreamSynchronize(stream_);
  if (users.Remove()) {
    prompt_rows.store(0, std::memory_order_relaxed);
  }
}

std::unique_ptr<QwNpu> QwNpu::Create(const models::QwenModelWeights& weights,
                                     std::uint32_t max_batch, int halves,
                                     hipStream_t stream, std::string* why) {
  const auto refuse = [why](std::string text) {
    *why = std::move(text);
    return std::unique_ptr<QwNpu>();
  };
  const auto request = ::superroc::npu::ReadNpuRequest(why);
  if (!request) {
    return nullptr;
  }
  const std::string& dir = request->programs;

  const core::ModelConfig& config = weights.config;
  const std::uint32_t k = config.hidden_size;
  const std::uint32_t columns = config.intermediate_size;
  const bool other_family = config.attention_only || config.lfm2 ||
                            config.flint || config.inkling2 || config.llama ||
                            config.expert_count != 0;
  if (other_family || k == 0 || k % 64 != 0 || columns < 2 * kSliceColumns ||
      columns % kGpuTile != 0 || max_batch > kProgramRows) {
    return refuse("not prepared for this model");
  }
  for (const auto& layer : weights.layers) {
    if (layer.ffn_gate.empty() || layer.ffn_up.empty() ||
        !::superroc::npu::IsStageableWeightType(layer.ffn_gate.type) ||
        !::superroc::npu::IsStageableWeightType(layer.ffn_up.type)) {
      return refuse("not prepared for this file's weight types");
    }
  }
  if (DenseHasFp5(weights)) {
    return refuse("not prepared for this file's weight types");
  }
  const std::uint32_t all = columns / kSliceColumns;
  // Alone, a piece leaves the NPU only the time in which the GPU computes the
  // other columns of the same product: a quarter of them. Of two pieces, one
  // gives it the whole time that the other keeps the GPU busy.
  const std::uint32_t alone = std::max(all / 4, 1U);
  // More than three quarters is more than the NPU gets done in that time.
  const std::uint32_t most = std::max((3 * all + 2) / 4, 1U);
  std::uint32_t slices = NumberFromEnv("SUPERROC_NPU_FFN_SLICES",
                                       halves == 2 ? most : alone, 1, all);
  if (slices == 0) {
    return refuse("SUPERROC_NPU_FFN_SLICES must be 1 to " +
                  std::to_string(all));
  }

  const auto files = ::superroc::npu::ProgramFilesFor(dir, kProgramRows, k);
  std::string error;
  if (!::superroc::npu::VerifyProgram(files, kProgramRows, k, &error)) {
    return refuse(error);
  }
  auto gemm = ::superroc::npu::NpuGemm::Create(
      {files.xclbin, files.insts, kProgramRows, kProgramRows, k, kSliceColumns},
      request->facts, &error);
  if (gemm == nullptr) {
    return refuse(error);
  }

  const std::size_t a_bytes = gemm->ABytes();
  const std::size_t b_bytes = gemm->BBytes();
  const std::size_t c_bytes = gemm->CBytes();
  const std::size_t layers = weights.layers.size();
  const std::size_t per_slice = 2 * (layers * b_bytes + halves * c_bytes);
  const auto needed = [&](std::uint32_t n) {
    return n * per_slice + halves * a_bytes;
  };
  // The NPU's copy of the weights comes on top of the model. It may take only
  // what is left after a reserve for the conversations and the drafter.
  const std::size_t reserve = request->keep_free;
  const std::size_t available = AvailableMemory();
  const std::uint32_t wanted = slices;
  slices = ::superroc::npu::SlicesThatFit(wanted, per_slice, halves * a_bytes,
                                          available, reserve);
  if (slices == 0) {
    return refuse("the NPU's copy of the weights needs " + Gib(needed(1)) +
                  " or more, of the free " + Gib(available) + " " +
                  Gib(reserve) + " stay free");
  }

  auto npu = std::unique_ptr<QwNpu>(new QwNpu());
  npu->gemm_ = std::move(gemm);
  npu->stream_ = stream;
  npu->programs_ = dir;
  npu->k_ = k;
  npu->columns_ = columns;
  npu->slices_ = slices;
  npu->paired_ = slices;
  npu->to_measure_ = halves == 2 && GetEnv("SUPERROC_NPU_FFN_SLICES") == nullptr
                         ? kMeasured
                         : 0;
  npu->alone_ = halves == 2 ? std::min(alone, slices) : slices;
  const auto buffer = [&](std::size_t bytes, int* id) {
    *id = npu->gemm_->NewBuffer(bytes, &error);
    return *id >= 0;
  };
  const auto shared = [&](std::size_t bytes, int* id, std::uint8_t** device) {
    if (!buffer(bytes, id)) {
      return false;
    }
    *device = static_cast<std::uint8_t*>(npu->gemm_->Device(*id));
    return *device != nullptr;
  };
  for (int h = 0; h < halves; ++h) {
    Half& half = npu->halves_[h];
    half.c.resize(std::size_t{2} * slices);
    half.c_device.resize(half.c.size());
    bool ok = shared(a_bytes, &half.a, &half.a_device);
    for (std::size_t j = 0; ok && j < half.c.size(); ++j) {
      ok = shared(c_bytes, &half.c[j], &half.c_device[j]);
    }
    if (!ok) {
      return refuse("no memory for the NPU: " + error);
    }
  }
  // Layer by layer, so that one layer's tensors at most are on the host.
  npu->b_.resize(layers);
  for (std::size_t l = 0; l < layers; ++l) {
    std::vector<int>& ids = npu->b_[l];
    ids.resize(std::size_t{2} * slices);
    std::vector<::superroc::npu::WeightSliceJob> jobs;
    std::array<std::vector<std::uint8_t>, 2> host;
    for (int which = 0; which < 2; ++which) {
      const models::QwenTensorRef& tensor =
          which == 0 ? weights.layers[l].ffn_gate : weights.layers[l].ffn_up;
      const int type = static_cast<int>(tensor.type);
      const std::size_t row_bytes = ::superroc::npu::WeightRowBytes(type, k);
      const std::size_t first = columns - slices * kSliceColumns;
      host[which].resize((columns - first) * row_bytes);
      if (hipMemcpy(
              host[which].data(),
              static_cast<const std::uint8_t*>(tensor.data) + first * row_bytes,
              host[which].size(), hipMemcpyDeviceToHost) != hipSuccess) {
        return refuse("the weights could not be read back");
      }
      for (std::uint32_t j = 0; j < slices; ++j) {
        int& id = ids[which * slices + j];
        if (!buffer(b_bytes, &id)) {
          return refuse("no memory for the NPU: " + error);
        }
        jobs.push_back({type, host[which].data(),
                        std::size_t{j} * kSliceColumns, row_bytes,
                        static_cast<std::uint8_t*>(npu->gemm_->Host(id))});
      }
    }
    if (!::superroc::npu::PrepareWeightSlicesParallel(jobs.data(), jobs.size(),
                                                      k)) {
      return refuse("the weights could not be prepared");
    }
    for (const int id : ids) {
      if (!npu->gemm_->FinalizeWeights(id)) {
        return refuse("the NPU did not take the weights");
      }
    }
  }

  // Nothing past this point can fail, so a Create that refuses takes
  // nothing away from the count.
  prompt_rows.store(kProgramRows, std::memory_order_relaxed);
  users.Add();
  std::fprintf(stderr,
               "superroc: npu prefill on: gate and up of %zu layers, %u of %u "
               "slices%s, %s of memory\n",
               layers, slices, all,
               slices < wanted ? " (what the free memory allows)" : "",
               Gib(needed(slices)).c_str());
  return npu;
}

std::uint32_t QwNpu::Begin(int half, bool paired, std::uint32_t layer,
                           const void* x, std::uint32_t rows) {
  Half& h = halves_[half];
  if (rows < (paired ? kMinRowsPaired : kMinRowsAlone) || rows > kProgramRows ||
      h.open || h.a < 0 || !healthy_ || !gemm_->Healthy()) {
    return 0;
  }
  // One run takes the whole piece: rows past its end are encoded as zeros.
  const std::uint32_t run_rows = ::superroc::npu::ProgramRowsForRows(rows);
  std::string error;
  const int program = gemm_->ProgramForRows(rows, k_, programs_, &error);
  if (program < 0) {
    return 0;
  }
  const std::uint32_t count = paired ? paired_ : alone_;
  h.first = slices_ - count;
  std::vector<int> b;
  std::vector<int> c;
  for (const std::uint32_t which : {0U, slices_}) {
    const auto from = static_cast<std::ptrdiff_t>(which + h.first);
    const auto to = static_cast<std::ptrdiff_t>(which + slices_);
    b.insert(b.end(), b_[layer].begin() + from, b_[layer].begin() + to);
    c.insert(c.end(), h.c.begin() + from, h.c.begin() + to);
  }
  if (!::superroc::npu::LaunchNpuActivationGroups(x, h.a_device, rows, run_rows,
                                                  k_, stream_) ||
      !gemm_->Submit(stream_, h.a, b.data(), c.data(),
                     static_cast<int>(c.size()), program)) {
    healthy_ = false;
    return 0;
  }
  h.ticket = gemm_->Ticket();
  h.rows = rows;
  h.open = true;
  queued_ = true;
  pass_paired_ = paired;
  ++pass_layers_;
  pass_runs_ += static_cast<std::uint32_t>(c.size());
  return count * kSliceColumns;
}

bool QwNpu::Finish(int half, void* act, std::uint32_t ldy) {
  Half& h = halves_[half];
  if (!h.open) {
    return false;
  }
  h.open = false;
  // Only the passes that find the best share need the length of the waits; the
  // others wait without the host.
  bool ok = to_measure_ > 0 ? gemm_->Wait(stream_, h.ticket)
                            : gemm_->QueueWait(stream_, h.ticket);
  last_ticket_ = h.ticket;
  for (std::uint32_t j = h.first; ok && j < slices_; ++j) {
    ok = ::superroc::npu::LaunchNpuLandSwiGLUF16(
        h.c_device[j], h.c_device[slices_ + j], h.rows, act, ldy,
        columns_ - (slices_ - j) * kSliceColumns, stream_);
  }
  healthy_ = healthy_ && ok;
  return ok;
}

void QwNpu::ResetPass() {
  // A pass that threw can leave a piece open, and its run still reads the
  // activation buffer. Wait for it as Finish does, then for the queue, before
  // the buffer is filled again; nothing here may throw.
  for (Half& h : halves_) {
    if (h.open) {
      try {
        (void)gemm_->Wait(stream_, h.ticket);
      } catch (const std::exception&) {
        // The wait could not be queued; the sync below still holds the GPU.
      }
      h.open = false;
    }
  }
  (void)hipStreamSynchronize(stream_);
  queued_ = false;  // Or EndPass would fail the next prompt for this one.
  pass_layers_ = 0;
  pass_runs_ = 0;
  pass_paired_ = false;
  pass_start_ = std::chrono::steady_clock::now();
  pass_busy_ = gemm_->BusySeconds();
  pass_waited_ = gemm_->WaitedSeconds();
}

void QwNpu::DropSpareSlices() {
  const std::uint32_t kept = std::max(paired_, alone_);
  const std::uint32_t spare = slices_ - kept;
  // The first slices of the gate half and of the up half are the spare ones.
  const auto erase = [&](auto& row) {
    const auto up = row.begin() + static_cast<std::ptrdiff_t>(slices_);
    row.erase(up, up + static_cast<std::ptrdiff_t>(spare));
    row.erase(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(spare));
  };
  const auto free = [&](std::vector<int>& ids) {
    for (std::uint32_t j = 0; j < spare; ++j) {
      gemm_->FreeBuffer(ids[j]);
      gemm_->FreeBuffer(ids[slices_ + j]);
    }
    erase(ids);
  };
  std::size_t bytes = 0;
  for (std::vector<int>& ids : b_) {
    free(ids);
    bytes += 2 * spare * gemm_->BBytes();
  }
  for (Half& h : halves_) {
    if (h.a >= 0) {
      free(h.c);
      erase(h.c_device);
      bytes += 2 * spare * gemm_->CBytes();
    }
  }
  slices_ = kept;
  std::fprintf(stderr,
               "superroc: npu prefill: %u slices keep the NPU as long as the "
               "GPU, %s of memory given back\n",
               paired_, Gib(bytes).c_str());
}

std::size_t QwNpu::WeightCopyBytes() const noexcept {
  if (!gemm_) {
    return 0;
  }
  const std::size_t slice_bytes = gemm_->BBytes();
  std::size_t bytes = 0;
  for (const auto& ids : b_) {
    bytes += ids.size() * slice_bytes;
  }
  return bytes;
}

bool QwNpu::EndPass(std::size_t rows) {
  if (!queued_) {
    return true;
  }
  queued_ = false;
  // Every wait is over once the queue is empty, so the last one's outcome is
  // known, and an earlier failure has already taken the NPU out.
  if (hipStreamSynchronize(stream_) == hipSuccess && healthy_ &&
      gemm_->Settled(last_ticket_) && gemm_->Healthy()) {
    const double busy = gemm_->BusySeconds() - pass_busy_;
    const double waited = gemm_->WaitedSeconds() - pass_waited_;
    const double all = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - pass_start_)
                           .count();
    if (::superroc::npu::TraceOn()) {
      std::fprintf(stderr,
                   "npu-trace: rows=%zu layers=%u runs=%u slices=%u ms=%.1f "
                   "npu=%.1f gpu-waits=%.1f\n",
                   rows, pass_layers_, pass_runs_,
                   pass_paired_ ? paired_ : alone_, 1e3 * all, 1e3 * busy,
                   1e3 * waited);
    }
    if (pass_paired_ && to_measure_ > 0 && rows >= kProgramRows) {
      --to_measure_;
      paired_ =
          ::superroc::npu::BalancedSlices(paired_, slices_, all - waited, busy);
      if (to_measure_ == 0) {
        DropSpareSlices();
      }
    }
    return true;
  }
  healthy_ = false;
  prompt_rows.store(0, std::memory_order_relaxed);
  std::fprintf(stderr, "superroc: npu prefill off: %s\n",
               gemm_->LastError().c_str());
  return false;
}

std::size_t QwenNpuWeightCopyCeilingBytes(
    const models::QwenModelWeights& weights, std::uint32_t max_batch) {
  const core::ModelConfig& config = weights.config;
  const std::uint32_t k = config.hidden_size;
  const std::uint32_t columns = config.intermediate_size;
  // The model a Create takes: the ceiling is for it alone.
  if (config.attention_only || config.lfm2 || config.flint || config.inkling2 ||
      config.llama || config.expert_count != 0 || k == 0 || k % 64 != 0 ||
      columns < 2 * kSliceColumns || columns % kGpuTile != 0 ||
      max_batch > kProgramRows) {
    return 0;
  }
  for (const auto& layer : weights.layers) {
    if (layer.ffn_gate.empty() || layer.ffn_up.empty() ||
        !::superroc::npu::IsStageableWeightType(layer.ffn_gate.type) ||
        !::superroc::npu::IsStageableWeightType(layer.ffn_up.type)) {
      return 0;
    }
  }
  if (DenseHasFp5(weights)) {
    return 0;
  }
  std::string why;
  if (!::superroc::npu::ReadNpuRequest(&why).has_value()) {
    return 0;
  }
  // Every gate and up column in the NPU's own encoding: more than any split
  // holds, and what Create asks for when the memory allows it.
  return weights.layers.size() * 2U *
         (::superroc::npu::EncodedTileBytes(std::size_t{k} * kSliceColumns) *
          (columns / kSliceColumns));
}

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
