#include "src/models/qwen38_flash_next/kernels/rocm/gate_npu.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <utility>

#include "src/npu/npu_config.hpp"
#include "src/npu/npu_request.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/weight_prep.hpp"
#include "src/npu/weight_rows.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

using ::superroc::npu::Gib;
using ::superroc::npu::kProgramRows;
using ::superroc::npu::kSliceColumns;

// A shorter piece leaves the NPU less time than its runs need.
constexpr std::uint32_t kMinRows = 1536;

// SUPERROC_NPU_GATE_TEST: what each part costs. 1 = no run on the NPU, 2 = its
// results are not decoded either, 3 = like 1, but the rows are encoded, 4 =
// like 3, with the hand-over between GPU and host. The gate is then wrong; for
// timing only.
// SUPERROC_NPU_GATE_MIN_ROWS lowers the limit so that a text of short passes
// can be scored with the NPU.
std::uint32_t MinRows() {
  static const std::uint32_t value = [] {
    const char* v = std::getenv("SUPERROC_NPU_GATE_MIN_ROWS");
    const long rows = v != nullptr ? std::strtol(v, nullptr, 10) : 0;
    return rows > 0 ? static_cast<std::uint32_t>(rows) : kMinRows;
  }();
  return value;
}

int TestParts() {
  static const int value = [] {
    const char* v = std::getenv("SUPERROC_NPU_GATE_TEST");
    return v != nullptr && v[0] >= '1' && v[0] <= '4' ? v[0] - '0' : 0;
  }();
  return value;
}

}  // namespace

GateNpu::~GateNpu() {
  // Waits in the queue still use what goes away here.
  (void)hipStreamSynchronize(stream_);
}

std::unique_ptr<GateNpu> GateNpu::Create(
    const std::vector<Source>& layers, std::uint32_t width,
    std::uint32_t columns, hipStream_t stream, std::string* why,
    const char* what, std::uint32_t max_rows, const GateNpu* beside) {
  const auto refuse = [why](std::string text) {
    *why = std::move(text);
    return std::unique_ptr<GateNpu>();
  };
  const auto request = ::superroc::npu::ReadNpuRequest(why);
  if (!request) {
    return nullptr;
  }
  std::size_t used = 0;
  for (const Source& layer : layers) {
    if (layer.data == nullptr) {
      continue;
    }
    ++used;
    if (!::superroc::npu::IsStageableWeightType(
            static_cast<core::GgmlType>(layer.type))) {
      return refuse("not prepared for this file's weight types");
    }
  }
  if (used == 0 || width == 0 || width % 64 != 0 || columns == 0 ||
      columns % kSliceColumns != 0) {
    return refuse("not prepared for this model");
  }
  const auto files =
      ::superroc::npu::ProgramFilesFor(request->programs, kProgramRows, width);
  std::string error;
  if (!::superroc::npu::VerifyProgram(files, kProgramRows, width, &error)) {
    return refuse(error);
  }
  std::shared_ptr<::superroc::npu::NpuGemm> gemm =
      beside != nullptr ? beside->gemm_
                        : ::superroc::npu::NpuGemm::Create(
                              {files.xclbin, files.insts, kProgramRows,
                               kProgramRows, width, kSliceColumns},
                              request->facts, &error);
  if (gemm == nullptr) {
    return refuse(error);
  }
  auto npu = std::unique_ptr<GateNpu>(new GateNpu());
  npu->stream_ = stream;
  npu->what_ = what;
  npu->gemm_ = std::move(gemm);
  npu->programs_ = request->programs;
  npu->width_ = width;
  npu->slices_ = columns / kSliceColumns;
  auto& g = *npu->gemm_;
  // The sizes for this width; the lender's own sizes are those of its width.
  const std::size_t input_bytes =
      ::superroc::npu::EncodedTileBytes(std::size_t{kProgramRows} * width);
  const std::size_t slice_bytes =
      ::superroc::npu::EncodedTileBytes(std::size_t{width} * kSliceColumns);
  const std::size_t pieces =
      std::max<std::size_t>(1, (max_rows + kProgramRows - 1) / kProgramRows);
  const std::size_t bytes = used * npu->slices_ * slice_bytes +
                            pieces * (input_bytes + npu->slices_ * g.CBytes());
  const std::size_t available = ::superroc::npu::AvailableMemory();
  if (available < request->keep_free + bytes) {
    return refuse("the NPU's copy of the weights needs " + Gib(bytes) +
                  ", of the free " + Gib(available) + " " +
                  Gib(request->keep_free) + " stay free");
  }
  // A lender lives on, so a refusal from here on returns what was taken.
  const auto give_back = [&](std::string text) {
    npu->FreeBuffers();
    return refuse(std::move(text));
  };
  const auto shared = [&](std::size_t size, int* id, std::uint8_t** device) {
    *id = g.NewBuffer(size, &error);
    *device = *id < 0 ? nullptr : static_cast<std::uint8_t*>(g.Device(*id));
    return *device != nullptr;
  };
  npu->slots_.resize(pieces);
  bool ok = true;
  for (Slot& slot : npu->slots_) {
    slot.results.resize(npu->slices_, -1);
    slot.results_device.resize(npu->slices_, nullptr);
    ok = ok && shared(input_bytes, &slot.input, &slot.input_device);
    for (std::uint32_t j = 0; ok && j < npu->slices_; ++j) {
      ok = shared(g.CBytes(), &slot.results[j], &slot.results_device[j]);
    }
  }
  if (!ok) {
    return give_back("no memory for the NPU: " + error);
  }
  npu->weights_.resize(layers.size());
  std::vector<std::uint8_t> host;
  for (std::size_t l = 0; l < layers.size(); ++l) {
    if (layers[l].data == nullptr) {
      continue;
    }
    const std::size_t row_bytes =
        ::superroc::npu::WeightRowBytes(layers[l].type, width);
    host.resize(columns * row_bytes);
    if (hipMemcpy(host.data(), layers[l].data, host.size(),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return give_back("the weights could not be read back");
    }
    std::vector<int>& ids = npu->weights_[l];
    std::vector<::superroc::npu::WeightSliceJob> jobs;
    for (std::uint32_t j = 0; j < npu->slices_; ++j) {
      const int id = g.NewBuffer(slice_bytes, &error);
      if (id < 0) {
        return give_back("no memory for the NPU: " + error);
      }
      ids.push_back(id);
      jobs.push_back({layers[l].type, host.data(),
                      std::size_t{j} * kSliceColumns, row_bytes,
                      static_cast<std::uint8_t*>(g.Host(id))});
    }
    if (!::superroc::npu::PrepareWeightSlicesParallel(jobs.data(), jobs.size(),
                                                      width)) {
      return give_back("the weights could not be prepared");
    }
    for (const int id : ids) {
      if (!g.FinalizeWeights(id)) {
        return give_back("the NPU did not take the weights");
      }
    }
  }
  std::fprintf(stderr,
               "superroc: npu prefill on: %s of %zu layers, %s of memory\n",
               what, used, Gib(bytes).c_str());
  return npu;
}

void GateNpu::FreeBuffers() {
  const auto free = [this](int& id) {
    if (id >= 0) {
      gemm_->FreeBuffer(id);
      id = -1;
    }
  };
  for (Slot& slot : slots_) {
    free(slot.input);
    for (int& id : slot.results) {
      free(id);
    }
  }
  for (std::vector<int>& ids : weights_) {
    for (int& id : ids) {
      free(id);
    }
  }
}

void GateNpu::CloseAbandoned() {
  if (!open_) {
    return;
  }
  if (TestParts() == 0 || TestParts() == 4) {
    // Its runs still read the rows.
    try {
      (void)gemm_->Wait(stream_, ticket_);
    } catch (const std::exception&) {
      healthy_ = false;
    }
    (void)hipStreamSynchronize(stream_);
  }
  open_ = false;
}

bool GateNpu::Begin(std::size_t layer, const void* x, std::size_t pitch,
                    std::uint32_t rows) {
  CloseAbandoned();
  if (rows < MinRows() || rows > slots_.size() * kProgramRows || !healthy_ ||
      layer >= weights_.size() || weights_[layer].empty() ||
      !gemm_->Healthy()) {
    return false;
  }
  // A program takes one whole piece: rows past its end are encoded as zeros.
  const auto encode = [&](const Slot& slot, std::uint32_t first,
                          std::uint32_t count) {
    return ::superroc::npu::LaunchNpuActivationGroups(
        static_cast<const std::uint8_t*>(x) + 2 * std::size_t{first} * pitch,
        slot.input_device, count, ::superroc::npu::ProgramRowsForRows(count),
        width_, stream_, pitch);
  };
  std::vector<::superroc::npu::NpuRun> runs;
  std::string error;
  for (std::uint32_t first = 0; first < rows; first += kProgramRows) {
    const std::uint32_t count = std::min(rows - first, kProgramRows);
    const int program = gemm_->ProgramForRows(count, width_, programs_, &error);
    if (program < 0) {
      return false;
    }
    const Slot& slot = slots_[first / kProgramRows];
    for (std::uint32_t j = 0; j < slices_; ++j) {
      runs.push_back(
          {slot.input, weights_[layer][j], slot.results[j], program});
    }
  }
  bool ok = true;
  if (TestParts() == 0 || TestParts() >= 3) {
    for (std::uint32_t first = 0; ok && first < rows; first += kProgramRows) {
      ok = encode(slots_[first / kProgramRows], first,
                  std::min(rows - first, kProgramRows));
    }
  }
  if (TestParts() == 4) {
    runs.clear();
  }
  if (ok && (TestParts() == 0 || TestParts() == 4)) {
    ok = gemm_->Submit(stream_, runs);
    ticket_ = gemm_->Ticket();
  }
  if (!ok) {
    healthy_ = false;
    return false;
  }
  rows_ = rows;
  open_ = true;
  ++pass_layers_;
  return true;
}

bool GateNpu::Finish(float* out, std::size_t stride) {
  return Land(out, stride, As::kFloat);
}

bool GateNpu::FinishHalf(void* out, std::size_t stride) {
  return Land(out, stride, As::kHalf);
}

bool GateNpu::FinishSquaredRelu(void* out, std::size_t stride, float limit) {
  return Land(out, stride, As::kSquaredRelu, limit);
}

bool GateNpu::Land(void* out, std::size_t stride, As as, float limit) {
  if (!open_) {
    return false;
  }
  open_ = false;
  if (TestParts() == 2) {
    return true;
  }
  bool ok = (TestParts() != 0 && TestParts() != 4) ||
            gemm_->QueueWait(stream_, ticket_);
  for (std::uint32_t first = 0; first < rows_; first += kProgramRows) {
    const Slot& slot = slots_[first / kProgramRows];
    for (std::uint32_t j = 0; ok && j < slices_; ++j) {
      const std::uint32_t count = std::min(rows_ - first, kProgramRows);
      const std::size_t at = std::size_t{first} * stride;
      const std::uint8_t* groups = slot.results_device[j];
      const std::uint32_t column = j * kSliceColumns;
      if (as == As::kFloat) {
        ok = ::superroc::npu::LaunchNpuLandF32(groups, count,
                                               static_cast<float*>(out) + at,
                                               stride, column, stream_);
      } else {
        auto* halves = static_cast<std::uint8_t*>(out) + 2 * at;
        ok = as == As::kHalf
                 ? ::superroc::npu::LaunchNpuLandF16(groups, count, halves,
                                                     stride, column, stream_)
                 : ::superroc::npu::LaunchNpuLandSquaredReluF16(
                       groups, count, halves, stride, column, limit, stream_);
      }
    }
  }
  healthy_ = healthy_ && ok;
  return ok;
}

bool GateNpu::Settle(std::uint32_t rows, std::string* why) {
  if (pass_layers_ == 0 && healthy_) {
    return true;
  }
  CloseAbandoned();
  if (healthy_ && (TestParts() == 0 || TestParts() == 4)) {
    healthy_ = gemm_->Settled(ticket_);
  }
  const double busy = gemm_->BusySeconds();
  const double waited = gemm_->WaitedSeconds();
  if (::superroc::npu::TraceOn()) {
    std::fprintf(stderr,
                 "npu-trace: %s rows=%u layers=%u npu=%.1f gpu-waits=%.1f\n",
                 what_.c_str(), rows, pass_layers_, 1e3 * (busy - pass_busy_),
                 1e3 * (waited - pass_waited_));
  }
  pass_busy_ = busy;
  pass_waited_ = waited;
  pass_layers_ = 0;
  if (healthy_ && gemm_->Healthy()) {
    return true;
  }
  healthy_ = false;
  *why =
      "the NPU stopped while it computed " + what_ + ": " + gemm_->LastError();
  std::fprintf(stderr, "superroc: npu prefill off: %s\n",
               gemm_->LastError().c_str());
  return false;
}

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // defined(ENGINE_ENABLE_HIP)
