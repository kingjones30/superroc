#ifndef SUPERROC_CORE_QUANT_STOCK_EXPERTS_HPP_
#define SUPERROC_CORE_QUANT_STOCK_EXPERTS_HPP_

// Routed experts of a stock file through the routed K-quant kernels.
//
// A stock file keeps its weights exactly as published: the projections stay
// in their GGUF blocks on the device, and this helper only stages the
// activations. For one caller it builds the compacted (expert, token tile)
// map and the padded row lists outside the other routed-expert family, then
// runs the gate/up and down projections of every listed type and combines
// the slots with the caller's weights into F32 rows.
//
// The interface is two calls: Init sizes the scratch for at most max_rows
// rows, and Run takes the two projections (or one merged gate/up matrix),
// the per-slot expert ids and combine weights on the host, the input rows
// and the optional per-expert output scales on the device, and leaves the
// combined F32 rows on the device.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::quant {

// One stacked expert projection as stored in the file: expert 0 owns the
// first rows*cols values, expert e starts at e * rows * RowBytes(type).
struct StockExpertMat {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t rows{0};
  std::uint64_t cols{0};
};

// How the up projection turns into the down projection's input rows.
enum class StockActivation : std::uint8_t {
  // No gate matrix: down runs on act(up), act(x) = max(0, 16*tanh(x/16))^2.
  kClampedRelu = 0,
  // One merged [k][2*ff] matrix: the first half is the gate rows, the
  // second the up rows, and mid = situ(gate, up) with the params below.
  kMergedSitu = 1,
  // Two separate [k][ff] matrices of the same shape and type (gate and
  // up): mid = silu(gate) * up per slot, silu(x) = x / (1 + exp(-x)).
  kSwiGlu = 2,
};

// The SITU shape of the merged path: act = beta*tanh(g/beta)/(1+exp(-g))
// times (linear_beta*tanh(u/linear_beta), or u when linear_beta is 0).
struct StockSituParams {
  float beta{1.0F};
  float linear_beta{0.0F};
};

// Device scratch sized by Init, plus the host tile map reused by Run.
struct StockExpertsHandle {
  void* tiles{nullptr};
  void* pad_bounds{nullptr};
  void* rows_in{nullptr};
  void* rows_out{nullptr};
  void* weights_dev{nullptr};
  void* x_half{nullptr};
  void* mid_half{nullptr};
  void* pack_half{nullptr};
  void* gate_half{nullptr};
  void* down_half{nullptr};
  // Per-row exact power-of-two scales: row_scale[rows] undoes the input
  // downscale, slot_scale[chunk slots] undoes the mid downscale.
  void* row_scale{nullptr};
  void* slot_scale{nullptr};
  // The exact lists (tiles, bucket starts, rows in, rows out, weights) in one
  // block, so a step uploads them with one copy.
  void* map{nullptr};
  bool merged{false};
  bool separate{false};
  std::uint32_t chunk_rows{0};
  std::uint32_t slots_per_row{0};
  std::uint32_t max_experts{0};
  std::uint32_t k_in{0};
  std::uint32_t mid_width{0};
  std::uint32_t m_down{0};
  std::uint32_t k_down{0};
  std::vector<std::int32_t> host_tiles;
  std::vector<std::int32_t> host_bounds;
  std::vector<std::int32_t> host_in;
  std::vector<std::int32_t> host_out;
  std::vector<float> host_weights;
  std::vector<std::int32_t> host_ids;
  std::vector<std::int32_t> host_map;
  bool ok{false};
};

struct StockExpertsRunArgs {
  // The up projection (kClampedRelu) or the merged gate/up matrix
  // (kMergedSitu, rows are 2 * ff). The down projection always runs.
  // kSwiGlu uses gate plus up, two separate matrices of the same shape
  // and type (each [ff][k_in]).
  StockExpertMat up;
  StockExpertMat gate;
  StockExpertMat down;
  // [rows * slots] expert ids and combine weights, host side.
  const std::int32_t* ids_host{nullptr};
  const float* weights_host{nullptr};
  // Optional device side ids/weights: when set, Run reads the ids back
  // itself after its own stream wait and uses the device weights in
  // place for the combine (no upload). Host arrays keep working.
  const std::int32_t* ids_device{nullptr};
  const float* weights_device{nullptr};
  // [rows * k_in] F32 input rows, device side.
  const float* rows_device{nullptr};
  std::uint32_t rows{0};
  std::uint32_t slots{0};
  std::uint32_t n_experts{0};
  // Optional per-expert output scales ([n_experts] F32, device side); a null
  // scale runs the plain routed kernel for that projection.
  const float* up_scales_device{nullptr};
  const float* down_scales_device{nullptr};
  // [rows * m_down] combined F32 rows, device side.
  float* out_device{nullptr};
  StockActivation activation{StockActivation::kClampedRelu};
  StockSituParams situ;
  // Optional fused output norm: out = rmsnorm(acc, gain) with eps; a null
  // gain leaves the plain weighted sum.
  const float* norm_gain_device{nullptr};
  float norm_eps{1e-5F};
  // The stream every launch and upload runs on.
  void* stream{nullptr};
};

// Whether the routed kernels serve this projection shape (no launch).
[[nodiscard]] bool StockExpertsTypeServed(core::GgmlType type, std::size_t m,
                                          std::size_t k) noexcept;

// Sizes the scratch for at most max_rows rows of slots_per_row slots over at
// most max_experts experts. k_in is the input width, mid_width the up rows
// (ff, or 2 * ff for a merged gate/up matrix), m_down/k_down the down shape.
// A merged gate/up matrix also stages the packed SITU rows; a separate
// gate/up pair (kSwiGlu) stages the second projection only when
// separate_gate_up asks for it.
[[nodiscard]] bool StockExpertsInit(
    StockExpertsHandle* handle, std::uint32_t max_rows,
    std::uint32_t slots_per_row, std::uint32_t max_experts, std::uint32_t k_in,
    std::uint32_t mid_width, std::uint32_t m_down, std::uint32_t k_down,
    bool merged_gate_up, void* stream, std::string* error_msg,
    bool separate_gate_up = false);
void StockExpertsDestroy(StockExpertsHandle* handle);

// Reuses the handle when it already serves this shape and activation,
// otherwise re-runs Init. One handle per session is enough.
[[nodiscard]] bool StockExpertsEnsure(
    StockExpertsHandle* handle, std::uint32_t max_rows,
    std::uint32_t slots_per_row, std::uint32_t max_experts, std::uint32_t k_in,
    std::uint32_t mid_width, std::uint32_t m_down, std::uint32_t k_down,
    StockActivation activation, void* stream, std::string* error_msg);

// Runs the two projections over rows of slots and combines the slots with
// weights_host into out_device. Returns false with error_msg set when a
// shape is not served or a launch fails; nothing is queued then.
[[nodiscard]] bool StockExpertsRun(StockExpertsHandle* handle,
                                   const StockExpertsRunArgs& args,
                                   std::string* error_msg);

}  // namespace superroc::quant

#endif  // SUPERROC_CORE_QUANT_STOCK_EXPERTS_HPP_
