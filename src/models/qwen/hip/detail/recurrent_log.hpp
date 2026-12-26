#pragma once

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/recurrent_rows.hpp"

namespace superroc::hip::detail {

/// The recurrent half of one layer in a pass that `arena` began as `pass`.
/// `rows` names the rows; the layer, its states and its logs are filled in.
inline void LaunchLoggedRecurrence(
    const QwenGpuArena& arena, const RecurrentLogPass& pass,
    const core::ModelConfig& config, const models::QwenLayerWeights& layer,
    std::uint32_t layer_index, const RecurrentRows& rows, hipStream_t stream) {
  const std::size_t index = config.SsmLayerIndex(layer_index);
  RecurrentRows all = arena.LoggedLayer(index);
  all.qkv = rows.qkv;
  all.alpha = rows.alpha;
  all.beta = rows.beta;
  all.alpha_stride = rows.alpha_stride;
  all.gate = rows.gate;
  all.out = rows.out;
  all.codes = rows.codes;
  all.scales = rows.scales;
  all.rows = rows.rows;
  all.conv = static_cast<const float*>(layer.ssm_conv1d.data);
  all.decay = static_cast<const float*>(layer.ssm_a.data);
  all.step = static_cast<const float*>(layer.ssm_dt.data);
  all.norm = static_cast<const float*>(layer.ssm_norm.data);
  all.conv_state = pass.conv + index * all.qkv_size * config.ssm_conv_kernel;
  all.state = pass.state + index * config.ssm_time_step_rank *
                               std::size_t{config.ssm_state_size} *
                               config.SsmValueSize();
  all.place = pass.place;
  all.live = pass.live;
  all.slots = pass.slots;
  if (!TryLaunchRecurrentRows(all, stream))
    throw std::logic_error("a logged pass has no recurrent launch");
}

}  // namespace superroc::hip::detail

#endif  // defined(ENGINE_ENABLE_HIP)
