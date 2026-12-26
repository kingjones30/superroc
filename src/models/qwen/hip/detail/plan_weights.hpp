#pragma once
#include "src/core/gguf_reader.hpp"

namespace superroc::hip {
// Uses the same tensor list and planner as actual uploads. No execution
// context, KV, model weight arena, sidecar or server is created.
void PrintWeightPlan(const core::GgufReader& reader, unsigned cpu_layers);
}  // namespace superroc::hip
