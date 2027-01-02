target_sources(superroc_core PRIVATE slices.cpp)
target_sources(superroc_core PRIVATE ../canvas_positions.cpp)

if (ENGINE_ENABLE_HIP)
  target_sources(superroc_core PRIVATE encoder.hip)
endif()
