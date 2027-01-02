# Hy4.1 Flash: configuration, weight binding, the Engram table and
# the chat form (CPU).
add_library(superroc_hy4_flash STATIC
  chat.cpp
  config.cpp
  engram_table.cpp
  weights.cpp)
target_include_directories(superroc_hy4_flash PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_hy4_flash PUBLIC superroc_core)

# The model-private ROCm kernels and the forward pass.
if (ENGINE_ENABLE_HIP)
  set(HY4_FLASH_ROCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
  set(HY4_FLASH_HIP_SOURCES
    ${HY4_FLASH_ROCM_DIR}/dfly.hip
    ${HY4_FLASH_ROCM_DIR}/engram.hip
    ${HY4_FLASH_ROCM_DIR}/hc4.hip
    ${HY4_FLASH_ROCM_DIR}/kpool.hip
    ${HY4_FLASH_ROCM_DIR}/mla.hip
    ${HY4_FLASH_ROCM_DIR}/band.hip
    ${HY4_FLASH_ROCM_DIR}/heads.hip
    ${HY4_FLASH_ROCM_DIR}/moe.hip)
  add_library(superroc_hy4_flash_kernels STATIC
    ${HY4_FLASH_HIP_SOURCES})
  set_source_files_properties(${HY4_FLASH_HIP_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_hy4_flash_kernels PROPERTIES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_hy4_flash_kernels PUBLIC
    ${PROJECT_SOURCE_DIR})
  target_compile_options(superroc_hy4_flash_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_hy4_flash_kernels PUBLIC
    superroc_core superroc_qwen38_flash_next hip::host)

  target_sources(superroc_hy4_flash PRIVATE engine.cpp dfly.cpp)
  target_compile_definitions(superroc_hy4_flash PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(superroc_hy4_flash
    PUBLIC superroc_hy4_flash_kernels superroc_core hip::host)
endif()
