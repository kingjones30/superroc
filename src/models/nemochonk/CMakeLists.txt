# NemoChonk model package: config and weight binding, the float32 CPU
# reference forward (CPU), and the model-private ROCm kernels (GDP linear
# attention, trunk streams, DSA attention + indexer, latent MoE).
add_library(superroc_nemochonk STATIC
  chat.cpp
  config.cpp
  reference.cpp
  weights.cpp
  vision/preprocess.cpp
  vision/prompt.cpp)
target_include_directories(superroc_nemochonk PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_nemochonk PUBLIC superroc_core)

# The reference's command-line front end (greedy text, top-5, MTP first-draft
# acceptance, in-turn perplexity, layer dumps). Built by name.
add_executable(nemochonk_ref EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/nemochonk_ref.cpp)
target_link_libraries(nemochonk_ref PRIVATE superroc_nemochonk)

if (ENGINE_ENABLE_HIP)
  set(NC_ROCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
  set(NC_HIP_SOURCES
    ${NC_ROCM_DIR}/decode.hip
    ${NC_ROCM_DIR}/gdp.hip
    ${NC_ROCM_DIR}/hc.hip
    ${NC_ROCM_DIR}/dsa.hip
    ${NC_ROCM_DIR}/moe.hip
    ${NC_ROCM_DIR}/moe_prefill.hip
    ${NC_ROCM_DIR}/dsa_prefill.hip
    ${NC_ROCM_DIR}/gemv.hip
    ${NC_ROCM_DIR}/glue.hip)
  # engine.cpp is the device-resident model (weight arena and sequence state);
  # it stays a C++ translation unit and calls the kernels through their
  # launchers, so it is added beside the HIP sources rather than as one.
  # The image tower is a library of its own, so the language model's kernels
  # keep exactly the compile flags they had.
  set(NC_VISION_SOURCES vision/encoder.hip vision/fused_attention.hip vision/device_input.hip)
  add_library(superroc_nemochonk_vision STATIC ${NC_VISION_SOURCES})
  set_source_files_properties(${NC_VISION_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_nemochonk_vision PROPERTIES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_options(superroc_nemochonk_vision PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_nemochonk_vision PUBLIC
    superroc_nemochonk superroc_qwen38_flash_next hip::host roc::hipblas)

  add_library(superroc_nemochonk_kernels STATIC
    ${NC_HIP_SOURCES}
    engine.cpp)
  set_source_files_properties(${NC_HIP_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_nemochonk_kernels PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_nemochonk_kernels PUBLIC
    ${PROJECT_SOURCE_DIR})
  target_compile_options(superroc_nemochonk_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_nemochonk_kernels PUBLIC
    superroc_nemochonk superroc_nemochonk_vision hip::host)

  # The device-resident front end: the same flags and the same greedy loop as
  # tools/nemochonk_ref.cpp, run through the engine instead of the reference.
  add_executable(nemochonk_gpu EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/nemochonk_gpu.cpp)
  target_link_libraries(nemochonk_gpu PRIVATE superroc_nemochonk_kernels)
  add_executable(nemochonk_check_ppl EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/tools/nemochonk_check_ppl.cpp)  # MEASURE-ONLY
  target_link_libraries(nemochonk_check_ppl PRIVATE superroc_nemochonk_kernels)  # MEASURE-ONLY
endif()
