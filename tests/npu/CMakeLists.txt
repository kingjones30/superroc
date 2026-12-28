function(add_npu_cpu_test target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE superroc_npu_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "cpu;npu" TIMEOUT 120)
endfunction()

add_npu_cpu_test(npu_platform_gate_test platform_gate_test.cpp)
add_npu_cpu_test(npu_config_test npu_config_test.cpp)
add_npu_cpu_test(npu_program_cache_test npu_program_cache_test.cpp)
add_npu_cpu_test(npu_runtime_test npu_runtime_test.cpp)
add_npu_cpu_test(npu_codecs_test qwen_codecs_test.cpp)
add_npu_cpu_test(npu_weight_rows_test weight_dequant_test.cpp)
add_npu_cpu_test(npu_weight_prep_test weight_prep_test.cpp)
add_npu_cpu_test(npu_users_test npu_users_test.cpp)
# These two compile the array's own source for the processor.
foreach (test level_blocks level_run)
  add_npu_cpu_test(npu_${test}_test ${test}_test.cpp)
  target_include_directories(npu_${test}_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/array_model
    ${PROJECT_SOURCE_DIR}/tools/npu/array4/kernel)
  target_compile_options(npu_${test}_test PRIVATE -Wno-unknown-pragmas)
endforeach ()
# The same packer and decoder check, built for step sets 2 and 3: one set
# per process, as with the images (tools/npu/array4/build.sh).
foreach (set 2 3)
  add_npu_cpu_test(npu_level_blocks_set${set}_test level_blocks_test.cpp)
  target_compile_definitions(npu_level_blocks_set${set}_test PRIVATE
    SUPERROC_STEP_SET=${set})
  target_include_directories(npu_level_blocks_set${set}_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/array_model
    ${PROJECT_SOURCE_DIR}/tools/npu/array4/kernel)
  target_compile_options(npu_level_blocks_set${set}_test PRIVATE
    -Wno-unknown-pragmas)
endforeach ()

if (ENGINE_ENABLE_HIP)
  # A library that stands in for the NPU: it computes the same products in the
  # same number format on the GPU, or only takes the time they would need. With
  # it the whole path runs on a machine without an NPU.
  add_library(superroc_npu_model_traffic STATIC npu_model_traffic.cpp)
  target_include_directories(superroc_npu_model_traffic
    PUBLIC ${PROJECT_SOURCE_DIR})
  set_target_properties(superroc_npu_model_traffic PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  add_library(superroc_npu_model SHARED npu_model_backend.hip)
  set_source_files_properties(npu_model_backend.hip PROPERTIES LANGUAGE HIP)
  target_compile_definitions(superroc_npu_model PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(superroc_npu_model PRIVATE superroc_npu_core
    superroc_npu_model_traffic hip::device hip::host roc::hipblas)
  set_target_properties(superroc_npu_model PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden)

  # A library of another version of the engine: the factory without the
  # version. The loader must refuse it, so it needs no device and no NPU.
  add_library(superroc_npu_plugin_no_abi SHARED npu_plugin_no_abi.cpp)
  target_link_libraries(superroc_npu_plugin_no_abi PRIVATE superroc_npu_core)
  set_target_properties(superroc_npu_plugin_no_abi PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    CXX_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)

  # GPU, no NPU.
  function(add_npu_gpu_test target source)
    add_executable(${target} ${source})
    set_source_files_properties(${source} PROPERTIES LANGUAGE HIP)
    target_link_libraries(${target} PRIVATE superroc_npu_stage superroc_npu_run)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES LABELS "gpu;npu" TIMEOUT 300
      ENVIRONMENT "SUPERROC_NPU_PLUGIN=$<TARGET_FILE:superroc_npu_model>")
    add_dependencies(${target} superroc_npu_model)
  endfunction()

  add_npu_gpu_test(npu_stage_gpu_test npu_stage_gpu_test.cpp)
  add_npu_gpu_test(npu_wait_outcome_test npu_wait_outcome_test.cpp)
  add_npu_gpu_test(npu_plugin_test npu_plugin_test.cpp)
  set_tests_properties(npu_plugin_test PROPERTIES
    ENVIRONMENT "SUPERROC_NPU_PLUGIN=$<TARGET_FILE:superroc_npu_model>;SUPERROC_NPU_PLUGIN_NOABI=$<TARGET_FILE:superroc_npu_plugin_no_abi>")
  add_dependencies(npu_plugin_test superroc_npu_plugin_no_abi)
  add_npu_gpu_test(npu_model_test npu_model_test.cpp)
  add_npu_gpu_test(npu_ffn_cols_gpu_test npu_ffn_cols_gpu_test.cpp)
  target_link_libraries(npu_ffn_cols_gpu_test PRIVATE superroc_core)
endif()
add_npu_cpu_test(npu_serve_status_test serve_status_test.cpp)
