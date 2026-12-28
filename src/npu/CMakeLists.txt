# The NPU's part of the prompt pass (docs/NPU.md).
#
# The engine links no NPU library. What needs one is a library of its own,
# libsuperroc_npu.so, which the engine loads when it is asked for the NPU and
# the platform allows it. SUPERROC_ENABLE_NPU builds it, against the headers and
# the library of the NPU's driver (XRT). Everything else is always built.
option(SUPERROC_ENABLE_NPU "Build the NPU library (needs XRT)" OFF)

# Host code without a GPU or an NPU: the platform check, the program files, the
# bounded wait, the number format and the weight preparation. The weight codec
# is compiled in rather than linked, so that the tests need no model code.
add_library(superroc_npu_core STATIC
  npu_config.cpp
  npu_program_cache.cpp
  npu_request.cpp
  npu_runtime.cpp
  platform_gate.cpp
  qwen_codecs.cpp
  weight_prep.cpp
  weight_rows.cpp
  level_blocks.cpp
  level_ffn.cpp
  level_stream.cpp
  ${PROJECT_SOURCE_DIR}/src/core/crypto/sha256.cpp
  ${PROJECT_SOURCE_DIR}/src/core/quant/ggml_dequant.cpp
  ${PROJECT_SOURCE_DIR}/src/core/rocm_fp4/fp4_steps.cpp)
set_target_properties(superroc_npu_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(superroc_npu_core PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_npu_core PUBLIC OpenSSL::Crypto Threads::Threads)

if (ENGINE_ENABLE_HIP)
  # The GPU's side: encoding the input rows, landing the results.
  add_library(superroc_npu_stage STATIC npu_stage.hip)
  set_source_files_properties(npu_stage.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(superroc_npu_stage PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(superroc_npu_stage PUBLIC ENGINE_ENABLE_HIP=1)
  # Private: hip::device would compile every C++ file of a consumer as HIP.
  target_link_libraries(superroc_npu_stage PUBLIC superroc_npu_core
                        PRIVATE hip::device)

  # The loader of the NPU library and the product it computes.
  add_library(superroc_npu_run STATIC npu_gemm.cpp)
  target_link_libraries(superroc_npu_run PUBLIC superroc_npu_core hip::host
                        ${CMAKE_DL_LIBS})

  # Both load the NPU's library like the engine, so they build without the
  # driver.
  add_executable(superroc_npu_smoke EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/npu/npu_smoke.cpp)
  target_link_libraries(superroc_npu_smoke PRIVATE superroc_npu_run)
  add_executable(superroc_npu_levels_smoke EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/npu/npu_levels_smoke.cpp)
  target_link_libraries(superroc_npu_levels_smoke PRIVATE superroc_npu_run
    superroc_npu_stage)
endif()

if (SUPERROC_ENABLE_NPU)
  if (NOT ENGINE_ENABLE_HIP)
    message(FATAL_ERROR "SUPERROC_ENABLE_NPU needs ENGINE_ENABLE_HIP: the NPU "
                        "shares its memory with the GPU")
  endif()
  find_path(SUPERROC_XRT_INCLUDE_DIR xrt/xrt_device.h REQUIRED
    HINTS /opt/xilinx/xrt/include)
  # By its version too: a machine that only runs the NPU has no plain link.
  find_library(SUPERROC_XRT_LIBRARY NAMES xrt_coreutil libxrt_coreutil.so.2
    REQUIRED HINTS /opt/xilinx/xrt/lib)
  add_library(superroc_npu SHARED xrt_backend.cpp level_stream.cpp)
  target_include_directories(superroc_npu PRIVATE ${PROJECT_SOURCE_DIR}
    ${SUPERROC_XRT_INCLUDE_DIR})
  target_link_libraries(superroc_npu PRIVATE ${SUPERROC_XRT_LIBRARY} hip::host)
  # A missing symbol shows here, not when the engine loads the library.
  target_link_options(superroc_npu PRIVATE -Wl,--no-undefined)
  # Beside the server, where the engine looks. Only the factory is visible.
  set_target_properties(superroc_npu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    CXX_VISIBILITY_PRESET hidden)
  install(TARGETS superroc_npu LIBRARY DESTINATION bin)
endif()
