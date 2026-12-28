# Qwen3.8-Flash-Next (qwen4exp) model package. The scalar oracle is built
# only by explicit validation targets, not by production or routine checks.
add_library(superroc_qwen38_flash_next STATIC
  config.cpp
  continuation_layout.cpp
  ngram.cpp
  weights.cpp)

target_include_directories(superroc_qwen38_flash_next PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_qwen38_flash_next PUBLIC superroc_core Threads::Threads)

add_library(superroc_qwen38_flash_next_reference STATIC EXCLUDE_FROM_ALL
  cpu_ops.cpp reference.cpp)
target_link_libraries(superroc_qwen38_flash_next_reference PUBLIC
  superroc_qwen38_flash_next)

# The reference decodes every weight on the fly; unoptimized it is unusable
# even as an oracle, so it keeps -O2 in every configuration.
set_source_files_properties(cpu_ops.cpp reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  set(QFN_ROCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
  set(QFN_MMQ_DIR "${QFN_ROCM_DIR}/mmq")
  # HIP quantized matrix kernels adapted from llama.cpp, isolated in the
  # qfn_mmq namespace. The adapter retains its C++17 dialect.
  set(QFN_MMQ_SOURCES
    ${QFN_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
    ${QFN_MMQ_DIR}/qfn_mmq.hip.cpp
    ${QFN_MMQ_DIR}/mmid.hip.cpp
    ${QFN_MMQ_DIR}/mmvq.hip.cpp
    ${QFN_MMQ_DIR}/moe_wave64.hip.cpp
    ${QFN_MMQ_DIR}/quantize.hip.cpp
    ${QFN_MMQ_DIR}/hc50.hip.cpp
    ${QFN_MMQ_DIR}/fused_decode.hip.cpp
    ${QFN_MMQ_DIR}/hc55.hip.cpp
    ${QFN_MMQ_DIR}/hc56.hip.cpp
    ${QFN_MMQ_DIR}/hc59.hip.cpp
    ${QFN_MMQ_DIR}/split_head.hip.cpp
    ${QFN_MMQ_DIR}/q4mix62.hip.cpp)

  add_library(superroc_qwen38_flash_next_mmq STATIC ${QFN_MMQ_SOURCES})
  set_source_files_properties(${QFN_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${QFN_MMQ_DIR}/moe_wave64.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_target_properties(superroc_qwen38_flash_next_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(superroc_qwen38_flash_next_mmq PRIVATE
    GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
  target_compile_options(superroc_qwen38_flash_next_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(superroc_qwen38_flash_next_mmq SYSTEM PUBLIC ${QFN_MMQ_DIR})
  target_link_libraries(superroc_qwen38_flash_next_mmq PUBLIC superroc_split_head
    hip::host roc::hipblas)

  # Small-batch routed-expert FFN. Its own library so it compiles with the
  # FP4 kernels' flags (no fast-math): its outputs must equal theirs bit for bit.
  add_library(superroc_qwen38_flash_next_xpert STATIC
    ${QFN_ROCM_DIR}/xpert_moe.hip
    ${QFN_ROCM_DIR}/xpert_moe_fp5.hip
    ${QFN_ROCM_DIR}/kq_routed.hip)
  set_source_files_properties(${QFN_ROCM_DIR}/xpert_moe.hip
    ${QFN_ROCM_DIR}/xpert_moe_fp5.hip
    ${QFN_ROCM_DIR}/kq_routed.hip
    PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_qwen38_flash_next_xpert PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_qwen38_flash_next_xpert PUBLIC
    ${PROJECT_SOURCE_DIR})
  target_link_libraries(superroc_qwen38_flash_next_xpert PUBLIC hip::host)

  set(QFN_HIP_SOURCES
    continuation_adapter.cpp
    ${QFN_ROCM_DIR}/kernels.hip.cpp
    ${QFN_ROCM_DIR}/attention_rows.hip.cpp
    ${QFN_ROCM_DIR}/norm60.hip
    ${QFN_ROCM_DIR}/pack63.hip
    ${QFN_ROCM_DIR}/gdn_wmma.hip
    ${QFN_ROCM_DIR}/q4norm62.hip
    ${QFN_ROCM_DIR}/snapshot_copy.hip
    ${QFN_ROCM_DIR}/w8a8_wave64.hip
    ${QFN_ROCM_DIR}/blaslt.cpp
    ${QFN_ROCM_DIR}/device_model.cpp
    ${QFN_ROCM_DIR}/executor.cpp
    ${QFN_ROCM_DIR}/batch.cpp
    dflash_bridge.cpp
    engine.cpp)
  target_sources(superroc_qwen38_flash_next PRIVATE ${QFN_HIP_SOURCES})
  set_source_files_properties(${QFN_ROCM_DIR}/kernels.hip.cpp
    ${QFN_ROCM_DIR}/attention_rows.hip.cpp PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${QFN_ROCM_DIR}/w8a8_wave64.hip
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  target_compile_definitions(superroc_qwen38_flash_next PRIVATE QFN_ROCM_BUILD=1)
  target_compile_options(superroc_qwen38_flash_next PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(superroc_qwen38_flash_next SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_link_libraries(superroc_qwen38_flash_next PUBLIC
    superroc_cache_hip superroc_direct_program
    superroc_qwen38_flash_next_mmq superroc_qwen38_flash_next_xpert
    hip::host roc::hipblas roc::hipblaslt)

  # FLASHNEXT G3: teacher-forced perplexity on the GPU executor, the superroc-side
  # number to compare with the fork's llama-perplexity on the same file.
  # EXCLUDE_FROM_ALL like the other qualification tools.
  add_executable(qfn_ppl EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qfn_ppl.cpp)
  target_link_libraries(qfn_ppl PRIVATE superroc_qwen38_flash_next)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/qfn_ppl.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

  add_executable(qfn_gate EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qfn_gate.cpp)
  target_link_libraries(qfn_gate PRIVATE superroc_qwen38_flash_next)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/qfn_gate.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

  # Checkpoint top-2 gaps (the arbiter tie clause).
  # Sibling of qfn_ppl; qfn_ppl itself is untouched.
  add_executable(qfn_argmax EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qfn_argmax.cpp)
  target_link_libraries(qfn_argmax PRIVATE superroc_qwen38_flash_next)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/qfn_argmax.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

  # Per-shape GEMM microbench
  # (timing only, no model load). EXCLUDE_FROM_ALL like the other
  # qualification tools.
  add_executable(qfn_gemm_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qfn_gemm_bench.cpp)
  target_link_libraries(qfn_gemm_bench PRIVATE superroc_qwen38_flash_next)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/qfn_gemm_bench.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

  # FLASHNEXT: tokenizer-only id dump. No weight upload.
  add_executable(qfn_tok EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qfn_tok.cpp)
  target_link_libraries(qfn_tok PRIVATE superroc_qwen38_flash_next)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/qfn_tok.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

  if (SUPERROC_BUILD_TOOLS AND NOT BUILD_TESTING)
    add_executable(qwen38_flash_next_continuation_probe EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/qwen38_flash_next/continuation_probe.cpp)
    target_link_libraries(qwen38_flash_next_continuation_probe PRIVATE
      superroc_qwen38_flash_next)
  endif()
endif()
