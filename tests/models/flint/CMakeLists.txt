function(add_flint_cpu_test target source)
  add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE superroc_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "cpu;models;flint")
endfunction()

add_flint_cpu_test(flint_tokenizer_test
  tests/models/flint/flint_tokenizer_test.cpp)
target_compile_definitions(flint_tokenizer_test PRIVATE
  FLINT_TOKREF="${PROJECT_SOURCE_DIR}/tests/models/flint/fixtures/tokref.jsonl")
set_tests_properties(flint_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)

add_flint_cpu_test(flint_chat_test
  tests/models/flint/flint_chat_test.cpp)
target_compile_definitions(flint_chat_test PRIVATE
  FLINT_RENDER="${PROJECT_SOURCE_DIR}/tests/models/flint/fixtures/render.json")

add_flint_cpu_test(flint_capture_test
  tests/models/flint/flint_capture_test.cpp)

add_flint_cpu_test(flint_bind_test
  tests/models/flint/flint_bind_test.cpp)
set_tests_properties(flint_bind_test PROPERTIES SKIP_RETURN_CODE 77)

add_flint_cpu_test(flint_stock_bind_test
  tests/models/flint/flint_stock_bind_test.cpp)

if (ENGINE_ENABLE_HIP)
  function(add_flint_hip_test target source labels)
    add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
    target_link_libraries(${target} PRIVATE
      superroc_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
      LABELS "${labels}"
      SKIP_RETURN_CODE 77)
  endfunction()

  add_flint_hip_test(flint_sink_attention_test
    tests/models/flint/hip/flint_sink_attention_test.cpp
    "hip;gpu;kernels;flint")
  add_flint_hip_test(flint_splitk_attention_test
    tests/models/flint/hip/flint_splitk_attention_test.cpp
    "hip;gpu;kernels;flint")
  add_flint_hip_test(flint_wmma_prefill_test
    tests/models/flint/hip/flint_wmma_prefill_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_kv8_attention_test
    tests/models/flint/hip/flint_kv8_attention_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_wide_split_test
    tests/models/flint/hip/flint_wide_split_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_decode_pf_test
    tests/models/flint/hip/flint_decode_pf_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_pf_attn_test
    tests/models/flint/hip/flint_pf_attn_test.cpp
    "hip;gpu;kernels;flint")
  add_flint_hip_test(flint_matrix_rows_test
    tests/models/flint/hip/flint_matrix_rows_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_prompt_qk_test
    tests/models/flint/hip/flint_prompt_qk_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_rows_attention_test
    tests/models/flint/hip/flint_rows_attention_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_rows_router_test
    tests/models/flint/hip/flint_rows_router_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_qkv_one_test
    tests/models/flint/hip/flint_qkv_one_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_ffn_fuse_test
    tests/models/flint/hip/flint_ffn_fuse_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_rows_fused_test
    tests/models/flint/hip/flint_rows_fused_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_fp5_test
    tests/models/flint/hip/flint_fp5_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_router_vote_test
    tests/models/flint/hip/flint_router_vote_test.cpp
    "hip;gpu;kernels;flint")

  add_flint_hip_test(flint_router_gemm_test
    tests/models/flint/hip/flint_router_gemm_test.cpp
    "hip;gpu;kernels;flint")
endif()
