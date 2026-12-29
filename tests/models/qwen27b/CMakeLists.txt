# Model-specific checks live here; generic Qwen operator controls stay in qwen/.
add_test(NAME qwen27b.tools
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools_test.py)
set_tests_properties(qwen27b.tools PROPERTIES LABELS "cpu;qwen27b;tools")

function(add_qwen27b_test target source labels)
  add_executable(${target} ${CMAKE_CURRENT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE superroc_core)
  add_test(NAME ${target} COMMAND ${target} ${ARGN})
  set_tests_properties(${target} PROPERTIES LABELS "qwen27b;${labels}"
    SKIP_RETURN_CODE 77)
endfunction()

add_qwen27b_test(qwen27b_vision_test vision_test.cpp "cpu;vision;correctness")

add_qwen27b_test(qwen_mtp_reference_test mtp_reference_test.cpp
  "cpu;mtp;external-model")
add_qwen27b_test(dspark_loader_test dspark_loader_test.cpp
  "cpu;dflash;dspark;external-model")
add_qwen27b_test(qwen_dflash_loader_test dflash_loader_test.cpp
  "cpu;dflash;dflash2;external-model")
add_qwen27b_test(qwen_dflash_value_width_test dflash_value_width_test.cpp
  "cpu;dflash;dflash2")
add_qwen27b_test(qwen_prompt_pass_test prompt_pass_test.cpp
  "cpu;prefill;correctness")
if (ENGINE_ENABLE_HIP)
  add_qwen27b_test(qwen_sampling_hip_test sampling_test.hip
    "hip;gpu;sampling;correctness")
  target_link_libraries(qwen_sampling_hip_test PRIVATE hip::host)
  # Alone on the GPU; run a second copy beside it by hand to check the
  # shared-GPU case.
  add_qwen27b_test(qwen_sampling_repeat_test sampling_repeat_test.hip
    "hip;gpu;sampling;determinism")
  target_link_libraries(qwen_sampling_repeat_test PRIVATE hip::host)
  set_tests_properties(qwen_sampling_repeat_test PROPERTIES RUN_SERIAL TRUE)
  add_test(NAME qwen27b.cli-options COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.py $<TARGET_FILE:superroc> --scope options)
  set_tests_properties(qwen27b.cli-options PROPERTIES LABELS "qwen27b;cpu;cli")
  add_test(NAME qwen27b.cli COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.py $<TARGET_FILE:superroc>)
  set_tests_properties(qwen27b.cli PROPERTIES
    LABELS "qwen27b;gpu;hip;cli;external-model" SKIP_RETURN_CODE 77)
  add_qwen27b_test(qwen27b_target_test target_test.cpp
    "gpu;hip;target;external-model")
  add_qwen27b_test(verify_equals_decode_test verify_equals_decode_test.cpp
    "gpu;hip;verify;external-model")
  # The same rows in chunks of eight, the way a pass of more than 32 runs.
  add_test(NAME verify_equals_decode_chunks_test
    COMMAND verify_equals_decode_test)
  set_tests_properties(verify_equals_decode_chunks_test PROPERTIES
    LABELS "qwen27b;gpu;hip;verify;external-model" SKIP_RETURN_CODE 77
    ENVIRONMENT "SUPERROC_VERIFY_WAVE_ROWS=8")
  # SUPERROC_CANONICAL_CACHE=1: the prompt state is the same bits wherever
  # earlier requests cut the prompt.
  add_qwen27b_test(qwen27b_prompt_split_test prompt_split_test.cpp
    "gpu;hip;cache;external-model")
  set_tests_properties(qwen27b_prompt_split_test PROPERTIES TIMEOUT 1200)
  add_qwen27b_test(fp4_slot_grow_test fp4_slot_grow_test.cpp
    "gpu;hip;rocm_fp4;external-model")
  # Four KAT+MTP sessions at once, three fresh servers;
  # every client's text equals its one-session text. Skips (77) without
  # SUPERROC_SQ16_KAT_MODEL, like the other external-model gates.
  add_test(NAME sq16_four_session
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/sq16_four_session.sh
    $<TARGET_FILE:superroc>)
  set_tests_properties(sq16_four_session PROPERTIES
    LABELS "qwen27b;gpu;hip;verify;external-model;slow"
    SKIP_RETURN_CODE 77)
  add_qwen27b_test(qwen_mtp_gpu_test mtp_test.cpp "gpu;hip;mtp;external-model")
  # The same checks with the draft block at the file's own precision, where
  # the GPU pass has to match the CPU reference closely.
  add_test(NAME qwen_mtp_gpu_file_precision_test COMMAND qwen_mtp_gpu_test)
  set_tests_properties(qwen_mtp_gpu_file_precision_test PROPERTIES
    LABELS "qwen27b;gpu;hip;mtp;external-model" SKIP_RETURN_CODE 77
    ENVIRONMENT "SUPERROC_MTP_DRAFT_Q4=0")
  add_qwen27b_test(qwen_dflash_gpu_test dflash_test.cpp
    "gpu;hip;dflash;dflash2;external-model")
  # Raon-1-mini drafter on the fork's round-1 features: the target is a GGUF
  # (tied embedding and head), so this exercises CreateWithSharedTarget.
  add_qwen27b_test(raon1_dflash_round1_test dflash_raon_round1_test.cpp
    "gpu;hip;dflash;dflash2;raon1;external-model")
  # Raon-1 mini's engine against its CPU reference, op by op, at the last
  # prompt position. The artifact comes from RAON1_TARGET_MODEL; without it
  # the test is skipped. The reference reads the prompt on the CPU, which takes
  # minutes beside other work.
  add_test(NAME raon1_engine_reference_test COMMAND raon1_gpu_test)
  set_tests_properties(raon1_engine_reference_test PROPERTIES
    LABELS "qwen27b;gpu;hip;raon1;external-model" SKIP_RETURN_CODE 77
    TIMEOUT 230)
  # The levels of SUPERROC_DFLASH_BLOCK4 on a drafter of random weights.
  add_qwen27b_test(qwen_dflash_block4_test dflash_block4_test.cpp
    "gpu;hip;dflash;dflash2")
  target_link_libraries(qwen_dflash_block4_test PRIVATE hip::host)
  add_qwen27b_test(qwen_dflash_noncausal_attention_ops_test attention_test.cpp
    "gpu;hip;dflash;dflash2;kernels")
  target_link_libraries(qwen_dflash_noncausal_attention_ops_test PRIVATE hip::host)
  add_qwen27b_test(dspark_trim_test dspark_trim_test.hip
    "gpu;hip;dflash;dspark;kernels")
  target_link_libraries(dspark_trim_test PRIVATE hip::host)
  add_library(qwen_serving_test_support STATIC
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${SUPERROC_SERVE_TEXT_SOURCES})
  target_link_libraries(qwen_serving_test_support PUBLIC superroc_logging
    superroc_core superroc_deepseek_v4_flash superroc_qwen38_flash_next superroc_cache_hip hip::host
    ${SUPERROC_SERVE_TEXT_LIBRARIES})
  add_executable(inference_backend_gpu_test serving_test.cpp)
  target_link_libraries(inference_backend_gpu_test PRIVATE qwen_serving_test_support)
  add_executable(qwen_vision_serving_test ../qwen/vision_serving_test.cpp)
  target_link_libraries(qwen_vision_serving_test PRIVATE qwen_serving_test_support)
  add_test(NAME qwen_vision_serving_test COMMAND qwen_vision_serving_test
    "$SUPERROC_FN_GGUF" "$SUPERROC_FN_MTP_GGUF"
    ${PROJECT_SOURCE_DIR}/tests/fixtures/vision)
  set_tests_properties(qwen_vision_serving_test PROPERTIES
    LABELS "qwen27b;qwen38-flash-next;hip;gpu;vision;external-model"
    SKIP_RETURN_CODE 77)
  # Qwen3.8-Flash-Next runs on the same engine with other sizes and weights: the
  # snapshots of a prompt with pictures and the cuts through one, by bits.
  add_test(NAME qwen_vision_flash_next_cuts_test
    COMMAND qwen_vision_serving_test
    "$SUPERROC_FLASH_NEXT_GGUF" "$SUPERROC_FLASH_NEXT_MTP_GGUF"
    ${PROJECT_SOURCE_DIR}/tests/fixtures/vision --append-only
    --pictures "$SUPERROC_FLASH_NEXT_MMPROJ")
  set_tests_properties(qwen_vision_flash_next_cuts_test PROPERTIES
    LABELS "qwen27b;qwen38-flash-next;hip;gpu;vision;external-model"
    SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_qwen27b_test(qwen_vision_prepare_test ../qwen/vision_prepare_test.cpp
    "qwen38-flash-next;gpu;hip;vision;external-model"
    "$SUPERROC_TEST_QWEN_MMPROJ")
  target_link_libraries(qwen_vision_prepare_test PRIVATE hip::host)
  target_link_options(qwen_vision_prepare_test PRIVATE -Wl,--wrap=hipMemcpyAsync)
  add_test(NAME inference_backend_gpu_test COMMAND inference_backend_gpu_test)
  set_tests_properties(inference_backend_gpu_test PROPERTIES
    LABELS "qwen27b;hip;gpu;server;correctness;external-model"
    SKIP_RETURN_CODE 77)

endif()
