# Small operator checks are the default. Full-model qualification and
# diagnostic probes are built explicitly so routine iterations stay focused.
add_custom_target(qwen38_flash_next_tests)

function(add_qwen38_flash_next_test name library labels)
  set(target qwen38_flash_next_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME qwen38_flash_next.${name} COMMAND ${target})
  set_tests_properties(qwen38_flash_next.${name} PROPERTIES
    LABELS "qwen38_flash_next;${labels}")
  add_dependencies(qwen38_flash_next_tests ${target})
endfunction()

add_qwen38_flash_next_test(config superroc_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(expert_rotation superroc_core "cpu")
add_qwen38_flash_next_test(weights_bind superroc_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(iq4xs_bind superroc_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(two_level_weights superroc_qwen38_flash_next "cpu")
add_executable(route_plan_test route_plan_test.cpp)
target_link_libraries(route_plan_test PRIVATE superroc_qwen38_flash_next)
target_include_directories(route_plan_test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME qwen38_flash_next.route_plan COMMAND route_plan_test)
set_tests_properties(qwen38_flash_next.route_plan PROPERTIES
  LABELS "qwen38_flash_next;cpu")
add_dependencies(qwen38_flash_next_tests route_plan_test)
add_qwen38_flash_next_test(continuation_layout superroc_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(ngram superroc_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(mtp_sampling superroc_core "cpu")
add_qwen38_flash_next_test(mtp_defaults superroc_core "cpu")
add_qwen38_flash_next_test(batch_switches superroc_core "cpu")
# Cache in-pass grid env handling: one process per SUPERROC_CACHE_INPASS_GRID
# value (ctest ENVIRONMENT), so the wrapper's remembered env text is read
# fresh in each registration. The unset one carries no property: the caller's
# environment must not set the variable, and the test fails loudly if it does.
add_executable(qwen38_flash_next_cache_inpass_grid_env_test
  cache_inpass_grid_env_test.cpp)
target_link_libraries(qwen38_flash_next_cache_inpass_grid_env_test PRIVATE
  superroc_core)
add_dependencies(qwen38_flash_next_tests
  qwen38_flash_next_cache_inpass_grid_env_test)
add_test(NAME qwen38_flash_next.cache_inpass_grid_env
  COMMAND qwen38_flash_next_cache_inpass_grid_env_test)
add_test(NAME qwen38_flash_next.cache_inpass_grid_env_on
  COMMAND qwen38_flash_next_cache_inpass_grid_env_test)
add_test(NAME qwen38_flash_next.cache_inpass_grid_env_off
  COMMAND qwen38_flash_next_cache_inpass_grid_env_test)
set_tests_properties(qwen38_flash_next.cache_inpass_grid_env PROPERTIES
  LABELS "qwen38_flash_next;cpu")
set_tests_properties(qwen38_flash_next.cache_inpass_grid_env_on PROPERTIES
  LABELS "qwen38_flash_next;cpu" ENVIRONMENT "SUPERROC_CACHE_INPASS_GRID=1")
set_tests_properties(qwen38_flash_next.cache_inpass_grid_env_off PROPERTIES
  LABELS "qwen38_flash_next;cpu" ENVIRONMENT "SUPERROC_CACHE_INPASS_GRID=0")
add_qwen38_flash_next_test(ssm_out_route superroc_core "cpu")
add_qwen38_flash_next_test(ssm_fused_route superroc_core "cpu")
add_qwen38_flash_next_test(staging_limits superroc_core "cpu")
add_qwen38_flash_next_test(draft_vocab superroc_core "cpu")
add_qwen38_flash_next_test(prompt_lookup superroc_core "cpu")
add_qwen38_flash_next_test(copy_width superroc_core "cpu")
add_qwen38_flash_next_test(draft_switch superroc_core "cpu")

add_executable(qwen38_flash_next_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
target_link_libraries(qwen38_flash_next_reference_probe PRIVATE
  superroc_qwen38_flash_next_reference)
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")

# FLASHNEXT G1-CPU: binder + oracle qualification against the real ROCmFP4
# artifact. EXCLUDE_FROM_ALL and unregistered with ctest: it mmaps the 105 GB
# seat file, whose path is a command-line argument, and is run explicitly
# on an otherwise idle GPU.
add_executable(qwen38_flash_next_rocmfp4_oracle_test EXCLUDE_FROM_ALL
  rocmfp4_oracle_test.cpp)
target_link_libraries(qwen38_flash_next_rocmfp4_oracle_test PRIVATE
  superroc_qwen38_flash_next_reference)
set_source_files_properties(rocmfp4_oracle_test.cpp PROPERTIES
  COMPILE_OPTIONS "-O2")

# FLASHNEXT G1-GPU: S6 dense type-mix qualification against the real ROC
# artifact. EXCLUDE_FROM_ALL and unregistered with ctest: it needs the GPU
# and the HIP half of the model library, and is run explicitly
# on an otherwise idle GPU.
if (ENGINE_ENABLE_HIP)
  add_executable(qwen38_flash_next_rocmfp4_gpu_test EXCLUDE_FROM_ALL
    rocmfp4_gpu_test.cpp)
  target_link_libraries(qwen38_flash_next_rocmfp4_gpu_test PRIVATE
    superroc_qwen38_flash_next_reference)
  set_source_files_properties(rocmfp4_gpu_test.cpp PROPERTIES
    COMPILE_OPTIONS "-O2")
endif()

if (ENGINE_ENABLE_HIP)
  foreach(name IN ITEMS mtp_ops blaslt_ops hc_mix_ops hc267_ops gdn_ops gdn_wmma_ops
      attention_rows
      attention_ops verify_attn_shared prep_attn_split_ops moe_epilogue_ops
      moe_ids_ops projection_ops routed_wmma_ops select_ops snapshot_copy
      xpert_moe_ops kq_routed_ops kq_decode_ops launch_order_ops residual16_ops
      fused_decode_ops fused_mixer_ops iq4xs_routed split_head_ops batch_once_ops
      batch_attention_ops hc2560_ops index_step_ops)
    add_qwen38_flash_next_test(${name} superroc_qwen38_flash_next "hip;gpu;gfx1151")
  endforeach()
  add_test(NAME qwen38_flash_next.hc267_ops_steps2
    COMMAND qwen38_flash_next_hc267_ops_test)
  set_tests_properties(qwen38_flash_next.hc267_ops_steps2 PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;gfx1151"
    ENVIRONMENT "SUPERROC_TEST_STEPS2=1;SUPERROC_TEST_HC267_TIME=1")
  # Again on one work-group processor, where the groups of a launch run one
  # after another: a group that reads what another one writes cannot hide.
  foreach(name IN ITEMS batch_once_ops batch_attention_ops hc2560_ops index_step_ops
      split_head_ops)
    add_test(NAME qwen38_flash_next.${name}_narrow
      COMMAND qwen38_flash_next_${name}_test)
    set_tests_properties(qwen38_flash_next.${name}_narrow PROPERTIES
      LABELS "qwen38_flash_next;hip;gpu;gfx1151"
      ENVIRONMENT "HSA_CU_MASK=0:0-1")
  endforeach()
  # The packed input projection of up to eight rows against the unpacked one:
  # batch_once_ops takes it as the reference for longer passes.
  add_test(NAME qwen38_flash_next.projection_ops_packed_input
    COMMAND qwen38_flash_next_projection_ops_test)
  set_tests_properties(qwen38_flash_next.projection_ops_packed_input PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;gfx1151"
    ENVIRONMENT "SUPERROC_TEST_Q4DENSE69=1")
  # The router and the shared expert of one row in one launch, against the
  # separate launches.
  add_test(NAME qwen38_flash_next.projection_ops_shared20
    COMMAND qwen38_flash_next_projection_ops_test)
  set_tests_properties(qwen38_flash_next.projection_ops_shared20 PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;gfx1151"
    ENVIRONMENT "SUPERROC_TEST_SHARED20=1")
  # The expert kernels that hold the slots of one to three rows in one launch,
  # with the shared expert (fused) and without it (slots): six, seven, eight and
  # ten experts, on the whole device and on one work-group processor.
  foreach(kind IN ITEMS fused slots)
    foreach(place IN ITEMS "" _narrow)
      set(name qwen38_flash_next.xpert_moe_ops_${kind}${place})
      set(env SUPERROC_TEST_THIN_ONLY=1 SUPERROC_FN_PACK32=1)
      if (kind STREQUAL "fused")
        list(APPEND env SUPERROC_FN_MOE50=1)
      else()
        list(APPEND env SUPERROC_FN_XPERT_SLOTS=1)
      endif()
      if (place)
        list(APPEND env HSA_CU_MASK=0:0-1)
      endif()
      add_test(NAME ${name} COMMAND qwen38_flash_next_xpert_moe_ops_test)
      set_tests_properties(${name} PROPERTIES
        LABELS "qwen38_flash_next;hip;gpu;gfx1151" ENVIRONMENT "${env}")
    endforeach()
  endforeach()
  # Slots without an expert, on the whole device and on one work-group
  # processor.
  foreach(place IN ITEMS "" _narrow)
    set(name qwen38_flash_next.xpert_moe_ops_left_out${place})
    set(env SUPERROC_TEST_LEFT_OUT=1 SUPERROC_FN_PACK32=1 SUPERROC_FN_PLAN33=1)
    if (place)
      list(APPEND env HSA_CU_MASK=0:0-1)
    endif()
    add_test(NAME ${name} COMMAND qwen38_flash_next_xpert_moe_ops_test)
    set_tests_properties(${name} PROPERTIES
      LABELS "qwen38_flash_next;hip;gpu;gfx1151" ENVIRONMENT "${env}")
  endforeach()
  # The narrow expert kernels for one to three rows in every mode of their
  # switch, on the whole device and on one work-group processor.
  foreach(mode RANGE 1 8)
    foreach(place IN ITEMS "" _narrow)
      set(name qwen38_flash_next.xpert_moe_ops_narrow93_mode${mode}${place})
      set(env SUPERROC_TEST_NARROW93=1 SUPERROC_Q4_NARROW93=${mode}
        SUPERROC_FN_PACK32=1)
      if (place)
        list(APPEND env HSA_CU_MASK=0:0-1)
      endif()
      add_test(NAME ${name} COMMAND qwen38_flash_next_xpert_moe_ops_test)
      set_tests_properties(${name} PROPERTIES
        LABELS "qwen38_flash_next;hip;gpu;gfx1151" ENVIRONMENT "${env}")
    endforeach()
  endforeach()
  # Stored rows after a length-limited turn. Without the two model files it
  # exits with 77 and ctest skips it.
  add_executable(qwen38_flash_next_boundary_rows_test boundary_rows_test.cpp)
  target_link_libraries(qwen38_flash_next_boundary_rows_test PRIVATE
    superroc_qwen38_flash_next)
  add_dependencies(qwen38_flash_next_tests qwen38_flash_next_boundary_rows_test)
  add_test(NAME qwen38_flash_next.boundary_rows
    COMMAND qwen38_flash_next_boundary_rows_test
    --model "$SUPERROC_FN_GGUF" --mtp-model "$SUPERROC_FN_MTP_GGUF")
  set_tests_properties(qwen38_flash_next.boundary_rows PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;gfx1151" SKIP_RETURN_CODE 77)
  add_test(NAME qwen38_flash_next.gdn_wmma_epilogue
    COMMAND qwen38_flash_next_gdn_wmma_ops_test --epilogue)
  set_tests_properties(qwen38_flash_next.gdn_wmma_epilogue PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;gfx1151")

  # The serve text sources and their model libraries come from the shared
  # lists of the top-level CMakeLists.txt (inference_backend.cpp reaches the
  # other runners), the same way the other serving tests link.
  add_executable(qwen38_flash_next_session_test EXCLUDE_FROM_ALL session_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${SUPERROC_SERVE_TEXT_SOURCES})
  target_link_libraries(qwen38_flash_next_session_test PRIVATE superroc_logging
    superroc_qwen38_flash_next superroc_deepseek_v4_flash superroc_cache_hip hip::host
    ${SUPERROC_SERVE_TEXT_LIBRARIES})
  add_executable(qwen38_flash_next_snapshot_test EXCLUDE_FROM_ALL snapshot_test.cpp
    device_headroom_fault.cpp)
  target_link_libraries(qwen38_flash_next_snapshot_test PRIVATE
    superroc_qwen38_flash_next ${CMAKE_DL_LIBS})
  add_executable(qwen38_flash_next_continuation_adapter_test EXCLUDE_FROM_ALL
    continuation_adapter_test.cpp reset_submission_fault.cpp)
  target_link_libraries(qwen38_flash_next_continuation_adapter_test PRIVATE
    superroc_qwen38_flash_next ${CMAKE_DL_LIBS})
  add_executable(qwen38_flash_next_continuation_probe EXCLUDE_FROM_ALL
    continuation_probe.cpp)
  target_link_libraries(qwen38_flash_next_continuation_probe PRIVATE
    superroc_qwen38_flash_next)
  add_executable(qwen38_flash_next_split_probe EXCLUDE_FROM_ALL
    split_probe.cpp)
  target_link_libraries(qwen38_flash_next_split_probe PRIVATE
    superroc_qwen38_flash_next)
  # One prompt pass against two, with a picture in the prompt and without.
  add_executable(qwen38_flash_next_picture_split_probe EXCLUDE_FROM_ALL
    picture_split_probe.cpp)
  target_link_libraries(qwen38_flash_next_picture_split_probe PRIVATE
    superroc_qwen38_flash_next)
  # Serial against batched decode of one cohort (drafts, tokens, state).
  add_executable(qwen38_flash_next_batch_parity_probe EXCLUDE_FROM_ALL
    batch_parity_probe.cpp)
  target_link_libraries(qwen38_flash_next_batch_parity_probe PRIVATE
    superroc_qwen38_flash_next)
  # Single steps against check passes with the recurrent state behind its log.
  add_executable(qwen38_flash_next_recurrent_log_test EXCLUDE_FROM_ALL
    recurrent_log_test.cpp)
  target_link_libraries(qwen38_flash_next_recurrent_log_test PRIVATE
    superroc_qwen38_flash_next)
  add_custom_target(qwen38_flash_next_model_tests
    DEPENDS qwen38_flash_next_session_test qwen38_flash_next_snapshot_test
      qwen38_flash_next_recurrent_log_test
      qwen38_flash_next_continuation_adapter_test
      qwen38_flash_next_batch_parity_probe)

  add_executable(qwen38_flash_next_dense_gemm_bench EXCLUDE_FROM_ALL
    dense_gemm_bench.cpp)
  target_link_libraries(qwen38_flash_next_dense_gemm_bench PRIVATE
    superroc_qwen38_flash_next hip::host)

  add_executable(qwen38_flash_next_attn_bench EXCLUDE_FROM_ALL attn_bench.cpp)
  target_link_libraries(qwen38_flash_next_attn_bench PRIVATE
    superroc_qwen38_flash_next hip::host)

  add_executable(qwen38_flash_next_decode_attn_bench EXCLUDE_FROM_ALL
    decode_attn_bench.cpp)
  target_link_libraries(qwen38_flash_next_decode_attn_bench PRIVATE
    superroc_qwen38_flash_next hip::host)

  add_executable(qwen38_flash_next_routed_gemm_bench EXCLUDE_FROM_ALL
    routed_gemm_bench.cpp)
  target_link_libraries(qwen38_flash_next_routed_gemm_bench PRIVATE
    superroc_qwen38_flash_next hip::host)

  add_executable(qwen38_flash_next_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp
    mtp_audit.cpp)
  target_link_libraries(qwen38_flash_next_gpu_probe PRIVATE
    superroc_qwen38_flash_next_reference)
endif()

# Per-shape dense GEMM microbench (timing only, random weights).
# EXCLUDE_FROM_ALL, run explicitly on an otherwise idle GPU.
if (ENGINE_ENABLE_HIP)
  add_executable(qwen38_flash_next_fp4_dense_bench EXCLUDE_FROM_ALL
    fp4_dense_bench.cpp)
  target_link_libraries(qwen38_flash_next_fp4_dense_bench PRIVATE
    superroc_qwen38_flash_next)
  add_executable(qwen38_flash_next_glimmer_gemm_bench EXCLUDE_FROM_ALL
    glimmer_gemm_bench.cpp)
  target_link_libraries(qwen38_flash_next_glimmer_gemm_bench PRIVATE
    superroc_qwen38_flash_next roc::hipblaslt)
endif()

# FP4->F16 decode exactness + GEMM qualification. LANGUAGE HIP: the
# 4a kernel calls fp4_f16::Fp4DecodeBlock directly.
if (ENGINE_ENABLE_HIP)
  add_qwen38_flash_next_test(fp4_f16 superroc_qwen38_flash_next "hip;gpu;gfx1151")
  set_source_files_properties(fp4_f16_test.cpp
    PROPERTIES LANGUAGE HIP)
endif()

# The places that spell out the 4-bit steps themselves, with all step sets.
if (ENGINE_ENABLE_HIP)
  add_qwen38_flash_next_test(fp4_steps_gpu superroc_qwen38_flash_next "hip;gpu;gfx1151")
endif()
