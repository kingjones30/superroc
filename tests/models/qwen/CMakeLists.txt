function(add_qwen_cpu_test target source labels)
  add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE superroc_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "${labels}")
endfunction()

# Qwen tests mirror src/models/qwen so focused module, policy, and runtime
# changes have an obvious validation target while preserving CTest names.
add_qwen_cpu_test(qwen_vision_cache_test
  tests/models/qwen/vision_cache_test.cpp
  "cpu;vision;qwen;correctness")
add_qwen_cpu_test(qwen_tokenizer_test
  tests/models/qwen/tokenization/tokenizer_test.cpp
  "cpu;tokenization;qwen")
add_qwen_cpu_test(qwen_token_memo_test
  tests/models/qwen/tokenization/token_memo_test.cpp
  "cpu;tokenization;qwen")
add_qwen_cpu_test(qwen_tokenizer_specials_test
  tests/models/qwen/tokenization/tokenizer_specials_test.cpp
  "cpu;tokenization;qwen")
add_qwen_cpu_test(qwen4_tokenize
  tests/models/qwen/tokenization/qwen4_tokenize.cpp
  "cpu;tokenization;qwen;qwen4")
add_qwen_cpu_test(qwen_chat_template_test
  tests/models/qwen/tokenization/chat_template_test.cpp
  "cpu;tokenization;chat_template")
target_compile_definitions(qwen_chat_template_test PRIVATE
  SUPERROC_QWEN38_CHAT_TEMPLATE_REFERENCE="${PROJECT_SOURCE_DIR}/src/models/qwen/reference/chat_template.jinja"
  SUPERROC_CHAT_TEMPLATE_HF_GOLDENS="${PROJECT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")

add_qwen_cpu_test(qwen4_chat_test
  tests/models/qwen/tokenization/qwen4_chat_test.cpp
  "cpu;tokenization;chat_template;qwen4")
target_compile_definitions(qwen4_chat_test PRIVATE
  SUPERROC_QWEN4_CHAT_RENDER_FIXTURE="${PROJECT_SOURCE_DIR}/tests/fixtures/qwen4_chat_render.json")

add_qwen_cpu_test(minicpm_chat_test
  tests/models/qwen/tokenization/minicpm_chat_test.cpp
  "cpu;tokenization;chat_template;qwen")
target_compile_definitions(minicpm_chat_test PRIVATE
  SUPERROC_MINICPM_CHAT_RENDER_FIXTURE="${PROJECT_SOURCE_DIR}/tests/fixtures/minicpm_chat_render.json")

add_qwen_cpu_test(qwen_cpu_oracles_test
  tests/models/qwen/cpu/oracles_test.cpp
  "cpu;models;qwen;oracles")
add_qwen_cpu_test(qwen_forward_test
  tests/models/qwen/cpu/forward_test.cpp
  "cpu;models;qwen;forward;reference")
add_qwen_cpu_test(qwen_generator_test
  tests/models/qwen/cpu/generator_test.cpp
  "cpu;models;qwen;generator")
add_qwen_cpu_test(qwen_ssm_test
  tests/models/qwen/cpu/ssm_test.cpp
  "cpu;models;qwen;ssm;reference")
add_qwen_cpu_test(qwen_oracle_test
  tests/models/qwen/cpu/model_oracle_test.cpp
  "cpu;models;qwen;oracles")

add_qwen_cpu_test(qwen_l1_norm_module_test
  tests/models/qwen/modules/norm_test.cpp
  "cpu;models;qwen;module;norm")
add_qwen_cpu_test(qwen_l1_ffn_module_test
  tests/models/qwen/modules/ffn_test.cpp
  "cpu;models;qwen;module;ffn")
add_qwen_cpu_test(qwen_l1_ssm_module_test
  tests/models/qwen/modules/ssm_test.cpp
  "cpu;models;qwen;module;ssm")

add_qwen_cpu_test(qwen_fusion_route_test
  tests/models/qwen/hip/execution_policy_test.cpp
  "cpu;models;qwen;hip;policy;fusion")
add_qwen_cpu_test(qwen_attention_policy_test
  tests/models/qwen/hip/attention_policy_test.cpp
  "cpu;models;qwen;hip;attention;dispatch")
add_qwen_cpu_test(qwen_prompt_pass_row_test
  tests/models/qwen/hip/prompt_pass_row_test.cpp
  "cpu;models;qwen;hip;prefill;pair")
add_qwen_cpu_test(qwen_gemm_route_test
  tests/models/qwen/gemm_route_test.cpp
  "cpu;models;qwen;gemm;dispatch")
add_qwen_cpu_test(qwen_fp4_f16_gate_test
  tests/models/qwen/fp4_f16_gate_test.cpp
  "cpu;models;qwen;dispatch")
add_qwen_cpu_test(qwen_kv_q8_format_test
  tests/models/qwen/kv_q8_format_test.cpp
  "cpu;models;qwen;hip;kv;format")
add_qwen_cpu_test(qwen_mtp_snapshot_guard_test
  tests/models/qwen/hip/mtp_snapshot_guard_test.cpp
  "cpu;models;qwen;hip;mtp;snapshot")
add_qwen_cpu_test(qwen_dflash_skipped_history_test
  tests/models/qwen/hip/dflash/skipped_history_test.cpp
  "cpu;models;qwen;hip;dflash;cache")
add_qwen_cpu_test(qwen_dflash_draft_vocab_fallback_test
  tests/models/qwen/hip/dflash/draft_vocab_fallback_test.cpp
  "cpu;models;qwen;hip;dflash;draft_vocab")
if (ENGINE_ENABLE_HIP)
  add_executable(qwen_dflash_selector_split_test
    ${PROJECT_SOURCE_DIR}/tests/models/qwen/hip/dflash/selector_split_test.cpp)
  target_link_libraries(qwen_dflash_selector_split_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME qwen_dflash_selector_split_test
    COMMAND qwen_dflash_selector_split_test)
  set_tests_properties(qwen_dflash_selector_split_test PROPERTIES
    LABELS "gpu;models;qwen;hip;dflash;selector"
    SKIP_RETURN_CODE 77)
endif()

# LFM2: lfm2moe tokenizer + chat render (both SKIP when LFM2_GGUF is unset).
add_qwen_cpu_test(lfm2_tokenizer_test
  tests/models/lfm2/lfm2_tokenizer_test.cpp
  "cpu;models;qwen;lfm2")
add_qwen_cpu_test(lfm2_chat_test
  tests/models/lfm2/lfm2_chat_test.cpp
  "cpu;models;qwen;lfm2")
set_tests_properties(lfm2_tokenizer_test lfm2_chat_test PROPERTIES
  SKIP_RETURN_CODE 77)
# A special spelling straddling a content span edge stays text (KAT_GGUF).
add_qwen_cpu_test(qwen_encode_straddle_test
  tests/models/qwen/qwen_encode_straddle_test.cpp
  "cpu;models;qwen;external-model")
set_tests_properties(qwen_encode_straddle_test PROPERTIES SKIP_RETURN_CODE 77)
# Incremental admission self-check (SUPERROC_FN_GGUF for the vocabulary).
add_qwen_cpu_test(qwen_incremental_admit_test
  tests/models/qwen/incremental_admit_test.cpp
  "cpu;models;qwen;external-model")
set_tests_properties(qwen_incremental_admit_test PROPERTIES SKIP_RETURN_CODE 77)
# Client tool text renders as content (no model file).
add_qwen_cpu_test(lfm2_render_spans_test
  tests/models/lfm2/lfm2_render_spans_test.cpp
  "cpu;models;lfm2")

# HGC audit J1/J7: glimmer span gate + KAT expert-type gate (both SKIP when
# their model env vars are unset).
add_qwen_cpu_test(glimmer_chat_spans_test
  tests/models/glimmer/glimmer_chat_spans_test.cpp
  "cpu;models;qwen;audit")
# GLIMTOOL T3: GlimmerRender tool history byte-identical to the pinned
# template (SKIP when GLIMMER_GGUF is unset).
add_qwen_cpu_test(glimmer_tool_render_test
  tests/models/glimmer/glimmer_tool_render_test.cpp
  "cpu;models;qwen;tools")
# GLIMMER 1.5: Glimmer15Render byte-identical to the pinned 1.5 template's
# jinja goldens, tokens equal to the GGUF tokenizer's encode (SKIP when
# GLIMMER15_GGUF is unset).
add_qwen_cpu_test(glimmer15_render_test
  tests/models/glimmer/glimmer15_render_test.cpp
  "cpu;models;glimmer")
# Muse-Glimmer vision preprocessor inputs vs reference-derived expectations.
add_qwen_cpu_test(glimmer_vision_preprocess_test
  tests/models/glimmer/glimmer_vision_preprocess_test.cpp
  "cpu;models;glimmer;vision")
target_compile_definitions(glimmer15_render_test PRIVATE
  SUPERROC_GLIMMER15_RENDER_GOLDENS=\"${PROJECT_SOURCE_DIR}/tests/models/glimmer/glimmer15_render_golden.json\")
add_qwen_cpu_test(kat_expert_types_test
  tests/models/qwen/kat_expert_types_test.cpp
  "cpu;models;qwen;audit")
# Glimmer thinking off + reasoning budget checks (F2-F4); SKIP when
# GLIMMER15_GGUF is unset.
add_executable(glimmer_thinking_test
  ${PROJECT_SOURCE_DIR}/tests/models/glimmer/glimmer_thinking_test.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_disk_store.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp)
target_link_libraries(glimmer_thinking_test PRIVATE
  superroc_logging superroc_core superroc_cache_fake)
add_test(NAME glimmer_thinking_test COMMAND glimmer_thinking_test)
set_tests_properties(glimmer_thinking_test PROPERTIES
  LABELS "cpu;models;glimmer;server")
# Where the snapshot of a Glimmer prompt sits; needs no file.
add_qwen_cpu_test(glimmer_prompt_test
  tests/models/glimmer/glimmer_prompt_test.cpp
  "cpu;models;glimmer;server")
# Glimmer prompt end with thinking on/off and with/without a picture; needs
# no file.
add_qwen_cpu_test(glimmer_image_prompt_test
  tests/models/glimmer/glimmer_image_prompt_test.cpp
  "cpu;models;glimmer;server")
# Glimmer family profile: defaults for the family, each env var still
# overriding, non-Glimmer unaffected.
add_qwen_cpu_test(glimmer_profile_test
  tests/models/glimmer/glimmer_profile_test.cpp
  "cpu;models;glimmer")
# Glimmer compact KV ring mapping: sliding layers wrap at W (pos -> pos % W),
# full-attention layers stay linear; non-attention-only configs unaffected.
add_qwen_cpu_test(glimmer_kv_ring_test
  tests/models/glimmer/glimmer_kv_ring_test.cpp
  "cpu;models;glimmer")
set_tests_properties(glimmer_chat_spans_test kat_expert_types_test
  glimmer_tool_render_test glimmer15_render_test glimmer_thinking_test
  PROPERTIES SKIP_RETURN_CODE 77)

if (ENGINE_ENABLE_HIP)
  function(add_qwen_hip_test target source labels)
    add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
    target_link_libraries(${target} PRIVATE
      superroc_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
      LABELS "${labels}"
      SKIP_RETURN_CODE 77)
  endfunction()

  # Check passes of 9 to 16 rows against passes of at most eight (SKIP when
  # SUPERROC_GLIMMER_TARGET is unset or missing).
  add_qwen_hip_test(glimmer_verify_rows_test
    tests/models/glimmer/hip/glimmer_verify_rows_test.cpp
    "hip;gpu;kernels;glimmer;speculative;external-model")

  add_qwen_hip_test(qwen_int4_prefill_test
    tests/models/qwen/hip/int4_prefill_test.cpp
    "hip;gpu;kernels;qwen;prefill")
  add_qwen_hip_test(qwen_fp4_lane_test
    tests/models/qwen/hip/qwen_fp4_lane_test.cpp
    "hip;gpu;kernels;qwen;prefill")
  # It tries every value `superroc tune` can choose for the route.
  target_link_libraries(qwen_fp4_lane_test PRIVATE superroc_recipe)
  add_qwen_hip_test(step_fuse_test
    tests/models/qwen/hip/step_fuse_test.cpp
    "hip;gpu;kernels;qwen;glimmer;gemma4")
  add_qwen_hip_test(glimmer_s1_test
    tests/models/glimmer/hip/glimmer_s1_test.cpp
    "hip;gpu;kernels;glimmer;s1")  # GLIMMER
  add_qwen_hip_test(glimmer_qk_norm_rope_test
    tests/models/glimmer/hip/glimmer_qk_norm_rope_test.cpp
    "hip;gpu;kernels;glimmer;prefill")
  # ROCmFP5 reply and prompt projections at the family's widths.
  add_qwen_hip_test(glimmer_fp5_ops_test
    tests/models/glimmer/hip/glimmer_fp5_ops_test.cpp
    "hip;gpu;kernels;glimmer;gemm")
  # ROCmFP5 reply and prompt projections at the Qwen3.8 27B widths.
  add_qwen_hip_test(dense_fp5_ops_test
    tests/models/qwen/hip/dense_fp5_ops_test.cpp
    "hip;gpu;kernels;qwen;gemm")
  # Muse-Glimmer vision tower vs a plain-f32 numpy oracle of the same weights
  # (SKIP when SUPERROC_GLIMMER_VISION_MMPROJ/REF are unset or missing).
  add_qwen_hip_test(glimmer_vision_encoder_test
    tests/models/glimmer/hip/glimmer_vision_encoder_test.cpp
    "hip;gpu;vision;glimmer;encoder")
  add_qwen_hip_test(lfm2_kernels_test
    tests/models/lfm2/hip/lfm2_kernels_test.cpp
    "hip;gpu;kernels;lfm2")  # LFM2
  add_qwen_hip_test(lfm2_decode_test  # LFM2
    tests/models/lfm2/hip/lfm2_decode_test.cpp  # LFM2
    "hip;gpu;kernels;lfm2;external-model")  # LFM2
  add_qwen_hip_test(lfm2_prefill_test  # LFM2
    tests/models/lfm2/hip/lfm2_prefill_test.cpp  # LFM2
    "hip;gpu;kernels;lfm2;external-model")  # LFM2
  add_qwen_hip_test(lfm2_prefill_attention_test  # LFM2
    tests/models/lfm2/hip/lfm2_prefill_attention_test.cpp  # LFM2
    "hip;gpu;kernels;lfm2")  # LFM2
  add_qwen_hip_test(lfm2_attention_test  # LFM2
    tests/models/lfm2/hip/lfm2_attention_test.cpp  # LFM2
    "hip;gpu;kernels;lfm2")  # LFM2
  add_qwen_hip_test(lfm2_kv_f16_test  # LFM2
    tests/models/lfm2/hip/lfm2_kv_f16_test.cpp  # LFM2
    "hip;gpu;kernels;lfm2")  # LFM2
  add_qwen_hip_test(lfm2_prompt_attention_test
    tests/models/lfm2/hip/lfm2_prompt_attention_test.cpp
    "hip;gpu;kernels;lfm2")
  add_qwen_hip_test(lfm2_half_rows_test
    tests/models/lfm2/hip/lfm2_half_rows_test.cpp
    "hip;gpu;kernels;lfm2")
  add_qwen_hip_test(lfm2_wide_split_test
    tests/models/lfm2/hip/lfm2_wide_split_test.cpp
    "hip;gpu;kernels;lfm2")
  add_qwen_hip_test(glimmer_s1_token
    tests/models/glimmer/hip/glimmer_s1_token.cpp
    "hip;gpu;kernels;glimmer;s1;token;external-model")  # GLIMMER
  add_qwen_hip_test(glimmer_s2_prefill
    tests/models/glimmer/hip/glimmer_s2_prefill.cpp
    "hip;gpu;kernels;glimmer;s2;prefill;external-model")  # GLIMMER
  # The pair over 4,096 rows against two passes over its halves, byte for
  # byte, on the stand-in NPU library (SKIP without a GGUF, the program
  # files under SUPERROC_NPU_DIR, or a 4,096-row prompt batch).
  add_qwen_hip_test(glimmer_pair_prefill
    tests/models/glimmer/hip/glimmer_pair_prefill.cpp
    "hip;gpu;kernels;glimmer;prefill;npu;external-model")
  set_tests_properties(glimmer_pair_prefill PROPERTIES
    ENVIRONMENT
      "SUPERROC_NPU_PLUGIN=$<TARGET_FILE:superroc_npu_model>;SUPERROC_NPU=on;SUPERROC_NPU_MODEL_COMPUTE=1")
  add_dependencies(glimmer_pair_prefill superroc_npu_model)
  add_qwen_hip_test(glimmer_s3_gemm
    tests/models/glimmer/hip/glimmer_s3_gemm.cpp
    "hip;gpu;kernels;glimmer;s3;gemm;external-model")
  add_qwen_hip_test(glimmer_s4_probe
    tests/models/glimmer/hip/glimmer_s4_probe.cpp
    "hip;gpu;kernels;glimmer;s4;probe;external-model")
  add_qwen_hip_test(glimmer_cancelled_check_test
    tests/models/glimmer/hip/glimmer_cancelled_check_test.cpp
    "hip;gpu;glimmer;speculative;external-model")

  add_qwen_hip_test(qwen_hip_device_gate_test
    tests/models/qwen/hip/device_gate_test.cpp
    "hip;qwen;test-support;device-gate")

  add_qwen_hip_test(qwen_gpu_ops_test
    tests/models/qwen/hip/basic/blas_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;basic;blas")
  add_qwen_hip_test(qwen_elementwise_ops_test
    tests/models/qwen/hip/basic/elementwise_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;basic;elementwise")

  add_qwen_hip_test(qwen_attention_decode_ops_test
    tests/models/qwen/hip/attention/backend_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;backend")
  add_qwen_hip_test(qwen_attention_long_context_ops_test
    tests/models/qwen/hip/attention/long_context_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;long-context")
  add_qwen_hip_test(qwen_attention_kv_storage_ops_test
    tests/models/qwen/hip/attention/kv_storage_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;long-context;snapshot;opt-c0133-fp16-kv")
  add_qwen_hip_test(matrix_rows_attention_test
    tests/models/qwen/hip/attention/matrix_rows_attention_test.cpp
    "hip;gpu;kernels;qwen;attention;decode")
  add_qwen_hip_test(qwen_moe_routed_f16_repeat_test
    tests/models/qwen/hip/moe_routed_f16_repeat_test.cpp
    "hip;gpu;qwen;moe;kernels;determinism")
  # Its debug modes launch small kernels of their own.
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/qwen/hip/moe_routed_f16_repeat_test.cpp
    PROPERTIES LANGUAGE HIP)
  # Alone on the GPU it must be exact; run two copies at once by hand to
  # check the shared-GPU case.
  set_tests_properties(qwen_moe_routed_f16_repeat_test
    PROPERTIES RUN_SERIAL TRUE)
  add_qwen_hip_test(qwen_attention_kv_snapshot_delta_test
    tests/models/qwen/hip/attention/kv_snapshot_delta_test.cpp
    "hip;gpu;qwen;attention;snapshot")
  add_test(NAME qwen_attention_kv_snapshot_delta_compact_test
    COMMAND qwen_attention_kv_snapshot_delta_test compact)
  set_tests_properties(qwen_attention_kv_snapshot_delta_compact_test
    PROPERTIES LABELS "hip;gpu;qwen;attention;snapshot" SKIP_RETURN_CODE 77)
  add_test(NAME qwen_attention_kv_snapshot_serialize_compact_test
    COMMAND qwen_attention_kv_snapshot_delta_test compact serialize)
  set_tests_properties(qwen_attention_kv_snapshot_serialize_compact_test
    PROPERTIES LABELS "hip;gpu;qwen;attention;snapshot" SKIP_RETURN_CODE 77)
  add_qwen_hip_test(qwen_attention_fusion_ops_test
    tests/models/qwen/hip/attention/qk_rope_kv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;fusion;opt-c010-qk-rope-kv")
  add_qwen_hip_test(qwen_attention_wmma_prefill_ops_test
    tests/models/qwen/hip/attention/wmma_prefill_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;prefill;opt-c177-attn-wmma")
  add_qwen_hip_test(qwen_attention_kat_wmma_prefill_ops_test
    tests/models/qwen/hip/attention/kat_wmma_prefill_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;prefill;kat;opt-kat-attn-wmma")  # KAT-ATTN
  add_qwen_hip_test(qwen_attention_glimmer_wmma_prefill_ops_test
    tests/models/glimmer/hip/attention/glimmer_wmma_prefill_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;prefill;glimmer;opt-lga-wmma")
  add_qwen_hip_test(qwen_attention_prompt_rows_test
    tests/models/qwen/hip/attention/prompt_rows_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;attention;prefill")
  add_qwen_hip_test(qwen_attention_projection_ops_test
    tests/models/qwen/hip/attention/projection_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;ssm;projection")
  add_qwen_hip_test(qwen_attention_component_ops_test
    tests/models/qwen/hip/attention/component_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;component")
  add_qwen_hip_test(qwen_kv_q8_decode_test
    tests/models/qwen/hip/attention/kv_q8_decode_test.hip
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;attention;decode;kv8")
  set_source_files_properties(
    tests/models/qwen/hip/attention/kv_q8_decode_test.hip
    TARGET_DIRECTORY qwen_kv_q8_decode_test
    PROPERTIES LANGUAGE HIP)

  add_qwen_hip_test(qwen_vision_attention_test
    tests/models/qwen/vision_attention_test.hip
    "hip;gpu;kernels;qwen;vision;attention")
  set_source_files_properties(
    tests/models/qwen/vision_attention_test.hip
    TARGET_DIRECTORY qwen_vision_attention_test
    PROPERTIES LANGUAGE HIP)

  add_qwen_hip_test(glimmer_vision_attention_test
    tests/models/glimmer/hip/glimmer_vision_attention_test.hip
    "hip;gpu;kernels;qwen;vision;attention")
  set_source_files_properties(
    tests/models/glimmer/hip/glimmer_vision_attention_test.hip
    TARGET_DIRECTORY glimmer_vision_attention_test
    PROPERTIES LANGUAGE HIP)

  add_qwen_hip_test(qwen_ssm_ops_test
    tests/models/qwen/hip/ssm_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;ssm;opt-c0138-bf16-recurrent")

  add_qwen_hip_test(qwen_graph_ops_test
    tests/models/qwen/hip/graph_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;graph")
  add_qwen_hip_test(qwen_row_norm_test
    tests/models/qwen/hip/row_norm_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle")
  add_qwen_hip_test(qwen_recurrent_rows_test
    tests/models/qwen/hip/recurrent_rows_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;ssm")
  # Again on one work-group processor, where the groups of a launch run one
  # after another: heads that share a key read what another group writes.
  add_test(NAME qwen_recurrent_rows_test_narrow
    COMMAND qwen_recurrent_rows_test)
  set_tests_properties(qwen_recurrent_rows_test_narrow PROPERTIES
    LABELS "hip;gpu;kernels;qwen;qwen-kernel-oracle;ssm"
    ENVIRONMENT "HSA_CU_MASK=0:0-1")
  add_qwen_hip_test(qwen_next_rows_test
    tests/models/qwen/hip/next_rows_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle")
  add_qwen_hip_test(qwen_quant_gemv_ops_test
    tests/models/qwen/hip/quant/q8_gemv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;q8;opt-c162-q8k-model;opt-c206-q8-small-batch")
  add_qwen_hip_test(qwen_prefill_quant_gemm_ops_test
    tests/models/qwen/hip/quant/prefill_quant_gemm_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemm;prefill;q8;opt-c163-blocked-w8a8;opt-c192-swiglu-epilogue")
  add_qwen_hip_test(llama_prefill_gemm_bench
    tests/models/llama/hip/llama_prefill_gemm_bench.cpp
    "kernels;llama;quant;gemm;prefill;bench;nbfast-t2")
  add_qwen_hip_test(qwen_q4kxl_quant_ops_test
    tests/models/qwen/hip/quant/q4kxl_quant_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;gemm;k-quant;iquant;opt-q4kxl")
  add_qwen_hip_test(qwen_kquant_gemv_ops_test
    tests/models/qwen/hip/quant/kquant_gemv_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;gemv;k-quant")
  add_qwen_hip_test(qwen_dequant_ops_test
    tests/models/qwen/hip/dequant_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;quant;dequant;opt-c162-q8k-model")
  add_qwen_hip_test(qwen_module_ops_test
    tests/models/qwen/hip/module_ops_test.cpp
    "hip;gpu;kernels;qwen;qwen-kernel-oracle;slow;module")
  add_qwen_hip_test(qwen_l2_gpu_integration_test
    tests/models/qwen/hip/integration_test.cpp
    "hip;gpu;kernels;qwen;module;l2")

  # KAT device-dispatch bit-identity (old host loop vs
  # new device dispatch on the real MTP block, 8 vectors, memcmp).
  add_qwen_hip_test(qwen_kat_dispatch_test
    tests/models/qwen/hip/qwen_kat_dispatch_test.hip
    "gpu;models;qwen;kat")
  set_source_files_properties(
    tests/models/qwen/hip/qwen_kat_dispatch_test.hip
    TARGET_DIRECTORY qwen_kat_dispatch_test
    PROPERTIES LANGUAGE HIP)

  # Q8_0 lane-kernel bit-identity (lane vs staged kernels, memcmp;
  # "time" argument prints median microseconds of both).
  add_qwen_hip_test(qwen_q8_lane_gemm_test
    tests/models/qwen/hip/q8_lane_gemm_test.hip
    "gpu;models;qwen;q8")
  set_source_files_properties(
    tests/models/qwen/hip/q8_lane_gemm_test.hip
    TARGET_DIRECTORY qwen_q8_lane_gemm_test
    PROPERTIES LANGUAGE HIP)
endif()
