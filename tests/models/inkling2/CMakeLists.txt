# INK: CPU tests for the Inkling 2 loader, tokenizer and chat template. The
# bind and tokenizer tests open SUPERROC_INK_GGUF and skip (77) when it is
# unset, like the flint tests do.
function(add_inkling2_cpu_test target source)
  add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE superroc_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "cpu;models;inkling2")
endfunction()

add_inkling2_cpu_test(inkling2_template_test
  tests/models/inkling2/inkling2_template_test.cpp)

# Which image rows a prompt pass needs, and the check that refuses a pass
# over image positions without them (CPU, no model file).
add_inkling2_cpu_test(inkling2_image_rows_test
  tests/models/inkling2/inkling2_image_rows_test.cpp)

# Image-token placement against the V1 prompt (CPU).
add_inkling2_cpu_test(inkling2_vision_prompt_test
  tests/models/inkling2/inkling2_vision_prompt_test.cpp)
set_tests_properties(inkling2_vision_prompt_test PROPERTIES SKIP_RETURN_CODE 77)

add_inkling2_cpu_test(inkling2_tokenizer_test
  tests/models/inkling2/inkling2_tokenizer_test.cpp)
target_compile_definitions(inkling2_tokenizer_test PRIVATE
  INK_TOKREF="${PROJECT_SOURCE_DIR}/tests/models/inkling2/fixtures/tokens.jsonl")
set_tests_properties(inkling2_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)

add_inkling2_cpu_test(inkling2_bind_test
  tests/models/inkling2/inkling2_bind_test.cpp)
set_tests_properties(inkling2_bind_test PROPERTIES SKIP_RETURN_CODE 77)

# CPU bind of a tiny synthetic two-layer file with the stock expert mix
# (NVFP4 and Q5_K gate/up, NVFP4 and Q8_0 down, one F32 scale per expert
# tensor): binds every tensor once with the stock types.
add_inkling2_cpu_test(inkling2_stock_bind_test
  tests/models/inkling2/stock_bind_test.cpp)

# Incremental admission self-check for the Inkling template: verify mode
# against the full path, and the frontier without a second render
# (SUPERROC_INK_GGUF for the vocabulary).
add_inkling2_cpu_test(inkling2_incremental_admit_test
  tests/models/inkling2/inkling2_incremental_admit_test.cpp)
set_tests_properties(inkling2_incremental_admit_test PROPERTIES SKIP_RETURN_CODE 77)

# Load the Inkling DSpark sidecar and run one 8-row block on a
# recorded tap file. Skips (77) when the GGUF paths or the tap file are absent.
add_inkling2_cpu_test(inkling2_dspark_block_test
  tests/models/inkling2/inkling2_dspark_block_test.cpp)
set_tests_properties(inkling2_dspark_block_test PROPERTIES SKIP_RETURN_CODE 77)

# Score recorded taps. Skips (77) when the GGUF or tap dir is absent.
add_inkling2_cpu_test(inkling2_dspark_accept_test
  tests/models/inkling2/inkling2_dspark_accept_test.cpp)
set_tests_properties(inkling2_dspark_accept_test PROPERTIES SKIP_RETURN_CODE 77)

add_inkling2_cpu_test(inkling2_dspark_value_test
  tests/models/inkling2/inkling2_dspark_value_test.cpp)

# The forward pass against the llama.cpp reference pack on the Q8_0
# file. Env (set by the run, not here): SUPERROC_INK_GGUF, SUPERROC_INK_PROMPT,
# SUPERROC_INK_REF, SUPERROC_INK_GREEDY, SUPERROC_INK_GREEDY_PROMPTS.
if (ENGINE_ENABLE_HIP)
  add_executable(inkling2_forward_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_forward_test.cpp)
  target_link_libraries(inkling2_forward_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_forward_test COMMAND inkling2_forward_test)
  set_tests_properties(inkling2_forward_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # INKDSP: tap capture and the GPU drafter block vs the host forward.
  add_executable(inkling2_dspark_capture
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_capture.cpp)
  target_link_libraries(inkling2_dspark_capture PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_executable(inkling2_dspark_gpu_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_gpu_test.cpp)
  target_link_libraries(inkling2_dspark_gpu_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_gpu_test COMMAND inkling2_dspark_gpu_test)
  set_tests_properties(inkling2_dspark_gpu_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Sampled proposals: every row passes the verifier's row checks, and the
  # per-link rows are byte-identical to the chained greedy block rows.
  # Env (set by the run, not here): argv <drafter.gguf> <target.gguf>.
  # Needs both model files.
  add_executable(inkling2_dspark_sampled_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_sampled_test.cpp)
  target_link_libraries(inkling2_dspark_sampled_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_sampled_test COMMAND inkling2_dspark_sampled_test)
  set_tests_properties(inkling2_dspark_sampled_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Sampled DFlash2 proposals on the Inkling 2 target: sampled support on,
  # every row passes the verifier's row checks. Needs both model files.
  add_executable(inkling2_dflash_sampled_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_sampled_test.cpp)
  target_link_libraries(inkling2_dflash_sampled_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dflash_sampled_test COMMAND inkling2_dflash_sampled_test)
  set_tests_properties(inkling2_dflash_sampled_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Head shortlist kernels (Q8_0 -> Q4_K draft copy, exact rescore) vs the
  # full selector on synthetic rows. No model file needed.
  add_executable(inkling2_dflash_shortlist_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_shortlist_test.cpp)
  target_link_libraries(inkling2_dflash_shortlist_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_shortlist_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_shortlist_test COMMAND inkling2_dflash_shortlist_test)
  set_tests_properties(inkling2_dflash_shortlist_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # 2-bit shortlist head (Q8_0 -> Q2_K draft copy, custom GEMV, top-64
  # capped exact rescore) vs host dequant and the full selector.
  add_executable(inkling2_dflash_head2_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_head2_test.cpp)
  target_link_libraries(inkling2_dflash_head2_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_head2_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_head2_test COMMAND inkling2_dflash_head2_test)
  set_tests_properties(inkling2_dflash_head2_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Producer-quantized int8 FFN input: SwiGLU-written
  # tiled Q8_1 feeding the pre-quantized ffn_down GEMM vs the FP32 route on
  # synthetic Q8_0/Q6_K weights. No model file needed.
  add_executable(inkling2_dflash_ffn_int8_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_ffn_int8_test.cpp)
  target_link_libraries(inkling2_dflash_ffn_int8_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_ffn_int8_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_ffn_int8_test COMMAND inkling2_dflash_ffn_int8_test)
  set_tests_properties(inkling2_dflash_ffn_int8_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Draft-only Q2_K ffn_down copy (pilot) vs the FP32
  # source on synthetic rows, and the head-shape WMMA GEMV pointed at the
  # ffn shape vs the WMMA host oracle. No model file needed.
  add_executable(inkling2_dflash_ffn_q2_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_ffn_q2_test.cpp)
  target_link_libraries(inkling2_dflash_ffn_q2_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_ffn_q2_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_ffn_q2_test COMMAND inkling2_dflash_ffn_q2_test)
  set_tests_properties(inkling2_dflash_ffn_q2_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Fused attention-output dynamic conv + residual + RMSNorm
  # vs the three separate launches on synthetic rows. No model file.
  add_executable(inkling2_dflash_conv_resnorm_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_conv_resnorm_test.cpp)
  target_link_libraries(inkling2_dflash_conv_resnorm_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_conv_resnorm_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_conv_resnorm_test COMMAND inkling2_dflash_conv_resnorm_test)
  set_tests_properties(inkling2_dflash_conv_resnorm_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Device-position kernels for proposal graph capture (wave attention and
  # QK-norm+RoPE) vs the host-position routes on synthetic rows.
  add_executable(inkling2_dflash_graph_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_graph_test.cpp)
  target_link_libraries(inkling2_dflash_graph_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_graph_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_graph_test COMMAND inkling2_dflash_graph_test)
  set_tests_properties(inkling2_dflash_graph_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Rows-shared split attention: one K/V load shared by
  # the block rows vs the wave route on synthetic seat-shaped rows.
  # No model file needed.
  add_executable(inkling2_dflash_attn_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_attn_rows_test.cpp)
  target_link_libraries(inkling2_dflash_attn_rows_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dflash_attn_rows_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_dflash_attn_rows_test COMMAND inkling2_dflash_attn_rows_test)
  set_tests_properties(inkling2_dflash_attn_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  add_executable(inkling2_dspark_link_equiv_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_link_equiv_test.cpp)
  target_link_libraries(inkling2_dspark_link_equiv_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_link_equiv_test COMMAND inkling2_dspark_link_equiv_test)
  set_tests_properties(inkling2_dspark_link_equiv_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  add_executable(inkling2_dspark_shortlist_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_shortlist_test.cpp)
  target_link_libraries(inkling2_dspark_shortlist_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_shortlist_test COMMAND inkling2_dspark_shortlist_test)
  set_tests_properties(inkling2_dspark_shortlist_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Markov-context drafter file: a float64 host reference of one draft block
  # from real target taps against the device session.
  # argv <variant drafter.gguf> <target.gguf> <tap dir> [seq] [positions].
  add_executable(inkling2_dspark_ctx_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_ctx_test.cpp)
  target_link_libraries(inkling2_dspark_ctx_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_ctx_test COMMAND inkling2_dspark_ctx_test)
  set_tests_properties(inkling2_dspark_ctx_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Follow-up resume: a restore that re-feeds the recorded prefix rewinds
  # and drafts; a re-fed prefix with different tokens raises the floor.
  # Env (set by the run, not here): argv <drafter.gguf> <target.gguf>.
  # Needs both model files.
  add_executable(inkling2_dspark_resume_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_resume_test.cpp)
  target_link_libraries(inkling2_dspark_resume_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_resume_test COMMAND inkling2_dspark_resume_test)
  set_tests_properties(inkling2_dspark_resume_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Checks the draft argmax-probability kernel vs a host softmax-max
  # reference, and the confidence-keep rule (first below-floor index, at
  # least 1). No model file needed.
  add_executable(inkling2_dspark_pmax_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_pmax_test.cpp)
  target_link_libraries(inkling2_dspark_pmax_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_pmax_test COMMAND inkling2_dspark_pmax_test)
  set_tests_properties(inkling2_dspark_pmax_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Checks that the rolling drafter cache (SUPERROC_DSPARK_RING=1) is byte-identical
  # to today's path below 1024 positions. Env (set by the run, not here):
  # argv <drafter.gguf> <target.gguf> <out.bin>. Needs both model files.
  add_executable(inkling2_dspark_ring_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dspark_ring_test.cpp)
  target_link_libraries(inkling2_dspark_ring_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dspark_ring_test COMMAND inkling2_dspark_ring_test)
  set_tests_properties(inkling2_dspark_ring_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # The armed mid-prompt checkpoint fires and restores exactly.
  # argv: <gguf> <prompt-text> <N> <arm>. The first case ends inside a prompt
  # pass, the second one lies behind the 1024-row local window.
  add_executable(inkling2_checkpoint_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_checkpoint_test.cpp)
  target_link_libraries(inkling2_checkpoint_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_checkpoint_test COMMAND inkling2_checkpoint_test
    "$SUPERROC_INK_GGUF" "$SUPERROC_INK_PPL_TEXT" 300 173)
  add_test(NAME inkling2_checkpoint_window_test COMMAND inkling2_checkpoint_test
    "$SUPERROC_INK_GGUF" "$SUPERROC_INK_PPL_TEXT" 1300 1100)
  set_tests_properties(inkling2_checkpoint_test inkling2_checkpoint_window_test
    PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # One decode token at SUPERROC_INK_PROFILE (default 512). Skips without
  # SUPERROC_INK_GGUF. Does not compare a reference pack.
  add_executable(inkling2_profile_token
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_profile_token.cpp)
  target_link_libraries(inkling2_profile_token PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_profile_token COMMAND inkling2_profile_token)
  set_tests_properties(inkling2_profile_token PROPERTIES
    LABELS "bench;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Fused control chain and fused norm/mix chains vs the current kernels.
  add_executable(inkling2_ctrl_fused_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_ctrl_fused_test.cpp)
  target_link_libraries(inkling2_ctrl_fused_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_ctrl_fused_test COMMAND inkling2_ctrl_fused_test)
  set_tests_properties(inkling2_ctrl_fused_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Fused router vs the current kernel, including the 3 greedy prompts.
  add_executable(inkling2_router_fused_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_router_fused_test.cpp)
  target_link_libraries(inkling2_router_fused_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_router_fused_test COMMAND inkling2_router_fused_test)
  set_tests_properties(inkling2_router_fused_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Prompt pass vs token-by-token decode + prompt-pass PPL.
  add_executable(inkling2_prefill_consistency_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_prefill_consistency_test.cpp)
  target_link_libraries(inkling2_prefill_consistency_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_prefill_consistency_test
    COMMAND inkling2_prefill_consistency_test)
  set_tests_properties(inkling2_prefill_consistency_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77 TIMEOUT 600)
  # Dumps the last-row logits of one prompt pass for byte-for-byte A/B of
  # prompt-pass engine variants (PROBE_OUT, PROBE_N).
  add_executable(moe_prefill_logits_probe EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/moe_prefill_logits_probe.cpp)
  target_link_libraries(moe_prefill_logits_probe PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  # Prompt throughput at 512/4096/32768 on Q8_0 + FP4-FAST.
  add_executable(inkling2_prompt_bench_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_prompt_bench_test.cpp)
  target_link_libraries(inkling2_prompt_bench_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_prompt_bench_test COMMAND inkling2_prompt_bench_test)
  set_tests_properties(inkling2_prompt_bench_test PROPERTIES
    LABELS "bench;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Prompt-pass expert tile split. One profile per size.
  add_executable(inkling2_expert_q10_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_expert_q10_test.cpp)
  target_link_libraries(inkling2_expert_q10_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_expert_q10_test COMMAND inkling2_expert_q10_test)
  set_tests_properties(inkling2_expert_q10_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Per-op dump at physical layer 9 vs 8 + op-group profile.
  add_executable(inkling2_prompt_q4_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_prompt_q4_test.cpp)
  target_link_libraries(inkling2_prompt_q4_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_prompt_q4_test COMMAND inkling2_prompt_q4_test)
  set_tests_properties(inkling2_prompt_q4_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # fp16 projection path vs today's path (logits + PPL).
  add_executable(inkling2_proj_fp16_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_proj_fp16_test.cpp)
  target_link_libraries(inkling2_proj_fp16_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_proj_fp16_test
    COMMAND inkling2_proj_fp16_test)
  set_tests_properties(inkling2_proj_fp16_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Verify-cost curve (n = 1..8 prompt passes vs 1 decode step).
  add_executable(inkling2_verify_curve_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_curve_test.cpp)
  target_link_libraries(inkling2_verify_curve_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_verify_curve_test
    COMMAND inkling2_verify_curve_test)
  set_tests_properties(inkling2_verify_curve_test PROPERTIES
    LABELS "bench;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # BF16-shadow decode (fused control + router GEMV) bit-identical to
  # F32; fixed-seed random inputs, no model file needed.
  add_executable(inkling2_bf16_decode_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_bf16_decode_test.cpp)
  target_link_libraries(inkling2_bf16_decode_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_bf16_decode_test
    COMMAND inkling2_bf16_decode_test)
  set_tests_properties(inkling2_bf16_decode_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) fused router vs one single-row call per row
  # (ids, weights, prob/sel scores by memcmp); fixed-seed random inputs,
  # F32 and BF16-shadow weights, no model file needed.
  add_executable(inkling2_router_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_router_rows_test.cpp)
  target_link_libraries(inkling2_router_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_router_rows_test
    COMMAND inkling2_router_rows_test)
  set_tests_properties(inkling2_router_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) fused control vs one single-row call per row
  # (cur of every control, user pair/gate/gain/forget by memcmp); count
  # 1..4, F32 and BF16-shadow weights, contiguous and padded strides, no
  # model file needed.
  add_executable(inkling2_ctrl_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_ctrl_rows_test.cpp)
  target_link_libraries(inkling2_ctrl_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_ctrl_rows_test
    COMMAND inkling2_ctrl_rows_test)
  set_tests_properties(inkling2_ctrl_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) depth-mix / norm kernels vs one single-row call
  # per row (F32 out, and Q8 qs/ds where present, by memcmp); count 1..6,
  # no model file needed.
  add_executable(inkling2_mix_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_mix_rows_test.cpp)
  target_link_libraries(inkling2_mix_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_mix_rows_test
    COMMAND inkling2_mix_rows_test)
  set_tests_properties(inkling2_mix_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) decode attention of one sequence vs one
  # single-row RelNormKv + V2 call per row (out, scores, table, normed v,
  # written KV rows by memcmp); full 4096-cell planes and the local 3072
  # ring (window 1024), pos0 in {0, 700, 1023, 1024, 3000}, no model file.
  add_executable(inkling2_dattn_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dattn_rows_test.cpp)
  target_link_libraries(inkling2_dattn_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_dattn_rows_test
    COMMAND inkling2_dattn_rows_test)
  set_tests_properties(inkling2_dattn_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) short decode convolutions vs one single-row call per row
  # (outputs, final state and every per-row state by memcmp); K/V 1024 with
  # static and dynamic taps, attn-out and ffn-out 2304 with residual, no
  # model file needed.
  add_executable(inkling2_conv_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_conv_rows_test.cpp)
  target_link_libraries(inkling2_conv_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_conv_rows_test
    COMMAND inkling2_conv_rows_test)
  set_tests_properties(inkling2_conv_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # R-row (1..8) remaining small decode kernels vs one single-row call per
  # row (F32 and Q8 outputs by memcmp); RMSNormQ8, strided fused RMS, the
  # attention prologue (per-row tau), the logit softcap and the F16 KV
  # write, no model file needed.
  add_executable(inkling2_small_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_small_rows_test.cpp)
  target_link_libraries(inkling2_small_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_small_rows_test
    COMMAND inkling2_small_rows_test)
  set_tests_properties(inkling2_small_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Batched prompt router vs per-row router (logits + PPL).
  add_executable(inkling2_router_batched_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_router_batched_test.cpp)
  target_link_libraries(inkling2_router_batched_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_router_batched_test
    COMMAND inkling2_router_batched_test)
  set_tests_properties(inkling2_router_batched_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # LDS-tiled router GEMM vs BatchedGEMM, bit for bit (no model
  # file needed: fixed-seed random inputs).
  add_executable(inkling2_router_gemm_exact_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_router_gemm_exact_test.cpp)
  target_link_libraries(inkling2_router_gemm_exact_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_router_gemm_exact_test
    COMMAND inkling2_router_gemm_exact_test)
  set_tests_properties(inkling2_router_gemm_exact_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # control-down MMA kernel (+ folded norm) vs (a) + DownOld (no model
  # file needed: fixed-seed random inputs at the real shapes).
  add_executable(inkling2_ctrl_mma_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_ctrl_mma_test.cpp)
  target_link_libraries(inkling2_ctrl_mma_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_ctrl_mma_test
    COMMAND inkling2_ctrl_mma_test)
  set_tests_properties(inkling2_ctrl_mma_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # One-read control down vs the two-read kernel, word for word (no model
  # file needed: fixed-seed random inputs at the real shapes).
  add_executable(inkling2_ctrl_oneread_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_ctrl_oneread_test.cpp)
  target_link_libraries(inkling2_ctrl_oneread_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_ctrl_oneread_test
    COMMAND inkling2_ctrl_oneread_test)
  set_tests_properties(inkling2_ctrl_oneread_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Fused attention prologue vs the six launches, bit for bit (no
  # model file needed: fixed-seed random inputs at the real shapes).
  add_executable(inkling2_prologue_exact_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_prologue_exact_test.cpp)
  target_link_libraries(inkling2_prologue_exact_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_prologue_exact_test
    COMMAND inkling2_prologue_exact_test)
  set_tests_properties(inkling2_prologue_exact_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Transposed prompt attention vs the served kernel at the real shapes
  # (synthetic inputs, no model file); "time" prints us per call.
  add_executable(inkling2_attn_t_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_t_test.cpp
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_t_ref.hip)
  target_link_libraries(inkling2_attn_t_test PRIVATE superroc_core hip::host)
  add_test(NAME inkling2_attn_t_test COMMAND inkling2_attn_t_test)
  set_tests_properties(inkling2_attn_t_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    ENVIRONMENT "SUPERROC_INK_ATTN_FASTEDGE=1"
    SKIP_RETURN_CODE 77)
  # Plan-fed routed gate + up and the shared-tile rows attention vs the
  # paths they replace, bit for bit (no model file: synthetic inputs).
  add_executable(inkling2_verify_shared_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_shared_test.cpp)
  target_link_libraries(inkling2_verify_shared_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas
    roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_shared_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_verify_shared_test
    COMMAND inkling2_verify_shared_test)
  set_tests_properties(inkling2_verify_shared_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # The same checks with the self-planning gate + up in its pair-table form.
  add_test(NAME inkling2_verify_shared_table_test
    COMMAND inkling2_verify_shared_test)
  set_tests_properties(inkling2_verify_shared_table_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    ENVIRONMENT "SUPERROC_INK_MOE_GATE_LEAN=0"
    SKIP_RETURN_CODE 77)
  # Q8_0 wide expert routes vs the slower union route, row-independence and
  # a timing run of both (no model file; fixed-seed Q8_0 weights).
  add_executable(inkling2_moe_wide_q8_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_q8_test.cpp)
  target_link_libraries(inkling2_moe_wide_q8_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas
    roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_q8_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_moe_wide_q8_test
    COMMAND inkling2_moe_wide_q8_test)
  set_tests_properties(inkling2_moe_wide_q8_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  add_executable(inkling2_moe_wide_fine_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_fine_test.cpp)
  target_link_libraries(inkling2_moe_wide_fine_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas
    roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_fine_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_moe_wide_fine_test
    COMMAND inkling2_moe_wide_fine_test)
  set_tests_properties(inkling2_moe_wide_fine_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # ROCmFP5 (file type 141) routed experts beside the fine ones (no model
  # file; random 21-byte blocks).
  add_executable(inkling2_moe_wide_five_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_five_test.cpp)
  target_link_libraries(inkling2_moe_wide_five_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas
    roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_wide_five_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_moe_wide_five_test
    COMMAND inkling2_moe_wide_five_test)
  set_tests_properties(inkling2_moe_wide_five_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # F16 routed gate/up hook vs today's W8A8 gate/up inside the MoE
  # (no model file; random type-100 stacks). Needs the inkling2 prefill TU
  # (InkMoeGateUpF16) and the Flash-Next routed kernels (LANGUAGE HIP).
  add_executable(inkling2_moe_f16_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_f16_test.cpp)
  target_link_libraries(inkling2_moe_f16_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_moe_f16_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_moe_f16_test COMMAND inkling2_moe_f16_test)
  set_tests_properties(inkling2_moe_f16_test PROPERTIES
    LABELS "hip;gpu;models;inkling2")
  # fused gate/up+SITU (kPair InkSitu) vs the old three steps on the
  # real model's first layer. Skips without SUPERROC_INK_GGUF.
  add_executable(inkling2_situ_fused_exact_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_situ_fused_exact_test.cpp)
  target_link_libraries(inkling2_situ_fused_exact_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_situ_fused_exact_test.cpp
    PROPERTIES LANGUAGE HIP)
  add_test(NAME inkling2_situ_fused_exact_test
    COMMAND inkling2_situ_fused_exact_test)
  set_tests_properties(inkling2_situ_fused_exact_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Routed F16 expert GEMM microbench on the model's real shapes (no
  # model file needed); EXCLUDE_FROM_ALL like the other benches.
  add_executable(inkling2_routed_f16_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_routed_f16_bench.cpp)
  target_link_libraries(inkling2_routed_f16_bench PRIVATE
    superroc_qwen38_flash_next hip::host)
  # Projection inventory + launcher microbench at M=512.
  add_executable(inkling2_proj_bench_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_proj_bench_test.cpp)
  target_link_libraries(inkling2_proj_bench_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_proj_bench_test COMMAND inkling2_proj_bench_test)
  set_tests_properties(inkling2_proj_bench_test PROPERTIES
    LABELS "bench;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # INKPF: standalone prefill-attention test (prefill, decode F16 and KvWrite F16 against the decode oracle).
  add_executable(inkling2_prefill_attention_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_prefill_attention_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_prefill_attention_test PRIVATE hip::host)
  target_compile_definitions(inkling2_prefill_attention_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_prefill_attention_test
    COMMAND inkling2_prefill_attention_test)
  set_tests_properties(inkling2_prefill_attention_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Per-kernel microbench of the decode attention group (no model
  # file needed; shapes only).
  add_executable(inkling2_attn_group_bench
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_group_bench.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_attn_group_bench PRIVATE hip::host)
  target_compile_definitions(inkling2_attn_group_bench PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_attn_group_bench
    COMMAND inkling2_attn_group_bench)
  set_tests_properties(inkling2_attn_group_bench PROPERTIES
    LABELS "bench;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Wall-clock cost of one verification pass by row count (bench, no CTest
  # entry; needs the model file).
  add_executable(inkling2_verify_cost_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_cost_bench.cpp)
  target_link_libraries(inkling2_verify_cost_bench PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  # verify_mt bandwidth by row count on the real dense shapes (bench, no
  # CTest entry; needs the model file).
  add_executable(inkling2_verify_m_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_m_bench.cpp)
  target_link_libraries(inkling2_verify_m_bench PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  # Verification rows through the prompt pass vs token-by-token decode.
  add_executable(inkling2_verify_rows_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_rows_test.cpp)
  target_link_libraries(inkling2_verify_rows_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_verify_rows_test COMMAND inkling2_verify_rows_test
    "$SUPERROC_INK_GGUF" "$SUPERROC_INK_PPL_TEXT")
  set_tests_properties(inkling2_verify_rows_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # The padded tail of verify rows is minus infinity; no model file needed.
  add_executable(inkling2_logits_tail_hip_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_logits_tail_hip_test.hip)
  target_link_libraries(inkling2_logits_tail_hip_test PRIVATE
    superroc_core hip::host)
  add_test(NAME inkling2_logits_tail_hip_test
    COMMAND inkling2_logits_tail_hip_test)
  set_tests_properties(inkling2_logits_tail_hip_test PROPERTIES
    LABELS "hip;gpu;gfx1151;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Regression: multi-round verify->partial-commit with accumulation.
  # Catches conv-snapshot pollution across rows (partial rewinds must restore
  # the accepted prefix's conv state exactly); single-round identity cannot
  # see it (post-token argmax is robust, full rewinds are no-ops).
  add_executable(inkling2_verify_rounds_partial_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_verify_rounds_partial_test.cpp)
  target_link_libraries(inkling2_verify_rounds_partial_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_verify_rounds_partial_test
    COMMAND inkling2_verify_rounds_partial_test
    "$SUPERROC_INK_GGUF" "$SUPERROC_INK_PPL_TEXT" 2047)
  # The same with one launch per row (SUPERROC_INK_ROWS_MULTI=0).
  add_test(NAME inkling2_verify_rounds_partial_single_test
    COMMAND inkling2_verify_rounds_partial_test
    "$SUPERROC_INK_GGUF" "$SUPERROC_INK_PPL_TEXT" 0)
  set_tests_properties(inkling2_verify_rounds_partial_test
    inkling2_verify_rounds_partial_single_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
  # Fused attention kernels vs the separate launches, bit for bit.
  add_executable(inkling2_attn_fused_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_fused_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_attn_fused_test PRIVATE hip::host)
  target_compile_definitions(inkling2_attn_fused_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_attn_fused_test
    COMMAND inkling2_attn_fused_test)
  set_tests_properties(inkling2_attn_fused_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # QFOLD_ATTN: the S4 attention producers (S2 last split, wide combine)
  # and the S6 head norm write the GENERIC Q8_1 slot themselves; the bytes must
  # equal the standalone quant of the same float row (memcmp). Links
  # superroc_core, which already owns both TUs; no model file needed.
  add_executable(inkling2_qfold_attn_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_qfold_attn_test.cpp)
  target_link_libraries(inkling2_qfold_attn_test PRIVATE superroc_core)
  add_test(NAME inkling2_qfold_attn_test
    COMMAND inkling2_qfold_attn_test)
  set_tests_properties(inkling2_qfold_attn_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Default prefill attention vs SUPERROC_INK_ATTN_BAND=mma.
  add_executable(inkling2_attn_band_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_band_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_attn_band_test PRIVATE hip::host)
  target_compile_definitions(inkling2_attn_band_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_attn_band_test
    COMMAND inkling2_attn_band_test)
  set_tests_properties(inkling2_attn_band_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Block-vs-single exactness of SUPERROC_INK_ATTN_EDGE=mma.
  add_executable(inkling2_attn_edge_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_edge_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_attn_edge_test PRIVATE hip::host)
  target_compile_definitions(inkling2_attn_edge_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_attn_edge_test
    COMMAND inkling2_attn_edge_test edge_ref.bin)
  set_tests_properties(inkling2_attn_edge_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    # Without this the comparison of the block with single rows is left out.
    ENVIRONMENT "SUPERROC_INK_ATTN_EDGE=mma"
    SKIP_RETURN_CODE 77)
  # Default prefill attention vs SUPERROC_INK_ATTN_FA=1.
  add_executable(inkling2_attn_fa_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_attn_fa_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_attn_fa_test PRIVATE hip::host)
  target_compile_definitions(inkling2_attn_fa_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_attn_fa_test
    COMMAND inkling2_attn_fa_test)
  set_tests_properties(inkling2_attn_fa_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # The one-pass attention of the reply steps against its formula, and a row
  # alone against the row in a pass (no model file).
  add_executable(inkling2_full_attention_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_full_attention_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_full_attention_test PRIVATE hip::host)
  target_compile_definitions(inkling2_full_attention_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_full_attention_test
    COMMAND inkling2_full_attention_test)
  set_tests_properties(inkling2_full_attention_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Split-K decode attention (V2) against the V1 oracle.
  add_executable(inkling2_decode_attention_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_decode_attention_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_decode_attention_test PRIVATE hip::host)
  target_compile_definitions(inkling2_decode_attention_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_decode_attention_test
    COMMAND inkling2_decode_attention_test)
  set_tests_properties(inkling2_decode_attention_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # S2 single-launch short-n path vs the V1 oracle (gate a), plus
  # --dump for the cross-process S2-vs-M1 max_rel compare.
  add_executable(inkling2_dattn_s2_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dattn_s2_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_dattn_s2_test PRIVATE hip::host)
  target_compile_definitions(inkling2_dattn_s2_test PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_dattn_s2_test
    COMMAND inkling2_dattn_s2_test)
  set_tests_properties(inkling2_dattn_s2_test PROPERTIES
    LABELS "hip;gpu;models;inkling2"
    SKIP_RETURN_CODE 77)
  # Decode-attention microbench (no model; us/call + GB/s at the
  # real shapes). Env: SUPERROC_INK_DATTN_S2* knobs honored via the V2 router.
  add_executable(inkling2_dattn_q1_bench
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_dattn_q1_bench.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip)
  target_link_libraries(inkling2_dattn_q1_bench PRIVATE hip::host)
  target_compile_definitions(inkling2_dattn_q1_bench PRIVATE
    ENGINE_ENABLE_HIP=1)
  add_test(NAME inkling2_dattn_q1_bench
    COMMAND inkling2_dattn_q1_bench)
  set_tests_properties(inkling2_dattn_q1_bench PROPERTIES
    LABELS "bench;models;inkling2"
    SKIP_RETURN_CODE 77)
  # End-to-end gate for V5 at depth (PPL20K + long greedy + speed).
  # Env (set by the run, not here): SUPERROC_INK_GGUF, SUPERROC_INK_PPL_TEXT,
  # SUPERROC_INK_CTX, SUPERROC_INK_DEPTH_MODE, SUPERROC_INK_DATTN_V5.
  add_executable(inkling2_depth_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_depth_test.cpp)
  target_link_libraries(inkling2_depth_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_depth_test COMMAND inkling2_depth_test)
  set_tests_properties(inkling2_depth_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77 TIMEOUT 1200)

  # Projector embeddings against the V1 dump of the test image.
  add_executable(inkling2_vision_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_vision_test.cpp)
  target_link_libraries(inkling2_vision_test PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_vision_test COMMAND inkling2_vision_test)
  set_tests_properties(inkling2_vision_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)

  # Encode wall time for the test image and a 1024x1024 image.
  add_executable(inkling2_vision_time
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_vision_time.cpp)
  target_link_libraries(inkling2_vision_time PRIVATE
    superroc_core hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_vision_time COMMAND inkling2_vision_time)
  set_tests_properties(inkling2_vision_time PROPERTIES
    LABELS "bench;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)

  # Image rows through the text model, greedy reply, text PPL.
  add_executable(inkling2_vision_e2e_test
    ${PROJECT_SOURCE_DIR}/tests/models/inkling2/inkling2_vision_e2e_test.cpp)
  target_link_libraries(inkling2_vision_e2e_test PRIVATE
    superroc_core superroc_qwen38_flash_next hip::host roc::hipblas roc::rocblas)
  add_test(NAME inkling2_vision_e2e_test COMMAND inkling2_vision_e2e_test)
  set_tests_properties(inkling2_vision_e2e_test PROPERTIES
    LABELS "hip;gpu;models;inkling2;external-model"
    SKIP_RETURN_CODE 77)
endif()
