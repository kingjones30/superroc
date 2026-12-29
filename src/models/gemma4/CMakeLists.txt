# Gemma 4 (gemma4) model package: config, weight binding, chat template, the
# reasoning-channel parser and the float32 CPU reference forward. GPU kernels and serving are not part of this package
# yet.
add_library(superroc_gemma4 STATIC
  config.cpp
  weights.cpp
  chat_template.cpp
  reasoning.cpp
  constraint.cpp
  mtp.cpp)

target_include_directories(superroc_gemma4 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_gemma4 PUBLIC superroc_core)

# The float32 CPU reference forward. It decodes every weight row on the fly
# and is only built by the validation targets; it keeps -O2 in every
# configuration, and its OpenMP loops split output rows only, so every dot
# product keeps one accumulation order.
add_library(superroc_gemma4_reference STATIC EXCLUDE_FROM_ALL
  reference.cpp
  mtp_reference.cpp)
target_link_libraries(superroc_gemma4_reference PUBLIC superroc_gemma4)
set_source_files_properties(reference.cpp mtp_reference.cpp PROPERTIES COMPILE_OPTIONS "-O2")
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(superroc_gemma4_reference PUBLIC OpenMP::OpenMP_CXX)
endif()

# The tests are registered by the root list file's BUILD_TESTING block
# (superroc_gemma4_register_tests, after its include(CTest): testing is not
# enabled yet when this directory is added).
#
# gemma4_bind_test loads every GGUF named on its command line (metadata and
# tensor table only), builds the config, binds every tensor and prints the
# type histogram. The files come from GEMMA4_GGUF and GEMMA4_MTP_GGUF: without
# them it counts as skipped, like every test labelled gemma4_model.
function(superroc_gemma4_register_tests)
  # The root list file calls this, so the source is named by its full path.
  add_executable(gemma4_bind_test
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_bind_test.cpp)
  target_link_libraries(gemma4_bind_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_bind_test COMMAND gemma4_bind_test "$GEMMA4_GGUF")
  set_tests_properties(gemma4_bind_test PROPERTIES
    LABELS "cpu;gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_tokenizer_test checks the kGemma4 tokenizer mode, the chat
  # template and the reasoning-channel parser, and compares both against the
  # reference renders and ids named on its command line.
  add_executable(gemma4_tokenizer_test
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_tokenizer_test.cpp)
  target_link_libraries(gemma4_tokenizer_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_tokenizer_test
    COMMAND gemma4_tokenizer_test "$GEMMA4_GGUF")
  set_tests_properties(gemma4_tokenizer_test PROPERTIES
    LABELS "cpu;gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_tool_render_test checks the tool-declaration block of the chat
  # template byte for byte against jinja2 renders of the official template
  # (tools only; a call and its result; two tools and two calls). No model
  # file is needed, so it always runs.
  add_executable(gemma4_tool_render_test
    ${PROJECT_SOURCE_DIR}/tests/models/gemma4/tool_render_test.cpp)
  target_link_libraries(gemma4_tool_render_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_tool_render_test COMMAND gemma4_tool_render_test)
  set_tests_properties(gemma4_tool_render_test PROPERTIES LABELS "cpu")

  # gemma4_reference_test runs the CPU reference forward over prompts whose
  # next-token logits were recorded from the reference engine on the same
  # file, and scores every row (KL, top-1) and the greedy continuation. It
  # needs the artifact and the records, and skips without arguments.
  add_executable(gemma4_reference_test
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_reference_test.cpp)
  set_source_files_properties(
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_reference_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(gemma4_reference_test PRIVATE
    superroc_gemma4_reference)
  add_test(NAME gemma4_reference_test COMMAND gemma4_reference_test)
  set_tests_properties(gemma4_reference_test PROPERTIES
    LABELS "cpu;gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_draft_head_test checks the vocabulary rows a draft step scores. No
  # model file is needed, so it always runs.
  add_executable(gemma4_draft_head_test
    ${PROJECT_SOURCE_DIR}/tests/models/gemma4/draft_head_test.cpp)
  target_link_libraries(gemma4_draft_head_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_draft_head_test COMMAND gemma4_draft_head_test)
  set_tests_properties(gemma4_draft_head_test PROPERTIES
    LABELS "cpu;gemma4")

  # gemma4_draft_draw_test checks the sampled draft draw (top-16 row, map,
  # q) and the p/q accept plus residual rule on fixed distributions. No
  # model file is needed, so it always runs.
  add_executable(gemma4_draft_draw_test
    ${PROJECT_SOURCE_DIR}/tests/models/gemma4/draft_draw_test.cpp)
  target_link_libraries(gemma4_draft_draw_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_draft_draw_test COMMAND gemma4_draft_draw_test)
  set_tests_properties(gemma4_draft_draw_test PROPERTIES
    LABELS "cpu;gemma4")

  # gemma4_draft_words_test checks which vocabulary rows the drafter's short
  # head holds, and that a reply with a seed drops the words of other texts.
  add_executable(gemma4_draft_words_test
    ${PROJECT_SOURCE_DIR}/tests/models/gemma4/draft_words_test.cpp)
  target_link_libraries(gemma4_draft_words_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_draft_words_test COMMAND gemma4_draft_words_test)
  set_tests_properties(gemma4_draft_words_test PROPERTIES
    LABELS "cpu;gemma4")

  # gemma4_mtp_test runs the drafter's CPU reference over the target's CPU
  # reference (greedy continuation of the recorded prompts) and reports the
  # acceptance of its proposals per draft depth. It needs both artifacts and
  # skips without arguments.
  add_executable(gemma4_mtp_test
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_mtp_test.cpp)
  set_source_files_properties(
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_mtp_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(gemma4_mtp_test PRIVATE superroc_gemma4_reference)
  add_test(NAME gemma4_mtp_test
    COMMAND gemma4_mtp_test "$GEMMA4_GGUF" "$GEMMA4_MTP_GGUF" --bind)
  set_tests_properties(gemma4_mtp_test PROPERTIES
    LABELS "cpu;gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_attention_test checks the attention, norm and RoPE operators on
  # synthetic data against a CPU formula with double accumulation (no model
  # file); --bench prints decode timings.
  if(ENGINE_ENABLE_HIP)
    add_executable(gemma4_attention_test
      ${PROJECT_SOURCE_DIR}/tests/models/gemma4/attention_test.cpp)
    target_link_libraries(gemma4_attention_test PRIVATE superroc_gemma4_gpu)
    add_test(NAME gemma4_attention_test COMMAND gemma4_attention_test)
    set_tests_properties(gemma4_attention_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)

    # gemma4_ops_test checks the fused block tails of gemma4_ops.hpp against
    # the unfused sequence bit for bit on synthetic data (no model file) and
    # prints the cost of one block tail in each form.
    add_executable(gemma4_ops_test
      ${PROJECT_SOURCE_DIR}/tests/models/gemma4/ops_test.cpp)
    target_link_libraries(gemma4_ops_test PRIVATE superroc_gemma4_gpu)
    add_test(NAME gemma4_ops_test COMMAND gemma4_ops_test)
    set_tests_properties(gemma4_ops_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
  endif()

  # gemma4_moe_test checks the router and the GELU feed-forward operators of
  # gemma4_moe.hpp against CPU formulas on synthetic data (no model file).
  # gemma4_moe_shared_test is the same source with only the shared kernels'
  # OLD entry points: it prints a hash of each output so that a build of the
  # base tree and a build of this tree can be compared (bit identity).
  if(TARGET superroc_gemma4_gpu)
    set(_g4_moe_src ${PROJECT_SOURCE_DIR}/tests/models/gemma4/moe_test.cpp)
    set_source_files_properties(${_g4_moe_src} PROPERTIES LANGUAGE HIP)
    add_executable(gemma4_moe_test ${_g4_moe_src})
    target_link_libraries(gemma4_moe_test PRIVATE superroc_gemma4_gpu)
    add_test(NAME gemma4_moe_test COMMAND gemma4_moe_test)
    set_tests_properties(gemma4_moe_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
    add_executable(gemma4_moe_shared_test ${_g4_moe_src})
    target_compile_definitions(gemma4_moe_shared_test PRIVATE
      GEMMA4_MOE_SHARED_ONLY=1)
    target_link_libraries(gemma4_moe_shared_test PRIVATE superroc_core)
    add_test(NAME gemma4_moe_shared_test COMMAND gemma4_moe_shared_test)
    set_tests_properties(gemma4_moe_shared_test PROPERTIES
      LABELS "gpu;hip;gemma4_shared" SKIP_RETURN_CODE 77)

    # gemma4_moe_fp5_test checks the routed experts in the 5.25-bit blocks
    # (file type 141) against a CPU image in double: the union path of one
    # row to eight rows (the same bits), the reply path and the prompt path
    # (9, 64 and 600 rows, with and without the F16 route), and the 4-bit
    # fast type (101) beside it.
    set(_g4_moe_fp5_src ${PROJECT_SOURCE_DIR}/tests/models/gemma4/moe_fp5_test.cpp)
    set_source_files_properties(${_g4_moe_fp5_src} PROPERTIES LANGUAGE HIP)
    add_executable(gemma4_moe_fp5_test ${_g4_moe_fp5_src})
    target_link_libraries(gemma4_moe_fp5_test PRIVATE superroc_gemma4_gpu)
    add_test(NAME gemma4_moe_fp5_test COMMAND gemma4_moe_fp5_test)
    set_tests_properties(gemma4_moe_fp5_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
  endif()

  # gemma4_router_test checks the batched prompt-pass router logits against
  # the per-row F32 GEMV on synthetic data (no model file) and times both
  # forms at 2048 rows.
  if(TARGET superroc_gemma4_gpu)
    add_executable(gemma4_router_test
      ${PROJECT_SOURCE_DIR}/tests/models/gemma4/router_test.cpp)
    target_link_libraries(gemma4_router_test PRIVATE superroc_gemma4_gpu)
    add_test(NAME gemma4_router_test COMMAND gemma4_router_test)
    set_tests_properties(gemma4_router_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
  endif()

  # gemma4_mtp_gpu_test runs the drafter's GPU operators against CPU formulas
  # on synthetic data (label gemma4_unit) and one draft step against the CPU
  # reference on the real files (label gemma4_model; it needs both files on
  # its command line and skips without them).
  if(TARGET superroc_gemma4_gpu)
    set(_g4_mtp_src ${PROJECT_SOURCE_DIR}/tests/models/gemma4/mtp_test.cpp)
    add_executable(gemma4_mtp_gpu_test ${_g4_mtp_src})
    set_source_files_properties(${_g4_mtp_src}
      PROPERTIES COMPILE_OPTIONS "-O2")
    target_link_libraries(gemma4_mtp_gpu_test PRIVATE superroc_gemma4_gpu
      superroc_gemma4_reference)
    add_test(NAME gemma4_mtp_gpu_test COMMAND gemma4_mtp_gpu_test)
    set_tests_properties(gemma4_mtp_gpu_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
    add_test(NAME gemma4_mtp_gpu_model_test COMMAND gemma4_mtp_gpu_test --model)
    set_tests_properties(gemma4_mtp_gpu_model_test PROPERTIES
      LABELS "gpu;hip;gemma4_model" SKIP_RETURN_CODE 77)
  endif()

  # gemma4_gpu_test is the only engine-level test (load, chunked prefill,
  # decode, Verify, snapshot/restore/rollback). These four compare the engine
  # with itself, bit for bit: verify rows with single steps, a restored and a
  # rolled back session, a prompt read in two passes, refused states. They skip
  # without GEMMA4_GGUF. The comparison with recorded references needs files
  # that are not in the tree: the gates run it by name.
  if(TARGET superroc_gemma4_gpu)
    set(_g4_text ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../docs/SERVER.md)
    add_test(NAME gemma4_gpu_test COMMAND gemma4_gpu_test
      "$GEMMA4_GGUF" --verify-check ${_g4_text})
    add_test(NAME gemma4_gpu_state_test COMMAND gemma4_gpu_test
      "$GEMMA4_GGUF" --state ${_g4_text})
    add_test(NAME gemma4_gpu_split_test COMMAND gemma4_gpu_test
      "$GEMMA4_GGUF" --split-check ${_g4_text} --cuts "700 1024 2049")
    add_test(NAME gemma4_gpu_refusal_test COMMAND gemma4_gpu_test
      "$GEMMA4_GGUF" --state-checks ${_g4_text})
    set_tests_properties(gemma4_gpu_test gemma4_gpu_state_test
      gemma4_gpu_split_test gemma4_gpu_refusal_test PROPERTIES
      LABELS "gpu;hip;gemma4_model" SKIP_RETURN_CODE 77)
    # Synthetic rows, no model file.
    add_test(NAME gemma4_gemv_check_test COMMAND gemma4_gpu_test --gemv-check)
    set_tests_properties(gemma4_gemv_check_test PROPERTIES
      LABELS "gpu;hip;gemma4_unit" SKIP_RETURN_CODE 77)
  endif()
endfunction()

# ---------------------------------------------------------------------------
# GPU operators of gemma4 (PHASE2-SPEC section 3). The attention lane owns
# hip/gemma4_attention.*, the MoE lane hip/gemma4_moe.*; the executor wiring
# (hip/gemma4_decode.*, gemma4_prefill.hip, gemma4_state.hpp) joins this
# library as it lands. Built by name until the executor links it.
# ---------------------------------------------------------------------------
if(ENGINE_ENABLE_HIP)
  add_library(superroc_gemma4_gpu STATIC EXCLUDE_FROM_ALL
    hip/gemma4_attention.hip
    hip/gemma4_moe.hip
    hip/gemma4_mtp.hip
    hip/gemma4_npu.cpp
    hip/gemma4_ops.hip
    hip/gemma4_router.hip
    hip/gemma4_engine.cpp)
  set_source_files_properties(hip/gemma4_attention.hip hip/gemma4_moe.hip
    hip/gemma4_mtp.hip hip/gemma4_ops.hip hip/gemma4_router.hip
    hip/gemma4_npu.cpp
    PROPERTIES LANGUAGE HIP)
  target_include_directories(superroc_gemma4_gpu PUBLIC ${PROJECT_SOURCE_DIR})
  set_target_properties(superroc_gemma4_gpu PROPERTIES HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_options(superroc_gemma4_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_gemma4_gpu PUBLIC superroc_gemma4
    superroc_core hip::host PRIVATE superroc_qwen38_flash_next
    superroc_npu_run superroc_npu_stage)

  # The engine against the CPU reference: load, per-block gate, teacher-forced
  # KL. Needs the artifact and a free GPU: built by name, label gemma4_model.
  add_executable(gemma4_gpu_test hip/gemma4_gpu_test.cpp)
  set_source_files_properties(hip/gemma4_gpu_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(gemma4_gpu_test PRIVATE superroc_gemma4_gpu
    superroc_npu_run superroc_npu_stage)

  # The prompt-pass sums recorder for the record comparison a correctness
  # gate runs. Needs the artifact and a free GPU: built by name, no test.
  add_executable(gemma4_sums EXCLUDE_FROM_ALL hip/gemma4_sums_tool.cpp)
  set_source_files_properties(hip/gemma4_sums_tool.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(gemma4_sums PRIVATE superroc_gemma4_gpu)
endif()
