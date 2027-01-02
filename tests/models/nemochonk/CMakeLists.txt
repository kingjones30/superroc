# NemoChonk tests. CPU tests that read the model file are registered only
# where the file exists; GPU kernel tests compare each kernel
# against the CONTRACT formula computed on the host.
set(SUPERROC_NEMOCHONK_MODEL
  "$ENV{HOME}/models/nemochonk-95b-8b1fcd46/gguf/NemoChonk-Nano-95B-A7B-Q8_0-MXFP4.gguf"
  CACHE FILEPATH "The nemochonk GGUF the model tests read")

add_executable(nemochonk_mxfp4_dequant_test mxfp4_dequant_test.cpp)
target_link_libraries(nemochonk_mxfp4_dequant_test PRIVATE superroc_core)
add_test(NAME nemochonk_mxfp4_dequant_test COMMAND nemochonk_mxfp4_dequant_test)
set_tests_properties(nemochonk_mxfp4_dequant_test PROPERTIES LABELS "cpu")

# CPU bind of a tiny synthetic file with the stock type mix (MXFP4 experts,
# Q8_0 dense, F32 norms) and no nextn key: parses with zero prediction
# blocks and binds every tensor once.
add_executable(nemochonk_stock_bind_test stock_bind_test.cpp)
target_link_libraries(nemochonk_stock_bind_test PRIVATE superroc_nemochonk)
add_test(NAME nemochonk_stock_bind_test COMMAND nemochonk_stock_bind_test)
set_tests_properties(nemochonk_stock_bind_test PROPERTIES LABELS "nemochonk;cpu")

# How many tokens to draft in a round, 0 included.
add_executable(nemochonk_draft_depth_test draft_depth_test.cpp)
target_link_libraries(nemochonk_draft_depth_test PRIVATE superroc_core)
add_test(NAME nemochonk_draft_depth_test COMMAND nemochonk_draft_depth_test)
set_tests_properties(nemochonk_draft_depth_test PROPERTIES
  LABELS "nemochonk;cpu")

# The names a reply may write where it opens a tool call.
add_executable(nemochonk_call_names_test call_names_test.cpp)
target_link_libraries(nemochonk_call_names_test PRIVATE superroc_core)
add_test(NAME nemochonk_call_names_test COMMAND nemochonk_call_names_test)
set_tests_properties(nemochonk_call_names_test PROPERTIES
  LABELS "nemochonk;cpu")

# Which replies a row of the shortlist head serves.
add_executable(nemochonk_shortlist_test shortlist_test.cpp)
target_link_libraries(nemochonk_shortlist_test PRIVATE superroc_core)
add_test(NAME nemochonk_shortlist_test COMMAND nemochonk_shortlist_test)
set_tests_properties(nemochonk_shortlist_test PROPERTIES
  LABELS "nemochonk;cpu")

# Picture sizes, colours, resize, prompt layout and cache identity.
add_executable(nemochonk_vision_prompt_test vision_prompt_test.cpp)
target_link_libraries(nemochonk_vision_prompt_test PRIVATE superroc_nemochonk)
add_test(NAME nemochonk_vision_prompt_test COMMAND nemochonk_vision_prompt_test)
set_tests_properties(nemochonk_vision_prompt_test PROPERTIES
  LABELS "nemochonk;cpu;vision")

# Bytes of a saved conversation against sizes a server logged.
add_executable(nemochonk_snapshot_size_test snapshot_size_test.cpp)
target_link_libraries(nemochonk_snapshot_size_test PRIVATE superroc_nemochonk)
add_test(NAME nemochonk_snapshot_size_test COMMAND nemochonk_snapshot_size_test)
set_tests_properties(nemochonk_snapshot_size_test PROPERTIES
  LABELS "nemochonk;cpu;cache")

# A build host can compile this test for a separate host with weights.
add_executable(nemochonk_chat_test chat_test.cpp)
target_link_libraries(nemochonk_chat_test PRIVATE superroc_nemochonk superroc_core)
if (NOT EXISTS "${SUPERROC_NEMOCHONK_MODEL}")
  set_target_properties(nemochonk_chat_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

# The marks of the template read as marks in a raw prompt. The tokenizer is a
# small one of its own, so the test needs no model file.
add_executable(nemochonk_marks_test marks_test.cpp)
target_link_libraries(nemochonk_marks_test PRIVATE superroc_nemochonk superroc_core)
add_test(NAME nemochonk_marks_test
  COMMAND nemochonk_marks_test "${CMAKE_CURRENT_SOURCE_DIR}/chat_golden.json")
set_tests_properties(nemochonk_marks_test PROPERTIES LABELS "nemochonk;cpu")

# The model-file tests register only where the model file exists.
if (EXISTS "${SUPERROC_NEMOCHONK_MODEL}")
  add_executable(nemochonk_tokenizer_test tokenizer_test.cpp)
  target_link_libraries(nemochonk_tokenizer_test PRIVATE superroc_core)
  add_test(NAME nemochonk_tokenizer_test
    COMMAND nemochonk_tokenizer_test "${SUPERROC_NEMOCHONK_MODEL}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tokenizer_golden.json")
  set_tests_properties(nemochonk_tokenizer_test PROPERTIES
    LABELS "cpu" SKIP_RETURN_CODE 77)

  add_executable(nemochonk_config_weights_test config_weights_test.cpp)
  target_link_libraries(nemochonk_config_weights_test PRIVATE superroc_nemochonk)
  add_test(NAME nemochonk_config_weights_test
    COMMAND nemochonk_config_weights_test "${SUPERROC_NEMOCHONK_MODEL}")
  set_tests_properties(nemochonk_config_weights_test PROPERTIES
    LABELS "cpu" SKIP_RETURN_CODE 77)

  add_test(NAME nemochonk_chat_test
    COMMAND nemochonk_chat_test "${SUPERROC_NEMOCHONK_MODEL}"
            "${CMAKE_CURRENT_SOURCE_DIR}/chat_golden.json")
  set_tests_properties(nemochonk_chat_test PROPERTIES
    LABELS "cpu" SKIP_RETURN_CODE 77)
endif()

if (ENGINE_ENABLE_HIP)
  # Host-side canary for the session's half-precision staging row: no device
  # call, no model load.
  add_executable(nemochonk_engine_scratch_test engine_scratch_test.cpp)
  target_link_libraries(nemochonk_engine_scratch_test
    PRIVATE superroc_nemochonk_kernels hip::host)
  add_test(NAME nemochonk.engine_scratch
    COMMAND nemochonk_engine_scratch_test)
  set_tests_properties(nemochonk.engine_scratch PROPERTIES
    LABELS "nemochonk;cpu")

  # Check passes of two to four rows against plain steps, bit for bit.
  add_executable(nemochonk_verify_exact_test verify_exact_test.cpp)
  target_link_libraries(nemochonk_verify_exact_test
    PRIVATE superroc_nemochonk_kernels hip::host)

  # The session image round trip needs the model file and the device.
  if (EXISTS "${SUPERROC_NEMOCHONK_MODEL}")
    add_executable(nemochonk_session_roundtrip_test session_roundtrip_test.cpp)
    target_link_libraries(nemochonk_session_roundtrip_test
      PRIVATE superroc_nemochonk_kernels hip::host)
    add_test(NAME nemochonk.session_roundtrip
      COMMAND nemochonk_session_roundtrip_test "${SUPERROC_NEMOCHONK_MODEL}")
    set_tests_properties(nemochonk.session_roundtrip PROPERTIES
      LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 1200 SKIP_RETURN_CODE 77)

    add_test(NAME nemochonk.verify_exact
      COMMAND nemochonk_verify_exact_test "${SUPERROC_NEMOCHONK_MODEL}")
    set_tests_properties(nemochonk.verify_exact PROPERTIES
      LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 1200 SKIP_RETURN_CODE 77)
  endif()

  # The image tower against 32-bit rows computed from its definition.
  set(SUPERROC_NEMOCHONK_PROJECTOR
    "$ENV{HOME}/models/nemochonk-95b-8b1fcd46/gguf/mmproj-NemoChonk-Nano-95B-A7B-F16.gguf"
    CACHE FILEPATH "The nemochonk projector GGUF the image tests read")
  set(SUPERROC_NEMOCHONK_VISION_REFERENCE
    "$ENV{HOME}/models/nemochonk-95b-8b1fcd46/vision-reference"
    CACHE PATH "Pictures with reference pixels and rows (vision_rows_test.cpp)")
  add_executable(nemochonk_vision_rows_test vision_rows_test.cpp)
  target_link_libraries(nemochonk_vision_rows_test
    PRIVATE superroc_nemochonk_vision hip::host)
  add_test(NAME nemochonk.vision_rows
    COMMAND nemochonk_vision_rows_test "${SUPERROC_NEMOCHONK_PROJECTOR}"
            "${SUPERROC_NEMOCHONK_VISION_REFERENCE}")
  set_tests_properties(nemochonk.vision_rows PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151;vision;external-model"
    TIMEOUT 600 SKIP_RETURN_CODE 77)

  # The tower in slices: several prompts at once, a picture that fails.
  add_executable(nemochonk_vision_input_test vision_input_test.cpp)
  target_link_libraries(nemochonk_vision_input_test
    PRIVATE superroc_nemochonk_vision hip::host)
  add_test(NAME nemochonk.vision_input
    COMMAND nemochonk_vision_input_test "${SUPERROC_NEMOCHONK_PROJECTOR}")
  set_tests_properties(nemochonk.vision_input PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151;vision;external-model"
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  add_executable(nemochonk_vision_attention_test vision_attention_test.hip)
  set_source_files_properties(vision_attention_test.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(nemochonk_vision_attention_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
  target_link_libraries(nemochonk_vision_attention_test
    PRIVATE superroc_nemochonk_vision hip::host)
  add_test(NAME nemochonk.vision_attention COMMAND nemochonk_vision_attention_test)
  set_tests_properties(nemochonk.vision_attention PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151;vision;attention"
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  add_executable(nemochonk_vision_products_test vision_products_test.hip)
  set_source_files_properties(vision_products_test.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(nemochonk_vision_products_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
  target_compile_options(nemochonk_vision_products_test PRIVATE -O3)
  target_link_libraries(nemochonk_vision_products_test
    PRIVATE superroc_nemochonk_vision hip::host)
  add_test(NAME nemochonk.vision_products COMMAND nemochonk_vision_products_test)
  set_tests_properties(nemochonk.vision_products PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151;vision;products"
    TIMEOUT 300 SKIP_RETURN_CODE 77)

  foreach(name IN ITEMS gdp decode hc dsa moe moe_prefill dsa_prefill gemv)
    add_executable(nemochonk_${name}_kernels_test ${name}_kernels_test.cpp)
    target_link_libraries(nemochonk_${name}_kernels_test
      PRIVATE superroc_nemochonk_kernels hip::host)
    add_test(NAME nemochonk.${name}_kernels
      COMMAND nemochonk_${name}_kernels_test)
    set_tests_properties(nemochonk.${name}_kernels PROPERTIES
      LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 900 SKIP_RETURN_CODE 77)
    # Timing tools, run from a GPU ticket, not by ctest.
    add_executable(nemochonk_${name}_bench ${name}_bench.cpp)
    target_link_libraries(nemochonk_${name}_bench
      PRIVATE superroc_nemochonk_kernels hip::host)
  endforeach()
  # The 5.25-bit dense matrices: the new GEMV kernels against a host
  # reference in double, the Q8_0 kernels fed with the same weights, the
  # group launches and the dense FP5 GEMM of the prompt path.
  add_executable(nemochonk_fp5_kernels_test fp5_kernels_test.cpp)
  target_link_libraries(nemochonk_fp5_kernels_test
    PRIVATE superroc_nemochonk_kernels hip::host)
  add_test(NAME nemochonk.fp5_kernels
    COMMAND nemochonk_fp5_kernels_test)
  set_tests_properties(nemochonk.fp5_kernels PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 900 SKIP_RETURN_CODE 77)
  # The unpacked dense panels at row counts that are no multiple of a tile.
  add_executable(nemochonk_dense_panel_kernels_test dense_panel_kernels_test.cpp)
  target_link_libraries(nemochonk_dense_panel_kernels_test
    PRIVATE superroc_nemochonk_kernels hip::host)
  add_test(NAME nemochonk.dense_panel_kernels
    COMMAND nemochonk_dense_panel_kernels_test)
  set_tests_properties(nemochonk.dense_panel_kernels PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 300 SKIP_RETURN_CODE 77)
  # The moe_prefill kernels test and the real-routing bench build reference
  # kernels of their own (moe_prefill_decode_ref.hpp), so they compile as
  # HIP sources.
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/moe_prefill_kernels_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/moe_prefill_real_bench.cpp
    PROPERTIES LANGUAGE HIP)
  # Stock helper: random MXFP4/NVFP4/Q5_K/Q8_0 weights over rows
  # 1/5/64/700 against the host decoders. GPU label; compiled but not run
  # here.
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/stock_experts_gpu_test.hip
    PROPERTIES LANGUAGE HIP)
  add_executable(nemochonk_stock_experts_test stock_experts_gpu_test.hip)
  target_link_libraries(nemochonk_stock_experts_test
    PRIVATE superroc_core hip::host)
  add_test(NAME nemochonk.stock_experts
    COMMAND nemochonk_stock_experts_test)
  set_tests_properties(nemochonk.stock_experts PROPERTIES
    LABELS "nemochonk;gpu;hip;gfx1151")
  add_executable(nemochonk_moe_prefill_stage_bench moe_prefill_stage_bench.cpp)
  target_link_libraries(nemochonk_moe_prefill_stage_bench
    PRIVATE superroc_nemochonk_kernels hip::host)
  # Real-routing bench (SPEC step 8a): real router weights + bias and real
  # expert weights of layers 3/20/36 from the model file; run from a GPU
  # ticket with the model path as argv[1], not by ctest.
  add_executable(nemochonk_moe_prefill_real_bench moe_prefill_real_bench.cpp)
  target_link_libraries(nemochonk_moe_prefill_real_bench
    PRIVATE superroc_nemochonk_kernels hip::host)
endif()
