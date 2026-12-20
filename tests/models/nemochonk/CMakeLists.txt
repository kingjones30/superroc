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

  add_executable(nemochonk_chat_test chat_test.cpp)
  target_link_libraries(nemochonk_chat_test PRIVATE superroc_nemochonk superroc_core)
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

  # The session image round trip needs the model file and the device.
  if (EXISTS "${SUPERROC_NEMOCHONK_MODEL}")
    add_executable(nemochonk_session_roundtrip_test session_roundtrip_test.cpp)
    target_link_libraries(nemochonk_session_roundtrip_test
      PRIVATE superroc_nemochonk_kernels hip::host)
    add_test(NAME nemochonk.session_roundtrip
      COMMAND nemochonk_session_roundtrip_test "${SUPERROC_NEMOCHONK_MODEL}")
    set_tests_properties(nemochonk.session_roundtrip PROPERTIES
      LABELS "nemochonk;gpu;hip;gfx1151" TIMEOUT 1200 SKIP_RETURN_CODE 77)
  endif()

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
  # The moe_prefill kernels test and the real-routing bench build reference
  # kernels of their own (moe_prefill_decode_ref.hpp), so they compile as
  # HIP sources.
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/moe_prefill_kernels_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/moe_prefill_real_bench.cpp
    PROPERTIES LANGUAGE HIP)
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
