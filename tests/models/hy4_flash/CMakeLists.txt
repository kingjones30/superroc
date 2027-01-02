# Hy4.1 Flash: configuration, binding and the Engram table on the CPU.
foreach(name IN ITEMS chat config_weights engram_table tokenizer words)
  add_executable(hy4_${name}_test ${name}_test.cpp)
  target_link_libraries(hy4_${name}_test PRIVATE superroc_hy4_flash superroc_core)
  add_test(NAME hy4.${name} COMMAND hy4_${name}_test)
  set_tests_properties(hy4.${name} PROPERTIES LABELS "hy4;cpu"
    SKIP_RETURN_CODE 77)
endforeach()

# Built by name: GGUF tensors dequantised to float32 for layer checks.
add_executable(hy4_dump_weights EXCLUDE_FROM_ALL dump_weights.cpp)
target_link_libraries(hy4_dump_weights PRIVATE superroc_core)

# Hy4.1 Flash kernel tests: each kernel against its formula on the host.
if (ENGINE_ENABLE_HIP)
  foreach(name IN ITEMS engram hc4 kpool mla band moe heads round_share)
    add_executable(hy4_${name}_test ${name}_test.cpp)
    target_link_libraries(hy4_${name}_test
      PRIVATE superroc_hy4_flash_kernels superroc_core hip::host)
    target_include_directories(hy4_${name}_test PRIVATE
      ${PROJECT_SOURCE_DIR}/tools/superroc-quant)
    add_test(NAME hy4.${name} COMMAND hy4_${name}_test)
    set_tests_properties(hy4.${name} PROPERTIES
      LABELS "hy4;gpu;hip;gfx1151" TIMEOUT 900 SKIP_RETURN_CODE 77)
  endforeach()

  add_executable(hy4_dfly_test dfly_test.cpp)
  target_link_libraries(hy4_dfly_test
    PRIVATE superroc_hy4_flash_kernels superroc_core superroc_hy4_flash
    hip::host)
  target_include_directories(hy4_dfly_test PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/superroc-quant)
  add_test(NAME hy4.dfly COMMAND hy4_dfly_test)
  set_tests_properties(hy4.dfly PROPERTIES
    LABELS "hy4;gpu;hip;gfx1151" TIMEOUT 900 SKIP_RETURN_CODE 77)

  # Built by name: the time of the attention forms at real sizes.
  add_executable(hy4_mla_time EXCLUDE_FROM_ALL mla_time.cpp)
  target_link_libraries(hy4_mla_time
    PRIVATE superroc_hy4_flash_kernels superroc_core hip::host)

  add_executable(hy4_heads_time EXCLUDE_FROM_ALL heads_time.cpp)
  target_link_libraries(hy4_heads_time
    PRIVATE superroc_hy4_flash_kernels superroc_core hip::host)

  add_executable(hy4_band_time EXCLUDE_FROM_ALL band_time.cpp)
  target_link_libraries(hy4_band_time
    PRIVATE superroc_hy4_flash_kernels superroc_core hip::host)
  target_include_directories(hy4_heads_time PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/superroc-quant)

  # Built by name: logits of whole windows for the gate against the reference.
  add_executable(hy4_probe EXCLUDE_FROM_ALL probe.cpp)
  target_link_libraries(hy4_probe PRIVATE superroc_hy4_flash hip::host)
  target_compile_definitions(hy4_probe PRIVATE ENGINE_ENABLE_HIP=1)

  # Built by name: one chat turn on the package, before the server knows it.
  add_executable(hy4_say EXCLUDE_FROM_ALL say.cpp)
  target_link_libraries(hy4_say PRIVATE superroc_hy4_flash superroc_core
    hip::host)
  target_compile_definitions(hy4_say PRIVATE ENGINE_ENABLE_HIP=1)
endif()
