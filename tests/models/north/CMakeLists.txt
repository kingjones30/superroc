function(add_north_cpu_test target source)
  add_executable(${target} ${PROJECT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE superroc_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "cpu;models;north")
endfunction()

add_north_cpu_test(north_config_test
  tests/models/north/north_config_test.cpp)

add_north_cpu_test(north_prefill_plan_test
  tests/models/north/north_prefill_plan_test.cpp)

add_north_cpu_test(north_tokenizer_test
  tests/models/north/north_tokenizer_test.cpp)
