# The engine's comparison with its CPU reference is raon1_engine_reference_test
# in tests/models/qwen27b; it reads a prompt one token at a time.
if (ENGINE_ENABLE_HIP)
  # The prompt pass of the server at a plain start and with `--recipe tuned`,
  # which the published file is served with. The switches are read once, so
  # each has a process of its own.
  add_executable(raon1_prompt_pass_test raon1_prompt_pass_test.cpp)
  target_link_libraries(raon1_prompt_pass_test PRIVATE superroc_raon1_gpu
    superroc_ling3_reference superroc_recipe)
  add_test(NAME raon1_prompt_pass_test COMMAND raon1_prompt_pass_test)
  add_test(NAME raon1_prompt_pass_tuned_test
    COMMAND raon1_prompt_pass_test --recipe tuned)
  set_tests_properties(raon1_prompt_pass_test raon1_prompt_pass_tuned_test
    PROPERTIES LABELS "gpu;hip;models;raon1;external-model"
    SKIP_RETURN_CODE 77)
endif()
