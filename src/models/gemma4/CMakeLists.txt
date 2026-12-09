# Gemma 4 (gemma4) model package: config, weight binding, chat template, the
# reasoning-channel parser and the float32 CPU reference forward. GPU kernels and serving are not part of this package
# yet.
add_library(superroc_gemma4 STATIC
  config.cpp
  weights.cpp
  chat_template.cpp
  reasoning.cpp)

target_include_directories(superroc_gemma4 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_gemma4 PUBLIC superroc_core)

# The float32 CPU reference forward. It decodes every weight row on the fly
# and is only built by the validation targets; it keeps -O2 in every
# configuration, and its OpenMP loops split output rows only, so every dot
# product keeps one accumulation order.
add_library(superroc_gemma4_reference STATIC EXCLUDE_FROM_ALL
  reference.cpp)
target_link_libraries(superroc_gemma4_reference PUBLIC superroc_gemma4)
set_source_files_properties(reference.cpp PROPERTIES COMPILE_OPTIONS "-O2")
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
# type histogram. It needs the artifacts, so it is built by name and carries
# the gemma4_model label alone: the default suite does not run it.
function(superroc_gemma4_register_tests)
  # The root list file calls this, so the source is named by its full path.
  add_executable(gemma4_bind_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_bind_test.cpp)
  target_link_libraries(gemma4_bind_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_bind_test COMMAND gemma4_bind_test)
  set_tests_properties(gemma4_bind_test PROPERTIES
    LABELS "gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_tokenizer_test checks the kGemma4 tokenizer mode, the chat
  # template and the reasoning-channel parser, and compares both against the
  # reference renders and ids named on its command line.
  add_executable(gemma4_tokenizer_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_tokenizer_test.cpp)
  target_link_libraries(gemma4_tokenizer_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_tokenizer_test COMMAND gemma4_tokenizer_test)
  set_tests_properties(gemma4_tokenizer_test PROPERTIES
    LABELS "gemma4_model" SKIP_RETURN_CODE 77)

  # gemma4_reference_test runs the CPU reference forward over prompts whose
  # next-token logits were recorded from the reference engine on the same
  # file, and scores every row (KL, top-1) and the greedy continuation. It
  # needs the artifact and the records, so it carries the gemma4_model label
  # alone and skips without arguments.
  add_executable(gemma4_reference_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_reference_test.cpp)
  set_source_files_properties(
    ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gemma4_reference_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(gemma4_reference_test PRIVATE
    superroc_gemma4_reference)
  add_test(NAME gemma4_reference_test COMMAND gemma4_reference_test)
  set_tests_properties(gemma4_reference_test PROPERTIES
    LABELS "gemma4_model" SKIP_RETURN_CODE 77)
endfunction()
