add_executable(minicpmo_prompt_test prompt_test.cpp)
target_link_libraries(minicpmo_prompt_test PRIVATE superroc_core)

add_executable(minicpmo_request_test request_test.cpp)
target_link_libraries(minicpmo_request_test PRIVATE superroc_http)

foreach(fixture IN ITEMS prompt.jsonl canvas.txt)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${fixture}"
    COMMAND "${Python3_EXECUTABLE}" -c
      "import gzip,sys,pathlib; pathlib.Path(sys.argv[2]).write_bytes(gzip.open(sys.argv[1]).read())"
      "${CMAKE_CURRENT_SOURCE_DIR}/${fixture}.gz" "${CMAKE_CURRENT_BINARY_DIR}/${fixture}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${fixture}.gz" VERBATIM)
endforeach()
add_custom_target(minicpmo_chat_data DEPENDS prompt.jsonl canvas.txt)
add_dependencies(minicpmo_prompt_test minicpmo_chat_data)
add_test(NAME minicpmo_prompt_test COMMAND minicpmo_prompt_test prompt.jsonl)
add_test(NAME minicpmo_request_test COMMAND minicpmo_request_test)
add_test(NAME minicpmo_chat_canvas_test COMMAND minicpmo_canvas_test canvas.txt)
set_tests_properties(minicpmo_prompt_test minicpmo_request_test minicpmo_chat_canvas_test
                     PROPERTIES LABELS "cpu;models;minicpmo")
add_custom_target(minicpmo_chat_checks
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/checks.py"
          "$<TARGET_FILE:minicpmo_request_test>"
          "$<TARGET_FILE:minicpmo_prompt_test>"
          "$<TARGET_FILE:minicpmo_canvas_test>"
  DEPENDS minicpmo_request_test minicpmo_prompt_test minicpmo_canvas_test
  VERBATIM)
