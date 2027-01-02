add_executable(minicpmo_slices_test slices_test.cpp)
target_link_libraries(minicpmo_slices_test PRIVATE superroc_core)
add_test(NAME minicpmo_slices_test COMMAND minicpmo_slices_test)
set_tests_properties(minicpmo_slices_test PROPERTIES LABELS "cpu;models;minicpmo")

add_executable(minicpmo_canvas_test canvas_test.cpp)
target_link_libraries(minicpmo_canvas_test PRIVATE superroc_core)
add_test(NAME minicpmo_canvas_test COMMAND minicpmo_canvas_test)
set_tests_properties(minicpmo_canvas_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;models;minicpmo")

if (ENGINE_ENABLE_HIP)
  add_executable(minicpmo_vision_test vision_test.cpp)
  target_link_libraries(minicpmo_vision_test PRIVATE superroc_core hip::host)
  add_test(NAME minicpmo_vision_test COMMAND minicpmo_vision_test)
  set_tests_properties(minicpmo_vision_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "hip;models;minicpmo")
endif()

# Run CPU checks through a target even on a build host without the sidecar.
add_custom_target(minicpmo_vision_cpu_checks
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --no-tests=error
          -R "^minicpmo_(slices|canvas)_test$"
  DEPENDS minicpmo_slices_test minicpmo_canvas_test
  VERBATIM)
