if(ENGINE_ENABLE_HIP)
  add_executable(minicpmo_talker_test talker_test.cpp)
  target_link_libraries(minicpmo_talker_test PRIVATE superroc_minicpmo_speech)
endif()
add_executable(minicpmo_speech_cpu_test cpu_test.cpp
  ${PROJECT_SOURCE_DIR}/src/models/minicpmo/speech/stream.cpp)
add_test(NAME minicpmo_speech_cpu_test COMMAND minicpmo_speech_cpu_test)
set_tests_properties(minicpmo_speech_cpu_test PROPERTIES LABELS "cpu;models;minicpmo")

add_executable(minicpmo_sound_cpu_test sound_cpu_test.cpp)
add_test(NAME minicpmo_sound_cpu_test COMMAND minicpmo_sound_cpu_test)
set_tests_properties(minicpmo_sound_cpu_test PROPERTIES LABELS "cpu;models;minicpmo")
add_executable(minicpmo_sound_test sound_test.cpp)
target_link_libraries(minicpmo_sound_test PRIVATE superroc_minicpmo_speech)
