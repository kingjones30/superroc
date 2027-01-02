add_library(superroc_minicpmo_mel STATIC mel.cpp)
target_include_directories(superroc_minicpmo_mel PUBLIC "${PROJECT_SOURCE_DIR}")
if(ENGINE_ENABLE_HIP)
  add_library(superroc_minicpmo_audio STATIC encoder.hip)
  set_target_properties(superroc_minicpmo_audio PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(superroc_minicpmo_audio PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(superroc_minicpmo_audio PUBLIC superroc_minicpmo_mel
    superroc_core superroc_qwen38_flash_next superroc_qwen3_tts
    hip::host roc::hipblas)
endif()

add_subdirectory("${PROJECT_SOURCE_DIR}/tests/models/minicpmo/audio"
                 "${PROJECT_BINARY_DIR}/tests/models/minicpmo/audio")
