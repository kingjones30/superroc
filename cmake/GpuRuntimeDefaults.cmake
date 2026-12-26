# Test and tool programs have a main of their own. Without this they would run
# with the GPU runtime's defaults, which the engine never uses, and could fail
# or pass for reasons no user meets (src/core/gpu_runtime_environment.hpp).
# Include it after the last target: it adds one object file, whose constructor
# applies the engine's values, to every program except the engine.
function(superroc_collect_programs dir out)
  set(found)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "EXECUTABLE" AND NOT target STREQUAL "superroc")
      list(APPEND found ${target})
    endif()
  endforeach()
  get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(subdir IN LISTS subdirs)
    superroc_collect_programs("${subdir}" nested)
    list(APPEND found ${nested})
  endforeach()
  set(${out} "${found}" PARENT_SCOPE)
endfunction()

if(ENGINE_ENABLE_HIP)
  add_library(gpu_runtime_defaults OBJECT
    ${PROJECT_SOURCE_DIR}/src/core/gpu_runtime_defaults_object.cpp)
  target_include_directories(gpu_runtime_defaults PRIVATE ${PROJECT_SOURCE_DIR})
  superroc_collect_programs("${PROJECT_SOURCE_DIR}" programs)
  foreach(program IN LISTS programs)
    target_sources(${program} PRIVATE $<TARGET_OBJECTS:gpu_runtime_defaults>)
  endforeach()
endif()
