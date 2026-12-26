add_library(superroc_cache_fake STATIC fake_adapter.cpp)
if (ENGINE_ENABLE_HIP)
  add_executable(cache_backing_test backing_test.cpp)
  target_link_libraries(cache_backing_test PRIVATE superroc_cache_hip superroc_cache_fake)
  target_compile_options(cache_backing_test PRIVATE -UNDEBUG)
  target_link_options(cache_backing_test PRIVATE
    -Wl,--wrap=madvise
    -Wl,--wrap=hipHostMalloc -Wl,--wrap=hipMalloc
    -Wl,--wrap=hipHostRegister -Wl,--wrap=hipMallocManaged
    -Wl,--wrap=hipStreamCreateWithFlags -Wl,--wrap=hipEventCreateWithFlags
    -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipEventRecord
    -Wl,--wrap=hipEventQuery -Wl,--wrap=hipEventSynchronize
    -Wl,--wrap=hipStreamSynchronize)
  add_test(NAME cache_backing_test COMMAND cache_backing_test)
  add_test(NAME cache_backing_restricted_test
    COMMAND cache_backing_test --deny-long-term-pins)
  # The page layout and the long-term pins belong to registered host pages;
  # the default, memory of the GPU driver, runs as a test of its own.
  add_test(NAME cache_backing_driver_test COMMAND cache_backing_test)
  set_tests_properties(cache_backing_test cache_backing_restricted_test
    PROPERTIES ENVIRONMENT "SUPERROC_BACKING_GTT=0;GPU_MAX_HW_QUEUES=8")
  # One of its streams stands still on purpose, so the others need hardware
  # queues of their own.
  set_tests_properties(cache_backing_driver_test
    PROPERTIES ENVIRONMENT "GPU_MAX_HW_QUEUES=8")
  set_tests_properties(cache_backing_test cache_backing_restricted_test
    cache_backing_driver_test PROPERTIES
    LABELS "hip;gpu;gfx1151;cache" TIMEOUT 60)
endif()
target_link_libraries(superroc_cache_fake PUBLIC superroc_cache)
# Soft locked-memory limit raised for the GPU queues' save areas (CPU only).
add_executable(cache_memlock_test memlock_test.cpp)
target_link_libraries(cache_memlock_test PRIVATE superroc_diagnostics)
add_test(NAME cache_memlock_test COMMAND cache_memlock_test)
set_tests_properties(cache_memlock_test PROPERTIES LABELS "cpu;cache")

add_executable(cache_adapter_test adapter_test.cpp)
target_link_libraries(cache_adapter_test PRIVATE superroc_cache_fake)
add_test(NAME cache_adapter_test COMMAND cache_adapter_test)
set_tests_properties(cache_adapter_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_adapter_lifecycle_test lifecycle_test.cpp)
target_link_libraries(cache_adapter_lifecycle_test PRIVATE superroc_cache_fake)
add_test(NAME cache_adapter_lifecycle_test COMMAND cache_adapter_lifecycle_test)
set_tests_properties(cache_adapter_lifecycle_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_ledger_test ledger_test.cpp)
target_link_libraries(cache_ledger_test PRIVATE superroc_cache Threads::Threads)
add_test(NAME cache_ledger_test COMMAND cache_ledger_test)
set_tests_properties(cache_ledger_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cache-links-$<CONFIG>.txt CONTENT
  "$<TARGET_GENEX_EVAL:superroc_cache,$<TARGET_PROPERTY:superroc_cache,LINK_LIBRARIES>>\n$<TARGET_GENEX_EVAL:superroc_cache,$<TARGET_PROPERTY:superroc_cache,INTERFACE_LINK_LIBRARIES>>\n")

add_test(NAME cache_boundary_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/boundary_test.py
    ${PROJECT_SOURCE_DIR}/src/cache
    ${CMAKE_CURRENT_BINARY_DIR}/cache-links-$<CONFIG>.txt)
set_tests_properties(cache_boundary_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_checkpoint_test checkpoint_test.cpp)
target_link_libraries(cache_checkpoint_test PRIVATE superroc_cache_fake)
add_test(NAME cache_checkpoint_test COMMAND cache_checkpoint_test)
set_tests_properties(cache_checkpoint_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_prefix_index_test prefix_index_test.cpp)
target_link_libraries(cache_prefix_index_test PRIVATE superroc_cache)
add_test(NAME cache_prefix_index_test COMMAND cache_prefix_index_test)
set_tests_properties(cache_prefix_index_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_slot_test slot_test.cpp)
target_link_libraries(cache_slot_test PRIVATE superroc_cache_fake)
add_test(NAME cache_slot_test COMMAND cache_slot_test)
set_tests_properties(cache_slot_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (SUPERROC_BUILD_TOOLS)
  add_executable(cache_slot_bench slot_bench.cpp)
  target_link_libraries(cache_slot_bench PRIVATE superroc_cache_fake)
endif()

add_executable(cache_retention_test retention_test.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_disk_store.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp)
target_link_libraries(cache_retention_test PRIVATE superroc_cache_fake superroc_core
  superroc_logging)
add_test(NAME cache_retention_test COMMAND cache_retention_test)
set_tests_properties(cache_retention_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (SUPERROC_BUILD_TOOLS)
  add_executable(cache_retention_replay retention_replay.cpp)
  target_link_libraries(cache_retention_replay PRIVATE superroc_cache_fake)
endif()

if (SUPERROC_BUILD_TOOLS)
  add_executable(cache_retention_bench retention_bench.cpp)
  target_link_libraries(cache_retention_bench PRIVATE superroc_cache_fake)
endif()

add_executable(cache_idle_spill_test idle_spill_test.cpp)
target_link_libraries(cache_idle_spill_test PRIVATE superroc_cache_fake)
add_test(NAME cache_idle_spill_test COMMAND cache_idle_spill_test)
set_tests_properties(cache_idle_spill_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_disk_test disk_test.cpp)
target_link_libraries(cache_disk_test PRIVATE superroc_cache)
target_link_options(cache_disk_test PRIVATE -Wl,--wrap=read -Wl,--wrap=pread)
add_test(NAME cache_disk_test COMMAND cache_disk_test)
set_tests_properties(cache_disk_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_streaming_test streaming_test.cpp)
target_link_libraries(cache_streaming_test PRIVATE superroc_cache_fake)
add_test(NAME cache_streaming_test COMMAND cache_streaming_test)
set_tests_properties(cache_streaming_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

add_executable(cache_tiered_test tiered_test.cpp)
target_link_libraries(cache_tiered_test PRIVATE superroc_cache_fake)
add_test(NAME cache_tiered_test COMMAND cache_tiered_test)
set_tests_properties(cache_tiered_test PROPERTIES LABELS "cpu;cache" TIMEOUT 30)

if (SUPERROC_BUILD_TOOLS)
  add_executable(cache_disk_bench disk_bench.cpp)
  target_link_libraries(cache_disk_bench PRIVATE superroc_cache)
  target_compile_options(cache_disk_bench PRIVATE -UNDEBUG)
endif()

add_executable(cache_disk_publication_test disk_publication_test.cpp)
target_link_libraries(cache_disk_publication_test PRIVATE superroc_cache)
target_link_options(cache_disk_publication_test PRIVATE
  -Wl,--wrap=fsync -Wl,--wrap=write -Wl,--wrap=unlinkat)
add_test(NAME cache_disk_publication_test COMMAND cache_disk_publication_test)
set_tests_properties(cache_disk_publication_test PROPERTIES LABELS "cpu;cache" TIMEOUT 60)
if (SUPERROC_BUILD_TOOLS)
  add_executable(cache_disk_publication_bench disk_publication_bench.cpp)
  target_link_libraries(cache_disk_publication_bench PRIVATE superroc_cache)
  target_compile_options(cache_disk_publication_bench PRIVATE -UNDEBUG)
endif()
