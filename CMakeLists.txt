cmake_minimum_required(VERSION 3.21)
project(superroc LANGUAGES C CXX)
if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  message(FATAL_ERROR "SuperROC requires Linux x86-64")
endif()
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
option(BUILD_TESTING "Build correctness tests" OFF)
option(SUPERROC_BUILD_TOOLS "Build development benchmarks and tuning tools" OFF)
option(SUPERROC_RELOCATABLE "Release package build: the binary carries no source-tree paths" OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(SUPERROC_RELEASE_VERSION "development" CACHE STRING "Super Roc release version")
set(SUPERROC_REVISION "unknown" CACHE STRING "Super Roc source revision (unknown = read from git at configure time)")
# Super Roc: an unset revision is the git commit of the source tree at configure time (12 hex digits, "-dirty" when tracked
# files differ from it), so `superroc --version` names the build. An explicit -DSUPERROC_REVISION=<text> is used as given.
if (SUPERROC_REVISION STREQUAL "unknown")
  find_package(Git QUIET)
  if (GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_SOURCE_DIR}" rev-parse --short=12 HEAD
      OUTPUT_VARIABLE SUPERROC_GIT_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE SUPERROC_GIT_RC ERROR_QUIET)
    if (SUPERROC_GIT_RC EQUAL 0 AND NOT SUPERROC_GIT_HEAD STREQUAL "")
      execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_SOURCE_DIR}" diff --quiet HEAD --
        RESULT_VARIABLE SUPERROC_GIT_DIRTY ERROR_QUIET)
      if (NOT SUPERROC_GIT_DIRTY EQUAL 0)
        string(APPEND SUPERROC_GIT_HEAD "-dirty")
      endif()
      set(SUPERROC_REVISION "${SUPERROC_GIT_HEAD}")
    endif()
  endif()
endif()
message(STATUS "superroc: revision ${SUPERROC_REVISION}")
include_directories(${CMAKE_SOURCE_DIR})

# Reuse the compiler cache whenever it is installed, as the CPU check
# derivations do. HIP kernels stay uncached: hipcc drive files and bitcode
# paths need their own hit-rate measurement before they join the cache.
find_program(SUPERROC_CCACHE_PROGRAM NAMES ccache)
if (SUPERROC_CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${SUPERROC_CCACHE_PROGRAM}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${SUPERROC_CCACHE_PROGRAM}")
  message(STATUS "superroc: compiling C and CXX through ${SUPERROC_CCACHE_PROGRAM}")
else()
  message(STATUS "superroc: ccache not found, compiling without a launcher")
endif()
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Threads REQUIRED)
find_package(CURL REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(SUPERROC_FFMPEG_EXECUTABLE "ffmpeg" CACHE STRING
  "FFmpeg executable used for generated media")
set(SUPERROC_FFPROBE_EXECUTABLE "ffprobe" CACHE STRING
  "FFprobe executable used to validate generated media")

option(ENGINE_ENABLE_HIP "Build the AMD HIP backend" ON)
include(cmake/AmdTarget.cmake)
# Standard ROCm installations; custom prefixes use CMAKE_PREFIX_PATH.
if (EXISTS /opt/rocm)
  list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
endif()

if (ENGINE_ENABLE_HIP)
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  find_package(rocblas REQUIRED)
  find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
  find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
  find_path(ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp REQUIRED)
  message(STATUS "superroc: HIP target ${CMAKE_HIP_ARCHITECTURES}")
endif()

add_subdirectory(src/npu)

if (ENGINE_ENABLE_HIP)
  add_subdirectory(src/models/deepseek_v4_flash)
endif()

# Qwen3.8-Flash-Next — model-private CPU reference plus ROCm runtime.
add_subdirectory(src/models/qwen38_flash_next)

# NemoChonk model package (config, CPU reference, ROCm kernels).
add_subdirectory(src/models/nemochonk)
add_subdirectory(src/models/hy4_flash)

# Ling-3.0-Flash (bailingmoe3) — model-private scalar CPU oracle.
add_subdirectory(src/models/ling3)

# Raon-1 mini (raon1) — model-private scalar CPU oracle and ROCm engine.
add_subdirectory(src/models/raon1)

# Gemma 4 (gemma4) — config and weight binding.
add_subdirectory(src/models/gemma4)

# Qwen3-TTS — CPU reference + HIP kernels (CustomVoice 12Hz).
add_subdirectory(src/models/qwen3_tts)

# Qwen3-ASR — model-private 1.7B speech recognition runtime.
add_subdirectory(src/models/qwen3_asr)

# Compiler warnings and sanitizers
option(SUPERROC_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(SUPERROC_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if (SUPERROC_ENABLE_WARNINGS)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()
endif()

if (SUPERROC_ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_subdirectory(src/cache)

if (ENGINE_ENABLE_HIP)
  add_library(superroc_hip_host STATIC src/core/hip/host_allocations.cpp)
  target_link_libraries(superroc_hip_host PUBLIC hip::host)
  target_include_directories(superroc_hip_host PUBLIC ${PROJECT_SOURCE_DIR})
  add_library(superroc_direct_queue STATIC src/core/hip/detail/direct_queue.hip
    src/core/hip/detail/fat_binary.cpp)
  target_link_libraries(superroc_direct_queue PUBLIC hip::host PRIVATE ${CMAKE_DL_LIBS})
  target_include_directories(superroc_direct_queue PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(superroc_direct_queue PUBLIC ENGINE_ENABLE_HIP=1)
  add_library(superroc_direct_program STATIC src/core/hip/direct_program.hip)
  target_link_libraries(superroc_direct_program PUBLIC hip::host superroc_direct_queue PRIVATE ${CMAKE_DL_LIBS})
  target_include_directories(superroc_direct_program PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(superroc_direct_program PUBLIC ENGINE_ENABLE_HIP=1)
  add_library(superroc_direct_step STATIC src/core/hip/direct_step.hip)
  target_link_libraries(superroc_direct_step PUBLIC hip::host superroc_direct_queue PRIVATE ${CMAKE_DL_LIBS})
  target_include_directories(superroc_direct_step PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(superroc_direct_step PUBLIC ENGINE_ENABLE_HIP=1)
  # The two-stage output head every family can use: the common stages here,
  # each family's rows beside its own kernels (split_head_rows.hpp).
  add_library(superroc_split_head STATIC src/core/hip/split_head.hip
    src/core/hip/split_head.cpp)
  target_link_libraries(superroc_split_head PUBLIC hip::host superroc_core)
  target_include_directories(superroc_split_head PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(superroc_split_head PUBLIC ENGINE_ENABLE_HIP=1)
  add_library(superroc_cache_hip STATIC
    src/core/hip/committed_backing.cpp
    src/core/hip/staging.cpp
    src/core/hip/transfer_pool.cpp)
  target_link_libraries(superroc_cache_hip PUBLIC superroc_cache superroc_hip_host hip::host)
  if (BUILD_TESTING)
    target_compile_options(superroc_cache_hip PRIVATE -UNDEBUG)
  endif()
  if (SUPERROC_BUILD_TOOLS)
    add_executable(cache_idle_spill_bench tests/cache/idle_spill_bench.cpp)
    target_link_libraries(cache_idle_spill_bench PRIVATE superroc_cache_hip)
    add_executable(cache_backing_bench tests/cache/backing_bench.cpp)
    target_link_libraries(cache_backing_bench PRIVATE superroc_cache_hip)
    add_executable(cache_streaming_bench tests/cache/streaming_bench.cpp)
    target_link_libraries(cache_streaming_bench PRIVATE superroc_cache_hip)
  endif()
endif()

add_library(superroc_diagnostics STATIC
  src/core/diagnostics/gpu_queues.cpp
  src/core/diagnostics/linux_sysfs.cpp
  src/core/diagnostics/system_inventory.cpp
  src/core/diagnostics/compatibility.cpp
  src/core/diagnostics/fingerprint.cpp
  src/core/diagnostics/artifact_validator.cpp
  src/core/diagnostics/allocation_benchmark.cpp
  src/core/diagnostics/bandwidth.cpp
  src/core/hip/bandwidth.cpp
  src/core/diagnostics/report.cpp
  src/cli/diagnose/diagnose.cpp
)
target_include_directories(superroc_diagnostics PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_definitions(superroc_diagnostics PRIVATE
  SUPERROC_REVISION="${SUPERROC_REVISION}")

if (ENGINE_ENABLE_HIP)
  target_sources(superroc_diagnostics PRIVATE
    src/core/hip/allocation_benchmark.hip)
  target_compile_definitions(superroc_diagnostics PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(superroc_diagnostics PRIVATE hip::host roc::hipblas roc::rocblas)
endif()

add_library(superroc_core STATIC
  src/core/speculative/numbered_source.cpp
  src/core/host_memory.cpp
  src/core/unified_memory.cpp
  src/core/image.cpp
  src/core/crypto/sha256.cpp
  src/core/gguf_reader.cpp
  src/core/rocm_fp4/fp4_steps.cpp
  src/core/answer_watch.cpp
  src/core/gguf_identity.cpp
  src/core/grammar_draft.cpp
  src/core/json_constraint.cpp
  src/core/json_schema_lexeme.cpp
  src/core/driver_memory.cpp
  src/core/json_schema_regex.cpp
  src/core/maker_profile.cpp
  src/core/reasoning_fields.cpp
  src/core/sampling.cpp
  src/models/minimax_h3/audio_vae.cpp
  src/models/minimax_h3/denoiser.cpp
  src/models/minimax_h3/dit.cpp
  src/models/minimax_h3/generation.cpp
  src/models/minimax_h3/json.cpp
  src/models/minimax_h3/media.cpp
  src/models/minimax_h3/prompt_encoder.cpp
  src/models/minimax_h3/runtime.cpp
  src/models/minimax_h3/sampling.cpp
  src/models/minimax_h3/sha256.cpp
  src/models/minimax_h3/tokenizer.cpp
  src/models/minimax_h3/video_vae.cpp
  src/testing/compare/logit_comparator.cpp
  src/eval/dataset.cpp
  src/eval/extract.cpp
  src/eval/regrade.cpp
  src/core/hip/hipblaslt_plan_database.cpp
  src/core/quant/ggml_dequant.cpp
  src/core/quant/ggml_gemm.cpp
  src/core/quant/packed16.cpp
)
target_include_directories(superroc_core PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_definitions(superroc_core PRIVATE
  SUPERROC_FFMPEG_EXECUTABLE="${SUPERROC_FFMPEG_EXECUTABLE}"
  SUPERROC_FFPROBE_EXECUTABLE="${SUPERROC_FFPROBE_EXECUTABLE}")
target_link_libraries(superroc_core PUBLIC ICU::uc ICU::i18n Threads::Threads
  PNG::PNG JPEG::JPEG PkgConfig::WEBP CURL::libcurl OpenSSL::Crypto)

add_subdirectory(src/models/qwen)
add_subdirectory(src/models/minicpmo/vision)
target_sources(superroc_core PRIVATE src/models/minicpmo/prompt.cpp)
add_subdirectory(src/models/inkling2)
add_subdirectory(src/models/qwen_image_21)

target_link_libraries(superroc_qwen3_tts PUBLIC superroc_core)
if (ENGINE_ENABLE_HIP)
  target_link_libraries(superroc_deepseek_v4_flash PUBLIC superroc_core)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(superroc_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# MiniCPM5 tokenizer dump. Tokenizer sources only.
add_executable(minicpm5_tokenize
  tests/minicpm5_tokenize.cpp
  src/models/qwen/tokenizer.cpp
  src/core/gguf_reader.cpp
  src/core/host_memory.cpp
  src/core/rocm_fp4/fp4_steps.cpp
  src/core/quant/ggml_dequant.cpp
  src/core/quant/packed16.cpp)
target_include_directories(minicpm5_tokenize PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(minicpm5_tokenize PRIVATE ICU::uc ICU::i18n Threads::Threads)

# MiniCPM5 chat render. The renderer only: EncodeRendered
# sits in an unreferenced section and is dropped, so the tokenizer stays out.
add_executable(minicpm5_render
  tests/minicpm5_render.cpp
  src/models/minicpm5/minicpm5_chat.cpp)
target_include_directories(minicpm5_render PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_options(minicpm5_render PRIVATE -ffunction-sections -fdata-sections)
target_link_options(minicpm5_render PRIVATE -Wl,--gc-sections)

# MiniCPM5 tool-call scan. Same drop of EncodeRendered.
add_executable(minicpm5_tools
  tests/minicpm5_tools.cpp
  src/models/minicpm5/minicpm5_chat.cpp)
target_include_directories(minicpm5_tools PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_options(minicpm5_tools PRIVATE -ffunction-sections -fdata-sections)
target_link_options(minicpm5_tools PRIVATE -Wl,--gc-sections)

# North Mini Code tokenizer dump. Tokenizer sources only.
add_executable(north_tokenize
  tests/north_tokenize.cpp
  src/models/qwen/tokenizer.cpp
  src/core/gguf_reader.cpp
  src/core/host_memory.cpp
  src/core/rocm_fp4/fp4_steps.cpp
  src/core/quant/ggml_dequant.cpp
  src/core/quant/packed16.cpp)
target_include_directories(north_tokenize PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(north_tokenize PRIVATE ICU::uc ICU::i18n Threads::Threads)

# North Mini Code chat render. The renderer only: EncodeRendered
# sits in an unreferenced section and is dropped, so the tokenizer stays out.
add_executable(north_render
  tests/north_render.cpp
  src/models/north/north_chat.cpp)
target_include_directories(north_render PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_options(north_render PRIVATE -ffunction-sections -fdata-sections)
target_link_options(north_render PRIVATE -Wl,--gc-sections)

# North Mini Code tool-call scan. Same drop of EncodeRendered.
add_executable(north_tools
  tests/north_tools.cpp
  src/models/north/north_chat.cpp)
target_include_directories(north_tools PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_options(north_tools PRIVATE -ffunction-sections -fdata-sections)
target_link_options(north_tools PRIVATE -Wl,--gc-sections)

if (ENGINE_ENABLE_HIP)
  set_property(SOURCE src/models/minimax_h3/dit.hip
    APPEND PROPERTY COMPILE_OPTIONS -O2)
  target_sources(superroc_core PRIVATE
    src/models/minimax_h3/audio_vae.hip
    src/models/minimax_h3/denoiser.hip
    src/models/minimax_h3/dit.hip
    src/models/minimax_h3/dense.hip
    src/models/minimax_h3/runtime_hip.cpp
    src/models/minimax_h3/prompt_encoder.hip
    src/models/minimax_h3/sampling.hip
    src/models/minimax_h3/video_vae.hip
    src/models/minimax_h3/attention.hip
    src/core/hip/state_memory.cpp
    src/core/hip/weight_upload.cpp
    src/core/speculative/speculative_verifier.cpp
    src/core/quant/stock_experts.hip
    src/models/qwen/hip/qw_npu.cpp
    src/models/qwen38_flash_next/kernels/rocm/gate_npu.cpp
    src/models/glimmer/hip/glimmer_npu.cpp
  )
  target_link_libraries(superroc_core PUBLIC superroc_qwen38_flash_next_xpert)
  target_compile_definitions(superroc_core PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(superroc_core SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  target_link_libraries(superroc_core PUBLIC superroc_split_head)
  target_link_libraries(superroc_core PUBLIC superroc_direct_step)
  target_link_libraries(superroc_core PUBLIC superroc_hip_host hip::host roc::hipblas
    roc::hipblaslt roc::rocblas)
  target_link_libraries(superroc_core PUBLIC superroc_npu_run superroc_npu_stage)
endif()

add_library(superroc_llm_cli STATIC
  src/cli/bench/bench.cpp
  src/cli/bench/served_bench.cpp
  src/cli/prompt/prompt.cpp)
target_link_libraries(superroc_llm_cli PUBLIC superroc_core
  superroc_recipe_drafter PRIVATE superroc_diagnostics)
if(ENGINE_ENABLE_HIP)
  target_link_libraries(superroc_llm_cli PUBLIC superroc_deepseek_v4_flash
    superroc_qwen38_flash_next)
endif()

add_library(superroc_logging STATIC src/cli/serve/logging.cpp
  src/cli/serve/thought_log.cpp src/cli/serve/trace.cpp)
target_include_directories(superroc_logging PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(superroc_logging PUBLIC cxx_std_20)

# The drafter a recipe names, read by `serve`.
add_library(superroc_recipe_drafter STATIC src/cli/serve/recipe_drafter.cpp)
target_include_directories(superroc_recipe_drafter PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(superroc_recipe_drafter PUBLIC cxx_std_20)

# Super Roc recipe (--recipe): pure file/env/argv logic shared by main()'s
# early pre-scan, the serve llm path, GET /props, and the unit test.
add_library(superroc_recipe STATIC src/cli/serve/recipe.cpp
                                   src/cli/serve/bundle.cpp
                                   src/cli/tune/tune_result.cpp)
target_link_libraries(superroc_recipe PUBLIC superroc_core superroc_recipe_drafter)

# `superroc fetch loom:...`: the pure download plan, shared with its offline
# unit test. The network side lives in the executable.
add_library(superroc_fetch STATIC src/cli/fetch/fetch_plan.cpp)
target_link_libraries(superroc_fetch PUBLIC superroc_core)

# The imported DeepSeek V4 Flash runtime routes its informational messages
# through the shared logger instead of writing to stderr directly, so it needs
# the threshold that `--log-level` arms.
if (ENGINE_ENABLE_HIP)
  target_link_libraries(superroc_deepseek_v4_flash PUBLIC superroc_logging)
endif()

add_library(superroc_http STATIC
  src/cli/serve/image_api.cpp
  src/cli/serve/audio_asr_api.cpp
  src/cli/serve/asr_service.cpp
  src/cli/serve/audio_tts_api.cpp
  src/cli/serve/tts_service.cpp
  src/cli/serve/video_api.cpp
  src/cli/serve/video_jobs.cpp
  src/cli/serve/host_check.cpp
  src/cli/serve/http_server.cpp
  src/cli/serve/shutdown_signals.cpp
  src/cli/serve/websocket.cpp
  src/cli/serve/asr_websocket.cpp
  src/cli/serve/tts_websocket.cpp
  src/cli/serve/openai_chat.cpp
  src/cli/serve/subagent_api.cpp
  src/cli/serve/chat_duplicates.cpp
  src/cli/serve/completion_set.cpp
  src/cli/serve/local_api.cpp
  src/cli/serve/text_tools_api.cpp
  src/cli/serve/orchestration.cpp
  src/cli/serve/team.cpp
  src/cli/serve/lfm2_tool_parse.cpp  # LFM2
  # The DeepSeek tool-call scanner lives with its model; its renderer stays in
  # the engine library, so no translation unit is linked twice.
  src/models/deepseek_v4_flash/tool_calls.cpp
)
target_link_libraries(superroc_http PUBLIC superroc_logging superroc_core superroc_qwen3_tts superroc_qwen3_asr superroc_qwen_image_21 superroc_recipe superroc_gemma4)

# The CLI "serve" text path: the sources that hand a generation request to a
# model backend, and the model-side libraries they need. inference_backend.cpp
# drives Ling3TextRunner -- defined in src/cli/serve/ling3_text_runner.cpp --
# and reaches the Ling-3 package (superroc_ling3, whose ROCm engine wraps the
# ReferenceModel that lives in superroc_ling3_reference). A target that compiles
# inference_backend.cpp without also compiling the runner and linking those
# two libraries fails to link with undefined superroc::server::Ling3TextRunner::*
# and superroc::models::ling3::* symbols; the serving tests under tests/models/ did
# exactly that. One definition, used by the superroc binary and by those tests,
# keeps them in step. Paths are absolute so the list can be used from a
# subdirectory as well as from this file (CMake compiles with the absolute
# path either way, so superroc's objects are unchanged).
set(SUPERROC_SERVE_TEXT_SOURCES
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_disk_store.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/text_generation_scheduler.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/inference_backend.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/nanbeige_chat.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/ling3_text_runner.cpp)
# superroc_ling3_reference is EXCLUDE_FROM_ALL; naming it is what pulls in the
# ReferenceModel the Ling-3 CPU backend wraps. superroc_logging and superroc_core are
# not listed: every consumer already links them directly.
set(SUPERROC_SERVE_TEXT_LIBRARIES superroc_ling3 superroc_ling3_reference)
# Raon-1 mini (raon1). Its engine, like the DFlash target seam it reuses, is
# ROCm-only (src/models/raon1/CMakeLists.txt builds superroc_raon1_gpu only
# under ENGINE_ENABLE_HIP) and inference_backend.cpp reaches it only inside
# `#if defined(ENGINE_ENABLE_HIP)`. A CPU build therefore keeps the runner out
# of both the source list and the link line; a HIP build adds it beside the
# Ling3 runner, the same way.
set(SUPERROC_RAON1_TEXT_RUNNER_SOURCE)
if(ENGINE_ENABLE_HIP)
  list(APPEND SUPERROC_SERVE_TEXT_SOURCES
    ${PROJECT_SOURCE_DIR}/src/cli/serve/raon1_text_runner.cpp)
  list(APPEND SUPERROC_SERVE_TEXT_LIBRARIES superroc_raon1_gpu superroc_minicpmo_speech superroc_qwen3_asr)
  set(SUPERROC_RAON1_TEXT_RUNNER_SOURCE
    ${PROJECT_SOURCE_DIR}/src/cli/serve/raon1_text_runner.cpp)
endif()

# Gemma 4 (dense). Its engine, like Raon-1 mini's, is ROCm-only
# (src/models/gemma4/CMakeLists.txt builds superroc_gemma4_gpu only under
# ENGINE_ENABLE_HIP, EXCLUDE_FROM_ALL: linking it here is what pulls it into
# the default build now that the server reaches it). The runner joins the
# serve text sources beside the Raon-1 runner, the same way.
set(SUPERROC_GEMMA4_TEXT_RUNNER_SOURCE)
if(ENGINE_ENABLE_HIP)
  list(APPEND SUPERROC_SERVE_TEXT_SOURCES
    ${PROJECT_SOURCE_DIR}/src/cli/serve/gemma4_text_runner.cpp)
  list(APPEND SUPERROC_SERVE_TEXT_LIBRARIES superroc_gemma4_gpu)
  set(SUPERROC_GEMMA4_TEXT_RUNNER_SOURCE
    ${PROJECT_SOURCE_DIR}/src/cli/serve/gemma4_text_runner.cpp)
endif()

# NemoChonk (nemochonk). Its engine is device-resident and built only under
# ENGINE_ENABLE_HIP (src/models/nemochonk/CMakeLists.txt); the runner wraps
# that engine and the family's pinned chat template, so a CPU build keeps it
# out of both the source list and the link line, the same way as Raon-1.
set(SUPERROC_NEMOCHONK_TEXT_RUNNER_SOURCE)
if(ENGINE_ENABLE_HIP)
  list(APPEND SUPERROC_SERVE_TEXT_SOURCES
    ${PROJECT_SOURCE_DIR}/src/cli/serve/nemochonk_text_runner.cpp)
  list(APPEND SUPERROC_SERVE_TEXT_LIBRARIES
    superroc_nemochonk superroc_nemochonk_kernels)
  set(SUPERROC_NEMOCHONK_TEXT_RUNNER_SOURCE
    ${PROJECT_SOURCE_DIR}/src/cli/serve/nemochonk_text_runner.cpp)
endif()

# Hy4 Flash (hy_v4_flash), ROCm-only like NemoChonk.
set(SUPERROC_HY4_TEXT_RUNNER_SOURCE)
if(ENGINE_ENABLE_HIP)
  list(APPEND SUPERROC_SERVE_TEXT_SOURCES
    ${PROJECT_SOURCE_DIR}/src/cli/serve/hy4_text_runner.cpp)
  list(APPEND SUPERROC_SERVE_TEXT_LIBRARIES superroc_hy4_flash)
  set(SUPERROC_HY4_TEXT_RUNNER_SOURCE
    ${PROJECT_SOURCE_DIR}/src/cli/serve/hy4_text_runner.cpp)
endif()

add_executable(superroc
  src/cli/main.cpp
  src/cli/gpu_runtime.cpp
  src/cli/bench/served_model.cpp
  src/cli/quality_capture.cpp
  src/cli/logits/ids.cpp
  src/cli/logits/write.cpp
  src/cli/logits/logits.cpp
  src/cli/banner.cpp
  src/cli/eval/eval.cpp
  src/cli/fetch/fetch.cpp
  src/cli/transcribe/transcribe.cpp
  src/cli/tune/tune.cpp
  src/cli/video/video.cpp
  src/cli/serve/serve.cpp
  src/cli/serve/cache_disk_auto.cpp
  src/cli/serve/loom_runtime.cpp
  src/cli/serve/continuation_cache.cpp
  src/cli/serve/continuation_disk_store.cpp
  src/cli/serve/component_text_cache.cpp
  src/cli/serve/text_model_runner.cpp
  src/cli/serve/text_generation_scheduler.cpp
  src/cli/serve/inference_backend.cpp
  src/cli/serve/nanbeige_chat.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/ling3_text_runner.cpp
  ${SUPERROC_RAON1_TEXT_RUNNER_SOURCE}
  ${SUPERROC_GEMMA4_TEXT_RUNNER_SOURCE}
  ${SUPERROC_NEMOCHONK_TEXT_RUNNER_SOURCE}
  ${SUPERROC_HY4_TEXT_RUNNER_SOURCE}
  src/eval/http_client.cpp
)
target_link_libraries(superroc PRIVATE superroc_cache superroc_diagnostics superroc_core superroc_llm_cli superroc_http superroc_recipe superroc_fetch CURL::libcurl)
# Loaded at run time from the server's directory, never linked.
if (TARGET superroc_npu)
  add_dependencies(superroc superroc_npu)
endif()
target_compile_definitions(superroc PRIVATE
  SUPERROC_RELEASE_VERSION="${SUPERROC_RELEASE_VERSION}"
  SUPERROC_REVISION="${SUPERROC_REVISION}"
  SUPERROC_EVAL_INSTALLED_DATA="${CMAKE_INSTALL_PREFIX}/share/superroc/eval/antirez-ds4.json"
  SUPERROC_H3_INSTALLED_SOURCE_MANIFEST="${CMAKE_INSTALL_PREFIX}/share/superroc/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
# A build tree reads its data files from the source tree; a release package
# finds them beside the binary instead (src/cli/data_path.hpp).
if (NOT SUPERROC_RELOCATABLE)
  target_compile_definitions(superroc PRIVATE
    SUPERROC_EVAL_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json"
    SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
endif()
if (ENGINE_ENABLE_HIP)
  target_link_libraries(superroc PRIVATE superroc_cache_hip superroc_deepseek_v4_flash)
  target_sources(superroc PRIVATE
    src/cli/logits/open.cpp
    src/cli/logits/qwen4.cpp
    src/cli/logits/executor_rows.cpp
    src/cli/logits/glimmer.cpp
    src/cli/logits/flint.cpp
    src/cli/logits/inkling2.cpp
    src/cli/logits/qwen35.cpp
    src/cli/logits/nemochonk.cpp
    src/cli/logits/gemma4.cpp
    src/cli/logits/lfm2.cpp)
endif()
target_link_libraries(superroc PRIVATE superroc_qwen3_tts superroc_qwen3_asr)
# Ling-3.0-flash (bailingmoe3). superroc_ling3 carries the engine, whose CPU
# backend wraps ReferenceModel; that lives in superroc_ling3_reference, so the
# server has to link both or engine.cpp has an undefined ReferenceModel.
# superroc_ling3_reference is EXCLUDE_FROM_ALL, so naming it here is what makes the
# serve path exist at all. SUPERROC_SERVE_TEXT_LIBRARIES is the same pair the
# serving tests need; see its definition above.
target_link_libraries(superroc PRIVATE ${SUPERROC_SERVE_TEXT_LIBRARIES})

# superroc-quant — SuperROC's GGUF quantizer (product track). Standalone C++17,
# no HIP / no ICU needed. Makes the fork's ROC recipes byte-for-byte.
add_executable(superroc-quant
  tools/superroc-quant/superroc_quant_main.cpp
)
target_include_directories(superroc-quant PRIVATE tools/superroc-quant)
target_compile_features(superroc-quant PRIVATE cxx_std_17)

# superroc-quant twin check + MoE roster fixture builders.
add_executable(g4-twin tools/superroc-quant/g4_twin.cpp)
target_include_directories(g4-twin PRIVATE tools/superroc-quant)
target_compile_features(g4-twin PRIVATE cxx_std_17)
add_executable(make-moe-synth tools/superroc-quant/make_moe_synth.cpp)
target_include_directories(make-moe-synth PRIVATE tools/superroc-quant)
target_compile_features(make-moe-synth PRIVATE cxx_std_17)

# kv_swap — write a GGUF whose KV/metadata block comes verbatim from a
# template file and whose tensor payloads come verbatim from a data file
# (the v0.4 `-servedkv` drop-ins). Same standalone C++17 setup as above.
add_executable(kv_swap tools/superroc-quant/kv_swap.cpp)
target_include_directories(kv_swap PRIVATE tools/superroc-quant)
target_compile_features(kv_swap PRIVATE cxx_std_17)

# Quality lab CPU tools (EXCLUDE_FROM_ALL; built explicitly for the lab).
add_executable(qlab_cpu EXCLUDE_FROM_ALL tools/quality/qlab_cpu.cpp)
target_include_directories(qlab_cpu PRIVATE ${CMAKE_SOURCE_DIR} tools/superroc-quant)
target_link_libraries(qlab_cpu PRIVATE superroc_core)
target_compile_features(qlab_cpu PRIVATE cxx_std_20)
add_executable(qscan EXCLUDE_FROM_ALL tools/quality/qscan.cpp)
target_include_directories(qscan PRIVATE ${CMAKE_SOURCE_DIR} tools/superroc-quant)
target_link_libraries(qscan PRIVATE superroc_core)
target_compile_features(qscan PRIVATE cxx_std_20)

if (BUILD_TESTING OR SUPERROC_BUILD_TOOLS)
  add_library(superroc_kernel_bench_support STATIC
    src/cli/bench/kernel_bench.cpp)
  target_include_directories(superroc_kernel_bench_support PUBLIC ${CMAKE_SOURCE_DIR})
endif()

if (ENGINE_ENABLE_HIP AND SUPERROC_BUILD_TOOLS)
  find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h REQUIRED)
  find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx REQUIRED)
  add_executable(superroc-kernel-bench
    src/cli/bench/kernel_bench_main.cpp
  )
  target_compile_definitions(superroc-kernel-bench PRIVATE
    SUPERROC_REVISION="${SUPERROC_REVISION}")
  target_include_directories(superroc-kernel-bench SYSTEM PRIVATE
    ${ROCTX_INCLUDE_DIR})
  target_link_libraries(superroc-kernel-bench PRIVATE
    superroc_kernel_bench_support
    superroc_diagnostics
    superroc_core
    ${ROCTX_LIBRARY})

  add_executable(tune_hipblaslt tools/bench/tune_hipblaslt.cpp)
  target_link_libraries(tune_hipblaslt PRIVATE superroc_core hip::host)

  add_executable(wmma_layout_test tools/bench/wmma_layout_test.hip)
  target_link_libraries(wmma_layout_test PRIVATE superroc_core hip::device)
endif()

install(TARGETS superroc DESTINATION bin)
install(FILES
  src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
  DESTINATION share/superroc/models/minimax_h3)
install(FILES
  tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json
  DESTINATION share/superroc/eval)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/superroc)
install(DIRECTORY licenses/ DESTINATION share/licenses/superroc/third-party)
install(FILES src/models/deepseek_v4_flash/LICENSE.ds4 DESTINATION share/licenses/superroc/third-party)
if (ENGINE_ENABLE_HIP AND SUPERROC_BUILD_TOOLS)
  install(TARGETS superroc-kernel-bench tune_hipblaslt
    DESTINATION bin)
endif()

# CTest integration
include(CTest)
add_subdirectory(src/models/minicpmo/audio)
if(ENGINE_ENABLE_HIP)
  target_sources(superroc_core PRIVATE src/models/minicpmo/media.cpp)
  target_link_libraries(superroc_core PRIVATE superroc_minicpmo_audio)
endif()
add_subdirectory(src/models/minicpmo/speech)
if(ENGINE_ENABLE_HIP)
  target_sources(superroc_minicpmo_speech PRIVATE src/models/minicpmo/voice.cpp)
  target_link_libraries(superroc_minicpmo_speech PRIVATE superroc_qwen3_asr)
endif()

# Test assertions remain active when model code uses production optimization.
if (BUILD_TESTING)
  add_compile_options(-UNDEBUG)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_subdirectory(tests/cache)
  add_subdirectory(tests/npu)

  # Opt-in live process-failure checks, never preloaded into hosted tests or
  # production. No HIP headers are needed for these stable C ABI hooks.
  add_library(device_loss_faults SHARED EXCLUDE_FROM_ALL
    tests/functional/device_loss_faults.cpp)
  target_link_libraries(device_loss_faults PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
  add_library(cache_disk_faults SHARED
    tests/functional/cache_disk_faults.cpp)
  target_link_libraries(cache_disk_faults PRIVATE ${CMAKE_DL_LIBS})

  add_subdirectory(tests/models/qwen)
  add_subdirectory(tests/models/minicpmo/vision)
  add_subdirectory(tests/models/minicpmo/prompt)
  add_subdirectory(tests/models/minicpmo/voice)
  add_subdirectory(tests/models/qwen27b)
  add_subdirectory(tests/models/flint)
  add_subdirectory(tests/models/inkling2)
  add_subdirectory(tests/models/llama)
  add_subdirectory(tests/models/ling3)
  add_subdirectory(tests/models/north)
  add_subdirectory(tests/models/raon1)
  superroc_qwen3_asr_register_tests()
  superroc_qwen_image_21_register_tests()
  superroc_gemma4_register_tests()
  superroc_raon1_register_tests()

  add_test(NAME superroc_version COMMAND superroc --version)
  set_tests_properties(superroc_version PROPERTIES
    LABELS "cpu"
    PASS_REGULAR_EXPRESSION
      "Super Roc ${SUPERROC_RELEASE_VERSION} \\(${SUPERROC_REVISION}\\)")

  add_test(NAME superroc_help COMMAND superroc --help)
  set_tests_properties(superroc_help PROPERTIES LABELS "cpu")

  add_test(NAME superroc_probe COMMAND superroc probe)
  set_tests_properties(superroc_probe PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_help COMMAND superroc diagnose --help)
  set_tests_properties(strix_diagnose_help PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_json COMMAND superroc diagnose --json --section platform)
  set_tests_properties(strix_diagnose_json PROPERTIES LABELS "cpu")

  add_test(NAME strix_prompt_help COMMAND superroc prompt --help)
  set_tests_properties(strix_prompt_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_video_help COMMAND superroc video --help)
  set_tests_properties(strix_video_help PROPERTIES
    LABELS "cpu;server;cli;minimax-h3")

  add_test(NAME superroc_transcribe_help COMMAND superroc transcribe --help)
  set_tests_properties(superroc_transcribe_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")

  add_test(NAME superroc_serve_asr_help COMMAND superroc serve asr --help)
  set_tests_properties(superroc_serve_asr_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")
  add_test(NAME superroc_serve_tts_help COMMAND superroc serve tts --help)
  set_tests_properties(superroc_serve_tts_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-tts")

  add_test(NAME strix_serve_help COMMAND superroc serve --help)
  set_tests_properties(strix_serve_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_prompt_smoke COMMAND superroc prompt "Hello world")
  set_tests_properties(strix_prompt_smoke PROPERTIES LABELS "cpu;server;cli")

  add_executable(arg_parser_test
    tests/cli/arg_parser_test.cpp
  )
  target_link_libraries(arg_parser_test PRIVATE superroc_core)
  add_test(NAME arg_parser_test COMMAND arg_parser_test)
  set_tests_properties(arg_parser_test PROPERTIES LABELS "cpu;cli")

  add_executable(gpu_runtime_test
    tests/cli/gpu_runtime_test.cpp
    src/cli/gpu_runtime.cpp)
  target_link_libraries(gpu_runtime_test PRIVATE superroc_core ${CMAKE_DL_LIBS})
  add_test(NAME gpu_runtime_test COMMAND gpu_runtime_test)
  set_tests_properties(gpu_runtime_test PROPERTIES LABELS "cpu;cli")

  add_executable(recipe_test tests/cli/recipe_test.cpp)
  target_link_libraries(recipe_test PRIVATE superroc_recipe)
  # The argument: the model pages whose recipe files the test loads.
  add_test(NAME recipe_test
    COMMAND recipe_test ${CMAKE_CURRENT_SOURCE_DIR}/docs/models)
  set_tests_properties(recipe_test PROPERTIES LABELS "cpu;cli")

  add_executable(recipe_drafter_test tests/cli/recipe_drafter_test.cpp)
  target_link_libraries(recipe_drafter_test PRIVATE superroc_recipe_drafter)
  add_test(NAME recipe_drafter_test COMMAND recipe_drafter_test)
  set_tests_properties(recipe_drafter_test PROPERTIES LABELS "cpu;cli")

  add_executable(tune_test tests/cli/tune_test.cpp)
  target_link_libraries(tune_test PRIVATE superroc_recipe)
  add_test(NAME tune_test COMMAND tune_test)
  set_tests_properties(tune_test PROPERTIES LABELS "cpu;cli")

  add_executable(bundle_test tests/cli/bundle_test.cpp)
  target_link_libraries(bundle_test PRIVATE superroc_recipe)
  add_test(NAME bundle_test COMMAND bundle_test)
  set_tests_properties(bundle_test PROPERTIES LABELS "cpu;cli")

  add_executable(loom_fetch_test tests/cli/loom_fetch_test.cpp)
  target_link_libraries(loom_fetch_test PRIVATE superroc_fetch)
  # The argument: the cut-down real Loom cards the plan is built from.
  add_test(NAME loom_fetch_test
    COMMAND loom_fetch_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/loom)
  set_tests_properties(loom_fetch_test PROPERTIES LABELS "cpu;cli")

  add_executable(cache_disk_auto_test
    tests/cli/cache_disk_auto_test.cpp
    src/cli/serve/cache_disk_auto.cpp)
  target_link_libraries(cache_disk_auto_test PRIVATE superroc_core)
  add_test(NAME cache_disk_auto_test COMMAND cache_disk_auto_test)
  set_tests_properties(cache_disk_auto_test PROPERTIES LABELS "cpu;cli;cache")
  # The int4 route weights file comes with a model download; its reader is host
  # code and is checked here without a GPU.
  add_executable(int4_route_file_test
    tests/models/qwen/int4_route_file_test.cpp)
  target_link_libraries(int4_route_file_test PRIVATE superroc_core)
  add_test(NAME int4_route_file_test COMMAND int4_route_file_test)
  set_tests_properties(int4_route_file_test PROPERTIES LABELS "cpu;qwen")
  add_executable(int4_down_route_file_test
    tests/models/qwen/int4_down_route_file_test.cpp)
  target_link_libraries(int4_down_route_file_test PRIVATE superroc_core)
  add_test(NAME int4_down_route_file_test COMMAND int4_down_route_file_test)
  set_tests_properties(int4_down_route_file_test PROPERTIES LABELS "cpu;qwen")
  add_executable(quality_projection_test tests/cli/quality_projection_test.cpp)
  target_link_libraries(quality_projection_test PRIVATE superroc_core)
  add_test(NAME quality_projection_test COMMAND quality_projection_test)
  set_tests_properties(quality_projection_test PROPERTIES LABELS "cpu;cli")
  add_executable(logits_command_test
    tests/cli/logits_command_test.cpp
    src/cli/logits/ids.cpp
    src/cli/logits/write.cpp)
  target_link_libraries(logits_command_test PRIVATE superroc_core)
  add_test(NAME logits_command_test COMMAND logits_command_test)
  set_tests_properties(logits_command_test PROPERTIES LABELS "cpu;cli")
  add_executable(logprobs_json_test tests/cli/logprobs_json_test.cpp)
  target_link_libraries(logprobs_json_test PRIVATE superroc_core)
  add_test(NAME logprobs_json_test COMMAND logprobs_json_test)
  set_tests_properties(logprobs_json_test PROPERTIES LABELS "cpu;cli")

  # The recipe loader's list of engine variables must match the source tree.
  add_test(NAME recipe_env_keys_check
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/recipe/gen_env_keys.py
            --check --root ${PROJECT_SOURCE_DIR})
  set_tests_properties(recipe_env_keys_check PROPERTIES LABELS "cpu;cli")

  add_executable(host_memory_test tests/core/host_memory_test.cpp)
  target_link_libraries(host_memory_test PRIVATE superroc_core)
  add_test(NAME host_memory_test COMMAND host_memory_test)
  set_tests_properties(host_memory_test PROPERTIES LABELS "cpu;core")

  add_executable(unified_memory_test tests/core/unified_memory_test.cpp)
  target_link_libraries(unified_memory_test PRIVATE superroc_core)
  add_test(NAME unified_memory_test COMMAND unified_memory_test)
  set_tests_properties(unified_memory_test PROPERTIES LABELS "cpu;core")

  add_executable(json_constraint_test tests/core/json_constraint_test.cpp)
  target_link_libraries(json_constraint_test PRIVATE superroc_core)
  target_compile_definitions(json_constraint_test PRIVATE
    SUPERROC_LLAMA_TOOL_GRAMMAR_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/llama_cpp_tool_grammar.json")
  add_test(NAME json_constraint_test COMMAND json_constraint_test)
  set_tests_properties(json_constraint_test PROPERTIES LABELS "cpu;json;sampling")

  add_executable(grammar_draft_test tests/core/grammar_draft_test.cpp)
  target_link_libraries(grammar_draft_test PRIVATE superroc_core)
  add_test(NAME grammar_draft_test COMMAND grammar_draft_test)
  set_tests_properties(grammar_draft_test PROPERTIES LABELS "cpu;json;sampling")

  add_executable(content_spans_test tests/core/content_spans_test.cpp)
  target_link_libraries(content_spans_test PRIVATE superroc_core)
  add_test(NAME content_spans_test COMMAND content_spans_test)
  set_tests_properties(content_spans_test PROPERTIES LABELS "cpu;core")

  add_executable(driver_memory_test tests/core/driver_memory_test.cpp)
  target_link_libraries(driver_memory_test PRIVATE superroc_core)
  add_test(NAME driver_memory_test COMMAND driver_memory_test)
  set_tests_properties(driver_memory_test PROPERTIES LABELS "cpu")

  add_executable(run_on_threads_test tests/core/run_on_threads_test.cpp)
  target_link_libraries(run_on_threads_test PRIVATE superroc_core)
  add_test(NAME run_on_threads_test COMMAND run_on_threads_test)
  set_tests_properties(run_on_threads_test PROPERTIES LABELS "cpu")

  add_executable(json_test tests/core/json_test.cpp)
  target_link_libraries(json_test PRIVATE superroc_core)
  add_test(NAME json_test COMMAND json_test)
  set_tests_properties(json_test PROPERTIES LABELS "cpu;json")
  add_executable(image_test
    tests/core/image_test.cpp
    src/models/qwen_image_21/image.cpp)
  target_link_libraries(image_test PRIVATE superroc_core ZLIB::ZLIB)
  add_test(NAME image_test COMMAND image_test)
  set_tests_properties(image_test PROPERTIES LABELS "cpu;core" TIMEOUT 60)
  add_executable(tool_call_order_test
    tests/models/tool_call_order_test.cpp
    src/models/gemma4/chat_template.cpp
    src/models/nemochonk/chat.cpp)
  target_link_libraries(tool_call_order_test PRIVATE superroc_core)
  add_test(NAME tool_call_order_test COMMAND tool_call_order_test)
  set_tests_properties(tool_call_order_test PROPERTIES
    LABELS "cpu;chat;tools" TIMEOUT 60)
  add_executable(spec_controller_test tests/core/spec_controller_test.cpp)
  target_include_directories(spec_controller_test PRIVATE ${CMAKE_SOURCE_DIR})
  add_test(NAME spec_controller_test COMMAND spec_controller_test)
  set_tests_properties(spec_controller_test PROPERTIES LABELS "cpu;core")
  add_executable(launch_schedule_test tests/core/launch_schedule_test.cpp)
  target_include_directories(launch_schedule_test PRIVATE ${CMAKE_SOURCE_DIR})
  add_test(NAME launch_schedule_test COMMAND launch_schedule_test)
  set_tests_properties(launch_schedule_test PROPERTIES LABELS "cpu;core")
  add_executable(env_test tests/core/env_test.cpp)
  target_include_directories(env_test PRIVATE ${CMAKE_SOURCE_DIR})
  add_test(NAME env_test COMMAND env_test)
  set_tests_properties(env_test PROPERTIES LABELS "cpu;core")
  add_executable(gpu_runtime_environment_test
    tests/core/gpu_runtime_environment_test.cpp)
  target_include_directories(gpu_runtime_environment_test PRIVATE
    ${CMAKE_SOURCE_DIR})
  add_test(NAME gpu_runtime_environment_test
    COMMAND gpu_runtime_environment_test)
  set_tests_properties(gpu_runtime_environment_test PROPERTIES
    LABELS "cpu;core")
  add_executable(stop_behind_pass_test tests/core/stop_behind_pass_test.cpp)
  target_include_directories(stop_behind_pass_test PRIVATE ${CMAKE_SOURCE_DIR})
  add_test(NAME stop_behind_pass_test COMMAND stop_behind_pass_test)
  set_tests_properties(stop_behind_pass_test PROPERTIES
    LABELS "cpu;core" TIMEOUT 60)
  if(ENGINE_ENABLE_HIP)
    add_executable(gpu_runtime_copies_test
      tests/core/gpu_runtime_copies_test.cpp)
    target_include_directories(gpu_runtime_copies_test PRIVATE
      ${CMAKE_SOURCE_DIR})
    target_link_libraries(gpu_runtime_copies_test PRIVATE hip::host)
    add_test(NAME gpu_runtime_copies_test COMMAND gpu_runtime_copies_test)
    set_tests_properties(gpu_runtime_copies_test PROPERTIES
      LABELS "gpu;core" SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_test(NAME gpu_runtime_defaults_check
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_SOURCE_DIR}/tests/tools/gpu_runtime_defaults_check.py
        ${CMAKE_BINARY_DIR})
    set_tests_properties(gpu_runtime_defaults_check PROPERTIES
      LABELS "cpu;core" TIMEOUT 120)
  endif()
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE superroc_core)
  add_test(NAME model_family_test COMMAND model_family_test)
  set_tests_properties(model_family_test PROPERTIES LABELS "cpu;core")
  add_executable(flint_mirrored_ring_test tests/core/flint_mirrored_ring_test.cpp)
  target_include_directories(flint_mirrored_ring_test PRIVATE
    ${CMAKE_SOURCE_DIR}/src)
  add_test(NAME flint_mirrored_ring_test COMMAND flint_mirrored_ring_test)
  set_tests_properties(flint_mirrored_ring_test PROPERTIES LABELS "cpu;core")

  # The cross-session batched-decode advertisement decision (no GPU).
  add_executable(batched_decode_plan_test
    tests/core/batched_decode_plan_test.cpp)
  target_link_libraries(batched_decode_plan_test PRIVATE superroc_core)
  add_test(NAME batched_decode_plan_test COMMAND batched_decode_plan_test)
  set_tests_properties(batched_decode_plan_test PROPERTIES LABELS "cpu;core")

  add_executable(heap_placement_test tests/core/heap_placement_test.cpp)
  target_link_libraries(heap_placement_test PRIVATE superroc_core)
  add_test(NAME heap_placement_test COMMAND heap_placement_test)
  set_tests_properties(heap_placement_test PROPERTIES LABELS "cpu;hip;core")
  add_executable(gpu_iommu_test tests/core/gpu_iommu_test.cpp)
  target_link_libraries(gpu_iommu_test PRIVATE superroc_core)
  add_test(NAME gpu_iommu_test COMMAND gpu_iommu_test)
  set_tests_properties(gpu_iommu_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(thought_quotes_test tests/core/thought_quotes_test.cpp)
  target_link_libraries(thought_quotes_test PRIVATE superroc_core)
  add_test(NAME thought_quotes_test COMMAND thought_quotes_test)
  set_tests_properties(thought_quotes_test PROPERTIES LABELS "cpu;sampling")
  add_executable(answer_watch_test tests/core/answer_watch_test.cpp)
  target_link_libraries(answer_watch_test PRIVATE superroc_core)
  add_test(NAME answer_watch_test COMMAND answer_watch_test)
  set_tests_properties(answer_watch_test PROPERTIES LABELS "cpu;sampling")
  add_executable(sampling_test tests/core/sampling_test.cpp)
  target_link_libraries(sampling_test PRIVATE superroc_core)
  add_test(NAME sampling_test COMMAND sampling_test)
  set_tests_properties(sampling_test PROPERTIES LABELS "cpu;sampling")

  add_executable(sampling_padded_tail_test
    tests/core/sampling_padded_tail_test.cpp)
  target_link_libraries(sampling_padded_tail_test PRIVATE superroc_core)
  add_test(NAME sampling_padded_tail_test COMMAND sampling_padded_tail_test)
  set_tests_properties(sampling_padded_tail_test PROPERTIES
    LABELS "cpu;sampling")

  add_executable(parallel_ranges_test tests/testing/parallel_ranges_test.cpp)
  target_include_directories(parallel_ranges_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(parallel_ranges_test PRIVATE cxx_std_20)
  target_link_libraries(parallel_ranges_test PRIVATE Threads::Threads)
  add_test(NAME parallel_ranges_test COMMAND parallel_ranges_test)
  set_tests_properties(parallel_ranges_test PROPERTIES LABELS "cpu;tools")
  add_executable(arguments_test tests/testing/arguments_test.cpp)
  target_include_directories(arguments_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(arguments_test PRIVATE cxx_std_20)
  add_test(NAME arguments_test COMMAND arguments_test)
  set_tests_properties(arguments_test PROPERTIES LABELS "cpu;tools")

  add_executable(prompt_pass_test tests/testing/prompt_pass_test.cpp)
  target_include_directories(prompt_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(prompt_pass_test PRIVATE cxx_std_20)
  add_test(NAME prompt_pass_test COMMAND prompt_pass_test)
  set_tests_properties(prompt_pass_test PROPERTIES LABELS "cpu;tools")

  # The speculative target interface is HIP-only.
  if(ENGINE_ENABLE_HIP)
    add_executable(lookup_sampled_lossless_test
      tests/core/speculative/lookup_sampled_lossless_test.cpp)
    target_link_libraries(lookup_sampled_lossless_test PRIVATE superroc_core)
    add_test(NAME lookup_sampled_lossless_test
      COMMAND lookup_sampled_lossless_test)
    set_tests_properties(lookup_sampled_lossless_test PROPERTIES
      LABELS "cpu;sampling;speculative")
  endif()

  add_executable(openai_chat_test
    tests/cli/openai_chat_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/lfm2_tool_parse.cpp  # LFM2
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(openai_chat_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME openai_chat_test COMMAND openai_chat_test)
  set_tests_properties(openai_chat_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")

  add_executable(openai_chat_cut_test
    tests/cli/openai_chat_cut_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(openai_chat_cut_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME openai_chat_cut_test COMMAND openai_chat_cut_test)
  set_tests_properties(openai_chat_cut_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")

  add_executable(reply_spans_test tests/cli/reply_spans_test.cpp)
  target_link_libraries(reply_spans_test PRIVATE superroc_core)
  add_test(NAME reply_spans_test COMMAND reply_spans_test)
  set_tests_properties(reply_spans_test PROPERTIES LABELS "cpu;server;api")

  add_executable(cancellable_gate_test tests/core/cancellable_gate_test.cpp)
  target_link_libraries(cancellable_gate_test PRIVATE Threads::Threads)
  add_test(NAME cancellable_gate_test COMMAND cancellable_gate_test)
  set_tests_properties(cancellable_gate_test PROPERTIES LABELS "cpu;server;api" TIMEOUT 10)

  add_executable(reply_split_test
    tests/cli/reply_split_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(reply_split_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME reply_split_test COMMAND reply_split_test)
  set_tests_properties(reply_split_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")

  add_executable(subagent_api_test
    tests/cli/subagent_api_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/subagent_api.cpp
    src/cli/serve/chat_duplicates.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(subagent_api_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME subagent_api_test COMMAND subagent_api_test)
  set_tests_properties(subagent_api_test PROPERTIES
    LABELS "cpu;server;api;subagents")
  add_executable(chat_duplicates_test
    tests/cli/chat_duplicates_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/subagent_api.cpp
    src/cli/serve/chat_duplicates.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(chat_duplicates_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME chat_duplicates_test COMMAND chat_duplicates_test)
  set_tests_properties(chat_duplicates_test PROPERTIES
    LABELS "cpu;server;api;subagents")
  add_executable(completion_set_test
    tests/cli/completion_set_test.cpp
    src/cli/serve/completion_set.cpp
  )
  target_link_libraries(completion_set_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME completion_set_test COMMAND completion_set_test)
  set_tests_properties(completion_set_test PROPERTIES
    LABELS "cpu;server;api")
  add_executable(local_api_test
    tests/cli/local_api_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/local_api.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/team.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(local_api_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME local_api_test COMMAND local_api_test)
  set_tests_properties(local_api_test PROPERTIES
    LABELS "cpu;server;api")
  add_executable(text_tools_api_test
    tests/cli/text_tools_api_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/text_tools_api.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/team.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(text_tools_api_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME text_tools_api_test COMMAND text_tools_api_test)
  set_tests_properties(text_tools_api_test PROPERTIES
    LABELS "cpu;server;api")
  add_executable(orchestration_test
    tests/cli/orchestration_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/subagent_api.cpp
    src/cli/serve/chat_duplicates.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
    src/models/gemma4/reasoning.cpp
  )
  target_link_libraries(orchestration_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME orchestration_test COMMAND orchestration_test)
  set_tests_properties(orchestration_test PROPERTIES
    LABELS "cpu;server;api;orchestrations")
  add_executable(team_test tests/cli/team_test.cpp)
  target_link_libraries(team_test PRIVATE superroc_http)
  add_test(NAME team_test COMMAND team_test)
  set_tests_properties(team_test PROPERTIES
    LABELS "cpu;server;api;team" TIMEOUT 120)
  # Gemma 4: the template's tool_call blocks become OpenAI tool_calls.
  # Recorded and handwritten gemma4 replies, buffered and split across
  # streaming pieces, against the OpenAI reply JSON.
  add_executable(gemma4_tool_parse_test
    tests/cli/gemma4_tool_parse_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/openai_chat.cpp
    src/cli/serve/team.cpp
    src/cli/serve/orchestration.cpp
    src/cli/serve/lfm2_tool_parse.cpp
    src/models/gemma4/reasoning.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
  )
  target_link_libraries(gemma4_tool_parse_test PRIVATE superroc_core superroc_qwen3_asr)
  add_test(NAME gemma4_tool_parse_test COMMAND gemma4_tool_parse_test)
  set_tests_properties(gemma4_tool_parse_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools;gemma4")

  # Gemma 4: the SUPERROC_G4_DRAFT_AUTO=1 switch rule (both drafters loaded,
  # every request starts on DFlash2, MTP when the mean accepted per cycle
  # over the last 8 cycles drops below 2.5).
  add_executable(gemma4_draft_auto_test tests/cli/gemma4_draft_auto_test.cpp)
  target_link_libraries(gemma4_draft_auto_test PRIVATE superroc_core)
  add_test(NAME gemma4_draft_auto_test COMMAND gemma4_draft_auto_test)
  set_tests_properties(gemma4_draft_auto_test PROPERTIES
    LABELS "cpu;server;gemma4")

  # What the Gemma 4 block drafter holds after the prompt steps of a chat:
  # restored, edited, live and cancelled turns.
  add_executable(gemma4_draft_context_test
    tests/cli/gemma4_draft_context_test.cpp)
  target_link_libraries(gemma4_draft_context_test PRIVATE superroc_core)
  add_test(NAME gemma4_draft_context_test COMMAND gemma4_draft_context_test)
  set_tests_properties(gemma4_draft_context_test PROPERTIES
    LABELS "cpu;server;gemma4")

  # The constraint vocabulary the Gemma 4 runner serves response_format
  # through: piece spellings (word mark, byte token), the control tokens that
  # hold no text, the thought channel a reply may still open and close, and a
  # schema walked through the mask. Reads a GGUF written into memory, so it
  # needs no model file and no device.
  add_executable(gemma4_text_runner_test
    tests/cli/gemma4_text_runner_test.cpp)
  target_link_libraries(gemma4_text_runner_test PRIVATE superroc_gemma4)
  add_test(NAME gemma4_text_runner_test COMMAND gemma4_text_runner_test)
  set_tests_properties(gemma4_text_runner_test PROPERTIES
    LABELS "cpu;server;runner;gemma4")

  # What a Gemma 4 reply copies out of its conversation: fresh, restored,
  # cancelled and sampled turns.
  add_executable(copy_drafts_test tests/cli/copy_drafts_test.cpp)
  target_link_libraries(copy_drafts_test PRIVATE superroc_core)
  add_test(NAME copy_drafts_test COMMAND copy_drafts_test)
  set_tests_properties(copy_drafts_test PROPERTIES
    LABELS "cpu;server;gemma4")

  add_executable(generated_history_test tests/cli/generated_history_test.cpp)
  target_link_libraries(generated_history_test PRIVATE superroc_core)
  add_test(NAME generated_history_test COMMAND generated_history_test)
  set_tests_properties(generated_history_test PROPERTIES LABELS "cpu;server;api")

  add_executable(quote_tracker_test tests/cli/quote_tracker_test.cpp)
  target_link_libraries(quote_tracker_test PRIVATE superroc_core)
  add_test(NAME quote_tracker_test COMMAND quote_tracker_test)
  set_tests_properties(quote_tracker_test PROPERTIES LABELS "cpu;server;api")

  add_executable(thought_log_test tests/cli/thought_log_test.cpp)
  target_link_libraries(thought_log_test PRIVATE superroc_logging superroc_core)
  add_test(NAME thought_log_test COMMAND thought_log_test)
  set_tests_properties(thought_log_test PROPERTIES LABELS "cpu;server;trace")

  add_executable(trace_test tests/cli/trace_test.cpp)
  target_link_libraries(trace_test PRIVATE superroc_logging)
  add_test(NAME trace_test COMMAND trace_test)
  set_tests_properties(trace_test PROPERTIES LABELS "cpu;server;trace")

  add_executable(loom_runtime_test tests/cli/loom_runtime_test.cpp
    src/cli/serve/loom_runtime.cpp)
  target_link_libraries(loom_runtime_test PRIVATE superroc_core CURL::libcurl Threads::Threads)
  add_test(NAME loom_runtime_test COMMAND loom_runtime_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/loom_fake_worker.py)
  set_tests_properties(loom_runtime_test PROPERTIES LABELS "cpu;server;loom" TIMEOUT 30)

  # Every spelling of a thinking wish, on every endpoint and as a flag.
  add_executable(reasoning_wire_test tests/cli/reasoning_wire_test.cpp)
  target_link_libraries(reasoning_wire_test PRIVATE superroc_http)
  add_test(NAME reasoning_wire_test COMMAND reasoning_wire_test)
  set_tests_properties(reasoning_wire_test PROPERTIES
    LABELS "cpu;server;api;reasoning" TIMEOUT 60)
  add_executable(http_server_test tests/cli/http_server_test.cpp)
  target_link_libraries(http_server_test PRIVATE superroc_http)
  add_test(NAME http_server_test COMMAND http_server_test)
  set_tests_properties(http_server_test PROPERTIES LABELS "cpu;server;http" TIMEOUT 60)
  # The same test with the canonical cache switch on, so the /props field and
  # the request log line are covered in both modes.
  add_test(NAME http_server_test_canonical COMMAND http_server_test)
  set_tests_properties(http_server_test_canonical PROPERTIES LABELS "cpu;server;http" TIMEOUT 60
                       ENVIRONMENT "SUPERROC_CANONICAL_CACHE=1")
  # Every file of examples/orchestrator, run as a user would run it.
  add_executable(orchestrator_examples_test tests/cli/orchestrator_examples_test.cpp)
  target_link_libraries(orchestrator_examples_test PRIVATE superroc_http)
  add_test(NAME orchestrator_examples_test
    COMMAND orchestrator_examples_test ${CMAKE_CURRENT_SOURCE_DIR}/examples/orchestrator
      ${Python3_EXECUTABLE})
  set_tests_properties(orchestrator_examples_test PROPERTIES
    LABELS "cpu;server;api;subagents" TIMEOUT 60)
  # The line a refused start prints, and the rules for one warm-up retry.
  add_executable(warmup_refusal_test tests/cli/serve/warmup_refusal_test.cpp)
  add_test(NAME warmup_refusal_test COMMAND warmup_refusal_test)
  set_tests_properties(warmup_refusal_test PROPERTIES LABELS "cpu;server;loader")
  add_executable(gemma_thought_form_test tests/cli/serve/gemma_thought_form_test.cpp)
  target_link_libraries(gemma_thought_form_test PRIVATE superroc_core)
  add_test(NAME gemma_thought_form_test COMMAND gemma_thought_form_test)
  set_tests_properties(gemma_thought_form_test PROPERTIES LABELS "cpu;server;loader")
  # LFM2: pythonic tool-call parser unit test.
  add_executable(lfm2_tool_parse_test tests/cli/lfm2_tool_parse_test.cpp src/cli/serve/lfm2_tool_parse.cpp)
  target_link_libraries(lfm2_tool_parse_test PRIVATE superroc_core)
  add_test(NAME lfm2_tool_parse_test COMMAND lfm2_tool_parse_test)
  set_tests_properties(lfm2_tool_parse_test PROPERTIES LABELS "cpu;server;api")
  add_executable(audio_websocket_test tests/cli/audio_websocket_test.cpp)
  target_link_libraries(audio_websocket_test PRIVATE superroc_http)
  add_test(NAME audio_websocket_test COMMAND audio_websocket_test)
  set_tests_properties(audio_websocket_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)

  add_test(NAME serve_cli_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/serve_test.py
      $<TARGET_FILE:superroc>)
  set_tests_properties(serve_cli_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

  add_test(NAME npu_capability_probe_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/capability_probe_test.py)
  set_tests_properties(npu_capability_probe_test PROPERTIES
    LABELS "cpu;npu" TIMEOUT 30)

  add_test(NAME kernel_resources_parser_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/kernel_resources_test.py)
  set_tests_properties(kernel_resources_parser_test PROPERTIES
    LABELS "cpu;kernels" TIMEOUT 30)

  # The model-onboarding command against a stand-in server: no model, no GPU.
  add_test(NAME onboard_like_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/onboard_like_test.py)
  set_tests_properties(onboard_like_test PROPERTIES
    LABELS "cpu;cli" TIMEOUT 300)

  add_test(NAME compare_builds_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/compare_builds_test.py)
  set_tests_properties(compare_builds_test PROPERTIES
    LABELS "cpu;tools" TIMEOUT 60)

  add_test(NAME build_model_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/build_model_test.py)
  set_tests_properties(build_model_test PROPERTIES
    LABELS "cpu;cli" TIMEOUT 300)

  add_test(NAME check_docs_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_docs_test.py)
  set_tests_properties(check_docs_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME check_compatibility_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_check_compatibility.py)
  set_tests_properties(check_compatibility_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME check_dependencies_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_dependencies_test.py)
  add_test(NAME bundle_rocm_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/bundle_rocm_test.py)
  set_tests_properties(check_dependencies_test bundle_rocm_test PROPERTIES
    LABELS "cpu;tools" TIMEOUT 30)

  add_test(NAME check_pr_title_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_pr_title_test.py)
  set_tests_properties(check_pr_title_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME model_counts_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_model_counts.py)
  set_tests_properties(model_counts_test PROPERTIES LABELS "cpu;docs;tools" TIMEOUT 60)

  add_test(NAME quality_alloc_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/quality_alloc_test.py)
  set_tests_properties(quality_alloc_test PROPERTIES LABELS "cpu;tools;quality" TIMEOUT 60)
  add_test(NAME factory_sources_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_sources_test.py)
  set_tests_properties(factory_sources_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_handoff_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_handoff_test.py)
  set_tests_properties(factory_handoff_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_split_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_split_test.py)
  set_tests_properties(factory_split_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_verify_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_verify_test.py)
  set_tests_properties(factory_verify_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_fetch_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_fetch_test.py)
  set_tests_properties(factory_fetch_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_smoke_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_smoke_test.py)
  set_tests_properties(factory_smoke_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_tune_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_tune_test.py)
  # It compares speeds, so nothing else may run beside it.
  set_tests_properties(factory_tune_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 180 RUN_SERIAL TRUE)
  add_test(NAME factory_vision_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_vision_test.py)
  set_tests_properties(factory_vision_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 60)
  add_test(NAME factory_ready_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/factory_ready_test.py)
  set_tests_properties(factory_ready_test PROPERTIES LABELS "cpu;tools;factory" TIMEOUT 180)

  if(ENGINE_ENABLE_HIP)
    # A compiler update can make a kernel spill with no source change. Clang 23
    # increased the scratch of the Q8 prefill GEMM from 0 to 480 bytes. This
    # test fails if a kernel uses more scratch than the baseline allows. It
    # reads the code objects in the binary and does not use a GPU.
    get_filename_component(SUPERROC_HIP_BIN_DIR ${CMAKE_HIP_COMPILER} DIRECTORY)
    add_test(NAME kernel_resources_test
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-kernel-resources.py
        $<TARGET_FILE:superroc>
        --baseline ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/kernel-resources.json
        --bundler ${SUPERROC_HIP_BIN_DIR}/clang-offload-bundler)
    set_tests_properties(kernel_resources_test PROPERTIES
      LABELS "cpu;kernels" TIMEOUT 120)
  endif()

  add_subdirectory(tests/models/deepseek_v4_flash)
  add_subdirectory(tests/models/qwen38_flash_next)
  add_subdirectory(tests/models/nemochonk)
  add_subdirectory(tests/models/hy4_flash)

  # One contract for every chat family's system and developer messages. The
  # renderers are plain sources, so no engine library is needed for them.
  add_executable(chat_contract_test
    tests/models/chat_contract_test.cpp
    src/cli/serve/nanbeige_chat.cpp
    src/models/ling3/chat_template.cpp
    src/models/raon1/chat_template.cpp)
  target_link_libraries(chat_contract_test PRIVATE
    superroc_core superroc_gemma4 superroc_nemochonk)
  add_test(NAME chat_contract_test COMMAND chat_contract_test)
  set_tests_properties(chat_contract_test PROPERTIES
    LABELS "cpu;tokenization;chat_template")

  add_executable(maker_thinking_test tests/models/maker_thinking_test.cpp)
  target_link_libraries(maker_thinking_test PRIVATE
    superroc_core superroc_gemma4 superroc_nemochonk)
  target_compile_definitions(maker_thinking_test PRIVATE
    SUPERROC_MAKER_THINKING="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/maker_thinking/maker_thinking.json"
    SUPERROC_SERVER_DOCS="${CMAKE_CURRENT_SOURCE_DIR}/docs/SERVER.md")
  add_test(NAME maker_thinking_test COMMAND maker_thinking_test)
  set_tests_properties(maker_thinking_test PROPERTIES
    LABELS "cpu;tokenization;chat_template")

  if(ENGINE_ENABLE_HIP)
    add_executable(chat_template_hf_token_golden_test
      tests/models/chat_template_hf_token_golden_test.cpp)
    target_link_libraries(chat_template_hf_token_golden_test PRIVATE superroc_core)
    target_compile_definitions(chat_template_hf_token_golden_test PRIVATE
      SUPERROC_CHAT_TEMPLATE_HF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")
    add_test(NAME chat_template_hf_token_golden_test
      COMMAND chat_template_hf_token_golden_test)
    set_tests_properties(chat_template_hf_token_golden_test PROPERTIES
      ENVIRONMENT
        "SUPERROC_TEST_FIXTURES=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      LABELS "gpu;hip;tokenization;chat_template;qwen;external-model"
      SKIP_RETURN_CODE 77)
  endif()

  add_executable(continuation_cache_test
    tests/cli/continuation_cache_test.cpp
    src/cli/serve/continuation_cache.cpp)
  target_link_libraries(continuation_cache_test PRIVATE superroc_core superroc_logging)
  add_test(NAME continuation_cache_test COMMAND continuation_cache_test)
  set_tests_properties(continuation_cache_test PROPERTIES
    LABELS "cpu;server;cache;state;lifecycle")

  add_executable(component_text_cache_test
    tests/cli/component_text_cache_test.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/text_model_runner.cpp)
  target_link_libraries(component_text_cache_test PRIVATE superroc_cache_fake superroc_core superroc_logging)
  add_test(NAME component_text_cache_test COMMAND component_text_cache_test)
  set_tests_properties(component_text_cache_test PROPERTIES LABELS "cpu;server;cache;state;lifecycle")
  if (SUPERROC_ENABLE_SANITIZERS)
    # Under ASan the cache test runs for more than the default 600 s.
    set_tests_properties(component_text_cache_test PROPERTIES TIMEOUT 2400)
  endif()

  add_executable(text_model_runner_test
    tests/cli/text_model_runner_test.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
  src/cli/serve/text_model_runner.cpp)
  target_link_libraries(text_model_runner_test PRIVATE superroc_logging superroc_core superroc_cache_fake)
  add_test(NAME text_model_runner_test COMMAND text_model_runner_test)
  set_tests_properties(text_model_runner_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")
  # The late prompt checkpoint (SUPERROC_TAIL_CAPTURE) is read once per
  # process, so its pair plumbing runs as a second invocation.
  add_test(NAME text_model_runner_independent_cold_test
    COMMAND text_model_runner_test --independent-cold)
  set_tests_properties(text_model_runner_independent_cold_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")
  add_test(NAME text_model_runner_tail_capture_test
    COMMAND text_model_runner_test --tail-capture)
  set_tests_properties(text_model_runner_tail_capture_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")
  # The canonical cache switch (SUPERROC_CANONICAL_CACHE) is read once per
  # process too.
  add_test(NAME text_model_runner_canonical_cache_test
    COMMAND text_model_runner_test --canonical-cache)
  set_tests_properties(text_model_runner_canonical_cache_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")

  add_executable(continuation_disk_store_test
    tests/cli/continuation_disk_store_test.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
  src/cli/serve/text_model_runner.cpp
    src/cli/serve/continuation_cache.cpp)
  target_link_libraries(continuation_disk_store_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME continuation_disk_store_test
    COMMAND continuation_disk_store_test)
  set_tests_properties(continuation_disk_store_test PROPERTIES
    LABELS "cpu;server;cache;disk;state;lifecycle")

  add_executable(continuation_disk_store_v2_test
    tests/cli/continuation_disk_store_v2_test.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/text_model_runner.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/component_text_cache.cpp)
  target_link_libraries(continuation_disk_store_v2_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME continuation_disk_store_v2_test
    COMMAND continuation_disk_store_v2_test)
  set_tests_properties(continuation_disk_store_v2_test PROPERTIES
    LABELS "cpu;server;cache;disk;state;lifecycle")

  add_executable(continuation_disk_store_shared_test
    tests/cli/continuation_disk_store_shared_test.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/text_model_runner.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/component_text_cache.cpp)
  target_link_libraries(continuation_disk_store_shared_test PRIVATE superroc_logging superroc_core superroc_cache ${CMAKE_DL_LIBS})
  add_test(NAME continuation_disk_store_shared_test
    COMMAND continuation_disk_store_shared_test)
  set_tests_properties(continuation_disk_store_shared_test PROPERTIES
    LABELS "cpu;server;cache;disk;state;lifecycle")

  add_executable(logit_sampler_test tests/cli/logit_sampler_test.cpp)
  target_link_libraries(logit_sampler_test PRIVATE superroc_core)
  add_test(NAME logit_sampler_test COMMAND logit_sampler_test)
  set_tests_properties(logit_sampler_test PROPERTIES
    LABELS "cpu;server;sampling")

  add_executable(text_call_watch_test
    tests/cli/text_call_watch_test.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/text_model_runner.cpp
    src/cli/serve/text_generation_scheduler.cpp)
  target_link_libraries(text_call_watch_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME text_call_watch_test COMMAND text_call_watch_test)
  set_tests_properties(text_call_watch_test PROPERTIES
    LABELS "cpu;server;scheduler;tools")

  add_executable(text_generation_scheduler_test
    tests/cli/text_generation_scheduler_test.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
  src/cli/serve/text_model_runner.cpp
    src/cli/serve/text_generation_scheduler.cpp
    src/cli/serve/shutdown_signals.cpp)
  target_link_libraries(text_generation_scheduler_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME text_generation_scheduler_test
    COMMAND text_generation_scheduler_test)
  set_tests_properties(text_generation_scheduler_test PROPERTIES
    LABELS "cpu;server;scheduler;queue;state;lifecycle;cancellation")
  # The switches of a server with several sessions: shared turns are cut short
  # while other requests are admitted.
  add_test(NAME text_generation_scheduler_capped_turns_test
    COMMAND text_generation_scheduler_test)
  set_tests_properties(text_generation_scheduler_capped_turns_test PROPERTIES
    LABELS "cpu;server;scheduler"
    ENVIRONMENT "SUPERROC_SHARED_PREFILL=2;SUPERROC_BATCH_START_PAIR=1;SUPERROC_STREAM_RAMP=1;SUPERROC_STREAM_ADMISSION_CAP=2")

  add_executable(prompt_cli_test
    tests/cli/prompt_test.cpp
  )
  target_link_libraries(prompt_cli_test PRIVATE superroc_llm_cli)

  add_test(NAME prompt_cli_test COMMAND prompt_cli_test)
  set_tests_properties(prompt_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(bench_cli_test
    tests/cli/bench_test.cpp
  )
  target_link_libraries(bench_cli_test PRIVATE superroc_llm_cli)

  add_test(NAME bench_cli_test COMMAND bench_cli_test)
  set_tests_properties(bench_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(video_cli_test
    tests/cli/video_test.cpp
    src/cli/video/video.cpp
  )
  target_link_libraries(video_cli_test PRIVATE superroc_core)
  add_test(NAME video_cli_test COMMAND video_cli_test)
  set_tests_properties(video_cli_test PROPERTIES
    LABELS "cpu;server;cli;minimax-h3;quality")

  add_executable(video_jobs_test
    tests/cli/video_jobs_test.cpp
    src/cli/serve/video_jobs.cpp
  )
  target_link_libraries(video_jobs_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME video_jobs_test COMMAND video_jobs_test)
  set_tests_properties(video_jobs_test PROPERTIES
    LABELS "cpu;server;video;minimax-h3;queue;cancellation;quality")

  add_executable(video_api_test
    tests/cli/video_api_test.cpp
    src/cli/serve/video_api.cpp
    src/cli/serve/video_jobs.cpp
  )
  target_link_libraries(video_api_test PRIVATE superroc_logging superroc_core superroc_cache)
  add_test(NAME video_api_test COMMAND video_api_test)
  set_tests_properties(video_api_test PROPERTIES
    LABELS "cpu;server;api;video;minimax-h3;quality")

  add_test(NAME h3_profile_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_test.py)
  set_tests_properties(h3_profile_test PROPERTIES
    LABELS "cpu;profiling;video;minimax-h3;quality")

  add_test(NAME h3_preset_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_preset_quality_test.py)
  set_tests_properties(h3_preset_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality;video;audio")

  add_test(NAME h3_rng_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_rng_test.py)
  set_tests_properties(h3_rng_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality")

  add_test(NAME h3_latent_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_latent_quality_test.py)
  set_tests_properties(h3_latent_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality")

  add_test(NAME h3_cache_control_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_cache_control_test.py)
  set_tests_properties(h3_cache_control_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling")

  add_test(NAME h3_profile_report_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_report_test.py)
  set_tests_properties(h3_profile_report_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling")

  add_test(NAME serving_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/serving_bench_test.py)
  set_tests_properties(serving_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME functional_runner_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_runner.py)
  set_tests_properties(functional_runner_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_workloads_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_cache_workloads.py)
  set_tests_properties(cache_workloads_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_disk_faults_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/cache_disk_faults_test.py
      $<TARGET_FILE:cache_disk_faults>)
  # The servers it starts use the default disk cache (--cache-disk auto):
  # keep that cache in the build tree, never in the user's home.
  set_tests_properties(cache_disk_faults_test PROPERTIES LABELS "cpu;server;functional"
    ENVIRONMENT "XDG_CACHE_HOME=${CMAKE_CURRENT_BINARY_DIR}/test-cache")
  if (SUPERROC_ENABLE_SANITIZERS)
    # The test preloads the fault library into a Python that is not built
    # with ASan, which ASan refuses before the test starts.
    set_tests_properties(cache_disk_faults_test PROPERTIES DISABLED TRUE)
  endif()

  add_test(NAME speculative_corpus_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/speculative_corpus_test.py)
  set_tests_properties(speculative_corpus_test PROPERTIES
    LABELS "cpu;tools;benchmarks;speculative;ds4;qwen")

  add_test(NAME prof_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/prof_test.py)
  set_tests_properties(prof_test PROPERTIES
    LABELS "cpu;tools;profiling")

  add_executable(gpu_queues_test tests/diagnostics/gpu_queues_test.cpp)
  target_link_libraries(gpu_queues_test PRIVATE superroc_diagnostics)
  add_test(NAME gpu_queues_test COMMAND gpu_queues_test)
  set_tests_properties(gpu_queues_test PROPERTIES LABELS "cpu;diagnostics;serving")

  add_executable(bandwidth_test tests/diagnostics/bandwidth_test.cpp)
  target_compile_definitions(bandwidth_test PRIVATE TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(bandwidth_test PRIVATE superroc_diagnostics)

  add_test(NAME bandwidth_test COMMAND bandwidth_test)
  set_tests_properties(bandwidth_test PROPERTIES LABELS "cpu;diagnostics;bandwidth;bandwidth_schema;bandwidth_correctness")

  add_executable(system_inventory_test
    tests/diagnostics/system_inventory_test.cpp)
  target_link_libraries(system_inventory_test PRIVATE superroc_diagnostics)

  add_test(NAME system_inventory_test COMMAND system_inventory_test)
  set_tests_properties(system_inventory_test PROPERTIES
    LABELS "cpu;diagnostics;inventory")

  add_executable(allocation_benchmark_test
    tests/diagnostics/allocation_benchmark_test.cpp)
  target_compile_definitions(allocation_benchmark_test PRIVATE
    TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(allocation_benchmark_test PRIVATE superroc_diagnostics)
  add_test(NAME allocation_benchmark_test COMMAND allocation_benchmark_test)
  set_tests_properties(allocation_benchmark_test PROPERTIES
    LABELS "gpu;hip;gfx1151;diagnostics;allocation;opt-c091")

  add_executable(gguf_reader_test tests/core/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE superroc_core)

  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  set_tests_properties(gguf_reader_test PROPERTIES LABELS "cpu;core;gguf;model_config")

  add_executable(gguf_identity_test tests/core/gguf_identity_test.cpp)
  target_link_libraries(gguf_identity_test PRIVATE superroc_core)

  add_test(NAME gguf_identity_test COMMAND gguf_identity_test)
  set_tests_properties(gguf_identity_test PROPERTIES LABELS "cpu;core;gguf")

  add_executable(gguf_rocmfpx_repack_test
    tests/core/gguf_rocmfpx_repack_test.cpp)
  target_link_libraries(gguf_rocmfpx_repack_test PRIVATE superroc_core)

  add_test(NAME gguf_rocmfpx_repack_test COMMAND gguf_rocmfpx_repack_test)
  add_test(NAME gguf_step_set3_test COMMAND gguf_rocmfpx_repack_test steps3)
  set_tests_properties(gguf_rocmfpx_repack_test gguf_step_set3_test
    PROPERTIES LABELS "cpu;core;gguf")

  add_executable(gguf_qwen_moe_expert_repack_test
    tests/core/gguf_qwen_moe_expert_repack_test.cpp)
  target_link_libraries(gguf_qwen_moe_expert_repack_test PRIVATE superroc_core)

  add_test(NAME gguf_qwen_moe_expert_repack_test
    COMMAND gguf_qwen_moe_expert_repack_test)
  set_tests_properties(gguf_qwen_moe_expert_repack_test
    PROPERTIES LABELS "cpu;core;gguf")

  add_executable(gguf_convert_test tests/core/gguf_convert_test.cpp)
  target_link_libraries(gguf_convert_test PRIVATE superroc_core)

  add_test(NAME gguf_convert_test COMMAND gguf_convert_test)
  set_tests_properties(gguf_convert_test PROPERTIES LABELS "cpu;core;gguf")

  add_executable(minimax_h3_runtime_test
    tests/models/minimax_h3_runtime_test.cpp)
  target_link_libraries(minimax_h3_runtime_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_runtime_test COMMAND minimax_h3_runtime_test)
  set_tests_properties(minimax_h3_runtime_test PROPERTIES
    LABELS "cpu;models;minimax-h3;safetensors;residency;failure-injection")

  add_executable(qwen3_tts_loader_test
    tests/models/qwen3_tts/loader_test.cpp)
  target_link_libraries(qwen3_tts_loader_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_loader_test COMMAND qwen3_tts_loader_test)
  set_tests_properties(qwen3_tts_loader_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;loader;safetensors"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_audio_api_test
    tests/models/qwen3_tts/audio_api_test.cpp
    src/cli/serve/audio_tts_api.cpp
    src/cli/serve/tts_service.cpp)
  target_link_libraries(qwen3_tts_audio_api_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_audio_api_test COMMAND qwen3_tts_audio_api_test)
  set_tests_properties(qwen3_tts_audio_api_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;server;api;audio;quality")

  add_executable(qwen3_tts_audio_test
    tests/models/qwen3_tts/audio_test.cpp)
  target_link_libraries(qwen3_tts_audio_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_audio_test COMMAND qwen3_tts_audio_test)
  set_tests_properties(qwen3_tts_audio_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;audio;quality;resampling")

  add_executable(qwen3_tts_config_test
    tests/models/qwen3_tts/config_test.cpp)
  target_link_libraries(qwen3_tts_config_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_config_test COMMAND qwen3_tts_config_test)

  add_executable(qwen3_tts_tokenizer_test
    tests/models/qwen3_tts/tokenizer_test.cpp)
  target_link_libraries(qwen3_tts_tokenizer_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_tokenizer_test COMMAND qwen3_tts_tokenizer_test)
  set_tests_properties(qwen3_tts_tokenizer_test PROPERTIES
    LABELS "cpu;models;qwen3-tts" SKIP_RETURN_CODE 77)
  set_tests_properties(qwen3_tts_config_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;config;quality")

  add_executable(qwen3_tts_prompt_test
    tests/models/qwen3_tts/prompt_test.cpp)
  target_link_libraries(qwen3_tts_prompt_test PRIVATE superroc_qwen3_tts)
  add_test(NAME qwen3_tts_prompt_test COMMAND qwen3_tts_prompt_test)
  set_tests_properties(qwen3_tts_prompt_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;prompt;quality;exact")

  add_test(NAME qwen3_tts_reference_artifacts_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference/verify_artifacts.py
      --contract
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference_contract.json
      --artifacts
      ${CMAKE_CURRENT_SOURCE_DIR}/artifacts/qwen3_tts)
  set_tests_properties(qwen3_tts_reference_artifacts_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;reference;quality;exact"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_tokenizer_test
    tests/models/minimax_h3_tokenizer_test.cpp)
  target_link_libraries(minimax_h3_tokenizer_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_tokenizer_test COMMAND minimax_h3_tokenizer_test)
  set_tests_properties(minimax_h3_tokenizer_test PROPERTIES
    LABELS "cpu;models;minimax-h3;tokenizer;quality")

  add_executable(minimax_h3_sampling_test
    tests/models/minimax_h3_sampling_test.cpp)
  target_link_libraries(minimax_h3_sampling_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_sampling_test COMMAND minimax_h3_sampling_test)
  set_tests_properties(minimax_h3_sampling_test PROPERTIES
    LABELS "cpu;models;minimax-h3;layout;schedule;rng;quality")

  add_executable(minimax_h3_generation_test
    tests/models/minimax_h3_generation_test.cpp)
  target_link_libraries(minimax_h3_generation_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_generation_test
    COMMAND minimax_h3_generation_test)
  set_tests_properties(minimax_h3_generation_test PROPERTIES
    LABELS "cpu;models;minimax-h3;generation;cli;quality;cancellation")

  add_executable(minimax_h3_video_vae_test
    tests/models/minimax_h3_video_vae_test.cpp)
  target_link_libraries(minimax_h3_video_vae_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_video_vae_plan
    COMMAND minimax_h3_video_vae_test)
  set_tests_properties(minimax_h3_video_vae_plan PROPERTIES
    LABELS "cpu;models;minimax-h3;video;vae;tiling;chunking")

  add_executable(minimax_h3_media_test
    tests/models/minimax_h3_media_test.cpp)
  target_link_libraries(minimax_h3_media_test PRIVATE superroc_core)
  add_test(NAME minimax_h3_media_test COMMAND minimax_h3_media_test)
  set_tests_properties(minimax_h3_media_test PROPERTIES
    LABELS "cpu;models;minimax-h3;video;audio;ffmpeg;mux;quality"
    SKIP_RETURN_CODE 77)

  add_executable(ggml_dequant_test tests/core/ggml_dequant_test.cpp)
  target_link_libraries(ggml_dequant_test PRIVATE superroc_core)

  add_test(NAME ggml_dequant_test COMMAND ggml_dequant_test)
  set_tests_properties(ggml_dequant_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(packed16_test tests/core/packed16_test.cpp)
  target_link_libraries(packed16_test PRIVATE superroc_core)
  add_test(NAME packed16_test COMMAND packed16_test)
  set_tests_properties(packed16_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(rocmfp4_oracle_test tests/core/rocmfp4_oracle_test.cpp)
  target_link_libraries(rocmfp4_oracle_test PRIVATE superroc_core)

  add_executable(fp4_steps_test tests/core/fp4_steps_test.cpp)
  target_link_libraries(fp4_steps_test PRIVATE superroc_core)
  add_executable(fp5_block_test tests/core/fp5_block_test.cpp)
  target_link_libraries(fp5_block_test PRIVATE superroc_core)

  add_executable(glimmer_g1_test tests/models/glimmer/glimmer_g1_test.cpp)  # GLIMMER
  target_link_libraries(glimmer_g1_test PRIVATE superroc_core)
  add_test(NAME glimmer_g1_test COMMAND glimmer_g1_test)
  set_tests_properties(glimmer_g1_test PROPERTIES
    LABELS "cpu;models;glimmer;external-model"
    SKIP_RETURN_CODE 77)
  add_executable(lfm2_config_test tests/models/lfm2/lfm2_config_test.cpp)  # LFM2
  target_link_libraries(lfm2_config_test PRIVATE superroc_core)  # LFM2
  add_test(NAME lfm2_config_test COMMAND lfm2_config_test)  # LFM2
  set_tests_properties(lfm2_config_test PROPERTIES  # LFM2
    LABELS "cpu;models;lfm2;external-model"  # LFM2
    SKIP_RETURN_CODE 77)  # LFM2
  add_executable(lfm2_stock_bind_test tests/models/lfm2/lfm2_stock_bind_test.cpp)
  target_link_libraries(lfm2_stock_bind_test PRIVATE superroc_core)
  add_test(NAME lfm2_stock_bind_test COMMAND lfm2_stock_bind_test)
  set_tests_properties(lfm2_stock_bind_test PROPERTIES LABELS "cpu;models;lfm2")
  if (ENGINE_ENABLE_HIP)
    add_executable(lfm2_verify_test tests/models/lfm2/lfm2_verify_test.cpp)  # LFM2
    target_link_libraries(lfm2_verify_test PRIVATE superroc_core)  # LFM2
    add_test(NAME lfm2_verify_test COMMAND lfm2_verify_test)  # LFM2
    set_tests_properties(lfm2_verify_test PROPERTIES  # LFM2
      LABELS "gpu;models;lfm2;external-model"  # LFM2
      SKIP_RETURN_CODE 77)  # LFM2
    add_executable(lfm2_inpass_checkpoint_test tests/models/lfm2/lfm2_inpass_checkpoint_test.cpp)  # LFM2
    target_link_libraries(lfm2_inpass_checkpoint_test PRIVATE superroc_core)  # LFM2
    add_test(NAME lfm2_inpass_checkpoint_test COMMAND lfm2_inpass_checkpoint_test)  # LFM2
    set_tests_properties(lfm2_inpass_checkpoint_test PROPERTIES  # LFM2
      LABELS "gpu;models;lfm2;external-model"  # LFM2
      SKIP_RETURN_CODE 77)  # LFM2
    add_executable(flint_verify_test tests/models/flint/flint_verify_test.cpp)
    target_link_libraries(flint_verify_test PRIVATE superroc_core)
    add_test(NAME flint_verify_test COMMAND flint_verify_test)
    set_tests_properties(flint_verify_test PROPERTIES
      LABELS "gpu;models;flint;external-model"
      SKIP_RETURN_CODE 77)
  endif ()
  add_test(NAME rocmfp4_oracle_test COMMAND rocmfp4_oracle_test)
  set_tests_properties(rocmfp4_oracle_test PROPERTIES LABELS "cpu;core;quant")
  add_test(NAME fp4_steps_test COMMAND fp4_steps_test)
  set_tests_properties(fp4_steps_test PROPERTIES LABELS "cpu;core;quant")
  add_test(NAME fp5_block_test COMMAND fp5_block_test)
  set_tests_properties(fp5_block_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(kat_bind_test tests/models/qwen/kat_bind_test.cpp)  # KAT:
  target_link_libraries(kat_bind_test PRIVATE superroc_core)
  add_test(NAME kat_bind_test COMMAND kat_bind_test)
  set_tests_properties(kat_bind_test PROPERTIES LABELS "cpu;models;qwen;kat"
    SKIP_RETURN_CODE 77)

  add_executable(kat_bf16_slice_test tests/models/qwen/kat_bf16_slice_test.cpp)  # KAT:
  target_link_libraries(kat_bf16_slice_test PRIVATE superroc_core)
  add_test(NAME kat_bf16_slice_test COMMAND kat_bf16_slice_test)
  set_tests_properties(kat_bf16_slice_test PROPERTIES LABELS "cpu;models;qwen;kat")

  add_executable(kat_moe_oracle_test tests/models/qwen/kat_moe_oracle_test.cpp)  # KAT:
  target_link_libraries(kat_moe_oracle_test PRIVATE superroc_core)
  add_test(NAME kat_moe_oracle_test COMMAND kat_moe_oracle_test)
  set_tests_properties(kat_moe_oracle_test PROPERTIES LABELS "cpu;models;qwen;kat"
    SKIP_RETURN_CODE 77)

  add_executable(kat_mtp_pmin_test tests/models/qwen/kat_mtp_pmin_test.cpp)  # KAT-MTP:
  target_link_libraries(kat_mtp_pmin_test PRIVATE superroc_core)
  add_test(NAME kat_mtp_pmin_test COMMAND kat_mtp_pmin_test)
  set_tests_properties(kat_mtp_pmin_test PROPERTIES LABELS "cpu;models;qwen;kat")

  add_executable(kat_mtp_sampled_row_test tests/models/qwen/kat_mtp_sampled_row_test.cpp)  # KAT-MTP:
  target_link_libraries(kat_mtp_sampled_row_test PRIVATE superroc_core)
  add_test(NAME kat_mtp_sampled_row_test COMMAND kat_mtp_sampled_row_test)
  set_tests_properties(kat_mtp_sampled_row_test PROPERTIES LABELS "cpu;models;qwen;kat")

  # KAT-MTP F2: the load-time type gate for the embedded nextn block.
  add_executable(kat_mtp_types_test tests/models/qwen/kat_mtp_types_test.cpp)
  target_link_libraries(kat_mtp_types_test PRIVATE superroc_core)
  add_test(NAME kat_mtp_types_test COMMAND kat_mtp_types_test)
  set_tests_properties(kat_mtp_types_test PROPERTIES LABELS "cpu;models;qwen;kat")

  # (manual-run). The GPU-side FP4 GEMV check needs a live ROCm
  # device, so it is deliberately NOT part of the default CTest suite. Build
  # and run it explicitly on a GPU box:
  #   cmake --build <build> --target rocmfp4_gpu_gemv_test
  #   <build>/rocmfp4_gpu_gemv_test
  if (ENGINE_ENABLE_HIP)
    add_executable(rocmfp4_gpu_gemv_test tests/core/rocmfp4_gpu_gemv_test.cpp)
    set_source_files_properties(tests/core/rocmfp4_gpu_gemv_test.cpp
                                PROPERTIES LANGUAGE HIP)
    target_link_libraries(rocmfp4_gpu_gemv_test PRIVATE superroc_core)

    add_executable(kat_moe_route_test tests/models/qwen/hip/kat_moe_route_test.hip)  # KAT:
    target_link_libraries(kat_moe_route_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/kat_moe_route_test.hip
      TARGET_DIRECTORY kat_moe_route_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME kat_moe_route_test COMMAND kat_moe_route_test)
    set_tests_properties(kat_moe_route_test PROPERTIES LABELS "gpu;models;qwen;kat"
      SKIP_RETURN_CODE 77)

    add_executable(kat_moe_ffn_test tests/models/qwen/hip/kat_moe_ffn_test.hip)  # KAT:
    target_link_libraries(kat_moe_ffn_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/kat_moe_ffn_test.hip
      TARGET_DIRECTORY kat_moe_ffn_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME kat_moe_ffn_test COMMAND kat_moe_ffn_test)
    set_tests_properties(kat_moe_ffn_test PROPERTIES LABELS "gpu;models;qwen;kat"
      SKIP_RETURN_CODE 77)

    # A model's own output head, full and in two stages, on its own inputs:
    # speed, rows computed, and the bound's error model. Built by name.
    add_executable(split_head_bench EXCLUDE_FROM_ALL
      tools/bench/split_head_bench.hip)
    set_source_files_properties(tools/bench/split_head_bench.hip
      TARGET_DIRECTORY split_head_bench PROPERTIES LANGUAGE HIP)
    target_link_libraries(split_head_bench PRIVATE superroc_core
      superroc_nemochonk_kernels superroc_gemma4_gpu)

    add_executable(split_head_test tests/core/split_head_test.hip)
    set_source_files_properties(tests/core/split_head_test.hip
      TARGET_DIRECTORY split_head_test PROPERTIES LANGUAGE HIP)
    target_link_libraries(split_head_test PRIVATE superroc_core)
    add_test(NAME core.split_head COMMAND split_head_test)
    set_tests_properties(core.split_head PROPERTIES LABELS "hip;gpu;gfx1151")

    add_executable(glimmer_split_head_test tests/core/glimmer_split_head_test.hip)
    set_source_files_properties(tests/core/glimmer_split_head_test.hip
      TARGET_DIRECTORY glimmer_split_head_test PROPERTIES LANGUAGE HIP)
    target_link_libraries(glimmer_split_head_test PRIVATE superroc_core)
    add_test(NAME core.glimmer_split_head COMMAND glimmer_split_head_test)
    set_tests_properties(core.glimmer_split_head PROPERTIES LABELS "hip;gpu;gfx1151")

    add_executable(prompt_router_test tests/core/prompt_router_test.hip)
    set_source_files_properties(tests/core/prompt_router_test.hip
      TARGET_DIRECTORY prompt_router_test PROPERTIES LANGUAGE HIP)
    target_link_libraries(prompt_router_test PRIVATE superroc_core)
    add_test(NAME core.prompt_router COMMAND prompt_router_test)
    set_tests_properties(core.prompt_router PROPERTIES LABELS "hip;gpu;gfx1151"
      SKIP_RETURN_CODE 77)

    # The BF16 multiply's numbers against the CPU for every shape in use.
    add_executable(bf16_gemm_values_test
      tests/models/qwen/hip/bf16_gemm_values_test.cpp)
    target_link_libraries(bf16_gemm_values_test PRIVATE superroc_core hip::host)
    add_test(NAME bf16_gemm_values_test COMMAND bf16_gemm_values_test)
    set_tests_properties(bf16_gemm_values_test PROPERTIES
      LABELS "gpu;models;qwen" SKIP_RETURN_CODE 77)

    # Image encoder rows of a real image file; its paths come from the environment.
    add_executable(qwen_vision_rows_test
      tests/models/qwen/hip/qwen_vision_rows_test.cpp)
    target_link_libraries(qwen_vision_rows_test PRIVATE superroc_core hip::host)
    add_test(NAME qwen_vision_rows_test COMMAND qwen_vision_rows_test)
    set_tests_properties(qwen_vision_rows_test PROPERTIES
      LABELS "gpu;models;qwen;external-model" SKIP_RETURN_CODE 77)

    # The F16 routed-expert route's overflow guard, on synthetic experts.
    add_executable(moe_f16_guard_test tests/models/qwen/hip/moe_f16_guard_test.hip)
    target_link_libraries(moe_f16_guard_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/moe_f16_guard_test.hip
      TARGET_DIRECTORY moe_f16_guard_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME moe_f16_guard_test COMMAND moe_f16_guard_test)
    add_test(NAME moe_f16_guard_off_test COMMAND moe_f16_guard_test off)
    set_tests_properties(moe_f16_guard_test moe_f16_guard_off_test
      PROPERTIES LABELS "gpu;models;qwen")
    set_tests_properties(moe_f16_guard_off_test
      PROPERTIES ENVIRONMENT "SUPERROC_MOE_F16_GUARD=0")

    # The prompt route's name in the identity of saved conversations.
    add_executable(moe_prompt_route_test tests/models/qwen/moe_prompt_route_test.cpp)
    target_link_libraries(moe_prompt_route_test PRIVATE superroc_core)
    foreach(mode off experts mixers both)
      add_test(NAME moe_prompt_route_${mode}_test COMMAND moe_prompt_route_test ${mode})
      set_tests_properties(moe_prompt_route_${mode}_test PROPERTIES LABELS "cpu;models;qwen")
    endforeach()

    add_executable(mtp_prime_route_test tests/models/qwen/hip/mtp_prime_route_test.hip)
    target_link_libraries(mtp_prime_route_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/mtp_prime_route_test.hip
      TARGET_DIRECTORY mtp_prime_route_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME mtp_prime_route_test COMMAND mtp_prime_route_test)
    set_tests_properties(mtp_prime_route_test PROPERTIES LABELS "gpu;models;qwen")

    # FP4 slot ownership (two-stream interleave, exhaustion, zero-alloc).
    add_executable(fp4_slot_owner_test tests/core/rocm_fp4/fp4_slot_owner_test.cpp)
    target_link_libraries(fp4_slot_owner_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_slot_owner_test.cpp
      TARGET_DIRECTORY fp4_slot_owner_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_slot_owner_test COMMAND fp4_slot_owner_test)
    set_tests_properties(fp4_slot_owner_test PROPERTIES LABELS "gpu;core;rocm_fp4")

    # Inkling MoE: merged gate_up + SITU expert FFN (bit-identity batch gate,
    # CPU-oracle gates, timing). SKIPs (77) unless SUPERROC_INK_FP4_GGUF +
    # SUPERROC_INK_FP4FAST_GGUF name the two ROCmFP4 files.
    add_executable(fp4_situ_expert_test tests/core/rocm_fp4/fp4_situ_expert_test.cpp)
    target_link_libraries(fp4_situ_expert_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_situ_expert_test.cpp
      TARGET_DIRECTORY fp4_situ_expert_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_situ_expert_test COMMAND fp4_situ_expert_test)
    set_tests_properties(fp4_situ_expert_test PROPERTIES
      LABELS "gpu;core;rocm_fp4"
      SKIP_RETURN_CODE 77)

    # Inkver union SITU: distinct-expert MoE, bit-identity vs batch_situ and
    # per-row situ on synthetic weights (no model file), plus timing.
    add_executable(fp4_situ_union_test tests/core/rocm_fp4/fp4_situ_union_test.cpp)
    target_link_libraries(fp4_situ_union_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_situ_union_test.cpp
      TARGET_DIRECTORY fp4_situ_union_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_situ_union_test COMMAND fp4_situ_union_test)
    set_tests_properties(fp4_situ_union_test PROPERTIES
      LABELS "gpu;core;rocm_fp4")

    # Inkling dense shapes across Fp4DenseF16 tiles (no model file):
    # memcmp each tile vs today's choice + 20-launch hipEvent timing.
    add_executable(fp4_dense_inktile_test tests/core/rocm_fp4/fp4_dense_inktile_test.cpp)
    target_link_libraries(fp4_dense_inktile_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_dense_inktile_test.cpp
      TARGET_DIRECTORY fp4_dense_inktile_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_dense_inktile_test COMMAND fp4_dense_inktile_test)
    set_tests_properties(fp4_dense_inktile_test PROPERTIES
      LABELS "gpu;core;rocm_fp4")

    add_executable(fp4_regw_test tests/core/rocm_fp4/fp4_regw_test.cpp)
    target_link_libraries(fp4_regw_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_regw_test.cpp
      TARGET_DIRECTORY fp4_regw_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_regw_test COMMAND fp4_regw_test)
    set_tests_properties(fp4_regw_test PROPERTIES
      LABELS "gpu;core;rocm_fp4")
    # The same shapes with two row tiles in a group (SUPERROC_FP4_DOWN_PAIRS).
    add_test(NAME fp4_regw_pairs_test COMMAND fp4_regw_test pairs)
    set_tests_properties(fp4_regw_pairs_test PROPERTIES
      LABELS "gpu;core;rocm_fp4")

    add_executable(fp4_short_rows_test tests/core/rocm_fp4/fp4_short_rows_test.cpp)
    target_link_libraries(fp4_short_rows_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_short_rows_test.cpp
      TARGET_DIRECTORY fp4_short_rows_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_short_rows_test COMMAND fp4_short_rows_test)
    set_tests_properties(fp4_short_rows_test PROPERTIES
      LABELS "gpu;core;rocm_fp4")

    # Dense matrices in 5-bit blocks: replies and prompts against the host.
    foreach(form IN ITEMS rows gemm)
      add_executable(fp5_dense_${form}_test
        tests/core/rocm_fp4/fp5_dense_${form}_test.cpp)
      target_link_libraries(fp5_dense_${form}_test PRIVATE superroc_core)
      set_source_files_properties(
        tests/core/rocm_fp4/fp5_dense_${form}_test.cpp
        TARGET_DIRECTORY fp5_dense_${form}_test
        PROPERTIES LANGUAGE HIP)
      add_test(NAME fp5_dense_${form}_test COMMAND fp5_dense_${form}_test)
      set_tests_properties(fp5_dense_${form}_test PROPERTIES
        LABELS "gpu;core;rocm_fp4")
    endforeach()

    # Rows-per-wave gate/down variants vs defaults (bit-identity + timing), one
    # form per start: not a test of its own, the files it writes are compared.
    add_executable(fp4_situ_variant_test tests/core/rocm_fp4/fp4_situ_variant_test.cpp)
    target_link_libraries(fp4_situ_variant_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_situ_variant_test.cpp
      TARGET_DIRECTORY fp4_situ_variant_test
      PROPERTIES LANGUAGE HIP)

    # Per-slot experts decode bandwidth driver (no gates, timing only).
    add_executable(fp4_expert_percall_bw_test tests/core/rocm_fp4/fp4_expert_percall_bw_test.cpp)
    target_link_libraries(fp4_expert_percall_bw_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_expert_percall_bw_test.cpp
      TARGET_DIRECTORY fp4_expert_percall_bw_test
      PROPERTIES LANGUAGE HIP)

    # Step 1: DRAM ceiling bench over a rotating 1 GiB set (no model needed).
    add_executable(read_bandwidth_bench tests/core/rocm_fp4/read_bandwidth_bench.cpp)
    target_link_libraries(read_bandwidth_bench PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/read_bandwidth_bench.cpp
      TARGET_DIRECTORY read_bandwidth_bench
      PROPERTIES LANGUAGE HIP)
    add_test(NAME read_bandwidth_bench COMMAND read_bandwidth_bench)
    set_tests_properties(read_bandwidth_bench PROPERTIES
      LABELS "bench;core;rocm_fp4"
      SKIP_RETURN_CODE 77)

    # 64-token grouped GEMM bit-identity gate.
    add_executable(fp4_grp64_test tests/core/rocm_fp4/fp4_grp64_test.cpp)
    target_link_libraries(fp4_grp64_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_grp64_test.cpp
      TARGET_DIRECTORY fp4_grp64_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_grp64_test COMMAND fp4_grp64_test)
    set_tests_properties(fp4_grp64_test PROPERTIES LABELS "gpu;core;rocm_fp4")

    # 32k multi-block grouper bit-identity gate.
    add_executable(fp4_moe_group32k_test tests/core/rocm_fp4/fp4_moe_group32k_test.cpp)
    target_link_libraries(fp4_moe_group32k_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_moe_group32k_test.cpp
      TARGET_DIRECTORY fp4_moe_group32k_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_moe_group32k_test COMMAND fp4_moe_group32k_test)
    set_tests_properties(fp4_moe_group32k_test PROPERTIES LABELS "gpu;core;rocm_fp4")

    # Super Roc QVO: verify_m_xq reuses the held Q8 copy bit-identically and refuses another x/m/k.
    add_executable(fp4_verify_xq_test tests/core/rocm_fp4/fp4_verify_xq_test.cpp)
    target_link_libraries(fp4_verify_xq_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/fp4_verify_xq_test.cpp
      TARGET_DIRECTORY fp4_verify_xq_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME fp4_verify_xq_test COMMAND fp4_verify_xq_test)
    set_tests_properties(fp4_verify_xq_test PROPERTIES LABELS "gpu;core;rocm_fp4")

    # Super Roc Q8 list: the five F2 input projections (and attn_output) in
    # one launch when they are Q8_0, against a host double reference.
    add_executable(q8_verify_list_test tests/core/rocm_fp4/q8_verify_list_test.cpp)
    target_link_libraries(q8_verify_list_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/core/rocm_fp4/q8_verify_list_test.cpp
      TARGET_DIRECTORY q8_verify_list_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME q8_verify_list_test COMMAND q8_verify_list_test)
    set_tests_properties(q8_verify_list_test PROPERTIES LABELS "gpu;core;rocm_fp4")

    # The alias wiring through the real serve path (one
    # KAT+MTP request). The script SKIPs (77) unless SUPERROC_FP4_TEST_KAT_MODEL
    # names a model file; a dropped serve registration fails it.
    add_test(NAME fp4_slot_alias_serve
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/rocm_fp4/fp4_slot_alias_serve.sh $<TARGET_FILE:superroc>)
    set_tests_properties(fp4_slot_alias_serve PROPERTIES
      LABELS "gpu;core;rocm_fp4;serve"
      SKIP_RETURN_CODE 77
      TIMEOUT 600)

    # KAT-MTP: bit-exact KV pack (LaunchKatMtpWriteKv == WriteKVCacheKernel).
    add_executable(kat_mtp_writekv_test tests/models/qwen/hip/kat_mtp_writekv_test.hip)
    target_link_libraries(kat_mtp_writekv_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/kat_mtp_writekv_test.hip
      TARGET_DIRECTORY kat_mtp_writekv_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME kat_mtp_writekv_test COMMAND kat_mtp_writekv_test)
    set_tests_properties(kat_mtp_writekv_test PROPERTIES LABELS "gpu;models;qwen;kat")

    # Sessions that draft together propose what each proposes alone.
    add_executable(mtp_batch_draft_test
      tests/models/qwen/hip/mtp_batch_draft_test.cpp)
    target_link_libraries(mtp_batch_draft_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/mtp_batch_draft_test.cpp
      TARGET_DIRECTORY mtp_batch_draft_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME mtp_batch_draft_test COMMAND mtp_batch_draft_test)
    set_tests_properties(mtp_batch_draft_test PROPERTIES
      LABELS "gpu;models;qwen;kat" SKIP_RETURN_CODE 77 TIMEOUT 600)

    # The two-stage output head against the whole one, on a model file.
    add_executable(qwen_two_stage_head_model_test
      tests/models/qwen/hip/two_stage_head_model_test.cpp)
    target_link_libraries(qwen_two_stage_head_model_test PRIVATE superroc_core)
    add_test(NAME qwen_two_stage_head_model_test
      COMMAND qwen_two_stage_head_model_test)
    set_tests_properties(qwen_two_stage_head_model_test PROPERTIES
      LABELS "gpu;models;qwen;external-model" SKIP_RETURN_CODE 77 TIMEOUT 600)
    # The pair of prompt pieces against the pass on its own, on a model file.
    add_executable(qwen_prompt_pair_model_test
      tests/models/qwen/hip/prompt_pair_model_test.cpp)
    target_link_libraries(qwen_prompt_pair_model_test PRIVATE superroc_core)
    add_test(NAME qwen_prompt_pair_model_test
      COMMAND qwen_prompt_pair_model_test)
    set_tests_properties(qwen_prompt_pair_model_test PROPERTIES
      LABELS "gpu;models;qwen;prefill;external-model" SKIP_RETURN_CODE 77
      TIMEOUT 600)
    # Its draws and the device's against the exact probabilities.
    add_executable(qwen_draw_odds_test
      tests/models/qwen/hip/draw_odds_test.hip)
    target_link_libraries(qwen_draw_odds_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/draw_odds_test.hip
      TARGET_DIRECTORY qwen_draw_odds_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME qwen_draw_odds_test COMMAND qwen_draw_odds_test)
    set_tests_properties(qwen_draw_odds_test PROPERTIES
      LABELS "gpu;models;qwen" TIMEOUT 600)

    # Super Roc QKS: the Qwen fp16 KV store saturates instead of overflowing.
    add_executable(qwen_kv_f16_test tests/models/qwen/hip/qwen_kv_f16_test.hip)
    target_link_libraries(qwen_kv_f16_test PRIVATE superroc_core)
    set_source_files_properties(
      tests/models/qwen/hip/qwen_kv_f16_test.hip
      TARGET_DIRECTORY qwen_kv_f16_test
      PROPERTIES LANGUAGE HIP)
    add_test(NAME qwen_kv_f16_test COMMAND qwen_kv_f16_test)
    set_tests_properties(qwen_kv_f16_test PROPERTIES LABELS "gpu;models;qwen")
  endif ()

  add_executable(ggml_gemm_parity_test tests/core/ggml_gemm_parity_test.cpp)
  target_link_libraries(ggml_gemm_parity_test PRIVATE superroc_core)

  add_test(NAME ggml_gemm_parity_test COMMAND ggml_gemm_parity_test)
  set_tests_properties(ggml_gemm_parity_test PROPERTIES LABELS "cpu;core;quant")

  # Field order of the quantized block structs against the raw bytes.
  add_executable(ggml_block_layout_parity_test
    tests/core/ggml_block_layout_parity_test.cpp)
  target_link_libraries(ggml_block_layout_parity_test PRIVATE superroc_core)
  add_test(NAME ggml_block_layout_parity_test
    COMMAND ggml_block_layout_parity_test)
  set_tests_properties(ggml_block_layout_parity_test PROPERTIES
    LABELS "cpu;core;quant")

  # superroc-quant tool tests. The quantizer and kv_swap are standalone
  # C++17 tools with no engine dependency, so these tests are standalone too:
  #   superroc_quant_stream_test — the streaming GGUF writer (layout + pinned
  #     sha256 on a fixed-payload fixture, and determinism through the real
  #     superroc-quant binary);
  #   kv_swap_test — the kv_swap success case, --no-provenance, and five
  #     refusal cases that must write no output.
  add_executable(superroc_quant_stream_test tests/tools/superroc_quant_stream_test.cpp)
  target_include_directories(superroc_quant_stream_test PRIVATE tools/superroc-quant)
  target_compile_features(superroc_quant_stream_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_stream_test
    COMMAND superroc_quant_stream_test $<TARGET_FILE:superroc-quant>)
  set_tests_properties(superroc_quant_stream_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;streaming")

  # superroc-quant v0.5 rules test: rule matching, protect
  # files, fork head flags, census, and manifest, through the real binary.
  add_executable(superroc_quant_rules_test tests/tools/superroc_quant_rules_test.cpp)
  target_include_directories(superroc_quant_rules_test PRIVATE tools/superroc-quant)
  target_compile_features(superroc_quant_rules_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_rules_test
    COMMAND superroc_quant_rules_test $<TARGET_FILE:superroc-quant>)
  set_tests_properties(superroc_quant_rules_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;rules")

  # superroc-quant steps-2 test: the 130/131 encoder against a plain
  # reference search, the zeros row, the decode-error comparison, and --steps.
  add_executable(superroc_quant_steps2_test tests/tools/superroc_quant_steps2_test.cpp)
  target_include_directories(superroc_quant_steps2_test PRIVATE tools/superroc-quant ${CMAKE_SOURCE_DIR})
  target_compile_features(superroc_quant_steps2_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_steps2_test
    COMMAND superroc_quant_steps2_test $<TARGET_FILE:superroc-quant>)
  set_tests_properties(superroc_quant_steps2_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;steps2")

  # superroc-quant v0.9 failure test: pool error
  # callback and the (a)-(f) failure paths through the real binary.
  #
  # The two compile lines: the shipped tool is built WITHOUT the failure hook
  # (add_executable(superroc-quant ...) above, no SUPERROC_QUANT_TEST_HOOKS), and a
  # separate test-only target builds the SAME source WITH the hook -- part (b)
  # drives a genuine mid-encode worker failure through it. The hook macro is
  # #ifdef'd out of the shipped tool (grep the shipped binary for the hook
  # string and it is absent).
  add_executable(superroc-quant-testhooks tools/superroc-quant/superroc_quant_main.cpp)
  target_include_directories(superroc-quant-testhooks PRIVATE tools/superroc-quant)
  target_compile_features(superroc-quant-testhooks PRIVATE cxx_std_17)
  target_compile_definitions(superroc-quant-testhooks PRIVATE
    SUPERROC_QUANT_TEST_HOOKS=1)

  add_executable(superroc_quant_failure_test tests/tools/superroc_quant_failure_test.cpp)
  target_include_directories(superroc_quant_failure_test PRIVATE tools/superroc-quant)
  target_compile_features(superroc_quant_failure_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_failure_test
    COMMAND superroc_quant_failure_test $<TARGET_FILE:superroc-quant>
            $<TARGET_FILE:superroc-quant-testhooks>)
  set_tests_properties(superroc_quant_failure_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;failure")

  add_executable(superroc_quant_lora_test tests/tools/superroc_quant_lora_test.cpp)
  target_include_directories(superroc_quant_lora_test PRIVATE tools/superroc-quant)
  target_compile_features(superroc_quant_lora_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_lora_test
    COMMAND superroc_quant_lora_test $<TARGET_FILE:superroc-quant>)
  set_tests_properties(superroc_quant_lora_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;lora")

  # superroc-quant requantize test: Q8_0 sources are read back and encoded
  # again under --allow-requantize; other quantized sources are refused.
  add_executable(superroc_quant_requant_test tests/tools/superroc_quant_requant_test.cpp)
  target_include_directories(superroc_quant_requant_test PRIVATE tools/superroc-quant)
  target_compile_features(superroc_quant_requant_test PRIVATE cxx_std_17)
  add_test(NAME superroc_quant_requant_test
    COMMAND superroc_quant_requant_test $<TARGET_FILE:superroc-quant>)
  set_tests_properties(superroc_quant_requant_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;requant")

  add_executable(scale_search_test tests/tools/scale_search_test.cpp)
  target_include_directories(scale_search_test PRIVATE tools/superroc-quant)
  target_compile_features(scale_search_test PRIVATE cxx_std_20)
  add_test(NAME scale_search_test COMMAND scale_search_test)
  set_tests_properties(scale_search_test PROPERTIES LABELS "cpu")

  add_executable(kv_swap_test tests/tools/kv_swap_test.cpp)
  target_include_directories(kv_swap_test PRIVATE tools/superroc-quant)
  target_compile_features(kv_swap_test PRIVATE cxx_std_17)
  add_test(NAME kv_swap_test COMMAND kv_swap_test $<TARGET_FILE:kv_swap>)
  set_tests_properties(kv_swap_test PROPERTIES
    LABELS "cpu;tools;superroc-quant;kv-swap")

  # stock_header_check -- loader bind check for stock headers, no GPU and no
  # weight reads (headers carry empty weight data). Built by name only, not
  # a ctest: it needs the header files, which live outside the tree.
  add_executable(stock_header_check tests/tools/stock_header_check.cpp)
  target_link_libraries(stock_header_check PRIVATE superroc_core
    superroc_qwen38_flash_next superroc_gemma4 superroc_nemochonk)

  add_executable(draft_route_test tests/core/speculative/draft_route_test.cpp)
  target_include_directories(draft_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(draft_route_test PRIVATE cxx_std_20)
  add_test(NAME draft_route_test COMMAND draft_route_test)
  set_tests_properties(draft_route_test PROPERTIES LABELS "cpu;speculative")

  add_executable(draft_capability_test tests/core/speculative/draft_capability_test.cpp)
  target_include_directories(draft_capability_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(draft_capability_test PRIVATE cxx_std_20)
  add_test(NAME draft_capability_test COMMAND draft_capability_test)
  set_tests_properties(draft_capability_test PROPERTIES LABELS "cpu;speculative")
  add_executable(wide_check_test tests/core/speculative/wide_check_test.cpp)
  target_include_directories(wide_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(wide_check_test PRIVATE cxx_std_20)
  add_test(NAME wide_check_test COMMAND wide_check_test)
  set_tests_properties(wide_check_test PROPERTIES LABELS "cpu;speculative")

  add_executable(strict_lookup_test tests/core/speculative/strict_lookup_test.cpp)
  target_link_libraries(strict_lookup_test PRIVATE superroc_core)
  target_compile_features(strict_lookup_test PRIVATE cxx_std_20)
  add_test(NAME strict_lookup_test COMMAND strict_lookup_test)
  set_tests_properties(strict_lookup_test PROPERTIES LABELS "cpu;speculative")

  add_executable(exact_token_test tests/quality/exact_token_test.cpp)
  target_link_libraries(exact_token_test PRIVATE superroc_core)
  add_test(NAME exact_token_test COMMAND exact_token_test)
  set_tests_properties(exact_token_test PROPERTIES LABELS "cpu;quality;tokens")

  add_executable(eval_regrade_test tests/quality/eval_regrade_test.cpp)
  target_link_libraries(eval_regrade_test PRIVATE superroc_core)
  add_test(NAME eval_regrade_test COMMAND eval_regrade_test)
  set_tests_properties(eval_regrade_test PROPERTIES LABELS "cpu;quality;eval")

  add_test(NAME eval_http_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_eval_http.py
      --superroc $<TARGET_FILE:superroc>
      --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json)
  set_tests_properties(eval_http_test PROPERTIES
    LABELS "cpu;quality;eval;http;cli;server")

  add_executable(eval_http_client_test
    tests/quality/eval_http_client_test.cpp src/eval/http_client.cpp)
  target_include_directories(eval_http_client_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(eval_http_client_test PRIVATE CURL::libcurl Threads::Threads)
  add_test(NAME eval_http_client_test COMMAND eval_http_client_test)
  set_tests_properties(eval_http_client_test PROPERTIES LABELS "cpu;quality;eval;http")

  add_executable(kernel_bench_test tests/benchmarks/kernel_bench_test.cpp)
  target_link_libraries(kernel_bench_test PRIVATE superroc_kernel_bench_support)
  add_test(NAME kernel_bench_test COMMAND kernel_bench_test)
  set_tests_properties(kernel_bench_test PROPERTIES
    LABELS "cpu;benchmarks;statistics;json")

  add_executable(hipblaslt_plan_cache_test
    tests/core/hipblaslt_plan_cache_test.cpp)
  target_link_libraries(hipblaslt_plan_cache_test PRIVATE superroc_core)
  add_test(NAME hipblaslt_plan_cache_test COMMAND hipblaslt_plan_cache_test)
  set_tests_properties(hipblaslt_plan_cache_test PROPERTIES
    LABELS "cpu;hipblaslt;cache")

  if (ENGINE_ENABLE_HIP)
    add_executable(qwen3_tts_synthesis_hip_test
      tests/models/qwen3_tts/synthesis_hip_test.cpp)
    target_link_libraries(qwen3_tts_synthesis_hip_test PRIVATE superroc_qwen3_tts)
    add_test(NAME qwen3_tts_synthesis_hip_test COMMAND qwen3_tts_synthesis_hip_test)
    set_tests_properties(qwen3_tts_synthesis_hip_test PROPERTIES
      LABELS "hip;gpu;models;qwen3-tts;quality;external-model;slow" SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_speech_decoder_hip_test
      tests/models/qwen3_tts/speech_decoder_hip_test.cpp)
    target_link_libraries(qwen3_tts_speech_decoder_hip_test PRIVATE
      superroc_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_speech_decoder_hip_test
      COMMAND qwen3_tts_speech_decoder_hip_test)
    set_tests_properties(qwen3_tts_speech_decoder_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;speech-decoder;audio;quality;external-model;slow;opt-qwen3-tts-device-copy"
      SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_layer_norm_repeat_hip_test
      tests/models/qwen3_tts/layer_norm_repeat_hip_test.cpp)
    target_compile_definitions(qwen3_tts_layer_norm_repeat_hip_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    target_link_libraries(qwen3_tts_layer_norm_repeat_hip_test PRIVATE
      superroc_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_layer_norm_repeat_hip_test
      COMMAND qwen3_tts_layer_norm_repeat_hip_test)
    set_tests_properties(qwen3_tts_layer_norm_repeat_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;speech-decoder"
      SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_talker_hip_prefill_test
      tests/models/qwen3_tts/talker_hip_prefill_test.cpp)
    target_link_libraries(qwen3_tts_talker_hip_prefill_test PRIVATE
      superroc_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_talker_hip_prefill_test
      COMMAND qwen3_tts_talker_hip_prefill_test)
    set_tests_properties(qwen3_tts_talker_hip_prefill_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;prefill;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(qwen3_tts_variant_talker_hip_test
      tests/models/qwen3_tts/variant_talker_hip_test.cpp)
    target_link_libraries(qwen3_tts_variant_talker_hip_test PRIVATE
      superroc_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_variant_talker_hip_test
      COMMAND qwen3_tts_variant_talker_hip_test)
    set_tests_properties(qwen3_tts_variant_talker_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;voice-design;base;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(qwen3_tts_base_encoders_hip_test
      tests/models/qwen3_tts/base_encoders_hip_test.cpp)
    target_link_libraries(qwen3_tts_base_encoders_hip_test PRIVATE
      superroc_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_base_encoders_hip_test
      COMMAND qwen3_tts_base_encoders_hip_test)
    set_tests_properties(qwen3_tts_base_encoders_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;base;speech-encoder;speaker-encoder;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_runtime_hip_test
      tests/models/minimax_h3_runtime_hip_test.cpp)
    target_link_libraries(minimax_h3_runtime_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_runtime_hip_test
      COMMAND minimax_h3_runtime_hip_test)
    set_tests_properties(minimax_h3_runtime_hip_test PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_prompt_encoder_hip_test
      tests/models/minimax_h3_prompt_encoder_hip_test.hip)
    target_compile_definitions(minimax_h3_prompt_encoder_hip_test PRIVATE
      SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_prompt_encoder_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_prompt_encoder_analytic
      COMMAND minimax_h3_prompt_encoder_hip_test --analytic)
    set_tests_properties(minimax_h3_prompt_encoder_analytic PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;analytic")
    add_test(NAME minimax_h3_prompt_encoder_real
      COMMAND minimax_h3_prompt_encoder_hip_test --real)
    set_tests_properties(minimax_h3_prompt_encoder_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_sampling_hip_test
      tests/models/minimax_h3_sampling_hip_test.hip)
    target_link_libraries(minimax_h3_sampling_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_sampling_hip_test
      COMMAND minimax_h3_sampling_hip_test)
    set_tests_properties(minimax_h3_sampling_hip_test PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;sampling;euler;analytic"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_dit_hip_test
      tests/models/minimax_h3_dit_hip_test.hip)
    target_compile_definitions(minimax_h3_dit_hip_test PRIVATE
      SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_dit_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_dit_analytic
      COMMAND minimax_h3_dit_hip_test --analytic)
    set_tests_properties(minimax_h3_dit_analytic PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;analytic")
    add_test(NAME minimax_h3_dit_block0_real
      COMMAND minimax_h3_dit_hip_test --real)
    set_tests_properties(minimax_h3_dit_block0_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_denoiser_hip_test
      tests/models/minimax_h3_denoiser_hip_test.hip)
    target_compile_definitions(minimax_h3_denoiser_hip_test PRIVATE
      SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_denoiser_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_denoiser_smoke
      COMMAND minimax_h3_denoiser_hip_test --smoke)
    set_tests_properties(minimax_h3_denoiser_smoke PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-forward)
    set_tests_properties(minimax_h3_denoiser_oracle PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_production_shape_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-512-forward)
    set_tests_properties(minimax_h3_denoiser_production_shape_oracle PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_reuse_smoke
      COMMAND minimax_h3_denoiser_hip_test --reuse-smoke)
    set_tests_properties(minimax_h3_denoiser_reuse_smoke PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;reuse;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_video_vae_hip_test
      tests/models/minimax_h3_video_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_video_vae_hip_test PRIVATE
      SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      SUPERROC_H3_VIDEO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/video-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_video_vae_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_video_vae_real
      COMMAND minimax_h3_video_vae_hip_test)
    set_tests_properties(minimax_h3_video_vae_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;video;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_audio_vae_hip_test
      tests/models/minimax_h3_audio_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_audio_vae_hip_test PRIVATE
      SUPERROC_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      SUPERROC_H3_AUDIO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/audio-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_audio_vae_hip_test PRIVATE
      superroc_core hip::host)
    add_test(NAME minimax_h3_audio_vae_primitives
      COMMAND minimax_h3_audio_vae_hip_test --primitives)
    set_tests_properties(minimax_h3_audio_vae_primitives PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;analytic")
    add_test(NAME minimax_h3_audio_vae_real
      COMMAND minimax_h3_audio_vae_hip_test --real)
    set_tests_properties(minimax_h3_audio_vae_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)

    add_executable(direct_pm4_test tests/core/direct_pm4_test.hip)
    target_link_libraries(direct_pm4_test PRIVATE
      superroc_direct_program hip::host)
    add_test(NAME direct_pm4_test COMMAND direct_pm4_test)
    set_tests_properties(direct_pm4_test PROPERTIES
      LABELS "gpu;hip;gfx1151" SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(graph_groups_test tests/core/graph_groups_test.hip)
    target_link_libraries(graph_groups_test PRIVATE
      superroc_direct_program hip::host)
    add_test(NAME graph_groups_test COMMAND graph_groups_test)
    set_tests_properties(graph_groups_test PROPERTIES
      LABELS "gpu;hip;gfx1151" SKIP_RETURN_CODE 77 TIMEOUT 120)

    add_executable(direct_step_test tests/core/direct_step_test.hip)
    target_link_libraries(direct_step_test PRIVATE
      superroc_direct_step hip::host)
    add_test(NAME direct_step_test COMMAND direct_step_test)
    set_tests_properties(direct_step_test PROPERTIES
      LABELS "gpu;hip;gfx1151" SKIP_RETURN_CODE 77 TIMEOUT 120)

    add_executable(hip_memory_visibility_test
      tests/core/hip_memory_visibility_test.hip)
    target_link_libraries(hip_memory_visibility_test PRIVATE superroc_core hip::host)
    add_test(NAME hip_memory_visibility_test COMMAND hip_memory_visibility_test)
    add_test(NAME hip_memory_visibility_restricted_test
      COMMAND hip_memory_visibility_test --deny-long-term-pins)
    add_test(NAME hip_memory_visibility_driver_test COMMAND hip_memory_visibility_test)
    set_tests_properties(hip_memory_visibility_test hip_memory_visibility_restricted_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
    set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

    add_executable(pass_pacer_test tests/core/pass_pacer_test.cpp)
    target_link_libraries(pass_pacer_test PRIVATE superroc_core hip::host)
    add_test(NAME pass_pacer_test COMMAND pass_pacer_test)
    set_tests_properties(pass_pacer_test PROPERTIES
      LABELS "gpu;hip;gfx1151" SKIP_RETURN_CODE 77)

    add_executable(hip_runtime_pin_test tests/core/hip_runtime_pin_test.cpp)
    target_link_libraries(hip_runtime_pin_test PRIVATE superroc_hip_host)
    add_test(NAME hip_runtime_pin_test COMMAND hip_runtime_pin_test)
    set_tests_properties(hip_runtime_pin_test PROPERTIES LABELS "cpu;hip;core")

    add_executable(state_memory_test tests/core/state_memory_test.cpp)
    target_link_libraries(state_memory_test PRIVATE superroc_core)
    add_test(NAME state_memory_test COMMAND state_memory_test)
    set_tests_properties(state_memory_test PROPERTIES LABELS "cpu;cache;core")

    add_executable(hip_weight_upload_test tests/core/hip_weight_upload_test.cpp)
    target_link_libraries(hip_weight_upload_test PRIVATE superroc_core)
    add_test(NAME hip_weight_upload_test COMMAND hip_weight_upload_test)
    set_tests_properties(hip_weight_upload_test PROPERTIES LABELS "hip;gpu;gfx1151")

    add_executable(hipblaslt_runtime_cache_test
      tests/kernels/hipblaslt_runtime_cache_test.cpp)
    target_link_libraries(hipblaslt_runtime_cache_test PRIVATE
      superroc_core hip::host)
    add_test(NAME hipblaslt_runtime_cache_test
      COMMAND hipblaslt_runtime_cache_test)
    set_tests_properties(hipblaslt_runtime_cache_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;cache")

    add_executable(persistent_deltanet_test
      tests/kernels/persistent_deltanet_test.cpp)
    target_link_libraries(persistent_deltanet_test PRIVATE superroc_core hip::host)
    add_test(NAME persistent_deltanet_test COMMAND persistent_deltanet_test)
    set_tests_properties(persistent_deltanet_test PROPERTIES
      LABELS "hip;gpu;kernels;deltanet;speculative")

    add_executable(gfx1151_acceptance_test tests/benchmarks/gfx1151_acceptance_test.cpp)
    target_link_libraries(gfx1151_acceptance_test PRIVATE superroc_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME gfx1151_acceptance_test COMMAND gfx1151_acceptance_test)
    set_tests_properties(gfx1151_acceptance_test PROPERTIES LABELS "hip;gpu;benchmarks")

    add_executable(speculative_verification_test tests/core/test_speculative_verification.cpp)
    target_link_libraries(speculative_verification_test PRIVATE superroc_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME speculative_verification_test COMMAND speculative_verification_test)
    set_tests_properties(speculative_verification_test PROPERTIES LABELS "hip;speculative")

    add_executable(lookup_draft_backend_test tests/core/test_lookup_draft_backend.cpp)
    target_link_libraries(lookup_draft_backend_test PRIVATE superroc_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME lookup_draft_backend_test COMMAND lookup_draft_backend_test)
    set_tests_properties(lookup_draft_backend_test PROPERTIES LABELS "hip;speculative")

    add_executable(alternating_draft_backend_test tests/core/test_alternating_draft_backend.cpp)
    target_link_libraries(alternating_draft_backend_test PRIVATE superroc_core hip::host)
    add_test(NAME alternating_draft_backend_test COMMAND alternating_draft_backend_test)
    set_tests_properties(alternating_draft_backend_test PROPERTIES LABELS "hip;speculative")

    add_executable(speculative_prompt_skip_test tests/core/test_speculative_prompt_skip.cpp)
    target_link_libraries(speculative_prompt_skip_test PRIVATE superroc_core hip::host)
    add_test(NAME speculative_prompt_skip_test COMMAND speculative_prompt_skip_test)
    set_tests_properties(speculative_prompt_skip_test PROPERTIES LABELS "hip;speculative")
  endif()

  if (ENGINE_ENABLE_HIP)
    add_test(NAME superroc_gpu_probe COMMAND superroc)
    set_tests_properties(superroc_gpu_probe PROPERTIES
      LABELS "platform;probe;hip;gpu")
  else()
    add_test(NAME superroc_cpu_probe COMMAND superroc)
    set_tests_properties(superroc_cpu_probe PROPERTIES
      LABELS "platform;probe;cpu")
  endif()
endif()

if (BUILD_TESTING)
  # ctest -j starts the tests with the highest COST first. Without this a new
  # build folder starts a long test last, and all others wait for it. The
  # numbers are seconds on a 12-core machine; only their order matters. The
  # tests with GPU labels run one at a time, so they need no order.
  foreach(entry IN ITEMS scale_search_test=95 build_model_test=55
      component_text_cache_test=45 sampling_padded_tail_test=25
      factory_smoke_test=23 serve_cli_test=22 onboard_like_test=21
      http_server_test=14)
    string(REPLACE "=" ";" entry "${entry}")
    list(GET entry 0 name)
    list(GET entry 1 seconds)
    set_tests_properties(${name} PROPERTIES COST ${seconds})
  endforeach()

  include(cmake/Checks.cmake)
endif()

if(BUILD_TESTING)
  add_executable(superroc-amd-placement-test tests/core/amd_placement.cpp)
  target_include_directories(superroc-amd-placement-test PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME superroc-amd-placement COMMAND superroc-amd-placement-test)
  add_executable(superroc-amd-layout-test tests/core/amd_layout.cpp)
  target_include_directories(superroc-amd-layout-test PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME superroc-amd-layout COMMAND superroc-amd-layout-test)
  set_tests_properties(superroc-amd-placement superroc-amd-layout PROPERTIES
    LABELS "cpu;core")
endif()
if(ENGINE_ENABLE_HIP)
  foreach(wave IN ITEMS 32 64)
    set(probe superroc-amd-check${wave})
    add_executable(${probe} EXCLUDE_FROM_ALL tests/core/amd_matrix.hip)
    set_target_properties(${probe} PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
    target_include_directories(${probe} PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_definitions(${probe} PRIVATE SR_TEST_WAVE=${wave})
    target_link_libraries(${probe} PRIVATE hip::host)
    if(wave EQUAL 64)
      target_compile_options(${probe} PRIVATE -mwavefrontsize64)
    endif()
  endforeach()
endif()

# The kernel tests of the 4-bit types once more, with the second set of steps
# (file types 130 and 131), the third (132 and 133), the fourth (134 and 135)
# and the two with fine scales (136 to 139).
if(BUILD_TESTING AND ENGINE_ENABLE_HIP)
  foreach(name IN ITEMS
      fp4_grp64_test fp4_situ_union_test fp4_verify_xq_test split_head_test
      gemma4_ops_test gemma4_moe_test inkling2_moe_f16_test
      inkling2_verify_shared_test ling3_prefill16_test
      nemochonk_dense_panel_kernels_test nemochonk_gemv_kernels_test
      moe_f16_guard_test qwen38_flash_next_projection_ops_test
      qwen38_flash_next_routed_wmma_ops_test
      qwen38_flash_next_xpert_moe_ops_test
      qwen38_flash_next_fused_decode_ops_test
      qwen38_flash_next_batch_once_ops_test flint_ffn_fuse_test
      flint_rows_fused_test lfm2_half_rows_test step_fuse_test
      qwen_moe_routed_f16_repeat_test)
    if(TARGET ${name})
      foreach(set IN ITEMS 2 3 4 5 6)
        add_test(NAME steps${set}.${name} COMMAND ${name})
        set_tests_properties(steps${set}.${name} PROPERTIES
          LABELS "gpu;core;rocm_fp4" SKIP_RETURN_CODE 77
          ENVIRONMENT "SUPERROC_TEST_STEPS${set}=1")
      endforeach()
    endif()
  endforeach()
endif()

# After the last target.
include(cmake/GpuRuntimeDefaults.cmake)
