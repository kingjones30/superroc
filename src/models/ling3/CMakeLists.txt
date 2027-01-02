# Ling-3.0-flash (bailingmoe3) model package.
#
# The scalar oracle is built only by explicit validation targets, not by
# production or routine checks: it decodes every weight on the fly and is
# unusable at speed.
add_library(superroc_ling3 STATIC
  chat_template.cpp
  rocm_backend.cpp
  config.cpp
  rocmfp4.cpp
  tokenizer.cpp
  weights.cpp
  vision_prompt.cpp
  vision_hook.cpp)

target_include_directories(superroc_ling3 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_ling3 PUBLIC superroc_core Threads::Threads)

add_library(superroc_ling3_reference STATIC EXCLUDE_FROM_ALL
  cpu_ops.cpp reference.cpp)
target_link_libraries(superroc_ling3_reference PUBLIC superroc_ling3)

# The reference decodes every weight on the fly; unoptimized it is far too
# slow even as an oracle, so it keeps -O2 in every configuration.
set_source_files_properties(cpu_ops.cpp reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# The scalar oracle walks ~3e9 weight elements per token; parallelising over
# output rows only keeps every row's accumulation order intact.
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(superroc_ling3_reference PUBLIC OpenMP::OpenMP_CXX)
endif()

# Verification target: checks the ROCmFP4 decoder bit-for-bit against the
# fork's own, dlopen'd from the caller's libggml-base.so. Never built by
# default; it needs a path that only exists on the port box.
add_executable(superroc_ling3_rocmfp4_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_rocmfp4_test.cpp)
target_link_libraries(superroc_ling3_rocmfp4_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})

# The oracle driver. Prints greedy token ids and can dump per-step top-5 so a
# divergence is diagnosable without re-running.
add_executable(superroc_ling3_ref EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_ref_main.cpp)
target_link_libraries(superroc_ling3_ref PRIVATE superroc_ling3_reference)
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_ref_main.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# Replays mtp_ref_test's dump through mtp::DraftNext on the GPU and
# compares the draft tokens against the CPU oracle's. Needs the HIP build.
if(ENGINE_ENABLE_HIP)
  add_executable(mtp_gpu_check EXCLUDE_FROM_ALL mtp_gpu_check.cpp)
  target_link_libraries(mtp_gpu_check PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})
  set_source_files_properties(mtp_gpu_check.cpp PROPERTIES COMPILE_OPTIONS "-O2")
endif()

# Drives the MTP draft head (block 42) on the CPU oracle and MEASURES
# draft acceptance. CPU only, links superroc_ling3_reference -- no HIP, no GPU.
add_executable(mtp_ref_test EXCLUDE_FROM_ALL
  mtp_ref_test.cpp)
target_link_libraries(mtp_ref_test PRIVATE superroc_ling3_reference)
set_source_files_properties(mtp_ref_test.cpp PROPERTIES COMPILE_OPTIONS "-O2")

# Checks superroc's Q6_K / Q8_0 row decoders against the fork's, bit for bit.
add_executable(superroc_ling3_dequant_parity EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_dequant_parity.cpp)
target_link_libraries(superroc_ling3_dequant_parity PRIVATE superroc_core
  superroc_ling3 ${CMAKE_DL_LIBS})

# Chat-template renderer check. Self-contained (no superroc_core), so it builds and
# runs anywhere; it pins the byte-significant markers.
add_executable(superroc_ling3_chat_template_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_chat_template_test.cpp)
target_link_libraries(superroc_ling3_chat_template_test PRIVATE superroc_ling3)

# Standalone semantics tests. These depend on nothing -- not on superroc_core, not on
# a model file, not on the GPU -- because they compare the engine's arithmetic against a
# second, independent transcription of the fork's kernels and graph. Two real
# bugs were found this way (the shared KDA conv state and the MLA softmax indexed
# by head instead of position), both of which a single-token smoke test cannot
# see. Build them by name; they are never part of a normal build.
foreach(lg3_test kda_math_test kda_layer_test mla_layer_test moe_router_test)
  add_executable(${lg3_test} EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/${lg3_test}.cpp)
  target_compile_features(${lg3_test} PRIVATE cxx_std_20)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/${lg3_test}.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
endforeach()

# Runs every standalone semantics test and reports one verdict.
add_custom_target(superroc_ling3_semantics
  COMMAND kda_math_test
  COMMAND kda_layer_test
  COMMAND mla_layer_test
  COMMAND moe_router_test
  DEPENDS kda_math_test kda_layer_test mla_layer_test moe_router_test
  COMMENT "ling3 semantics: KDA conv/l2norm/scan, KDA layer, MLA layer, MoE router")

# Structural wiring check: Step over a synthetic 3-block model (KDA, MLA, MoE).
# It links the real reference.cpp, so it needs the quant entry points too; the
# test stubs them because its synthetic tensors are all F32.
# Deliberately NOT linked against superroc_ling3: that would pull in weights.cpp,
# which defines TensorRef::RowBytes() -- the very symbol the test defines itself
# so it does not have to drag the whole GgufReader in behind it. Compiling the
# two sources it does need keeps the target self-contained.
# reference.cpp is listed explicitly: ReferenceModel lives there, and linking
# superroc_ling3_reference instead would drag in superroc_ling3 -> weights.cpp and
# collide with the test's own TensorRef::RowBytes().
add_executable(ling3_step_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_step_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/reference.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cpu_ops.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/rocmfp4.cpp)
target_include_directories(ling3_step_test PRIVATE ${PROJECT_SOURCE_DIR})
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_step_test.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# ---------------------------------------------------------------------------
# ROCm backend. engine.cpp is compiled either way; the kernels build
# only with HIP, and LING3_WITH_ROCM is what switches Model::Load
# between the two backends.
# ---------------------------------------------------------------------------
set(LING3_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/kernels)

if(ENGINE_ENABLE_HIP)
  # Elementwise/reduction/rotary plus the decode GEMV.
  # The kernel sources, copied into kernels/. A missing one is
  # skipped with a message rather than a configure error, so a partial set
  # degrades to the refusal rocm_backend.cpp already produces.
  # ling3_gemm.hip (batched-prefill GEMM + router) follows the
  # same rule.
  set(LING3_HIP_SOURCES "")
  # ling3_wmma.hip holds only WaveSize-64 kernels (the
  # __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64 path needs the wavefrontsize64
  # target feature; superroc compiles its own wave64 kernel this way too). The
  # other kernels retain wave32. Its 32-lane reductions pin the width
  # explicitly (see the file).
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_wmma.hip
    PROPERTIES COMPILE_OPTIONS -mwavefrontsize64)
  foreach(lg3_src ling3_ops.hip ling3_mla.hip ling3_mla_tile.hip ling3_kda.hip ling3_kda_scan2.hip ling3_moe.hip ling3_gemm.hip ling3_wmma.hip ling3_gemv_q8.hip ling3_mla_w2.hip ling3_mla_fw.hip ling3_moe_group.hip
      ling3_prefill16.hip ling3_kda_chunk.hip ling3_mla_wide.hip)
    if(EXISTS ${LING3_KERNEL_DIR}/${lg3_src})
      list(APPEND LING3_HIP_SOURCES ${LING3_KERNEL_DIR}/${lg3_src})
    else()
      message(STATUS "ling3: ${lg3_src} is not present; the ROCm executor "
                     "cannot link without it")
    endif()
  endforeach()
  # The KDA block and quant/GEMV/router/expert-FFN, copied into this
  # package rather than linked across trees.
  # mtp_gpu.cpp is the MTP draft head. It is listed only in the HIP build:
  # it has its own #else stub, but there is nothing to compile without HIP.
  target_sources(superroc_ling3 PRIVATE engine.cpp mtp_gpu.cpp ${LING3_HIP_SOURCES})
  set_source_files_properties(${LING3_HIP_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3 PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(superroc_ling3 PRIVATE LING3_WITH_ROCM=1)
  # The small-m decode kernels (ling3_gemv_m /
  # ling3_gemv_q8_m / ling3_expert_ffn_m in kernels/ling3_gemv_q8.{hpp,hip})
  # let a speculative verify read each weight ONCE for m activation columns.
  # Detect them and tell rocm_backend.cpp so StepMultiDispatch can route
  # through StepMultiMultiRow; without them the tree still builds and the
  # verify stays m sequential Step[s] (StepMultiDispatch keeps its #if
  # fallback).
  if(EXISTS ${LING3_KERNEL_DIR}/ling3_gemv_q8.hpp)
    file(READ ${LING3_KERNEL_DIR}/ling3_gemv_q8.hpp _ling3_gemv_q8_hpp)
    string(FIND "${_ling3_gemv_q8_hpp}" "ling3_gemv_q8_m" _ling3_have_multi_row)
    if(NOT _ling3_have_multi_row EQUAL -1)
      target_compile_definitions(superroc_ling3 PRIVATE LING3_HAVE_MULTI_ROW_KERNELS=1)
      message(STATUS "ling3: small-m decode kernels present; "
                     "StepMultiMultiRow enabled behind LING3_MTP_MULTI=1")
    endif()
    unset(_ling3_gemv_q8_hpp)
    unset(_ling3_have_multi_row)
  endif()
  # The kernels of the half-precision prompt route use the shared C++20 headers
  # and plain arithmetic rules: their tests hold them to double precision.
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_prefill16.hip
    ${LING3_KERNEL_DIR}/ling3_kda_chunk.hip ${LING3_KERNEL_DIR}/ling3_mla_wide.hip
    PROPERTIES COMPILE_OPTIONS "-std=c++20;-fno-fast-math")
  target_include_directories(superroc_ling3 SYSTEM PUBLIC ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3 PUBLIC hip::host)

  # The vision tower is its own HIP library so it does not inherit the
  # language kernels' -ffast-math. The projector math stays the one the
  # cosine check measured.
  add_library(superroc_ling3_vision STATIC vision_tower_lib.hip)
  set_source_files_properties(vision_tower_lib.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_vision PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_vision PUBLIC ${PROJECT_SOURCE_DIR})
  target_link_libraries(superroc_ling3_vision PUBLIC hip::host roc::hipblas)
  target_link_libraries(superroc_ling3 PUBLIC superroc_ling3_vision)
  add_executable(lvv_describe EXCLUDE_FROM_ALL vision_describe.cpp)
  target_link_libraries(lvv_describe PRIVATE superroc_ling3 superroc_ling3_reference)

  # Parity dump: decode -> dynamic resize -> tower for one image. With
  # SUPERROC_LING3_VISION_DUMP set to a prefix the tower also writes the
  # resized RGB, the normalized CHW tensor and the output rows, so each
  # stage can be compared with llama.cpp's mtmd dump of the same image.
  add_executable(ling3_vision_dump EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_vision_dump.cpp)
  target_link_libraries(ling3_vision_dump PRIVATE superroc_core superroc_ling3)


  # The token-parallel KDA conv against a VERBATIM copy of
  # build28g's serial conv_silu_kernel that lives inside the test -- the "old" side is not
  # the new dispatcher. Bit-identical or it did not happen. Compiled as HIP: the test
  # defines the reference __global__ kernel.
  add_executable(superroc_ling3_kda_conv_parity EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_kda_conv_parity.cpp
    ${LING3_KERNEL_DIR}/ling3_kda.hip)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_kda_conv_parity.cpp
    ${LING3_KERNEL_DIR}/ling3_kda.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_kda_conv_parity PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_kda_conv_parity PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_kda_conv_parity PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_kda_conv_parity PRIVATE hip::host)

  # Unit gate for the batched kernels, against the CPU reference, on
  # small shapes. EXCLUDE_FROM_ALL: built by name, run on an otherwise idle GPU.
  add_executable(superroc_ling3_gemm_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_gemm_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemm.hip
    # ling3_gemm.hip's ling3_route_batch calls the two router-logits kernels
    # defined in ling3_moe_group.hip; the target was only ever linked against
    # hip::host, so it could never resolve them.
    ${LING3_KERNEL_DIR}/ling3_moe_group.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_gemm.hip
    ${LING3_KERNEL_DIR}/ling3_moe_group.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_gemm_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_gemm_test PRIVATE ${LING3_KERNEL_DIR})
  # ling3_gemm.hip calls ::superroc::hip_check::LaunchFailed(), which
  # src/core/hip_launch_check.hpp only declares under ENGINE_ENABLE_HIP. The
  # library gets the define from superroc_core (PUBLIC); this target links only
  # hip::host, so it has to carry it too or the kernel object does not compile.
  target_compile_definitions(superroc_ling3_gemm_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(superroc_ling3_gemm_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_gemm_test PRIVATE hip::host)

  # Unit gate + microbench for the small-n F32 GEMM (ling3_gemm_f32_smalln,
  # SUPERROC_LING3_BETA_GEMV): byte identity to a host std::fmaf chain of the
  # kernel's exact per-output order over k / n / m tails, a double-precision
  # reference, the measured delta against ling3_gemm_fast (not an identity --
  # -ffast-math reassociates it), then us/call at the model's ssm_beta shape
  # for every instantiated tile. Same sources and flags as
  # superroc_ling3_gemm_test. EXCLUDE_FROM_ALL: built by name, run on an
  # otherwise idle GPU.
  add_executable(superroc_ling3_gemm_smalln_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_gemm_smalln_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemm.hip
    ${LING3_KERNEL_DIR}/ling3_moe_group.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_gemm.hip
    ${LING3_KERNEL_DIR}/ling3_moe_group.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_gemm_smalln_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_gemm_smalln_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_definitions(superroc_ling3_gemm_smalln_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(superroc_ling3_gemm_smalln_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_gemm_smalln_test PRIVATE hip::host)

  # Decode KDA scan vs the reference kernel. EXCLUDE_FROM_ALL, run on an otherwise idle GPU.
  add_executable(superroc_ling3_kda_decode_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/lk3_kda_decode_bench.cpp
    ${LING3_KERNEL_DIR}/ling3_kda.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_kda.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_kda_decode_bench PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_kda_decode_bench PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_kda_decode_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_kda_decode_bench PRIVATE hip::host)

  # Fused decode KDA vs the unfused sequence, memcmp exact.
  add_executable(ling3_kda_fusion_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_kda_fusion_test.cpp
    ${LING3_KERNEL_DIR}/ling3_kda.hip)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_kda_fusion_test.cpp
    ${LING3_KERNEL_DIR}/ling3_kda.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(ling3_kda_fusion_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ling3_kda_fusion_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(ling3_kda_fusion_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(ling3_kda_fusion_test PRIVATE hip::host)

  # The two decode bandwidth forms (LM head Q6_K matvec, routed down rows)
  # against today's kernels on the Ling-3.2-air decode shapes, plus read /
  # write probes on the delta-rule state traffic: whole-buffer memcmp, and
  # timed cold. EXCLUDE_FROM_ALL: built by name, run on an otherwise idle GPU.
  add_executable(ling3_bw_forms_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_bw_forms_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_bw_forms_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(ling3_bw_forms_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ling3_bw_forms_test PRIVATE ${LING3_KERNEL_DIR})
  # ling3_gemv_q8.hip calls ::superroc::hip_check::LaunchFailed(), declared
  # under ENGINE_ENABLE_HIP only (the library gets it from superroc_core).
  target_compile_definitions(ling3_bw_forms_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(ling3_bw_forms_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(ling3_bw_forms_test PRIVATE hip::host)

  # The two bandwidth forms (dense row-GEMV ordinary scale loads, fused
  # routed+shared gate/up) against today's kernels on the Ling-3.2-air
  # decode shapes: whole-buffer memcmp, and timed cold. EXCLUDE_FROM_ALL:
  # built by name, run on an otherwise idle GPU.
  add_executable(ling3_dense_fuse_forms_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_dense_fuse_forms_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_dense_fuse_forms_test.cpp
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(ling3_dense_fuse_forms_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ling3_dense_fuse_forms_test PRIVATE ${LING3_KERNEL_DIR})
  # ling3_gemv_q8.hip calls ::superroc::hip_check::LaunchFailed(), declared
  # under ENGINE_ENABLE_HIP only (the library gets it from superroc_core).
  target_compile_definitions(ling3_dense_fuse_forms_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(ling3_dense_fuse_forms_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(ling3_dense_fuse_forms_test PRIVATE hip::host)


  # Unit gate for the W8A8 int8-WMMA grouped GEMM (fork-semantics
  # oracle + F32 oracle, small shapes, real shapes; optional real GGUF rows).
  add_executable(superroc_ling3_wmma_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_wmma_test.cpp
    ${LING3_KERNEL_DIR}/ling3_wmma.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_wmma.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_wmma_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_wmma_test PRIVATE ${LING3_KERNEL_DIR})
  # ling3_wmma.hip calls ::superroc::hip_check::LaunchFailed(), which
  # src/core/hip_launch_check.hpp only declares under ENGINE_ENABLE_HIP (the
  # define superroc_ling3 inherits from superroc_core); this target links only
  # hip::host, so it carries it too, exactly like superroc_ling3_gemm_test.
  target_compile_definitions(superroc_ling3_wmma_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(superroc_ling3_wmma_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_wmma_test PRIVATE hip::host)

  # Unit gate for the ggml Q4_0 / Q8_0 / Q5_0 / Q6_K weight types on the
  # W8A8 int8-WMMA path: integer-recipe oracle (gate 1e-5) + F32 oracle, dense
  # m = 1/16/37/512 and grouped over 3 uneven experts, plus the "not handled" code.
  add_executable(superroc_ling3_wmma_types_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_wmma_types_test.cpp
    ${LING3_KERNEL_DIR}/ling3_wmma.hip)
  set_target_properties(superroc_ling3_wmma_types_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_wmma_types_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_definitions(superroc_ling3_wmma_types_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(superroc_ling3_wmma_types_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_wmma_types_test PRIVATE hip::host)

  # Microbench of the grouped expert W8A8 GEMM on a dumped routing
  # (LING3_MOE_DUMP_GROUPS, rocm_backend.cpp): Q4_0 vs FP4 on the production
  # tile, the BK / BN / BM tile sweep and the runtime-occupancy numbers.
  # Compiles ling3_wmma.hip itself (like the two tests above) with the
  # bench-only tile-sweep entry enabled; no other target defines it.
  add_executable(superroc_ling3_moe_wmma_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_moe_wmma_bench.cpp
    ${LING3_KERNEL_DIR}/ling3_wmma.hip)
  set_target_properties(superroc_ling3_moe_wmma_bench PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_moe_wmma_bench PRIVATE ${LING3_KERNEL_DIR})
  target_compile_definitions(superroc_ling3_moe_wmma_bench PRIVATE ENGINE_ENABLE_HIP=1
    LING3_WMMA_TILE_SWEEP=1)
  target_compile_options(superroc_ling3_moe_wmma_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_moe_wmma_bench PRIVATE hip::host)

  # Unit gate for mla_attn_tok (tiled, warp pairs) vs the proven
  # serial mla_attn, on synthetic tensors at the real shapes. No model load.
  add_executable(superroc_ling3_mla_tok_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_mla_tok_test.cpp
    ${LING3_KERNEL_DIR}/ling3_mla.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_mla.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_mla_tok_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_mla_tok_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_mla_tok_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_mla_tok_test PRIVATE hip::host)

  # Unit gate for the two-pass WMMA prefill attention vs the
  # serial mla_attn and vs mla_attn_tok, synthetic tensors at real shapes.
  add_executable(superroc_ling3_mla_w2_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_mla_w2_test.cpp
    ${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_mla_w2.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_mla_w2.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_mla_w2_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_mla_w2_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_mla_w2_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_mla_w2_test PRIVATE hip::host)

  # Unit gate for the ported fork tile kernel
  # (ling3_mla_tile.hip) vs mla_attn_tok, on synthetic tensors at the real
  # shapes plus an optional real captured q/cache. EXCLUDE_FROM_ALL: built by
  # name, run on an otherwise idle GPU.
  add_executable(superroc_ling3_mla_prefill_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_mla_prefill_test.cpp
    ${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_mla_tile.hip
    ${LING3_KERNEL_DIR}/ling3_mla_w2.hip
    ${LING3_KERNEL_DIR}/ling3_mla_fw.hip)
  set_source_files_properties(
    ${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_mla_tile.hip
    ${LING3_KERNEL_DIR}/ling3_mla_w2.hip
    ${LING3_KERNEL_DIR}/ling3_mla_fw.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_mla_prefill_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_mla_prefill_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_mla_prefill_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_mla_prefill_test PRIVATE hip::host)

  # Minimal decode runner for rocprof kernel traces.
  add_executable(superroc_ling3_trace_decode EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_trace_decode.cpp)
  target_link_libraries(superroc_ling3_trace_decode PRIVATE superroc_ling3
    superroc_ling3_reference)

  # A load-and-decode driver: the server's load path (ROCm, experts
  # resident, batched prefill) with a decode-only tg timing and a greedy decode
  # of a prompt. The `bench` / `prompt` subcommands route bailingmoe3 to the
  # Qwen loader, which refuses it, so this goes straight to models/ling3::Model.
  add_executable(superroc_ling3_l2_decode EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_l2_decode.cpp)
  # engine.cpp instantiates ReferenceModel even for a ROCm-only load, so the
  # oracle (reference.cpp) has to be on the link line, exactly as trace_decode.
  target_link_libraries(superroc_ling3_l2_decode PRIVATE superroc_ling3
    superroc_ling3_reference)

  # A kernel-profile driver: the server's prompt pass (chunks of
  # PrefillBatchChunk tokens, "-p N -n 0") and a decode-only run ("-p 0 -n N")
  # in one process, with CLOCK_MONOTONIC phase bounds and 2 s trace gaps, for
  # rocprofv3 --kernel-trace. Same link line as l2_decode.
  add_executable(superroc_ling3_l4_profile EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_l4_profile.cpp)
  target_link_libraries(superroc_ling3_l4_profile PRIVATE superroc_ling3
    superroc_ling3_reference)

  # Split-K decode-attention gate vs the serial mla_attn.
  add_executable(superroc_ling3_mla_sk_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_mla_sk_test.cpp
    ${LING3_KERNEL_DIR}/ling3_mla.hip)
  set_target_properties(superroc_ling3_mla_sk_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_mla_sk_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_mla_sk_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_mla_sk_test PRIVATE hip::host)

  # Unit gate for the MLA decode fusions --
  # mla_pre_fused and the Q2-MLA wo Q8_1 epilogue -- against the unfused
  # sequence they replace, on BOTH decode arms (n_pos 100 serial, 1630
  # split-K) at the model's real MLA shapes. Whole-buffer memcmp, not a
  # tolerance. EXCLUDE_FROM_ALL: built by name, run on an otherwise idle GPU.
  add_executable(superroc_ling3_mla_fusion_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_mla_fusion_test.cpp
    ${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip)
  set_source_files_properties(${LING3_KERNEL_DIR}/ling3_mla.hip
    ${LING3_KERNEL_DIR}/ling3_gemv_q8.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(superroc_ling3_mla_fusion_test PROPERTIES HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_include_directories(superroc_ling3_mla_fusion_test PRIVATE ${LING3_KERNEL_DIR})
  target_compile_options(superroc_ling3_mla_fusion_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_ling3_mla_fusion_test PRIVATE hip::host)

  # Model-level batched-prefill gate (scalar-vs-batched logits, teacher
  # forcing, greedy continuation) on the real GGUF. Needs the whole ling3
  # package (weights + reader + kernels). Run on an otherwise idle GPU.
  add_executable(superroc_ling3_batch_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/ling3_batch_test.cpp)
  target_link_libraries(superroc_ling3_batch_test PRIVATE superroc_ling3
    superroc_ling3_reference)
else()
  # CPU build: the engine still loads and runs, on the scalar reference.
  target_sources(superroc_ling3 PRIVATE engine.cpp vision_tower_stub.cpp mtp_stub.cpp)
  target_compile_options(superroc_ling3 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2>)
endif()

# Checks the engine's ROCmFP4 matvec against ggml's own CPU kernel. ggml quantizes the
# activation to Q8_0 and runs an integer dot, so decode-and-multiply in float is
# a different computation -- this is what tells the two apart.
add_executable(superroc_ling3_dot_parity EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_dot_parity.cpp)
target_link_libraries(superroc_ling3_dot_parity PRIVATE superroc_ling3_reference
  ${CMAKE_DL_LIBS})

# GPU-only test and benchmark tools: defined only in HIP builds (a CPU-only
# build has no HIP language).
if(ENGINE_ENABLE_HIP)
# The integer (Q8_1 activation) ROCmFP4 GEMV against the CPU
# dequant reference, on synthetic rows of BOTH block types and on every shape
# Ling decodes. Needs the GPU; run it on an otherwise idle GPU.
add_executable(superroc_ling3_gemv_q8_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_gemv_q8_test.cpp)
target_link_libraries(superroc_ling3_gemv_q8_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})

# The Ling-3.2-air quants (Q4_0 / Q4_1 / Q5_0) on the decode path: ling3_gemv
# against a CPU transcription of the same integer arithmetic, ling3_gemm_fast /
# dequant / embedding against the CPU dequant, and the grouped expert FFN with a
# Q4_1 down against the per-expert host loop. Needs the GPU; smallest shapes first.
add_executable(superroc_ling3_gemv_q4q5_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_gemv_q4q5_test.cpp)
target_link_libraries(superroc_ling3_gemv_q4q5_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})

# The small-m verify gate on the real weights: StepMultiDispatch with
# LING3_MTP_MULTI=1 and SUPERROC_LING3_VERIFY_MULTIROW=1 against m sequential
# Steps, logits memcmp'd per row for m = 2, 3, 4 on 3 prompts. Refuses to run
# when MultiRowWeightsSupported() is false (the fallback IS StepMulti, so the
# comparison would be vacuous). Loads the full resident plan (~64 GiB): run it
# on an otherwise idle GPU.
add_executable(superroc_ling3_multiverify_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_multiverify_test.cpp)
target_link_libraries(superroc_ling3_multiverify_test PRIVATE superroc_ling3
  superroc_ling3_reference ${CMAKE_DL_LIBS})

# The two-phase argmax, byte-for-byte vs the CPU reference on
# random rows, crafted ties, all -INF, NaNs, slice-boundary n, and stride rows.
# Needs the GPU; run it on an otherwise idle GPU. Small and fast.
add_executable(superroc_ling3_argmax_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_argmax_test.cpp)
target_link_libraries(superroc_ling3_argmax_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})

# Fusion gate. (add_rms_norm vs residual_add +
# rms_norm) memcmp-exact at H=2560, and (the 0.0f + down store) memcmp-exact
# against memset + k_axpy including a -0.0 case, plus ling3_dense_ffn vs
# ling3_dense_ffn_w1 end to end on synthetic ROCmFP4 weights. Needs the GPU; run
# it on an otherwise idle GPU. Small and fast.
add_executable(superroc_ling3_fusion_w1_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_fusion_w1_test.cpp)
target_link_libraries(superroc_ling3_fusion_w1_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})
# It DEFINES the __global__ epilogue kernels the -0.0 trap needs, so it must be
# compiled as HIP rather than as the host compiler the other test tools use.
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_fusion_w1_test.cpp
  PROPERTIES LANGUAGE HIP)


# The eight-block one-row norms (decode fusion) against the one-block kernels:
# y, rsum and the Q8_1 epilogue (qs, ds) memcmp'd on 2,560-wide rows chosen to
# hit the amax tie, an all-zero row (d = 0), a -0.0 row, one huge element,
# subnormals, a uniform row and random rows, for both the residual-add and the
# plain form, with and without the epilogue; plus the shapes the mb form must
# refuse. Needs the GPU; small and fast.
add_executable(superroc_ling3_norm_mb_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_norm_mb_test.cpp)
target_link_libraries(superroc_ling3_norm_mb_test PRIVATE superroc_ling3 ${CMAKE_DL_LIBS})

# The memory ROOF of this box -- achieved read bandwidth for large
# reads, MALL-cold. Every "% of roof" claim needs this number measured on the same
# machine. Allocates its own buffer; never touches the model. Run it on an otherwise idle GPU.
add_executable(superroc_ling3_roof_bench EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_roof_bench.cpp)
target_link_libraries(superroc_ling3_roof_bench PRIVATE superroc_ling3)
# It DEFINES the __global__ read kernels, so it has to be compiled as HIP rather
# than as the host compiler the other tools use.
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_roof_bench.cpp
  PROPERTIES LANGUAGE HIP)

# The router. Runs the earlier kernels against the new ones on the
# device and requires bit-identical logits, ids (in order) and weights, on random
# inputs, adversarial ties and captured real ones. Validates every index it hands
# the device on the HOST first. Run it on an otherwise idle GPU, smallest shape first.
add_executable(superroc_ling3_route_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_route_test.cpp)
target_link_libraries(superroc_ling3_route_test PRIVATE superroc_ling3)

# The device MoE expert grouping, against a host transcription of the
# counting sort it replaces. Bit-exact per element, including the order of slots inside an
# expert. Runs on an otherwise idle GPU, smallest shape first.
add_executable(superroc_ling3_moe_group_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_moe_group_test.cpp)
target_link_libraries(superroc_ling3_moe_group_test PRIVATE superroc_ling3)

# The TILED router logits kernel, against a transcription of the
# one it replaces. Bit-exact per element -- Ling's router has a block-2 near-tie that a
# 1-ulp change flips, so anything less is not a pass. Smallest shape first.
add_executable(superroc_ling3_route_logits_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_route_logits_test.cpp)
target_link_libraries(superroc_ling3_route_logits_test PRIVATE superroc_ling3)
# It DEFINES the reference __global__ kernel, so it must be compiled as HIP, not as the
# host compiler the other test tools use.
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_route_logits_test.cpp
  PROPERTIES LANGUAGE HIP)

# The 2D register-tiled router-logits GEMM. NOT bit-identical by
# design -- this reports max_abs / max_rel against the kernel
# it replaces and how many top-8 picks move per token, which is what can move a text.
# Compiled as HIP: it defines the reference __global__ kernel.
add_executable(superroc_ling3_route_gemm_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_route_gemm_test.cpp)
target_link_libraries(superroc_ling3_route_gemm_test PRIVATE superroc_ling3)
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_route_gemm_test.cpp
  PROPERTIES LANGUAGE HIP)

# The token-count crossover between the 2D register-tiled router
# GEMM and the kernel it replaces. EXCLUDE_FROM_ALL: built by name.
add_executable(superroc_ling3_route_gemm_bench EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_route_gemm_bench.cpp)
target_link_libraries(superroc_ling3_route_gemm_bench PRIVATE superroc_ling3)
set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/ling3_route_gemm_bench.cpp
  PROPERTIES LANGUAGE HIP)
endif()

# Tokenizer parity probe. Reads the GGUF vocabulary and
# nothing else -- no weights, no engine, no GPU -- and prints the ids
# LingTokenizer::Encode produces for a text file. Compiles the tokenizer and the
# GGUF reader directly instead of linking superroc_ling3, so the target never pulls
# in the ROCm backend or the HIP kernels. EXCLUDE_FROM_ALL: built by name.
add_executable(superroc_ling3_tokenize EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_tokenize_dump.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/src/core/gguf_reader.cpp
  ${PROJECT_SOURCE_DIR}/src/core/host_memory.cpp
  ${PROJECT_SOURCE_DIR}/src/core/rocm_fp4/fp4_steps.cpp
  ${PROJECT_SOURCE_DIR}/src/core/quant/ggml_dequant.cpp
  ${PROJECT_SOURCE_DIR}/src/core/quant/packed16.cpp)
target_include_directories(superroc_ling3_tokenize PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_ling3_tokenize PRIVATE ICU::uc ICU::i18n)

# tokenizer.ggml.normalizer.nfc on the Ling tokenizer: NFD / NFC spellings encode
# to the same ids when the key is set (the 3.2 file), ASCII is untouched either
# way. CPU only, same self-contained sources as the parity probe above.
add_executable(superroc_ling3_tokenizer_nfc_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/ling3_tokenizer_nfc_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/src/core/gguf_reader.cpp
  ${PROJECT_SOURCE_DIR}/src/core/host_memory.cpp
  ${PROJECT_SOURCE_DIR}/src/core/rocm_fp4/fp4_steps.cpp
  ${PROJECT_SOURCE_DIR}/src/core/quant/ggml_dequant.cpp
  ${PROJECT_SOURCE_DIR}/src/core/quant/packed16.cpp)
target_include_directories(superroc_ling3_tokenizer_nfc_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_ling3_tokenizer_nfc_test PRIVATE ICU::uc ICU::i18n)

# Host test for the Ling MTP depth rule (depth_rule.hpp). CPU only.
add_executable(depth_rule_test EXCLUDE_FROM_ALL depth_rule_test.cpp)
target_compile_options(depth_rule_test PRIVATE -Wall -Wextra -Werror)
