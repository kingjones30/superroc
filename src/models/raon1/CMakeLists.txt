# Raon-1 mini (raon1) model package: config, weight binding, chat template and
# the scalar CPU reference forward. The tokenizer is the shared QwenTokenizer
# in superroc_core with its "raon" pre type; GPU kernels and serving are not
# part of this package yet.
#
# The scalar oracle is built only by explicit validation targets, not by
# production or routine checks: it decodes every weight on the fly and is
# unusable at speed.
add_library(superroc_raon1 STATIC
  chat_template.cpp
  config.cpp
  weights.cpp)

target_include_directories(superroc_raon1 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(superroc_raon1 PUBLIC superroc_core Threads::Threads)

add_library(superroc_raon1_reference STATIC EXCLUDE_FROM_ALL
  reference.cpp)
target_link_libraries(superroc_raon1_reference PUBLIC superroc_raon1)

# The reference decodes every weight on the fly; unoptimized it is far too
# slow even as an oracle, so it keeps -O2 in every configuration.
set_source_files_properties(reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# The scalar oracle walks ~3e9 weight elements per token; parallelising over
# output rows only keeps every row's accumulation order intact.
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(superroc_raon1_reference PUBLIC OpenMP::OpenMP_CXX)
endif()

# Loads the Q8_0 file, binds every tensor, renders one user turn through
# the chat template and decodes greedily on the CPU oracle. No HIP, no GPU.
add_executable(raon1_reference_test EXCLUDE_FROM_ALL
  raon1_reference_test.cpp)
target_link_libraries(raon1_reference_test PRIVATE superroc_raon1_reference)
set_source_files_properties(raon1_reference_test.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# ---------------------------------------------------------------------------
# The ROCm executor. engine.cpp is the decode step in reference.cpp's op
# order; raon1_kernels.hip owns only the hyper-connections, the erase/write
# gate and the merged gate|up expert projection. Everything else
# links from the shared packages: the qwen Q8_0 / F32 GEMV and the inkling2
# router/SiTU come from superroc_core, the KDA and MLA blocks from
# superroc_ling3. Built by name, never part of the default suite -- it needs
# the 30 GB artifact and a free GPU.
#
# raon1_kernels.hip keeps the project's plain -O3: no -ffast-math, so the
# hyper-connection kernel's sum-of-squares and Helmert products keep their
# written order (the reference accumulates them in this exact sequence).
# ---------------------------------------------------------------------------
if(ENGINE_ENABLE_HIP)
  add_library(superroc_raon1_gpu STATIC EXCLUDE_FROM_ALL
    engine.cpp
    raon1_kernels.hip
    raon1_spec_target.cpp)
  target_include_directories(superroc_raon1_gpu PUBLIC ${PROJECT_SOURCE_DIR})
  set_source_files_properties(raon1_kernels.hip PROPERTIES LANGUAGE HIP)
  # C++20 like the rest of the tree: raon1_kernels.hip includes the qwen
  # decoder header, whose gguf_reader.hpp relies on std::span.
  set_target_properties(superroc_raon1_gpu PROPERTIES HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_options(superroc_raon1_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(superroc_raon1_gpu PUBLIC superroc_raon1
    superroc_core superroc_ling3 hip::host)

  # Per-op GPU-vs-CPU check on the prompt's last position, greedy
  # 64 ids against llama.cpp's, decode tokens/s.
  add_executable(raon1_gpu_test EXCLUDE_FROM_ALL raon1_gpu_test.cpp)
  set_source_files_properties(raon1_gpu_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(raon1_gpu_test PRIVATE superroc_raon1_gpu
    superroc_raon1_reference)

  # Gate and micro-benchmark for ling3's WIDE m-row split-K attention
  # partial (all heads of a 33..64-head model in one workgroup; the path
  # behind SUPERROC_RAON1_MLA_WIDE=1). `bits` compares the part_* buffers
  # and the reduce output byte-for-byte against the grouped kernel.
  add_executable(raon1_mla_wide_test EXCLUDE_FROM_ALL raon1_mla_wide_test.cpp)
  set_source_files_properties(raon1_mla_wide_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(raon1_mla_wide_test PRIVATE superroc_raon1_gpu)

  # The quality gates on the engine. raon1_ppl is the perplexity scored like
  # llama-perplexity (decode step or batched prompt pass); raon1_chat runs
  # the six prompts greedily against llama-server replies, the sampled texts
  # and the decode bench. Both need a resident artifact and a free GPU.
  # raon1_dflash_bench is the speculative end-to-end run: the plain greedy
  # continuation against the same one with the DFlash drafter on this target.
  foreach(tool raon1_ppl raon1_chat raon1_dflash_bench)
    add_executable(${tool} EXCLUDE_FROM_ALL ${tool}.cpp)
    set_source_files_properties(${tool}.cpp PROPERTIES COMPILE_OPTIONS "-O2")
    target_link_libraries(${tool} PRIVATE superroc_raon1_gpu)
  endforeach()

  # Split-K decode attention against the serial kernel at this family's MLA
  # shapes, on synthetic tensors (n_pos 64 / 2048 / 8192 / 30000). A unit
  # gate only; it needs a free GPU, not the artifact.
  add_executable(raon1_mla_splitk_test EXCLUDE_FROM_ALL
    raon1_mla_splitk_test.cpp)
  set_source_files_properties(raon1_mla_splitk_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(raon1_mla_splitk_test PRIVATE superroc_ling3
    hip::host)

  # The MLA absorb matvecs (q absorption, latent reduce, output de-absorption)
  # against the split-K path at 2K / 8K: a unit gate for the BF16 load
  # copy and the m-row batching too. Synthetic tensors only.
  add_executable(raon1_mla_absorb_test EXCLUDE_FROM_ALL
    raon1_mla_absorb_test.cpp)
  set_source_files_properties(raon1_mla_absorb_test.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_link_libraries(raon1_mla_absorb_test PRIVATE superroc_raon1_gpu)
endif()
