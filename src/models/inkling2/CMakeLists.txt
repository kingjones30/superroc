# INK: the Inkling 2 package joins superroc_core, the same way the other
# Qwen-chassis families do. The HIP sources build in this directory.
target_sources(superroc_core PRIVATE
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/inkling2_chat.cpp
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/inkling2_weights.cpp
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/dspark/dspark_weights.cpp
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/dspark/dspark_forward.cpp
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/dspark/dspark_backend.cpp
  ${PROJECT_SOURCE_DIR}/src/models/inkling2/vision/prompt.cpp)

if (ENGINE_ENABLE_HIP)
  target_sources(superroc_core PRIVATE
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_kernels.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_moe_wide.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_split_head.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_router_fused.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_ctrl_fused.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_bf16_shadow.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_decode_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_full_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill_attention.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/vision/preprocess.cpp
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/vision/encoder.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/hip/inkling2_prefill.hip
    ${PROJECT_SOURCE_DIR}/src/models/inkling2/dspark/dspark_gpu.hip)
endif()
