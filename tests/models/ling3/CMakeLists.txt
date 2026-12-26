# Ling-3 (bailingmoe3) checks. The two below need the HIP engine and a real
# artifact; the chat-render goldens at the bottom run on any host.
#
# ling3_ppl computes perplexity on a text file with llama-perplexity's window
# rule. It is EXCLUDE_FROM_ALL and takes the model/text paths on its command
# line, like the other Ling-3 drivers under tools/, so a default build never
# depends on a model being present.

# Which files draft with their own MTP block when no option was given.
add_executable(ling3_draft_default_test ling3_draft_default_test.cpp)
target_link_libraries(ling3_draft_default_test PRIVATE superroc_core)
add_test(NAME ling3_draft_default_test COMMAND ling3_draft_default_test)
set_tests_properties(ling3_draft_default_test PROPERTIES LABELS
  "cpu;models;ling3")

# The width of a prompt pass and the draft head's pieces of it.
add_executable(ling3_prompt_pass_test ling3_prompt_pass_test.cpp)
target_link_libraries(ling3_prompt_pass_test PRIVATE superroc_core)
add_test(NAME ling3_prompt_pass_test COMMAND ling3_prompt_pass_test)
set_tests_properties(ling3_prompt_pass_test PROPERTIES LABELS
  "cpu;models;ling3")

# Chat-template render goldens: RenderChat is a pure function, so this target
# runs without an artifact; chat_template.cpp compiles in directly (the full
# superroc_ling3 library is HIP-bound).
add_executable(ling3_chat_render_test
  ling3_chat_render_test.cpp
  ${PROJECT_SOURCE_DIR}/src/models/ling3/chat_template.cpp)
target_link_libraries(ling3_chat_render_test PRIVATE superroc_core)
add_test(NAME ling3_chat_render_test COMMAND ling3_chat_render_test)
set_tests_properties(ling3_chat_render_test PROPERTIES LABELS
  "cpu;models;ling3;chat_template")

# Positions of picture prompts against values from the published model code.
# vision_prompt.cpp needs the tokenizer for Prepare only; both compile in.
add_executable(ling3_image_position_test
  ling3_image_position_test.cpp
  ${PROJECT_SOURCE_DIR}/src/models/ling3/tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/src/models/ling3/vision_prompt.cpp)
target_link_libraries(ling3_image_position_test PRIVATE superroc_core)
add_test(NAME ling3_image_position_test COMMAND ling3_image_position_test)
set_tests_properties(ling3_image_position_test PROPERTIES LABELS
  "cpu;models;ling3;vision")

if(ENGINE_ENABLE_HIP)
  add_executable(ling3_ppl EXCLUDE_FROM_ALL ling3_ppl.cpp)
  # superroc_ling3's CPU backend references ReferenceModel, which lives in the
  # oracle library; name it so the link resolves exactly as the tools/ drivers
  # do (superroc_ling3_reference is EXCLUDE_FROM_ALL).
  target_link_libraries(ling3_ppl PRIVATE superroc_ling3 superroc_ling3_reference)
  set_source_files_properties(ling3_ppl.cpp PROPERTIES COMPILE_OPTIONS "-O2")
  # ling3_snapshot_test: save at the prompt end, run on, restore, and the next
  # logits match a session that stopped at the prompt (model path on the
  # command line, EXCLUDE_FROM_ALL like ling3_ppl).
  add_executable(ling3_snapshot_test EXCLUDE_FROM_ALL ling3_snapshot_test.cpp)
  target_link_libraries(ling3_snapshot_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  set_source_files_properties(ling3_snapshot_test.cpp PROPERTIES
    COMPILE_OPTIONS "-O2")
  add_executable(ling3_norm_test ling3_norm_test.cpp)
  target_link_libraries(ling3_norm_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  add_test(NAME ling3_norm_test COMMAND ling3_norm_test)
  set_tests_properties(ling3_norm_test PROPERTIES LABELS
    "gpu;hip;gfx1151;models;ling3")
  # The rotation kernel with three positions per token, against the same values.
  add_executable(ling3_image_rope_test ling3_image_rope_test.cpp)
  target_link_libraries(ling3_image_rope_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  add_test(NAME ling3_image_rope_test COMMAND ling3_image_rope_test)
  set_tests_properties(ling3_image_rope_test PROPERTIES LABELS
    "gpu;hip;gfx1151;models;ling3;vision")
  # The half-precision prompt route against sums over the decoded weights.
  add_executable(ling3_prefill16_test ling3_prefill16_test.cpp)
  target_link_libraries(ling3_prefill16_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  add_test(NAME ling3_prefill16_test COMMAND ling3_prefill16_test)
  set_tests_properties(ling3_prefill16_test PROPERTIES LABELS
    "gpu;hip;gfx1151;models;ling3")
  # The chunked prompt recurrence against the token-by-token rule.
  add_executable(ling3_kda_chunk_test ling3_kda_chunk_test.cpp)
  target_link_libraries(ling3_kda_chunk_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  add_test(NAME ling3_kda_chunk_test COMMAND ling3_kda_chunk_test)
  set_tests_properties(ling3_kda_chunk_test PROPERTIES LABELS
    "gpu;hip;gfx1151;models;ling3")
  # Prompt attention over expanded keys and values.
  add_executable(ling3_mla_wide_test ling3_mla_wide_test.cpp)
  target_link_libraries(ling3_mla_wide_test PRIVATE superroc_ling3
    superroc_ling3_reference)
  add_test(NAME ling3_mla_wide_test COMMAND ling3_mla_wide_test)
  set_tests_properties(ling3_mla_wide_test PROPERTIES LABELS
    "gpu;hip;gfx1151;models;ling3")
endif()
