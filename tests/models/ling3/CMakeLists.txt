# Ling-3 (bailingmoe3) checks. The two below need the HIP engine and a real
# artifact; the chat-render goldens at the bottom run on any host.
#
# ling3_ppl computes perplexity on a text file with llama-perplexity's window
# rule. It is EXCLUDE_FROM_ALL and takes the model/text paths on its command
# line, like the other Ling-3 drivers under tools/, so a default build never
# depends on a model being present.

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
endif()
