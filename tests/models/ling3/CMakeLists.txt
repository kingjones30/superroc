# Ling-3 (bailingmoe3) checks that need the HIP engine and a real artifact.
#
# ling3_ppl computes perplexity on a text file with llama-perplexity's window
# rule. It is EXCLUDE_FROM_ALL and takes the model/text paths on its command
# line, like the other Ling-3 drivers under tools/, so a default build never
# depends on a model being present.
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
