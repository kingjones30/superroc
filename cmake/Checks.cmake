# Hosted CPU regression suite. Other tests remain available through CTest and
# explicit targets; adding a model oracle must not make every PR expensive.
set(superroc_pr_targets
  cache_adapter_test
  cache_adapter_lifecycle_test
  cache_ledger_test
  cache_checkpoint_test
  cache_prefix_index_test
  cache_slot_test
  cache_idle_spill_test
  cache_disk_test
  cache_disk_publication_test
  cache_streaming_test
  cache_tiered_test
  cache_retention_test
  arg_parser_test json_test model_family_test json_constraint_test grammar_draft_test gguf_reader_test gguf_identity_test
  recipe_test logprobs_json_test int4_route_file_test int4_down_route_file_test
  loom_fetch_test bundle_test
  heap_placement_test
  logit_sampler_test ggml_dequant_test packed16_test
  quote_tracker_test reply_spans_test cancellable_gate_test warmup_refusal_test
  gemma_thought_form_test
  openai_chat_test openai_chat_cut_test reasoning_wire_test http_server_test trace_test audio_websocket_test
  text_generation_scheduler_test
  component_text_cache_test text_model_runner_test continuation_disk_store_test
  bench_cli_test prompt_cli_test eval_http_client_test
  qwen_tokenizer_test qwen_chat_template_test
  qwen38_flash_next_config_test qwen38_flash_next_mtp_sampling_test
  qwen38_flash_next_continuation_layout_test
  ds4_sampling_test ds4_chat_template_test ds4_cli_test
  qwen3_asr_config_test qwen3_asr_audio_api_test
  qwen3_tts_config_test qwen3_tts_audio_api_test
  qwen_image_21_test
  video_api_test minimax_h3_sampling_test minimax_h3_runtime_test)
set(superroc_pr_tests ${superroc_pr_targets})
list(REMOVE_ITEM superroc_pr_tests
  qwen38_flash_next_config_test qwen38_flash_next_mtp_sampling_test
  qwen38_flash_next_continuation_layout_test
  ds4_sampling_test ds4_chat_template_test ds4_cli_test)
list(APPEND superroc_pr_tests
  "qwen38_flash_next\\.config" "qwen38_flash_next\\.mtp_sampling"
  "qwen38_flash_next\\.continuation_layout"
  "ds4\\.sampling" "ds4\\.template" "ds4\\.cli"
  superroc_version superroc_help serve_cli_test eval_http_test functional_runner_test
  cache_workloads_test cache_disk_faults_test
  cache_boundary_test
  recipe_env_keys_check text_model_runner_tail_capture_test
  text_model_runner_canonical_cache_test
  kernel_resources_parser_test check_docs_test check_pr_title_test)
list(JOIN superroc_pr_tests "|" superroc_pr_pattern)
add_custom_target(check-pr
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --no-tests=error
    --timeout 60 -R "^(${superroc_pr_pattern})$"
  DEPENDS superroc ${superroc_pr_targets} cache_disk_faults
  USES_TERMINAL VERBATIM)
