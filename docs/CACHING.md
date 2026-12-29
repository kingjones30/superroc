# Prompt Cache

Every turn of a chat sends the whole conversation again. The server keeps the
work it already did, so the next turn reads only what is new. This page is
for users; [KV-CACHE.md](KV-CACHE.md) is the technical reference.

## What you get

- The second turn of a chat reads only what is new.
  [Finding reuse](KV-CACHE.md#finding-reuse)
- An edited or branched chat continues from the nearest saved point.
  [Worked example](KV-CACHE.md#worked-example)
- A chat survives a restart, because saved points are also kept on the disk.
  [The disk tier](KV-CACHE.md#the-disk-tier)
- Several chats that start the same way pay for the shared beginning once.
  [Concurrent requests](KV-CACHE.md#concurrent-requests-sharing-a-prefix)

## What was repaired, and when

Repairs a user notices, from the cache entries of [CHANGELOG.md](../CHANGELOG.md).
The test column names a file under `tests/`; it guards the entry.

| Version | Before | Now | Test (under `tests/`) |
| --- | --- | --- | --- |
| 0.22.7 | Flint repeat over 2,048 tokens differed. | The same reply as the first. | functional/cache_edits.py |
| 0.25.0 | Drafting stopped on a cache hit. | Turn two fast again. | models/inkling2/inkling2_dspark_resume_test.cpp |
| 0.26.3 | Disk tier off unless set by hand. | On by default, 8 GiB. | cli/cache_disk_auto_test.cpp |
| 0.27.0 | NemoChonk cache was fixed at 0.5 GB. | Up to 32 GiB; long chats read only new. | functional/cache_growth.py |
| 0.27.0 | Gemma 4 drafter failed on cached turns. | Now answers those turns. | cli/gemma4_draft_context_test.cpp |
| 0.27.0 | Gemma 4 read up to 2,047 tokens again each turn. | Reads only what is new. | functional/cache_growth.py |
| 0.27.0 | Every saved state copied the whole chat. | Saved states share rows. | cache/checkpoint_test.cpp |
| 0.27.0 | A busy machine kept few copies. | Keeps one chat's worth at least. | functional/cache_rotation.py |
| 0.27.0 | Disk cache fixed at 8 GiB. | Sized from the model, 8 to 32 GiB. | cli/cache_disk_auto_test.cpp |
| 0.27.0 | A restart saved the whole chat again. | Only new rows are saved. | cli/component_text_cache_test.cpp |
| 0.27.1 | A linked cache folder stopped the load. | RAM only, `reason=not_private`. | cli/cache_disk_auto_test.cpp |
| 0.27.2 | With no thread left, the process ended. | Reads with fewer threads. | core/run_on_threads_test.cpp |

## Measured

An agent-like chat that grows by a tool result of about 600 tokens each turn, on the public release 0.27.1 with the public
file Qwen3.8 27B FAST-w2 and the DFlash2 drafter (Strix Halo, thinking off, temperature 0, 2026-12-29):

| Turn | Prompt tokens | From the cache | First token after |
| --- | ---: | ---: | ---: |
| 1 | 23,730 | 0 | 39.6 s |
| 2 | 24,418 | 23,793 | 1.3 s |
| 8 | 28,500 | 27,876 | 1.4 s |
| the last message edited | 27,900 | 27,876 | 0.3 s |

The second turn of a short chat, version 0.27.3, one row for each model whose files gave the same count:

| Model | Prompt tokens from the cache in turn two |
| --- | ---: |
| Qwen4 35B LEAN | 1,335 of 1,359 |
| Qwen4 35B FAST and COHERENT | 1,335 of 1,359 |
| Qwen3.8 27B LEAN, FAST and COHERENT | 1,360 of 1,391 |
| Inkling 2 Mini LEAN, FAST and COHERENT | 1,450 of 1,467 |
| Muse Glimmer 1.5 | 1,407 of 1,423 |
| Gemma 4 31B FAST and COHERENT | 1,358 of 1,386 |
| Gemma 4 26B FAST and COHERENT | 1,358 of 1,386 |
| Flint 1.1 FAST | 1,211 of 1,223 |

[tools/factory/smoke.py](../tools/factory/smoke.py) sends a long prompt and a second turn over it, reads
`usage.prompt_tokens_details.cached_tokens` and fails if less than 90 % was reused.

## Check it yourself

Start a server as [SERVER.md](SERVER.md) shows, then send the first turn:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"max_completion_tokens": 8,
       "messages": [{"role": "user", "content": "Reply with only ALPHA."}]}'
```

Send it again with the answer and a follow-up, as the second turn:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"max_completion_tokens": 8,
       "messages": [{"role": "user", "content": "Reply with only ALPHA."},
                    {"role": "assistant", "content": "ALPHA"},
                    {"role": "user", "content": "Reply with only BETA."}]}'
```

In the second answer, `usage.prompt_tokens_details.cached_tokens` is the number
of tokens that came from the cache, and `usage.prompt_tokens` is the whole
prompt. The Responses API reports the same count as
`usage.input_tokens_details.cached_tokens`; `/v1/messages` reports it as
`usage.cache_read_input_tokens`. These fields are documented under
[Chat Completions Adapter](SERVER.md#chat-completions-adapter).

## Known limits today

- Only an exact start can be reused: "Both require an **exact prefix match**."
  ([Finding reuse](KV-CACHE.md#finding-reuse))
- After a restart or an eviction, a request "restores the nearest stored entry
  and re-prefills up to 2048 tokens", and the reply "can differ from a cold
  run". ([The disk tier](KV-CACHE.md#the-disk-tier))
- Disk saved points are "spaced at least 2048 tokens apart", so short turns add
  no new one. ([The disk tier](KV-CACHE.md#the-disk-tier))
- The disk tier "falls back to RAM only with a warning when the directory is
  unwritable, read-only, a link, another user's or too small."
  ([The disk tier](KV-CACHE.md#the-disk-tier))
- RAM keeps "128 immutable checkpoint records", under a 32 GiB cap.
  ([What gets retained](KV-CACHE.md#what-gets-retained),
  [Limits](KV-CACHE.md#limits))
- One cache serves one server and one model: "The prompt cache is shared by
  every client of one server and model."
  ([Authentication and Exposure](SERVER.md#authentication-and-exposure))
- Qwen3.8-Flash-Next uses the component cache, not this one.
  ([Flash-Next budgets](KV-CACHE.md#flash-next-budgets))
