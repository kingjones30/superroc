# Subagents API (`POST /v1/subagents`)

Status: on by default since Super Roc 0.27.0; opt-in in 0.26

`POST /v1/subagents` runs a bounded batch of independent named tasks
over one shared conversation context and returns one structured result
per task. It is built for an external application that fans work out
to sub-agents: the application owns the roster and the follow-up, the
server only generates text.

For steps that build on each other, streaming, JSON results or a judge, see
[`POST /v1/orchestrations`](ORCHESTRATOR.md), which also has a table of all ways
to run several tasks at once.

The endpoint is model-independent. Every task runs through the same
in-process chat pipeline as `POST /v1/chat/completions` on the loaded
model, so any already-supported LLM works without model-specific
code.

## Turn it off

The route exists on every text server. `--no-orchestrator` removes it together
with [`POST /v1/orchestrations`](ORCHESTRATOR.md); both then answer `404` like any
unknown path. `--enable-subagents`, which 0.26 needed, is accepted and changes
nothing. The usual `--api-key` gate covers the endpoint unchanged. Operator limits
(all must be positive):

| Flag | Default | Meaning |
| --- | ---: | --- |
| `--subagents-max-tasks` | 16 | Tasks accepted in one request |
| `--subagents-max-concurrency` | 4 | Tasks generating at once |
| `--subagents-max-tokens-per-task` | 4096 | Per-task completion-token cap |
| `--subagents-max-total-tokens` | 16384 | Sum of per-task caps per request |

## Request

```json
{
  "model": "test-model",
  "messages": [
    {"role": "system", "content": "Answer in one short sentence."},
    {"role": "user", "content": "Project notes: the cache is append-only."}
  ],
  "tasks": [
    {"id": "summary", "prompt": "Summarize the notes.", "max_tokens": 128},
    {"id": "risks", "prompt": "Name one risk in the notes."}
  ],
  "max_tokens": 256,
  "temperature": 0.2
}
```

Example call:

```sh
curl http://127.0.0.1:8080/v1/subagents \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <key>' \
  -d @batch.json
```

Fields:

- `model` (required): the served model ID, checked exactly as on the
  chat endpoint (`--accept-any-model-name` applies here too).
- `messages` (optional): the shared context, in the usual chat
  message shape (text content only; images are refused). It is copied
  per task and never modified, so no task sees another task's prompt
  or reply. At most 256 messages.
- `tasks` (required): 1 to `--subagents-max-tasks` entries. Each task
  is `{"id", "prompt", "max_tokens"?}` and nothing else. `id` is a
  unique string of 1 to 128 bytes without control characters.
  `prompt` is a non-empty string of at most 65536 bytes; it is sent
  as a final user message after the shared context.
- `max_tokens` (optional): default completion-token limit per task. A
  task value wins over the request value. Tasks without either share
  equally what the others leave of the aggregate cap, up to the server
  default and the per-task cap, so every task is finite: 16 such tasks
  get 1,024 tokens each with the default limits.
- `max_total_completion_tokens` (optional): client-side aggregate
  cap. It may lower, never raise, the operator cap.
- Shared sampling controls (`temperature`, `top_k`,
  `top_p`, `min_p`, `min_keep`, `seed`, `repeat_penalty`,
  `repeat_last_n`, `frequency_penalty`, `presence_penalty`,
  `cache_prompt`, `stop`) and all [reasoning
  controls](SERVER.md#reasoning-controls) apply to every task with
  chat-endpoint semantics.

Any other field is refused with `400 unsupported_field` before
dispatch. That includes `stream: true` (the endpoint is buffered
only; `stream: false` is accepted), `tools`, `tool_choice`,
`response_format` and `logprobs`: a subagent declares no tools, so it
can only generate text. It gets no filesystem, shell or network
access and cannot name a remote target.

## Response

Validation failures (malformed JSON, duplicate task IDs, budget
overruns, unknown fields, a model that is not served) refuse the
whole request before any task runs, with the usual
`{"error": {"message", "type", "code"}}` shape. Once dispatched, the
endpoint answers `200` with a result or an error for every task ID,
in input order:

The reply below is the exact output of the request example above
against a CPU fake backend that answers the first task and refuses
the second with `queue_full` (per-task `usage` trimmed to its first
fields; the real object is the full chat usage object):

```json
{
  "id": "subagents-xr60k65bxqlp80nu60dc",
  "object": "subagents.batch",
  "created": 1797308945,
  "model": "test-model",
  "results": [
    {
      "id": "summary",
      "status": "completed",
      "content": "The cache only appends.",
      "finish_reason": "stop",
      "usage": {"prompt_tokens": 89, "completion_tokens": 23, "total_tokens": 112}
    },
    {
      "id": "risks",
      "status": "failed",
      "error": {"message": "queue is full", "type": "server_error", "code": "queue_full"}
    }
  ],
  "usage": {"prompt_tokens": 89, "completion_tokens": 23, "total_tokens": 112},
  "counts": {"total": 2, "completed": 1, "failed": 1, "cancelled": 0}
}
```

- `status` is `completed`, `failed`, or `cancelled`. A completed
  result carries `content` (plus `reasoning_content` when the model
  produced it), `finish_reason`, and the chat endpoint's per-request
  `usage` object.
- A failed result carries the same stable error `code` the chat
  endpoint would return (`queue_full`, `context_length_exceeded`, and
  so on). Internal failure detail stays in the server log; the reply
  only says `generation failed`.
- A reply whose limit was used up before its text began, mostly by a
  thought, is `failed` with the code `no_text`. It keeps an empty
  `content`, `reasoning_content`, `finish_reason` and `usage`. The
  message says whether `max_tokens` ended it or a full context. Raise
  `max_tokens` or make room (a shorter prompt, a larger `--context`),
  or send `"enable_thinking": false`.
- Top-level `usage` sums the tasks that have one. Server metrics count
  each task exactly like one chat request.

## Execution model

- Tasks dispatch in-process through the text scheduler: no recursive
  HTTP, no background jobs. The handler returns only after every task
  has finished, failed, or been cancelled, so no orphan work outlives
  the request.
- At most `--subagents-max-concurrency` tasks generate at once; the
  scheduler's own queue, per-client, session, timeout, and context
  limits apply per task as usual. With one execution slot, which is the
  default, the batch simply runs sequentially: start the server with
  `--sessions 4` to have four tasks written at once.
- Disconnecting cancels the batch through the normal request
  cancellation path: in-flight tasks stop and undispatched tasks
  never start. Tasks already finished keep their results.
- The aggregate budget (the sum of effective per-task token limits)
  is checked before dispatch, so an over-budget batch never starts
  partial work. Limits that do not fit together, or that leave fewer
  than 256 tokens for each task without one, are refused with
  `token_budget_exceeded`.
- Prompt-cache behavior is the chat behavior: tasks sharing a context
  prefix reuse it, and `cache_prompt: false` opts out per request.

## Limits of this version

- Buffered replies only; there is no streaming and no per-task
  progress.
- Text only: no image input, no tools, no structured output formats,
  no logprobs.
- Sampling and reasoning controls are shared by all tasks; only
  `max_tokens` varies per task. A shared `seed` therefore seeds every
  task identically.
- One model per batch: the model the process serves.
- No persistence: batches are not stored, listed, or resumed. A
  cancelled or failed task is retried by sending it again.
