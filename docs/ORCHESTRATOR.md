# Orchestrator

One model on one machine can work on several parts of a job at once. All parts share what they have in common: a long text
that every part needs is read once. The orchestrator is the part of the server that does this, in four forms. It needs no
other process and no client library, and it is on in every text server.

## Which form fits

| You have | Use | Your client |
| --- | --- | --- |
| a chat client or agent that you do not want to change | the model name [`NAME:team`](#nameteam): the model itself hands out parts of its work | changes one name |
| one question that deserves several answers | [`n`](#several-replies-to-one-request-n) on `/v1/chat/completions` | sends one more field |
| a list of independent questions about the same material | [`POST /v1/subagents`](API-SUBAGENTS.md): one buffered reply with a result for each | sends one request |
| steps that build on each other, a stream of events, JSON results, or a judge | [`POST /v1/orchestrations`](#plans-post-v1orchestrations) | sends a plan |

In all four the server writes text and nothing else. It opens no files, runs no programs and calls no addresses; tools stay
with your client. Five programs to start from are in [`examples/orchestrator`](../examples/orchestrator): curl, Python with
the standard library, Python with the OpenAI client, JavaScript, and a small agent that reviews a folder.

## Start the server

```sh
superroc serve --sessions 4 llm -m model.gguf
```

`--sessions` is how many replies the model writes at the same time. **Its default is 1: everything below works with it, but one
part after another.** Each session takes memory for a context of its own, so name a `--context` that your job needs if the
model's full one is too large for four. The orchestrator starts up to 4 parts at once by itself; for more, raise
`--subagents-max-concurrency` as well.

## A first plan

```sh
curl http://127.0.0.1:8080/v1/orchestrations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "max_tokens": 300,
    "enable_thinking": false,
    "messages": [{"role": "system", "content": "Answer from the report. <the report>"}],
    "tasks": [
      {"id": "cause",  "prompt": "What was the cause?"},
      {"id": "damage", "prompt": "Who was affected, and for how long?"}
    ],
    "final": {"prompt": "Write a note to the customers. Use this:\n{{cause}}\n{{damage}}"}
  }'
```

`cause` and `damage` are written at the same time. `{{cause}}` in the last prompt is replaced by the text of that task, so
the last one waits for both. A thought counts against `max_tokens`: on a model that thinks, leave room for it or turn it off,
as here. The reply comes when all is done; the note is in `output`, each task's own text in `results`:

```json
{
  "id": "orch-3f0c...",
  "object": "orchestration",
  "created": 1798102965,
  "model": "test-model",
  "status": "completed",
  "results": [
    {"id": "cause", "status": "completed", "content": "The disk of the database was full.", "finish_reason": "stop",
     "usage": {"prompt_tokens": 214, "completion_tokens": 9}, "depends_on": [],
     "started_ms": 1798102965120, "finished_ms": 1798102965380},
    {"id": "damage", "status": "completed", "content": "...", "depends_on": []},
    {"id": "final", "status": "completed", "content": "Dear customers, ...", "depends_on": ["cause", "damage"]}
  ],
  "output": "Dear customers, ...",
  "usage": {"prompt_tokens": 655, "completion_tokens": 96, "total_tokens": 751,
            "completion_tokens_details": {"reasoning_tokens": 0},
            "orchestration": {"wall_ms": 1130, "task_ms_sum": 1690, "max_parallel": 2, "cached_prompt_tokens": 410}},
  "counts": {"total": 3, "completed": 3, "failed": 0, "cancelled": 0, "skipped": 0}
}
```

(The numbers are made up to show the shape, and the shorter results leave out fields.)

## Plans: `POST /v1/orchestrations`

### Fields of the request

| Field | Meaning |
| --- | --- |
| `model` | the served name, as on the chat route |
| `messages` | what every task knows, in the usual chat form; text only, at most 256 messages |
| `tasks` | 1 to 16 tasks, see below |
| `final` | one more task that runs last; its `id` is `final` unless you name it |
| `stream` | `true` sends [events](#stream) while the tasks write |
| `max_concurrency` | how many replies may be written at once, up to the server's `--subagents-max-concurrency` |
| `timeout_ms` | time for the whole plan; 600,000 (ten minutes) when absent |
| `max_total_completion_tokens` | the most tokens the plan may write; lowers the server's limit, never raises it |
| `max_tokens`, `stop`, `cache_prompt`, sampling fields, [reasoning fields](SERVER.md#reasoning-controls) | for every task that does not set its own |

### Fields of a task

| Field | Meaning |
| --- | --- |
| `id` | a name of your choice, unique in the plan, 1 to 128 bytes; without a dot if other tasks refer to it |
| `prompt` or `messages` | what is asked, added after the shared messages; exactly one of the two, 65,536 bytes at most |
| `system` | instructions for this task only |
| `depends_on` | tasks that must be completed first; those named in the text are added by themselves |
| `references` | `false`: `{{...}}` in this task is ordinary text |
| `response_format` | JSON mode or a JSON schema, as on the chat route; not on the request, only on the task that needs it |
| `best_of`, `judge` | write 1 to 4 candidates and keep the best, see [below](#the-best-of-several-candidates) |
| `max_tokens`, `stop`, `cache_prompt`, sampling fields, reasoning fields | win over the ones of the request |

Reasoning fields are merged by what they ask for, not by name: a task's `enable_thinking: false` wins over the request's
`reasoning_effort: "high"`, and a task that only turns thinking on keeps the request's level.
A task with `reasoning_budget_tokens: -1` uses the server's thinking limit for that task's reply length.
Omitting the task limit or passing `null` keeps the request's limit.

**No tools.** `tools` is refused here. If your agent's steps need tools, run the tools in your client and put what they returned
into a task, or use `NAME:team`, which works with the tools your client declares.

### Results of other tasks

`{{id}}` in a prompt, a message or `system` is replaced by the text of that task, and `{{id.field}}` by one text field of it
when it is a JSON object. This holds for what you write for that one task. The shared `messages` stay as they are for every
task, whatever braces they hold. Naming a task is enough to wait for it. A `final` without `depends_on` waits for every task
that no other task waits for, **but it knows only the results it names.** Text that was put in is never searched again.

Braces that name no task refuse the plan (`bad_reference`), because they are usually a typing mistake. When a task carries
somebody else's text, such as a mail, a template or a source file, set `"references": false` on it. Otherwise a file with
`{{ user.name }}` in it stops your job.

### What is read once, and what is not

Everything up to the first difference between two tasks is read once and kept. So the long common text belongs into the
shared `messages`, and what differs into `prompt`, at the end. `system` of a task goes into the first system message, in front
of the other shared messages: those are then read again for that task. Use it when the shared text is short, or when it is
all in the system message; then only what follows the shared instructions is new.

A second plan with the same `messages` finds them in the cache too, and so does a chat request that begins with them.

### The best of several candidates

`best_of: 4` writes four candidates with the seeds `seed` to `seed + 3` and then asks the model for the number of the best
one. The judge sees the whole task and the candidates; it does not think, writes at most 32 tokens at temperature 0, and
ignores the task's `response_format` and `stop`. A model that [always thinks](SERVER.md#reasoning-controls) judges at its
weakest level, with at most 1,024 tokens, 768 of them for its thought. `judge` replaces the question it is asked. The first number from 1 to
`best_of` in its reply counts. Use a temperature above 0, or all candidates are the same.

The result then has `best_of: {n, chosen, judged}`. `judged` is false when the judge failed, ran into the time limit or named
no candidate: the task is still completed, with the first candidate that has a text. A client that goes away while the judge
runs cancels the task.

Every candidate and every judge counts against `max_concurrency` and against the total of tokens, like any other reply. Four
tasks with `best_of` 4 are 20 replies.

### How long may a reply be

| Limit | Default | Server option |
| --- | ---: | --- |
| tokens of one task | 4,096 | `--subagents-max-tokens-per-task` |
| tokens of the whole plan | 16,384 | `--subagents-max-total-tokens` |
| tasks of a plan, `final` included | 16 | `--subagents-max-tasks` |
| replies written at once | 4 | `--subagents-max-concurrency` |

`max_tokens` of a task counts once for each candidate, and a judge counts 32. Tasks without a `max_tokens` of their own,
nor one of the request, share equally what the others leave of the total, up to the limit of one task and up to the
server's own default (`-n`, when it is set): 16 such tasks get 1,024 tokens each, and with `-n 512` they get 512. The plan
is refused (`token_budget_exceeded`) when the named limits do not fit together, or when fewer than 256 tokens would be
left for each. A thought counts too: with thinking on, leave room for it.

A reply that was cut has `finish_reason: "length"`; its task still counts as completed. When the limit was used up before the
first word of the text, mostly by a thought, the task is failed with the code `no_text`. The context can be full before the
limit is reached: the message of the error says which of the two it was, and what helps. Its result still has
`reasoning_content`, `finish_reason` and `usage`, and the tasks that wait for it are skipped instead of working with nothing.

### Order

A task starts when everything it waits for is completed. Of the tasks that are ready, those with the longest way still
behind them start first. More tasks than `max_concurrency` wait inside the server; you need not send them in portions.
Several clients at the same time share the sessions; a plan does not keep others out, because each of its replies takes its
place in the same queue as a chat request.

### Stream

With `"stream": true` the reply is a stream of server-sent events (`event: NAME`, `data: JSON`). All data objects have `id` and
a `sequence` that counts from 0.

| Event | Data |
| --- | --- |
| `orchestration.created` | `plan: [{id, depends_on}]` |
| `task.started` | `task` |
| `task.reasoning_delta` | `task`, `delta`: a piece of the thought, before the content |
| `task.delta` | `task`, `delta`: a piece of the text. Pieces of different tasks are mixed; `task` says whose they are |
| `task.completed` | `task`, `result` as in the buffered reply. Sent when the task ends, before any task that waits for it starts |
| `task.failed`, `task.skipped`, `task.cancelled` | `task`, `error`; a failed task that wrote something has its `result` too |
| `output.delta` | `delta`: the pieces of `final` (or of the only last task) once more, for a client that shows only the end |
| `orchestration.completed` | the whole buffered reply |

`data: [DONE]` ends it. With `best_of` the text comes in one piece, when the judge has chosen. Buffered and streamed runs of
one plan end with the same object, apart from ids and times. While nothing is written, comment lines keep the connection open.

### When something goes wrong

**Before anything runs** a plan that cannot work is refused as a whole with HTTP 400 and `error.code`, see [the
list](#error-codes). An unknown model gives 404.

**After that the status is 200, also when tasks fail.** Look at `status`: `completed` (every task), `partial`, `failed` (tasks
failed and none completed) or `cancelled`. A failed task has `status: "failed"` and an `error` with a `code`, those that wait for it
become `skipped` with `dependency_failed`, and all others run to their end. `output` is null when the last task did not
complete; what the others wrote is in `results`.

**To repeat a failed task**, send a plan with that task and put the finished results you need into its text. The shared
messages come from the cache. The server keeps no plan and no result.

**Time.** When `timeout_ms` is over, running tasks stop (`cancelled`, `deadline_exceeded`), and tasks that have not started do not
start. A task that is stopped while it writes is cancelled, whatever part of its text the stream has shown.

**A client that goes away** cancels everything that is still running or waiting. Closing the connection is the way to stop a plan.

## `NAME:team`

Any OpenAI, Responses or Messages client asks for the model `NAME:team` instead of `NAME` and changes nothing else.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"test-model:team",
    "messages":[{"role":"user","content":"Compare rail, road and canal for grain: a paragraph each, then advice."}]}'
```

The model gets one extra tool, `delegate`. When it calls that tool, the server runs the parts on workers that already know
the whole conversation, hands the results back, and the model goes on. The client sees one ordinary reply. Whether a job is
split is the model's decision; many are not. `GET /v1/models` lists `NAME:team` beside `NAME`. The same name works on
`/v1/responses` and `/v1/messages`:

```sh
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"test-model:team","input":"Split this in two."}'
```

```sh
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"test-model:team","max_tokens":1024,"thinking":{"type":"disabled"},
    "messages":[{"role":"user","content":"Split this in two."}]}'
```

- **Tools of your client** work as before: the model calls them and your client runs them. A worker cannot run a tool; when it
  asks for one, the lead learns of it and can call the tool itself. A client that declares a tool named `delegate` gets 400
  `tool_name_reserved`.
- **`response_format`** applies to the last reply of the lead.
- **Streaming** sends the usual chunks. With `stream_options.include_orchestration` there are extra ones with an empty delta and
  an `orchestration` object (`task.started`, `task.completed` or `task.failed`, with `task` and `ms`).
- **Limits**: at most 4 delegations in one request, 1 to 8 parts in each. `max_tokens` bounds what the lead writes over all
  turns. Workers have the limits of one task and of a plan; parts without a limit share the total.
- **Usage** has `orchestration: {delegations, workers, worker_completion_tokens, shared_prompt_tokens, wall_ms}`.

With `--no-orchestrator` the name answers 404 `model_not_found` like any unknown model. With `--accept-any-model-name` a model called
`NAME:team` is taken on `/v1/orchestrations` and `/v1/subagents` like any other name: every task is one plain reply, without a
lead and without workers.

## Several replies to one request: `n`

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"test-model","n":4,"stream":true,"temperature":0.8,
    "messages":[{"role":"system","content":"<long shared context>"},
                {"role":"user","content":"Propose a fix."}]}'
```

`n` from 2 up to the server's `--subagents-max-concurrency` (4 by default, 8 at most) writes that many replies side by side. All
messages but the last are read once. With `seed`, reply `i` uses `seed + i`; without it each draws its own. Sampled text is
not promised to repeat from run to run. Use a temperature above 0, or the replies are the same. `{{name}}` in a message
is text here, not a reference.

The answer is a normal chat completion with `choices[0..n-1]`. A stream carries one choice index per reply
(`choices[0].index`), mixed as the tokens are written, so a client can show the copies side by side. A copy that thinks sends
its thought first, as `reasoning_content`; each index ends with its own `finish_reason`, then `[DONE]`.
`stream_options.include_usage` adds a last chunk with `usage`. `usage` sums all replies,
`prompt_tokens_details.cached_tokens` is what the shared read saved, and `usage.duplicates` is
`{wall_ms, task_ms_sum, max_parallel, cached_prompt_tokens}`.

`max_tokens` (or `max_completion_tokens`) applies to each reply and the sum must fit the server's total. A reply that fails
keeps its place in `choices` with an `error`; the others are unaffected. Refused with 400: `n` outside the range
(`invalid_n`), and `tools`, `tool_choice`, `logprobs` or a `:team` model together with `n > 1` (`unsupported_field`). With
`--no-orchestrator` only `n=1` is accepted.

## Turn it off

`--no-orchestrator` removes `/v1/subagents` and `/v1/orchestrations` (404), `NAME:team`, and `n` above 1. `--enable-subagents`, which
release 0.26 needed, is accepted and changes nothing.

## Error codes

| Code | Reason |
| --- | --- |
| `parse_error`, `invalid_body` | the body is not a JSON object |
| `missing_model`, `invalid_model`, `model_not_found` (404) | the model name |
| `missing_tasks`, `too_many_tasks`, `invalid_tasks` | `tasks` is empty, too long, or a task has a field of the wrong kind |
| `invalid_task_id`, `duplicate_task_id`, `invalid_task_prompt` | the id or the text of a task |
| `invalid_messages`, `too_many_messages` | the shared messages; pictures are refused |
| `unknown_dependency`, `dependency_cycle` | `depends_on` names no task, or tasks wait for each other (the message names them) |
| `bad_reference` | `{{...}}` names no task of the plan. When a result lacks the field of `{{id.field}}`, only the task that asks for it fails, with this code |
| `invalid_max_tokens`, `token_budget_exceeded` | a limit of a task is too high, or all together do not fit |
| `invalid_best_of`, `invalid_judge`, `invalid_response_format`, `invalid_stream`, `invalid_max_concurrency`, `invalid_reasoning`, `invalid_stop`, `invalid_cache_prompt`, `invalid_temperature` and the like | the field of that name |
| `unsupported_field` | a field these routes do not know, `tools` included |
| `not_found` (404) | the server runs with `--no-orchestrator` |

Failed tasks reuse the codes of the chat route, for example `queue_full` and `context_length_exceeded`. `no_text` means that the
limit was used up [before the text began](#how-long-may-a-reply-be). `dependency_failed`,
`deadline_exceeded` and `cancelled` are explained [above](#when-something-goes-wrong).
