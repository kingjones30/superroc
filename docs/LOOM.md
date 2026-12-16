# AMD Loom text packages in Super Roc

The experimental `serve loom` command runs a locally installed AMD Loom text
package. Super Roc owns the public HTTP listener, request size and connection
limits, API key, CORS and stream transport. A private AMD `loom-serve` process
compiles and runs the package's selected Loom source or LoomBC programs.
That process owns weight preparation, tokenizer, chat templates, context
capacity, scheduling and speculative decoding. No architecture allowlist or
GGUF conversion is involved. Native model commands and defaults stay unchanged.

## Run a trusted package

Install the AMD HRX Loom 0.3 SDK for your device and prepare the complete
package in advance. Use an installed schema 1 model card with a text service
using ABI 1 or 2. The SDK also accepts development cards with unversioned
exports. The installed card may already select its preset. When a choice is
required, use the exact preset name declared in that package.

```sh
superroc serve --host 127.0.0.1 --port 8080 loom \
  --loom-serve /opt/loom/bin/loom-serve \
  --model /srv/models/my-loom-model/model.json --preset chat
```

A directory containing `model.json` also works. `--loom-serve` must be the
absolute path to a trusted SDK executable outside the model directory.
Use a dedicated package folder. Super Roc spawns the worker directly with
`--device=amdgpu`, `--model_capacity=1` and a private Unix socket.
For a CPU-compatible Loom fixture, select `--loom-device task` to use the SDK's
task driver, fixed pools and one worker. The model must support that device.
The server waits
up to 300 seconds for a prepared text service in `/v1/models`. Check the
worker's stderr for missing weights, incompatible exports or device errors.

Only load trusted, verified artifacts. Loom programs execute code on the host
or GPU. Process separation and the private socket do not sandbox that code.
Use OS isolation appropriate for the workload. Super Roc does not fetch
models or SDKs. The worker environment omits inherited API keys and Hub tokens,
and uses a minimal PATH. It can still read files accessible to its user.
Server termination normally stops the worker and removes the socket.

## Send chat requests

Read the published ID and context and output limits before sending requests.
Add an Authorization bearer header when using the standard server API key.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"use-the-published-id","messages":[{"role":"user","content":"Write two sentences about rain."}],"max_tokens":96,"stream":true,"stream_options":{"include_usage":true}}'
```

Set `stream` to false for a single completion. The adapter passes the request
body through intact and only uses fixed local routes. Depending on the card,
an MTP or other draft preset may be available. Choose it with `--preset`
when the necessary assets are installed. Context, drafting policy, sampling,
reasoning and tool behavior belong to the selected package. Check its model
documentation before relying on optional fields.

| Endpoint | Behavior |
| --- | --- |
| GET /health, /ready and server probe aliases | Report worker inference availability |
| GET /v1/models, /models | Return the prepared deployment and SDK capabilities |
| POST /v1/chat/completions | Text messages, JSON or streaming SSE, one choice |
| POST /v1/chat/completions/input_tokens | Requires the SDK input count capability |
| POST /tokenize, /detokenize | Require an exposed tokenizer |

The whitelist excludes runtime administration, registration, uploads, raw
completions, multimodal input, Responses and unrelated server routes. The
gateway rejects multiple choices and logprobs. Unknown model IDs return 404.
Unavailable token operations return 501. SDK errors before streaming preserve
their HTTP status and JSON body. A truncated stream generates an error event.
Nonstream responses are limited to 32 MiB and inference requests to 30 minutes.

## Validation

```sh
cmake --build build --target loom_runtime_test
ctest --test-dir build -R '^loom_runtime_test$' --output-on-failure
```

The CPU fixture checks private worker startup, model discovery, supported and
unsupported ABI cards, chat, token operations, pre-stream errors, split SSE
chunks, disconnection and cleanup. It does not execute real Loom programs.

Before release, exercise real source and LoomBC packages for both ABI levels
on supported AMD hardware. Check declared context limits, tokenizer round trips,
streamed and nonstreamed answers, termination, API key enforcement, and the
selected draft preset against the same SDK running the same package directly.
Do not infer model accuracy or generation speed from the fixture.

## AMD references

- [Model documents and service versions](https://rocm.github.io/hrx-system/loom/serving/model-documents/)
- [Serving options](https://rocm.github.io/hrx-system/loom/serving/)
- [HTTP profiles](https://rocm.github.io/hrx-system/loom/serving/http-profiles/)
- [Serving isolation](https://rocm.github.io/hrx-system/loom/serving/sandboxing/)

The local SDK sources reviewed at `5fbb30ba847ffadf872e3f2fe527ad4f36f69180`
report version `0.3.1.dev0`. Validate the installed SDK's exact version and
HTTP capabilities before deployment, including if using 0.3.0.
