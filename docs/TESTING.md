# Testing

Run the smallest check that covers the change. Correctness and model-owned
quality limits pass before performance results count. Production targets
Linux gfx1151. CMake/CTest work with either system dependencies or `nix develop`.

## Commands

```sh
# Formatting on the editing host, using CI's pinned formatter
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# Add --fix to apply formatting.

# Documentation changes
nix build .#checks.x86_64-linux.docs

# Hosted CPU/repository checks
nix build .#checks.x86_64-linux.pr

# Focused test (replace the target and expression)
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target minimax_h3_sampling_test
nix develop -c ctest --preset gpu-full -R '^minimax_h3_sampling_test$' --output-on-failure

# Host memory/undefined-behavior diagnostics
nix develop -c cmake --preset cpu-sanitizer
nix develop -c cmake --build --preset cpu-sanitizer
nix develop -c ctest --preset cpu-sanitizer --output-on-failure
```

Preset definitions, build options and repository mechanics are in
[development](DEVELOPMENT.md). Formatting and the Python
documentation/dependency checks run on the editing host without building SuperROC;
their entrypoints are in `tools/ci/`. `tools/ci/check-tests-called.py` fails when a
test function or test program is written but nothing starts it, when a test has none of the
labels `cpu`, `gpu`, `hip` and `bench`, or when no test sets a `SUPERROC_TEST_*` mode;
`tools/ci/tests-allowed.txt` lists the exceptions with their reasons.
`tools/ci/check-async-streams.py` fails when an asynchronous copy does not name its stream,
`tools/ci/check-nan-blind.py` when a test keeps its largest error in a way that drops NaN,
`tools/ci/check-scratch-growth.py` when a GPU buffer that grows keeps its old size while it asks for more memory.
Programs labelled `bench` print times and check nothing.

Selection by preset: `gpu-fast` excludes `slow` and `external-model` tests,
`deepseek-gpu` and `qwen-gpu-kernel-oracle` select model/device suites, and
`gpu-full` covers the complete hardware tree. External-model tests require
their documented local artifacts. A skip due to an absent model or device is
not a quality pass.

## Hosted versus local checks

GitHub runs formatting, documentation, dependency-inventory and server-command
checks plus `cmake/Checks.cmake`: parsing, GGUF safety, sampling, templates,
server/cache/scheduler behavior, model configuration and small audio/video API
contracts. It builds only those test executables and the CPU CLI. It does not
build ROCm, download weights, run full H3 oracles or compile whole-tree clang-tidy.
The workflow cancels superseded runs and has a 25-minute limit.

```sh
# Same hosted C++/CLI selection locally
cmake --preset cpu-test
cmake --build --preset pr --parallel 4

# Full CPU suite, or explicit non-hosted tools
nix build .#checks.x86_64-linux.tests
nix build .#checks.x86_64-linux.static-analysis
nix build .#checks.x86_64-linux.h3-manifest
nix build .#checks.x86_64-linux.h3-quality
nix build .#checks.x86_64-linux.h3-ml-quality
```

Full CPU builds need Python NumPy for the offline tool tests. GPU model oracles
need the documented local weights; use focused targets and CTest labels before
running the complete tree. H3 development normally needs an analytic primitive,
one transformer block or one denoiser forward. Full video generation and LPIPS
are release/quality qualification, not routine PR work. `nix flake check` runs
all declared checks and is deliberately not the hosted CI command.

For Qwen image-prefix changes, build `qwen_vision_serving_test` with `gpu-test`
and run it with `MODEL DRAFT_OR_DASH IMAGE_DIRECTORY --append-only`.
The directory needs `red.png` and `blue.png`. This compares complete target
logits when images are attached early or after a cached prefix, including
snapshot restoration and sampled Flash-Next MTP replay.
Qwen27B also checks exact restoration after cancellation between layers.
Use the [HTTP continuation check](SERVER.md#hip-execution)
for cancellation, thinking controls and disk restart.

For NemoChonk image changes, `nemochonk_vision_prompt_test` (CPU) covers sizes,
pixels and the prompt, `nemochonk_vision_input_test` and
`nemochonk_vision_rows_test` (GPU and projector) the encoder in slices, the
placement of its rows and their values. Then run both live checks with `MODEL
PROJECTOR --superroc PROGRAM` on a machine with the model:
[vision_server_check.py](../tests/models/nemochonk/vision_server_check.py) for
the answers, with the conversation cache, a restart and the drafter, and
[vision_load_check.py](../tests/models/nemochonk/vision_load_check.py) for
memory, the streams of other users, the stall timeout and a failing picture.

## Text API functional tests

Use [tests/functional/](../tests/functional/README.md) for live API regression
checks. Its single runner starts a private server and covers SDK transports,
sampling defaults/overrides, tools, thinking, images, concurrent isolation,
cancellation and RAM/disk replay. Select focused suites and the affected
AR/speculative model modes; full model runs stay outside hosted CI.

### Thinking control

A change to a chat template, a grammar, the thinking budget, a request parser
or a reply writer needs a live check on every model family it can reach. Unit
tests cannot show what a model does after its thought is cut. Use one server
per family, temperature 0 and one short request per case:

- off, on, no wish; budgets 0, 16 and 64; budget on a second turn with the
  earlier thought sent back;
- off and budget with tools (a call is right, no call is right, a call is
  required, the turn after a tool result), and with a JSON answer; offer several
  tools as well as one, and count needless calls like missing ones;
- a stop string that the thought holds, `max_tokens` inside the thought, an
  answer that quotes a thinking tag;
- the same requests as a stream, on `/v1/responses` and on `/v1/messages`;
- every spelling of a wish: it works, is refused or is named in the log, never
  dropped in silence; a request that says both on and off is off.

Pass means: no thought and no tag when thinking is off; thought and answer in
their own fields when it is on; at most the budget's tokens of thought, counted
with `/tokenize`, and a real answer behind it, not more thinking. Report a wrong
answer apart from a thinking fault, and give each budget case a control without
a budget. A model that opens its thought itself may choose not to think.

### Prompt counts

A new model family or chat template needs one live run of the suite
`messages-count-tokens`, and of `messages-image-counts` when it reads pictures.
Clients trim their history by `/v1/messages/count_tokens`, so it must give the
`input_tokens` of the same request, with tools, with a system text and with
thinking on and off.

## Match validation to the change

| Change | Relevant checks |
| --- | --- |
| Documentation | local links, anchors, JSON examples |
| Loader/container/tokenizer | independent fixtures, malformed/truncated input, exact token IDs |
| Kernel or quantizer | analytic oracle, affected layer/model boundaries, declared quality limits |
| Attention or state layout | long-context boundaries, snapshot/restore, fresh-versus-reused state |
| Sampling/speculation | distributions, proposal/rejection/residual draws, seeded replay, EOS commit |
| Scheduler/server | direct-versus-HTTP behavior, independent batched requests, multi-turn reuse, cancellation, failure and shutdown |
| Performance | affected quality gates followed by one comparable release measurement |

Broaden testing when a change crosses shared ownership boundaries or a failure
reveals an unresolved risk. Full model sweeps, media generation, and repeated
timing runs are not the default development loop.

Model-owned procedures live with each model's tests under `tests/models/`.

## Independent references and artifacts

Prefer hand-checkable analytic fixtures or the source checkpoint in a pinned
official runtime. A promoted SuperROC build is a regression reference; agreement
with it alone does not establish upstream correctness. Record checkpoint
storage type separately from compute and accumulation precision.

Unchanged-arithmetic refactors retain exact boundaries. Reassociated kernels
need declared numerical limits and model-level checks. Quantization is
evaluated against a full-quality teacher with distribution, perplexity, and
capability gates. Do not loosen tolerances or silently replace goldens to
admit a change.

Golden artifacts record immutable model and oracle revisions, file hashes,
tokenizer/template identity, prompt/token-stream hashes, dtypes, parameters,
and schema version. Large tensor/logit dumps stay outside Git. Keep small
independent fixtures and concise results needed to reproduce qualification;
see [benchmark artifact retention](BENCHMARKS.md).

## Matched-token and layer comparisons

Tokenize once and feed the same predetermined history to teacher and
candidate. Compare full next-token distributions at each position before
appending the next evaluation token. Free-running text diverges after one
different choice and cannot isolate numerical or quantization error.

Relevant metrics include non-finite counts, normalized-logit error, KL,
teacher-token NLL/perplexity, top-1 agreement, and top-k overlap. See
[benchmark quality methodology](BENCHMARKS.md#quality-method-matched-token-per-position).
For a discrepancy, capture the earliest changed embedding, normalization,
attention/recurrent state, routed expert, layer output, or LM-head boundary.
Preserve the failing input and add a focused reproducer before fixing it.

Pin sampling controls, seeds, cache history, and batching when testing replay.
Run longer multi-turn cases when session reuse or EOS handling changes.
Do not average away numerical mismatches or classify device failures as passes.

### A prompt as the server reads it

A test of a model's prompt pass must run what a server runs: the family's
cache form (`ApplyFamilyExecutionPolicy`), the switches of the start line
(`RunFamilyRecipe`) and the server's pass length. Other kernels run at other
lengths, over another cache or without the switches; a test of those does not
see a fault in the served ones.

`tests/testing/prompt_pass.hpp` holds the shared check. The reference reads
the prompt one token at a time over the full-precision cache. The served pass
is compared with it at the end of the prompt and behind the first eight
tokens after it, where a K/V row or a convolution that was not carried over
shows. The measure is the divergence between the two distributions, and the
limit applies to the median over at least eight prompts: reduced precision
can move a single close choice, a broken kernel moves them all.

`raon1_prompt_pass_test` and `raon1_prompt_pass_tuned_test` do this for one
start line each, because a process reads its switches once. A tuned start line
can change the decode step too, so two prompts are also compared with the step
of a plain start, from a process of its own.

Set the limit of a new family by breaking its kernels on purpose: at least
the attention, a state that is not carried over, and one product of the
feed-forward or expert part. The limit belongs between the whole kernels and
the weakest of these faults.

## Performance evidence

Compare identical model artifacts, prompt/output counts, context depths,
batching, sampling, and cache state. Measure request latency and aggregate
throughput separately. Run baseline and candidate close together; add
repetitions only when noise or a suspected regression requires them.
Record hardware/software identities and the exact timed scope. Use
[profiling tools](PERFORMANCE.md) to explain a gain before retaining it.
