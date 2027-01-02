# Model recipes

A model's fastest setup often needs settings that are not in the GGUF: engine
variables, sidecar files and matching `serve llm` flags. Two things supply
them:

- **Built-in family switches.** The engine knows, per model family, which of
  its speed switches are exact (they change how fast a model runs and nothing
  else) and turns those on by default for a file whose storage layout they
  were checked with. A new model quantized like one Super Roc already serves
  gets them with no flag at all.
- **A recipe file.** A model can carry its own tuned setup in a
  `superroc-recipe.json` file next to it (usually on Hugging Face, beside the
  GGUF): engine variables, sidecar files and `serve llm` flags. `--recipe auto`
  loads it.

## Built-in family switches

`serve ... llm -m model.gguf` reads the model's header, finds its family
(`general.architecture`) and exports that family's exact switches before the
engine starts:

```text
[recipe] family env SUPERROC_INK_LOOP_FUSE=1
[recipe] family kept env SUPERROC_INK_PREFILL_CHUNK
```

A switch is on the exact list only when the code behind it keeps every value
bit for bit and a served A/B on the family's reference file returned
byte-identical greedy texts with and without it. One switch keeps this only for
prompts read in one pass: with `SUPERROC_TAIL_CAPTURE` on Flash-Next and
Qwen4-35B-A3B, a raw completion whose prompt may be saved can be read in two
passes, and the short second one can round differently. A variable that is already
set, by the command line, the environment or a recipe file, is left alone
whatever its value, so `SUPERROC_INK_LOOP_FUSE=0 superroc serve ...` still
turns that one off. `0` turns off the on/off switches; a switch with a
numeric value takes the values its reader accepts, and any other value gives
the engine default (for example `SUPERROC_INK_MOE_F16_TR` takes 16, 48 or 128
rows per tile, and any other value gives the default of 64).

Without `--recipe` (and without `SUPERROC_RECIPE`) the exact switches are set
only for a file whose storage layout they were checked with, or that is
published with a recipe that sets them. The layout is
which tensor role is stored in which type (`blk.N.attn_q.weight` in
`Q4_0_ROCMFP4`, ...), hashed to a 16-digit id; kernels are chosen by it, so
two files quantized by the same recipe share an id whatever their weights or
depth, and a file with another quantization of any role has not been proven.
For such a file the server sets none and says why:

```text
[recipe] family switches not applied: this file's storage layout (e430ac0a9e33c112) was not checked with them (--recipe family applies them)
```

`--recipe family` and `--recipe tuned` are explicit and apply the switches to
any file of the family (the log then notes the unchecked layout). `superroc
recipe` prints a file's `layout_id` and the family's `checked_layouts`; the
list grows when `tools/recipe/onboard_like.py` shows on a new file that the
exact switches return the same replies as none (see below).

The family's tuned switches can change a reply, so they are on by default only
for a model file that passed with them: prompts of about 3,000 and 11,000 tokens
read at least 15 % faster, on each of three texts the perplexity of the prompt
pass is at most 1.005 times the one without the switches, and at least 128
questions with known answers show no loss beyond chance. Today those are the
published files of KAT-Coder V2.5 Dev, its abliterated version, Cyber-Tiel
Coder and Agents-A1 (the last three with 8-bit draft tensors), Nex-N2.5-mini
(STRIX_LEAN) and MiniCPM-V 4.7 35B (LEAN-Q6K-trunk), whose prompts run with the
routed experts and the mixers in 16-bit floats, and Ornith 1.5 35B (LEAN-v1),
with the experts only. Another file of the `qwen35moe` family keeps the pass it
had.

A file is recognized by its storage layout and by the two names in its header,
`general.name` and `general.base_model.0.name`. A model that is only stored like
one of them, or whose header was given another name, keeps the exact switches;
the log says so, and `--recipe tuned` turns the tuned ones on.
`default_applies_tuned` in the output of `superroc recipe` says whether a file
is one of them, `tuned` lists what it gets, and `--recipe family` starts it
without them.

| `--recipe` | Built-in switches | Recipe file |
|---|---|---|
| absent | the family's exact switches, for a file of a checked storage layout; the tuned ones too, for a model file that passed with them | none |
| `family` | the family's exact switches | none |
| `tuned` | exact, plus the family's quality-gated switches and drafting policy | none |
| `auto` | as with no `--recipe`, plus the stored result of [`superroc tune`](CLI.md#tune) | `superroc-recipe.json` beside `-m`; it may be missing when there is such a result |
| a path | as with no `--recipe` | that file |
| `off` | none | none |

`prompt`, `bench` and `chat` apply the same switches, so a speed measured
with `bench` is the speed `serve` runs at; they print one line saying how many
switches are on. They take no `--recipe` and read no recipe file. The
`SUPERROC_RECIPE` environment variable (`off`, `family` or `tuned`) sets the
mode for them and is the default for `serve` when `--recipe` is absent, so
`SUPERROC_RECIPE=off` gives the engine with no built-in switch in every
command, for an A/B against a switch.

`tuned` is the setup the family's model card was measured with, minus anything
that belongs to one file (an overlay, a drafter file, a routed-expert count).
Its switches move logits inside the family's quality gate (perplexity within
the card's bound, coherent texts), so greedy output can differ from the
default; use it for a new model of the family after checking its quality.

`superroc recipe model.gguf` prints what applies to a file, as one JSON
object on one line (wrapped below), without loading it. The sample below is
for the Inkling 2 Mini file; the `exact` and `tuned` lists are the family's
rows in this release (`kFamilyRows` in `src/cli/serve/recipe.cpp`), and the
tensor counts are from an earlier print of the same file.
`SUPERROC_DSPARK_WIDTH=value` chooses each round's draft width by expected
gain, from accept rates learned per request, and pauses drafting while recent
gains are low.

Community "dynamic" quants of `qwen35moe` keep some routed or shared expert
tensors in a type the expert kernels do not execute (BF16, F16, Q3_K, ...).
A model-file load re-encodes exactly those tensors to Q8_0 in memory and
runs the existing Q8_0 expert path; a file whose expert types are already
supported loads through exactly the old path. `superroc recipe` lists the
tensors that will be re-encoded in `expert_reencode` (an empty list when
none) and prints a warning line beside the JSON.

```sh
superroc recipe /path/to/Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf
```

```json
{
 "model": "Inkling-2-Mini-Q4_0-ROCmFP4-A4H8X.gguf",
 "architecture": "inkling2_loop",
 "family_known": true,
 "name": "Inkling 2 Mini",
 "tensor_types": {
  "F32": {"tensors": 478, "elements": 36880896, "bytes": 147523584},
  "Q4_0_ROCMFP4": {"tensors": 144, "elements": 24765530112, "bytes": 13930610688},
  "Q4_0_ROCMFP4_FAST": {"tensors": 48, "elements": 339738624, "bytes": 180486144},
  "Q8_0": {"tensors": 34, "elements": 928235520, "bytes": 986250240}
 },
 "tensors": 704,
 "has_mtp_tensors": false,
 "has_vision_tensors": false,
 "layout_id": "eecb8f7b4751b64e",
 "checked_layouts": ["eecb8f7b4751b64e"],
 "default_applies_exact": true,
 "default_applies_tuned": false,
 "exact": {
  "SUPERROC_INK_CTRL_ONEREAD": "1", "SUPERROC_INK_DATTN_COMBINE_WIDE": "1",
  "SUPERROC_INK_DATTN_SWZ": "1", "SUPERROC_INK_DEAD_F32": "1",
  "SUPERROC_INK_DECODE_KFAST": "1", "SUPERROC_INK_LOOP_FUSE": "1",
  "SUPERROC_INK_LOOP_FUSE2": "1", "SUPERROC_INK_MOE_DOWN_REG": "1",
  "SUPERROC_INK_MOE_F16_TR": "128", "SUPERROC_INK_MOE_GATE256": "1",
  "SUPERROC_INK_MOE_PLAN": "1", "SUPERROC_INK_PF_PROLOGUE_WAVE": "1",
  "SUPERROC_INK_PREFILL_CHUNK": "4096", "SUPERROC_INK_QFOLD_ATTN": "1",
  "SUPERROC_INK_QFOLD_MOE": "1", "SUPERROC_INK_QFOLD_USE": "1",
  "SUPERROC_INK_VATTN_SHARED": "1"
 },
 "tuned": {
  "SUPERROC_INK_ATTN_FASTEDGE": "1", "SUPERROC_INK_ATTN_T": "1",
  "SUPERROC_INK_MOE_DOWN16": "1", "SUPERROC_INK_CTRL_MMA": "1",
  "SUPERROC_INK_DATTN_QKPAR": "1", "SUPERROC_INK_MOE_SITU_FUSED": "1",
  "SUPERROC_INK_DSPARK_RESUME": "1", "SUPERROC_INK_DSPARK_SHORTLIST": "1",
  "SUPERROC_INK_ROWS2": "13", "SUPERROC_DSPARK_P_MIN": "0.8",
  "SUPERROC_DSPARK_PRIME_BATCH": "2", "SUPERROC_DSPARK_RING": "1",
  "SUPERROC_DSPARK_WIDTH": "value"
 }
}
```

`GET /props` reports what the running server applied under `recipe.family`:
`{"architecture": "...", "tier": "exact" | "tuned" | "held", "layout_id":
"...", "layout_checked": true | false, "env": {...}}`, where `env` holds only
the switches this process set. `held` means the exact switches were not
applied because the file's storage layout is not one they were checked with.

Families with built-in switches in this release: Inkling 2 (`inkling2_loop`),
Flint (`flint`), Ling 3 (`bailingmoe3`), LFM2 (`lfm2`, `lfm2moe`) and Qwen4 /
Qwen3.8-Flash-Next (`qwen4exp`) have both tiers; MoE
models on the Qwen chassis (`qwen35moe`) and Raon-1 (`raon1`) have a tuned
tier only. The
other families run their fastest exact paths without switches. The exact
switches were checked on these storage layouts so far: the Inkling 2 Mini
`A4H8X` file, `Flint-M7` and the PAS layout of Flint and Flint 1.1, the
Ling-3.0-flash and Ling-3.2-air ROCmFP4 files, the Qwen4-35B-A3B and Qwen3.8-Flash-Next ROCmFP4
files and the LFM2.5 1.2B, 8B-A1B and 24B-A2B ROCmFP4 files. LFM2's exact switch
(`SUPERROC_ATTN_LFM2_WIDE`) changes how one-token attention reads the key /
value cache; it matters at long context (about +11 % decode at 16K tokens and
+17 % at 32K on the 1.2B file) and leaves every token unchanged. The `qwen4exp`
switches (`SUPERROC_FN_XPERT_FUSE`, `SUPERROC_FN_ROUND_OVERLAP`,
`SUPERROC_FN_FUSE_MOE_COMBINE`, `SUPERROC_FN_FUSE_ATTN_PREP`) act only in the
token-by-token steps of generation, not in the prompt pass
(`SUPERROC_FN_ROUND_OVERLAP` only while the MTP drafter drafts); two more
(`SUPERROC_FN_PF_SSM_2048`, `SUPERROC_FN_PF_QSPLIT_2048`) act in the prompt
pass of Qwen4's 2048-wide layers and do nothing on Flash-Next. Thirteen
more act on Flash-Next's ROCmFP4 FAST experts (2560 -> 640, 512 experts)
during verification, at six, seven or ten routed experts (the file's own count
is ten): `SUPERROC_FN_XPERT_THIN`, `SUPERROC_FN_ROUTED31`, `SUPERROC_FN_PACK32`,
`SUPERROC_FN_PACK33`, `SUPERROC_FN_HALF37=3`, `SUPERROC_FN_SLOTS34=7` and
`SUPERROC_FN_MOE50` (rows 1 to 3: fused expert kernels with the shared expert
folded in), `SUPERROC_FN_SHARED31` (the router and the shared expert's
projection in one GEMM), and `SUPERROC_FN_PLAN33`, `SUPERROC_FN_GU27`,
`SUPERROC_FN_WIDE38=2`, `SUPERROC_FN_DOWN27`, `SUPERROC_FN_WIDE34=1` (rows 4
to 8). Each leaves every value as the generic route computes it; other
expert counts, shapes and weight types keep the generic route. A
Qwen4 Q4_K_M file holds all of them by default, since they gain nothing
measurable there. The Flash-Next stock UD-Q4_K_XL file (layout `0c3a663962f4c3cc`) is
not a checked layout either, so it holds them unless `--recipe family` is given; on release 0.22.6 that gave the
same replies and a generation rate within one run's variation (52.5 / 53.1 / 50.2 against 52.4 / 52.2 / 49.5 tok/s
after about 2K, 8K and 32K prompt tokens, MTP drafter;
[Flash-Next settings](models/qwen3.8-flash-next/README.md#settings)).

Release 0.26.2 adds 22 more `qwen4exp` switches to the exact tier: the rest of
the Flash-Next attention, dense, hyper-connection, norm, state and head kernels
(prompt pass and generation) and its cache layout; each gave identical texts and
log-probabilities on the reference file at ten and at seven routed experts. Its
tuned tier adds the drafting policy (drafts only: the target verifies every
token), seven of Flash-Next's ten routed experts (`SUPERROC_FN_TUNED_EXPERTS=1`;
GSM8K-200 0.815 at seven against 0.810 at ten, perplexity within a one-ulp noise
control at 2K and 8K windows; it acts only on a 512-expert, ten-routed file and
never overrides `SUPERROC_ROUTED_EXPERTS`) and the draft-length controller
(`SUPERROC_SPEC_CTRL=1`), which sets each round's draft length from measured
verify and draft costs. The price of a length is the middle one of its last nine
rounds, so one slow round does not change it. A length that was not used for 64
rounds is tried again, without its old rounds. The controller has a cost prior for six, seven, eight
(Qwen4) and ten routed experts; any other count keeps the default draft policy.

Several requests at once need no recipe of their own on the 2048-wide models of
this family. The switches below act while two or more requests decode together,
and each request keeps the greedy reply it gets alone. For a request alone only
`SUPERROC_FN_BATCH_ONCE` does something: when its draft head catches up on more
than two tokens, the weights are read once as well, with the same values. The
switches are built in at that width and opt-in at every other one; a value in a
recipe or in the environment wins, and `0` turns a switch off.

| Switch | Built in | What it does |
|---|---|---|
| `SUPERROC_FN_BATCH_VERIFY` | `1` | picks the accepted tokens of all requests on the device |
| `SUPERROC_FN_BATCH_FRONTIER` | `1` | reads back only the rows the next round needs |
| `SUPERROC_FN_BATCH_ONCE` | `1` | reads every weight once for up to 64 rows |
| `SUPERROC_Q4_DENSE129`, `SUPERROC_Q4_BATCH_EXPERT128` | `2`, `1` | the same for one step each: the packed projection of the linear layers, the routed experts. `0` turns that step off in the 64-row form too |
| `SUPERROC_FN_BATCH_REUSE` | `1` | prepares the input of a layer's separate projections once; with `0` each projection prepares its own, and the weights are still read once unless `SUPERROC_FN_BATCH_ONCE=0` |
| `SUPERROC_Q4_GAIN129` | `3` | pairs the attention projections of up to 16 rows; acts only with `SUPERROC_FN_BATCH_ONCE=0` |
| `SUPERROC_FN_BATCH_ATTENTION` | `1` | runs the attention of all requests in one launch per step |
| `SUPERROC_FN_GATE10` | `1` | reads fewer candidates for a draft that has a confidence limit |
| `SUPERROC_MTP_OFFER128`, `SUPERROC_MTP_PENALTY128` | `1` | act only while eight greedy requests draft one token each: the first keeps less certain drafts, whose rows the pass has anyway, the second counts the presence penalty when it chooses a draft. Without the plan `SUPERROC_FN_BATCH_ONE=2` below they stop at 4,096 tokens of context |
| `SUPERROC_FN_BATCH_RAGGED` | `1` | lets draft chains of different lengths share a pass, from four requests up; matters only without the plan `SUPERROC_FN_BATCH_ONE=2` below, which always allows it |

`SUPERROC_FN_BATCH_ONE=2` gives every request the drafts that fill whole tiles
of eight rows: three each for two requests, four for three, three for four, two
for five and one for six to eight, and never more than `--draft-tokens`. It is
the default where the experts are read once, which is a ROCmFP4 file served
with its recipe; other files plan each round from measured costs.
`SUPERROC_FN_BATCH_ONE=1` keeps the older plan of one draft each from four
requests up in contexts below 4,096 tokens, and `0` turns both plans off.
`SUPERROC_FN_BATCH_CONTEXT=N` limits either plan, and those two switches, to
contexts below N tokens.
Requests with a temperature and no seed follow the plan of whole tiles too
(`SUPERROC_FN_BATCH_SAMPLED=0`: they do not; `1`: they follow the older plan as
well). A request with a seed never does,
so that its reply does not depend on the requests beside it; while one runs,
every request beside it chooses its own draft length as well.
`SUPERROC_OPEN_PAIR` and `SUPERROC_WORKER_OPEN` are not built in: they hold a
request back to wait for company.

NemoChonk's exact switches cover the check pass of two to four drafted rows, the
prompt pass and the draft head, and are on by default for the published ROCmFP4
files. The draft head scores its candidates on a 4-bit copy of the output head
(0.4 GiB) and settles them on the original; the copy is made from a Q8_0 output
head only, and a file with another one drafts from the original. With them two
drafts pay on every kind of text, so every round makes `--draft-tokens`
(`SUPERROC_NEMO_ADAPT=0`); without them the number follows the measured time of
a round. Four switches that the recipe file of the published model sets are not
on by default:

| Switch | Why it is left to the recipe |
|---|---|
| `SUPERROC_NEMO_DENSE=1` | same values, but unpacked copies of the attention, dense and shared-expert weights take 6.2 GiB more memory |
| `SUPERROC_NEMO_VERIFY_KEEP=6` | changes replies: drafted tokens are checked with each token's six strongest experts instead of ten |
| `SUPERROC_NEMO_SHORT_HEAD=10` | can change replies: in check passes only tokens within 10 of the best 4-bit score get their full score. Acts at temperature 0, or with `min_p` of 0.005 and more; never on a request that asks for log-probabilities |
| `SUPERROC_NEMO_PREFILL_MASS=8` | changes replies: in prompt passes of 4,096 tokens and more a token skips up to five of its ten experts while they weigh at most 40 % together |
| `SUPERROC_NEMO_PREFILL_MASS_FROM=2048` | changes replies: with the setting above, prompt passes of 2,048 to 4,095 tokens skip experts too; without it 4,096 is the bound |

Release 0.22.7 adds four Inkling 2 prompt-pass switches to the exact tier:
`SUPERROC_INK_MOE_DOWN_REG` (the expert down GEMM on 256-row blocks with its
weights in registers), `SUPERROC_INK_MOE_GATE256` (the fused expert gate / up
GEMM on 256-row blocks), `SUPERROC_INK_CTRL_ONEREAD` (the matrix-unit control
down reads its inputs once) and `SUPERROC_INK_DEAD_F32` (norms and the
attention gate store only the F16 copy the next step reads). Each keeps every
sum in the same order; per-token losses are byte-identical with and without
them. `SUPERROC_INK_MOE_GATE256` and `SUPERROC_INK_CTRL_ONEREAD` act only where
the tuned tier's `SUPERROC_INK_MOE_SITU_FUSED` and `SUPERROC_INK_CTRL_MMA` are
on, so without `--recipe tuned` (or those switches set by hand) they change
nothing.

## Recipe files

## Use

```sh
superroc serve -i 127.0.0.1 -p 8080 -j 1 llm -m model.gguf --recipe auto
superroc serve -i 127.0.0.1 -p 8080 -j 1 llm -m model.gguf --recipe tuned.json
```

`--recipe auto` loads the recipe beside `-m`: `NAME.recipe.json` for
`NAME.gguf` (and for `NAME-00001-of-00003.gguf`), else `superroc-recipe.json`.
`--recipe <path>` loads that file. Without `--recipe` no file is read; the
server names the recipe it found and did not use.
`--recipe off` reads no file and applies no built-in switch either.
One list stays on: a Qwen4 file (`qwen4exp`, 2,048 wide) gets the exact fused
kernels of its narrow pass in every mode. `SUPERROC_Q4_HC71=0` keeps them out.

## Schema

Schema tag `"superroc-recipe/1"`:

```json
{
  "schema": "superroc-recipe/1",
  "model": "Qwen3.8-Flash-Next-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf",
  "env": {"SUPERROC_ROUTED_EXPERTS": "7", "LFN_MTP_P_MIN": "0.5", "SUPERROC_TAIL_CAPTURE": "64"},
  "files": {"SUPERROC_TENSOR_OVERLAY": "Qwen3.8-Flash-Next-f3-overlay.gguf"},
  "file_args": {"--mtp-model": "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "--mmproj": "mmproj-Qwen3.8-Flash-Next-Uncensored-BF16.gguf"},
  "args": ["--speculative", "mtp", "--think", "on", "--reasoning-effort", "low", "-t", "0", "--presence-penalty", "0", "--draft-tokens", "5"],
  "context": 131072,
  "notes": "Flash-Next tuned setup; every name is relative to this file's directory"
}
```

- `model` must equal the basename of `-m`, else the server refuses to start.
- `env` keys must match `^(SUPERROC|LFN|LING3)_[A-Z0-9_]+$`, else the server
  refuses. They are exported with `setenv(overwrite=0)`, so a variable set on
  the command line or in the environment wins over the recipe. The recipe's
  values in turn win over the built-in family switches, which are exported
  after it.
- `env` values are settings, never paths: 1 to 256 letters, digits and
  `_ . , : + -` only, not starting with a dot. Anything else, an empty value
  included, refuses to start.
- `files` keys are the engine's input-file variables, `SUPERROC_INT4_WEIGHTS`,
  `SUPERROC_TENSOR_OVERLAY` and `SUPERROC_FN_DFLASH_MODEL` (the Qwen4 DFlash2 drafter). Values are paths relative to the recipe's
  directory (absolute paths and any `..` component refuse to start), must
  name an existing regular file (a directory is not; a symbolic link only
  when it stays inside the recipe's folder), and are exported as environment
  variables with `overwrite=0` holding the absolute path.
- `args` are appended to the `llm` subcommand only for flags not already on
  the command line (the command line wins). A recipe may set these options,
  in either spelling, and no others: `--speculative`, `--draft-policy`,
  `-d`/`--draft-tokens`, `--min-draft-tokens`, `--prompt-lookup`,
  `--prefill-chunk`, `--think`, `--reasoning-effort`, `--reasoning-budget`,
  `--preserve-thinking`, `--chat-template-kwargs`, and the sampling defaults
  `-t`/`--temperature`, `--top-k`, `--top-p`, `--min-p`, `--min-keep`,
  `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`,
  `--frequency-penalty`, `-s`/`--seed`. Any other flag refuses to start, and
  so does an `args` value that is an absolute path. The thinking flags depend
  on each other, so one that contradicts the command line under another name
  is left out as well, for example a recipe's `--reasoning-effort low` beside
  `--think off`. The log names it.
- `file_args` maps an `llm` model/file flag to a sidecar file relative to the
  recipe's directory (absolute paths and any `..` component refuse to
  start), which must name an existing regular file. Allowed flags are the
  `llm` sidecar options `--mtp-model`, `--dflash-model`, `--dspark-model`
  and `--mmproj`. At load each value is resolved against the recipe's
  directory and appended as `<flag> <abs path>` unless the flag is already
  on the command line (the command line wins, logged like the other args).
  `-m`/`--model` is not allowed here: the model identity comes from
  the `model` field plus `-m`. The launcher-owned outputs `--cache-disk`
  and `--trace` are refused here (as in `args`).
- `context` becomes `--context` when `--context`/`-c` is absent.
- `notes` is free text, or an object that may name the drafter of `--speculative dflash2`, `dspark` or `mtp` when the file lies on another page: `"notes": {"text": "...", "drafter": {"page": "OWNER/PAGE", "file": "NAME.gguf", "sha256": "64 hex digits"}}`.
  `serve` takes that file from beside the recipe, else from the Hugging Face cache, and says which file is missing and where the page has it when it is in neither. A drafting that needs a file of its own (`dflash2`, `dspark`) and has none is left out, so the server starts without a drafter and one line says so. The command line wins, as always.
  The field sits inside `notes` because an engine from before it refuses a new top-level key and ignores `notes`: one recipe works with both.
- Unknown top-level keys refuse to start, so typos cannot pass silently.

## What a recipe cannot do

A recipe is downloaded with a model, so it is limited to tuning:

- It cannot set the listen address or port (`SUPERROC_HOST`, `SUPERROC_PORT`
  and the matching flags), sessions, API keys, the model, the served name, or
  the trace and disk-cache paths.
- It cannot set a limit, a timeout, a cache budget or the log level: the
  connection, request, queue and output limits, `--max-tokens`, the request
  and stall timeouts, the cache sizes and `--log-level`/`--verbose` belong to
  the command line. `args` accepts only the options listed above, so an
  option added to the server later is refused until it is listed.
- It cannot set a variable whose value names a program to run or a file the
  engine writes (the diagnostic dump and capture variables, the plan cache,
  the media tool overrides), or the settings of `superroc eval`. Such a key
  refuses to start, in `env` and in `files`.
- It cannot turn on diagnostics: a variable whose name holds the word
  `TRACE`, `DUMP`, `DEBUG`, `PROF`, `PROFILE`, `TIMING`, `VERBOSE` or `CHECK`
  refuses to start, so a recipe cannot make the server print traces, timings
  or prompt tokens.
- An `env` value cannot be a path, and `files` accepts only the input-file
  variables, so no variable can be pointed at a file outside the recipe's
  directory. A sidecar may be a symbolic link, but only one that stays inside
  the recipe's folder; in a Hugging Face cache snapshot, where every file is a
  link into the repository's `blobs` folder, the limit is the repository
  folder. A link that leads anywhere else refuses to start.
- The recipe file itself must be a regular file of at most 1 MiB.
- Only `serve ... llm` reads a recipe.
- A variable this build does not read is skipped and reported, in the startup
  log (`[recipe] ignored NAME (this build does not read it)`) and under
  `ignored` in `GET /props`. A recipe written for a newer engine therefore
  still loads on an older one, and a misspelled name is visible.

## Precedence and startup

The recipe is applied before any `SUPERROC_`/`LFN_`/`LING3_` variable is first read
(the server falls back to `SUPERROC_HOST`/`SUPERROC_PORT` defaults before the
`llm` options are parsed, and several engine readers cache the environment on
first call), via a pre-scan of `argv` at the top of `main()`. The serve path
then re-validates, merges the flags, and logs one line per applied or skipped
item at startup:

```text
[recipe] env SUPERROC_TAIL_CAPTURE=64
[recipe] file SUPERROC_TENSOR_OVERLAY=/models/...-overlay.gguf
[recipe] arg --speculative mtp
[recipe] arg --mtp-model /models/mtp-....gguf
[recipe] kept command-line --context
```

`[recipe] kept env X` means `X` was already set and the recipe left it alone.
`[recipe] ignored X` means this build does not read `X`.

## Introspection

`GET /props` reports the applied recipe:

```json
{"recipe": {"file": "...", "env": {...}, "files": {...}, "file_args": {...}, "args": [...], "ignored": [...]}}
```

The built-in family switches are reported beside it under `"family"`. With
`--recipe off` it reports `"recipe": {}`.

## A new model of a served family

`tools/recipe/onboard_like.py` takes a GGUF of a family Super Roc already
serves from "it loads" to a reviewed serving proposal in one command. It reads
the file's family and tensor types (`superroc recipe`), starts one fresh
server per setup (`--recipe off`, the built-in `family` switches, `tuned` when
the family has that tier, and the best of those with a drafter when one is
given) and puts the same requests to each:

- greedy replies must be non-empty and not degenerate, and six one-answer
  questions must come back right (one miss allowed);
- with the family's exact switches every greedy reply, reasoning included,
  must be byte-identical to `--recipe off`: this is the proof on *this* file
  that the default setup changes speed only;
- tool calls under `tool_choice` `required` and `auto` (five of seven right);
- a second turn must reuse at least 90 % of the first turn's prompt from the
  prompt cache;
- a seeded sampled request must answer, twice;
- with `--mmproj`, an image request must name the shapes in the probe image on
  a first request, on a repeat, with a system prompt and in a follow-up turn,
  and, when a drafter is given, with the drafter loaded and after a text
  request.

```sh
python3 tools/recipe/onboard_like.py run --bin build/release/superroc \
  --model /path/to/New-Model.gguf --mmproj /path/to/mmproj.gguf \
  --drafter dspark:/path/to/drafter.gguf:7 \
  --slug new-model --box my-box --out runs/like-new-model
```

With `--ppl-corpus TEXT` the run also scores TEXT with the family's perplexity
tool (`flint_ppl`, `inkling2_ppl`, `ling3_ppl`, `qwen35_ppl`, `raon1_ppl`,
`glimmer_ppl`, `lfm2_ppl`, `qfn_ppl`; they are not in the default build, so
build the one you need with `cmake --build build/release --target flint_ppl`
and leave it beside the `superroc` binary or name its folder with
`--ppl-dir`) once with no switch, once with the exact switches and once with
the tuned switches. The exact switches must print the same perplexity as no
switch. The tuned switches must stay within `--ppl-limit` (default 1.02) of
the exact value; outside it the tuned setup, and a drafter setup built on it,
is not proposed and the run exits 4. `--ppl-ctx`, `--ppl-chunks` and
`--ppl-legs` size the windows and pick the legs (`prompt` scores the batched
prompt pass, `decode` feeds the text token by token); a second call with
other sizes adds legs and keeps the finished ones. Where the tool prints a
running value after every window, the tuned line also says in how many
windows the tuned setup is worse and gives the mean difference of the window
losses with its standard error. Read that before the ratio: a setup that only
changes rounding can move one window by a few percent in either direction on
some files, so score several windows (`--ppl-chunks 8` or more) before a ratio
is read as a loss. The verdict itself stays the ratio. Without `--ppl-corpus`
a tuned pick carries a note that its perplexity still has to be checked.

A file that carries MTP tensors gets a draft setup (`--speculative mtp`)
without `--drafter`; `--drafter none` leaves it out. When only the tuned or
the draft setup fails to start, the run goes on, proposes the default setup
and shows that setup's last server lines.

For a file whose storage layout is not on the family's checked list, the
family setup asks for the exact switches with `--recipe family` and the
byte-identity check against `--recipe off` is the proof for that layout: when
it passes, the report names the row to add to the checked list
(`kCheckedLayouts` in `src/cli/serve/recipe.cpp`), after which `serve -m FILE`
alone applies the switches to every file quantized the same way. Until then
the proposed entry and the card draft keep `--recipe family`.

A server that does not come up, or that exits during the requests, is
reported with the engine's own last lines: an unsupported storage type is
named there (`Unsupported GGUF storage type 40 in tensor ...` from the file
reader, `unsupported type N` from a kernel that has no reader for a weight
type). `tools/recipe/proven-types.json` lists, per family, the storage types
of files that already passed; a file with other types is flagged, not
refused, and a run that passes proposes the extended list.

The run writes `REPORT.md` (one row per setup: prompt and generation speed,
tool calls, gates), `gate.json`, `numbers.txt` and, under `proposed/`, a
llama-swap model entry for the fastest setup that passed and a model-card
draft with the run's numbers. Nothing is installed or changed: the files are
for review. With `--budget-s` the run stops before a setup that would not fit
the time left and the same command resumes it.

## Generating a recipe

`tools/recipe/command_to_recipe.py` converts a server command line (environment
assignments, binary, `serve ... llm ...` arguments) into a recipe file:

```sh
python3 tools/recipe/command_to_recipe.py serve.line superroc-recipe.json
```

`SUPERROC_`/`LFN_`/`LING3_` assignments become `env`, except the input-file
variables (`SUPERROC_INT4_WEIGHTS`, `SUPERROC_TENSOR_OVERLAY`, `SUPERROC_FN_DFLASH_MODEL`), which become
`files` with the basename. Variables a recipe cannot set, and variables this
source tree does not read, are dropped and listed on stderr. The `llm`
arguments a recipe may set become `args`; every other flag is dropped with its
value and listed on stderr. `--context` becomes `context`, the file-taking
flags (`--mtp-model`, `--dflash-model`, `--dspark-model`, `--mmproj`) become
`file_args` with the basename, and the model is the basename of `-m`.
`LD_LIBRARY_PATH` and other non-engine assignments are dropped and listed on
stderr, which also lists each `file_args` entry as
`<flag> needs '<basename>' beside the model`.
