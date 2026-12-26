# Model factory: from a link to a checked file

One command takes a Hugging Face link (or a local folder) to a quantized, verified and
packaged model. It never uploads and never changes a serving entry: it ends with a
folder to review. Tools: `tools/factory/build_model.py` and `superroc-quant`.

```sh
B=tools/factory/build_model.py
python3 $B plan OWNER/NAME --work W -o W/plan.json     # reads metadata and headers only
python3 $B plan OWNER/NAME --text-only -o W/plan.json  # a model that takes images, built without them
python3 $B run  W/plan.json --work W --quant-bin superroc-quant
python3 $B batch list.txt --work ROOT --quant-bin superroc-quant   # several links at once
python3 $B status ROOT ; python3 $B report W
python3 $B handoff ROOT                                # the verdict: exit 0 only if every build is ready
python3 $B drafter-check                               # is a newer drafter, draft head or projector upstream?
```

From links to folders ready for review, in one command:

```sh
python3 $B batch list.txt --work ROOT --quant-bin superroc-quant --reference-dir PUBLISHED \
  --check-cmd 'python3 {smoke} --bin superroc --model {model} --out {out}'
```

## What a build is made of

| Piece | Where it comes from |
|---|---|
| Family | `tools/factory/families/NAME.json`: which shape it matches, the type table, how the reference file was built |
| Type table | `NAME.types.tsv`, every tensor's storage type, copied from a file we already published (`--like`) |
| Source | the full-precision form the family names: a BF16/F16/F32 GGUF, or the original weights plus a conversion |
| Checks | every tensor's type against the table, tokenizer and template unchanged, optional tensor-by-tensor comparison with the reference, smoke test on the GPU |

`plan` refuses, with one sentence, before anything is downloaded: an architecture no
family knows, a gated repository, a missing license, a disk too small, a low-bit source
(requantizing loses quality), tensors the table does not know, a model that takes images
when its family names no image projector or the engine loads none for it.

## Image input

A model that takes images ships with working image input. The projector its family names
goes into `upload/`, whoever published it, the smoke test loads it, and the build is ready
only when the running server names the colors of three pictures correctly. Where that
cannot be, somebody has to say so: `plan --text-only`, or `OWNER/NAME --text-only` as the
line of a batch list. The build then has no projector, its README and records say that it
has no image input, and its verdict reads `TEXT ONLY, READY FOR REVIEW WITHOUT IMAGE INPUT`.
`families-check` names the families that build only that way.

## Families

A repository is matched to a family from its headers alone:

- a GGUF repository by `general.architecture` and the sizes in the header;
- an original-weights repository by `config.json`: the model type and every size in it
  (`match.config`). Same signature = same shape: the table applies as it is. Same model
  type with other sizes = sibling: the table applies by layer pattern and the full
  quality check is needed. When several families share a shape (a model and its
  fine-tunes) the parent is taken: the one built from this repository, then the one of
  its base model, then the one with the nearest name. The table comes from the family,
  the name does not: a fine-tune is published under its own.

`families-sync --registry DIR` writes a family for every published model of a registry
folder (headers only). `families-enrich` then fills what only the files can say: recipe,
post-pass and importance matrix from the reference file's own header, the config
signature and source kind from the source repository.

## The source's float type is part of the recipe

Measured on two families: built from the F16 form the output equals the published file
in every tensor; from BF16 or F32 dozens of tensors differ. So each family pins its
source (`source.file_type`, and `source.outtype` for a conversion).

```sh
python3 $B family-pin --family NAME --reference-file PUBLISHED.gguf --work W --quant-bin superroc-quant
```

tries each form the source offers, compares every tensor with the reference, and records
the one that reproduces it. Run it once per family.

## Original weights

A machine names its converter once, in `~/.config/superroc/factory.json`
(`{"converter": "CMD {srcdir} --outfile {out} --outtype {outtype}"}`), in
`SUPERROC_CONVERTER`, or with `--converter`. `{srcdir}` is the folder with config,
tokenizer and weights, `{out}` the GGUF to write, `{outtype}` bf16, f16 or f32. The
fetch stage downloads the weights and the small files beside them and keeps the
repository's folder layout.

## Importance matrix and post-pass

A family whose reference was built with an importance matrix records its SHA-256
(`imatrix.policy: required`). The matrix is found by that hash in the machine's store
(`imatrix-add FILE` puts one there once; `SUPERROC_IMATRIX_DIR` or
`~/.cache/superroc/imatrix`), or given with `--imatrix FILE`; a file with another hash
is refused; a fine-tune that needs its own matrix gets its own family entry with
policy `recompute`. The post-pass setting of the reference is passed to the quantizer.

For a `recompute` family the builder computes the matrix itself, from the model's own
full-precision file, before it quantizes:

```sh
export SUPERROC_IMATRIX_CMD='TOOL -m {model} -f {calib} -o {out}'   # any tool that writes the matrix as GGUF
export SUPERROC_IMATRIX_CALIB=/path/to/calibration.txt
```

(or `imatrix_cmd` and `imatrix_calib` in the machine's config file). The result is kept
as `W/imatrix.gguf` beside `W/imatrix.json`, which records the command, the text's
SHA-256, the matrix's SHA-256 and the time it took; it is also added to the store under
its hash. An unchanged model, text and command reuse it. The plan says which of the two
cases applies, or that a tool is needed; a run without one is refused with the two
settings to make. `--imatrix FILE` still wins over all of this.

## Newer drafters

`drafter-check` reads every family's recorded drafter, draft head and projector and asks
the hub what the file is today. It reads metadata only. Run it before speed work, a seat
move, a model card or a release.

| Verdict | Meaning |
|---|---|
| `current` | the file at the head of the repository has the recorded SHA-256 |
| `NEWER FILE upstream` | same name, other bytes: a new version to try |
| `FILE GONE at head` | the repository no longer has it; keep our copy |
| `no hash recorded` | the record cannot be compared; `head moved` says the repository changed since the pin |
| `(upstream name: X)` | the record carries a local spelling of the name; X is the file it was matched to |
| `unresolved` | the repository could not be read |

The last column lists other files of the same kind in that repository (another
quantization of the drafter, a new drafter beside the old one). The command exits 4 when
a recorded file changed or is gone, so a script can stop on it.

## Stages and receipts

`fetch` (16 parallel segments, resumable, SHA-256 against the hub's record) ·
`convert` · `quantize` · `verify` · `package` · `check`. Each writes
`W/stages/NN-name.json` with the command, inputs, outputs, hashes and seconds. A rerun
skips a stage only when its inputs are unchanged AND it ran the same command, so another
conversion type or quantizer option is never served from an old result. The quantizer, the
converter's own files and the importance matrix count as inputs.

`verify` checks each tensor's type against the family table, and that the tokenizer, the chat
template and the architecture's values are in the output exactly as in the source: every
entry, not a sample, and a dropped key counts. A converted model with a tensor the table has
no type for stops before the encoding. One part of a split GGUF is refused as a source.

`run --reference-file FILE [--require-same]` compares every tensor's type, shape and
payload hash with a local copy of the reference; with `--require-same` a comparison that
could not be made is a failure too. Every built file records where it came
from in its header (`superroc.quant.source.repo`, `.rev`, `.file`, `.sha256`, `.family`,
`.family.sha256`); `superroc-quant verify-manifest OUT.gguf` checks a file against its
receipt.

The plan reads the headers of original weights, so the size of the converted file is counted
from what is in them: 32-bit weights halve, and a source stored in 4-bit or 8-bit form grows
(the plan says so, with an upper bound, and that the converter must read that form). A vision
projector or a draft head beside the model is never taken as the source. A conversion
repository that states no license is under its base model's, and the plan names it. When the
family record says where its importance matrix is published, the run fetches it by hash into
the machine's store; a file with another hash is refused.

When upstream states Apache 2.0 by name but ships no license file, the official text goes with
the upload. A license that names its owner (MIT) or has its own terms must come from the
repository; without its text the build is not ready.

A matrix that is no longer published is marked so in its family record (`"upstream": "gone"`,
with where it was). The run does not try to fetch it and says to put a copy in the store with
`imatrix-add`; `families-check` says whether this machine holds one.

`families-check` asks of every family record: can the published model be rebuilt from this
record today? It plans each family from its recorded source with headers only, downloads
nothing, and lists the source file picked and the disk peak. A family that does not plan,
plans as another shape, records no source, has a source stored below 16 bits, or needs a
matrix that the record does not place anywhere is named, and the command exits 4.

Before a run downloads anything it tries what would otherwise fail afterwards: the converter
and the quantizer are there, the importance matrix is at hand (fetched by hash when it is
published) or its tool is set, and, for a GGUF source, the quantize command itself is rehearsed
with `--dry-run` on the source's header, a few megabytes in a sparse file of the full size. A
build the quantizer does not take is refused in seconds with the quantizer's own words.

A file is downloaded as pieces side by side, each written straight to its place in the
destination a few megabytes at a time: the disk holds the file once and memory holds only what
is in flight, whatever the size. One small marker per finished piece lets a stopped download
go on where it was. A run is refused before it fetches anything when the process may not write
a file as large as the run needs (`ulimit -f`); a job queue that caps file sizes is the usual
cause, and the build then belongs outside it with only the GPU check inside.

An 8-bit file is a source when its matrices are 8-bit or wider. A few tensors below 8 bits (a
draft block's experts, in one published file) are accepted only where the family stores them
at 8 bits or more; the plan names them, because storing them wider adds nothing back. A tensor
that would be squeezed a second time is refused.

A GGUF source in parts (`NAME-00001-of-00002.gguf`) is one source: the plan reads every part's
header, the run fetches all of them, and the quantizer is given the first. A set with a part
missing is refused.

While the file arrives it is hashed, and one GGUF source is quantized as well: each tensor is
encoded as soon as its bytes are there (`superroc-quant --input-part`). The quantizer publishes
its file only after the whole source has the expected hash, so a download that breaks off or
brings the wrong file leaves no model. The quantize stage takes that build when its command is
the one it would run now, with the quantizer and the matrix it began with, and the receipt
says `during_download`. A source that has to be
converted first, a family whose importance matrix is computed from the source, and a folder that
already holds a build are quantized after the download. `BUILD_MODEL_NO_EARLY=1` turns it off.

A download that fails in passing (a dropped connection, a busy server) is tried again, four
times by default with a growing pause (`BUILD_MODEL_FETCH_TRIES`); a refusal is not. A build
that does not finish in a batch leaves its reason in `FAILED.txt` in its folder, and `status`
shows it.

Every run checks the disk before it writes: what the plan says the run still has to write,
less what is already in the folder, plus a 2 GB margin, must be free, or the run is refused. A
failed rebuild keeps the last good build for the next try.

A second build in the same folder (after the family's type table or a rule changed) hands the
first build and its manifest to the quantizer: every tensor whose source, target type, matrix
and post-pass are unchanged is copied, byte-identical to encoding it again, and only the rest
is encoded. The receipt records the plain command, so the stage is cached as before.

## What comes out

| In the work folder `W` | What it is |
|---|---|
| `upload/` | The model under the family's file name, LICENSE (the source's whole text), README, `superroc-recipe.json`, and SHA256SUMS over all of them. One file is a link to the built file, not a second copy. A model above 45 GB is written as shards `NAME-00001-of-0000N.gguf`. |
| `companions/` | Files the checks need but that are not published with the model (a drafter that lives in another repository), fetched at their pinned revision and hash. |
| `intake.json` | The batch record of the release standard's runner (`superroc-intake/1`). |
| `registry/SLUG.json` | A registry record to start from. It holds no numbers; routes, measurements and cards are added when they exist. |
| `REVIEW.md` | One page: source and revision, family, stage times, the comparison with the published file, the image input, the smoke test, the files with their hashes, the command that serves the packaged model with its projector and drafter, every open item, and a verdict. |
| `MISSING.txt` | Anything that could not be filled. Nothing is invented. |

The batch record follows the runner's manifest rules, and `handoff.intake_problems`
checks them before a GPU is booked:

- `model`, `mmproj` and `draft.file` are paths inside the folder; `source` is a plain
  https address; `sha256` pins GGUF inputs only (every shard, the projector, the drafter).
- `context` is the family's value, else the context length in the built file's own
  header: a model is served at its native context unless its family says otherwise.
- `effort` and `draft` appear only when the family states them and the file is present.
- What the runner does not read (the full-precision reference of the quality checks,
  provenance) sits under `metadata`.

Shards are whole GGUF files that carry the split keys (`tools/factory/ggufsplit.py SRC STEM
MAX_BYTES` does the same by hand), so the engine loads the first one as the whole model; the
source is copied in pieces and never read into memory. A published 1.56 GB file cut into four
shards gives the same greedy replies, token counts and smoke-test result as the single file.
The plan lists the companions it will fetch, and its disk estimate counts them and the
second copy that shards are.

`batch` also writes `ROOT/batch.json`, one record for its models that are ready, with paths
relative to `ROOT`: that file is the runner's `--manifest`. When none is ready, or two models
have one name, there is no such file, and an older one becomes `batch.json.not-ready`.
`REVIEW.md` says READY FOR REVIEW only when every stage passed, the smoke test passed on the
very bytes in `upload/` (`check.json` names their hashes), the record reads cleanly and
nothing is missing. A rebuilt model needs a new test. With `--reference-dir`, each build is compared tensor by tensor with the
published file of its own name. In a batch the models run side by side, with one download,
one conversion or encoding and one smoke test at a time; a smoke speed is a reading taken
while other builds may be running, not a card number.

`tools/factory/smoke.py --bin superroc --model FILE --out check.json` starts the file,
asks an arithmetic question, sends a long prompt and a follow-up (the follow-up must be
served from the cache), measures two generations, gives the model a thinking budget of 40
tokens, and fails on any server error or a failed warm-up. With the drafter's options
(`--drafter=--speculative --drafter=mtp`) it also starts a second server and fails when a
reply changes with the drafter or when no draft token was accepted; `--drafter-may-differ` only
reports changed replies, for the families whose page says so. A model with an image projector
names the colours of three plain pictures and of one with four different quarters, and of that
one again with the drafter; `--drafter-without-images` leaves the last question out, for models
whose page says that pictures and drafter do not go together. A seat should also run with
`--strict-warmup`: a model whose warm-up generation fails then exits instead of reporting ready.

## The drafter setting

A drafter's best draft length differs from model to model, and a wrong one costs more than a
tenth of the speed. `tools/factory/tune.py` finds it:

```sh
python3 tools/factory/tune.py --bin superroc --work DIR          # a finished work folder
python3 tools/factory/tune.py --bin superroc --model FILE --out tune.json --drafter=--speculative --drafter=mtp
```

It serves prose, code, a thinking request and a long prompt without the drafter, with the engine's own
choice and with a handful of draft lengths and confidence gates. The fastest setting then
meets the engine's choice and no drafter on prompts it was not picked on, in both orders.
It is kept only when it is at least 3 % faster there. One kind of text may lose 3 %, or half
of what the whole gains, but never fall below serving without a drafter; otherwise the
engine's choice stays. A drafter that makes the model slower is left out.
Exit 4 means a reply changed (`--drafter-may-differ` only reports that), exit 5 that two runs
of the same setting were more than 5 % apart, so the machine was not quiet enough to decide.

One 35B-A3B model took two minutes on a Ryzen AI Max+ 395, before the long prompt and the
eighth setting were added: seven settings, then five runs on the second set, where the two runs of each setting agreed within 0.2 %. The engine's own
choice won there, 119 tok/s against 74 without the drafter.

In a work folder the result is `tune.json`: `REVIEW.md` states it, the serve command and
`superroc-recipe.json` use it. As part of a build:

```sh
--check-cmd 'python3 {smoke} --bin superroc --model {model} --out {out} && python3 {tune} --bin superroc --work {work}'
```

`superroc-recipe.json` in the package follows [recipes.md](recipes.md): the model's name, the
projector and drafter that ship beside it, the drafter setting, the context. `--recipe auto`
applies it.

## Measured (one machine, 32 threads)

| Build | Time | Result |
|---|---|---|
| 2.6B from a GGUF link (5.4 GB source) | 46 s | equals the published file, 266 of 266 tensors |
| 2.6B from a GGUF link up to the verify stage, quantized during the download (two runs each) | 27.4 s against 31.3 s | the same bytes; 2.1 to 2.7 s of quantizing left after the download, against 6.1 to 6.3 s |
| 1.2B from original weights (2.3 GB), with conversion | 30 s | equals the published file, 148 of 148 tensors |
| both at once (`batch`) | 50 s | both equal; both pass the smoke test |
| both at once, link to review folder (build, compare, smoke test, review page, batch record) | 54 s | both READY FOR REVIEW; the release runner's plan stage accepts the record as written |
| 2.6B rebuilt in the same folder after 3 of its 266 tensors change type in the family table | quantize stage 5.0 s against 8.3 s | byte-identical to a build in a fresh folder; 263 tensors reused |
| 2.6B again after 3 of its 266 tensors change type, with `--reuse` (quantize step only) | 1.9 s against 5.3 s in full | byte-identical to the full build; 263 tensors reused |
| the same with 28 tensors changed | 1.7 s against 4.8 s in full | byte-identical; 238 tensors reused |

## What it does not do

Port a new architecture, upload, or change a serving entry. It computes an importance
matrix only through the tool the machine is configured with. A sibling (other sizes) and every new file still go through the quality standard
before release.
