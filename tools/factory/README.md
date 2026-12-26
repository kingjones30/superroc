# factory

`tools/factory/build_model.py` builds a checked, ready-to-review folder from a
model link with one command. Standard library only, Python 3.9+.

Subcommands:

- `plan SOURCE [--rev R] [--family NAME] [--work DIR] [--also NAME] [--source-file NAME] [--text-only] -o plan.json` (prints the picked source file and why: family source first, then BF16, F16, F32)
- `run plan.json --work DIR --quant-bin BIN [--converter 'CMD with {src} {out}'] [--until STAGE] [--drop-source] [--check-cmd 'CMD with {model} {out} {smoke}'] [--reference-file PATH] [--require-same]`
- `package --work DIR --plan plan.json` (copies the source LICENSE file, else the base model's; README keeps the license id line)
- `batch LIST.txt --work ROOT [...]` (one source per line; `OWNER/NAME --text-only` for a build without image input)
- `status ROOT`
- `family-from SOURCE --name NAME [--parent OWNER/NAME] [--source OWNER/NAME[:FILETYPE]]` (title = upstream repo name minus `-GGUF`; file pattern keeps the published suffix; slug = lower-case title)
- `families-sync --registry DIR` (headers only; writes `families/<slug>.json` + `.types.tsv` + `INDEX.md`)
- `upstream-check` (one table; exit 0 always)
- `report DIR`

Families live in `tools/factory/families/` as `NAME.json` plus
`NAME.types.tsv`. Rates in `tools/factory/rates.json` hold per-stage
bytes-per-second estimates and are updated by every run. Card template in
`tools/factory/card.md.tmpl` uses `{{var}}` placeholders; a line whose
number has no receipt is left out and the name is listed in `MISSING.txt`.

`tools/factory/smoke.py` serves a model file and checks arithmetic, a
~2k-token prompt, cache reuse (>= 90 %), code/prose speed, thinking off
and on a budget of 40 tokens, non-empty replies and a clean server log; it
writes `check.json` (exit 0 pass, 4 fail). `--drafter ARG` (repeatable)
starts a second server with the drafter's options and compares three
replies with and without it.

With `--out` in a work folder the smoke test serves what the folder ships: it adds the packaged image
projector by itself (`--arg=--mmproj --arg=FILE` names another one) and writes the hashes of the
model, or of its shards in order, and of the projector into `check.json`. `{model}` in a check command
is the packaged file. The review counts a `check.json` or `tune.json` only for the files it names; a
check command of your own that writes `check.json` without `model_sha256` speaks for the packaged model
when it was given `{model}`, `{work}` or `{batch}`.

## Models that take images

A source takes images when its repository is tagged so, holds an `mmproj` file, has a vision section in
its `config.json`, or belongs to a family that names a projector or was recorded from such a source. Its
build ships the projector the family names, in `upload/`, and is ready only after the image check of
`vision_check.py`: red, blue and red again through the public image API, with that very projector.

A family without a projector, or an architecture the engine loads none for (`NO_PROJECTOR` in
`vision_check.py`, compared with the engine's sources by its test), cannot give such a build. `plan` then
refuses and names `--text-only`. That build has no projector and no `--mmproj` in its recipe or command;
its README, its records and the review page say that it has no image input, and its verdict is
`TEXT ONLY, READY FOR REVIEW WITHOUT IMAGE INPUT`, never plain `READY FOR REVIEW`.

`tools/factory/tune.py` measures which draft length and confidence gate
make a drafter pay most (`--work DIR`, or `--model` with `--drafter`),
confirms the winner on prompts it was not picked on, and writes
`tune.json` (exit 0 a choice, 4 a changed reply, 5 too noisy). The review
page, the serve command and the packaged `superroc-recipe.json` use it.

`verify` compares every tensor against `--reference-file` when
the source matches the family source type and records
`same_as_reference`; `--provenance` keys are stored in the output header
and checked by `verify`.
