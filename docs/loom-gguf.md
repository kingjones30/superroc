# Read GGUF weights from a local Loom card

Use the explicit `loom-gguf:` prefix to select **Super Roc native inference** on a Loom package's text target. This mode never executes a Loom source program or compiled artifact. It uses the GGUF's metadata, tokenizer and weights plus Super Roc's own architecture implementation. Responses, features and performance may differ from the package's Loom implementation.

## Run a Loom page

One fetch, then one command:

```sh
superroc fetch loom:OWNER/PAGE
superroc serve llm -m loom:OWNER/PAGE
```

`fetch` reads the page's `model.json` and its `tokenizer.json` when there is one; it never takes the program or any other `*.loom` file. It chooses the page's text preset (`--preset NAME` when the card has several) and downloads that preset's weights, drafters and picture from the origins the card names, from huggingface.co only. It lists the files with their size and origin, the total and the free space, and asks `Download? [y/N]` unless `--yes` is given; it stops when the free space minus the total would fall below 5 GB. Files are written as `FILE.part`, resumed with a range request, checked by size and sha256, and only then renamed. The folder is `${SUPERROC_MODEL_DIR:-~/.local/share/superroc/models}/loom/OWNER--PAGE` unless `--dir` names another one, and its `superroc-fetch.json` records the page, the commit, the preset and every file's digest. Set `HF_TOKEN` to send a token; it goes to huggingface.co only and is never printed.

`-m loom:OWNER/PAGE` (add `#PRESET` to choose another preset) is accepted wherever `-m loom-gguf:` is, and `recipe` and `bench` take it as their bare model argument, as they take `loom-gguf:`. It means `loom-gguf:` on the fetched folder with the preset recorded there, and makes no network request. When the page is not fetched yet, the command prints the exact `superroc fetch` line to run.

From the card the server takes the preset's target files, a declared `mtp-*.gguf` sidecar, its drafter and its picture, and loads the drafters and towers the engine knows beside the model. It does not run the page's program, and it does not apply the card's sampling, context, tokenizer or service settings: the engine's defaults and flags apply. `--speculative`, `--mtp-model`, `--dflash-model`, `--dspark-model` and `--mmproj` still win over what the card contributes.

## Usage

Point the prefix at the package directory or its `model.json`. Install or stage the publisher's target weights under the paths declared in the card first. The adapter reads files locally. It makes no network requests and does not materialize another copy.

```sh
superroc recipe 'loom-gguf:/models/my-package'
superroc recipe 'loom-gguf:/models/my-package/model.json#chat'
superroc serve llm -m 'loom-gguf:/models/my-package#chat'
```

Replace `chat` with a key in the card's `presets` object. The preset identifies a service and variant, and only the target weight selection is imported. Omit the suffix when all text bindings declare the same ordered target list. Specify a preset to disambiguate multiple lists. The first `#` separates the preset, so package directory names containing that character are unsupported.

Use `recipe` to inspect the target before serving. This checks the reader path and architecture. The model-specific executor still checks tensor types, shapes and required metadata. An ordinary GGUF path continues through the existing loader. `serve llm` also loads the package's draft and vision companions when they are compatible, unless `--companions off` is given. A flag on the command line (`--speculative`, `--mtp-model`, `--dflash-model`, `--dspark-model`, `--draft-tokens` or `--mmproj`) wins over the bundle entry it replaces.

## Supported format

* A local Loom `model.json` with `schema_version` 1 and a text service. Cards are limited to 8 MiB.
* Target weights from `variants[variant].services[service].parameters.model.files` in declared order. Entries may be GGUF records with a relative `path` or relative filenames ending in `.gguf`. Content must pass Super Roc's GGUF checks.
* One file or a complete GGUF split set. A card can name shards such as `parameter/model-00001.gguf` without the conventional total count in the filename. The loader checks embedded shard order, count, architecture, version and tensor consistency. It never infers additional shard paths for a card.
* The target architecture must be in Super Roc's model-family registry. Each family retains its existing restrictions. This adapter adds no new network architectures or quantization kernels.

Use a trusted, stable package directory. Verify the publisher's file digests before loading. This importer does not authenticate origins or verify a fetch lock. It rejects absolute or parent-traversing parameter names, resolved paths outside the package, duplicate files, non-text bindings, partitioned variants, file transforms, missing weights and unsupported layouts. A card containing only programs or Safetensors cannot be imported by this route.

The importer itself applies no Loom sampling, context, chat template, tokenizer, service, hardware or other program configuration. The `serve llm` bundle adds the package's draft and tower files. For Loom program behavior use a dedicated Loom runtime. The `loom-gguf:` prefix is deliberately separate.

## Test

The existing CPU target `gguf_reader_test` covers synthetic ordinary and split GGUFs, disambiguation, target and sidecar separation, path boundaries, malformed cards and unchanged ordinary loading. In a configured test build run `ctest -R '^gguf_reader_test$' --output-on-failure`.

`loom_fetch_test` runs the fetch plan on cut-down copies of real cards: preset choice, file lists with origins, path and name refusals, digest and resume decisions, and the declared MTP sidecar. It needs no network. `bundle_test` covers the declared MTP companion beside the model. Run `ctest -R '^(loom_fetch_test|bundle_test)$' --output-on-failure`.
