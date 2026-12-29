# Field reports

Who uses, tests and repairs Super Roc besides its developer, and how to add your own result.

## Used elsewhere

- [Lemonade](https://github.com/lemonade-sdk/lemonade) lists two of the model builds in its own
  [model list](https://github.com/lemonade-sdk/lemonade/blob/main/src/cpp/resources/server_models.json):
  `Qwen3.8-27B-ROCmFP4-STRIX-MTP` and `Gemma-4-26B-A4B-it-ROCmFP4`.
- The independent [Strix Benchmarks](https://github.com/JohannesBertens/strix-benchmarks) build and measure Super Roc
  beside other engines ([their notes](https://github.com/JohannesBertens/strix-benchmarks/blob/main/scripts/superroc/README.md)).

## Reported and repaired

| Report | What it was | Result |
| --- | --- | --- |
| [Pull request 2](https://github.com/kingjones30/superroc/pull/2) | A matrix type and a device copy that newer compilers refuse | Merged, in 0.26.0 |
| [Issue 3](https://github.com/kingjones30/superroc/issues/3) | Recipes failed when model files were links into a download cache | Repaired in 0.26.5 |
| [Issue 4](https://github.com/kingjones30/superroc/issues/4) | Results from other AMD GPUs | Open: please add yours |

The [issue list](https://github.com/kingjones30/superroc/issues) has the current state of everything else.

## Downloads

On 2026-12-29: 951 downloads of the release files and 334,953 downloads of the model files in the last 30 days.

```sh
gh api repos/kingjones30/superroc/releases --paginate --jq '[.[].assets[].download_count] | add'
curl -s "https://huggingface.co/api/models?author=kingjones777&limit=1000" |
  python3 -c "import json,sys; print(sum(m.get('downloads', 0) for m in json.load(sys.stdin)))"
```

## Repeat our measurements

- [BENCHMARKS.md](BENCHMARKS.md) has the commands, texts and settings behind the published speeds, among them
  Lemonade's own benchmark: `lemonade bench <model> --scenarios context-4k context-32k chat-long-output --ctx-size 40960 --runs 2`.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) has the checks that a reply stays the same, live and cold.
- [CACHING.md](CACHING.md) shows how to see the prompt cache work on your own chat.
- [TESTING.md](TESTING.md) runs the automatic tests; those for the processor need no GPU.

## Add yours

Open a [field report or a benchmark result](https://github.com/kingjones30/superroc/issues/new/choose). Bad results help as
much as good ones. Include the hardware, the memory split, the versions, the model file with its sha256, the exact command
and the result.

For a first code change: keep it small, run the tests in [TESTING.md](TESTING.md), and open a pull request with the test
result and the measured effect.
