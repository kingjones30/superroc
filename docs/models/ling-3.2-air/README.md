# Ling-3.2-air, ROCmFP4 STRIX

Ling-3.2-air is a 124B-parameter mixture-of-experts model with 5.5B parameters active per token, vision input and a
262,144-token context. Super Roc serves it as the `bailingmoe3` family, the same one as Ling-3.0-flash.

| | |
|---|---|
| Base model | [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) |
| License | MIT |
| Architecture | `bailingmoe3`: 42 layers in groups of six (five linear-attention KDA layers, then one multi-head latent attention layer), the first two dense; 512 experts, 8 used per token, plus one shared expert; one multi-token-prediction layer; 157,184-token vocabulary |

## Files

| File | Role | Size | Repository |
|---|---|---:|---|
| `Ling-3.2-air-Q4_0-ROCmFP4-STRIX-imatrix-headQ6K.gguf` | model | 69.81 GB | [kingjones777/Ling-3.2-air-ROCmFP4-STRIX-GGUF](https://huggingface.co/kingjones777/Ling-3.2-air-ROCmFP4-STRIX-GGUF) |
| `mmproj-Ling-3.2-air-bf16.gguf` | vision projector | 0.88 GB | same repository |

Recipe: `superroc-quant` STRIX from the BF16 model with the importance matrix published in
[bartowski/Ling-3.2-air-GGUF](https://huggingface.co/bartowski/Ling-3.2-air-GGUF); output head and token embedding Q6_K,
the multi-token-prediction block Q8_0, router and convolution weights F32. Stock quantisations of the model (for example
the Q4_0 file from the same repository) load too.

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm --recipe tuned \
  -m /path/to/Ling-3.2-air-Q4_0-ROCmFP4-STRIX-imatrix-headQ6K.gguf \
  --mmproj /path/to/mmproj-Ling-3.2-air-bf16.gguf --served-model-name ling-3.2-air --context 32768
```

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. Release 0.25.0, measured 2026-12-14. One request at a
time, temperature 0, cold prompt cache, the serve command above (the stock file with the same flags).

| Measurement | ROCmFP4 STRIX file | Stock Q4_0 file |
|---|---:|---:|
| Prompt processing, 1,641-token prompt | 597.3 tok/s | 612.5 tok/s |
| Prompt processing, 13,837-token prompt | 534.5 tok/s | 563.1 tok/s |
| Prompt processing, 27,727-token prompt | 463.3 tok/s | 483.8 tok/s |
| Generation after those prompts (up to 256 tokens) | 44.7 / 39.1 / 36.0 tok/s | 36.1 / 32.5 / 30.2 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 42.8 tok/s (42.8-42.9) | 34.8 tok/s (34.7-34.8) |
| Tool calls with an expected tool, correct | 6/6 | 6/6 |

The same release with the serve command above also passed a served check: the second turn of a 3,134-token conversation
reused 3,155 of 3,178 prompt tokens from the cache, a sampled reply, a required and an automatic tool call, and an image
question with a follow-up turn.

## Quality

Perplexity of an 11,467-token English technical document read in one pass inside an assistant turn of the model's chat
template (thinking off; only the document's tokens scored): 5.8808 for the ROCmFP4 file and 5.8345 for the stock Q4_0
file. Scored as raw text without the chat template, both files lose accuracy past about 7,000 tokens of a single read
(and score in independent 512-token windows 12.37 against 12.54), so use the chat template for long inputs.

## Notes

- Thinking is on by default, as in the model's own chat template; with a small output limit the whole budget can stay
  inside the reasoning and leave the answer empty, so allow room or switch thinking off.
- With this file and `--recipe tuned` a prompt is read 2,048 tokens per pass on half-precision rows: 2,127 tokens per
  second on a prompt of 2,063 tokens and 2,325 on one of 8,192, where the same machine read 607 and 551 before. The
  tables above are of release 0.25.0, which did not have this. `LING3_PREFILL_CHUNK=512 SUPERROC_LING3_PF16=0` brings
  the earlier route back.
- The model's own multi-token-prediction layer drafts one token ahead when the server is started without speculative
  options and without `--mmproj`: the same replies, code 9 to 18 % and prose 4 to 9 % faster, for 3.5 GiB more memory and
  2 to 7 % less prompt speed. With a picture projector loaded, as in the serve command above, it stays off; `--speculative off` turns it off everywhere. In release 0.25.0
  drafting made this model slower.
- `--context` goes up to 262,144 tokens, the length the model's position settings are made for. Its configuration names a
  position scaling for contexts up to 1,048,576; Super Roc does not have it and refuses a longer `--context`.
- A forced tool call (`tool_choice: "required"` on a request that needs no tool, or a named function) is not enforced
  for this family yet: when the model answers without a tool call the server returns HTTP 502 with
  `tool_choice_unsatisfied`.
