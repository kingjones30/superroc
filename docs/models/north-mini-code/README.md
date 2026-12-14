# North Mini Code 1.0, ROCmFP4 STRIX

North Mini Code 1.0 is a 49-layer mixture-of-experts coding model with windowed attention. Super Roc serves it as the
`cohere2moe` family on its Flint chassis, from release 0.25.0.

| | |
|---|---|
| Base model | [CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) |
| License | apache-2.0 |
| Architecture | `cohere2moe`: 49 layers (one dense lead layer, 48 with 128 experts, 8 used per token, sigmoid gating, no shared expert), attention and FFN in parallel on one norm, 32 query / 4 KV heads of 128, a 4,096-token window on three of every four layers, 262,144-token vocabulary |

## Files

| File | Role | Repository |
|---|---|---|
| `North-Mini-Code-1.0-Q4_0_ROCMFP4_STRIX.gguf` | model | [kingjones777/North-Mini-Code-1.0-ROCmFP4-STRIX-GGUF](https://huggingface.co/kingjones777/North-Mini-Code-1.0-ROCmFP4-STRIX-GGUF) |

Stock quantisations of the model (for example an IQ4_XS file) load too.

## Serve

```sh
superroc serve --host 127.0.0.1 --port 8080 llm -m /path/to/North-Mini-Code-1.0-Q4_0_ROCMFP4_STRIX.gguf --served-model-name north-mini-code --context 65536
```

## Measured on Super Roc

AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB, ROCm 7.2.4. Release 0.25.0, measured 2026-12-14. One request at a
time, temperature 0, cold prompt cache, no drafter, the serve command above.

| Measurement | ROCmFP4 STRIX file | Stock IQ4_XS file (5.64 bpw) |
|---|---:|---:|
| Prompt processing, 1,492-token prompt | 2,504.8 tok/s | 627.1 tok/s |
| Prompt processing, 12,001-token prompt | 2,016.1 tok/s | 662.6 tok/s |
| Prompt processing, 23,956-token prompt | 1,748.2 tok/s | 648.7 tok/s |
| Generation after those prompts (up to 256 tokens) | 67.1 / 52.3 / 44.5 tok/s | 42.8 / 36.9 / 32.4 tok/s |
| Code generation, 6 prompts, up to 256 tokens each, mean (range) | 71.5 tok/s (71.4-71.6) | 44.9 tok/s (44.7-45.2) |
| Tool calls with an expected tool, correct (tool_choice auto) | 6/6 | 6/6 |

## Quality

Perplexity on 512-token windows of the test corpus (255 scored tokens): 5.4056 for the ROCmFP4 file and 5.4726 for the
stock IQ4_XS file through one-token decode. The batched prompt pass scores 5.3923 and 5.4306 on the same windows; its
replies are not token-identical to the row-by-row pass (`SUPERROC_NORTH_PREFILL_ROWS=1`), which this release keeps for
comparison. Verify rows of 2 to 8 tokens give the same top token as the one-token step at all 2,000 positions tested.

## Notes

- A forced tool call (`tool_choice: "required"` on a request that needs no tool, or a named function) is not enforced
  for this family yet: when the model answers without a tool call the server returns HTTP 502 with
  `tool_choice_unsatisfied`.
- The publisher's block drafter is not offered: on this machine it was accepted on 62-66 % of positions but made
  generation slower than plain decoding, so this release serves the model without a drafter.
