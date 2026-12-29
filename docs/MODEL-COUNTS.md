# Model counts

Several numbers of models appear in our pages.
They count different things, so they do not contradict each other.

Date: 2026-12-29 (UTC)

| Count | What it means | Where it comes from |
| ---: | --- | --- |
| 193 | **a** published models: every public repository of the model account. | the Hugging Face models API |
| 120 | **b** ROCmFP4 builds: published repositories whose name contains ROCmFP4. | the same API answer |
| 80 | **c models**: the models in the Lemonade list. | docs/lemonade/catalog.json |
| 84 | **c repositories**: distinct repositories they take files from; 79 hold the main weights. | the same catalog |
| 35 | **d** measured on Super Roc: distinct repositories in measured README table rows. | README.md, section Models |

The a and b counts come from the public API answer of the model account:
<https://huggingface.co/api/models?author=kingjones777&limit=1000&full=true>

The d count is the number of distinct repositories linked in a row of the Models table
in README.md whose Prompt or Generation cell holds a number. 35 of the 35 are in b.
Every one of them is also in a, so every link points at a published repository.

## The repositories of d

- <https://huggingface.co/kingjones777/Agents-A1-Abliterated-MTP-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Agnes-3.0-Flash-Preview-MTP-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/BTL-4-ROCmFP4-STRIX_LEAN-GGUF>
- <https://huggingface.co/kingjones777/Cyber-Tiel-Coder-35B-A3B-MTP-ROCmFP4-STRIX_LEAN-GGUF>
- <https://huggingface.co/kingjones777/Flint-1.1-40B-A2.5B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Flint-1.1-Uncensored-40B-A2.5B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Flint-40B-A2.5B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Gemma-4-31B-it-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Inkling-2-Mini-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/KAT-Coder-V2.5-Dev-Abliterated-MTP-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/LFM2.5-1.2B-Instruct-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/LFM2.5-2.6B-ROCmFP4-LEAN-GGUF>
- <https://huggingface.co/kingjones777/LFM2.5-24B-A2B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/LFM2.5-8B-A1B-ROCmFP4-LEAN-GGUF>
- <https://huggingface.co/kingjones777/Ling-3.0-flash-VL-MTP-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Ling-3.2-air-ROCmFP4-STRIX-GGUF>
- <https://huggingface.co/kingjones777/MiMo-V2.6-Distill-Qwen-9B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/MiniCPM-V-4.7-35B-A3B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Muse-Glimmer-1.5-30B-Uncensored-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF>
- <https://huggingface.co/kingjones777/NemoChonk-Nano-95B-A7B-Preview-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Nex-N2.5-mini-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/North-Mini-Code-1.0-ROCmFP4-STRIX-GGUF>
- <https://huggingface.co/kingjones777/Ornith-1.5-35B-A3B-ROCmFP4-STRIX-LEAN-GGUF>
- <https://huggingface.co/kingjones777/Ornith-1.5-9B-ROCmFP4-STRIX-LEAN-GGUF>
- <https://huggingface.co/kingjones777/OxCoder-9B-MTP-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF>
- <https://huggingface.co/kingjones777/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-Heretic-ROCmFP4-FAST-imatrix-GGUF>
- <https://huggingface.co/kingjones777/Qwen3.8-27B-Uncensored-ROCmFP4-STRIX-MTP-GGUF>
- <https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-ROCmFP4-STRIX_LEAN-GGUF>
- <https://huggingface.co/kingjones777/Qwen3.8-Flash-Next-Uncensored-ROCmFP4-STRIX_LEAN-imatrix-GGUF>
- <https://huggingface.co/kingjones777/Qwen4-35B-A3B-Cyber-ROCmFP4-GGUF>
- <https://huggingface.co/kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF>

## How to recompute

    python3 tools/docs/model_counts.py --write
    python3 tools/docs/model_counts.py --check

--write asks the API and writes this file. --check needs no network: it recomputes
c and d from the repository and fails when this file or the README line disagrees.
