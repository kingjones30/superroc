Super Roc @VERSION@ for AMD GPUs other than Strix Halo. Same source as the
[@VERSION@ release](https://github.com/kingjones30/superroc/releases/tag/v@VERSION@), built once per chip.

**This is a preview.** I test on Strix Halo (`gfx1151`). These builds compiled and passed the checks that need no GPU.
They have not run on these chips here, and I have no speeds for them.

| Download | GPUs |
|---|---|
| `gfx1150` | Radeon 890M, 880M (Ryzen AI 300, Strix Point) |
| `gfx1152` | Radeon 860M, 840M (Krackan Point) |
| `gfx1100` | RX 7900 XTX, 7900 XT, 7900 GRE |
| `gfx1101` | RX 7800 XT, 7700 XT |
| `gfx1102` | RX 7600, 7600 XT |
| `gfx1103` | Radeon 780M, 760M (Ryzen 7040 and 8040) |
| `gfx1200` | RX 9060 XT, 9060 |
| `gfx1201` | RX 9070 XT, 9070 GRE, 9070 |

You need Linux x86-64 and ROCm 7.2 or newer. Take the archive for your chip and check it first:

```sh
sha256sum --ignore-missing -c SHA256SUMS-amd-preview
tar -xzf superroc-@VERSION@-preview-linux-x86_64-rocm7.2-gfx1150.tar.gz
cd superroc-@VERSION@-preview-linux-x86_64-rocm7.2-gfx1150
./superroc --gpu-report
```

`--gpu-report` needs no model and sends nothing. It prints two results, for waves of 32 and of 64, and both should say
`PASS`. If one says `FAIL`, stop there and tell me.

Then run a model:

```sh
./superroc --weight-budget-mib auto prompt -m /path/to/model.gguf -t 0 -p "What is 17 times 23?"
```

The answer is 391. `AMD-PREVIEW.md` in the archive explains how to run models that are larger than your card's memory.

Please post your report in [issue #4](https://github.com/kingjones30/superroc/issues/4), also when it fails.
