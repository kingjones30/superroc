# Quality lab

Three commands measure what quantization costs and spend extra bytes where
they buy the most. All runs are CPU only.

To compare two `superroc logits` folders, read matching `window-<w>.bin`
files as rows of little-endian float32 whose width is the vocabulary in
`manifest.json`, turn each row into a probability distribution, and take
KL(reference || candidate) on every row. The mean of those values is the
divergence between the two runs.

## Commands

`qlab_cpu tape MODEL.gguf LIST.txt OUT.tape [--window 256] [--score-from 64] [--topk 256]`
loads a GGUF, decodes every 2-D tensor to F32 once (own buffers, refs
repointed; 1-D tensors too when not F32), then runs one window per listed
file (first `window` tokens; shorter files are skipped and named). For
positions at or past `score-from` it stores the label id, its
log-probability, the top-k ids and logits, and the log-sum-exp of all
logits. Threads: one worker per document with its own caches, weights
shared. Header: model sha256, token ids hash, vocabulary hash, vocabulary
size, counts.

`qlab_cpu score MODEL.gguf REF.tape OUT.json` runs the same windows through
MODEL and refuses a different tokenizer, vocabulary, or ids hash. Per
position it reports KL(ref || model) over the reference top-k ids plus one
bucket for the rest (`"kl": "top256+tail"`), top-1 agreement, and label NLL
for both. JSON fields: model, sha256, positions, documents, ppl_ref,
ppl_model, ppl_ratio (model/ref), kl_mean, kl_p999 (99.9th percentile),
top1_agree, top1_agree_low95 (bootstrap over documents, 2000 resamples,
fixed seed 12345, 5th percentile), rms_dp_label (RMS change of the label
probability), seconds, per_document (doc, positions, ppl_ref, ppl_model,
kl_mean, top1_agree). Scoring the reference against itself gives kl_mean 0
exactly and top1 1.

`qsens.py damage --real REAL --calib-list LIST --calib-tape TAPE --sq-base
SQBASE --qlab QLAB --workdir DIR --out SENS.json` builds one variant per
class (tensor names with `blk.N.` removed) with only that class quantized
to the STRIX_LEAN 4-bit type, everything else kept in source type (verified
by dry run), scores on the calibration tape, and writes per class tensors,
elements, bytes_4bit, bytes_q8, type_4bit, kl_mean, kl_p999, top1_agree,
d_ppl (model minus ref). The three largest kl_mean classes are also split
into layers 0-1 / 2-22 / 23-24 bands.

`qscan REAL.gguf TRACE.txt OUT.json` has no forward pass. For every 2-D
tensor and each of its STRIX_LEAN 4-bit type, Q8_0, Q6_K it reports
relative error ||W-Q(W)||/||W|| with the project encoders/decoders, largest
row relative error, and kurtosis. Proxy per class is the sum over tensors
of rel_err squared times elements. `qalloc.py --sens SENS.json --cost
COST.json --budget-bytes N --out-rules RULES --out-json OUT.json` (or
`--budget-percent P --base-bytes B`) greedily picks classes and bands by
kl_mean per extra byte, upgrading to Q8_0 (heads via Q6_K then Q8_0 with
linear gain split), stopping at the budget. Output is a `--protect` rules
file, predicted KL (sum of damages left), and picks with reasons.

## Method and limits

Damage is causal on the calibration list: only one class changes at a time.
Allocation assumes damages add and that upgrading removes the measured KL
(head Q6_K split assumes linear gain with bytes). KL uses only the
reference top 256 plus a tail bucket, so rare-token mass is coarsely
grouped. Results are for one small 778M-weight model and weight-only
quantization; activations, KV, and long contexts are not measured.

## Q2 experiment (12-thread CPU container, window 128, score-from 32, top-256)

Calibration: the first 12 documents of calib.txt (`runs/calib12.txt`) taped
from the BF16 model (`runs/calib12.tape`: 12 documents, 1140 positions);
one self score takes 177.691 s (`runs/calib12.self.json`, kl 0, top1 1).

Damage scan (`runs/sens.json`): 9 classes at or above 0.5% of model bytes,
one variant per class at 101 and at 100 with everything else at source type
(dry-run verified: changed-tensor counts equal the class tensor counts),
plus token_embd at Q6_K and Q8_0, scored on the calibration tape.
Bytes are the class bytes from the verify dry run.

| class | tensors | kl 101 | kl 100 | top1 101 | top1 100 | MB 101 | MB 100 |
|---|---|---|---|---|---|---|---|
| token_embd | 1 | 0.02483 | 0.02296 | 0.8956 | 0.9079 | 135.09 | 143.03 |
| ssm_out | 18 | 0.02344 | 0.02123 | 0.9053 | 0.9114 | 20.05 | 21.23 |
| ffn_down | 25 | 0.02153 | 0.02017 | 0.9140 | 0.9184 | 48.74 | 51.61 |
| ffn_up | 25 | 0.02014 | 0.02014 | 0.9167 | 0.9140 | 48.74 | 51.61 |
| attn_output | 7 | 0.01119 | 0.00864 | 0.9404 | 0.9500 | 7.80 | 8.26 |
| attn_qkv | 18 | 0.01113 | 0.01001 | 0.9430 | 0.9474 | 60.16 | 63.70 |
| ffn_gate | 25 | 0.01083 | 0.00819 | 0.9325 | 0.9553 | 48.74 | 51.61 |
| attn_gate | 18 | 0.00659 | 0.00668 | 0.9579 | 0.9579 | 20.05 | 21.23 |
| attn_q | 7 | 0.00233 | 0.00184 | 0.9693 | 0.9754 | 15.60 | 16.52 |

token_embd at Q6_K: kl 0.00089, top1 0.9877, 208.59 MB; at Q8_0:
kl 0.0000771, top1 0.9956, 270.17 MB. Additivity: the three worst classes
(token_embd, ssm_out, ffn_down) sum to kl 0.06979 apart and 0.07183
together (ratio 1.0291), so damages add within ~3% here.

Allocation (`tools/quality/qalloc.py` on `runs/sens.json`): base is every
measured class at 101 (424,628,704 bytes, derived from the STRIX_LEAN size
467,898,848 in `runs/base/PROGRESS` minus recipe class bytes plus 101
class bytes); rungs are 101 -> 100 -> Q8_0 (token_embd through Q6_K),
Q8_0 damage taken as 0; upgrade-aware greedy on marginal damage removed
per byte added; rules pin all 9 classes (upgraded or 101).

Held-out comparison on `runs/eval.tape` (2755 positions). Auto files are
built with the allocator rules on the STRIX_LEAN recipe; hand columns are
the lead's recipes from `runs/base/`.

| target | auto bytes | dev | pred KL | auto kl | auto top1 | auto ppl | hand kl | hand top1 | hand ppl |
|---|---|---|---|---|---|---|---|---|---|
| LEAN 480254432 | 479187424 | -0.22% | 0.0863 | 0.10094 | 0.8334 | 1.162 | 0.1321 | 0.840 | 1.207 |
| STRIX 501670368 | 493539808 | -1.62% | 0.0833 | 0.11021 | 0.8446 | 1.210 | 0.1726 | 0.814 | 1.297 |
| COHERENT 514025952 | 511414752 | -0.51% | 0.0716 | 0.07781 | 0.8584 | 1.143 | 0.1274 | 0.841 | 1.197 |
| ROCmFP4 555706848 | 553751008 | -0.35% | 0.0526 | 0.05588 | 0.8711 | 1.084 | 0.0629 | 0.882 | 1.055 |

Verdicts: at LEAN size the auto file is better (kl 0.1009 vs 0.1321,
-23.6%; ppl 1.162 vs 1.207) at 0.22% smaller size; top1 is 0.007 lower.
At STRIX size the auto file is better on every metric (kl 0.1102 vs
0.1726, top1 0.8446 vs 0.8138) but 1.62% smaller than the target, outside
the 0.5% band: the greedy leftover (8.1 MB) fits no remaining rung, so
this size is not exactly reachable with class-atomic steps. At COHERENT
size the auto file is better (kl 0.0778 vs 0.1274, top1 0.8584 vs 0.8407)
at 0.51% under target, 41 KB outside the band. At ROCmFP4 size the auto
file has lower KL (0.0559 vs 0.0629, -11%) at 0.35% smaller size, but
top1 (0.8711 vs 0.8817) and ppl ratio (1.084 vs 1.055) are slightly worse.
Note the 501 MB point measures worse than the 479 MB point (0.1102 vs
0.1009) despite predicting better (0.0833 vs 0.0863): the extra picks
there do not transfer to held-out data.

Proxy check: Spearman rank correlation between the qscan class proxy at
101 (`runs/scan101.json`, all-101 trace) and the measured kl at 101 is
0.55 over the 9 classes, below the 0.8 bar, so the scan cannot be
replaced by the proxy for a first pass. The misses are ssm_out (proxy
rank 6 of 9, damage rank 2) and attn_qkv (proxy 2, damage 6).

Minutes per step on 12 threads: trace+scan 1.6 (`runs/PROGRESS-scan`);
calib tape 3.0 + self score 3.0 (`runs/PROGRESS-calib`); damage scan
61.6 (`runs/PROGRESS-damage`, 21 variants); held-out job 29.5
(`runs/PROGRESS-heldout`: allocs+builds ~1, four eval scores ~7.3, 7.5,
7.3, 6.7); all-101 rescan ~2.

## Second scan: 29 calibration documents, objectives, exact chooser

The same experiment with the damage scan on all 29 calibration documents
(`runs/sens29.json`, `runs/damage29/`, 42 score files), and three questions
put to the held-out tape (29 documents, 2755 positions). Differences are
paired per document and weighted by positions; z is the difference over its
standard error.

**Noise rule.** With 12 calibration documents, `--min-z 2` refused a step that
was real on held-out text. With 29 documents, `--min-z 1` and `--min-z 2`
choose the same types at all six sizes. With the greedy chooser, switching the
rule off is better on held-out text at the three sizes tried (kl -0.0044,
-0.0040, -0.0027; z -2.8, -2.8, -1.9). With the exact chooser the rule changes
nothing at any size. It is off by default.

**Objective.** `--objective` can minimise divergence (`kl`), the log of the
perplexity ratio (`ppl`), changed top tokens (`top1`), or all three as shares
(`standard`). Against `kl` at the LEAN and ROCmFP4 sizes:

| objective | LEAN size: kl, top1, log ppl (z) | ROCmFP4 size: kl, top1, log ppl (z) |
|---|---|---|
| `ppl` | +0.0391 (9.8), +0.0004 (0.1), -0.0014 (-0.1) | +0.0368 (9.9), -0.0145 (-2.8), +0.0074 (0.8) |
| `top1` | +0.0142 (2.9), +0.0109 (2.2), +0.0070 (0.4) | +0.0297 (7.2), -0.0116 (-2.1), +0.0524 (4.2) |
| `standard` | +0.0019 (0.7), +0.0083 (1.7), -0.0068 (-0.7) | +0.0150 (12.7), -0.0160 (-2.9), +0.0046 (0.6) |

`kl` stays the default. `ppl` and `top1` do not deliver their own measure on
held-out text, and both cost divergence. The reasons are in the scan: label
perplexity is not a damage (ssm_out measures -0.012 at both types: a quantized
tensor can lower perplexity by chance, and the chooser then refuses to improve
it), and changed top tokens do not add up (quantized alone at the faster 4-bit
type, the nine classes change 3 to 9 % of top tokens each, 53 % in sum, while
the whole FAST file changes 21 %).

**Chooser.** The greedy chooser takes the best step per byte each time. With 9
classes there are 26,244 combinations of one type per class, so the best one
under the same additive model can simply be found (`--solver exact`, well under
a second). It predicts less damage than greedy at three of the six sizes, and
held-out text agrees:

| target bytes | hand recipe: kl / ppl ratio / top1 | greedy: kl / ppl ratio / top1 / bytes | exact: kl / ppl ratio / top1 / bytes | exact minus greedy: kl, top1, log ppl (z) |
|---|---|---|---|---|
| 450000000 | none | 0.1331 / 1.1900 / 0.8102 / 443797984 | 0.1212 / 1.1983 / 0.8174 / 448926176 | -0.0120 (-3.7), +0.0073 (1.1), +0.0069 (0.7) |
| 480254432 (LEAN) | 0.1321 / 1.2069 / 0.8399 | 0.1043 / 1.1802 / 0.8254 / 477352416 | 0.1009 / 1.1620 / 0.8334 / 479187424 | -0.0033 (-1.5), +0.0080 (1.7), -0.0155 (-2.0) |
| 501670368 (STRIX) | 0.1726 / 1.2974 / 0.8138 | 0.1008 / 1.1705 / 0.8301 / 497406432 | 0.0886 / 1.1359 / 0.8465 / 501223904 | -0.0122 (-4.0), +0.0163 (3.0), -0.0300 (-3.5) |
| 514025952 (COHERENT) | 0.1274 / 1.1965 / 0.8407 | 0.0804 / 1.1110 / 0.8512 / 511414752 | same choice | none |
| 535000000 | none | 0.0711 / 1.0948 / 0.8581 / 531468768 | same choice | none |
| 555706848 (ROCmFP4) | 0.0629 / 1.0553 / 0.8817 | 0.0559 / 1.0839 / 0.8711 / 553751008 | same choice | none |

Exact against the hand recipes of the same size: LEAN kl -0.0311 (z -7.9), top1
-0.0065 (z -1.2), log ppl -0.0379 (z -4.7); STRIX kl -0.0840 (z -9.3), top1
+0.0327 (z 3.9), log ppl -0.1329 (z -7.6); COHERENT kl -0.0471 (z -9.0), top1
+0.0105 (z 1.6), log ppl -0.0742 (z -5.6); ROCmFP4 kl -0.0070 (z -4.2), top1
-0.0105 (z -1.6), log ppl +0.0268 (z 2.6). The exact chooser is the default;
above two million combinations it falls back to greedy and says so in its
output.

**Open.** At the ROCmFP4 size the automatic file still has a worse perplexity
ratio than the hand recipe (1.084 against 1.055). The hand recipe keeps every
class at the better 4-bit type and spends nothing on 8-bit classes; the model
of additive divergence prefers 8-bit feed-forward classes there. One 0.8B model
and one held-out set are behind all of this; the next step is the same scan on
a model of a second family.
