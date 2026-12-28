# The NPU's product with 4-bit weights

`result = input x weights` on all 32 cores, in rounds of 512 rows and 1,024 rows
of the weight matrix. The weights stay in our 4-bit levels up to the core, which
turns them into its own number format. A run can also join the two halves of a
gated feed-forward block, `silu(gate) x up`, and write them as the input of the
next run.

| Path | Contents |
|---|---|
| `iron/` | the array: data movement, buffers, locks |
| `kernel/` | the core's code; `decode_codes.h` reads our levels |
| `build.sh OUT [SET]` | builds the image of one step set and its checksum list; no NPU needed |
| `check_rtp.py` | the numbers of a run stand where the engine writes them |

## Step sets

One image holds one step set (one set per process, so one image per set):
`build.sh OUT 1` builds `levels.xclbin` (set 1's name, as before),
`build.sh OUT 2` builds `levels-set2.xclbin`, and so on, each with its own
manifest. The engine picks the image of the set in use and refuses by name
when it is missing.

`CodeToBf16` in `kernel/decode_codes.h` turns a code `c` into the bf16
number `bias + level`; the core then forms `scale * (bias + level) -
bias * scale`, exact in fp32. Every `bias + level` lies in [128, 256),
where bf16 numbers stand one apart with a 7-bit mantissa, so every level
is exact. For set 2 at bias 192 the extremes would be 172 and 212,
mantissas 44 and 84 of the 128 that fit; the biases below keep the same
range. In the formulas, `low` is the bf16 pattern's low byte
(`bias + level - 128`), `bump(a, b)` is `max(min(c, b) - a, 0)`, and the
count is the add, sub, min and maxdiff operations on the code vector; the
broadcasts, the interleave and the cast that assemble the bf16 are the
same for every set.

| Set | Bias | `low` from code `c` | Ops |
|---|---|---|---|
| 1 | 138 | `2c - bump(3, 11)`, codes 0..14 | 4 |
| 2 | 148 | `2c + 2 min(c, 2) + bump(3, 4) + bump(11, 12) + 2 max(c - 13, 0)`, codes 0..15 | 13 |
| 3 | 136 | `c + min(c, 1) + max(c - 13, 0)`, codes 0..14 | 4 |
| 4 | 140 | `2c + 2 min(c, 1) - bump(3, 11) + 2 max(c - 13, 0)`, codes 0..14 | 10 |

Code to level, in code order:

- Set 1: 0:-10 1:-8 2:-6 3:-4 4:-3 5:-2 6:-1 7:0 8:1 9:2 10:3 11:4
  12:6 13:8 14:10
- Set 2: 0:-20 1:-16 2:-12 3:-10 4:-7 5:-5 6:-3 7:-1 8:1 9:3 10:5
  11:7 12:10 13:12 14:16 15:20
- Set 3: 0:-8 1:-6 2:-5 3:-4 4:-3 5:-2 6:-1 7:0 8:1 9:2 10:3 11:4
  12:5 13:6 14:8
- Set 4: 0:-12 1:-8 2:-6 3:-4 4:-3 5:-2 6:-1 7:0 8:1 9:2 10:3 11:4
  12:6 13:8 14:12

Set 1's formula is the one the decoder has always had, so its output is
byte-identical; the other sets keep the ascending order, set 2 using all
16 codes. Sets 2 and 4 need more than set 1's four operations plus two:
their level gaps change too often for a shorter lane-wise formula of
adds, mins and maxdiffs. No formula with at most three clamp bumps
exists for set 2 (searched exhaustively), and none for either set
within seven operations (beam search over short circuits). The test in
`tests/npu/level_blocks_test.cpp` checks every code with every scale
byte against the engine's reader.

Adapted from an open NPU kernel by AMD (MIT, see `THIRD_PARTY_NOTICES.md`): one
of its builds, with another decoder. The engine makes the instruction streams
itself (`src/npu/level_stream.cpp`) and packs the weights
(`src/npu/level_blocks.cpp`). `tests/npu/level_run_test.cpp` replays such a
stream on the processor with the core's own decoder, so a stream, a weight order
and a core that do not belong together are found without an NPU.
