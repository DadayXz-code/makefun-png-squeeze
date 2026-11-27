# makefun-png-squeeze

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/DadayXz-code/makefun-png-squeeze/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/DadayXz-code/makefun-png-squeeze/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

A lossless PNG compressor that squeezes 1280x720 screenshots into the
smallest exact PNG it can, written in Node's standard library only.

How it works:

- Decodes the screenshot to RGBA, then picks the smallest exact colour form:
  a palette (at most 256 colours, tried in count, luminance and
  nearest-neighbour orderings), grey / grey+alpha, RGB / RGBA, with a tRNS
  key when the image has a single transparent value.
- Picks each row's PNG filter by a Viterbi search over filter sequences
  (None/Sub/Up, two-row steps, zlib level-4 cost against the previous
  32 KiB of the path's own filtered bytes), and also tries the per-row
  greedy choice, keeping whichever compresses smaller by zlib level 9.
  The search over sequences beats the greedy choice by a wide margin on
  alpha images, where one row's filter shapes the next rows'
  compressibility. Forms are screened first by the minimum-sum /
  fewest-pairs heuristics weighed by zlib level 1.
- Compresses the filtered scanlines with an optimal-parsing DEFLATE encoder
  written for this entry: hash-chain LZ77, a shortest-path parse with
  iterated Huffman costs, length-limited Huffman codes (repaired to an
  exact Kraft sum of 1, with a complete-code fallback), one dynamic block.
  It keeps zlib level 9 whenever that is smaller, and it verifies its own
  block round-trips before emitting it.

Practice set (kit scorer): 702,805 / 1,000,000, all 8 instances exact
(house baseline fixed-paeth: 420,399).

Run it as `node main.ts` with `MAKEFUN_INPUT_DIR` holding the instances and
`MAKEFUN_OUTPUT_DIR` receiving one `image.png` per instance. It is
deterministic: fixed iteration counts, no clock, no randomness, and it only
writes inside the output directory.
