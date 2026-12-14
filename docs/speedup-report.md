# IITM GPU speed-up: what this fork changed, and what upstream does not have yet

Fork: https://github.com/bigflyy/IITM, branch `speedup`
(https://github.com/bigflyy/IITM/tree/speedup), on top of upstream a94cfac. Written 2026-12-13
against upstream `main` 0e160e8 (KirillSalnikov/IITM). Upstream e4080a2 already carries the GPU chart from this
branch in a reworked form (its `experiments/radial_order/README.md` links the branch). This file lists what is
measured and which commits upstream does not have yet, so they can be ported where useful. Every number below
comes from a test script or a run log of this fork; "model" marks arithmetic that was not measured.

## Result

The lossless hexagonal column at ka = 200 (plan `experiments/radial_order/ka200.json`: 8 blocks, 1200 radial
layers, orders 300 / 340 / 368, nr 1200, nt 1920), on the RTX 3090 Ti:

| | Old path | GPU chart (this fork) | Gain |
|---|---|---|---|
| Layer at L = 340 / 368, full sector | 20.1 / 31.2 s | 1.69 / 2.82 s | 11-12x |
| One full block end to end, through the driver | about 7.9 h (old CUDA worker) | 46.8 min (`--packet 1200 --chart-save 128`), 47.4 min (`--packet 128`) | about 10x |
| One mirror-split block (s3p1) end to end, through the driver | about 11.4 h (CPU worker, 8 threads) | 15.0 min (`--packet 1200 --chart-save 128`: 0.50 / 0.64 / 0.94 s per layer at orders 300 / 340 / 368, FP64 finish 65 s) | about 45x |
| Whole job (4 full + 4 split blocks, orientation average not included) | about 46 h (GPU and CPU workers together) | about 4.1 h (4 x 46.8 + 4 x 15.0 min) | about 11x |

The split block ran 2026-12-14 as a queued job, not a timed one: other work used about 3.9 processor cores beside it.

Accuracy, relative Frobenius norm against the FP64 CPU march (RTX 4070, ka = 200, L = 200, sector 1):

| | Error |
|---|---|
| Old CUDA path, first 120 layers | 2.8e-5 |
| GPU chart with the FP32 chart-to-T conversion (what upstream has), first 120 layers | 9.2e-5 |
| GPU chart with the FP64 finish (0d9c83d), first 120 layers | 1.42e-5 |
| GPU chart with the FP64 finish, whole 600-layer block | 9.6e-6 |

The radial discretization at 1200 layers is a much larger error than any of these: about 5e-3 of a block,
estimated from a CPU Richardson study at ka = 20 (HANDOFF section C2), not measured at ka = 200. It is the same
for the old and the new path.

## How it works (short)

The old GPU path solves a complex K x K system (K = 1.5 N) at every layer, about 56 N^3 flops. The CPU path
already marched a real standing-wave chart (about 3.8 N^3 flops per layer) but renormalized through T with a
complex FP64 solve. The fork moves the real march to the card in FP32 and keeps it well conditioned by
re-orthonormalizing the chart on the card (scaled Gram matrix, Cholesky, triangular solve) every 4 layers,
instead of going through T. T is formed only at checkpoints. Documentation: `docs/solver-options.md`
(`IITM_CUDA_CHART` and related variables) and the commit messages below.

## Commits upstream already has (in e4080a2, reworked)

- ba4f8fb (https://github.com/bigflyy/IITM/commit/ba4f8fb): the FP32 real chart on the GPU.
- 898e7de: the ka = 200 driver runs all blocks in the chart (`--cuda-chart`).
- 823a8b3: the chart carried across stage changes, recovery from a lost chart.
- 0e81209: padded shared-memory tiles in `chart_assemble` (11% of a layer at L = 200 on the RTX 4070).
- b342b55: promotion with deeply evanescent added modes (`adopt`). Without it the Gram matrix is not positive
  definite at the 300 -> 340 stage change at ka = 200.

## Commits upstream does not have yet

1. **0d9c83d: FP64 finish of a block** (https://github.com/bigflyy/IITM/commit/0d9c83d). The whole extra error
   of the chart on a full sector came from the complex FP32 LU of the chart-to-T conversion: 9.2e-5 against
   1.4e-5 with an FP64 solve of the same FP32 chart. `IITM_CHART_FINISH=final` (default) solves the finished T
   at the last radial layer with Zgetrf/Zgetrs on the card, right-hand sides in 512 MB chunks so the memory
   peak does not rise. Inner checkpoints keep the FP32 solve. Cost on the 3090 Ti: 232.6 s at n = 22694, about
   3.5 min more than the FP32 solve, once per block. **The most useful one to port:** upstream blocks carry
   the 9.2e-5.
2. **0ae95b0: chart-only saves** (https://github.com/bigflyy/IITM/commit/0ae95b0). About 27% of a block was
   per-process overhead with 128-layer packets (start, reading the T file, the T conversion and an 8 GB T
   checkpoint per packet). `IITM_CHART_SAVE_EVERY=k` (driver `--chart-save k`) writes only the chart files
   every k layers, so `--packet 1200` runs a stage in one process and keeps restart points. Measured on the
   3090 Ti: 46.6 min of solver processes in 3 processes against 47.1 min in 10, order 340 at 1.86 s per layer
   instead of 2.05. The saving is about the FP64 finish's cost, so the two together keep the block time while
   moving to FP64 accuracy. Also: in chart mode the checkpoint interval counts from the process's first layer,
   so a packet starting at a stage boundary no longer writes an extra mid-packet checkpoint.
3. **4f17c38: frozen polar node counts** (`IITM_POLAR_FROZEN=1`, optional, format IITMHEX4)
   (https://github.com/bigflyy/IITM/commit/4f17c38). Keeps each polar panel's node count constant inside a
   radial panel so the midpoint grid keeps its h^2 error expansion (needed for radial Richardson
   extrapolation). Without the variable the blocks are bit-for-bit unchanged. Only matters if Richardson is used.
4. **2b76463: CPU long-stretch re-orthonormalization** (`IITM_ORTHO_EVERY`, default 32)
   (https://github.com/bigflyy/IITM/commit/2b76463). Without a checkpoint for 128 of 192 layers (ka = 29.77,
   L = 85) the CPU real march drifted 2.7e-2 from the FP64 layers; with it, 1.7e-12. The shipped checkpoint
   intervals (8-32) never reach it, so it matters only for long CPU stretches.
5. Tests: dd043f7 (chart against FP64 layers and the CPU guard, in `tests/check.py`), and in 0ae95b0 a
   crash-and-resume case for sectors 1 and 0 in `make check-cuda`.

Port order suggested: 0d9c83d, then 0ae95b0 (the two together keep the block time), then the tests. Upstream
restructured the chart code (`src/chart_host.hpp`), so these are ports, not cherry-picks.

## Open

- Ideas not done, with expected gains and what would confirm them: `docs/IDEAS.md` (most promising: the FP64
  finish off the card while the next block starts, about 6-8% of the job; a finer order schedule, about 13%
  (model); a factored material operator, 1.6-1.9x (model), several days and an FP32 accuracy risk).
