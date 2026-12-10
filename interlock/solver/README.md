# Solver

Assembly strategies that turn the comparator's `(4, N, N)` pair scores into a board. None of them see the true
positions. `strongest_pair` uses no board size; the others are given `rows x cols`.

| Module | What it does |
| --- | --- |
| `updaters.py` | Grid solvers (stages 2-4 from the team plan) and placement metrics. |
| `strongest_pair.py` | Free growth on an open lattice, highest-scoring join first, with no boundary. |
| `shrink_frame.py` | `strongest_pair` growth, then a frame that closes in to `rows x cols` (evicting and re-placing the pieces on the weakest side each step, possibly displacing weaker pieces), then an optional swap polish. |
| `bounded_growth.py` | Growth that never lets the bounding box exceed `rows x cols`, clearest placement first, then swap polish. |

## Bounded growth: margin vs. score weighting

Each open slot is ranked by

```
priority = (best - second best) + SCORE_WEIGHT * best
```

where `best` / `second best` are the top two candidates' mean scores against the slot's placed neighbors (Paikin &
Tal, CVPR 2015, rank by margin). The margin term says how clear-cut the decision is. The score term says how good
the winning join is. `SCORE_WEIGHT` sets the trade-off: `0` ranks by margin alone, and a very large weight ranks by
best score alone, which is what `strongest_pair` does.

### Setup

- Checkpoint `checkpoints/edge_comparator.pt` (cache prefix `27ba0f5a5d9d`), using cached scores from
  `artifacts/shrink_compare/` (written by `scripts/compare_shrink.py`).
- `flat_even`: the 100 studio images (val 100-199), with 16-169 pieces (14x16, 32x25, 13x36, 7x49, 7x64,
  9x100, 8x121, 10x169).
- `uneven_outline`: the same 100 images as jigsaw cuts with uneven outlines (same piece counts).
- Metrics come from `aligned_metrics`: **solved** = every piece in the right place; **placed right** = mean
  fraction of pieces in the right place.
- Results are deterministic. Re-running gives the same numbers.

### Results: flat_even, 100 puzzles

| `SCORE_WEIGHT` | solved (polish) | placed right (polish) | solved (no polish) | placed right (no polish) |
| --- | --- | --- | --- | --- |
| 0 (margin only) | 73 | 90.1% | 71 | 89.9% |
| 0.1 | 76 | 90.8% | 74 | 90.5% |
| 0.25 | 79 | 92.6% | 77 | 92.4% |
| 0.5 (previous default) | 82 | 94.3% | 80 | 94.0% |
| 0.75 | 84 | 94.1% | 82 | 93.7% |
| **1.0 (default)** | **84** | **94.8%** | 82 | 94.4% |
| 1.5 | 83 | 93.6% | 80 | 93.2% |
| 2.0 | 80 | 93.3% | 78 | 92.9% |
| 10^6 (best score only) | 71 | 90.6% | 68 | 89.3% |
| *shrink_frame, for reference* | 74 | 91.3% | 71 | 89.9% |

How the weights did on the images used for tuning vs. the rest (solved, with polish):

| | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | shrink_frame |
| --- | --- | --- | --- | --- | --- | --- |
| images 1-40 (tuning set) | 34 | **35** | **35** | **35** | 33 | 31 |
| images 41-100 (held out) | 45 | 47 | 49 | 49 | **50** | 43 |

By puzzle size (solved / placed right, with polish):

| pieces | n | shrink_frame | 0.25 | 0.5 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 14 | 14 / 100% | 13 / 98.2% | 13 / 98.2% | 14 / 100% | 14 / 100% |
| 25 | 32 | 32 / 100% | 31 / 98.5% | 31 / 98.8% | 31 / 98.8% | 30 / 96.9% |
| 36 | 13 | 11 / 98.5% | 11 / 98.5% | 11 / 98.5% | 11 / 95.1% | 11 / 95.1% |
| 49 | 7 | 7 / 100% | 7 / 100% | 7 / 100% | 7 / 100% | 7 / 100% |
| 64 | 7 | 5 / 86.4% | 5 / 85.0% | 5 / 90.6% | 5 / 90.0% | 5 / 91.5% |
| 100 | 9 | 4 / 81.8% | 4 / 85.7% | 6 / 89.0% | 6 / 90.1% | 7 / 91.2% |
| 121 | 8 | 0 / 69.8% | 3 / 77.5% | 3 / 84.6% | 4 / 89.0% | 5 / 89.4% |
| 169 | 10 | 1 / 65.0% | 5 / 76.5% | 6 / 79.8% | 6 / 82.8% | 4 / 75.0% |

### Results: uneven_outline, 100 puzzles

| `SCORE_WEIGHT` | solved (polish) | placed right (polish) | solved (no polish) | placed right (no polish) |
| --- | --- | --- | --- | --- |
| 0 (margin only) | **91** | 95.7% | 87 | 95.6% |
| 0.1 | **91** | 95.8% | 87 | 95.6% |
| 0.25 | 90 | **96.0%** | 87 | 95.9% |
| 0.5 (previous default) | 89 | **96.0%** | 87 | 95.8% |
| 0.75 | 88 | 95.3% | 87 | 95.1% |
| **1.0 (default)** | 90 | 95.4% | **90** | 95.4% |
| 1.5 | 87 | 94.8% | 87 | 94.8% |
| 2.0 | 84 | 94.3% | 84 | 94.2% |
| 10^6 (best score only) | 71 | 88.1% | 63 | 86.8% |
| *shrink_frame, for reference* | 72 | 88.7% | 64 | 87.8% |

Any weight from 0 to 1.0 solves 88-91. The jigsaw shape filter already removes most wrong candidates, so the margin
alone is nearly enough and the weight matters much less than on flat cuts. Ranking by best score alone does far worse
(71), as on flat cuts.

Before the fix in `shrink_frame` (it now passes floored scores to `strongest_pair`), shrink_frame crashed on 10 of
these 100 puzzles. Raw `-inf` scores for joins that can't fit could leave `strongest_pair` no finite slot.

### Takeaways

- **Using both terms beats using either one alone.** Margin only (0) and best score only (10^6) each solve about 71-73
  of 100. Anything from 0.5 to 1.5 solves 82-84. Neither "is this clear-cut?" nor "is this a strong join?" is
  enough by itself.
- **The best weights fall between 0.5 and 1.0, and the default is now 1.0.** 0.5 was the original default,
  picked on the first 40 images, where it solved 35/40, tied with 0.75 and 1.0. On the 60 held-out images and on
  the full 100, 0.75-1.0 do slightly better (84 vs 82 solved). That is only a 2-puzzle difference, but 1.0 also
  places the most pieces right overall (94.8%) and does better on large puzzles (next point).
- **Larger puzzles want a larger weight.** For 100+ pieces, 1.0-1.5 do better than 0.5 (e.g. 121 pieces: 89% vs
  85% placed right). On 16-25 pieces the weight hardly matters, and shrink_frame already solves them. With more
  pieces there are more lookalike runners-up, so the margin gets noisier and the absolute score is worth more.
- **Bounded growth does better than shrink_frame as puzzles get bigger.** On flat cuts the two tie up to 49 pieces.
  At 100-169 pieces shrink_frame falls to 65-82% placed right, while bounded growth at 0.5-1.0 keeps 80-90%. On
  jigsaw cuts the gap is wider: 90 vs 72 solved.
- **The swap polish adds 0-4 solved puzzles out of 100** for bounded growth (about 2 on flat cuts). It adds more
  for shrink_frame (3 flat, 8 jigsaw). It cleans up after growth but can't make up for poor growth.

### Reproducing

```python
import glob
import numpy as np
from interlock.solver.bounded_growth import solve_bounded
from interlock.solver.shrink_frame import grid_coordinates
from interlock.solver.strongest_pair import aligned_metrics
from interlock.solver.updaters import puzzle_shape

for weight in (0.0, 0.25, 0.5, 1.0, 2.0, 1e6):
    metrics = []
    for path in sorted(glob.glob("artifacts/shrink_compare/27ba0f5a5d9d-flat_even-*.npz")):  # or uneven_outline
        with np.load(path) as cached:
            logits, positions = cached["logits"], cached["positions"]
        grid, _ = solve_bounded(logits, *puzzle_shape(positions), score_weight=weight)
        metrics.append(aligned_metrics(grid_coordinates(grid), positions))
    print(weight, sum(m["perfect"] for m in metrics), np.mean([m["direct"] for m in metrics]))
```

Run `scripts/compare_shrink.py --count 100 --categories flat_even uneven_outline` first to fill the score cache. That needs at
least 200 preprocessed val images.

## Shrink frame: re-placing into occupied cells

Originally an evicted piece could only go into an empty cell inside the frame, so a wrong piece already sitting in
its true cell was never challenged until the swap polish. With `displace=True` (now the default), an evicted piece
may also take an occupied cell when it scores higher there than the occupant. The occupant is then re-placed the
same way. A piece placed during a shrink step can't be displaced again in that step, so the chain always ends.

| | flat_even solved | placed right | uneven_outline solved | placed right |
| --- | --- | --- | --- | --- |
| empty cells only, polish | 73 | 90.9% | 70 | 88.5% |
| **displace, polish (default)** | **74** | **91.3%** | **72** | **88.7%** |
| empty cells only, no polish | 69 | 89.5% | 63 | 87.0% |
| displace, no polish | 71 | 89.9% | 64 | 87.8% |
| *bounded growth (1.0) + polish* | *84* | *94.8%* | *90* | *95.4%* |

It is a small net gain, and the per-puzzle effect is mixed. It helps 9 flat and 13 jigsaw puzzles (e.g. flat image
21: 67% to 92%; jigsaw image 41: 60% to 100%). It hurts 7 flat and 11 jigsaw puzzles (e.g. jigsaw image 24: 68% to
48%; jigsaw image 55: solved to 86%). It also leaves most of the gap to bounded growth. Shrink frame's failures
come mostly from `strongest_pair` growth that went wrong early, which no amount of re-placement during the shrink
undoes.

## Open questions for the next iteration

- **Phase 2 on badly wrong assemblies.** All the numbers above start from the solver's own growth. A controlled test
  would start from assemblies with a known amount of damage (k random swaps, a shifted block, a mirrored region) and
  check how far shrink_frame and the swap polish each recover.
- **Scaling.** The size table above gives a first look (bounded growth holds up better at 100-169 pieces), but
  there are only 7-10 puzzles per size above 49 pieces. Bigger samples and boards past 169 pieces would show whether
  the right weight keeps growing with size. They would also show the swap polish's cost, since it checks every pair
  of cells on each pass.
