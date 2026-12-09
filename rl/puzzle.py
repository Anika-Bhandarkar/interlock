"""Puzzle tasks for the RL environment: one image cut into an n x n jigsaw, pieces shuffled, ready to show a model.

Grid and cell size: the RL evals vary n from 2 to 15 on 400 x 400 processed images, so the cell size follows n:
cell = min(CELL_MAX, side // n), i.e. 100 px up to 4 x 4, 40 px at 10 x 10, 26 px at 15 x 15. Past 13 x 13 that is
below CELL_MIN (30 px), the smallest cell the comparator data uses; cut() itself takes any cell size. Pieces are never
resized, so pixels keep their real scale (the image processor may upscale them for the model, see piece_image).

Coordinates: everything here and in rl/board.py is (row, col), zero-indexed, row 0 at the top. cut() returns
positions as (x, y) = (col, row); make_task converts once, into PuzzleTask.true_rc, and nothing else reads
cut()'s positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from interlock.data_collection.cutting import CELL_MAX, PAD, cut

BACKGROUND = (255, 0, 255)  # saturated magenta outside the piece: rare in photos, so it never reads as picture


@dataclass(frozen=True)
class PuzzleTask:
    """One shuffled puzzle. Piece i is the model-facing ID i; true_rc[i] is where it belongs."""

    task_id: str            # e.g. "sa_1234-n05-s0": image, grid size, seed
    image_id: str
    rows: int
    cols: int
    cell: int               # cell side in px, before PAD
    seed: int
    pieces: np.ndarray      # (N, B, B, 3) uint8, B = cell + 2 * PAD, shuffled
    masks: np.ndarray       # (N, B, B) bool, shuffled the same way
    true_rc: np.ndarray     # (N, 2) int: true (row, col) of each piece

    @property
    def n_pieces(self) -> int:
        return self.rows * self.cols

    def truth_grid(self) -> np.ndarray:
        """(rows, cols): the piece ID that belongs in each cell."""
        grid = np.empty((self.rows, self.cols), dtype=int)
        grid[self.true_rc[:, 0], self.true_rc[:, 1]] = np.arange(self.n_pieces)
        return grid


def cell_for(n: int, side: int) -> int:
    """Cell size for an n x n grid on a side x side image: as large as fits, at most CELL_MAX."""
    cell = min(CELL_MAX, side // n)
    if cell < 8:
        raise ValueError(f"{n} x {n} on a {side}px image gives {cell}px cells; too small to cut")
    return cell


def make_task(image: np.ndarray, n: int, seed: int, image_id: str = "image") -> PuzzleTask:
    """Cut an n x n puzzle from image (H, W, 3) uint8 and shuffle its pieces, all determined by seed.

    The n * cell square crop sits at a seeded random offset, so different seeds see different parts of the image.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"image must be (H, W, 3) uint8, got {image.shape} {image.dtype}")
    height, width = image.shape[:2]
    cell = cell_for(n, min(height, width))
    rng = np.random.default_rng([seed, n, 7])
    top = int(rng.integers(0, height - n * cell + 1))
    left = int(rng.integers(0, width - n * cell + 1))
    crop = np.ascontiguousarray(image[top : top + n * cell, left : left + n * cell])

    pieces, masks, positions = cut(crop, seed, n, n)
    order = rng.permutation(n * n)
    true_rc = positions[order][:, ::-1].copy()  # (x, y) -> (row, col): the one conversion
    return PuzzleTask(
        task_id=f"{image_id}-n{n:02d}-s{seed}", image_id=image_id, rows=n, cols=n, cell=cell, seed=seed,
        pieces=pieces[order], masks=masks[order], true_rc=true_rc,
    )


def piece_image(task: PuzzleTask, i: int) -> Image.Image:
    """Piece i on a magenta background, in its full box (cell + 2 * PAD) so every piece of a puzzle is the same size
    and tabs are visible. The piece's own pixels are unchanged.
    Qwen3.5's processor upscales images under 256 x 256 px, so each costs ~64 image tokens."""
    mask = task.masks[i]
    out = np.empty_like(task.pieces[i])
    out[:] = BACKGROUND
    out[mask] = task.pieces[i][mask]
    return Image.fromarray(out)


def load_split_images(split: str = "val", limit: int | None = None) -> list[tuple[str, np.ndarray]]:
    """(image_id, image) for the processed images of a split, in manifest order."""
    from interlock.data_collection.dataset import PROCESSED_DIR, load_manifest

    rows = load_manifest(split)
    if not rows:
        raise SystemExit(f"no {split} images in {PROCESSED_DIR}/manifest.csv: run scripts/download.py and "
                         "scripts/preprocess.py first")
    out = []
    for row in rows[:limit]:
        path = PROCESSED_DIR / row["path"] if not Path(row["path"]).is_absolute() else Path(row["path"])
        out.append((Path(row["path"]).stem, np.asarray(Image.open(path).convert("RGB"))))
    return out


def assembled_image(task: PuzzleTask, grid: np.ndarray) -> Image.Image:
    """The board as a picture: each placed piece pasted at its cell, gray where empty (for transcripts and debugging)."""
    rows, cols = grid.shape
    box = task.pieces.shape[1]
    canvas = np.empty((rows * task.cell + 2 * PAD, cols * task.cell + 2 * PAD, 3), dtype=np.uint8)
    canvas[:] = BACKGROUND
    for r, c in zip(*np.nonzero(grid >= 0)):
        pid = grid[r, c]
        region = canvas[r * task.cell : r * task.cell + box, c * task.cell : c * task.cell + box]
        region[task.masks[pid]] = task.pieces[pid][task.masks[pid]]
    return Image.fromarray(canvas[PAD:-PAD, PAD:-PAD])
