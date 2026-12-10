"""Precomputed piece vectors for the puzzle solver transformer (fixed grid, frozen embedder).

The embedder is frozen, so each puzzle's piece vectors are computed once and cached instead of re-running the
CNN every step. A cache holds M puzzles of the same fixed grid in raster order:
    vectors: (M, N, D) float16, N = rows * cols, D = 8 * embedder dim
Shuffling happens at training time (puzzle_transformer.shuffle_puzzles), so every epoch sees each puzzle in a
new piece order for free.

Every puzzle has the standard fixed format from interlock/puzzle_config.py (grid.fixed_grid_crop: GRID_ROWS x
GRID_COLS pieces of CELL_SIZE px), the same format the embedder is trained on. The embedder is checked against
the config before anything is embedded (edge_embedder.check_standard_format).

cuts_per_image > 1 cuts each image several times with different seeds (new tab shapes) and, with augment,
a random mirror and RGB channel order per cut, so one image gives several puzzles.
Seed rule: cut c of image i uses seed c * len(rows) + i + seed_offset, like PairDataset's epochs.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from interlock.data_collection.cutting import cut
from interlock.data_collection.dataset import PROCESSED_DIR
from interlock.data_collection.grid import fixed_grid_crop
from interlock.models.edge_embedder import EdgeEmbedder, check_standard_format, piece_vectors
from interlock.puzzle_config import GRID_COLS, GRID_ROWS


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random left-right / top-bottom mirror and RGB channel order. Pieces still fit exactly after cutting."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        image = image[::-1]
    return np.ascontiguousarray(image[..., rng.permutation(3)])


@torch.no_grad()
def build_vector_cache(
    manifest_rows: list[dict],
    embedder: EdgeEmbedder,
    cuts_per_image: int = 1,
    square: bool = False,
    augment: bool = False,
    seed_offset: int = 0,
    processed_dir: Path = PROCESSED_DIR,
    log_every: int = 200,
) -> dict:
    """Cut every image cuts_per_image times (standard format) and embed the pieces. Returns a dict for torch.save:
    vectors (M, N, D) float16 in raster order, image_index (M,), seed (M,), and the settings used."""
    check_standard_format(embedder)
    embedder.eval()
    processed_dir = Path(processed_dir)
    vectors, image_index, seeds = [], [], []
    for c in range(cuts_per_image):
        for i, row in enumerate(manifest_rows):
            seed = c * len(manifest_rows) + i + seed_offset
            image = np.array(Image.open(processed_dir / row["path"]).convert("RGB"))
            image, rows, cols = fixed_grid_crop(image)
            if augment:
                image = augment_image(image, np.random.default_rng([seed, 2]))
            pieces, masks, _ = cut(image, seed, rows, cols, square=square)  # raster order
            vectors.append(piece_vectors(embedder, pieces, masks).half().cpu())
            image_index.append(i)
            seeds.append(seed)
            if log_every and len(vectors) % log_every == 0:
                print(f"  embedded {len(vectors)} / {cuts_per_image * len(manifest_rows)} puzzles", flush=True)
    return {
        "vectors": torch.stack(vectors),
        "image_index": torch.tensor(image_index),
        "seed": torch.tensor(seeds),
        "rows": GRID_ROWS,
        "cols": GRID_COLS,
        "square": square,
        "embedder_config": dict(embedder.config),
    }


def load_or_build_cache(path: Path, **kwargs) -> dict:
    """torch.load the cache at path if it exists, else build it with build_vector_cache and save it there."""
    path = Path(path)
    if path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=True)
        print(f"loaded {len(cache['vectors'])} puzzles from {path}", flush=True)
        return cache
    print(f"building {path} ...", flush=True)
    cache = build_vector_cache(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    return cache
