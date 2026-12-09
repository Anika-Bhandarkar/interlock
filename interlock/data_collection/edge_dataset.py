"""torch Dataset for the edge embedder: item i is puzzle i as 4N side strips plus who meets whom.

Contrastive training needs all the sides of a puzzle at once (every other side of the same picture is a
negative), so an item is a whole puzzle, unlike PairDataset's labeled pairs.

Augmentations are applied to the image before cutting, so the pieces still fit together exactly:
mirror left-right, mirror top-bottom, RGB channel shuffle. Then a little independent noise per piece, so
pixels on the two sides of a seam are never bit-identical and the model can't just match raw values.

Pieces are square by default (square=True): with jigsaw tabs, the two masks of a true seam are exact
pixel complements, and the model learns to match outlines instead of the picture (it scores 99.9% top-1
with the RGB zeroed). Square pieces leave visual continuity as the only evidence. Shape is still available
to the solver separately, through side_types / can_fit. Pass square=False for the old jigsaw cut.

Square pieces have only FLAT sides, so don't pass a shape candidate_mask to contrastive_loss with them.

Call set_epoch(epoch) before each epoch for new tab shapes (same seed rule as PairDataset).
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from interlock.data_collection.cutting import cut
from interlock.data_collection.dataset import PROCESSED_DIR, PuzzleDataset
from interlock.data_collection.grid import fixed_grid_crop
from interlock.data_collection.pairs import side_types
from interlock.models.edge_embedder import edge_partners, edge_strips


class EdgeDataset(Dataset):
    """Returns strips (4N, 4, B, W) uint8, partners (4N,) int64 (-1 on the border), types (N, 4) int8.

    Edge e = 4 * piece + side, sides in RELATIONS order. Pieces come in a random order, as the solver sees them.
    """

    def __init__(
        self,
        rows: list[dict],
        augment: bool = True,
        noise: float = 2.0,
        processed_dir: Path = PROCESSED_DIR,
        seed: int = 0,
        square: bool = True,
    ):
        self.puzzles = PuzzleDataset(rows, processed_dir, square=square)
        self.augment = augment
        self.noise = noise  # std of per-piece Gaussian noise, in 0-255 units
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.puzzles.seed_offset = epoch * len(self.puzzles)

    def __len__(self) -> int:
        return len(self.puzzles)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        image, rows, cols = fixed_grid_crop(self.puzzles.load_image(index))  # standard format, puzzle_config.py
        if self.augment:
            if rng.random() < 0.5:
                image = image[:, ::-1]
            if rng.random() < 0.5:
                image = image[::-1]
            image = np.ascontiguousarray(image[..., rng.permutation(3)])
        pieces, masks, positions = cut(image, index + self.puzzles.seed_offset, rows, cols, square=self.puzzles.square)

        order = rng.permutation(len(pieces))
        pieces, masks, positions = pieces[order], masks[order], positions[order]
        if self.augment and self.noise > 0:
            noisy = pieces.astype(np.float32) + rng.normal(0, self.noise, pieces.shape).astype(np.float32)
            pieces = np.where(masks[..., None], np.clip(noisy, 0, 255), 0).astype(np.uint8)

        strips = torch.from_numpy(edge_strips(pieces, masks)).flatten(0, 1)
        partners = torch.from_numpy(edge_partners(positions).reshape(-1))
        types = torch.from_numpy(side_types(masks))
        return strips, partners, types