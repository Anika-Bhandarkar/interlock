"""Choose a puzzle's grid for an image.

fixed_grid_crop is the standard for training: every puzzle has the same size and piece count
(interlock/puzzle_config.py). random_grid is the older variable-size option: draw a cell size, then crop the
image to a whole number of cells.

Cell sizes come from CELL_MIN, CELL_MIN + CELL_STEP, ..., CELL_MAX (see cutting.py). That's the size before
cutting.GRID_JITTER: each piece's box is the cell plus PAD, the same square for every piece of a puzzle, and
the jittered piece varies inside it. The grid fills as much of the image as
fits; less than one cell is cropped from each dimension. Called with a seeded rng, the same seed always gives the same
grid and crop, so a new seed every epoch gives new puzzle sizes and a fixed seed gives a reproducible val set.
"""

import numpy as np

from interlock.data_collection.cutting import CELL_MAX, CELL_MIN, CELL_STEP
from interlock.puzzle_config import GRID_COLS, GRID_ROWS, IMAGE_SIZE

CELL_SIZES = np.arange(CELL_MIN, CELL_MAX + 1, CELL_STEP)
MIN_SIDE = 4  # fewest pieces along either side; smaller puzzles are mostly border pieces


def random_grid(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """Draw a cell size and crop image to the largest whole grid of that size.

    Args:
        image: (H, W, 3) image.
        rng: random number generator; picks the cell size and where the crop sits.
    Returns:
        crop: (rows * cell, cols * cell, 3) view into image, ready for cut(crop, seed, rows, cols).
        rows, cols: grid size.
    """
    height, width = image.shape[:2]
    # only cell sizes that fit at least MIN_SIDE pieces along both sides of this image
    cell_sizes = CELL_SIZES[(height // CELL_SIZES >= MIN_SIDE) & (width // CELL_SIZES >= MIN_SIDE)]
    if len(cell_sizes) == 0:
        raise ValueError(f"{width}x{height} image is too small for a {MIN_SIDE}x{MIN_SIDE} grid of "
                         f"{CELL_MIN}px cells")

    cell = int(rng.choice(cell_sizes))
    rows, cols = height // cell, width // cell
    # the leftover (less than one cell) is split between the two sides at random, so no strip is always cut off
    top = int(rng.integers(0, height - rows * cell + 1))
    left = int(rng.integers(0, width - cols * cell + 1))
    return image[top : top + rows * cell, left : left + cols * cell], rows, cols


def fixed_grid_crop(image: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The standard training puzzle (interlock/puzzle_config.py): center IMAGE_SIZE x IMAGE_SIZE crop, cut into
    GRID_ROWS x GRID_COLS cells of CELL_SIZE px. Same return shape as random_grid.

    Processed images are already IMAGE_SIZE square, so for them this returns the whole image. Raises on images
    smaller than IMAGE_SIZE (upscaling would change the pixel scale the embedder was trained on).
    """
    height, width = image.shape[:2]
    if min(height, width) < IMAGE_SIZE:
        raise ValueError(f"{width}x{height} image is smaller than IMAGE_SIZE={IMAGE_SIZE}; re-run scripts/preprocess.py")
    top, left = (height - IMAGE_SIZE) // 2, (width - IMAGE_SIZE) // 2
    return image[top : top + IMAGE_SIZE, left : left + IMAGE_SIZE], GRID_ROWS, GRID_COLS
