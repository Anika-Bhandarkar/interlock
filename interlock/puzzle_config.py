"""The one fixed puzzle format shared by preprocessing, the edge embedder and the solver transformer.

Training uses fixed-size puzzles with a fixed number of pieces. Every module that needs one of these numbers
imports it from here, so changing the format is a one-file edit (then re-run preprocessing if IMAGE_SIZE
changed, retrain the embedder, and delete the piece vector cache).

    IMAGE_SIZE        side of every processed image, in px (scripts/preprocess.py --size default)
    GRID_ROWS/COLS    pieces down / across every puzzle (cutting.ROWS / COLS defaults)
    CELL_SIZE         IMAGE_SIZE / grid: side of one piece's cell, in px
    NUM_PIECES        GRID_ROWS * GRID_COLS: pieces per puzzle = decoder steps
    STRIP_INSIDE      columns inside the cell that an embedder side strip keeps
    EMBED_DIM         size of each of the embedder's two unit vectors per side
    PIECE_VECTOR_DIM  4 sides * 2 vectors * EMBED_DIM: one piece token for the transformer

Not here, because it belongs to the cutter: cutting.PAD (margin around each cell in a piece's box). The embedder
strip shape is derived from both: edge_embedder.STRIP_SHAPE = (CELL_SIZE + 2 * PAD, STRIP_INSIDE + PAD).
This module imports nothing, so any module can import it without import cycles.
"""

IMAGE_SIZE = 400
GRID_ROWS = 10
GRID_COLS = 10

CELL_SIZE = IMAGE_SIZE // GRID_ROWS
NUM_PIECES = GRID_ROWS * GRID_COLS

STRIP_INSIDE = 24
EMBED_DIM = 64
PIECE_VECTOR_DIM = 4 * 2 * EMBED_DIM

if IMAGE_SIZE % GRID_ROWS or IMAGE_SIZE % GRID_COLS or IMAGE_SIZE // GRID_COLS != CELL_SIZE:
    raise ValueError(f"IMAGE_SIZE={IMAGE_SIZE} must split into {GRID_ROWS}x{GRID_COLS} equal square cells")
if not 1 <= STRIP_INSIDE <= CELL_SIZE:
    raise ValueError(f"STRIP_INSIDE={STRIP_INSIDE} must be between 1 and CELL_SIZE={CELL_SIZE}")
