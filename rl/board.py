"""The puzzle board: which piece is in which cell, the moves that change it, and how a board is scored.

Every piece is either in the tray or in exactly one cell. There is no "held piece": the moves go straight between
the two. Invariant, checked by check(): grid[r, c] == pid  <=>  loc[pid] == (r, c).

Moves (each returns (ok, message)):
    place(pid, row, col): put pid in an empty cell. If pid is already on the board it moves, freeing its old cell.
    remove(pid): send pid from the board back to the tray.

Invalid moves are no-ops: placing onto an occupied cell, coordinates off the board, an unknown piece ID, or
removing a piece that's already in the tray changes nothing. The message (starting "no-op:") says why, so the model
knows the move didn't happen, and counts["noops"] / counts["noop_<kind>"] tally them. An occupied cell has to be
emptied with remove first, so no single move changes two pieces.

Scores (empty cells count as wrong):
    direct: share of cells holding the right piece.
    neighbors: share of adjacent cell pairs (right and below) holding true neighbors in the right orientation;
        credits correct regions that ended up shifted.
    perfect: 1.0 iff every cell is right.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

EMPTY = -1


class Board:
    def __init__(self, rows: int, cols: int, true_rc: np.ndarray):
        if true_rc.shape != (rows * cols, 2):
            raise ValueError(f"true_rc must be ({rows * cols}, 2), got {true_rc.shape}")
        self.rows, self.cols = rows, cols
        self.true_rc = np.asarray(true_rc, dtype=int)
        self.grid = np.full((rows, cols), EMPTY, dtype=int)
        self.loc: dict[int, tuple[int, int]] = {}
        self.counts: Counter[str] = Counter()  # moves and no-ops by kind, for metrics

    @property
    def n_pieces(self) -> int:
        return self.rows * self.cols

    # ------------------------------------------------------------------ moves

    def _bad_piece(self, pid) -> str | None:
        if isinstance(pid, bool) or not isinstance(pid, (int, np.integer)):
            return f"piece must be an integer ID, got {pid!r}"
        if not 0 <= pid < self.n_pieces:
            return f"no piece {pid}: IDs are 0 to {self.n_pieces - 1}"
        return None

    def _noop(self, kind: str, msg: str) -> tuple[bool, str]:
        self.counts[f"noop_{kind}"] += 1
        self.counts["noops"] += 1
        return False, f"no-op: {msg}"

    def place(self, pid: int, row: int, col: int) -> tuple[bool, str]:
        if err := self._bad_piece(pid):
            return self._noop("unknown_piece", err)
        for name, v, hi in (("row", row, self.rows), ("col", col, self.cols)):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= v < hi:
                return self._noop("out_of_bounds", f"{name} must be an integer from 0 to {hi - 1}, got {v!r}")
        pid, row, col = int(pid), int(row), int(col)
        occupant = int(self.grid[row, col])
        if occupant == pid:
            self.counts["same_cell"] += 1
            return True, f"piece {pid} is already at ({row}, {col})"
        if occupant != EMPTY:
            return self._noop("occupied", f"cell ({row}, {col}) holds piece {occupant}; remove it first")
        old = self.loc.get(pid)
        if old is not None:
            self.grid[old] = EMPTY
        self.grid[row, col] = pid
        self.loc[pid] = (row, col)
        self.counts["moves" if old is not None else "places"] += 1
        return True, (f"moved piece {pid} from {old} to ({row}, {col})" if old is not None
                      else f"placed piece {pid} at ({row}, {col})")

    def remove(self, pid: int) -> tuple[bool, str]:
        if err := self._bad_piece(pid):
            return self._noop("unknown_piece", err)
        pid = int(pid)
        old = self.loc.pop(pid, None)
        if old is None:
            return self._noop("not_on_board", f"piece {pid} is already in the tray")
        self.grid[old] = EMPTY
        self.counts["removes"] += 1
        return True, f"removed piece {pid} from {old}"

    def check(self) -> None:
        """Assert the grid/loc invariant."""
        on_grid = {int(self.grid[r, c]): (r, c) for r, c in zip(*np.nonzero(self.grid != EMPTY))}
        assert len(on_grid) == int((self.grid != EMPTY).sum()), "a piece is in two cells"
        assert on_grid == self.loc, f"grid and loc disagree: {on_grid} vs {self.loc}"

    # ------------------------------------------------------------------ views

    def tray(self) -> list[int]:
        return [p for p in range(self.n_pieces) if p not in self.loc]

    def render(self) -> str:
        """Text view for the model: a grid of piece IDs ('.' for empty) with row/col headers, plus the tray."""
        w = max(2, len(str(self.n_pieces - 1)))
        head = " " * (w + 1) + " ".join(f"{c:>{w}}" for c in range(self.cols))
        lines = [head]
        for r in range(self.rows):
            cells = " ".join(f"{'.' if v == EMPTY else v:>{w}}" for v in self.grid[r])
            lines.append(f"{r:>{w}} {cells}")
        tray = self.tray()
        lines.append(f"tray ({len(tray)}): " + (" ".join(map(str, tray)) if tray else "empty"))
        return "\n".join(lines)

    # ------------------------------------------------------------------ scores

    def scores(self) -> dict[str, float]:
        truth = np.empty((self.rows, self.cols), dtype=int)
        truth[self.true_rc[:, 0], self.true_rc[:, 1]] = np.arange(self.n_pieces)
        direct = float(np.mean(self.grid == truth))

        filled = self.grid != EMPTY
        rc = np.where(filled[..., None], self.true_rc[np.where(filled, self.grid, 0)], -10**6)  # true (r, c) per cell
        right = filled[:, 1:] & filled[:, :-1] & (rc[:, 1:] - rc[:, :-1] == (0, 1)).all(axis=2)
        below = filled[1:] & filled[:-1] & (rc[1:] - rc[:-1] == (1, 0)).all(axis=2)
        pairs = right.size + below.size
        neighbors = float(right.sum() + below.sum()) / pairs if pairs else float(direct == 1.0)
        return {
            "direct": direct,
            "neighbors": neighbors,
            "perfect": float(direct == 1.0),
            "placed_frac": float(filled.mean()),
        }


def random_baseline(rows: int, cols: int, true_rc: np.ndarray, rng: np.random.Generator,
                    samples: int = 200) -> dict[str, float]:
    """Mean scores of a uniformly random full placement of the same puzzle (Monte Carlo)."""
    n = rows * cols
    totals: Counter[str] = Counter()
    for _ in range(samples):
        b = Board(rows, cols, true_rc)
        b.grid[:] = rng.permutation(n).reshape(rows, cols)
        b.loc = {int(b.grid[r, c]): (r, c) for r in range(rows) for c in range(cols)}
        for k, v in b.scores().items():
            totals[k] += v
    return {k: v / samples for k, v in totals.items()}
