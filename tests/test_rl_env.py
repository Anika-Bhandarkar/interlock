"""Tests for the RL puzzle environment: tasks (rl/puzzle.py), the board (rl/board.py) and the tools (rl/env.py)."""

import asyncio

import numpy as np
import pytest

from rl.board import EMPTY, Board, random_baseline
from rl.puzzle import cell_for, make_task, piece_image

SIDE = 400


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    rng = np.random.default_rng(0)
    img = np.stack([xx * 255 // SIDE, yy * 255 // SIDE, (xx + yy) * 255 // (2 * SIDE)], axis=-1)
    return (img + rng.integers(0, 30, img.shape)).clip(0, 255).astype(np.uint8)


def solved(task) -> Board:
    b = Board(task.rows, task.cols, task.true_rc)
    for pid, (r, c) in enumerate(task.true_rc):
        ok, _ = b.place(pid, int(r), int(c))
        assert ok
    return b


# ---------------------------------------------------------------- tasks


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 13, 14, 15])
def test_make_task_sizes(image, n):
    task = make_task(image, n, seed=1)
    assert task.n_pieces == n * n
    assert task.cell == min(100, SIDE // n)
    assert sorted(map(tuple, task.true_rc.tolist())) == [(r, c) for r in range(n) for c in range(n)]
    assert piece_image(task, 0).size == (task.pieces.shape[2], task.pieces.shape[1])


def test_true_rc_reassembles_the_crop(image):
    """Placing every piece at true_rc rebuilds the cropped picture exactly: the (x, y) -> (row, col) conversion."""
    from rl.puzzle import BACKGROUND, assembled_image

    task = make_task(image, 4, seed=3)
    board = solved(task)
    assert board.scores() == {"direct": 1.0, "neighbors": 1.0, "perfect": 1.0, "placed_frac": 1.0}
    picture = np.asarray(assembled_image(task, board.grid))
    assert picture.shape == (4 * task.cell, 4 * task.cell, 3)
    assert not (picture == BACKGROUND).all(axis=2).any(), "a solved board leaves no gaps"
    # the crop is somewhere in the image: find it from the top-left pixel block
    hits = [(t, l) for t in range(SIDE - 4 * task.cell + 1) for l in range(SIDE - 4 * task.cell + 1)
            if np.array_equal(image[t:t + 4, l:l + 4], picture[:4, :4])]
    assert any(np.array_equal(image[t:t + 4 * task.cell, l:l + 4 * task.cell], picture) for t, l in hits)


def test_pieces_are_shuffled_and_seeded(image):
    a, b, c = make_task(image, 5, seed=0), make_task(image, 5, seed=0), make_task(image, 5, seed=1)
    assert np.array_equal(a.true_rc, b.true_rc) and np.array_equal(a.pieces, b.pieces)
    assert not np.array_equal(a.true_rc, c.true_rc)
    assert not np.array_equal(a.true_rc, np.argwhere(np.ones((5, 5))))  # not in grid order


def test_cell_for_rejects_tiny_cells():
    assert cell_for(15, 400) == 26
    with pytest.raises(ValueError):
        cell_for(60, 400)


# ---------------------------------------------------------------- board


def test_place_move_remove_keep_invariant(image):
    task = make_task(image, 3, seed=0)
    b = Board(3, 3, task.true_rc)
    assert b.place(4, 0, 0)[0]
    assert b.place(4, 2, 2)[0] and b.grid[0, 0] == EMPTY and b.loc[4] == (2, 2)  # move frees the old cell
    assert b.place(4, 2, 2) == (True, "piece 4 is already at (2, 2)")
    b.check()
    assert b.remove(4)[0] and 4 in b.tray() and b.grid[2, 2] == EMPTY
    b.check()
    assert b.counts["places"] == 1 and b.counts["moves"] == 1 and b.counts["removes"] == 1


@pytest.mark.parametrize("call, kind", [
    (lambda b: b.place(9, 0, 0), "unknown_piece"),
    (lambda b: b.place(-1, 0, 0), "unknown_piece"),
    (lambda b: b.place(0, 3, 0), "out_of_bounds"),
    (lambda b: b.place(0, 0, -1), "out_of_bounds"),
    (lambda b: b.place(0, True, 0), "out_of_bounds"),
    (lambda b: b.place(2, 1, 1), "occupied"),
    (lambda b: b.remove(5), "not_on_board"),
])
def test_invalid_moves_are_noops(image, call, kind):
    b = Board(3, 3, make_task(image, 3, seed=0).true_rc)
    b.place(1, 1, 1)
    before = b.grid.copy()
    ok, msg = call(b)
    assert not ok and msg.startswith("no-op:")
    assert b.counts[f"noop_{kind}"] == 1 and b.counts["noops"] == 1
    assert np.array_equal(b.grid, before)
    b.check()


def test_partial_and_shifted_scores(image):
    task = make_task(image, 4, seed=2)
    empty = Board(4, 4, task.true_rc).scores()
    assert empty == {"direct": 0.0, "neighbors": 0.0, "perfect": 0.0, "placed_frac": 0.0}

    # the top-left 2 x 2 block, placed correctly: 4/16 cells, 4 of the 24 adjacent pairs
    truth = task.truth_grid()
    b = Board(4, 4, task.true_rc)
    for r in range(2):
        for c in range(2):
            b.place(int(truth[r, c]), r, c)
    s = b.scores()
    assert s["direct"] == 4 / 16 and s["neighbors"] == 4 / 24 and s["placed_frac"] == 4 / 16

    # the same block shifted one cell right: no cell is right, but its neighbor pairs still are
    shifted = Board(4, 4, task.true_rc)
    for r in range(2):
        for c in range(2):
            shifted.place(int(truth[r, c]), r, c + 1)
    s = shifted.scores()
    assert s["direct"] == 0.0 and s["neighbors"] == 4 / 24


def test_render_shows_ids_and_tray(image):
    b = Board(2, 2, make_task(image, 2, seed=0).true_rc)
    b.place(3, 1, 0)
    text = b.render()
    assert "tray (3): 0 1 2" in text
    assert text.splitlines()[2].split() == ["1", "3", "."]


def test_random_baseline_matches_expectation(image):
    task = make_task(image, 5, seed=0)
    rnd = random_baseline(5, 5, task.true_rc, np.random.default_rng(0), samples=2000)
    assert abs(rnd["direct"] - 1 / 25) < 0.01  # a random permutation fixes 1 piece on average


# ---------------------------------------------------------------- tools


def test_tools_drive_the_board(image):
    from rl.env import PuzzleTools

    task = make_task(image, 2, seed=0)
    tools = PuzzleTools(task)
    truth = task.truth_grid()

    async def go():
        from tinker_cookbook.tool_use.types import ToolInput

        results = []
        for r in range(2):
            for c in range(2):
                results.append(await tools.place.run(ToolInput(arguments={"piece": int(truth[r, c]), "row": r, "col": c})))
        results.append(await tools.place.run(ToolInput(arguments={"piece": 0, "row": 9, "col": 0})))
        results.append(await tools.finish.run(ToolInput(arguments={})))
        return results

    results = asyncio.run(go())
    assert all(res.messages[0]["content"].startswith("placed") for res in results[:4])
    assert results[4].messages[0]["content"].startswith("no-op: row must be")
    assert results[5].should_stop and tools.finished
    assert tools.board.scores()["perfect"] == 1.0


def test_malformed_arguments_are_noops(image):
    """Arguments that fail validation (not integers, missing) are rejected by the tool layer; the board is untouched."""
    from tinker_cookbook.tool_use.types import ToolInput

    from rl.env import PuzzleTools

    tools = PuzzleTools(make_task(image, 2, seed=0))

    async def go():
        return [await tools.place.run(ToolInput(arguments=a)) for a in
                ({"piece": "abc", "row": 0, "col": 0}, {"piece": 0, "row": 0}, {"piece": 1.5, "row": 0, "col": 0})]

    results = asyncio.run(go())
    assert all(not r.should_stop for r in results)
    assert (tools.board.grid == EMPTY).all() and not tools.board.loc


# ---------------------------------------------------------------- sizes and hidden information


@pytest.fixture(scope="module")
def wide_image() -> np.ndarray:
    yy, xx = np.mgrid[0:400, 0:520]
    return np.stack([xx % 251, yy % 241, (xx * yy) % 239], axis=-1).astype(np.uint8)


@pytest.mark.parametrize("n", range(2, 16))
def test_every_size_fits_together(wide_image, n):
    """On a non-square image: shapes follow the cell size, the solved board reassembles with no gaps, bounds follow n."""
    from rl.puzzle import BACKGROUND, PAD, assembled_image

    task = make_task(wide_image, n, seed=n)
    box = task.cell + 2 * PAD
    assert task.cell == min(100, 400 // n)
    assert task.pieces.shape == (n * n, box, box, 3) and task.masks.shape == (n * n, box, box)
    board = solved(task)
    assert board.scores()["perfect"] == 1.0
    picture = np.asarray(assembled_image(task, board.grid))
    assert picture.shape == (n * task.cell, n * task.cell, 3)
    assert not (picture == BACKGROUND).all(axis=2).any()
    assert board.remove(0)[0] and board.place(0, n - 1, n - 1)[1].startswith("no-op")  # occupied
    assert board.place(0, n, 0)[1].startswith("no-op") and board.place(0, 0, n)[1].startswith("no-op")
    assert len(board.render().splitlines()) == n + 2  # header, n rows, tray


def test_piece_ids_carry_no_position(image):
    """Across many puzzles, a piece's ID says nothing about where it belongs."""
    n, trials = 4, 400
    counts = np.zeros((n * n, n * n))  # counts[id, true cell index]
    for seed in range(trials):
        rc = make_task(image, n, seed=seed).true_rc
        counts[np.arange(n * n), rc[:, 0] * n + rc[:, 1]] += 1
    expected = trials / (n * n)
    assert np.abs(counts - expected).max() < 5 * np.sqrt(expected)  # uniform up to noise


@pytest.mark.parametrize("n", [3, 5, 15])
def test_piece_images_show_only_the_piece(image, n):
    from rl.puzzle import BACKGROUND

    task = make_task(image, n, seed=0)
    sizes = set()
    for i in range(task.n_pieces):
        im = piece_image(task, i)
        arr = np.asarray(im)
        mask = task.masks[i]
        assert (arr[mask] == task.pieces[i][mask]).all()  # the piece's own pixels, unchanged
        assert (arr[~mask] == BACKGROUND).all()  # nothing outside the piece: no neighbors, no image beyond the crop
        assert im.info == {}
        sizes.add(im.size)
    assert len(sizes) == 1  # every piece the same size


class _StubRenderer:
    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        return [{"role": "system", "content": system_prompt + "\n" + str(tools)}]


def test_prompt_hides_answer_and_source(image):
    from rl.env import PuzzleTools, initial_messages

    task = make_task(image, 4, seed=987654, image_id="sa_SECRET")
    tools = PuzzleTools(task)
    msgs = initial_messages(task, _StubRenderer(), [t.to_spec() for t in tools.all()])
    text = " ".join(m["content"] if isinstance(m["content"], str) else
                    " ".join(p["text"] for p in m["content"] if p["type"] == "text") for m in msgs)
    assert "SECRET" not in text and "987654" not in text and task.task_id not in text
    assert "4 x 4" in text  # the grid size is shown on purpose
    images = [p for p in msgs[-1]["content"] if p["type"] == "image"]
    assert len(images) == 16


def test_tool_results_never_say_whether_a_move_is_right(image):
    task = make_task(image, 3, seed=0)
    truth = task.truth_grid()
    right, wrong = Board(3, 3, task.true_rc), Board(3, 3, task.true_rc)
    _, msg_right = right.place(int(truth[0, 0]), 0, 0)
    _, msg_wrong = wrong.place(int(truth[2, 2]), 0, 0)
    assert msg_right.replace(str(truth[0, 0]), "#") == msg_wrong.replace(str(truth[2, 2]), "#")
    grid_lines = lambda b, pid: [line.replace(str(pid), "#") for line in b.render().splitlines()[:-1]]  # noqa: E731
    assert grid_lines(right, truth[0, 0]) == grid_lines(wrong, truth[2, 2])  # same view; only the ID differs
