"""Puzzle solver transformer: shapes, masks, labels, beam search, metrics, and a synthetic training smoke test."""

import numpy as np
import pytest
import torch

from interlock.puzzle_config import NUM_PIECES, PIECE_VECTOR_DIM
from interlock.models.puzzle_transformer import (
    BELOW,
    NONE,
    RIGHT,
    PuzzleTransformer,
    SolverConfig,
    neighbor_labels,
    placed_masks,
    puzzle_metrics,
    scheduled_sampling_prob,
    shuffle_puzzles,
    training_loss,
)

ROWS, COLS, DIM = 3, 4, 16


def small_model(**overrides) -> PuzzleTransformer:
    config = SolverConfig(rows=ROWS, cols=COLS, input_dim=DIM, d_model=32, num_heads=4,
                          encoder_layers=2, decoder_layers=2, ff_dim=64, dropout=0.0)
    for key, value in overrides.items():
        setattr(config, key, value)
    torch.manual_seed(0)
    return PuzzleTransformer(config)


def synthetic_batch(batch: int, noise: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Each slot has a fixed random code; a piece vector is its slot's code plus noise. Learnable by design."""
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randn(ROWS * COLS, DIM, generator=torch.Generator().manual_seed(99))
    raster = codes.expand(batch, -1, -1) + noise * torch.randn(batch, ROWS * COLS, DIM, generator=generator)
    return shuffle_puzzles(raster, generator)


def test_shuffle_targets_point_back_to_raster_order():
    raster = torch.arange(ROWS * COLS, dtype=torch.float)[None, :, None].expand(2, -1, DIM)
    shuffled, targets = shuffle_puzzles(raster, torch.Generator().manual_seed(0))
    restored = shuffled.gather(1, targets[..., None].expand(-1, -1, DIM))
    assert torch.equal(restored, raster)


def test_placed_mask_marks_pieces_from_earlier_slots():
    targets = torch.tensor([[2, 0, 1]])
    placed = placed_masks(targets)
    expected = torch.tensor([[[0, 0, 0], [0, 0, 1], [1, 0, 1]]], dtype=torch.bool)
    assert torch.equal(placed, expected)


def test_neighbor_labels_on_a_2x2_grid():
    targets = torch.tensor([[0, 1, 2, 3]])  # identity: piece k in slot k
    labels = neighbor_labels(targets, cols=2)[0]
    assert labels[0, 1] == RIGHT and labels[0, 2] == BELOW and labels[1, 3] == BELOW and labels[2, 3] == RIGHT
    assert labels[1, 2] == NONE and labels[1, 0] == NONE  # wrap-around and reverse are not neighbors
    assert (labels != NONE).sum() == 4


def test_encoder_is_permutation_equivariant():
    model = small_model().eval()
    pieces = torch.randn(1, ROWS * COLS, DIM)
    perm = torch.randperm(ROWS * COLS)
    with torch.no_grad():
        torch.testing.assert_close(model.encode(pieces)[:, perm], model.encode(pieces[:, perm]), atol=1e-5, rtol=0)


def test_forward_train_shapes_with_and_without_scheduled_sampling():
    model = small_model()
    pieces, targets = synthetic_batch(5)
    for p in (0.0, 0.5, 1.0):
        pointer, neighbor = model.forward_train(pieces, targets, p)
        assert pointer.shape == (5, ROWS * COLS, ROWS * COLS)
        assert neighbor.shape == (5, ROWS * COLS, ROWS * COLS, 3)
        # the true piece is never masked, so the loss is finite
        assert torch.isfinite(pointer.gather(2, targets[..., None])).all()
        loss, _ = training_loss(model, pieces, targets, p)
        loss.backward()


@pytest.mark.parametrize("beam_size", [1, 3, 5])
def test_beam_search_returns_a_permutation(beam_size):
    model = small_model().eval()
    pieces, _ = synthetic_batch(4)
    predicted, scores = model.beam_search(pieces, beam_size)
    assert predicted.shape == (4, ROWS * COLS)
    assert torch.isfinite(scores).all()
    for row in predicted:
        assert sorted(row.tolist()) == list(range(ROWS * COLS))


def test_beam_scores_are_at_least_greedy():
    model = small_model().eval()
    pieces, _ = synthetic_batch(6)
    _, greedy = model.beam_search(pieces, 1)
    _, beam = model.beam_search(pieces, 5)
    assert (beam >= greedy - 1e-4).all()


def test_metrics_perfect_and_one_swap():
    targets = torch.arange(ROWS * COLS)[None]
    assert puzzle_metrics(targets, targets, ROWS, COLS) == {"direct": 1.0, "neighbor": 1.0, "perfect": 1.0}
    swapped = targets.clone()
    swapped[0, [0, 1]] = swapped[0, [1, 0]]
    numbers = puzzle_metrics(swapped, targets, ROWS, COLS)
    assert numbers["perfect"] == 0.0 and numbers["direct"] == pytest.approx(1 - 2 / (ROWS * COLS))
    assert numbers["neighbor"] < 1.0


def test_scheduled_sampling_ramp():
    assert scheduled_sampling_prob(0, 100) == 0.0
    assert scheduled_sampling_prob(24, 100) == 0.0
    assert scheduled_sampling_prob(100, 100) == pytest.approx(0.5)
    assert 0 < scheduled_sampling_prob(60, 100) < 0.5


def test_smoke_training_learns_synthetic_puzzles():
    """End to end on synthetic vectors: train briefly with scheduled sampling, then solve with beam search."""
    model = small_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    total = 300
    for step in range(total):
        pieces, targets = synthetic_batch(32, seed=step)
        loss, _ = training_loss(model, pieces, targets, scheduled_sampling_prob(step, total), neighbor_weight=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    pieces, targets = synthetic_batch(64, seed=10_000)
    greedy, _ = model.beam_search(pieces, 1)
    beam, _ = model.beam_search(pieces, 5)
    assert puzzle_metrics(greedy, targets, ROWS, COLS)["direct"] > 0.9
    assert puzzle_metrics(beam, targets, ROWS, COLS)["perfect"] > 0.8


def test_solver_defaults_follow_puzzle_config():
    from interlock.models.edge_embedder import STRIP_SHAPE, EdgeEmbedder
    from interlock.puzzle_config import CELL_SIZE, GRID_COLS, GRID_ROWS, IMAGE_SIZE

    config = SolverConfig()
    assert (config.rows, config.cols, config.num_pieces) == (GRID_ROWS, GRID_COLS, NUM_PIECES)
    assert config.input_dim == PIECE_VECTOR_DIM == 8 * EdgeEmbedder().dim
    assert EdgeEmbedder().config["input_shape"] == STRIP_SHAPE
    assert CELL_SIZE * GRID_ROWS == IMAGE_SIZE


def test_vector_cache_from_a_real_cut(tmp_path):
    """The data path: cut a fixed grid, embed with a (random) frozen EdgeEmbedder, cache, then solve shapes."""
    from PIL import Image

    from interlock.data_collection.piece_vector_dataset import build_vector_cache
    from interlock.models.edge_embedder import EdgeEmbedder

    rng = np.random.default_rng(0)
    for name in ("a.png", "b.png"):
        Image.fromarray(rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)).save(tmp_path / name)
    rows = [{"path": "a.png"}, {"path": "b.png"}]
    torch.manual_seed(0)
    embedder = EdgeEmbedder(width=4)  # standard dim and strip shape from puzzle_config
    cache = build_vector_cache(rows, embedder, cuts_per_image=2, square=True, augment=True,
                               processed_dir=tmp_path, log_every=0)
    assert cache["vectors"].shape == (4, NUM_PIECES, PIECE_VECTOR_DIM)
    assert cache["seed"].tolist() == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="puzzle_config"):  # an embedder that doesn't match the standard format
        build_vector_cache(rows, EdgeEmbedder(width=4, dim=8), processed_dir=tmp_path, log_every=0)

    config = SolverConfig(d_model=32, num_heads=4, encoder_layers=1, decoder_layers=1, ff_dim=64)
    model = PuzzleTransformer(config).eval()
    pieces, targets = shuffle_puzzles(cache["vectors"].float())
    loss, _ = training_loss(model, pieces, targets, 0.3)
    assert torch.isfinite(loss)
    predicted, _ = model.beam_search(pieces, 2)
    assert predicted.shape == (4, NUM_PIECES)


def test_training_resumes_where_it_stopped(tmp_path, monkeypatch):
    """2 epochs in one go give the same weights as: epoch 0, session dies during epoch 1, re-run to finish."""
    from interlock.models import solver_training
    from interlock.models.solver_training import TrainSettings, train

    config = small_model().config
    vectors = synthetic_batch(16, seed=1)[0]
    val_pieces, val_targets = synthetic_batch(4, seed=2)
    settings = TrainSettings(epochs=2, batch_size=8)
    straight, _ = train(config, settings, vectors, val_pieces, val_targets, tmp_path / "a_last.pt", tmp_path / "a.pt")

    real_evaluate, calls = solver_training.evaluate, []

    def evaluate_then_die(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # epoch 1's eval: the session dies before epoch 1 is saved
            raise KeyboardInterrupt
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(solver_training, "evaluate", evaluate_then_die)
    with pytest.raises(KeyboardInterrupt):
        train(config, settings, vectors, val_pieces, val_targets, tmp_path / "b_last.pt", tmp_path / "b.pt")
    assert torch.load(tmp_path / "b_last.pt", weights_only=False)["epoch"] == 0

    monkeypatch.setattr(solver_training, "evaluate", real_evaluate)
    resumed, log = train(config, settings, vectors, val_pieces, val_targets, tmp_path / "b_last.pt", tmp_path / "b.pt")
    assert [entry["epoch"] for entry in log] == [0, 1]
    for a, b in zip(straight.state_dict().values(), resumed.state_dict().values()):
        torch.testing.assert_close(a, b)
