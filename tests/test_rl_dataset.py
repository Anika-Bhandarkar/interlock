"""RL dataset: size mix, schedule, group builders (no Tinker calls)."""
import asyncio
import pickle
from collections import Counter

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("tinker_cookbook")

from rl import dataset as ds  # noqa: E402
from rl.env import EnvSettings  # noqa: E402


def test_normalize_mix_uniform_and_weighted():
    assert ds.normalize_mix([3, 4], None) == ((3, 4), (0.5, 0.5))
    sizes, w = ds.normalize_mix([3, 4, 5], [1, 2, 2])
    assert sizes == (3, 4, 5) and np.allclose(w, [0.2, 0.4, 0.4])


@pytest.mark.parametrize("sizes,freqs", [([], None), ([3, 3], None), ([1, 3], None), ([3, 4], [1]),
                                         ([3, 4], [0, 0]), ([3, 4], [-1, 2])])
def test_normalize_mix_rejects_bad(sizes, freqs):
    with pytest.raises(ValueError):
        ds.normalize_mix(sizes, freqs)


def test_mix_counts_exact_and_small_freqs_survive():
    assert ds.mix_counts([0.2, 0.4, 0.4], 100) == [20, 40, 40]
    c = ds.mix_counts([0.05, 0.95], 16)       # under one per batch, still counted over the run
    assert sum(c) == 16
    c = ds.mix_counts([0.05, 0.95], 1600)
    assert c == [80, 1520]
    for total in range(1, 50):
        c = ds.mix_counts([1 / 3] * 3, total)
        assert sum(c) == total and max(c) - min(c) <= 1


def test_size_schedule_exact_shuffled_deterministic():
    s = ds.size_schedule([3, 4, 5], [0.2, 0.4, 0.4], 1600, seed=0)
    assert Counter(s) == {3: 320, 4: 640, 5: 640}
    assert s == ds.size_schedule([3, 4, 5], [0.2, 0.4, 0.4], 1600, seed=0)
    assert s != ds.size_schedule([3, 4, 5], [0.2, 0.4, 0.4], 1600, seed=1)
    assert s[:16] != sorted(s[:16]) or len(set(s[:16])) == 1  # mixed within batches, not blocks by size


@pytest.fixture
def fake_splits(tmp_path, monkeypatch):
    """Tiny train/val splits of random images, standing in for the manifest."""
    paths = {}
    for split, k in (("train", 7), ("val", 5)):
        paths[split] = []
        for i in range(k):
            p = tmp_path / split / f"img{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.random.default_rng(i).integers(0, 255, (400, 400, 3), dtype=np.uint8)).save(p)
            paths[split].append(str(p))
    monkeypatch.setattr(ds, "_split_paths", lambda split: paths[split])
    return paths


def _builder(**kw):
    base = dict(model_name="m", renderer_name="r", sizes=(3, 4, 5), freqs=(1.0, 2.0, 2.0), steps=10,
                groups_per_batch=4, group_size=3, seed=0)
    base.update(kw)
    return ds.PuzzleDatasetBuilder(**base)


def test_train_builders_mix_images_and_seeds(fake_splits):
    b = _builder()
    train = b.train_builders()
    assert len(train) == 40
    assert Counter(g.n for g in train) == {3: 8, 4: 16, 5: 16}
    assert len({g.seed for g in train}) == 40                       # every puzzle cut differently
    first_pass = [g.image_rel for g in train[:7]]
    assert sorted(first_pass) == sorted(fake_splits["train"])       # each image once before repeats
    assert all(p in fake_splits["train"] for p in (g.image_rel for g in train))
    assert [(g.n, g.seed, g.image_rel) for g in train] == [(g.n, g.seed, g.image_rel) for g in b.train_builders()]


def test_eval_builders_match_baseline_construction(fake_splits):
    from rl.puzzle import make_task

    evals = _builder(eval_sizes=(3, 9), eval_puzzles_per_size=5).eval_builders()
    assert [(g.n, g.seed) for g in evals] == [(n, i) for n in (3, 9) for i in range(5)]
    assert all(g.group_size == 1 for g in evals)
    g = evals[7]                                                     # 9x9, puzzle 2 = val image 2, seed 2
    img = np.asarray(Image.open(fake_splits["val"][2]).convert("RGB"))
    ref = make_task(img, 9, seed=2, image_id="img2")
    t = g.task()
    assert t.image_id == "img2" and np.array_equal(t.true_rc, ref.true_rc)
    assert _builder(eval_sizes=()).eval_builders() == []


def test_datasets_batches(fake_splits):
    train, test = asyncio.run(_builder(eval_sizes=(3,), eval_puzzles_per_size=2)())
    assert len(train) == 10 and len(train.get_batch(9)) == 4
    assert len(test) == 1 and len(test.get_batch(0)) == 2


def test_group_builder_picklable_and_tagged(fake_splits):
    g = _builder().train_builders()[0]
    g2 = pickle.loads(pickle.dumps(g))
    assert (g2.n, g2.seed, g2.image_rel) == (g.n, g.seed, g.image_rel)
    assert g.logging_tags() == [f"size_{g.n:02d}"]
    assert isinstance(g.settings, EnvSettings)


class _StubRenderer:
    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        return [{"role": "system", "content": system_prompt}]

    def get_stop_sequences(self):
        return []


def test_make_envs_same_puzzle_separate_boards(fake_splits, monkeypatch):
    monkeypatch.setattr(ds, "_renderer", lambda m, r: _StubRenderer())
    g = _builder(group_size=4).train_builders()[0]
    envs = asyncio.run(g.make_envs())
    assert len(envs) == 4
    boards = [e.message_env.puzzle_tools.board for e in envs]
    assert len({id(b) for b in boards}) == 4
    assert all(np.array_equal(b.true_rc, boards[0].true_rc) for b in boards)
