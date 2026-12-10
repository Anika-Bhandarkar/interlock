"""RL dataset: batches of puzzle groups for the cookbook's RL loop (tinker_cookbook.rl.train).

One group = one puzzle (one train image, one grid size, one cut seed) rolled out `group_size` times; GRPO centers
rewards within the group. The grid size of each group comes from a size mix: a list of sides and a list of relative
frequencies, e.g. sizes (3, 4, 5) with frequencies (1, 2, 2) gives 20% 3x3, 40% 4x4, 40% 5x5.

The mix is exact over the whole run (largest-remainder counts over steps * groups_per_batch, then shuffled), so a
size with frequency 0.05 still gets its 5% even if that is under one group per batch. Everything is a function of
`seed`, so re-running the same config rebuilds the same batches, which is what resuming from a checkpoint needs.

Train puzzles use the train split, each image once before any repeats, each group with its own cut seed. The test
set uses the val split exactly like scripts/eval_baseline.py (puzzle i of every size = val image i, seed i), so
in-training eval numbers line up with the baseline runs.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Sequence

import chz
import numpy as np
from PIL import Image
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder

from rl.env import EnvSettings, build_puzzle_env
from rl.puzzle import make_task


# ---------------------------------------------------------------- size mix

def normalize_mix(sizes: Sequence[int], freqs: Sequence[float] | None) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Validate a size mix; returns (sizes, weights summing to 1). freqs=None means uniform."""
    sizes = tuple(int(n) for n in sizes)
    if not sizes:
        raise ValueError("need at least one puzzle size")
    if len(set(sizes)) != len(sizes):
        raise ValueError(f"duplicate sizes in {sizes}")
    if min(sizes) < 2:
        raise ValueError(f"sizes must be >= 2, got {sizes}")
    if freqs is None:
        freqs = [1.0] * len(sizes)
    freqs = tuple(float(f) for f in freqs)
    if len(freqs) != len(sizes):
        raise ValueError(f"{len(sizes)} sizes but {len(freqs)} frequencies")
    if min(freqs) < 0 or sum(freqs) <= 0:
        raise ValueError(f"frequencies must be >= 0 and not all 0, got {freqs}")
    total = sum(freqs)
    return sizes, tuple(f / total for f in freqs)


def mix_counts(weights: Sequence[float], total: int) -> list[int]:
    """Largest-remainder split of `total` items by `weights`: counts sum to total, each within 1 of exact."""
    exact = [w * total for w in weights]
    counts = [int(np.floor(x)) for x in exact]
    by_remainder = sorted(range(len(weights)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in by_remainder[: total - sum(counts)]:
        counts[i] += 1
    return counts


def size_schedule(sizes: Sequence[int], weights: Sequence[float], n_groups: int, seed: int) -> list[int]:
    """Grid side for each of n_groups groups: exact mix overall, shuffled so every batch is a random draw."""
    schedule = np.repeat(np.asarray(sizes), mix_counts(weights, n_groups))
    np.random.default_rng([seed, 1]).shuffle(schedule)
    return [int(n) for n in schedule]


# ---------------------------------------------------------------- groups

@functools.lru_cache(maxsize=4)
def _renderer(model_name: str, renderer_name: str):
    from tinker_cookbook import renderers
    from tinker_cookbook.image_processing_utils import get_image_processor
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    return renderers.get_renderer(renderer_name, get_tokenizer(model_name),
                                  image_processor=get_image_processor(model_name), model_name=model_name)


@functools.lru_cache(maxsize=64)
def _load_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _image_path(rel: str) -> str:
    """Manifest paths are relative to PROCESSED_DIR, which follows INTERLOCK_DATA_DIR (local or the Modal volume)."""
    from interlock.data_collection.dataset import PROCESSED_DIR

    return str(Path(rel) if Path(rel).is_absolute() else PROCESSED_DIR / rel)


class PuzzleGroupBuilder(EnvGroupBuilder):
    """`group_size` rollouts of one puzzle. Holds only strings and numbers (picklable); the image, task and
    renderer are built in make_envs."""

    def __init__(self, image_rel: str, n: int, seed: int, group_size: int, model_name: str, renderer_name: str,
                 settings: EnvSettings):
        self.image_rel = image_rel
        self.n = n
        self.seed = seed
        self.group_size = group_size
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.settings = settings

    @property
    def image_id(self) -> str:
        return Path(self.image_rel).stem

    def task(self):
        return make_task(_load_image(_image_path(self.image_rel)), self.n, seed=self.seed, image_id=self.image_id)

    async def make_envs(self) -> Sequence[Env]:
        task = self.task()
        renderer = _renderer(self.model_name, self.renderer_name)
        # every env gets its own board; the puzzle (pieces, cut, shuffle) is identical across the group
        return [build_puzzle_env(task, renderer, self.settings)[0] for _ in range(self.group_size)]

    def logging_tags(self) -> list[str]:
        return [f"size_{self.n:02d}"]  # per-size reward curves in metrics.jsonl


class PuzzleRLDataset(RLDataset):
    def __init__(self, builders: list[PuzzleGroupBuilder], groups_per_batch: int):
        self.builders = builders
        self.groups_per_batch = groups_per_batch

    def get_batch(self, index: int) -> Sequence[PuzzleGroupBuilder]:
        start = index * self.groups_per_batch
        return self.builders[start:start + self.groups_per_batch]

    def __len__(self) -> int:
        return len(self.builders) // self.groups_per_batch


# ---------------------------------------------------------------- builder

def _split_paths(split: str) -> list[str]:
    from interlock.data_collection.dataset import PROCESSED_DIR, load_manifest

    rows = load_manifest(split)
    if not rows:
        raise SystemExit(f"no {split} images in {PROCESSED_DIR}/manifest.csv: run scripts/preprocess.py first")
    return [r["path"] for r in rows]


@chz.chz
class PuzzleDatasetBuilder(RLDatasetBuilder):
    model_name: str
    renderer_name: str
    sizes: tuple[int, ...]
    freqs: tuple[float, ...] | None = None
    steps: int = 100
    groups_per_batch: int = 64
    group_size: int = 8
    seed: int = 0
    train_split: str = "train"
    # env
    max_turns: int = 30
    max_generation_tokens: int = 8192
    context_window: int = 65536
    w_direct: float = 0.5
    # in-training eval (val split, same puzzles as scripts/eval_baseline.py); empty eval_sizes = no eval
    eval_sizes: tuple[int, ...] = (3, 9, 15)
    eval_puzzles_per_size: int = 5
    eval_split: str = "val"

    def env_settings(self) -> EnvSettings:
        return EnvSettings(max_turns=self.max_turns, context_window=self.context_window,
                           max_generation_tokens=self.max_generation_tokens, w_direct=self.w_direct)

    def train_builders(self) -> list[PuzzleGroupBuilder]:
        sizes, weights = normalize_mix(self.sizes, self.freqs)
        n_groups = self.steps * self.groups_per_batch
        schedule = size_schedule(sizes, weights, n_groups, self.seed)
        paths = _split_paths(self.train_split)
        rng = np.random.default_rng([self.seed, 2])
        # each image once per pass, in a fresh random order each pass
        order = np.concatenate([rng.permutation(len(paths)) for _ in range(-(-n_groups // len(paths)))])
        settings = self.env_settings()
        return [PuzzleGroupBuilder(paths[order[k]], n, seed=self.seed * 1_000_003 + k, group_size=self.group_size,
                                   model_name=self.model_name, renderer_name=self.renderer_name, settings=settings)
                for k, n in enumerate(schedule)]

    def eval_builders(self) -> list[PuzzleGroupBuilder]:
        if not self.eval_sizes:
            return []
        paths = _split_paths(self.eval_split)[: self.eval_puzzles_per_size]
        settings = self.env_settings()
        return [PuzzleGroupBuilder(paths[i % len(paths)], n, seed=i, group_size=1, model_name=self.model_name,
                                   renderer_name=self.renderer_name, settings=settings)
                for n in sorted(self.eval_sizes) for i in range(self.eval_puzzles_per_size)]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        train = PuzzleRLDataset(self.train_builders(), self.groups_per_batch)
        evals = self.eval_builders()
        test = PuzzleRLDataset(evals, len(evals)) if evals else None  # one batch: the whole eval set
        return train, test
