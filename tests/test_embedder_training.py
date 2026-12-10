"""Embedder train / eval pipeline: retrieval metrics, input shape check, and end-to-end runs of
scripts/train_embedder.py and scripts/evaluate_embedder.py on a tiny made-up dataset."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from interlock.data_collection.cutting import cut
from interlock.models.edge_embedder import EdgeEmbedder, load_embedder
from interlock.models.embedder_eval import check_input_shape, retrieval_metrics, summarize_ranks

REPO_ROOT = Path(__file__).resolve().parents[1]


def smooth_image(rng: np.random.Generator, size: int = 400) -> np.ndarray:
    """Low-frequency color image, so neighboring pieces look alike at the seam."""
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return np.array(Image.fromarray(small).resize((size, size), Image.BILINEAR))


def write_dataset(root: Path, num_train: int = 2, num_val: int = 2, size: int = 400) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for split, count in (("train", num_train), ("val", num_val)):
        (root / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            path = f"{split}/img_{i}.png"
            Image.fromarray(smooth_image(rng, size)).save(root / path)
            rows.append({"path": path, "split": split, "source": "test", "orig_width": size, "orig_height": size})
    with open(root / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_summarize_ranks():
    metrics = summarize_ranks(np.array([1, 1, 2, 10]))
    assert metrics["top1"] == 0.5
    assert metrics["top5"] == 0.75
    assert metrics["mrr"] == pytest.approx((1 + 1 + 0.5 + 0.1) / 4)
    assert metrics["mean_rank"] == 3.5


def test_check_input_shape_rejects_wrong_cell_size():
    torch.manual_seed(0)
    model = EdgeEmbedder(width=4, dim=8).eval()
    rng = np.random.default_rng(0)
    pieces, masks, _ = cut(smooth_image(rng, 400), seed=0, rows=10, cols=10, square=True)
    check_input_shape(model, pieces, masks)  # 40 px cells: fine
    pieces, masks, _ = cut(smooth_image(rng, 300), seed=0, rows=10, cols=10, square=True)
    with pytest.raises(ValueError, match="cell size"):
        check_input_shape(model, pieces, masks)  # 30 px cells


def test_retrieval_metrics_on_untrained_model():
    torch.manual_seed(0)
    model = EdgeEmbedder(width=4, dim=8)
    rng = np.random.default_rng(1)
    puzzles = [cut(smooth_image(rng), seed=i, rows=10, cols=10, square=True) for i in range(2)]
    metrics = retrieval_metrics(model, puzzles, shape_mask=False)
    assert metrics["puzzles"] == 2
    assert 0 <= metrics["top1"] <= metrics["top5"] <= 1
    assert metrics["mean_rank"] >= 1


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny training run, shared by the train and eval tests."""
    root = tmp_path_factory.mktemp("embedder")
    data = write_dataset(root / "processed")
    out = root / "ckpt" / "embedder.pt"
    log = load_script("train_embedder").main(
        [str(data), str(out), "2", "--device", "cpu", "--val-puzzles", "2", "--puzzles-per-step", "2"])
    return data, out, log


def test_train_writes_best_and_last_checkpoints_with_val_metrics(trained):
    data, out, log = trained
    assert out.exists() and out.with_name("embedder_last.pt").exists()
    assert len(log) == 2
    assert all({"loss", "acc", "val_top1", "val_top5", "val_mrr"} <= set(entry) for entry in log)
    model = load_embedder(out)
    assert model.config["input_shape"] == (124, 66)
    saved_log = json.loads(torch.load(out, weights_only=True)["log"])
    best_epoch = max(range(len(log)), key=lambda e: (log[e]["val_top1"], -e))
    assert len(saved_log) == best_epoch + 1  # the best checkpoint holds the log up to its own epoch


def test_evaluate_script_runs_on_trained_checkpoint(trained, tmp_path):
    data, out, _ = trained
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run(
        [sys.executable, "scripts/evaluate_embedder.py", str(out), "--data", str(data), "--out", str(tmp_path),
         "--puzzles", "2", "--solve", "1", "--square"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert 0 <= metrics["embed_mask/all"]["top1"] <= 1
    for figure in ("1_training.png", "2_topk.png", "3_scores.png", "5_heatmap.png", "6_solved_1.png"):
        assert (tmp_path / figure).exists(), figure


def test_train_rejects_images_with_wrong_cell_size(tmp_path):
    data = write_dataset(tmp_path / "processed", num_train=1, num_val=1, size=300)
    with pytest.raises((SystemExit, ValueError)):
        load_script("train_embedder").main([str(data), str(tmp_path / "x.pt"), "1", "--device", "cpu"])
