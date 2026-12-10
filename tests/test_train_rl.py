"""scripts/train_rl.py: argument handling and the cookbook Config it builds (no Tinker calls)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("tinker_cookbook")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
train_rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_rl)

BASE = ["--name", "t", "--sizes", "3-5", "--freqs", "1,2,2", "--renderer", "qwen3_5_disable_thinking"]


def cfg_for(*extra):
    return train_rl.run_config(train_rl.build_parser().parse_args(BASE + list(extra)))


def test_defaults_are_synchronous():
    cfg = cfg_for()
    assert cfg["lr"] == 1e-5 and cfg["groups_per_batch"] == 64 and cfg["group_size"] == 8
    assert cfg["loss_fn"] == "importance_sampling"
    c = train_rl.build_train_config(cfg, Path("/tmp/x"), None)
    assert c.async_config is None and c.stream_minibatch_config is None
    assert c.training_loss_fn() == "importance_sampling"


def test_streaming():
    c = train_rl.build_train_config(cfg_for("--stream-minibatches", "4"), Path("/tmp/x"), None)
    assert c.stream_minibatch_config.num_minibatches == 4 and c.stream_minibatch_config.groups_per_batch == 64
    assert c.async_config is None


def test_async_defaults_to_stable_reinforce():
    cfg = cfg_for("--async-steps-ahead", "1")
    assert cfg["loss_fn"] == "stable_reinforce"
    c = train_rl.build_train_config(cfg, Path("/tmp/x"), None)
    assert c.async_config.steps_ahead() == 1 and c.async_config.groups_per_batch == 64
    assert c.training_loss_fn() == "stable_reinforce"


def test_async_with_explicit_loss_and_streaming():
    c = train_rl.build_train_config(cfg_for("--async-steps-ahead", "2", "--loss-fn", "ppo", "--stream-minibatches", "8"),
                                    Path("/tmp/x"), None)
    assert c.training_loss_fn() == "ppo" and c.async_config.steps_ahead() == 2
    assert c.stream_minibatch_config.num_minibatches == 8


@pytest.mark.parametrize("extra", [["--stream-minibatches", "5"], ["--stream-minibatches", "-1"],
                                   ["--async-steps-ahead", "-1"], ["--freqs", "1,2"]])
def test_bad_values_rejected(extra):
    with pytest.raises(SystemExit):
        cfg_for(*extra)
