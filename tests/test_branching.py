"""Fixed warmup, token-milestone checkpoints, decay branches and two-session resume."""

import dataclasses

import pytest
import yaml

from hamic.checkpoint.storage import LocalObjectStore
from hamic.runtime import SessionClock
from hamic.training import PretrainConfig, Pretrainer, ResumeCompatibilityError
from hamic.training.branch import branch_config
from hamic.training.trainer import lr_schedule
from tests.test_training import _config, tokenized  # noqa: F401 - fixture

QUIET = {"log": lambda record: None}


def test_fixed_warmup_and_constant_schedule(tmp_path, tokenized):  # noqa: F811
    config = _config(tmp_path, tokenized, warmup_steps=2, lr_schedule="constant")
    assert config.warmup == 2
    rate = lr_schedule(config)
    assert [rate(s) for s in range(8)] == [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    wsd = _config(tmp_path, tokenized, warmup_steps=2, lr_schedule="wsd", decay_tokens=128)
    assert wsd.decay_steps == 2
    assert [round(lr_schedule(wsd)(s), 3) for s in range(8)][-3:] == [1.0, 0.55, 0.1]
    with pytest.raises(ValueError, match="warmup_steps"):
        _config(tmp_path, tokenized, warmup_steps=99)
    with pytest.raises(ValueError, match="init_from"):
        _config(tmp_path, tokenized, init_from_run="x")


def test_milestone_checkpoints(tmp_path, tokenized):  # noqa: F811
    config = _config(tmp_path, tokenized, checkpoint_at_tokens=(130, 256))  # 64 tokens/step
    result = Pretrainer(config, LocalObjectStore(tmp_path / "s"), tmp_path / "w", **QUIET).run()
    assert result.published_steps == [3, 4, 8]
    assert "checkpoint_at_tokens" not in config.identity()


def _trunk(tmp_path, tokenized, **overrides):  # noqa: F811
    config = _config(
        tmp_path,
        tokenized,
        run_id="trunk",
        objective="mlm",
        model_preset=str(_preset_path(tmp_path, tokenized)),
        warmup_steps=2,
        lr_schedule="constant",
        checkpoint_at_tokens=(256,),
        **overrides,
    )
    return config


def _preset_path(tmp_path, tokenized):  # noqa: F811
    from hamic.data.tokenized import TokenizedCorpus
    from tests.test_training import _preset

    return _preset(
        tmp_path / "modernbert.yaml", "modernbert", TokenizedCorpus(tokenized).vocab_size
    )


def _mapping(config: PretrainConfig) -> dict:
    data = dataclasses.asdict(config)
    data["betas"] = list(data["betas"])
    data["checkpoint_at_tokens"] = list(data["checkpoint_at_tokens"])
    return data


def test_decay_branch_continues_the_trunk(tmp_path, tokenized):  # noqa: F811
    store = LocalObjectStore(tmp_path / "s")
    trunk = _trunk(tmp_path, tokenized)
    reference = Pretrainer(trunk, store, tmp_path / "wt", **QUIET).run()
    assert 4 in reference.published_steps

    mapping = branch_config(_mapping(trunk), at_tokens=256, decay_share=0.5, run_id="branch")
    assert mapping["init_from_step"] == 4
    assert mapping["total_tokens"] == 6 * 64
    assert mapping["decay_tokens"] == 2 * 64
    yaml.safe_dump(mapping)  # writable as a config file
    branch = PretrainConfig.from_mapping(mapping)
    result = Pretrainer(branch, store, tmp_path / "wb", **QUIET).run()
    assert result.status == "completed"
    assert result.resumed_from_step == 4
    # Step 5's loss is measured before the branch's first (decayed) update: same as trunk.
    assert result.losses[5] == reference.losses[5]
    assert result.losses[6] != reference.losses[6]
    assert store.read_bytes("runs/branch/COMPLETE.json") is not None

    # A branch whose past differs from the trunk's is refused.
    other = PretrainConfig.from_mapping(dict(mapping, run_id="bad", learning_rate=1e-3))
    with pytest.raises(ResumeCompatibilityError, match="learning_rate"):
        Pretrainer(other, store, tmp_path / "wx", **QUIET).run()
    with pytest.raises(ValueError, match="warmup_steps"):
        branch_config(dict(_mapping(trunk), warmup_steps=None), 256, 0.5, "b")


def test_two_sessions_match_one(tmp_path, tokenized):  # noqa: F811
    config = _trunk(tmp_path, tokenized)
    reference = Pretrainer(
        config, LocalObjectStore(tmp_path / "a"), tmp_path / "wa", **QUIET
    ).run()
    now = [0.0]

    def advance(record):
        if record["step"] == 3:
            now[0] = 11 * 3600.0  # past the soft limit: the Kaggle session ends

    store = LocalObjectStore(tmp_path / "b")
    clock = SessionClock(clock=lambda: now[0])
    first = Pretrainer(config, store, tmp_path / "w1", clock=clock, log=advance).run()
    assert first.status == "paused"
    assert first.published_steps == [3]
    second = Pretrainer(config, store, tmp_path / "w2", **QUIET).run()
    assert second.resumed_from_step == 3
    assert second.status == "completed"
    assert {**first.losses, **second.losses} == reference.losses
