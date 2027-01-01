"""The session queue: dependencies, leases and resume across sessions (CPU, tiny model)."""

import dataclasses

import yaml

from hamic.checkpoint.storage import LocalObjectStore
from hamic.runtime.queue import WAIT, QueueRun, RunQueue, lease_holder, run_session
from hamic.training.branch import branch_config
from tests.test_branching import _mapping, _trunk
from tests.test_training import tokenized  # noqa: F401 - fixture


def _configs(tmp_path, tokenized):  # noqa: F811
    trunk = _mapping(_trunk(tmp_path, tokenized))
    branch = branch_config(trunk, at_tokens=256, decay_share=0.5, run_id="branch")
    paths = []
    for config in (branch, trunk):  # branch listed first: it must wait for the trunk
        path = tmp_path / f"{config['run_id']}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        paths.append(path)
    return [QueueRun.from_yaml(p) for p in paths]


def test_pick_respects_dependencies_and_leases(tmp_path, tokenized):  # noqa: F811
    store = LocalObjectStore(tmp_path / "store")
    branch, trunk = _configs(tmp_path, tokenized)
    now = [1000.0]
    queue = RunQueue([branch, trunk], store, "kaggle", deadline=1000 + 5 * 3600,
                     clock=lambda: now[0])  # fmt: skip
    assert queue.pick() == trunk  # the branch is not ready
    assert lease_holder(store, "trunk", now[0]) == "kaggle"
    assert queue.pick() == WAIT  # the branch waits for the trunk running here
    other = RunQueue([trunk], store, "colab", deadline=1000 + 5 * 3600, clock=lambda: now[0])
    assert other.pick() is None  # leased by the Kaggle session
    queue.done(trunk, "paused")
    assert lease_holder(store, "trunk", now[0]) is None
    assert other.pick() == trunk
    now[0] += 4.5 * 3600
    assert queue.pick() is None  # less than an hour left


def test_sessions_train_the_trunk_then_the_branch(tmp_path, tokenized):  # noqa: F811
    store = LocalObjectStore(tmp_path / "store")
    runs = _configs(tmp_path, tokenized)
    options = dict(
        store=store,
        store_spec=f"local:{tmp_path / 'store'}",
        owner="kaggle",
        session_hours=2.0,
        gpus=2,
        poll_seconds=0.5,
        log=lambda line: None,
    )
    first = run_session(runs, workdir=tmp_path / "w1", logs=tmp_path / "logs", **options)
    assert sorted(first["completed"]) == ["branch", "trunk"]
    assert first["failed"] == []
    again = run_session(runs, workdir=tmp_path / "w2", logs=tmp_path / "logs", **options)
    assert again == {"completed": [], "paused": [], "failed": []}
    assert dataclasses.asdict(runs[0])["init_from_run"] == "trunk"
