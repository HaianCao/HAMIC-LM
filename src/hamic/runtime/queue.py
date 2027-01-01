"""Run a list of pretraining configs inside one time-limited session (Kaggle, Colab).

One worker per GPU takes the first run in list order that is

* not complete in the store (``runs/<id>/COMPLETE.json``),
* not leased by another session (``runs/<id>/LEASE.json``, see below),
* ready: a decay branch needs the trunk checkpoint of its ``init_from_step``,

and trains it with ``hamic train`` in a subprocess, giving it the time left in the session.
A run that pauses at the session's soft deadline ends that worker; the next session resumes
it from its last checkpoint. A branch whose trunk is still training on another local GPU is
waited for.

**Leases** keep two sessions (a Kaggle and a Colab notebook, or two Kaggle sessions started
by mistake) from training one run at once: a worker writes ``LEASE.json`` with its owner and
the session deadline before it starts, and skips runs leased by another owner until that
deadline has passed. A finished or paused run's lease is released.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["QueueRun", "RunQueue", "lease_holder", "run_session"]

HOUR = 3600.0
LEASE_NAME = "LEASE.json"
WAIT = "wait"


@dataclass(frozen=True)
class QueueRun:
    """One run of the queue: its config file and the fields the queue needs."""

    config_path: str
    run_id: str
    init_from_run: str | None
    init_from_step: int | None

    @classmethod
    def from_yaml(cls, path: str | Path) -> QueueRun:
        """Read a pretraining config."""
        from hamic.training import PretrainConfig

        config = PretrainConfig.from_yaml(path)
        return cls(str(path), config.run_id, config.init_from_run, config.init_from_step)


def _complete(store: Any, run_id: str) -> bool:
    return store.read_bytes(f"runs/{run_id}/COMPLETE.json") is not None


def _committed_steps(store: Any, run_id: str) -> set[int]:
    from hamic.checkpoint.remote import CheckpointResolver

    return {c.step for c in CheckpointResolver(store, f"runs/{run_id}").committed()}


def lease_holder(store: Any, run_id: str, now: float) -> str | None:
    """Owner of an unexpired lease on ``run_id``, else ``None``."""
    raw = store.read_bytes(f"runs/{run_id}/{LEASE_NAME}")
    if raw is None:
        return None
    lease = json.loads(raw)
    return str(lease["owner"]) if float(lease["expires"]) > now else None


def _write_lease(store: Any, run_id: str, owner: str, expires: float) -> None:
    data = {"owner": owner, "expires": expires, "written": time.time()}
    store.put_bytes(
        f"runs/{run_id}/{LEASE_NAME}",
        (json.dumps(data) + "\n").encode("utf-8"),
        message=f"lease {run_id} to {owner}",
    )


@dataclass
class RunQueue:
    """Chooses the next run for a worker (thread-safe through :meth:`pick`).

    Args:
        runs: Runs in priority order.
        store: Object store holding ``runs/<id>/``.
        owner: Lease owner name of this session.
        deadline: Wall-clock time (``clock()``) at which the session ends.
        min_hours: Do not start a run with less time left.
        clock: Time source (seconds, wall clock: leases are compared across machines).
    """

    runs: Sequence[QueueRun]
    store: Any
    owner: str
    deadline: float
    min_hours: float = 1.0
    clock: Callable[[], float] = time.time
    running: set[str] = field(default_factory=set)
    finished: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def remaining_hours(self) -> float:
        """Hours left in the session."""
        return (self.deadline - self.clock()) / HOUR

    def pick(self) -> QueueRun | str | None:
        """The next run to train (now leased), :data:`WAIT`, or ``None`` when done."""
        with self._lock:
            if self.remaining_hours() < self.min_hours:
                return None
            waiting = False
            now = self.clock()
            for run in self.runs:
                rid = run.run_id
                if rid in self.running or rid in self.finished or rid in self.failed:
                    continue
                if _complete(self.store, rid):
                    self.finished.add(rid)
                    continue
                holder = lease_holder(self.store, rid, now)
                if holder is not None and holder != self.owner:
                    continue
                if run.init_from_run is not None and run.init_from_step not in _committed_steps(
                    self.store, run.init_from_run
                ):
                    waiting = waiting or run.init_from_run in self.running
                    continue
                _write_lease(self.store, rid, self.owner, self.deadline)
                self.running.add(rid)
                return run
            return WAIT if waiting else None

    def done(self, run: QueueRun, status: str) -> None:
        """Record a finished session of ``run`` and release its lease."""
        with self._lock:
            self.running.discard(run.run_id)
            if status == "completed":
                self.finished.add(run.run_id)
            elif status == "failed":
                self.failed.add(run.run_id)
            _write_lease(self.store, run.run_id, self.owner, 0.0)


def _train(
    queue: RunQueue,
    run: QueueRun,
    store_spec: str,
    workdir: Path,
    logs: Path,
    gpu: int | None,
    reserve_hours: float,
    seed_files: Sequence[Path],
    log: Callable[[str], None],
) -> str:
    work = workdir / run.run_id
    work.mkdir(parents=True, exist_ok=True)
    for seed in seed_files:  # e.g. the mined PMI table, so no run mines it again
        target = work / seed.name
        if not target.exists():
            target.write_bytes(seed.read_bytes())
    hard = queue.remaining_hours()
    soft = max(0.1, hard - reserve_hours)
    command = [
        sys.executable, "-m", "hamic.cli", "train",
        "--config", run.config_path,
        "--store", store_spec,
        "--workdir", str(work),
        "--session-hard-hours", f"{hard:.3f}",
        "--session-soft-hours", f"{soft:.3f}",
    ]  # fmt: skip
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out = logs / run.run_id
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log(f"[gpu{gpu}] start {run.run_id}: {hard:.2f} h left")
    started = time.time()
    with (
        (out / f"train-{stamp}.jsonl").open("w") as stdout,
        (out / f"train-{stamp}.stderr").open("w") as stderr,
    ):
        code = subprocess.run(command, stdout=stdout, stderr=stderr, env=env).returncode
    if code != 0:
        status = "failed"
    elif _complete(queue.store, run.run_id):
        status = "completed"
    else:
        status = "paused"
    minutes = (time.time() - started) / 60
    log(f"[gpu{gpu}] {status} {run.run_id} after {minutes:.0f} min (exit {code})")
    return status


def run_session(
    runs: Sequence[QueueRun],
    store: Any,
    store_spec: str,
    workdir: str | Path,
    logs: str | Path,
    owner: str,
    session_hours: float,
    gpus: int = 1,
    reserve_hours: float = 0.6,
    min_hours: float = 1.0,
    poll_seconds: float = 300.0,
    seed_files: Sequence[str | Path] = (),
    log: Callable[[str], None] = lambda line: print(line, flush=True),
) -> dict[str, list[str]]:
    """Train queue runs on ``gpus`` workers until the session or the queue ends.

    Returns:
        Run ids by outcome of this session: ``completed``, ``paused``, ``failed``.
    """
    queue = RunQueue(
        runs, store, owner, deadline=time.time() + session_hours * HOUR, min_hours=min_hours
    )
    outcome: dict[str, list[str]] = {"completed": [], "paused": [], "failed": []}
    seeds = [Path(s) for s in seed_files]

    def worker(gpu: int | None) -> None:
        while True:
            choice = queue.pick()
            if choice is None:
                return
            if choice == WAIT:
                time.sleep(poll_seconds)
                continue
            assert isinstance(choice, QueueRun)
            status = "failed"
            try:
                status = _train(
                    queue, choice, store_spec, Path(workdir), Path(logs), gpu,
                    reserve_hours, seeds, log,
                )  # fmt: skip
            finally:
                queue.done(choice, status)
                outcome[status].append(choice.run_id)
            if status == "paused":
                return

    threads = [
        threading.Thread(target=worker, args=(g if gpus > 1 else None,))
        for g in range(max(1, gpus))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    log("queue session done: " + json.dumps(outcome))
    return outcome
