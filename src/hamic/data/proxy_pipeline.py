"""Build the HAMIC v2 proxy corpora as a pipeline (docs/plans/hamic-v2-plan.md, P1).

The corpus text now exists only as T1b token shards on the Hub. This module turns a
selection of those shards into token shards for every v2 tokenizer arm, one shard
("chunk") at a time, with the stages overlapping:

1. **decode**: one published T1b shard back to text (``hamic corpus sample-tokenized``);
2. **tokenize**: the chunk's text with each full arm's tokenizer (ViSyl, generic);
3. **segment** (only for the chunks of the segmented subset): the text word-segmented by
   each segmenter, then tokenized with that arm's tokenizer; the segmented text is
   deleted right away;
4. the chunk's text is deleted once every stage that needs it is done.

While chunk *n* is being segmented, chunk *n+1* is decoded and tokenized, so the wall time
is close to that of the slowest stage (segmentation) instead of the sum. Decoding waits
when ``lookahead`` chunks of text are on disk or the output drive has less than
``min_free_gb`` free, so the run never fills the disk.

The original T1b shards of the same selection are downloaded as the 20K arm, and at the
end each arm's per-chunk outputs are merged into one tokenized directory (files are
moved, not copied). Every stage leaves a marker, so an interrupted run resumes where it
stopped. Stages run as subprocesses of the ``hamic`` CLI: each gets its own interpreter
(no GIL contention) and a failure stops the run with the command's output.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hamic.provenance import file_sha256, utc_now

__all__ = [
    "ProxyPlan",
    "build_proxy",
    "estimate",
    "merge_tokenized",
    "quantile_indices",
    "select_shards",
]

SPLITS = ("train", "validation", "test")
MANIFEST = "tokenized_manifest.json"
SAMPLE_MANIFEST = "sample_manifest.json"


@dataclass
class ProxyPlan:
    """What to build (``configs/data/proxy-v2.yaml``).

    Attributes:
        tokenized: Local lightweight manifest directory of the published T1b shards.
        store: Store spec of the published shards (``hf-dataset:<repo>``).
        prefix: Published folder of those shards.
        out: Output root (work files and the finished arms).
        train_shards: Train shards selected, evenly spaced over the corpus order.
        segmented_shards: How many of those (evenly spaced among them) are also segmented.
        heldout_shards: Validation and test shard indices decoded for every arm.
        full_arms: Arm name -> tokenizer directory (tokenized on every chunk).
        segmented_arms: Arm name -> ``{segmenter, tokenizer[, workers]}`` (segmented chunks
            only; ``workers`` overrides ``segment_workers``).
        original_arm: Name of the arm made of the original T1b shards (``None``: skip).
        shard_documents: Documents per decoded text file (segmentation runs per file).
        segment_workers: Processes per segmenter.
        lookahead: Decoded chunks allowed on disk at once.
        min_free_gb: Decoding waits while the output drive has less free space.
    """

    tokenized: str
    store: str
    prefix: str
    out: str
    train_shards: int
    segmented_shards: int
    full_arms: dict[str, str]
    segmented_arms: dict[str, dict[str, str]] = field(default_factory=dict)
    original_arm: str | None = None
    heldout_shards: dict[str, list[int]] = field(
        default_factory=lambda: {"validation": [0], "test": [0]}
    )
    shard_documents: int = 4000
    segment_workers: int = 4
    lookahead: int = 3
    min_free_gb: float = 20.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProxyPlan:
        """Read a plan file (``configs/data/proxy-v2.yaml``)."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        data.pop("version", None)
        return cls(**data)


@dataclass(frozen=True)
class Chunk:
    """One published shard to process."""

    split: str
    index: int
    segmented: bool

    @property
    def name(self) -> str:
        return f"{self.split}-{self.index:05d}"


def quantile_indices(count: int, selected: int) -> list[int]:
    """``selected`` indices spread evenly over ``range(count)`` (first and last included)."""
    if not 0 < selected <= count:
        raise ValueError("selected must be in 1..count")
    if selected == 1:
        return [0]
    return sorted({round(i * (count - 1) / (selected - 1)) for i in range(selected)})


def select_shards(plan: ProxyPlan, train_count: int) -> list[Chunk]:
    """The chunks of ``plan``: held-out shards first, then the train selection.

    The segmented subset is spread evenly over the selected train shards, so it samples
    the same sources in the same proportions as the full selection.
    """
    train = quantile_indices(train_count, plan.train_shards)
    positions = set(quantile_indices(len(train), plan.segmented_shards))
    chunks = [
        Chunk(split, index, segmented=True)
        for split, indices in plan.heldout_shards.items()
        for index in indices
    ]
    chunks += [Chunk("train", s, segmented=i in positions) for i, s in enumerate(train)]
    return chunks


# -- merging ----------------------------------------------------------------------------


def merge_tokenized(
    parts: Sequence[str | Path], output_dir: str | Path, move: bool = True
) -> dict[str, Any]:
    """Merge tokenized directories (same tokenizer) into one, renaming shards per part.

    Source indices are remapped to one shared ``source_ids`` list (each part numbers its
    own sources), so ``sources.npy`` files are rewritten; token and offset files are
    moved (``move``) or hard-linked, never copied.
    """
    out = Path(output_dir)
    if (out / MANIFEST).exists():
        raise FileExistsError(f"{out} already holds a merged manifest")
    manifests = [(Path(p), json.loads((Path(p) / MANIFEST).read_text("utf-8"))) for p in parts]
    if not manifests:
        raise ValueError("nothing to merge")
    first = manifests[0][1]
    if any(m["tokenizer"]["sha256"] != first["tokenizer"]["sha256"] for _, m in manifests):
        raise ValueError("parts were tokenized with different tokenizers")
    source_ids: list[str] = []
    for _, manifest in manifests:
        for source in manifest["source_ids"]:
            if source not in source_ids:
                source_ids.append(source)
    index = {source: i for i, source in enumerate(source_ids)}
    splits: dict[str, Any] = {s: {"documents": 0, "tokens": 0, "shards": []} for s in SPLITS}
    for part, (root, manifest) in enumerate(manifests):
        remap = np.asarray([index[s] for s in manifest["source_ids"]] or [0], dtype=np.int64)
        for split, record in manifest["splits"].items():
            target = out / split
            target.mkdir(parents=True, exist_ok=True)
            for shard in record["shards"]:
                name = f"{split}-p{part:04d}-{shard['name'].rsplit('-', 1)[-1]}"
                files: dict[str, Any] = {}
                for kind in ("tokens", "offsets"):
                    source = root / split / shard["files"][kind]["path"]
                    destination = target / f"{name}.{kind}.npy"
                    if move:
                        os.replace(source, destination)
                    else:
                        os.link(source, destination)
                    files[kind] = {
                        "path": destination.name,
                        "sha256": shard["files"][kind]["sha256"],
                    }
                old = np.load(root / split / shard["files"]["sources"]["path"])
                sources_path = target / f"{name}.sources.npy"
                np.save(sources_path, remap[old].astype(old.dtype, copy=False), allow_pickle=False)
                files["sources"] = {"path": sources_path.name, "sha256": file_sha256(sources_path)}
                splits[split]["shards"].append(dict(shard, name=name, files=files))
                splits[split]["documents"] += int(shard["documents"])
                splits[split]["tokens"] += int(shard["tokens"])
    merged = dict(
        first,
        created_at_utc=utc_now(),
        source_corpus={
            "corpus_version": "merged-parts",
            "parts": [m["source_corpus"] for _, m in manifests],
        },
        source_ids=source_ids,
        splits=splits,
    )
    shutil.copyfile(manifests[0][0] / "tokenizer.json", out / "tokenizer.json")
    (out / MANIFEST).write_text(json.dumps(merged, indent=2, ensure_ascii=False), "utf-8")
    return merged


# -- the pipeline -----------------------------------------------------------------------


class _StageError(RuntimeError):
    """A pipeline stage exited non-zero."""


def _run(command: list[str], log: Callable[[str], None], label: str) -> None:
    started = time.monotonic()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise _StageError(f"{label} failed ({result.returncode}):\n{tail}")
    log(f"{label} done in {time.monotonic() - started:.0f} s")


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "hamic.cli", *args]


def _fresh(directory: Path, marker: str) -> bool:
    """True when ``directory`` is finished; clears a partial one."""
    if (directory / marker).is_file():
        return True
    shutil.rmtree(directory, ignore_errors=True)
    return False


def build_proxy(
    plan: ProxyPlan,
    log: Callable[[str], None] = lambda line: print(line, flush=True),
    max_chunks: int | None = None,
    run: Callable[[list[str], Callable[[str], None], str], None] = _run,
    merge: bool = True,
) -> dict[str, Any]:
    """Run ``plan`` (resumable). ``max_chunks`` limits the run to a trial on a few chunks."""
    root = Path(plan.out)
    work = root / "work"
    manifest = json.loads((Path(plan.tokenized) / MANIFEST).read_text("utf-8"))
    chunks = select_shards(plan, len(manifest["splits"]["train"]["shards"]))
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    (root / "plan.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(
        json.dumps(
            {"plan": plan.__dict__, "chunks": [c.__dict__ for c in chunks], "at": utc_now()},
            indent=2,
        ),
        "utf-8",
    )
    log(f"{len(chunks)} chunks, {sum(c.segmented for c in chunks)} segmented")

    errors: list[BaseException] = []
    stop = threading.Event()
    text_on_disk = threading.Semaphore(plan.lookahead)
    to_tokenize: queue.Queue[Chunk | None] = queue.Queue()
    to_segment: dict[str, queue.Queue[Chunk | None]] = {
        a: queue.Queue() for a in plan.segmented_arms
    }
    pending: dict[str, set[str]] = {}
    lock = threading.Lock()

    def text_dir(chunk: Chunk) -> Path:
        return work / "text" / chunk.name

    def finished(chunk: Chunk, stage: str) -> None:
        with lock:
            left = pending[chunk.name]
            left.discard(stage)
            done = not left
        if done:
            shutil.rmtree(text_dir(chunk), ignore_errors=True)
            text_on_disk.release()
            log(f"{chunk.name}: text deleted")

    def guarded(target: Callable[[], None]) -> Callable[[], None]:
        def body() -> None:
            try:
                target()
            except BaseException as error:
                errors.append(error)
                stop.set()

        return body

    def decoder() -> None:
        try:
            decode_all()
        finally:  # always release the stages, also after a failure or a stop
            to_tokenize.put(None)
            for q in to_segment.values():
                q.put(None)

    def decode_all() -> None:
        for chunk in chunks:
            stages = {"tokenize"} | (
                {f"segment:{a}" for a in plan.segmented_arms} if chunk.segmented else set()
            )
            outputs_done = all(
                (work / "tok" / arm / chunk.name / MANIFEST).is_file() for arm in plan.full_arms
            ) and (
                not chunk.segmented
                or all(
                    (work / "tok" / arm / chunk.name / MANIFEST).is_file()
                    for arm in plan.segmented_arms
                )
            )
            if outputs_done:
                shutil.rmtree(text_dir(chunk), ignore_errors=True)
                continue
            while not text_on_disk.acquire(timeout=5):
                if stop.is_set():
                    return
            while shutil.disk_usage(root).free / 1e9 < plan.min_free_gb:
                log(f"waiting: less than {plan.min_free_gb} GB free on {root}")
                if stop.wait(60):
                    return
            with lock:
                pending[chunk.name] = set(stages)
            directory = text_dir(chunk)
            if not _fresh(directory, SAMPLE_MANIFEST):
                directory.parent.mkdir(parents=True, exist_ok=True)
                run(
                    _cli(
                        "corpus",
                        "sample-tokenized",
                        "--tokenized",
                        plan.tokenized,
                        "--store",
                        plan.store,
                        "--prefix",
                        plan.prefix,
                        "--out",
                        str(directory),
                        "--tokens",
                        "1",
                        "--split",
                        chunk.split,
                        "--shard-index",
                        str(chunk.index),
                        "--shard-documents",
                        str(plan.shard_documents),
                        "--lossy-ok",
                    ),
                    log,
                    f"{chunk.name}: decode",
                )
            if stop.is_set():
                return
            to_tokenize.put(chunk)
            if chunk.segmented:
                for arm in plan.segmented_arms:
                    to_segment[arm].put(chunk)

    def tokenizer_stage() -> None:
        while (chunk := to_tokenize.get()) is not None and not stop.is_set():
            for arm, tokenizer in plan.full_arms.items():
                out = work / "tok" / arm / chunk.name
                if not _fresh(out, MANIFEST):
                    run(
                        _cli(
                            "corpus",
                            "tokenize-samples",
                            "--sample",
                            str(text_dir(chunk)),
                            "--tokenizer",
                            tokenizer,
                            "--out",
                            str(out),
                        ),
                        log,
                        f"{chunk.name}: tokenize {arm}",
                    )
            finished(chunk, "tokenize")

    def segment_stage(arm: str) -> Callable[[], None]:
        setting = plan.segmented_arms[arm]

        def body() -> None:
            while (chunk := to_segment[arm].get()) is not None and not stop.is_set():
                out = work / "tok" / arm / chunk.name
                if not (out / MANIFEST).is_file():
                    segmented = work / "seg" / arm / chunk.name
                    if not (segmented / SAMPLE_MANIFEST).is_file():
                        run(
                            _cli(
                                "corpus",
                                "segment",
                                "--segmenter",
                                setting["segmenter"],
                                "--sample",
                                str(text_dir(chunk)),
                                "--out",
                                str(segmented),
                                "--workers",
                                str(setting.get("workers", plan.segment_workers)),
                            ),
                            log,
                            f"{chunk.name}: segment {arm}",
                        )
                    _fresh(out, MANIFEST)
                    run(
                        _cli(
                            "corpus",
                            "tokenize-samples",
                            "--sample",
                            str(segmented),
                            "--tokenizer",
                            setting["tokenizer"],
                            "--out",
                            str(out),
                        ),
                        log,
                        f"{chunk.name}: tokenize {arm}",
                    )
                    shutil.rmtree(segmented, ignore_errors=True)
                finished(chunk, f"segment:{arm}")

        return body

    def original_stage() -> None:
        if plan.original_arm is None:
            return
        _download_original(plan, manifest, chunks, root / "arms" / plan.original_arm, log, stop)

    threads = [threading.Thread(target=guarded(decoder), name="decode")]
    threads.append(threading.Thread(target=guarded(tokenizer_stage), name="tokenize"))
    threads += [
        threading.Thread(target=guarded(segment_stage(arm)), name=f"segment-{arm}")
        for arm in plan.segmented_arms
    ]
    threads.append(threading.Thread(target=guarded(original_stage), name="original"))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]

    result: dict[str, Any] = {"chunks": len(chunks)}
    if not merge:
        return result
    for arm in [*plan.full_arms, *plan.segmented_arms]:
        target = root / "arms" / arm
        if (target / MANIFEST).is_file():
            continue
        segmented_arm = arm in plan.segmented_arms
        parts = [work / "tok" / arm / c.name for c in chunks if c.segmented or not segmented_arm]
        merged = merge_tokenized(parts, target)
        result[arm] = {s: merged["splits"][s]["tokens"] for s in SPLITS}
        log(f"{arm}: merged {result[arm]}")
    return result


def _download_original(
    plan: ProxyPlan,
    manifest: dict[str, Any],
    chunks: Sequence[Chunk],
    target: Path,
    log: Callable[[str], None],
    stop: threading.Event,
) -> None:
    """The published T1b shards of ``chunks``, with a manifest limited to them."""
    from hamic.cli import _store

    if (target / MANIFEST).is_file():
        return
    store = _store(plan.store)
    remote_path = Path(plan.tokenized) / "remote_files.json"
    remote = json.loads(remote_path.read_text("utf-8")) if remote_path.is_file() else {}
    splits: dict[str, Any] = {s: {"documents": 0, "tokens": 0, "shards": []} for s in SPLITS}
    for chunk in chunks:
        if stop.is_set():
            return
        shard = manifest["splits"][chunk.split]["shards"][chunk.index]
        for entry in shard["files"].values():
            relative = f"{chunk.split}/{entry['path']}"
            destination = target / relative
            if destination.is_file() and file_sha256(destination) == entry["sha256"]:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            store.download(remote.get(relative, f"{plan.prefix}/{relative}"), destination)
            if file_sha256(destination) != entry["sha256"]:
                raise ValueError(f"checksum mismatch: {relative}")
        record = splits[chunk.split]
        record["shards"].append(shard)
        record["documents"] += int(shard["documents"])
        record["tokens"] += int(shard["tokens"])
    log(f"{plan.original_arm}: {sum(len(s['shards']) for s in splits.values())} original shards")
    subset = dict(manifest, created_at_utc=utc_now(), splits=splits)
    subset["source_corpus"] = dict(manifest["source_corpus"], subset_of=plan.prefix)
    shutil.copyfile(Path(plan.tokenized) / "tokenizer.json", target / "tokenizer.json")
    (target / MANIFEST).write_text(json.dumps(subset, indent=2, ensure_ascii=False), "utf-8")


def estimate(plan: ProxyPlan) -> dict[str, Any]:
    """Original T1b tokens of the selection (the 32K arms come out a few % lower)."""
    manifest = json.loads((Path(plan.tokenized) / MANIFEST).read_text("utf-8"))
    shards = manifest["splits"]["train"]["shards"]
    train = [c for c in select_shards(plan, len(shards)) if c.split == "train"]
    tokens = sum(int(shards[c.index]["tokens"]) for c in train)
    segmented = sum(int(shards[c.index]["tokens"]) for c in train if c.segmented)
    return {
        "train_shards": len(train),
        "train_tokens_t1b": tokens,
        "segmented_shards": sum(c.segmented for c in train),
        "segmented_tokens_t1b": segmented,
        "approx_gb_per_full_arm": round(tokens * 2 / 1e9, 1),
    }
