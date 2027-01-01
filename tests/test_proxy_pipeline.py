"""v2 proxy pipeline: selection, merge, and the stage flow with stub commands."""

from __future__ import annotations

import itertools
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from hamic.data.proxy_pipeline import (
    ProxyPlan,
    build_proxy,
    merge_tokenized,
    quantile_indices,
    select_shards,
)
from hamic.provenance import file_sha256


def test_quantile_indices_spread_and_bounds():
    assert quantile_indices(10, 1) == [0]
    assert quantile_indices(10, 10) == list(range(10))
    picked = quantile_indices(1596, 110)
    assert len(picked) == 110
    assert picked[0] == 0
    assert picked[-1] == 1595
    with pytest.raises(ValueError, match="selected must be"):
        quantile_indices(5, 6)


def _plan(tmp_path: Path, **over) -> ProxyPlan:
    values = dict(
        tokenized=str(tmp_path / "src"),
        store="local:x",
        prefix="p",
        out=str(tmp_path / "out"),
        train_shards=6,
        segmented_shards=2,
        full_arms={"visyl": "tokV", "generic": "tokG"},
        segmented_arms={"vnc": {"segmenter": "vncorenlp", "tokenizer": "tokS"}},
        original_arm=None,
        lookahead=2,
        min_free_gb=0.0,
    )
    values.update(over)
    return ProxyPlan(**values)


def test_select_shards_segmented_subset_is_spread(tmp_path):
    chunks = select_shards(_plan(tmp_path), 60)
    train = [c for c in chunks if c.split == "train"]
    assert [c.index for c in train] == quantile_indices(60, 6)
    assert [c.index for c in train if c.segmented] == [0, 59]
    assert [c.name for c in chunks[:2]] == ["validation-00000", "test-00000"]
    assert all(c.segmented for c in chunks[:2])  # every arm needs held-out data


def _tokenized(
    directory: Path, split: str, sources: list[str], docs: list[list[int]], src: list[int]
):
    target = directory / split
    target.mkdir(parents=True, exist_ok=True)
    tokens = np.asarray([t for d in docs for t in d], dtype=np.uint16)
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    np.cumsum([len(d) for d in docs], out=offsets[1:])
    files = {}
    for kind, array in (
        ("tokens", tokens),
        ("offsets", offsets),
        ("sources", np.asarray(src, np.int32)),
    ):
        path = target / f"{split}-00000.{kind}.npy"
        np.save(path, array, allow_pickle=False)
        files[kind] = {"path": path.name, "sha256": file_sha256(path)}
    manifest = {
        "tokenizer": {"name": "t", "sha256": "abc"},
        "source_corpus": {"corpus_version": "decoded-samples"},
        "source_ids": sources,
        "splits": {
            split: {
                "documents": len(docs),
                "tokens": int(tokens.size),
                "shards": [
                    {
                        "name": f"{split}-00000",
                        "documents": len(docs),
                        "tokens": int(tokens.size),
                        "files": files,
                    }
                ],
            }
        },
    }
    (directory / "tokenized_manifest.json").write_text(json.dumps(manifest), "utf-8")
    (directory / "tokenizer.json").write_text("{}", "utf-8")


def test_merge_remaps_sources_and_moves_files(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _tokenized(a, "train", ["wiki", "news"], [[1, 2], [3]], [1, 0])
    _tokenized(b, "train", ["social", "wiki"], [[4, 5, 6]], [1])
    _tokenized(tmp_path / "v", "validation", ["news"], [[7]], [0])
    merged = merge_tokenized([a, b, tmp_path / "v"], tmp_path / "m")
    assert merged["source_ids"] == ["wiki", "news", "social"]
    assert merged["splits"]["train"]["tokens"] == 6
    assert merged["splits"]["validation"]["documents"] == 1
    shards = merged["splits"]["train"]["shards"]
    second = np.load(tmp_path / "m" / "train" / shards[1]["files"]["sources"]["path"])
    assert second.tolist() == [0]  # "wiki" was 1 in part b, 0 in the merged list
    first = np.load(tmp_path / "m" / "train" / shards[0]["files"]["sources"]["path"])
    assert first.tolist() == [1, 0]
    assert not (a / "train" / "train-00000.tokens.npy").exists()  # moved, not copied
    tokens = np.load(tmp_path / "m" / "train" / shards[1]["files"]["tokens"]["path"])
    assert tokens.tolist() == [4, 5, 6]
    with pytest.raises(FileExistsError):
        merge_tokenized([a], tmp_path / "m")


def _source_manifest(tmp_path: Path, train: int = 60) -> None:
    src = tmp_path / "src"
    src.mkdir()
    shard = {"name": "s", "documents": 1, "tokens": 10, "files": {}}
    manifest = {
        "splits": {
            s: {"shards": [shard] * (train if s == "train" else 1)}
            for s in ("train", "validation", "test")
        }
    }
    (src / "tokenized_manifest.json").write_text(json.dumps(manifest), "utf-8")


class _Stub:
    """Fake CLI: writes the marker files each real stage would write."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[str] = []
        self.fail_on = fail_on
        self.lock = threading.Lock()
        self.max_text = 0

    def __call__(self, command, log, label):
        with self.lock:
            self.calls.append(label)
        if self.fail_on and self.fail_on in label:
            raise RuntimeError("stub failure")
        args = dict(itertools.pairwise(command))
        out = Path(args["--out"])
        out.mkdir(parents=True, exist_ok=True)
        if "sample-tokenized" in command or "segment" in command:
            (out / "sample_manifest.json").write_text("{}", "utf-8")
            texts = out.parents[0]
            with self.lock:
                if "sample-tokenized" in command:
                    self.max_text = max(self.max_text, len(list(texts.iterdir())))
        else:
            (out / "tokenized_manifest.json").write_text("{}", "utf-8")


def test_pipeline_runs_every_stage_once_and_cleans_text(tmp_path):
    _source_manifest(tmp_path)
    stub = _Stub()
    plan = _plan(tmp_path)
    build_proxy(plan, log=lambda _: None, run=stub, merge=False)
    chunks = 2 + 6
    assert sum("decode" in c for c in stub.calls) == chunks
    assert sum("tokenize visyl" in c for c in stub.calls) == chunks
    assert sum("segment vnc" in c for c in stub.calls) == 2 + 2  # held-out + 2 train
    assert sum("tokenize vnc" in c for c in stub.calls) == 4
    out = tmp_path / "out" / "work"
    assert not any((out / "text").iterdir())  # every chunk's text deleted
    assert not (out / "seg").exists() or not any((out / "seg" / "vnc").iterdir())
    assert stub.max_text <= plan.lookahead

    again = _Stub()
    build_proxy(plan, log=lambda _: None, run=again, merge=False)
    assert again.calls == []  # resumed: everything was done


def test_pipeline_stops_on_failure_and_resumes(tmp_path):
    _source_manifest(tmp_path)
    plan = _plan(tmp_path)
    with pytest.raises(RuntimeError):
        build_proxy(
            plan, log=lambda _: None, run=_Stub(fail_on="train-00059: segment"), merge=False
        )
    resumed = _Stub()
    build_proxy(plan, log=lambda _: None, run=resumed, merge=False)
    assert all("validation-00000" not in c for c in resumed.calls)  # finished chunks skipped
    assert any("segment vnc" in c for c in resumed.calls)


def test_pipeline_with_only_a_segmented_arm(tmp_path):
    _source_manifest(tmp_path)
    stub = _Stub()
    plan = _plan(tmp_path, full_arms={}, segmented_shards=6)
    build_proxy(plan, log=lambda _: None, run=stub, merge=False)
    assert sum("decode" in c for c in stub.calls) == 2 + 6
    assert sum("segment vnc" in c for c in stub.calls) == 2 + 6
    assert sum("tokenize vnc" in c for c in stub.calls) == 2 + 6
    assert not any((tmp_path / "out" / "work" / "text").iterdir())
    again = _Stub()
    build_proxy(plan, log=lambda _: None, run=again, merge=False)
    assert again.calls == []
