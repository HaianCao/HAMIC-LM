import json
from pathlib import Path

import numpy as np
import pytest

from hamic.data import (
    CorpusPipeline,
    Document,
    JsonlSource,
    NormalizeStage,
    SourceRecord,
    SourceRegistry,
    SourceStatus,
    SplitConfig,
    SplitStage,
    TokenizedCorpus,
    tokenize_corpus,
    write_jsonl,
)
from hamic.tokenization import TokenizerKind
from tests.conftest import VIETNAMESE_SENTENCES


@pytest.fixture
def frozen_corpus(tmp_path: Path) -> Path:
    import datetime as dt

    texts = [" ".join(VIETNAMESE_SENTENCES[i:] + VIETNAMESE_SENTENCES[:i]) * 2 for i in range(8)]
    texts += [t + f" Phiên bản số {n}." for n, t in enumerate(texts * 4)]
    source = tmp_path / "src.jsonl"
    write_jsonl(source, [Document(f"d{i}", t, "s") for i, t in enumerate(texts)])
    record = SourceRecord(
        source_id="s",
        publisher="test",
        location="local",
        revision="v1",
        license="CC-BY-SA-4.0",
        status=SourceStatus.APPROVED_RESEARCH,
        reviewer="HAMIC",
        reviewed_on=dt.date(2026, 11, 15),
        pii_risk="low",
    )
    out = tmp_path / "corpus"
    # No dedup here: the fixture texts are deliberately similar, and this test is about
    # tokenization, not cleaning.
    stages = [NormalizeStage(), SplitStage(SplitConfig(validation=0.2, test=0.2))]
    CorpusPipeline(SourceRegistry({"s": record}), stages=stages).run(
        [JsonlSource("s", [source])], out, "t"
    )
    return out


def test_tokenized_shards_roundtrip(tmp_path, frozen_corpus, exported_tokenizers):
    from tokenizers import Tokenizer

    tok_dir = exported_tokenizers[TokenizerKind.ENCODER]
    out = tmp_path / "tokens"
    manifest = tokenize_corpus(frozen_corpus, tok_dir, out, shard_tokens=500)

    assert manifest["dtype"] == "uint16"
    assert manifest["special_tokens_added"] is False
    train = manifest["splits"]["train"]
    assert len(train["shards"]) > 1  # small shard size forces rotation

    corpus = TokenizedCorpus(out, verify=True)
    tokenizer = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    texts = []
    source = json.loads((frozen_corpus / "manifest.json").read_text(encoding="utf-8"))
    from hamic.data import read_jsonl

    for f in source["splits"]["train"]["files"]:
        texts += [d.text for d in read_jsonl(frozen_corpus / f["path"])]
    stored = list(corpus.documents("train"))
    assert len(stored) == len(texts) == train["documents"]
    for ids, text in zip(stored, texts, strict=True):
        assert ids.tolist() == tokenizer.encode(text, add_special_tokens=False).ids
    assert sum(len(d) for d in stored) == train["tokens"]
    lengths = corpus.token_byte_lengths()
    for ids, text in zip(stored, texts, strict=True):
        assert int(lengths[ids].sum()) == len(text.encode("utf-8")) + 1  # + prefix space
    assert lengths[:5].sum() == 0  # special tokens decode to no bytes


def test_tokenized_corpus_detects_tampering(tmp_path, frozen_corpus, exported_tokenizers):
    out = tmp_path / "tokens"
    manifest = tokenize_corpus(frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out)
    assert manifest["tokenizer"]["text_preparation"]["lookalikes"]["name"] == "confusables.yaml"
    shard = manifest["splits"]["train"]["shards"][0]["files"]["tokens"]["path"]
    np.save(out / "train" / shard, np.zeros(3, dtype=np.uint16))
    with pytest.raises(ValueError, match="Checksum"):
        TokenizedCorpus(out, verify=True)
    (out / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        TokenizedCorpus(out).token_byte_lengths()
    with pytest.raises(FileExistsError):
        tokenize_corpus(frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out)


def test_large_vocab_uses_uint32():
    from hamic.data.tokenized import _dtype_for

    assert _dtype_for(65536) == np.uint16
    assert _dtype_for(65537) == np.uint32


def test_publish_and_fetch_roundtrip(tmp_path, frozen_corpus, exported_tokenizers):
    from hamic.checkpoint import LocalObjectStore
    from hamic.data import fetch_tokenized, publish_tokenized

    out = tmp_path / "tokens"
    tokenize_corpus(frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out)
    store = LocalObjectStore(tmp_path / "store")
    with pytest.raises(FileNotFoundError):
        fetch_tokenized(store, "tokenized/x", tmp_path / "missing")
    count = publish_tokenized(out, store, "tokenized/t/tok")
    assert "tokenized/t/tok/tokenizer.json" in store.list_files("tokenized/t/tok")
    assert count == len(store.list_files("tokenized/t/tok"))

    local = tmp_path / "fetched"
    fetched = fetch_tokenized(store, "tokenized/t/tok", local)
    assert (
        next(fetched.documents("train")).tolist()
        == next(TokenizedCorpus(out).documents("train")).tolist()
    )
    assert fetched.token_byte_lengths().sum() > 0
    # A corrupt local copy is replaced on the next fetch.
    shard = next((local / "train").glob("*.tokens.npy"))
    np.save(shard, np.zeros(3, dtype=np.uint16))
    fetch_tokenized(store, "tokenized/t/tok", local)
    TokenizedCorpus(local, verify=True)


def test_sample_published_tokenized_roundtrips_to_text(
    tmp_path, frozen_corpus, exported_tokenizers
):
    from hamic.checkpoint import LocalObjectStore
    from hamic.data import publish_tokenized, read_jsonl, sample_published_tokenized

    out = tmp_path / "tokens"
    manifest = tokenize_corpus(
        frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out, shard_tokens=500
    )
    store = LocalObjectStore(tmp_path / "store")
    prefix = "tokenized/t/tok"
    publish_tokenized(out, store, prefix)
    sample = sample_published_tokenized(
        out,
        store,
        prefix,
        tmp_path / "sample",
        target_tokens=manifest["splits"]["train"]["tokens"] // 2,
        source_weights={"s": 2.0},
        shard_documents=5,
        batch_size=3,
    )
    documents = [
        document
        for entry in sample["files"]
        for document in read_jsonl(tmp_path / "sample" / entry["path"])
    ]
    assert sample["selection"]["roundtrip_checked"] is True
    assert sample["selection"]["covered_tokens"] > 0
    assert len(documents) == sample["documents"]
    assert all(document.source_id == "s" for document in documents)
    assert not any((tmp_path / "sample").glob("hamic-token-sample-*"))

    explicit = sample_published_tokenized(
        out,
        store,
        prefix,
        tmp_path / "explicit",
        target_tokens=1,
        shard_indices=[0],
    )
    assert explicit["selection"]["method"] == "explicit-shard-indices-v1"
    assert [item["index"] for item in explicit["selected_shards"]] == [0]

    heldout = sample_published_tokenized(
        out,
        store,
        prefix,
        tmp_path / "heldout",
        target_tokens=1,
        shard_indices=[0],
        split="validation",
    )
    assert heldout["split"] == "validation"


def test_retokenize_published_matches_direct_tokenization(
    tmp_path, frozen_corpus, exported_tokenizers, tiny_spec, corpus
):
    import dataclasses

    from hamic.checkpoint import LocalObjectStore
    from hamic.data import publish_tokenized, retokenize_published
    from hamic.tokenization import export_tokenizer, train_tokenizer

    old_dir = exported_tokenizers[TokenizerKind.ENCODER]
    old = tmp_path / "old"
    tokenize_corpus(frozen_corpus, old_dir, old, shard_tokens=400)
    store = LocalObjectStore(tmp_path / "store")
    publish_tokenized(old, store, "tokenized/t/old")
    spec = dataclasses.replace(tiny_spec, name="new-bbpe", vocab_size=1500)
    new_dir = export_tokenizer(
        train_tokenizer(spec, corpus, strict_vocab_size=False),
        spec,
        tmp_path / "new",
        TokenizerKind.ENCODER,
    )
    direct = tmp_path / "direct"
    tokenize_corpus(frozen_corpus, new_dir, direct)

    work = tmp_path / "work"
    partial = retokenize_published(
        old,
        store,
        "tokenized/t/old",
        new_dir,
        work,
        "tokenized/t/new",
        workers=1,
        batch_size=3,
        push_every=2,
        max_shards=2,
        check_every=1,
    )
    assert partial["finished"] is False
    assert partial["shards_done"] == 2
    result = retokenize_published(  # resumes after the two finished shards
        old,
        store,
        "tokenized/t/old",
        new_dir,
        work,
        "tokenized/t/new",
        workers=2,
        batch_size=3,
        push_every=2,
    )
    assert result["tokenizer"]["name"] == "new-bbpe"
    assert not list((work / "train").glob("*.npy"))  # uploaded, then removed locally
    fetched = TokenizedCorpus(tmp_path / "store" / "tokenized/t/new", verify=True)
    for split in ("train", "validation", "test"):
        got = [d.tolist() for d in fetched.documents(split)]
        want = [d.tolist() for d in TokenizedCorpus(direct).documents(split)]
        assert got == want, split
        old_sources = [s.sources.tolist() for s in TokenizedCorpus(old).shards(split)]
        assert [s.sources.tolist() for s in fetched.shards(split)] == old_sources


def _mapped_documents(corpus: TokenizedCorpus, split: str) -> list[np.ndarray]:
    """Documents the way 411d3ad read them: slices of memory-mapped arrays."""
    out = []
    for shard in corpus.manifest["splits"][split]["shards"]:
        base = corpus.directory / split
        tokens = np.load(base / shard["files"]["tokens"]["path"], mmap_mode="r")
        offsets = np.load(base / shard["files"]["offsets"]["path"], mmap_mode="r")
        out += [np.array(tokens[offsets[i] : offsets[i + 1]]) for i in range(offsets.size - 1)]
    return out


def test_positioned_reads_match_memory_map(tmp_path, frozen_corpus, exported_tokenizers):
    out = tmp_path / "tokens"
    tokenize_corpus(
        frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out, shard_tokens=300
    )
    corpus = TokenizedCorpus(out)
    for split in ("train", "validation", "test"):
        want = _mapped_documents(corpus, split)
        by_index = [s.document(i) for s in corpus.shards(split) for i in range(len(s))]
        streamed = list(corpus.documents(split))
        small_chunks = [d for s in corpus.shards(split) for d in s.iter_documents(chunk_tokens=7)]
        for got in (by_index, streamed, small_chunks):
            assert len(got) == len(want)
            for a, b in zip(got, want, strict=True):
                assert a.dtype == b.dtype == np.uint16
                assert np.array_equal(a, b)
    shard = next(corpus.shards("train"))
    assert np.array_equal(shard.tokens, np.load(shard._tokens.path))
    with pytest.raises(IndexError):
        shard.document(len(shard))
    with pytest.raises(IndexError):
        shard.document(-1)


def test_packed_batches_unchanged_by_positioned_reads(
    tmp_path, frozen_corpus, exported_tokenizers, monkeypatch
):
    from hamic.data import tokenized as module
    from hamic.training import PackedBatches

    out = tmp_path / "tokens"
    tokenize_corpus(
        frozen_corpus, exported_tokenizers[TokenizerKind.ENCODER], out, shard_tokens=300
    )
    corpus = TokenizedCorpus(out)
    batches = PackedBatches(corpus, "train", 32, 3, bos_id=0, eos_id=2, seed=5)
    got = [batches.next_batch().clone() for _ in range(40)]  # several epochs

    class MappedShard:  # the 411d3ad shard: document = slice of the memory maps
        def __init__(self, tokens_path, offsets_path, sources=None):
            self.tokens = np.load(tokens_path, mmap_mode="r")
            self.offsets = np.load(offsets_path, mmap_mode="r")
            self.sources = sources

        def __len__(self):
            return int(self.offsets.size - 1)

        def document(self, index):
            return self.tokens[self.offsets[index] : self.offsets[index + 1]]

    monkeypatch.setattr(module, "TokenizedShard", MappedShard)
    reference = PackedBatches(corpus, "train", 32, 3, bos_id=0, eos_id=2, seed=5)
    for a in got:
        assert np.array_equal(a.numpy(), reference.next_batch().numpy())


def test_positioned_reads_retry_and_fail_loudly(tmp_path, monkeypatch):
    from hamic.data import tokenized as module

    path = tmp_path / "v.npy"
    np.save(path, np.arange(100, dtype=np.uint16))
    vector = module._NpyVector(path)
    monkeypatch.setattr(module, "READ_RETRY_SECONDS", 0.0)
    real = module._OPEN_FILES.read
    failures = {"left": 2}

    def flaky(*args):
        if failures["left"]:
            failures["left"] -= 1
            raise OSError(5, "Input/output error")
        return real(*args)

    monkeypatch.setattr(module._OPEN_FILES, "read", flaky)
    assert vector.read(10, 13).tolist() == [10, 11, 12]  # two failures, then success
    failures["left"] = module.READ_ATTEMPTS
    with pytest.raises(OSError, match="failed 5 times"):
        vector.read(0, 1)
    monkeypatch.setattr(module._OPEN_FILES, "read", real)

    truncated = tmp_path / "t.npy"
    truncated.write_bytes(path.read_bytes()[:-20])  # header still says 100 elements
    with pytest.raises(OSError, match="short read"):
        module._NpyVector(truncated).read(90, 100)
    with pytest.raises(IndexError):
        vector.read(99, 101)
    assert vector.read(5, 5).size == 0
    np.save(tmp_path / "m.npy", np.zeros((2, 2), dtype=np.uint16))
    with pytest.raises(ValueError, match="1-D"):
        module._NpyVector(tmp_path / "m.npy")


@pytest.mark.skipif(not hasattr(__import__("os"), "pread"), reason="POSIX handle cache only")
def test_open_file_limit(tmp_path):
    from hamic.data.tokenized import _OpenFiles

    files = _OpenFiles(limit=2)
    paths = []
    for i in range(5):
        paths.append(tmp_path / f"{i}.bin")
        paths[-1].write_bytes(bytes([i]) * 8)
    for _ in range(3):
        for i, p in enumerate(paths):
            assert files.read(p, 4, 2) == bytes([i]) * 4
            assert len(files._files) <= 2
    assert files.read(paths[0], 100, 6) == bytes([0]) * 2  # end of file: fewer bytes
    files.discard(paths[0])
    assert paths[0] not in files._files
