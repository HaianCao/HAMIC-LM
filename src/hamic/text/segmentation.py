"""Vietnamese word segmentation as a text transform, for the tokenizer ablation.

PhoBERT-style encoders read text whose multi-syllable words are joined by ``_``
(``Hà_Nội``). :func:`join_words` writes a segmenter's words back into the *original*
text: only the single spaces inside a word become ``_``, every other character stays, so
the result has the same length and character offsets as the input (answer spans and
entity offsets stay valid). If the segmenter changed the number of non-space characters
the text is returned unchanged (counted by :class:`SegmentStats`).

Segmenters are optional third-party tools, loaded only when used:

* ``underthesea`` (``pip install underthesea``; GPL-3.0): ``word_tokenize``.
* ``vncorenlp`` (``pip install py_vncorenlp`` and Java; VnCoreNLP's RDRSegmenter, used by
  PhoBERT): models and jar in ``$HAMIC_VNCORENLP_DIR`` (default ``data/work/vncorenlp``).
"""

from __future__ import annotations

import functools
import json
import os
import re
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

__all__ = ["SegmentStats", "join_words", "load_segmenter", "segment_sample", "segment_texts"]

Segmenter = Callable[[str], list[str]]
"""Text -> its words in order; a word's syllables joined by ``_`` or by spaces."""


@dataclass
class SegmentStats:
    """Counts of :func:`segment_texts`."""

    texts: int = 0
    lines: int = 0
    unchanged_mismatch: int = 0  # lines left as they were
    joined_spaces: int = 0


def join_words(text: str, words: Sequence[str]) -> str | None:
    """``text`` with the single spaces inside each of ``words`` replaced by ``_``.

    Words are aligned to ``text`` by their non-space characters in NFC, so decomposed input
    (NFD, which segmenters recompose) still aligns. Returns ``None`` when the counts differ
    (the segmenter rewrote characters), so the caller can keep ``text``.
    """
    pieces = [unicodedata.normalize("NFC", w).replace("_", " ").split() for w in words]
    # Each NFC character of text's non-space characters, as its span [start, end) in text.
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        start = i
        i += 1
        while i < len(text) and unicodedata.combining(text[i]):
            i += 1
        units = len(unicodedata.normalize("NFC", text[start:i]))
        starts += [start] * units
        ends += [i] * units
    if sum(len(s) for p in pieces for s in p) != len(starts):
        return None
    out = list(text)
    position = 0
    for syllables in pieces:
        for k, syllable in enumerate(syllables):
            if k:  # the gap between the previous syllable and this one
                gap, end = ends[position - 1], starts[position]
                if text[gap:end] == " ":
                    out[gap] = "_"
            position += len(syllable)
    return "".join(out)


def segment_texts(
    texts: Sequence[str], segmenter: Segmenter, stats: SegmentStats | None = None
) -> list[str]:
    """Segment each text line by line (see :func:`join_words`).

    Lines go to the segmenter one at a time, so a line it rewrote stays as it is without
    costing the rest of the document its segmentation.
    """
    out = []
    for text in texts:
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                joined = join_words(line, segmenter(line))
            except (UnicodeError, RuntimeError, ValueError):  # the line stays as it is
                joined = None
            if stats is not None:
                stats.lines += 1
                if joined is None:
                    stats.unchanged_mismatch += 1
                else:
                    stats.joined_spaces += joined.count("_") - line.count("_")
            if joined is not None:
                lines[i] = joined
        if stats is not None:
            stats.texts += 1
        out.append("\n".join(lines))
    return out


_PRIVATE_USE = "\ue000"
_PUNCTUATION_RUN = re.compile(r"([^\w\s])\1{3,}")


def _mask_astral(text: str) -> tuple[str, list[str]]:
    """``text`` with every character above U+FFFF replaced by U+E000, and those characters."""
    originals = [c for c in text if ord(c) > 0xFFFF]
    if not originals or _PRIVATE_USE in text:  # ambiguous: leave it to the caller's guard
        return text, []
    return "".join(_PRIVATE_USE if ord(c) > 0xFFFF else c for c in text), originals


def _unmask_astral(words: Sequence[str], originals: Sequence[str]) -> list[str]:
    """Put the masked characters back, in order (U+E000 in the input itself is kept)."""
    pending = iter(originals)
    return ["".join(next(pending, c) if c == _PRIVATE_USE else c for c in w) for w in words]


@functools.cache
def load_segmenter(name: str) -> Segmenter:
    """``"underthesea"`` or ``"vncorenlp"``, loaded once per process (one JVM per process)."""
    if name == "underthesea":
        from underthesea import word_tokenize

        def underthesea(text: str) -> list[str]:
            # underthesea's tokenizer regex backtracks exponentially on a long run of one
            # punctuation mark after a URL-like token ("x.com/calculator" + 40 dots never
            # finishes). Such runs are never part of a word: they stay whole, and the text
            # between them is segmented piece by piece.
            words: list[str] = []
            start = 0
            for run in _PUNCTUATION_RUN.finditer(text):
                if text[start : run.start()].strip():
                    words.extend(word_tokenize(text[start : run.start()]))
                words.append(run.group())
                start = run.end()
            if text[start:].strip():
                words.extend(word_tokenize(text[start:]))
            return words

        return underthesea
    if name == "vncorenlp":
        import py_vncorenlp

        folder = Path(os.environ.get("HAMIC_VNCORENLP_DIR", "data/work/vncorenlp")).resolve()
        here = os.getcwd()
        try:  # py_vncorenlp resolves its jar relative to the working directory
            model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(folder))
        finally:
            os.chdir(here)

        def vncorenlp(text: str) -> list[str]:
            # Java strings are UTF-16: VnCoreNLP can cut a character outside the Basic
            # Multilingual Plane (emoji, rare CJK) between its two halves, and the reply
            # then fails to decode. Each such character goes in as one private-use
            # character (same length) and is put back in the words afterwards.
            masked, originals = _mask_astral(text)
            words = [w for sentence in model.word_segment(masked) for w in sentence.split()]
            return _unmask_astral(words, originals) if originals else words

        return vncorenlp
    raise ValueError(f"Unknown segmenter {name!r}")


def _segment_file(task: tuple[str, str, str]) -> dict[str, Any]:
    from hamic.data import read_jsonl, write_jsonl
    from hamic.provenance import file_sha256

    source, target, name = task
    done = Path(target + ".stats.json")
    if done.is_file() and Path(target).is_file():  # finished by an earlier run
        return dict(json.loads(done.read_text(encoding="utf-8")), sha256=file_sha256(target))
    segmenter = load_segmenter(name)
    stats = SegmentStats()
    documents = list(read_jsonl(source))
    texts = segment_texts([d.text for d in documents], segmenter, stats)
    partial = target + ".partial.jsonl.gz"
    write_jsonl(partial, (replace(d, text=t) for d, t in zip(documents, texts, strict=True)))
    os.replace(partial, target)
    done.write_text(json.dumps(asdict(stats)), encoding="utf-8")
    return {"sha256": file_sha256(target), **asdict(stats)}


def segment_sample(
    sample_dir: str | Path, output_dir: str | Path, segmenter: str, workers: int = 4
) -> dict[str, Any]:
    """Copy a decoded sample (``sample_manifest.json`` + JSONL files) with segmented text.

    Each file is segmented in its own process; the manifest gets the new file hashes and
    a ``segmented`` record (segmenter, source manifest, counts). A rerun skips files that
    an interrupted run finished (each has a ``.stats.json`` beside it).
    """
    from hamic.provenance import file_sha256, utc_now

    root, out = Path(sample_dir), Path(output_dir)
    manifest = json.loads((root / "sample_manifest.json").read_text(encoding="utf-8"))
    tasks = [(str(root / f["path"]), str(out / f["path"]), segmenter) for f in manifest["files"]]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_segment_file, tasks))
    files = [dict(f, sha256=r["sha256"]) for f, r in zip(manifest["files"], results, strict=True)]
    totals = {
        k: sum(r[k] for r in results)
        for k in ("texts", "lines", "unchanged_mismatch", "joined_spaces")
    }
    new = dict(
        manifest,
        files=files,
        created_at_utc=utc_now(),
        segmented={
            "segmenter": segmenter,
            "source_manifest_sha256": file_sha256(root / "sample_manifest.json"),
            **totals,
        },
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_manifest.json").write_text(
        json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return new
