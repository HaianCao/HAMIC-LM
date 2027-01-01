r"""PMI masking units mined on syllables and projected to any tokenizer.

:class:`~hamic.training.ngram_units.NgramUnits` mines n-grams of *token ids*, so each
tokenizer gets its own table: a word-segmented tokenizer (``bệnh_viện`` one token) mines
pairs of words, a syllable tokenizer pairs of syllables, and the two arms of a comparison
end up masking different stretches of text. This module removes that confound:

* the train text is decoded back to characters, and n-grams of 2 to ``max_n`` syllables
  are mined on it with the same statistics as :func:`~hamic.training.ngram_units.
  mine_pmi_ngrams` (minimum PMI over every split, document counts, extension test);
* a syllable is a run of letters (``[^\\W\\d_]+``); two syllables are neighbours when one
  space or one ``_`` separates them, so segmented text (``bệnh_viện``) and plain text
  (``bệnh viện``) give the same syllables. Keys are lowercased and tone placement is
  normalized (``hoà`` = ``hòa``);
* at masking time each row is decoded, listed n-grams are matched longest first without
  overlap, and **every token that overlaps a matched n-gram joins its unit**. A token
  that covers two n-grams merges them; a token that covers an n-gram only in part
  (``bệnh_viện`` under "viện Bạch") brings its whole text into the unit.

Decoded text is the same for every tokenizer of a comparison (their preparation is
length-preserving and the segmenters only turn spaces into ``_``), so with one shared
table (``pmi_source``) every arm masks the same kind of stretches of text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hamic.text.tone import normalize_tone_placement
from hamic.training.masking import _byte_alphabet, _units_from_starts
from hamic.training.ngram_units import TokenClasses, mine_pmi_ngrams

__all__ = [
    "SYLLABLE_RULES",
    "SyllableNgrams",
    "SyllableUnits",
    "mine_syllable_ngrams",
    "syllables",
    "token_bytes",
]

SYLLABLE_RULES = "letters-space-or-underscore-lower-tone-v1"
"""Version of the syllable rules; part of the mining cache key."""

MAX_SYLLABLES = 50_000
"""Syllable vocabulary of the miner (most frequent first); the rest never join a unit.
Keys pack ``max_n + 1`` ids in an ``int64``, which bounds the vocabulary at ~55K."""

_SYLLABLE = re.compile(r"[^\W\d_]+")
_JOINERS = (" ", "_")
_SEPARATOR = b"\x00"  # text of special tokens: never part of a syllable
_SEP_ID, _OOV_ID = 0, 1


def token_bytes(tokenizer_file: str | Path) -> list[bytes]:
    r"""Raw bytes of every id of a byte-level ``tokenizer.json`` (added tokens: ``\x00``)."""
    data = json.loads(Path(tokenizer_file).read_text(encoding="utf-8"))
    byte_of = {char: byte for byte, char in _byte_alphabet().items()}
    vocab: dict[str, int] = data["model"]["vocab"]
    pieces = [_SEPARATOR] * (max(vocab.values()) + 1)
    for piece, index in vocab.items():
        pieces[index] = bytes(byte_of[c] for c in piece if c in byte_of)
    for added in data.get("added_tokens", []):
        if added["id"] < len(pieces):
            pieces[added["id"]] = _SEPARATOR
    return pieces


def syllables(text: str) -> tuple[list[tuple[int, int]], list[str], list[bool]]:
    """Syllables of ``text``.

    Returns:
        Character spans, normalized keys (lowercase, tone placement normalized) and, for
        each syllable, whether the next one is its neighbour (one space or ``_`` apart).
    """
    spans = [m.span() for m in _SYLLABLE.finditer(text)]
    normalized = normalize_tone_placement(text)  # length-preserving
    keys = [normalized[a:b].lower() for a, b in spans]
    joined = [
        spans[i + 1][0] - spans[i][1] == 1 and text[spans[i][1]] in _JOINERS
        for i in range(len(spans) - 1)
    ]
    joined.append(False)
    return spans, keys, joined


@dataclass
class SyllableNgrams:
    """Mined n-grams of syllable keys, by length."""

    ngrams: dict[int, list[tuple[str, ...]]]

    def __len__(self) -> int:
        return sum(len(v) for v in self.ngrams.values())

    def save(self, path: str | Path) -> None:
        """Write JSON."""
        data = {
            "rules": SYLLABLE_RULES,
            "ngrams": {str(n): [list(g) for g in grams] for n, grams in self.ngrams.items()},
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SyllableNgrams:
        """Read what :meth:`save` wrote."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("rules") != SYLLABLE_RULES:
            raise ValueError(f"{path} was mined with other syllable rules")
        return cls({int(n): [tuple(g) for g in grams] for n, grams in data["ngrams"].items()})


def _decode(ids: np.ndarray[Any, Any], pieces: Sequence[bytes]) -> str:
    return b"".join([pieces[i] for i in ids.tolist()]).decode("utf-8", "replace")


def mine_syllable_ngrams(
    documents: Iterable[np.ndarray[Any, Any]],
    pieces: Sequence[bytes],
    special_ids: Iterable[int],
    max_n: int = 3,
    max_tokens: int = 100_000_000,
    min_count: int = 50,
    min_doc_count: int = 5,
    min_pmi: float = 3.0,
    max_units: int = 200_000,
    discount_k: float = 0.0,
    max_extension_share: float = 0.6,
) -> SyllableNgrams:
    """Mine cohesive syllable n-grams from the decoded text of tokenized documents.

    Args:
        documents: Token ids per document, read until ``max_tokens`` tokens are seen.
        pieces: Bytes of every token id (:func:`token_bytes`).
        special_ids: Ids whose text is never part of a syllable.
        max_n: Longest n-gram (2 or 3).
        max_tokens: Tokens read (not syllables).
        min_count: Fewest occurrences of a kept n-gram.
        min_doc_count: Fewest distinct documents containing a kept n-gram.
        min_pmi: Lowest minimum-over-splits PMI (nats) of a kept n-gram.
        max_units: Most n-grams kept over all lengths, best score first.
        discount_k: Ranking uses ``PMI * count / (count + k)`` when positive.
        max_extension_share: Drop an n-gram when one neighbour follows it in at least this
            share of its occurrences (``1.0`` disables the test).

    The statistics are those of :func:`~hamic.training.ngram_units.mine_pmi_ngrams`, run on
    syllable ids (the :data:`MAX_SYLLABLES` most frequent keys).
    """
    pieces = list(pieces)
    for special in special_ids:
        pieces[special] = _SEPARATOR
    index: dict[str, int] = {}
    streams: list[np.ndarray[Any, Any]] = []
    seen = 0
    for document in documents:
        ids = np.asarray(document)
        if ids.size == 0:
            continue
        _, keys, joined = syllables(_decode(ids, pieces))
        stream: list[int] = []
        for key, next_joined in zip(keys, joined, strict=True):
            stream.append(index.setdefault(key, len(index)))
            if not next_joined:
                stream.append(-1)
        streams.append(np.asarray(stream, dtype=np.int64))
        seen += ids.size
        if seen >= max_tokens:
            break
    if not index:
        return SyllableNgrams({n: [] for n in range(2, max_n + 1)})
    counts = np.zeros(len(index), dtype=np.int64)
    for ids_of_doc in streams:
        counts += np.bincount(ids_of_doc[ids_of_doc >= 0], minlength=len(index))
    order = np.argsort(-counts, kind="stable")[: MAX_SYLLABLES - 2]
    remap = np.full(len(index) + 1, _OOV_ID, dtype=np.int64)  # last slot: separator
    remap[order] = np.arange(2, order.size + 2)
    remap[-1] = _SEP_ID
    vocab_size = order.size + 2
    flags = np.arange(vocab_size) >= 2
    classes = TokenClasses(word=flags, spaced=np.ones(vocab_size, dtype=bool), alpha=flags)
    tables = mine_pmi_ngrams(
        (remap[s] for s in streams),  # -1 indexes the separator slot
        vocab_size,
        special_ids=(_SEP_ID, _OOV_ID),
        classes=classes,
        max_n=max_n,
        max_tokens=2**62,
        min_count=min_count,
        min_doc_count=min_doc_count,
        min_pmi=min_pmi,
        max_units=max_units,
        discount_k=discount_k,
        max_extension_share=max_extension_share,
    )
    names = [""] * vocab_size
    for key, old in index.items():
        new = int(remap[old])
        if new >= 2:
            names[new] = key
    return SyllableNgrams(
        {
            n: [tuple(names[i] for i in tables.decode(n, int(k))) for k in keys]
            for n, keys in tables.tables.items()
        }
    )


def _char_byte_starts(text: str) -> np.ndarray[Any, Any]:
    """Byte offset of every character of surrogate-escaped UTF-8 text, plus the end."""
    codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
    lengths = np.where(
        codes < 0x80,
        1,
        np.where(
            codes < 0x800,
            2,
            np.where((codes >= 0xDC80) & (codes <= 0xDCFF), 1, np.where(codes < 0x10000, 3, 4)),
        ),
    )
    starts = np.zeros(codes.size + 1, dtype=np.int64)
    np.cumsum(lengths, out=starts[1:])
    return starts


class SyllableUnits:
    """Selection units from syllable n-grams (see the module docstring).

    Args:
        table: Mined n-grams.
        pieces: Bytes of every token id of this run's tokenizer (:func:`token_bytes`).
        special_ids: Ids that never join a unit.
        keep: Probability that each matched n-gram is masked as one unit (else its tokens
            stay separate units), as ``pmi_unit_share``.
    """

    def __init__(
        self,
        table: SyllableNgrams,
        pieces: Sequence[bytes],
        special_ids: Iterable[int],
        keep: float = 1.0,
    ) -> None:
        if not 0 < keep <= 1:
            raise ValueError("keep must be in (0, 1]")
        self.pieces = list(pieces)
        for special in special_ids:
            self.pieces[special] = _SEPARATOR
        self.lengths = np.array([len(p) for p in self.pieces], dtype=np.int64)
        self.keep = keep
        self.max_n = max(table.ngrams, default=1)
        words = sorted({w for grams in table.ngrams.values() for g in grams for w in g})
        self.vocab = {w: i for i, w in enumerate(words)}
        self.grams = {
            n: {tuple(self.vocab[w] for w in g) for g in grams}
            for n, grams in table.ngrams.items()
        }

    def matches(self, ids: Sequence[int]) -> list[tuple[int, int]]:
        """Byte spans of the n-grams matched in one row of ids, longest first."""
        row = np.asarray(ids, dtype=np.int64)
        raw = b"".join([self.pieces[i] for i in row.tolist()])
        text = raw.decode("utf-8", "surrogateescape")
        spans, keys, joined = syllables(text)
        count = len(spans)
        if count < 2:
            return []
        get = self.vocab.get
        codes = [get(k, -1) for k in keys]  # -1 is in no n-gram
        bigrams = self.grams.get(2, set())
        trigrams = self.grams.get(3, set()) if self.max_n >= 3 else set()
        found: list[tuple[int, int]] = []
        i = 0
        last = count - 1
        while i < last:
            if not joined[i]:
                i += 1
                continue
            if (
                trigrams
                and i + 2 <= last
                and joined[i + 1]
                and (codes[i], codes[i + 1], codes[i + 2]) in trigrams
            ):
                found.append((spans[i][0], spans[i + 2][1]))
                i += 3
                continue
            if (codes[i], codes[i + 1]) in bigrams:
                found.append((spans[i][0], spans[i + 1][1]))
                i += 2
                continue
            i += 1
        if not found:
            return []
        char_bytes = _char_byte_starts(text)
        return [(int(char_bytes[a]), int(char_bytes[b])) for a, b in found]

    def __call__(self, ids: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """A token starts a new unit unless it overlaps the same kept n-gram as the last."""
        rows = ids.long().cpu().numpy()
        starts = np.ones(rows.shape, dtype=bool)
        found = [self.matches(row) for row in rows]
        total = sum(len(f) for f in found)
        if total:
            kept = (torch.rand(total, generator=generator) < self.keep).numpy()
            ends = np.cumsum(self.lengths[rows], axis=1)  # exclusive byte end of each token
            offset = 0
            for r, spans in enumerate(found):
                if not spans:
                    continue
                mask = kept[offset : offset + len(spans)]
                offset += len(spans)
                bounds = np.asarray(spans, dtype=np.int64)[mask]
                if bounds.size == 0:
                    continue
                first = np.searchsorted(ends[r], bounds[:, 0], side="right")
                last = np.searchsorted(ends[r], bounds[:, 1] - 1, side="right")
                for a, b in zip(first.tolist(), last.tolist(), strict=True):
                    starts[r, a + 1 : b + 1] = False
        return _units_from_starts(torch.from_numpy(starts))
