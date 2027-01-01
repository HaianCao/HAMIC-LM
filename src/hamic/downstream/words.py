"""Word-segmented task data, for encoders pretrained on segmented text (PhoBERT).

PhoBERT reads words whose syllables are joined by ``_`` (``Hà_Nội``), as produced by
VnCoreNLP's segmenter. Tasks that publish gold words (VLSP POS, dependency parsing) keep
them; NER and ABSA text is segmented with a ``Segmentation`` computed once (VnCoreNLP
runs in Java, outside this package) and stored as JSON.

Nothing about scoring changes: a word keeps the character span of its syllables, so nested
NER predictions are still scored on characters by the official rules. Syllable-tagged
tasks (PhoNER) keep their syllable gold next to the word rows, and word predictions are
expanded back to syllables (:func:`expand_word_tags`) before scoring, so every encoder is
scored against the same gold. An entity boundary inside a predicted word cannot be
recovered, as for any word-level system.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "Segmentation",
    "align_words",
    "build_segmentation",
    "expand_word_tags",
    "segment_task",
    "syllable_key",
]


def syllable_key(tokens: list[str]) -> str:
    """Key of a token row in a :class:`Segmentation`."""
    return " ".join(tokens)


@dataclass
class Segmentation:
    """Segmenter output: words per token row, segmented text per sentence.

    Attributes:
        groups: ``syllable_key(tokens)`` -> number of tokens in each word, in order.
        forms: ``syllable_key(tokens)`` -> each word as the segmenter wrote it (VnCoreNLP
            also normalizes tone-mark placement, as in PhoBERT's pretraining text).
        texts: original text -> segmented text, syllables of a word joined by ``_``.
    """

    groups: dict[str, list[int]] = field(default_factory=dict)
    forms: dict[str, list[str]] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        """Write gzipped JSON."""
        data = json.dumps(
            {"groups": self.groups, "forms": self.forms, "texts": self.texts}, ensure_ascii=False
        )
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(data)

    @classmethod
    def load(cls, path: str | Path) -> Segmentation:
        """Read what :meth:`save` wrote."""
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        return cls(groups=data["groups"], forms=data.get("forms", {}), texts=data["texts"])


def _length(word: str) -> int:
    # ``_`` joins syllables, except in a word made only of underscores (a literal "_").
    return len(word) if set(word) == {"_"} else len(word.replace("_", ""))


def align_words(tokens: list[str], words: list[str]) -> tuple[list[int], list[str]]:
    """Group consecutive ``tokens`` into the segmenter's ``words``.

    Alignment is by character counts, since the segmenter may rewrite characters without
    changing their number (tone-mark placement ``hóa`` -> ``hoá``). Each token joins the
    word holding its first character, so every group is made of whole tokens (a token the
    segmenter cut stays whole).

    Returns:
        The number of tokens in each group, and each group's form: the segmenter's word
        when the group is exactly one word, else the tokens joined by ``_``. If the
        character counts disagree, every token is its own group.
    """
    if sum(map(len, tokens)) != sum(map(_length, words)):
        return [1] * len(tokens), list(tokens)
    owner: list[int] = []
    starts: list[int] = []
    for index, word in enumerate(words):
        starts.append(len(owner))
        owner.extend([index] * _length(word))
    sizes: list[int] = []
    members: list[list[str]] = []
    first_char: list[int] = []
    position = 0
    previous = -1
    for token in tokens:
        held = owner[position]
        if held == previous:
            sizes[-1] += 1
            members[-1].append(token)
        else:
            sizes.append(1)
            members.append([token])
            first_char.append(position)
        previous = held
        position += len(token)
    forms = []
    for group, start in zip(members, first_char, strict=True):
        held = owner[start]
        whole = starts[held] == start and _length(words[held]) == sum(map(len, group))
        forms.append(words[held] if whole else _join(group))
    return sizes, forms


def _join(tokens: list[str]) -> str:
    return "_".join(" ".join(tokens).split())


def expand_word_tags(tags: list[str], sizes: list[int]) -> list[str]:
    """BIO tags of words, expanded to their syllables (``B-X`` then ``I-X``).

    ``tags`` may be shorter than ``sizes`` (words cut off by the length limit); the result
    then covers only the syllables of the tagged words.
    """
    out: list[str] = []
    for tag, size in zip(tags, sizes, strict=False):
        if tag.startswith("B-"):
            out.extend([tag] + ["I-" + tag[2:]] * (size - 1))
        else:
            out.extend([tag] * size)
    return out


def _word_tag(tags: list[str]) -> str:
    # The first B- tag if the word starts one inside, else the first syllable's tag.
    return next((t for t in tags if t.startswith("B-")), tags[0])


def _segment_row(
    row: dict[str, Any], sizes: list[int], forms: list[str] | None = None
) -> dict[str, Any]:
    out = dict(row)
    tokens, start = [], 0
    bounds = []
    for size in sizes:
        tokens.append(_join(row["tokens"][start : start + size]))
        bounds.append((start, start + size))
        start += size
    out["tokens"] = forms if forms is not None else tokens
    if "layers" in row:
        out["layers"] = [[_word_tag(layer[a:b]) for a, b in bounds] for layer in row["layers"]]
        out["tags"] = out["layers"][0]
    elif "tags" in row:
        out["tags"] = [_word_tag(row["tags"][a:b]) for a, b in bounds]
        # Kept so word-level predictions are scored on the original syllable gold.
        out["syllable_tags"] = list(row["tags"])
        out["word_sizes"] = list(sizes)
    if "offsets" in row:
        out["offsets"] = [(row["offsets"][a][0], row["offsets"][b - 1][1]) for a, b in bounds]
    return out


def build_segmentation(tasks: list[Any], segmenter: Callable[[str], list[str]]) -> Segmentation:
    """A length-preserving :class:`Segmentation` of every text in ``tasks`` (``TaskData``).

    For the tokenizer ablation (:mod:`hamic.text.segmentation`): the original characters
    stay and only spaces inside a word become ``_``, so offsets and answer spans hold.
    Syllable token rows (PhoNER, NER) get word groups; every text field gets its form.
    Rows whose tokens are already words (POS, DP) need nothing.
    """
    from hamic.text.segmentation import join_words

    result = Segmentation()
    for data in tasks:
        kind = data.spec.kind
        for rows in data.splits.values():
            for row in rows:
                if kind in ("nested", "token") and not any(" " in t for t in row["tokens"]):
                    key = syllable_key(row["tokens"])
                    if key in result.groups:
                        continue
                    joined = join_words(key, segmenter(key)) if key.strip() else None
                    result.groups[key] = (
                        [piece.count("_") + 1 for piece in joined.split(" ")]
                        if joined is not None and len(joined.split(" ")) <= len(row["tokens"])
                        else [1] * len(row["tokens"])
                    )
                    if sum(result.groups[key]) != len(row["tokens"]):
                        result.groups[key] = [1] * len(row["tokens"])
                for field_name in ("text", "text_b", "context", "question"):
                    text = row.get(field_name)
                    if isinstance(text, str) and text not in result.texts:
                        joined = join_words(text, segmenter(text)) if text.strip() else None
                        result.texts[text] = text if joined is None else joined
    return result


def segment_task(data: Any, segmentation: Segmentation | None = None) -> Any:
    """``data`` as a word-level encoder reads it (``TaskData`` in, ``TaskData`` out).

    * ``token``/``parse`` tasks whose tokens are already words (VLSP POS, dependency
      parsing): syllables of a word are joined by ``_``.
    * ``nested`` (NER): syllable tokens are grouped into the segmenter's words.
    * ``absa``/``sequence``/``pair``: texts are replaced by their segmented form.

    Raises:
        KeyError: A row or text is missing from ``segmentation``.
    """
    from hamic.downstream.tasks import TaskData

    kind = data.spec.kind
    splits: dict[str, list[dict[str, Any]]] = {}
    for role, rows in data.splits.items():
        out = []
        for row in rows:
            key = syllable_key(row["tokens"]) if "tokens" in row else ""
            if kind == "token" and segmentation and key in segmentation.groups:
                # Syllable tokens (PhoNER) grouped into the segmenter's words.
                out.append(
                    _segment_row(row, segmentation.groups[key], segmentation.forms.get(key))
                )
            elif kind in ("token", "parse"):
                out.append(dict(row, tokens=[_join([t]) for t in row["tokens"]]))
            elif kind == "qa":
                if segmentation is None:
                    raise KeyError("qa tasks need a segmentation")
                context = segmentation.texts[row["context"]]
                if len(context) != len(row["context"]):
                    raise ValueError("qa segmentation must keep the context's length")
                answers = [
                    dict(a, text=context[a["start"] : a["start"] + len(a["text"])])
                    for a in row["answers"]
                ]
                question = segmentation.texts.get(row["question"], row["question"])
                out.append(dict(row, context=context, question=question, answers=answers))
            elif kind == "nested":
                if segmentation is None:
                    raise KeyError("nested tasks need a segmentation")
                key = syllable_key(row["tokens"])
                out.append(
                    _segment_row(row, segmentation.groups[key], segmentation.forms.get(key))
                )
            elif kind in ("absa", "sequence", "pair"):
                if segmentation is None:
                    raise KeyError(f"{kind} tasks need a segmentation")
                new = dict(row, text=segmentation.texts[row["text"]])
                if "text_b" in row:
                    new["text_b"] = segmentation.texts[row["text_b"]]
                out.append(new)
            else:
                raise ValueError(f"No word segmentation for task kind {kind!r}")
        splits[role] = out
    return TaskData(data.spec, splits, data.labels)
