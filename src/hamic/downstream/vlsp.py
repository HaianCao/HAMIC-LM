"""VLSP downstream tasks, read straight from the official archives.

VLSP data is licensed for research use only and may not be redistributed, so it is never
uploaded anywhere: put the four archives, unchanged, in one folder (default
``data/downstream/vlsp``, or ``$HAMIC_VLSP_DIR``) and pass it to
:func:`hamic.downstream.load_task`.

* ``VLSP2013-POS-data.zip``: POS tagging with gold word segmentation (27k/870/2.1k
  sentences, the split PhoBERT reports).
* ``VLSP2021-NER-data.zip``: nested NER in MUC format (``<ENAMEX TYPE=...>``). One BIO
  layer per nesting level (three levels), scored with the official tool's rules (see
  :func:`hamic.downstream.metrics.vlsp_ner_scores`). The three "error fix" archives
  replace the originals of the same name. No dev set is published: 10% of training
  documents form it.
* ``VLSP-DP-2020.zip``: dependency parsing (10-column CoNLL-U). Train is every official
  training file as published, test is ``total-gold.txt`` (906 VTB and 217 VnExpress
  sentences, scored as the overview's "Total"), dev is 10% of train (by sentence text,
  so repeated sentences stay on one side).
* ``VLSP2018-SA-train-dev-test.zip``: aspect-based sentiment analysis, hotel and
  restaurant domains with their official train/dev/test files.
"""

from __future__ import annotations

import io
import itertools
import os
import re
import unicodedata
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "ARCHIVES",
    "NER_LEVELS",
    "NER_TYPES",
    "POLARITIES",
    "load_vlsp",
    "muc_rows",
    "ner_documents",
    "parse_absa",
    "parse_conll",
    "parse_muc_line",
    "parse_pos",
    "to_muc",
    "vlsp_dir",
]

DEFAULT_DIR = "data/downstream/vlsp"

ARCHIVES = {
    "pos": "VLSP2013-POS-data.zip",
    "ner": "VLSP2021-NER-data.zip",
    "dp": "VLSP-DP-2020.zip",
    "absa": "VLSP2018-SA-train-dev-test.zip",
}

POLARITIES = ("positive", "negative", "neutral")

# Entity types scored by the official VLSP-2021 tool (evaluate_by_NE_types.py). Other
# values found in the data (``TYPE="*"``) are annotation slips and are not entities.
NER_TYPES = frozenset(
    {
        "ADDRESS", "DATETIME", "DATETIME-DATE", "DATETIME-DATERANGE", "DATETIME-DURATION",
        "DATETIME-SET", "DATETIME-TIME", "DATETIME-TIMERANGE", "EMAIL", "EVENT", "EVENT-CUL",
        "EVENT-GAMESHOW", "EVENT-NATURAL", "EVENT-SPORT", "IP", "LOCATION", "LOCATION-GEO",
        "LOCATION-GPE", "LOCATION-STRUC", "MISCELLANEOUS", "ORGANIZATION", "ORGANIZATION-MED",
        "ORGANIZATION-SPORTS", "ORGANIZATION-STOCK", "PERSON", "PERSONTYPE", "PHONENUMBER",
        "PRODUCT", "PRODUCT-AWARD", "PRODUCT-COM", "PRODUCT-LEGAL", "QUANTITY", "QUANTITY-AGE",
        "QUANTITY-CUR", "QUANTITY-DIM", "QUANTITY-NUM", "QUANTITY-ORD", "QUANTITY-PER",
        "QUANTITY-TEM", "SKILL", "URL",
    }
)  # fmt: skip

# Nesting levels the NER tagger predicts. The test set has 16,679 outermost entities,
# 2,705 at level 1, 153 at level 2 and one at level 3.
NER_LEVELS = 3

# Long NER paragraphs are cut at sentence ends (outside entities) into pieces of at most
# this many tokens, so nothing is lost to the encoder's length limit.
NER_MAX_TOKENS = 128

# Archives inside VLSP2021-NER-data.zip, in the order they are applied (later wins).
_NER_TRAIN = ("NER/NER-Data-Muc.zip", "NER/Data-Muc-Addition.zip")
_NER_FIXES = (
    "NER/Update some error files/Muc-relabel.zip",  # 2021-10-12
    "NER/Update some error files/muc_fix.zip",  # 2021-10-30
    "NER/Update some error files/error-fixed.zip",  # 2021-11-03
)
_NER_TEST = "NER/Testing-Data/Gold.zip"

_DP_TRAIN = (
    "VTB_2996.txt",
    "VTB_400.txt",
    "HTB_1570.txt",
    "SA-Hotel-50.txt",
    "SA-Restaurant-50.txt",
    "DP-Package2.18.11.2020.txt",
)
_DP_TEST = "DataTestGoldDP2020/total-gold.txt"


def vlsp_dir(path: str | Path | None = None) -> Path:
    """The folder holding the VLSP archives: ``path``, ``$HAMIC_VLSP_DIR`` or the default."""
    return Path(path or os.environ.get("HAMIC_VLSP_DIR") or DEFAULT_DIR)


def _archive(root: Path, key: str) -> zipfile.ZipFile:
    path = root / ARCHIVES[key]
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. VLSP data is not downloadable: place the official archive "
            f"{ARCHIVES[key]} in {root} (or set HAMIC_VLSP_DIR / pass vlsp_dir)."
        )
    return zipfile.ZipFile(path)


def _text(data: bytes) -> str:
    return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def _inner(zf: zipfile.ZipFile, name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(zf.read(name)))


# -- POS ------------------------------------------------------------------------------


def parse_pos(text: str) -> list[dict[str, Any]]:
    """``word<TAB>tag`` lines, blank line between sentences; ``_`` joins syllables.

    Tokens are words with their syllables separated by spaces (gold segmentation).
    """
    rows: list[dict[str, Any]] = []
    tokens: list[str] = []
    tags: list[str] = []
    for line in [*text.split("\n"), ""]:
        if not line.strip():
            if tokens:
                rows.append({"tokens": tokens, "tags": tags})
                tokens, tags = [], []
            continue
        word, _, tag = line.strip().rpartition("\t")
        if not word:
            raise ValueError(f"POS line without a tag: {line!r}")
        tokens.append(" ".join(word.replace("_", " ").split()))
        tags.append(tag.strip())
    return rows


def _load_pos(root: Path) -> dict[str, list[dict[str, Any]]]:
    with _archive(root, "pos") as zf:
        splits = {}
        for role in ("train", "dev", "test"):
            (name,) = [n for n in zf.namelist() if f"_POS_{role}_" in n]
            splits[role] = parse_pos(_text(zf.read(name)))
    return splits


# -- NER ------------------------------------------------------------------------------

_ENAMEX = re.compile(r'<ENAMEX TYPE="([^"]*)">|</ENAMEX>')
_SENTENCE_END = frozenset(".!?;…")
# Zero-width characters left in a few documents; the tokenizer drops them, so a token
# starting with one would have no first sub-token.
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def parse_muc_line(line: str) -> tuple[str, list[tuple[int, int, str, int]]]:
    """Plain text of one MUC line and its entities ``(start, end, type, depth)``.

    Depth 0 is an outermost entity; spans are ordered by start, outer first. Unbalanced
    tags raise ``ValueError``.
    """
    plain: list[str] = []
    length = 0
    stack: list[tuple[int, str]] = []
    spans: list[tuple[int, int, str, int]] = []
    position = 0
    for match in _ENAMEX.finditer(line):
        piece = line[position : match.start()]
        plain.append(piece)
        length += len(piece)
        position = match.end()
        if match.group(1) is not None:
            stack.append((length, match.group(1).strip()))
        else:
            if not stack:
                raise ValueError(f"Closing ENAMEX without an opening one: {line[:120]!r}")
            start, kind = stack.pop()
            spans.append((start, length, kind, len(stack)))
    if stack:
        raise ValueError(f"Unclosed ENAMEX: {line[:120]!r}")
    plain.append(line[position:])
    return "".join(plain), sorted(spans, key=lambda s: (s[0], -s[1], s[3]))


def _is_punct(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def _tokenize(text: str, cuts: set[int]) -> list[tuple[int, int]]:
    """Whitespace tokens, split at entity boundaries; edge punctuation becomes its own token."""
    tokens: list[tuple[int, int]] = []
    for match in re.finditer(r"\S+", text):
        a, b = match.span()
        points = [a, *sorted(c for c in cuts if a < c < b), b]
        for s, e in itertools.pairwise(points):
            head = s
            while head < e and _is_punct(text[head]):
                tokens.append((head, head + 1))
                head += 1
            tail = e
            while tail > head and _is_punct(text[tail - 1]):
                tail -= 1
            if head < tail:
                tokens.append((head, tail))
            tokens.extend((i, i + 1) for i in range(max(head, tail), e))
    return tokens


def _bio(
    tokens: list[tuple[int, int]], spans: list[tuple[int, int, str, int]], level: int = 0
) -> list[str]:
    """BIO tags of the entities at nesting ``level`` (0: outermost)."""
    tags = ["O"] * len(tokens)
    for start, end, kind, depth in spans:
        if depth != level or kind not in NER_TYPES:
            continue
        inside = [i for i, (s, e) in enumerate(tokens) if s >= start and e <= end]
        for n, i in enumerate(inside):
            tags[i] = ("B-" if n == 0 else "I-") + kind
    return tags


def _pieces(tokens: list[str], tags: list[str], limit: int) -> Iterator[tuple[int, int]]:
    """Cut ``[0, len)`` at sentence ends outside entities into pieces of <= ``limit``."""
    segments, start = [], 0
    for i, token in enumerate(tokens):
        nxt = tags[i + 1] if i + 1 < len(tags) else "O"
        if token in _SENTENCE_END and not nxt.startswith("I-"):
            segments.append((start, i + 1))
            start = i + 1
    if start < len(tokens):
        segments.append((start, len(tokens)))
    # Segments still too long are cut at any token outside an entity.
    short: list[tuple[int, int]] = []
    for s, e in segments:
        while e - s > limit:
            cut = s + limit
            while cut > s + 1 and tags[cut].startswith("I-"):
                cut -= 1
            short.append((s, cut))
            s = cut
        short.append((s, e))
    piece_start, piece_end = short[0] if short else (0, 0)
    for s, e in short[1:]:
        if e - piece_start <= limit:
            piece_end = e
        else:
            yield piece_start, piece_end
            piece_start, piece_end = s, e
    if short:
        yield piece_start, piece_end


def muc_rows(
    text: str, doc: str, limit: int = NER_MAX_TOKENS, levels: int = NER_LEVELS
) -> list[dict[str, Any]]:
    """Token rows of one MUC document.

    Each row has ``tokens``, ``layers`` (BIO tags per nesting level, outermost first),
    ``tags`` (the outermost layer), ``offsets`` (character span of every token in its
    line), ``spans`` (every gold entity of the row, ``(start, end, type, depth)`` in line
    characters, deeper ones included), ``doc``/``line`` (where it comes from) and
    ``line_muc`` (the gold markup of the whole line, for official scoring).
    """
    rows = []
    for number, line in enumerate(_INVISIBLE.sub("", text).split("\n")):
        if not line.strip():
            continue
        plain, spans = parse_muc_line(line)
        cuts = {s for s, _, _, _ in spans} | {e for _, e, _, _ in spans}
        offsets = _tokenize(plain, cuts)
        tokens = [plain[s:e] for s, e in offsets]
        layers = [_bio(offsets, spans, level) for level in range(levels)]
        for s, e in _pieces(tokens, layers[0], limit):
            if s == e:
                continue
            start, end = offsets[s][0], offsets[e - 1][1]
            rows.append(
                {
                    "tokens": tokens[s:e],
                    "tags": layers[0][s:e],
                    "layers": [layer[s:e] for layer in layers],
                    "offsets": offsets[s:e],
                    "spans": [x for x in spans if x[0] >= start and x[1] <= end],
                    "doc": doc,
                    "line": number,
                    "line_muc": line,
                }
            )
    return rows


def to_muc(plain: str, spans: Sequence[tuple[int, int, str, int]]) -> str:
    """``plain`` with ``<ENAMEX TYPE="...">`` markup for well-nested ``spans``."""
    opens: dict[int, list[tuple[int, str]]] = {}
    closes: dict[int, list[int]] = {}
    for start, end, kind, depth in spans:
        opens.setdefault(start, []).append((depth, kind))
        closes.setdefault(end, []).append(depth)
    out: list[str] = []
    for i in range(len(plain) + 1):
        out.extend("</ENAMEX>" for _ in closes.get(i, []))
        out.extend(f'<ENAMEX TYPE="{kind}">' for _, kind in sorted(opens.get(i, [])))
        if i < len(plain):
            out.append(plain[i])
    return "".join(out)


def ner_documents(
    rows: Sequence[dict[str, Any]], predicted: Sequence[Sequence[tuple[int, int, str, int]]]
) -> tuple[list[str], list[str]]:
    """Predicted and gold MUC documents for official scoring.

    ``predicted`` holds each row's entities (line characters). Rows of one line are
    merged; documents are their lines joined by newlines, in order.
    """
    lines: dict[str, dict[int, tuple[str, list[tuple[int, int, str, int]]]]] = {}
    for row, entities in zip(rows, predicted, strict=True):
        doc = lines.setdefault(row["doc"], {})
        _, found = doc.setdefault(row["line"], (row["line_muc"], []))
        found.extend(entities)
    system, gold = [], []
    for name in sorted(lines):
        numbers = sorted(lines[name])
        gold.append("\n".join(lines[name][n][0] for n in numbers))
        system.append(
            "\n".join(
                to_muc(parse_muc_line(lines[name][n][0])[0], lines[name][n][1]) for n in numbers
            )
        )
    return system, gold


def _muc_files(zf: zipfile.ZipFile) -> dict[str, str]:
    return {
        name.rsplit("/", 1)[-1]: _text(zf.read(name))
        for name in zf.namelist()
        if name.endswith(".muc")
    }


def _load_ner(root: Path) -> dict[str, list[dict[str, Any]]]:
    with _archive(root, "ner") as zf:
        train: dict[str, str] = {}
        for name in _NER_TRAIN:
            files = _muc_files(_inner(zf, name))
            clash = set(files) & set(train)
            if clash:
                raise ValueError(f"Duplicate NER file names across archives: {sorted(clash)[:5]}")
            train.update(files)
        for name in _NER_FIXES:
            for base, text in _muc_files(_inner(zf, name)).items():
                if base in train:
                    train[base] = text
        test = _muc_files(_inner(zf, _NER_TEST))
    train_rows = [r for base in sorted(train) for r in muc_rows(train[base], base)]
    test_rows = [r for base in sorted(test) for r in muc_rows(test[base], base)]
    return {"train": train_rows, "test": test_rows}


# -- dependency parsing ---------------------------------------------------------------


def parse_conll(text: str) -> list[dict[str, Any]]:
    """Sentences of a 10-column CoNLL-U file: ``tokens`` (word forms), ``heads``, ``rels``.

    Comment lines and multi-word or empty-node lines (ids with ``-`` or ``.``) are skipped.
    """
    rows: list[dict[str, Any]] = []
    tokens: list[str] = []
    heads: list[int] = []
    rels: list[str] = []
    for line in [*text.split("\n"), ""]:
        if line.startswith("#"):
            continue
        if not line.strip():
            if tokens:
                rows.append({"tokens": tokens, "heads": heads, "rels": rels})
                tokens, heads, rels = [], [], []
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            raise ValueError(f"CoNLL-U line with {len(cols)} columns: {line!r}")
        if not cols[0].isdigit():
            continue
        if int(cols[0]) != len(tokens) + 1:
            raise ValueError(f"Non-consecutive CoNLL-U ids at {line!r}")
        tokens.append(" ".join(cols[1].split()))
        heads.append(int(cols[6]))
        rels.append(cols[7].strip())
    for row in rows:
        if any(h < 0 or h > len(row["tokens"]) for h in row["heads"]):
            raise ValueError(f"Head out of range in {' '.join(row['tokens'])[:80]!r}")
    return rows


def _load_dp(root: Path) -> dict[str, list[dict[str, Any]]]:
    with _archive(root, "dp") as zf:
        names = {n.split("DP-2020/", 1)[-1]: n for n in zf.namelist()}

        def read(name: str) -> list[dict[str, Any]]:
            return parse_conll(_text(zf.read(names[name])))

        # As in the shared task: every official training sentence, and the whole test set
        # (1,123 sentences, the "Total" column of the overview's Table 5).
        test = read(_DP_TEST)
        train = [row for name in _DP_TRAIN for row in read(f"TrainingData/{name}")]
    return {"train": train, "test": test}


# -- aspect-based sentiment -----------------------------------------------------------

_ASPECT = re.compile(r"\{\s*([^,{}]+?)\s*,\s*([^{}]+?)\s*\}")


def parse_absa(text: str) -> list[dict[str, Any]]:
    """``#id`` / sentence / ``{ASPECT#ATTRIBUTE, polarity}, ...`` blocks."""
    rows = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if len(lines) < 3 or not re.fullmatch(r"#\d+", lines[0]):
            raise ValueError(f"Malformed VLSP-2018 block: {block[:120]!r}")
        aspects: dict[str, str] = {}
        for aspect, polarity in _ASPECT.findall(lines[-1]):
            if polarity not in POLARITIES:
                raise ValueError(f"Unknown polarity {polarity!r} in {lines[0]}")
            aspects[aspect] = polarity
        rows.append({"text": " ".join(lines[1:-1]), "aspects": aspects})
    return rows


def _load_absa(root: Path, domain: str) -> dict[str, list[dict[str, Any]]]:
    with _archive(root, "absa") as zf:
        splits = {}
        for number, role in ((1, "train"), (2, "dev"), (3, "test")):
            (name,) = [
                n
                for n in zf.namelist()
                if f"/{number}-VLSP2018-SA-{domain.capitalize()}-{role}" in n
            ]
            splits[role] = parse_absa(_text(zf.read(name)))
    return splits


# -- entry point ----------------------------------------------------------------------


def load_vlsp(spec: Any, root: str | Path | None = None) -> Any:
    """Read one VLSP task (``spec.dataset`` names the archive key) as ``TaskData``."""
    from hamic.downstream.tasks import TaskData, _carve_dev

    base = vlsp_dir(root)
    key = spec.dataset
    if key == "pos":
        splits = _load_pos(base)
    elif key == "ner":
        splits = _load_ner(base)
        splits["train"], splits["dev"] = _carve_dev(splits["train"], "doc")
    elif key == "dp":
        splits = _load_dp(base)
        for row in splits["train"]:
            row["key"] = " ".join(row["tokens"])
        splits["train"], splits["dev"] = _carve_dev(splits["train"], "key")
        for rows in splits.values():
            for row in rows:
                row.pop("key", None)
    elif key == "absa":
        splits = _load_absa(base, spec.config)
    else:
        raise ValueError(f"Unknown VLSP dataset {key!r}")

    if spec.kind == "token":
        labels = sorted({t for row in splits["train"] for t in row["tags"]})
    elif spec.kind == "nested":
        labels = sorted({t for row in splits["train"] for layer in row["layers"] for t in layer})
    elif spec.kind == "parse":
        labels = sorted({r for row in splits["train"] for r in row["rels"]})
    else:  # absa: the domain's aspect inventory (a schema, the same in every split)
        labels = sorted({a for rows in splits.values() for row in rows for a in row["aspects"]})
    return TaskData(spec, splits, labels)
