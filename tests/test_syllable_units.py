"""PMI units mined on syllables and projected to syllable and word-segmented tokenizers."""

import numpy as np
import pytest
import torch

from hamic.training.syllable_units import (
    SyllableNgrams,
    SyllableUnits,
    mine_syllable_ngrams,
    syllables,
)

# Id 0 is a special token; the rest are byte pieces with GPT-2 style leading spaces.
WORDS = [
    " bệnh",
    " viện",
    " Bạch",
    " Mai",
    " tiếp",
    " nhận",
    " bệnh_viện",
    " Bạch_Mai",
    " tiếp_nhận",
    " mach",
    "ine",
    ".",
    " hôm",
    " nay",
    " trời",
    " đẹp",
    " hoà",
    " Hòa",
]
PIECES = [b"\x00"] + [w.encode("utf-8") for w in WORDS]
ID = {w.strip(): i + 1 for i, w in enumerate(WORDS)}


def ids(*words: str) -> list[int]:
    return [ID[w] for w in words]


def units(table: dict[int, list[tuple[str, ...]]], row: list[int], keep: float = 1.0):
    unit = SyllableUnits(SyllableNgrams(table), PIECES, special_ids=[0], keep=keep)
    return unit(torch.tensor([row]), torch.Generator().manual_seed(0))[0].tolist()


def test_syllables_treat_underscore_as_space_and_normalize_keys():
    spans, keys, joined = syllables("Bệnh_viện Bạch Mai, hoà")
    assert keys == ["bệnh", "viện", "bạch", "mai", "hòa"]
    assert joined == [True, True, True, False, False]  # the comma breaks the chain
    assert spans[1] == (5, 9)


def test_units_mask_the_same_text_in_every_tokenizer():
    table = {2: [("bạch", "mai")]}
    syllable_row = ids("bệnh", "viện", "Bạch", "Mai", "tiếp", "nhận")
    word_row = ids("bệnh_viện", "Bạch_Mai", "tiếp_nhận")
    assert units(table, syllable_row) == [0, 1, 2, 2, 3, 4]
    assert units(table, word_row) == [0, 1, 2]
    # An n-gram that cuts through segmented words pulls each whole word into the unit.
    table = {2: [("viện", "bạch")]}
    assert units(table, syllable_row) == [0, 1, 1, 2, 3, 4]
    assert units(table, word_row) == [0, 0, 1]


def test_units_match_longest_first_and_respect_specials_and_keep():
    table = {2: [("bạch", "mai"), ("viện", "bạch")], 3: [("bệnh", "viện", "bạch")]}
    row = ids("bệnh", "viện", "Bạch", "Mai")
    assert units(table, row) == [0, 0, 0, 1]  # trigram wins; "bạch mai" would overlap it
    # A special token between the syllables separates them.
    assert units({2: [("bạch", "mai")]}, [ID["Bạch"], 0, ID["Mai"]]) == [0, 1, 2]
    # BPE pieces of one syllable sit inside its byte span.
    assert units({2: [("machine", "tiếp")]}, ids("mach", "ine", "tiếp")) == [0, 0, 0]
    # keep < 1 masks some occurrences as single tokens.
    many = ids("Bạch", "Mai") * 50
    joined = len(many) - len(set(units({2: [("bạch", "mai")]}, many, keep=0.5)))
    assert 10 < joined < 40


def _document(rng: np.random.Generator, segmented: bool) -> list[int]:
    doc: list[int] = []
    for _ in range(30):
        choice = rng.integers(4)
        if choice == 0:
            doc += ids("Bạch_Mai") if segmented else ids("Bạch", "Mai")
        elif choice == 1:
            doc += ids("tiếp_nhận") if segmented else ids("tiếp", "nhận")
        else:
            doc += ids(["hôm", "nay", "trời", "đẹp"][rng.integers(4)])
        if rng.random() < 0.3:
            doc += ids(".")
    return doc


@pytest.mark.parametrize("max_n", [2, 3])
def test_mining_gives_one_table_for_syllable_and_segmented_text(max_n):
    plain = [_document(np.random.default_rng(i), False) for i in range(40)]
    segmented = [_document(np.random.default_rng(i), True) for i in range(40)]
    options = dict(
        special_ids=[0],
        max_n=max_n,
        min_count=5,
        min_doc_count=2,
        min_pmi=0.5,
        max_extension_share=1.0,
    )
    a = mine_syllable_ngrams(plain, PIECES, **options)
    b = mine_syllable_ngrams(segmented, PIECES, **options)
    assert a.ngrams == b.ngrams
    assert ("bạch", "mai") in a.ngrams[2]
    assert ("tiếp", "nhận") in a.ngrams[2]


def test_table_round_trips(tmp_path):
    table = SyllableNgrams({2: [("bạch", "mai")], 3: []})
    table.save(tmp_path / "t.json")
    assert SyllableNgrams.load(tmp_path / "t.json").ngrams == table.ngrams
