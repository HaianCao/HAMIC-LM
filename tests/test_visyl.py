"""ViSyl text preparation (text_version 2): tone-mark position and extended look-alikes."""

from __future__ import annotations

import json
import unicodedata

import pytest

from hamic.text.lookalikes import fold_lookalikes
from hamic.text.tone import normalize_tone_placement
from hamic.tokenization import (
    TokenizerSpec,
    prepare_text,
    text_preparer,
    text_preparer_for,
    tokenizer_spec_data,
)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("hoá học", "hóa học"),
        ("khoẻ mạnh", "khỏe mạnh"),
        ("thuỷ điện", "thủy điện"),
        ("tuỳ ý, uỷ ban", "tùy ý, ủy ban"),
        ("Hoà Bình", "Hòa Bình"),
        ("HOÀ BÌNH", "HÒA BÌNH"),
        ("Thuỵ Sĩ", "Thụy Sĩ"),
        ("oà lên", "òa lên"),
    ],
)
def test_old_tone_position_moves_to_first_vowel(old, new):
    assert normalize_tone_placement(old) == new
    assert len(normalize_tone_placement(old)) == len(old)


@pytest.mark.parametrize(
    "text",
    [
        "quý khách, QUÝ",  # qu + y: one vowel, mark already on it
        "hoàng, toán, khuyến",  # closed syllables: both conventions agree
        "ngoáy, khuỷu",  # three vowels
        "hóa, khỏe, thủy",  # already new style
        "hoa, khoe, tuy",  # no tone mark
    ],
)
def test_other_syllables_are_unchanged(text):
    assert normalize_tone_placement(text) == text


def test_decomposed_input_is_handled_and_keeps_length():
    text = unicodedata.normalize("NFD", "hoá khoẻ thuỷ quý")
    result = normalize_tone_placement(text)
    assert len(result) == len(text)
    assert unicodedata.normalize("NFC", result) == "hóa khỏe thủy quý"


def test_extended_lookalikes_only_in_version_3():
    text = "khôɳց ɾồi ʋà ƈũng ทgườı"
    assert fold_lookalikes(text) == text  # T1b's table does not know these
    folded = fold_lookalikes(text, version=3)
    assert folded == "không rồi và cũng người"
    assert len(folded) == len(text)


def test_prepare_text_versions():
    text = "hoá ɾồi пgười"
    assert prepare_text(text) == "hoá ɾồi người"  # T1b: unchanged behaviour
    assert prepare_text(text, 2) == "hóa rồi người"
    with pytest.raises(ValueError, match="text version"):
        prepare_text(text, 3)


def test_t1b_identity_unchanged_and_visyl_recorded():
    t1b = TokenizerSpec(name="t1b", vocab_size=20544)
    assert "text_version" not in t1b.to_dict()
    visyl = TokenizerSpec(name="visyl", vocab_size=32768, text_version=2)
    assert visyl.to_dict()["text_version"] == 2
    with pytest.raises(ValueError, match="text_version"):
        TokenizerSpec(name="x", vocab_size=32768, text_version=3)


def test_text_preparer_follows_spec(tmp_path):
    assert text_preparer({"pipeline": "generic"}) is None
    assert text_preparer({})("hoá") == "hoá"
    assert text_preparer({"text_version": 2})("hoá") == "hóa"
    (tmp_path / "hamic_tokenizer.json").write_text(
        json.dumps({"spec": {"name": "visyl", "text_version": 2}}), encoding="utf-8"
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert tokenizer_spec_data(tmp_path / "tokenizer.json")["text_version"] == 2
    prepare = text_preparer_for(tmp_path)
    assert prepare is not None
    assert prepare("thuỷ") == "thủy"
    assert text_preparer_for(tmp_path / "missing")("hoá") == "hoá"  # no metadata: T1b


def test_shipped_visyl_specs_load():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs" / "tokenizers"
    visyl = TokenizerSpec.from_yaml(root / "visyl-32768.yaml")
    assert (visyl.vocab_size, visyl.text_version) == (32768, 2)
    for path in sorted((root / "v2").glob("*.yaml")):
        spec = TokenizerSpec.from_yaml(path)
        assert spec.vocab_size == 32768
        if spec.pipeline == "hamic":
            # only segmentation differs from ViSyl
            assert (spec.text_version, spec.digits) == (2, "single")
    assert visyl.digits == "single"


def test_digit_modes_in_spec_and_pre_tokenizer():
    from hamic.tokenization.trainer import build_tokenizer

    assert "digits" not in TokenizerSpec(name="t1b", vocab_size=20544).to_dict()
    assert (
        TokenizerSpec(name="v", vocab_size=32768, digits="single").to_dict()["digits"] == "single"
    )
    with pytest.raises(ValueError, match="digits"):
        TokenizerSpec(name="x", vocab_size=32768, digits="triples")

    def pieces(spec, text):  # the pre-tokens holding digits (letters are byte-mapped)
        tokenizer = build_tokenizer(spec)
        normalized = tokenizer.normalizer.normalize_str(text)
        found = [p for p, _ in tokenizer.pre_tokenizer.pre_tokenize_str(normalized)]
        return [p for p in found if any(c.isdigit() for c in p)]

    pairs = TokenizerSpec(name="p", vocab_size=32768)
    single = TokenizerSpec(name="s", vocab_size=32768, digits="single")
    assert pieces(pairs, "năm 2027, số 0912345678") == ["Ġ2027", "Ġ09", "12", "34", "56", "78"]
    assert pieces(single, "năm 2027 giá 1.250") == ["Ġ2", "0", "2", "7", "Ġ1", "2", "5", "0"]
    segmented = TokenizerSpec(name="w", vocab_size=32768, digits="single", segmenter="vncorenlp")
    assert pieces(segmented, "Hà_Nội 2027") == ["Ġ2", "0", "2", "7"]
