"""Tokenizer-ablation options: generic pipeline, word pre-segmentation, segmented tasks."""

import dataclasses
import re

import pytest

from hamic.downstream import TaskData, TaskSpec
from hamic.downstream.words import build_segmentation, segment_task, syllable_key
from hamic.text.segmentation import SegmentStats, join_words, segment_texts
from hamic.tokenization import TokenizerSpec, train_tokenizer

WORDS = {"hà nội", "việt nam", "thủ đô", "học sinh"}


def fake_segmenter(text: str) -> list[str]:
    """Greedy two-syllable lookup, enough to test the plumbing without Java or GPL code."""
    syllables, words, i = re.findall(r"\w+|[^\w\s]", text), [], 0
    while i < len(syllables):
        pair = " ".join(syllables[i : i + 2])
        if pair.lower() in WORDS:
            words.append(pair.replace(" ", "_"))
            i += 2
        else:
            words.append(syllables[i])
            i += 1
    return words


def test_join_words_keeps_every_character_but_inner_spaces():
    text = "Thủ đô  Hà Nội, năm 2025.\nViệt Nam"
    words = ["Thủ_đô", "Hà_Nội", ",", "năm", "2025", ".", "Việt", "Nam"]
    joined = join_words(text, words)
    assert joined == "Thủ_đô  Hà_Nội, năm 2025.\nViệt Nam"
    assert len(joined) == len(text)
    assert join_words(text, ["Hà Nội"]) is None  # segmenter dropped characters


def test_join_words_aligns_decomposed_text():
    import unicodedata

    text = unicodedata.normalize("NFD", "nhân viên tốt")
    joined = join_words(text, ["nhân_viên", "tốt"])  # segmenters return NFC
    assert joined == unicodedata.normalize("NFD", "nhân_viên tốt")
    assert len(joined) == len(text)


def test_segment_texts_counts_mismatches():
    stats = SegmentStats()
    out = segment_texts(
        ["học sinh giỏi", "x"], lambda t: ["yz"] if t == "x" else ["học_sinh", "giỏi"], stats
    )
    assert out == ["học_sinh giỏi", "x"]
    assert (stats.texts, stats.unchanged_mismatch, stats.joined_spaces) == (2, 1, 1)


def test_spec_rejects_unknown_options_and_hides_defaults():
    with pytest.raises(ValueError, match="pipeline"):
        TokenizerSpec(name="x", vocab_size=1000, pipeline="bert")
    with pytest.raises(ValueError, match="segmenter"):
        TokenizerSpec(name="x", vocab_size=1000, segmenter="pyvi")
    plain = TokenizerSpec(name="x", vocab_size=1000).to_dict()
    assert "pipeline" not in plain
    assert "segmenter" not in plain
    assert TokenizerSpec(name="x", vocab_size=1000, segmenter="vncorenlp").to_dict()["segmenter"]


def test_segmented_tokenizer_learns_whole_words(tiny_spec, corpus):
    spec = dataclasses.replace(tiny_spec, name="seg", segmenter="underthesea")
    texts = segment_texts(corpus, fake_segmenter)
    tokenizer = train_tokenizer(spec, texts, strict_vocab_size=False)
    pieces = tokenizer.pre_tokenizer.pre_tokenize_str(" Hà_Nội là thủ_đô, 2025.")
    assert [p for p, _ in pieces][:3] == ["ĠHÃł_Ná»Ļi", "ĠlÃł", "Ġthá»§_ÄĳÃ´"]
    encoding = tokenizer.encode("Hà_Nội là thủ_đô")
    # Decoding keeps the prefix space, as the HAMIC tokenizer does.
    assert tokenizer.decode(encoding.ids) == " Hà_Nội là thủ_đô"
    # The first word uses its running-text form (prefix space in the normalizer).
    first = tokenizer.encode("Hà_Nội").tokens[0]
    assert first.startswith("Ġ")


def test_generic_pipeline_adds_nothing(tiny_spec, corpus):
    spec = dataclasses.replace(tiny_spec, name="generic", pipeline="generic")
    tokenizer = train_tokenizer(spec, corpus, strict_vocab_size=False)
    assert tokenizer.normalizer.normalize_str("Ð （x）") == "Ð （x）"  # no NFKC, no folding
    assert not tokenizer.encode("Hà").tokens[0].startswith("Ġ")  # no prefix space
    assert tokenizer.decode(tokenizer.encode("Hà Nội 0912345678").ids) == "Hà Nội 0912345678"


def test_build_segmentation_covers_every_task_kind():
    ner = TaskSpec("phoner", "token", "x", "local")
    qa = TaskSpec("viquad2", "qa", "x", "local")
    seq = TaskSpec("vsmec", "sequence", "x", "local")
    pos = TaskSpec("pos", "token", "x", "local")
    tokens = ["Ông", "ở", "Hà", "Nội", "và", "Việt", "Nam"]
    context = "Thủ đô của Việt Nam là Hà Nội."
    rows = {
        "ner": [{"tokens": tokens, "tags": ["O", "O", "B-LOC", "I-LOC", "O", "B-LOC", "I-LOC"]}],
        "qa": [
            {
                "id": "q1",
                "context": context,
                "question": "Thủ đô của Việt Nam là gì?",
                "answers": [{"text": "Hà Nội", "start": context.index("Hà Nội")}],
            }
        ],
        "seq": [{"text": "học sinh Hà Nội", "label": 0}],
        "pos": [{"tokens": ["Hà Nội", "đẹp"], "tags": ["Np", "A"]}],
    }
    data = {
        "ner": TaskData(ner, {"test": rows["ner"]}, []),
        "qa": TaskData(qa, {"test": rows["qa"]}, []),
        "seq": TaskData(seq, {"test": rows["seq"]}, [0]),
        "pos": TaskData(pos, {"test": rows["pos"]}, []),
    }
    seg = build_segmentation(list(data.values()), fake_segmenter)
    assert seg.groups[syllable_key(tokens)] == [1, 1, 2, 1, 2]
    out = segment_task(data["ner"], seg).splits["test"][0]
    assert out["tokens"] == ["Ông", "ở", "Hà_Nội", "và", "Việt_Nam"]
    assert out["tags"] == ["O", "O", "B-LOC", "O", "B-LOC"]
    q = segment_task(data["qa"], seg).splits["test"][0]
    assert q["context"] == "Thủ_đô của Việt_Nam là Hà_Nội."
    assert q["answers"][0]["text"] == "Hà_Nội"
    assert q["context"][q["answers"][0]["start"] :].startswith("Hà_Nội")
    assert segment_task(data["seq"], seg).splits["test"][0]["text"] == "học_sinh Hà_Nội"
    # Gold words (POS) are joined without the segmenter.
    assert segment_task(data["pos"], seg).splits["test"][0]["tokens"] == ["Hà_Nội", "đẹp"]


def test_astral_characters_are_masked_for_java_and_put_back():
    from hamic.text.segmentation import _mask_astral, _unmask_astral

    text = "Vui quá 😂😂 Hà Nội 𠀀"
    masked, originals = _mask_astral(text)
    assert len(masked) == len(text)
    assert all(ord(c) <= 0xFFFF for c in masked)
    words = masked.replace("Hà Nội", "Hà_Nội").split()
    restored = _unmask_astral(words, originals)
    assert " ".join(restored) == "Vui quá 😂😂 Hà_Nội 𠀀"
    assert _mask_astral("a \ue000 😂") == ("a \ue000 😂", [])  # ambiguous: untouched


def test_segment_texts_keeps_a_line_the_segmenter_fails_on():
    from hamic.text.segmentation import SegmentStats, segment_texts

    def broken(line):
        if "😂" in line:
            raise UnicodeDecodeError("utf-16-le", b"", 0, 1, "illegal UTF-16 surrogate")
        return line.replace("Hà Nội", "Hà_Nội").split()

    stats = SegmentStats()
    out = segment_texts(["Hà Nội đẹp\nvui 😂 Hà Nội"], broken, stats)
    assert out == ["Hà_Nội đẹp\nvui 😂 Hà Nội"]
    assert stats.unchanged_mismatch == 1


def test_underthesea_survives_long_punctuation_runs():
    pytest.importorskip("underthesea")
    import time

    from hamic.text.segmentation import join_words, load_segmenter

    line = "Trang web:onlinemd5.commd5file.com/calculator" + "." * 40 + " Hà Nội"
    started = time.monotonic()
    words = load_segmenter("underthesea")(line)
    assert time.monotonic() - started < 5  # unsplit, this line never finishes
    assert "." * 40 in words
    assert join_words(line, words).endswith("Hà_Nội")
