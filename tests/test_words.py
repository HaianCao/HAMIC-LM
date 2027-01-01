"""Word-segmented task data and non-HAMIC encoders (a tiny RoBERTa with a slow tokenizer)."""

import warnings

import pytest
import torch
from transformers import RobertaConfig, RobertaForMaskedLM

from hamic.downstream import FinetuneConfig, TaskData, TaskSpec, run_task, vlsp
from hamic.downstream.finetune import _first_subtokens
from hamic.downstream.words import Segmentation, align_words, segment_task, syllable_key


def test_align_words_tolerates_rewritten_characters():
    tokens = ["Ông", "Nguyễn", "Văn", "An", "làm", "hóa", "học", "_", "."]
    # VnCoreNLP moves tone marks (hóa -> hoá) and keeps a literal underscore as a word.
    words = ["Ông", "Nguyễn_Văn_An", "làm", "hoá_học", "_", "."]
    sizes, forms = align_words(tokens, words)
    assert sizes == [1, 3, 1, 2, 1, 1]
    assert forms == words
    # A token the segmenter cut stays whole, in the word of its first character.
    sizes, forms = align_words(["1,5", "triệu"], ["1", ",5_triệu"])
    assert sizes == [1, 1]
    assert forms == ["1,5", "triệu"]
    assert align_words(["abc"], ["abcd"]) == ([1], ["abc"])  # lengths disagree


def test_segment_task_keeps_character_offsets():
    line = 'Ông <ENAMEX TYPE="PERSON">Nguyễn Văn An</ENAMEX> làm hóa học.'
    rows = vlsp.muc_rows(line, "d")
    key = syllable_key(rows[0]["tokens"])
    seg = Segmentation(
        groups={key: [1, 3, 1, 2, 1]}, forms={key: ["Ông", "Nguyễn_Văn_An", "làm", "hoá_học", "."]}
    )
    spec = TaskSpec("ner", "nested", "ner", "local", metric="overall_f1")
    out = segment_task(TaskData(spec, {"test": rows}, []), seg).splits["test"][0]
    assert out["tokens"] == ["Ông", "Nguyễn_Văn_An", "làm", "hoá_học", "."]
    assert out["layers"][0] == ["O", "B-PERSON", "O", "O", "O"]
    assert out["offsets"][1] == (4, 17)
    assert out["spans"] == rows[0]["spans"]  # gold stays in characters
    pos = TaskData(
        TaskSpec("pos", "token", "pos", "local"),
        {"test": [{"tokens": ["Hải tặc", "eo biển"], "tags": ["N", "N"]}]},
        [],
    )
    assert segment_task(pos).splits["test"][0]["tokens"] == ["Hải_tặc", "eo_biển"]
    absa = TaskData(
        TaskSpec("absa", "absa", "absa", "local"), {"test": [{"text": "x y", "aspects": {}}]}, []
    )
    with pytest.raises(KeyError):
        segment_task(absa, Segmentation())
    assert (
        segment_task(absa, Segmentation(texts={"x y": "x_y"})).splits["test"][0]["text"] == "x_y"
    )


class SlowTokenizer:
    """Word-level stand-in for PhoBERT's slow tokenizer (no offset mapping)."""

    is_fast = False
    pad_token_id, cls_token_id, sep_token_id, unk_token_id = 1, 0, 2, 3

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def _id(self, piece: str) -> int:
        return self.vocab.setdefault(piece, 4 + len(self.vocab) % 90)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        pieces = [self._id(w[:3]) for w in text.split()] + [
            self._id(w[3:]) for w in text.split() if len(w) > 3
        ]
        return [0, *pieces, 2] if add_special_tokens else pieces

    def __call__(self, texts, pairs=None, truncation=True, max_length=64, **_):
        ids = [self.encode(t)[:max_length] for t in texts]
        return {"input_ids": ids}


def test_slow_tokenizer_positions_and_truncation():
    tok = SlowTokenizer()
    ids, first = _first_subtokens(["Hà_Nội", "là", "thủ_đô"], tok, max_length=64)
    assert ids[0] == 0
    assert ids[-1] == 2
    assert first == {0: 1, 1: 3, 2: 4}
    ids, first = _first_subtokens(["Hà_Nội", "là", "thủ_đô"], tok, max_length=5)
    assert first == {0: 1, 1: 3}
    assert len(ids) <= 5


@pytest.fixture
def roberta_dir(tmp_path):
    config = RobertaConfig(
        vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=80, pad_token_id=1,
    )  # fmt: skip
    torch.manual_seed(0)
    RobertaForMaskedLM(config).save_pretrained(tmp_path / "roberta")
    return tmp_path / "roberta"


@pytest.mark.parametrize("kind", ["parse", "nested", "absa", "token"])
def test_other_encoders_run_every_head(roberta_dir, kind):
    if kind == "parse":
        rows = [
            {"tokens": ["Tôi", "đi", "Hà_Nội"], "heads": [2, 0, 2], "rels": ["s", "root", "o"]}
        ]
        labels, metric = ["o", "root", "s"], "las"
    elif kind == "nested":
        line = (
            'Ông <ENAMEX TYPE="PERSON">Nguyễn Văn An</ENAMEX> đến '
            '<ENAMEX TYPE="LOCATION">Huế</ENAMEX>.'
        )
        rows = vlsp.muc_rows(line, "d")
        labels = sorted({t for r in rows for layer in r["layers"] for t in layer})
        metric = "overall_f1"
    elif kind == "absa":
        rows = [{"text": "phòng sạch_sẽ", "aspects": {"ROOMS": "positive"}}]
        labels, metric = ["ROOMS"], "sentiment_f1"
    else:
        rows = [{"tokens": ["Hải_tặc", "eo_biển"], "tags": ["N", "Np"]}]
        labels, metric = ["N", "Np"], "accuracy"
    data = TaskData(
        TaskSpec(f"toy-{kind}", kind, "x", "local", metric=metric),
        {"train": rows * 4, "dev": rows, "test": rows},
        labels,
    )
    cfg = FinetuneConfig(
        learning_rates=(1e-3,), seeds=(1,), batch_size=2, max_length=64, max_epochs=1,
        device="cpu", prepare_text=False,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_task(roberta_dir, data, SlowTokenizer(), cfg, log=lambda _: None)
    assert 0 <= result.mean <= 100
