"""VLSP tasks: archive parsers, official scoring, parse/NER/ABSA heads, mixed precision."""

import itertools
import warnings

import numpy as np
import pytest
import torch

from hamic.data import TokenizedCorpus
from hamic.downstream import (
    TASKS,
    FinetuneConfig,
    TaskData,
    TaskSpec,
    build_tokenizer,
    load_task,
    run_task,
    save_for_finetuning,
    vlsp,
)
from hamic.downstream import finetune as finetune_module
from hamic.downstream.finetune import autocast_dtype
from hamic.downstream.heads import mst_heads
from hamic.downstream.metrics import (
    _spans,
    absa_scores,
    attachment_scores,
    token_accuracy,
    vlsp_ner_scores,
)
from hamic.modeling import ModelPreset
from hamic.modeling.factory import build_model
from tests.test_training import _config, tokenized  # noqa: F401 (pytest fixture)

# -- parsers --------------------------------------------------------------------------


def test_parse_pos_splits_words_into_syllables():
    rows = vlsp.parse_pos("Hải_tặc\tN\neo_biển\tN\n\nTôi\tP\nđi\tV\n")
    assert rows == [
        {"tokens": ["Hải tặc", "eo biển"], "tags": ["N", "N"]},
        {"tokens": ["Tôi", "đi"], "tags": ["P", "V"]},
    ]


def test_parse_muc_line_keeps_nesting_depth():
    line = 'Con <ENAMEX TYPE="QUANTITY-AGE"><ENAMEX TYPE="QUANTITY-NUM">8</ENAMEX> tuổi</ENAMEX>.'
    plain, spans = vlsp.parse_muc_line(line)
    assert plain == "Con 8 tuổi."
    assert spans == [(4, 10, "QUANTITY-AGE", 0), (4, 5, "QUANTITY-NUM", 1)]
    with pytest.raises(ValueError, match="Unclosed"):
        vlsp.parse_muc_line('<ENAMEX TYPE="PERSON">Lan')


def test_muc_rows_keep_every_nesting_level():
    line = (
        'Ông <ENAMEX TYPE="ORGANIZATION">Bộ <ENAMEX TYPE="LOCATION">Hà '
        '<ENAMEX TYPE="LOCATION-GPE">Nội</ENAMEX></ENAMEX></ENAMEX> đến.'
    )
    (row,) = vlsp.muc_rows(line, "doc")
    assert row["tokens"] == ["Ông", "Bộ", "Hà", "Nội", "đến", "."]
    org = ["B-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION"]
    assert row["layers"][0] == ["O", *org, "O", "O"]
    assert row["layers"][1][2:4] == ["B-LOCATION", "I-LOCATION"]
    assert row["layers"][2][3] == "B-LOCATION-GPE"
    assert row["offsets"][3] == (10, 13)
    assert row["line_muc"] == line
    plain, spans = vlsp.parse_muc_line(line)
    assert vlsp.to_muc(plain, spans) == line


def test_muc_rows_tag_outer_entities_and_split_punctuation():
    line = (
        'Ở (<ENAMEX TYPE="LOCATION-GPE">Hà Nội</ENAMEX>), <ENAMEX TYPE="*">x</ENAMEX> '
        'giá 1,5 triệu <ENAMEX TYPE="PRODUCT">Twitter</ENAMEX>.'
    )
    (row,) = vlsp.muc_rows(line, "doc")
    tokens = ["Ở", "(", "Hà", "Nội", ")", ",", "x", "giá", "1,5", "triệu", "Twitter", "."]
    assert row["tokens"] == tokens
    assert row["tags"][2:4] == ["B-LOCATION-GPE", "I-LOCATION-GPE"]
    assert row["tags"][6] == "O"  # TYPE="*" is not an entity
    assert row["tags"][10] == "B-PRODUCT"


def test_long_muc_lines_are_cut_outside_entities():
    sentence = 'Ông <ENAMEX TYPE="PERSON">Nguyễn Văn An</ENAMEX> đến đây hôm qua .'
    rows = vlsp.muc_rows(" ".join([sentence] * 30), "doc", limit=20)
    assert all(len(r["tokens"]) <= 20 for r in rows)
    assert sum(len(_spans(r["tags"])) for r in rows) == 30
    assert all(not r["tags"][0].startswith("I-") for r in rows)
    one_long = 'Ông <ENAMEX TYPE="PERSON">Nguyễn Văn An</ENAMEX> ' + "và " * 50
    rows = vlsp.muc_rows(one_long, "doc", limit=20)
    assert all(len(r["tokens"]) <= 20 for r in rows)
    assert sum(len(r["tokens"]) for r in rows) == 54


def test_parse_conll_and_absa():
    conll = (
        "# sent_id = 1\n"
        "1\tTôi\ttôi\tPRON\tP\t-\t2\tnsubj\t-\t-\n"
        "2\tnhớ\tnhớ\tVERB\tV\t-\t0\troot\t-\t-\n"
        "3\tchủ tịch\tchủ tịch\tN\tN\t-\t2\tobj\t-\t-\n"
    )
    assert vlsp.parse_conll(conll) == [
        {
            "tokens": ["Tôi", "nhớ", "chủ tịch"],
            "heads": [2, 0, 2],
            "rels": ["nsubj", "root", "obj"],
        }
    ]
    absa = "#1\nPhòng sạch, giá cao.\n{ROOMS#CLEANLINESS, positive}, {ROOMS#PRICES, negative}\n"
    assert vlsp.parse_absa(absa) == [
        {
            "text": "Phòng sạch, giá cao.",
            "aspects": {"ROOMS#CLEANLINESS": "positive", "ROOMS#PRICES": "negative"},
        }
    ]


def test_missing_archive_says_where_to_put_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"VLSP2013-POS-data\.zip"):
        load_task(TASKS["vlsp_pos"], vlsp_dir=str(tmp_path))


# -- metrics --------------------------------------------------------------------------


def test_vlsp_ner_scores_follow_the_official_tool():
    types = ["LOCATION", "LOCATION-GPE", "ORGANIZATION", "PERSON"]
    gold = (
        '<ENAMEX TYPE="PERSON">Lan</ENAMEX> ở <ENAMEX TYPE="ORGANIZATION">Bộ '
        '<ENAMEX TYPE="LOCATION">Hà <ENAMEX TYPE="LOCATION-GPE">Nội</ENAMEX></ENAMEX>'
        "</ENAMEX>."
    )
    assert vlsp_ner_scores([gold], [gold], types) == {
        "top_f1": 100.0,
        "nested_f1": 100.0,
        "overall_f1": 100.0,
    }
    # Only the outer entities: top-level is perfect. The tool sees two outer and one
    # inner gold entity (the middle LOCATION level holds and is held: not counted).
    flat = '<ENAMEX TYPE="PERSON">Lan</ENAMEX> ở <ENAMEX TYPE="ORGANIZATION">Bộ Hà Nội</ENAMEX>.'
    scores = vlsp_ner_scores([flat], [gold], types)
    assert scores["top_f1"] == 100.0
    assert scores["nested_f1"] == 80.0  # 2 of 3 found, nothing wrong
    assert scores["overall_f1"] == pytest.approx(88.89, abs=0.01)  # 4 of 5 / 4 of 4


def test_mst_heads_is_the_best_single_root_tree():
    rng = np.random.default_rng(1)

    def is_tree(heads):
        if sum(h == 0 for h in heads) != 1:
            return False
        for start in range(1, len(heads) + 1):
            seen, node = set(), start
            while node:
                if node in seen:
                    return False
                seen.add(node)
                node = heads[node - 1]
        return True

    for _ in range(60):
        n = int(rng.integers(1, 6))
        scores = rng.normal(size=(n + 1, n + 1)) * 3

        def total(heads, scores=scores):
            return sum(scores[i + 1, h] for i, h in enumerate(heads))

        best = max((h for h in itertools.product(range(n + 1), repeat=n) if is_tree(h)), key=total)
        heads = mst_heads(scores)
        assert is_tree(heads)
        assert total(heads) == pytest.approx(total(best))


def test_attachment_scores_follow_conll2018():
    gold = [[(2, "nsubj"), (0, "root"), (2, "obl:tmod")]]
    pred = [[(2, "nsubj"), (0, "root"), (2, "obl")]]
    assert attachment_scores(pred, gold) == {"uas": 100.0, "las": 100.0, "las_full": 66.67}
    truncated = [[(2, "nsubj")]]  # missing words count as wrong
    assert attachment_scores(truncated, gold)["uas"] == pytest.approx(33.33, abs=0.01)


def test_absa_and_accuracy_metrics():
    gold = [{"A": "positive", "B": "negative"}]
    pred = [{"A": "positive", "B": "positive", "C": "neutral"}]
    scores = absa_scores(pred, gold)
    assert scores["aspect_f1"] == pytest.approx(80.0)
    assert scores["sentiment_f1"] == pytest.approx(40.0)
    assert token_accuracy([["N", "V"]], [["N", "A"]]) == 50.0


def test_autocast_dtype():
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    assert autocast_dtype(cpu) is None
    assert autocast_dtype(gpu, "fp16") is torch.float16
    assert autocast_dtype(gpu, "bf16") is torch.bfloat16
    assert autocast_dtype(gpu, "fp32") is None
    with pytest.raises(ValueError, match="precision"):
        autocast_dtype(gpu, "int8")


# -- fine-tuning ----------------------------------------------------------------------


@pytest.fixture
def model_dir(tmp_path, tokenized):  # noqa: F811
    config = _config(tmp_path, tokenized, architecture="modernbert")
    model = build_model(ModelPreset.from_yaml(config.model_preset), seed=0)
    return save_for_finetuning(model, tmp_path / "model")


def _run(model_dir, tokenized, data):  # noqa: F811
    cfg = FinetuneConfig(
        learning_rates=(1e-3,), seeds=(1,), batch_size=4, max_length=48, max_epochs=2, device="cpu"
    )
    tokenizer = build_tokenizer(TokenizedCorpus(tokenized).tokenizer_file(), max_length=48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_task(model_dir, data, tokenizer, cfg, log=lambda _: None)


def test_parse_task_runs(model_dir, tokenized):  # noqa: F811
    rows = [
        {
            "tokens": ["Tôi", "nhớ", "chủ tịch"],
            "heads": [2, 0, 2],
            "rels": ["nsubj", "root", "obj"],
        },
        {"tokens": ["Lan", "đi", "Hà Nội", "."], "heads": [2, 0, 2, 2], "rels": ["nsubj", "root"]},
    ]
    rows[1]["rels"] += ["obj", "punct"]
    data = TaskData(
        TaskSpec("toy-parse", "parse", "dp", "local", metric="las"),
        {"train": rows * 4, "dev": rows, "test": rows},
        ["nsubj", "obj", "punct", "root"],
    )
    result = _run(model_dir, tokenized, data)
    assert set(result.test_by_seed[1]) == {"uas", "las", "las_full"}
    assert 0 <= result.mean <= 100


def test_parser_head_trains_with_its_own_learning_rate(model_dir, tokenized, monkeypatch):  # noqa: F811
    seen = {}
    real_adamw = torch.optim.AdamW

    def spy(groups, lr):
        seen["lrs"] = sorted({g.get("lr", lr) for g in groups})
        return real_adamw(groups, lr=lr)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    rows = [{"tokens": ["Tôi", "đi"], "heads": [2, 0], "rels": ["nsubj", "root"]}] * 4
    data = TaskData(
        TaskSpec("toy-parse", "parse", "dp", "local", metric="las"),
        {"train": rows, "dev": rows, "test": rows},
        ["nsubj", "root"],
    )
    _run(model_dir, tokenized, data)
    assert seen["lrs"] == [1e-3]  # task lr and head lr are both 1e-3 in _run
    monkeypatch.setattr(torch.optim, "AdamW", spy)
    cfg = FinetuneConfig(
        learning_rates=(2e-5,), seeds=(1,), batch_size=4, max_length=48, max_epochs=1, device="cpu"
    )
    tokenizer = build_tokenizer(TokenizedCorpus(tokenized).tokenizer_file(), max_length=48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_task(model_dir, data, tokenizer, cfg, log=lambda _: None)
    assert seen["lrs"] == [2e-5, 1e-3]


def test_nested_task_runs(model_dir, tokenized):  # noqa: F811
    line = (
        'Ông <ENAMEX TYPE="ORGANIZATION">Bộ <ENAMEX TYPE="LOCATION">Hà '
        '<ENAMEX TYPE="LOCATION-GPE">Nội</ENAMEX></ENAMEX></ENAMEX> đến.'
    )
    rows = vlsp.muc_rows(line, "d1") + vlsp.muc_rows(line.replace("Ông", "Bà"), "d2")
    labels = sorted({t for r in rows for layer in r["layers"] for t in layer})
    data = TaskData(
        TaskSpec("toy-ner", "nested", "ner", "local", metric="overall_f1"),
        {"train": rows * 4, "dev": rows, "test": rows},
        labels,
    )
    result = _run(model_dir, tokenized, data)
    assert set(result.test_by_seed[1]) == {"top_f1", "nested_f1", "overall_f1"}


def test_absa_task_runs(model_dir, tokenized):  # noqa: F811
    rows = [
        {"text": "Phòng sạch, giá cao.", "aspects": {"ROOMS": "positive", "PRICES": "negative"}},
        {"text": "Nhân viên thân thiện.", "aspects": {"SERVICE": "positive"}},
        {"text": "Không có gì.", "aspects": {}},
    ]
    data = TaskData(
        TaskSpec("toy-absa", "absa", "absa", "local", metric="sentiment_f1"),
        {"train": rows * 4, "dev": rows, "test": rows},
        ["PRICES", "ROOMS", "SERVICE"],
    )
    result = _run(model_dir, tokenized, data)
    assert set(result.test_by_seed[1]) == {"aspect_f1", "sentiment_f1"}


def test_pos_accuracy_and_fp16_loss_scaling(model_dir, tokenized, monkeypatch):  # noqa: F811
    # CPU autocast in float16 exercises the GradScaler path that a T4 takes.
    monkeypatch.setattr(finetune_module, "autocast_dtype", lambda *_: torch.float16)
    rows = [{"tokens": ["Hải tặc", "eo biển", "Malacca"], "tags": ["N", "N", "Np"]}] * 8
    data = TaskData(
        TaskSpec("toy-pos", "token", "pos", "local", metric="accuracy"),
        {"train": rows, "dev": rows[:2], "test": rows[:2]},
        ["N", "Np"],
    )
    result = _run(model_dir, tokenized, data)
    assert set(result.test_by_seed[1]) == {"accuracy", "entity_f1", "weighted_f1"}


# -- the real archives (skipped where they are absent) --------------------------------

_SIZES = {
    "vlsp_pos": {"train": 26999, "dev": 871, "test": 2120},
    "vlsp_ner": {"test": 4130},
    "vlsp_dp": {"test": 1123},
    "vlsp_absa_hotel": {"train": 3000, "dev": 2000, "test": 600},
    "vlsp_absa_restaurant": {"train": 2961, "dev": 1290, "test": 500},
}


@pytest.mark.parametrize("name", sorted(_SIZES))
def test_real_archives(name):
    spec = TASKS[name]
    if not (vlsp.vlsp_dir() / vlsp.ARCHIVES[spec.dataset]).is_file():
        pytest.skip("VLSP archives not present")
    data = load_task(spec)
    for role, size in _SIZES[name].items():
        assert len(data.splits[role]) == size
    assert set(data.splits) == {"train", "dev", "test"}
    if spec.kind == "parse":  # the official training set, repeats on one side of dev
        assert len(data.splits["train"]) + len(data.splits["dev"]) == 8152
        train = {" ".join(r["tokens"]) for r in data.splits["train"]}
        assert not train & {" ".join(r["tokens"]) for r in data.splits["dev"]}
    if spec.kind == "nested":  # gold through the official scorer
        rows = data.splits["test"]
        system, gold = vlsp.ner_documents(rows, [r["spans"] for r in rows])
        assert vlsp_ner_scores(system, gold, sorted(vlsp.NER_TYPES))["overall_f1"] == 100.0
