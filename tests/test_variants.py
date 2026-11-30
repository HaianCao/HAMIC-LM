"""Experimental ModernBERT variants (value residual, gated attention, Canon, k-DCA)."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from hamic.checkpoint import LocalObjectStore
from hamic.downstream.finetune import save_for_finetuning
from hamic.modeling import ModelPreset
from hamic.modeling.factory import build_model
from hamic.modeling.variants import _neighbors, validate_variants
from hamic.training import Pretrainer
from hamic.training.attention import DocumentMask, document_ids
from tests.test_training import _config, tokenized  # noqa: F401 (pytest fixture)

VOCAB = 64


def _preset(**variants) -> ModelPreset:
    return ModelPreset.from_mapping(
        {
            "name": "test-variants",
            "architecture": "modernbert",
            "label_parameters": 1e5,
            "label_tolerance": 100.0,
            "num_layers": 3,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "vocab_size": VOCAB,
            "max_position_embeddings": 64,
            "variants": variants or None,
        }
    )


def _inputs() -> tuple[torch.Tensor, dict]:
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(5, VOCAB, (2, 12), generator=generator)
    ids[:, 0] = 0
    ids[0, 6] = 0  # a second document starts in row 0
    mask = DocumentMask("sdpa")(document_ids(ids, 0))
    return ids, mask


def _logits(model, ids, mask) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits


def test_validate_variants_normalizes_and_rejects():
    assert validate_variants(None) == {}
    assert validate_variants({"value_residual": False, "attention_gate": "none"}) == {}
    assert validate_variants({"attention_gate": "headwise", "dca_k": 2}) == {
        "attention_gate": "headwise",
        "dca_k": 2,
    }
    with pytest.raises(ValueError, match="Unknown"):
        validate_variants({"hyper": True})
    with pytest.raises(ValueError, match="attention_gate"):
        validate_variants({"attention_gate": "sigmoid"})
    with pytest.raises(ValueError, match="dca_k"):
        validate_variants({"dca_k": 0})


def test_variants_need_modernbert():
    with pytest.raises(ValueError, match="ModernBERT"):
        ModelPreset.from_mapping(
            {
                "name": "x",
                "architecture": "roberta",
                "label_parameters": 1e5,
                "num_layers": 2,
                "hidden_size": 32,
                "num_heads": 4,
                "intermediate_size": 64,
                "vocab_size": VOCAB,
                "max_position_embeddings": 64,
                "variants": {"canon": True},
            }
        )


def test_baseline_preset_is_unchanged():
    preset = _preset()
    assert preset.variants is None
    assert "variants" not in preset.to_dict()
    model = build_model(preset, seed=1)
    assert type(model.model).__name__ == "ModernBertModel"


@pytest.mark.parametrize(
    "variants",
    [{"value_residual": True}, {"attention_gate": "headwise"}, {"canon": True}, {"dca_k": 1}],
)
def test_variants_share_the_baseline_initialization(variants):
    base = build_model(_preset(), seed=7).state_dict()
    model = build_model(_preset(**variants), seed=7)
    state = model.state_dict()
    assert set(base) < set(state)
    for name, value in base.items():
        assert torch.equal(state[name], value), name


@pytest.mark.parametrize("variants", [{"canon": True}, {"dca_k": 1}, {"dca_k": 4}])
def test_identity_initialized_variants_match_the_baseline(variants):
    ids, mask = _inputs()
    expected = _logits(build_model(_preset(), seed=3), ids, mask)
    actual = _logits(build_model(_preset(**variants), seed=3), ids, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "variants",
    [
        {"value_residual": True},
        {"attention_gate": "headwise"},
        {"attention_gate": "elementwise"},
        {"canon": True},
        {"dca_k": 2},
        {"value_residual": True, "attention_gate": "headwise", "canon": True, "dca_k": 2},
    ],
)
def test_every_new_parameter_gets_a_gradient(variants):
    ids, mask = _inputs()
    model = build_model(_preset(**variants), seed=3)
    model.train()
    labels = torch.full_like(ids, -100)
    labels[:, 3] = ids[:, 3]
    model(input_ids=ids, attention_mask=mask, labels=labels).loss.backward()
    base = set(build_model(_preset(), seed=3).state_dict())
    new = {n: p for n, p in model.named_parameters() if n not in base}
    assert new
    for name, parameter in new.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    if "canon" not in variants and "dca_k" not in variants:
        assert any(p.grad.abs().sum() > 0 for p in new.values())


def test_canon_neighbors_stop_at_documents_and_padding():
    ids = torch.tensor([[0, 7, 8, 0, 9, 1]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 0]])
    left, right = _neighbors(ids, attention, (1, 6), 0, ids.device, torch.float32)
    assert left.squeeze().tolist() == [0, 1, 1, 0, 1, 0]
    assert right.squeeze().tolist() == [1, 1, 0, 1, 0, 0]


def test_canon_does_not_leak_across_documents():
    ids, mask = _inputs()
    model = build_model(_preset(canon=True), seed=3)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() == 2 and parameter.shape[0] == 3:
                parameter.fill_(0.5)
    other = ids.clone()
    other[0, 7:] = torch.randint(5, VOCAB, (5,), generator=torch.Generator().manual_seed(9))
    first = _logits(model, ids, mask)[0, :6]
    second = _logits(model, other, DocumentMask("sdpa")(document_ids(other, 0)))[0, :6]
    torch.testing.assert_close(first, second)


def test_pretrainer_runs_a_variant_preset(tmp_path, tokenized):  # noqa: F811
    config = _config(
        tmp_path,
        tokenized,
        architecture="modernbert",
        mask_rate=0.3,
        eval_mask_rate=0.15,
        cross_document_attention=False,
        sparse_prediction=True,
    )
    with open(config.model_preset, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    data["variants"] = {"value_residual": True, "attention_gate": "headwise", "dca_k": 2}
    with open(config.model_preset, "w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = Pretrainer(
            replace(config),
            LocalObjectStore(tmp_path / "store"),
            tmp_path / "w",
            log=lambda r: None,
        ).run()
    assert result.status == "completed"
    assert all(np.isfinite(v) for v in result.losses.values())


@pytest.mark.parametrize(
    "auto_name",
    [
        "AutoModelForMaskedLM",
        "AutoModelForSequenceClassification",
        "AutoModelForTokenClassification",
    ],
)
def test_task_models_reload_variant_weights(tmp_path, auto_name):
    import transformers

    from hamic.modeling.variants import load_with_variants

    model = build_model(_preset(value_residual=True, canon=True), seed=5)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() == 2 and parameter.shape[0] == 3:
                parameter.fill_(0.25)  # make the Canon weights non-trivial
    directory = save_for_finetuning(model, tmp_path / "m")
    auto = getattr(transformers, auto_name)
    kwargs = {} if auto_name == "AutoModelForMaskedLM" else {"num_labels": 3}
    loaded = load_with_variants(auto, directory, **kwargs)
    expected = {k: v for k, v in model.state_dict().items() if k.startswith("model.")}
    actual = loaded.state_dict()
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name
    ids, _ = _inputs()
    attention = torch.ones_like(ids)
    attention[1, -3:] = 0
    assert torch.isfinite(loaded(input_ids=ids, attention_mask=attention).logits).all()


def test_plain_checkpoints_load_as_usual(tmp_path):
    from transformers import AutoModelForSequenceClassification

    from hamic.modeling.variants import load_with_variants

    directory = save_for_finetuning(build_model(_preset(), seed=5), tmp_path / "m")
    loaded = load_with_variants(AutoModelForSequenceClassification, directory, num_labels=2)
    assert type(loaded.model).__name__ == "ModernBertModel"
