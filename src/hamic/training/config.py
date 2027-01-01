"""Pretraining run configuration."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from hamic.provenance import json_sha256

__all__ = ["PretrainConfig"]

# Fields that change the training trajectory. Logging, evaluation, checkpoint cadence and
# session limits are operational and may change between sessions of the same run.
_IDENTITY_FIELDS = (
    "model_preset",
    "objective",
    "mask_rate",
    "seq_len",
    "micro_batch_size",
    "grad_accum_steps",
    "total_tokens",
    "learning_rate",
    "min_lr_ratio",
    "warmup_ratio",
    "betas",
    "weight_decay",
    "grad_clip",
    "precision",
    "seed",
    "shuffle",
)

# Trajectory fields added after the first runs. They join the identity only when they
# differ from their default, so the hashes of earlier runs stay valid.
_OPTIONAL_IDENTITY_FIELDS = (
    "lr_schedule",
    "decay_ratio",
    "cross_document_attention",
    "source_weights",
    "mask_rate_final",
    "mask_schedule_start",
    "masking",
    "span_max_length",
    "pmi_unit_share",
    "pmi_max_tokens",
    "pmi_min_count",
    "pmi_min_pmi",
    "pmi_max_pairs",
    "pmi_discount_k",
    "pmi_chunk_tokens",
    "pmi_max_unit_length",
    "pmi_max_ngram",
    "pmi_min_doc_count",
    "pmi_max_extension_share",
    "whole_word_masking",
    "variant_share",
    "warmup_steps",
    "decay_tokens",
    "init_from_run",
    "init_from_step",
    "pmi_source",
)

LR_SCHEDULES = ("cosine", "wsd", "constant")
MASKING_UNITS = ("token", "span", "pmi", "pmi_ngram", "pmi_syllable")
ATTENTION_BACKENDS = ("sdpa", "flex_attention")


@dataclass(frozen=True)
class PretrainConfig:
    """Settings of one pretraining run.

    Attributes:
        run_id: Run identity; checkpoints live under ``runs/<run_id>/``.
        model_preset: Path of the model preset YAML.
        tokenized: Directory written by ``hamic corpus tokenize``.
        objective: ``"mlm"`` (encoders) or ``"clm"`` (decoders).
        mask_rate: MLM selection rate (0.15 control, 0.30 candidate).
        seq_len: Tokens per packed sequence.
        micro_batch_size: Sequences per forward pass.
        grad_accum_steps: Micro-batches per optimizer step.
        total_tokens: Training budget in tokens; sets the number of optimizer steps.
        learning_rate: Peak learning rate.
        min_lr_ratio: Final learning rate as a fraction of the peak (cosine floor).
        warmup_ratio: Share of steps with linear warmup.
        warmup_steps: Fixed number of warmup steps; overrides :attr:`warmup_ratio`. A fixed
            count keeps the warmup identical across token budgets, so a trunk and the
            decay branches cut from it share their past.
        betas: AdamW betas.
        weight_decay: AdamW weight decay (not applied to biases and norms).
        grad_clip: Global gradient-norm clip.
        precision: ``"bf16"`` (autocast on CUDA), ``"fp16"`` (autocast with dynamic loss
            scaling, for GPUs without native bfloat16 such as the T4) or ``"fp32"``.
        seed: Seed for initialization, data order and masking.
        shuffle: Shuffle documents per epoch.
        cross_document_attention: Packed rows attend across document boundaries. ``False``
            restricts attention to each document (ModernBERT encoders only).
        lr_schedule: ``"cosine"`` (warmup then cosine to the floor), ``"wsd"``
            (warmup, constant peak, then a linear decay to the floor over the last
            :attr:`decay_ratio` of the steps) or ``"constant"`` (warmup, then the peak to
            the end: the trunk that decay branches are cut from).
        decay_ratio: Share of steps in the WSD decay phase.
        decay_tokens: Length of the WSD decay phase in tokens; overrides
            :attr:`decay_ratio`. ``hamic train branch`` sets it so the decay starts exactly
            at the trunk checkpoint.
        init_from_run: Start a fresh run from a checkpoint of this run (a decay branch):
            weights, optimizer, scheduler step, RNG and data position are restored, so the
            branch continues the trunk's trajectory. Ignored once the run has checkpoints
            of its own.
        init_from_step: Step of the :attr:`init_from_run` checkpoint.
        source_weights: Per-source sampling multipliers for the train split, e.g.
            ``{"wikipedia-vi-20231101": 2.0}`` visits each Wikipedia document twice per
            epoch (fractions are sampled per epoch). Needs per-document source ids in the
            tokenized shards.
        mask_rate_final: MLM rate at the last step; the rate moves linearly from
            :attr:`mask_rate` to this value, starting at :attr:`mask_schedule_start`
            (share of steps). ``None`` keeps the rate constant.
        mask_schedule_start: Share of steps before the mask rate starts to change.
        span_max_length: Longest span of ``masking: span`` (geometric, ``p = 0.2``).
        pmi_unit_share: ``masking: pmi`` only: probability that each collocation occurrence
            is masked as one unit (else its tokens are independent units). ``1.0`` is pure
            PMI masking; ``0.5`` mixes word-level and token-level practice.
        pmi_max_tokens: Most train tokens inspected while mining the collocation table.
        pmi_min_count: Minimum adjacent-pair count retained for PMI scoring.
        pmi_min_pmi: Minimum raw PMI in nats. Discounting changes ranking, not this gate.
        pmi_max_pairs: Maximum number of collocation pairs in the masking table.
        pmi_discount_k: Reliability discount ``count / (count + k)`` applied to PMI when
            ranking pairs. ``0`` preserves raw-PMI behaviour.
        pmi_chunk_tokens: Pair occurrences reduced per temporary disk run. ``None`` retains
            the all-in-memory miner; set this for 500M-token mining.
        pmi_max_unit_length: Most tokens joined into one PMI unit. ``None`` preserves the
            unrestricted legacy behaviour.
        pmi_max_ngram: ``masking: pmi_ngram`` only: longest mined n-gram of whole
            syllables (2-3). ``pmi_max_pairs`` caps the n-grams kept over all lengths and
            ``pmi_min_pmi`` gates the minimum PMI over every split of an n-gram.
        pmi_min_doc_count: ``masking: pmi_ngram`` only: fewest distinct documents that must
            contain a kept n-gram.
        pmi_max_extension_share: ``masking: pmi_ngram`` only: drop an n-gram when one left
            or right neighbour accounts for at least this share of its occurrences (a
            fragment of a longer expression). ``1.0`` disables the test.
        pmi_source: ``masking: pmi_syllable`` only: tokenized directory whose train split
            the syllable n-grams are mined from (default: this run's). Point every arm of a
            tokenizer comparison at one source so they share one table.
        whole_word_masking: Keep word-continuation pieces (a letter/digit token without a
            leading space after another such token, e.g. "tr" + "í") in the unit of the
            preceding token, for any ``masking``.
        masking: MLM selection unit: ``"token"``, ``"span"`` (geometric spans, SpanBERT)
            or ``"pmi"`` (runs of tokens joined by high-PMI pairs mined from the train
            split, a segmenter-free proxy for Vietnamese multi-syllable words) or
            ``"pmi_ngram"`` (E6c: n-grams of whole syllables scored by their minimum PMI
            over every split, matched longest first; see :mod:`hamic.training.ngram_units`)
            or ``"pmi_syllable"`` (the same n-grams mined on the syllables of the decoded
            text, then projected to any tokenizer: every token overlapping a matched n-gram
            joins its unit; see :mod:`hamic.training.syllable_units`).
        variant_share: Share of selected MLM positions replaced by a Vietnamese variant of
            the same token (other tone, no diacritics, teencode, other casing) while the
            label stays the original. Taken first from the 10% random replacements, then
            from the 80% ``<mask>`` replacements.
        attention: Attention kernel, ``"sdpa"`` or ``"flex_attention"`` (operational).
        sparse_prediction: Compute the MLM head only at labelled positions (ModernBERT;
            same loss, less compute; operational).
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        deterministic: Force deterministic kernels (slower; used by tests and drills).
        compile: Wrap the model in ``torch.compile`` for training (fused kernels; the first
            steps pay the compilation time). Operational: it does not change the math.
        log_every_steps: Metric logging cadence.
        eval_every_steps: Validation cadence (0 disables periodic evaluation).
        eval_sequences: Validation sequences per evaluation.
        eval_mask_rate: MLM rate used for validation (``None``: :attr:`mask_rate`). A fixed
            value keeps validation loss comparable between runs with different mask rates.
        checkpoint_every_steps: Checkpoint cadence in optimizer steps (0 disables).
        checkpoint_every_minutes: Checkpoint cadence in wall-clock minutes (0 disables).
        checkpoint_at_tokens: Also checkpoint at the first step reaching each of these token
            counts (e.g. ``[5.0e8, 1.0e9]``: the points decay branches start from).
        max_shard_mib: Checkpoint shard size.
        session_soft_hours: Stop taking new steps after this long (see ``SessionClock``).
        session_hard_hours: Hard session limit of the runtime.
    """

    run_id: str
    model_preset: str
    tokenized: str
    objective: str
    seq_len: int
    micro_batch_size: int
    total_tokens: int
    learning_rate: float
    grad_accum_steps: int = 1
    mask_rate: float = 0.15
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.02
    warmup_steps: int | None = None
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    precision: str = "bf16"
    seed: int = 1234
    shuffle: bool = True
    cross_document_attention: bool = True
    lr_schedule: str = "cosine"
    decay_ratio: float = 0.2
    decay_tokens: int | None = None
    init_from_run: str | None = None
    init_from_step: int | None = None
    source_weights: dict[str, float] | None = None
    mask_rate_final: float | None = None
    mask_schedule_start: float = 0.0
    masking: str = "token"
    span_max_length: int = 5
    pmi_unit_share: float = 1.0
    pmi_max_tokens: int = 100_000_000
    pmi_min_count: int = 50
    pmi_min_pmi: float = 3.0
    pmi_max_pairs: int = 200_000
    pmi_discount_k: float = 0.0
    pmi_chunk_tokens: int | None = None
    pmi_max_unit_length: int | None = None
    pmi_max_ngram: int = 3
    pmi_min_doc_count: int = 5
    pmi_max_extension_share: float = 0.6
    pmi_source: str | None = None
    whole_word_masking: bool = False
    variant_share: float = 0.0
    attention: str = "sdpa"
    sparse_prediction: bool = False
    device: str = "auto"
    deterministic: bool = False
    compile: bool = False
    log_every_steps: int = 10
    eval_every_steps: int = 500
    eval_sequences: int = 256
    eval_mask_rate: float | None = None
    checkpoint_every_steps: int = 0
    checkpoint_every_minutes: float = 45.0
    checkpoint_at_tokens: tuple[int, ...] = ()
    max_shard_mib: float = 1024.0
    session_soft_hours: float = 10.5
    session_hard_hours: float = 12.0

    def __post_init__(self) -> None:
        if self.objective not in {"mlm", "clm"}:
            raise ValueError("objective must be 'mlm' or 'clm'")
        if self.precision not in {"bf16", "fp16", "fp32"}:
            raise ValueError("precision must be 'bf16', 'fp16' or 'fp32'")
        if self.warmup_steps is not None and not 1 <= self.warmup_steps <= self.total_steps:
            raise ValueError("warmup_steps must be in [1, total_steps]")
        if self.decay_tokens is not None and not 0 < self.decay_tokens <= self.total_tokens:
            raise ValueError("decay_tokens must be in (0, total_tokens]")
        if (self.init_from_run is None) != (self.init_from_step is None):
            raise ValueError("init_from_run and init_from_step are set together")
        if self.init_from_step is not None and not 0 < self.init_from_step < self.total_steps:
            raise ValueError("init_from_step must be in (0, total_steps)")
        if any(t <= 0 for t in self.checkpoint_at_tokens):
            raise ValueError("checkpoint_at_tokens must be positive")
        if self.total_tokens < self.tokens_per_step:
            raise ValueError("total_tokens is smaller than one optimizer step")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}")
        if not 0 < self.decay_ratio <= 1:
            raise ValueError("decay_ratio must be in (0, 1]")
        if not 0 < self.pmi_unit_share <= 1:
            raise ValueError("pmi_unit_share must be in (0, 1]")
        if min(self.pmi_max_tokens, self.pmi_min_count, self.pmi_max_pairs) < 1:
            raise ValueError("PMI token, count and pair limits must be positive")
        if self.pmi_discount_k < 0:
            raise ValueError("pmi_discount_k must be non-negative")
        if self.pmi_chunk_tokens is not None and self.pmi_chunk_tokens < 1:
            raise ValueError("pmi_chunk_tokens must be positive or null")
        if self.pmi_max_unit_length is not None and self.pmi_max_unit_length < 2:
            raise ValueError("pmi_max_unit_length must be >= 2 or null")
        if not 2 <= self.pmi_max_ngram <= 3:
            raise ValueError("pmi_max_ngram must be in [2, 3]")
        if not 0 < self.pmi_max_extension_share <= 1:
            raise ValueError("pmi_max_extension_share must be in (0, 1]")
        if self.pmi_min_doc_count < 1:
            raise ValueError("pmi_min_doc_count must be >= 1")
        if self.span_max_length < 1:
            raise ValueError("span_max_length must be >= 1")
        if self.masking not in MASKING_UNITS:
            raise ValueError(f"masking must be one of {MASKING_UNITS}")
        if self.attention not in ATTENTION_BACKENDS:
            raise ValueError(f"attention must be one of {ATTENTION_BACKENDS}")
        if not 0 <= self.mask_schedule_start < 1:
            raise ValueError("mask_schedule_start must be in [0, 1)")
        if self.mask_rate_final is not None and not 0 < self.mask_rate_final < 1:
            raise ValueError("mask_rate_final must be in (0, 1)")
        if not 0 <= self.variant_share <= 0.9:
            raise ValueError("variant_share must be in [0, 0.9]")
        if any(w < 0 for w in (self.source_weights or {}).values()):
            raise ValueError("source_weights must be non-negative")
        mlm_only = (
            self.masking != "token"
            or self.variant_share
            or self.mask_rate_final is not None
            or self.sparse_prediction
        )
        if mlm_only and self.objective != "mlm":
            raise ValueError("masking options apply to the MLM objective only")

    @property
    def tokens_per_step(self) -> int:
        """Tokens consumed by one optimizer step."""
        return self.seq_len * self.micro_batch_size * self.grad_accum_steps

    @property
    def total_steps(self) -> int:
        """Optimizer steps needed to reach :attr:`total_tokens`."""
        return math.ceil(self.total_tokens / self.tokens_per_step)

    @property
    def warmup(self) -> int:
        """Linear-warmup steps: :attr:`warmup_steps`, else the ratio (at least one)."""
        if self.warmup_steps is not None:
            return self.warmup_steps
        return max(1, round(self.total_steps * self.warmup_ratio))

    @property
    def decay_steps(self) -> int:
        """Steps of the WSD decay phase (at least one)."""
        if self.decay_tokens is not None:
            return max(1, math.ceil(self.decay_tokens / self.tokens_per_step))
        return max(1, round(self.total_steps * self.decay_ratio))

    def identity(self) -> dict[str, Any]:
        """Fields that define the trajectory; their hash gates strict resume."""
        data = asdict(self)
        identity = {key: data[key] for key in _IDENTITY_FIELDS}
        defaults = {f.name: f.default for f in fields(self)}
        for key in _OPTIONAL_IDENTITY_FIELDS:
            if data[key] != defaults[key]:
                identity[key] = data[key]
        return identity

    def identity_sha256(self) -> str:
        """Hash of :meth:`identity`."""
        return json_sha256(self.identity())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly view with derived step counts."""
        data = asdict(self)
        data.update(
            tokens_per_step=self.tokens_per_step,
            total_steps=self.total_steps,
            warmup=self.warmup,
        )
        return data

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> PretrainConfig:
        """Build from a mapping; unknown keys raise ``TypeError``."""
        values = dict(data)
        values.pop("version", None)
        if values.get("checkpoint_at_tokens") is not None:
            values["checkpoint_at_tokens"] = tuple(
                int(float(t)) for t in values["checkpoint_at_tokens"]
            )
        if "betas" in values:
            values["betas"] = tuple(float(b) for b in values["betas"])
        if values.get("source_weights") is not None:
            values["source_weights"] = {
                str(k): float(v) for k, v in values["source_weights"].items()
            }
        for key in (
            "total_tokens",
            "pmi_max_tokens",
            "pmi_min_count",
            "pmi_max_pairs",
            "pmi_chunk_tokens",
            "pmi_min_doc_count",
            "decay_tokens",
        ):
            if key in values:
                values[key] = None if values[key] is None else int(float(values[key]))
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PretrainConfig:
        """Load a YAML configuration file."""
        with Path(path).open(encoding="utf-8") as stream:
            return cls.from_mapping(yaml.safe_load(stream))
