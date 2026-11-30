"""Task heads that Transformers does not ship: a biaffine parser and an aspect classifier.

Both wrap a ModernBERT task model built by
:func:`hamic.modeling.variants.load_with_variants`, so encoder weights (and HAMIC variants)
load exactly as for the stock heads.

* :class:`BiaffineParser` (Dozat & Manning, 2017): every word, represented by its first
  sub-token, scores every other word and the root (position 0, ``<s>``) as its head with a
  biaffine product; the relation is a biaffine classifier over (dependent, head).
  Training uses gold heads for the relation loss; prediction takes the best head per word
  (no tree constraint) and the best relation for that head.
* :class:`AspectClassifier`: the sequence-classification head predicts, for every aspect
  of the domain, one of ``none`` or a polarity (``num_aspects * (1 + polarities)`` logits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

__all__ = ["AspectClassifier", "BiaffineParser", "HeadOutput"]

IGNORE = -100


@dataclass
class HeadOutput:
    """Loss (when labels are given) and the head's scores."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    arc_logits: torch.Tensor | None = None
    rel_logits: torch.Tensor | None = None


class _MLP(nn.Module):
    def __init__(self, inputs: int, outputs: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.drop(F.gelu(self.linear(x)))
        return out


class BiaffineParser(nn.Module):
    """Biaffine dependency parser on top of a ModernBERT token-classification model."""

    def __init__(
        self,
        base: Any,
        num_relations: int,
        arc_dim: int = 512,
        rel_dim: int = 128,
        dropout: float = 0.33,
    ) -> None:
        super().__init__()
        self.encoder = base.model
        self.config = base.config
        hidden = int(base.config.hidden_size)
        self.num_relations = num_relations
        self.arc_dep = _MLP(hidden, arc_dim, dropout)
        self.arc_head = _MLP(hidden, arc_dim, dropout)
        self.rel_dep = _MLP(hidden, rel_dim, dropout)
        self.rel_head = _MLP(hidden, rel_dim, dropout)
        self.arc_weight = nn.Parameter(torch.zeros(arc_dim + 1, arc_dim))
        self.rel_weight = nn.Parameter(torch.zeros(num_relations, rel_dim + 1, rel_dim + 1))

    @staticmethod
    def _ones(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.new_ones((*x.shape[:-1], 1))], dim=-1)

    def _relations(
        self, dep: torch.Tensor, head: torch.Tensor, heads: torch.Tensor
    ) -> torch.Tensor:
        """Relation logits ``(B, L, R)`` of each position with head ``heads``."""
        index = heads.clamp(min=0).unsqueeze(-1).expand(-1, -1, head.size(-1))
        chosen = torch.gather(head, 1, index)
        return torch.einsum(
            "bli,rij,blj->blr", self._ones(dep), self.rel_weight, self._ones(chosen)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        heads: torch.Tensor | None = None,
    ) -> HeadOutput:
        """Scores of every (dependent, head) pair; losses when gold ``heads``/``labels`` given.

        Args:
            input_ids: Sub-token ids ``(B, L)``.
            attention_mask: 1 for real sub-tokens, 0 for padding.
            word_mask: 1 at the first sub-token of every word (the candidate heads, with
                position 0 for the root).
            labels: Relation id at word positions, ``-100`` elsewhere.
            heads: Position of the gold head at word positions, ``-100`` elsewhere.
        """
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        # The head is small: score in float32 (masking with -1e9 overflows fp16).
        with torch.autocast(hidden.device.type, enabled=False):
            return self._score(hidden.float(), word_mask, labels, heads)

    def _score(
        self,
        hidden: torch.Tensor,
        word_mask: torch.Tensor,
        labels: torch.Tensor | None,
        heads: torch.Tensor | None,
    ) -> HeadOutput:
        arc_dep, arc_head = self.arc_dep(hidden), self.arc_head(hidden)
        rel_dep, rel_head = self.rel_dep(hidden), self.rel_head(hidden)
        arc = torch.einsum("bxi,ij,byj->bxy", self._ones(arc_dep), self.arc_weight, arc_head)
        candidate = word_mask.bool().clone()
        candidate[:, 0] = True
        arc = arc.masked_fill(~candidate.unsqueeze(1), -1e9)
        loss = None
        if heads is not None and labels is not None:
            words = heads != IGNORE
            arc_loss = F.cross_entropy(arc[words], heads[words])
            rel = self._relations(rel_dep, rel_head, heads)
            rel_loss = F.cross_entropy(rel[words], labels[words].clamp(min=0))
            loss = arc_loss + rel_loss
        predicted = arc.argmax(-1)
        return HeadOutput(
            loss=loss,
            arc_logits=arc,
            rel_logits=self._relations(rel_dep, rel_head, predicted),
        )


class AspectClassifier(nn.Module):
    """``none`` or a polarity for every aspect, from a sequence-classification model."""

    def __init__(self, base: Any, num_aspects: int, num_classes: int) -> None:
        super().__init__()
        self.base = base
        self.config = base.config
        self.num_aspects = num_aspects
        self.num_classes = num_classes

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aspect_labels: torch.Tensor | None = None,
    ) -> HeadOutput:
        """Logits ``(B, aspects, classes)``; class 0 is ``none``."""
        logits = self.base(input_ids=input_ids, attention_mask=attention_mask).logits
        logits = logits.float().view(-1, self.num_aspects, self.num_classes)
        loss = None
        if aspect_labels is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), aspect_labels.flatten())
        return HeadOutput(loss=loss, logits=logits)
