"""Task heads that Transformers does not ship (parser, nested-NER tagger, aspect classifier).

All wrap a Transformers task model built by
:func:`hamic.modeling.variants.load_with_variants` (a HAMIC ModernBERT with its variants, or
any other encoder such as PhoBERT), so encoder weights load exactly as for the stock
heads.

* :class:`BiaffineParser` (Dozat & Manning, 2017): every word, represented by its first
  sub-token, scores every other word and the root (position 0, ``<s>``) as its head with a
  biaffine product; the relation is a biaffine classifier over (dependent, head).
  Training uses gold heads for the relation loss. Prediction decodes the highest-scoring
  tree with exactly one root (:func:`mst_heads`, Chu-Liu-Edmonds), as the CoNLL 2018
  evaluation accepts only trees, then the best relation for each chosen head. The head
  is new, so it trains with its own (larger) learning rate (``new_parameters``).
* :class:`NestedTagger`: one BIO layer per nesting level from the token-classification
  head (``levels * labels`` logits per sub-token).
* :class:`AspectClassifier`: the sequence-classification head predicts, for every aspect
  of the domain, one of ``none`` or a polarity (``num_aspects * (1 + polarities)`` logits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

__all__ = ["AspectClassifier", "BiaffineParser", "HeadOutput", "NestedTagger", "mst_heads"]

IGNORE = -100


@dataclass
class HeadOutput:
    """Loss (when labels are given) and the head's scores."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    arc_logits: torch.Tensor | None = None
    rel_dep: torch.Tensor | None = None
    rel_head: torch.Tensor | None = None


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
        self.encoder = base.base_model  # ``model`` (ModernBERT), ``roberta`` (PhoBERT)...
        self.config = base.config
        hidden = int(base.config.hidden_size)
        self.num_relations = num_relations
        self.arc_dep = _MLP(hidden, arc_dim, dropout)
        self.arc_head = _MLP(hidden, arc_dim, dropout)
        self.rel_dep = _MLP(hidden, rel_dim, dropout)
        self.rel_head = _MLP(hidden, rel_dim, dropout)
        self.arc_weight = nn.Parameter(torch.zeros(arc_dim + 1, arc_dim))
        self.rel_weight = nn.Parameter(torch.zeros(num_relations, rel_dim + 1, rel_dim + 1))

    def new_parameters(self) -> list[nn.Parameter]:
        """Parameters of the parsing head (everything but the pretrained encoder)."""
        return [p for name, p in self.named_parameters() if not name.startswith("encoder.")]

    @staticmethod
    def _ones(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.new_ones((*x.shape[:-1], 1))], dim=-1)

    def relations(
        self, rel_dep: torch.Tensor, rel_head: torch.Tensor, heads: torch.Tensor
    ) -> torch.Tensor:
        """Relation logits ``(B, L, R)`` of each position given head positions ``heads``."""
        index = heads.clamp(min=0).unsqueeze(-1).expand(-1, -1, rel_head.size(-1))
        chosen = torch.gather(rel_head, 1, index)
        return torch.einsum(
            "bli,rij,blj->blr", self._ones(rel_dep), self.rel_weight, self._ones(chosen)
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
            rel = self.relations(rel_dep, rel_head, heads)
            rel_loss = F.cross_entropy(rel[words], labels[words].clamp(min=0))
            loss = arc_loss + rel_loss
        return HeadOutput(loss=loss, arc_logits=arc, rel_dep=rel_dep, rel_head=rel_head)


class NestedTagger(nn.Module):
    """``levels`` BIO layers (outermost first) from a token-classification model."""

    def __init__(self, base: Any, levels: int, num_labels: int) -> None:
        super().__init__()
        self.base = base
        self.config = base.config
        self.levels = levels
        self.num_labels = num_labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_labels: torch.Tensor | None = None,
    ) -> HeadOutput:
        """Logits ``(B, L, levels, labels)``; ``layer_labels`` is ``(B, L, levels)``."""
        logits = self.base(input_ids=input_ids, attention_mask=attention_mask).logits
        logits = logits.float().view(*logits.shape[:2], self.levels, self.num_labels)
        loss = None
        if layer_labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.num_labels),
                layer_labels.reshape(-1),
                ignore_index=IGNORE,
            )
        return HeadOutput(loss=loss, logits=logits)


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


# -- maximum spanning tree -------------------------------------------------------------


def _cycle(tree: np.ndarray) -> np.ndarray | None:
    """Boolean mask of one cycle of ``tree`` (``tree[i]`` is the head of ``i``), if any."""
    state = np.zeros(len(tree), dtype=np.int8)  # 0 unseen, 1 on the current walk, 2 done
    state[0] = 2
    for start in range(1, len(tree)):
        path = []
        node = start
        while state[node] == 0:
            state[node] = 1
            path.append(node)
            node = int(tree[node])
        if state[node] == 1:  # walked back into the current path: a cycle
            mask = np.zeros(len(tree), dtype=bool)
            mask[path[path.index(node) :]] = True
            return mask
        state[path] = 2
    return None


def _chu_liu_edmonds(scores: np.ndarray) -> np.ndarray:
    """Maximum spanning arborescence rooted at 0; ``scores[dep, head]``."""
    scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    scores[0] = -np.inf
    scores[0, 0] = 0
    tree = scores.argmax(axis=1)
    cycle = _cycle(tree)
    if cycle is None:
        return tree
    cycle_nodes = np.where(cycle)[0]
    rest = np.where(~cycle)[0]
    cycle_edges = scores[cycle_nodes, tree[cycle_nodes]]
    cycle_score = cycle_edges.sum()
    # A node outside the cycle heading the cycle: breaks the cycle at the best place.
    into = scores[np.ix_(cycle_nodes, rest)] - cycle_edges[:, None] + cycle_score
    into_best = into.argmax(axis=0)
    # A cycle node heading a node outside it.
    out = scores[np.ix_(rest, cycle_nodes)]
    out_best = out.argmax(axis=1)
    n = len(rest)
    contracted = np.full((n + 1, n + 1), -np.inf)
    contracted[:n, :n] = scores[np.ix_(rest, rest)]
    contracted[n, :n] = into[into_best, np.arange(n)]
    contracted[:n, n] = out[np.arange(n), out_best]
    sub = _chu_liu_edmonds(contracted)
    result: np.ndarray = tree.copy()
    for i, node in enumerate(rest):
        head = sub[i]
        result[node] = rest[head] if head < n else cycle_nodes[out_best[i]]
    entry = sub[n]  # the outside node heading the cycle
    result[cycle_nodes[into_best[entry]]] = rest[entry]
    return result


def mst_heads(scores: np.ndarray) -> list[int]:
    """Best tree over ``n`` words with exactly one root word.

    Args:
        scores: ``(n + 1, n + 1)`` log-probabilities, ``scores[dep, head]``; index 0 is the
            root (its row is ignored).

    Returns:
        Heads of words ``1..n`` (``0``: the root), a list of length ``n``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    tree = _chu_liu_edmonds(scores)
    roots = np.where(tree[1:] == 0)[0] + 1
    if len(roots) > 1:  # keep the root word whose tree scores best
        best, best_score = tree, -np.inf
        for root in roots:
            forced = scores.copy()
            forced[1:, 0] = -np.inf
            forced[root, 0] = scores[root, 0]
            candidate = _chu_liu_edmonds(forced)
            total = forced[np.arange(1, len(candidate)), candidate[1:]].sum()
            if total > best_score:
                best, best_score = candidate, total
        tree = best
    return [int(h) for h in tree[1:]]
