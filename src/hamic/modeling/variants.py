"""Experimental ModernBERT variants for architecture ablations.

A preset may carry a ``variants`` mapping. :func:`apply_variants` then swaps the
attention, encoder-layer and base-model classes of a freshly built
``ModernBertForMaskedLM`` for the subclasses below. Every original parameter keeps its
name and its initial value, so a variant and the baseline built with the same seed
start from identical shared weights. New parameters are initialized deterministically
(no random draws), mostly so that the variant starts as the plain residual network.

Options (all off by default):

``value_residual``
    ResFormer (Zhou et al., ACL 2025): every layer after the first mixes its values
    with the first layer's values, ``v = a * v + b * v_1`` with learnable ``a, b``
    (initialized to 0.5).
``attention_gate``
    Gated attention (Qiu et al., NeurIPS 2025): ``"headwise"`` or ``"elementwise"``
    sigmoid gate on the attention output before ``Wo``, computed from the attention
    input. Zero init, so the gate starts at 0.5 everywhere.
``canon``
    Canon layers (Allen-Zhu, 2025), bidirectional form: ``x + conv3(x)`` with a
    depthwise kernel of width 3 on the attention and MLP inputs. Neighbors in another
    document or in padding are skipped. Zero init, so the layer starts as identity.
``dca_k``
    k-DeepCrossAttention (Heddes et al., 2025): queries, keys and values each read
    their own input-dependent mix (GRN-v3) of the embedding, the sum of older block
    outputs and the last ``k`` block outputs. Initialized to the plain residual sum.

A variant model saves as a standard ModernBERT checkpoint whose ``config.json`` carries
``hamic_variants``; :func:`load_with_variants` rebuilds any ModernBERT task model (masked
LM, sequence/token classification, QA) with the same variants and loads the weights.
Plain ``from_pretrained`` would silently re-initialize the variant parameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

__all__ = ["VARIANT_OPTIONS", "apply_variants", "load_with_variants", "validate_variants"]

VARIANT_OPTIONS = ("value_residual", "attention_gate", "canon", "dca_k")
_GATES = ("headwise", "elementwise")


def validate_variants(variants: dict[str, Any] | None) -> dict[str, Any]:
    """Return a normalized copy of ``variants``; raise on unknown or invalid options."""
    data = dict(variants or {})
    unknown = set(data) - set(VARIANT_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown model variants: {sorted(unknown)}")
    out: dict[str, Any] = {}
    if data.get("value_residual"):
        out["value_residual"] = True
    gate = data.get("attention_gate")
    if gate not in (None, False, "none"):
        if gate not in _GATES:
            raise ValueError(f"attention_gate must be one of {_GATES}")
        out["attention_gate"] = gate
    if data.get("canon"):
        out["canon"] = True
    k = data.get("dca_k")
    if k is not None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("dca_k must be a positive integer")
        out["dca_k"] = k
    return out


# -- building blocks -------------------------------------------------------------------


class Canon(nn.Module):
    """``x + w_left * x[s-1] + w_mid * x[s] + w_right * x[s+1]`` (depthwise, zero init)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3, hidden_size))

    def forward(self, x: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        prev = F.pad(x, (0, 0, 1, 0))[:, :-1] * left
        nxt = F.pad(x, (0, 0, 0, 1))[:, 1:] * right
        return x + prev * self.weight[0] + x * self.weight[1] + nxt * self.weight[2]


class CrossLayerMix(nn.Module):
    """Three GRN-v3 mixes (for Q, K, V) of a stack of ``columns`` block outputs.

    ``mix_j = sum_c G_c * (b_jc + relu(w_j . G_c))`` with ``b = 1`` and ``w = 0`` at
    init, which is the plain residual sum.
    """

    def __init__(self, columns: int, hidden_size: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(3, columns, hidden_size))
        self.weight = nn.Parameter(torch.zeros(3, hidden_size))

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        # stack: [columns, batch, seq, hidden] -> [3, batch, seq, hidden]
        static = torch.einsum("cbsd,jcd->jbsd", stack, self.bias.to(stack.dtype))
        scores = torch.relu(torch.einsum("cbsd,jd->jcbs", stack, self.weight.to(stack.dtype)))
        dynamic = torch.einsum("jcbs,cbsd->jbsd", scores, stack)
        return static + dynamic


# -- subclasses ------------------------------------------------------------------------


def _modernbert() -> Any:
    from transformers.models.modernbert import modeling_modernbert

    return modeling_modernbert


def _attention_class() -> type:
    mb = _modernbert()

    class HamicModernBertAttention(mb.ModernBertAttention):  # type: ignore[misc,name-defined]
        def setup_variants(self, variants: dict[str, Any]) -> None:
            config = self.config
            heads = config.num_attention_heads
            self.value_residual = bool(variants.get("value_residual")) and self.layer_idx > 0
            if self.value_residual:
                self.value_mix = nn.Parameter(torch.full((2,), 0.5))
            self.gate_mode = variants.get("attention_gate")
            if self.gate_mode is not None:
                width = heads if self.gate_mode == "headwise" else config.hidden_size
                self.gate = nn.Linear(config.hidden_size, width, bias=True)
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            qkv_inputs: torch.Tensor | None = None,
            state: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            input_shape = hidden_states.shape[:-1]
            heads = self.config.num_attention_heads
            if qkv_inputs is None:
                qkv = self.Wqkv(hidden_states).view(*input_shape, 3, heads, self.head_dim)
                query, key, value = qkv.unbind(dim=-3)
                gate_input = hidden_states
            else:
                weight = self.Wqkv.weight.view(3, -1, self.Wqkv.in_features)
                bias = None if self.Wqkv.bias is None else self.Wqkv.bias.view(3, -1)
                query, key, value = (
                    F.linear(qkv_inputs[j], weight[j], None if bias is None else bias[j]).view(
                        *input_shape, heads, self.head_dim
                    )
                    for j in range(3)
                )
                gate_input = qkv_inputs[0]
            if state is not None and getattr(self, "value_residual", False):
                mix = self.value_mix.to(value.dtype)
                value = mix[0] * value + mix[1] * state["first_values"]
            elif state is not None and self.layer_idx == 0 and state.get("keep_first_values"):
                state["first_values"] = value

            query, key, value = (t.transpose(1, 2) for t in (query, key, value))
            mb = _modernbert()
            cos, sin = position_embeddings  # type: ignore[misc]
            query, key = mb.apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)
            attention = mb.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, mb.eager_attention_forward
            )
            attn_output, attn_weights = attention(
                self,
                query,
                key,
                value,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.head_dim**-0.5,
                sliding_window=self.sliding_window,
                deterministic=self.deterministic_flash_attn,
                **kwargs,
            )
            if getattr(self, "gate_mode", None) is not None:
                gate = torch.sigmoid(self.gate(gate_input))
                if self.gate_mode == "headwise":
                    attn_output = attn_output * gate.unsqueeze(-1)
                else:
                    attn_output = attn_output * gate.view(*input_shape, heads, self.head_dim)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.out_drop(self.Wo(attn_output)), attn_weights

    return HamicModernBertAttention


def _layer_class() -> type:
    mb = _modernbert()

    class HamicModernBertEncoderLayer(mb.ModernBertEncoderLayer):  # type: ignore[misc,name-defined]
        def setup_variants(self, variants: dict[str, Any]) -> None:
            hidden = self.config.hidden_size
            self.canon = bool(variants.get("canon"))
            if self.canon:
                self.canon_attn = Canon(hidden)
                self.canon_mlp = Canon(hidden)
            k = variants.get("dca_k")
            self.dca = k is not None
            if k is not None:
                self.cross_mix = CrossLayerMix(int(k) + 2, hidden)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_embeddings: torch.Tensor | None = None,
            state: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            state = state if state is not None else {}
            qkv_inputs = None
            if getattr(self, "dca", False):
                mixed = self.cross_mix(state["stack"])
                qkv_inputs = torch.stack([self.attn_norm(mixed[j]) for j in range(3)])
                attn_input = qkv_inputs[0]
            else:
                attn_input = self.attn_norm(hidden_states)
            if getattr(self, "canon", False):
                left, right = state["neighbors"]
                if qkv_inputs is None:
                    attn_input = self.canon_attn(attn_input, left, right)
                else:
                    qkv_inputs = torch.stack(
                        [self.canon_attn(qkv_inputs[j], left, right) for j in range(3)]
                    )
            attn_output, _ = self.attn(
                attn_input,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                qkv_inputs=qkv_inputs,
                state=state,
                **kwargs,
            )
            hidden_states = hidden_states + attn_output
            mlp_input = self.mlp_norm(hidden_states)
            if getattr(self, "canon", False):
                left, right = state["neighbors"]
                mlp_input = self.canon_mlp(mlp_input, left, right)
            output: torch.Tensor = hidden_states + self.mlp(mlp_input)
            return output

    return HamicModernBertEncoderLayer


def _neighbors(
    input_ids: torch.Tensor | None,
    attention_mask: Any,
    shape: tuple[int, int],
    bos_id: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[batch, seq, 1]`` masks: may a position read its left/right neighbor?"""
    batch, seq = shape
    valid = torch.ones(batch, seq, dtype=torch.bool, device=device)
    if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2:
        valid = attention_mask.to(torch.bool)
    starts = torch.zeros(batch, seq, dtype=torch.bool, device=device)
    if input_ids is not None and bos_id is not None:
        starts = input_ids == bos_id
    prev_valid = F.pad(valid, (1, 0))[:, :-1]
    next_valid = F.pad(valid, (0, 1))[:, 1:]
    next_start = F.pad(starts, (0, 1))[:, 1:]
    left = valid & prev_valid & ~starts
    right = valid & next_valid & ~next_start
    return left.unsqueeze(-1).to(dtype), right.unsqueeze(-1).to(dtype)


def _model_class() -> type:
    mb = _modernbert()

    class HamicModernBertModel(mb.ModernBertModel):  # type: ignore[misc,name-defined]
        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: Any = None,
            position_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> Any:
            from transformers.modeling_outputs import BaseModelOutput

            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
            for key in ("output_hidden_states", "output_attentions", "return_dict"):
                kwargs.pop(key, None)
            variants = self.config.hamic_variants
            hidden_states = self.embeddings(input_ids=input_ids, inputs_embeds=inputs_embeds)
            batch, seq = hidden_states.shape[:2]
            if position_ids is None:
                position_ids = torch.arange(seq, device=hidden_states.device).unsqueeze(0)
            mapping = attention_mask
            if not isinstance(mapping, dict):
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": hidden_states,
                    "attention_mask": attention_mask,
                }
                mapping = {
                    "full_attention": mb.create_bidirectional_mask(**mask_kwargs),
                    "sliding_attention": mb.create_bidirectional_sliding_window_mask(
                        **mask_kwargs
                    ),
                }
            position_embeddings = {
                layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
                for layer_type in set(self.config.layer_types)
            }
            state: dict[str, Any] = {"keep_first_values": bool(variants.get("value_residual"))}
            if variants.get("canon"):
                state["neighbors"] = _neighbors(
                    input_ids,
                    attention_mask,
                    (batch, seq),
                    self.config.bos_token_id,
                    hidden_states.device,
                    hidden_states.dtype,
                )
            k = variants.get("dca_k")
            embedding = hidden_states
            older = torch.zeros_like(hidden_states)
            recent: list[torch.Tensor] = []
            for layer in self.layers:
                if k is not None:
                    pad = [torch.zeros_like(hidden_states)] * (k - len(recent))
                    state["stack"] = torch.stack([embedding, older, *pad, *recent])
                previous = hidden_states
                hidden_states = layer(
                    hidden_states,
                    attention_mask=mapping[layer.attention_type],
                    position_embeddings=position_embeddings[layer.attention_type],
                    state=state,
                    **kwargs,
                )
                if k is not None:
                    recent.append(hidden_states - previous)
                    if len(recent) > k:
                        older = older + recent.pop(0)
            return BaseModelOutput(last_hidden_state=self.final_norm(hidden_states))

    return HamicModernBertModel


def apply_variants(model: Any, variants: dict[str, Any]) -> Any:
    """Turn a freshly built ``ModernBertForMaskedLM`` into the requested variant in place.

    Args:
        model: Masked-LM model from :func:`hamic.modeling.build_model`.
        variants: Options validated by :func:`validate_variants`; empty means baseline.

    Returns:
        ``model`` (unchanged when ``variants`` is empty).
    """
    variants = validate_variants(variants)
    if not variants:
        return model
    base = model.model
    base.config.hamic_variants = variants
    attention_class, layer_class = _attention_class(), _layer_class()
    for layer in base.layers:
        layer.__class__ = layer_class
        layer.attn.__class__ = attention_class
        layer.attn.setup_variants(variants)
        layer.setup_variants(variants)
    base.__class__ = _model_class()
    device = next(model.parameters()).device
    return model.to(device)


def _state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    single = model_dir / "model.safetensors"
    if single.is_file():
        return load_file(single)
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"No safetensors weights in {model_dir}")
    shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(model_dir / shard))
    return state


def load_with_variants(auto_class: Any, model_dir: str | Path, **kwargs: Any) -> Any:
    """``auto_class.from_pretrained(model_dir, **kwargs)`` that keeps HAMIC variants.

    Without ``hamic_variants`` in the config this is plain ``from_pretrained``. With
    them, the task model is built from the config, the variants are applied and every
    encoder weight (``model.*``) must be present in the checkpoint; only the task head
    may be new, and the pretraining head may be dropped.

    Args:
        auto_class: A Transformers ``AutoModelFor...`` class.
        model_dir: Directory written by ``save_pretrained``.
        **kwargs: Config overrides such as ``num_labels``.
    """
    from transformers import AutoConfig

    directory = Path(model_dir)
    config = AutoConfig.from_pretrained(directory, **kwargs)
    variants = getattr(config, "hamic_variants", None)
    if not variants:
        return auto_class.from_pretrained(directory, **kwargs)
    model = apply_variants(auto_class.from_config(config), variants)
    state = _state_dict(directory)
    missing, _unexpected = model.load_state_dict(state, strict=False)
    lost = [k for k in missing if k.startswith("model.")]
    if lost:
        raise ValueError(f"Checkpoint {directory} lacks encoder weights: {lost[:5]}")
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    return model.eval()
