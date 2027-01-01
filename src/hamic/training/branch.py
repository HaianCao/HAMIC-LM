"""Decay branches cut from a constant-learning-rate trunk.

One trunk per arm runs at the peak learning rate and checkpoints at token milestones
(``checkpoint_at_tokens``). A branch restores the trunk checkpoint of a milestone and runs
a linear WSD decay from there, so one trunk yields a finished model at every milestone
without training from scratch (Hägele et al., 2024).
"""

from __future__ import annotations

import math
from typing import Any

from hamic.training.config import PretrainConfig

__all__ = ["branch_config"]

_TRUNK_ONLY = ("checkpoint_at_tokens",)


def branch_config(
    trunk: dict[str, Any], at_tokens: float, decay_share: float, run_id: str
) -> dict[str, Any]:
    """Configuration of a decay branch starting at the trunk checkpoint of ``at_tokens``.

    Args:
        trunk: The trunk's configuration mapping (as in its YAML file).
        at_tokens: Milestone in tokens; the branch starts at the first trunk step reaching
            it (the step ``checkpoint_at_tokens`` checkpoints).
        decay_share: Decay length as a share of ``at_tokens`` (0.2: 0.2B for the 1B mark).
        run_id: Run id of the branch.

    Returns:
        The branch's configuration mapping. The decay starts exactly at the branch step
        and lasts a whole number of optimizer steps.
    """
    if not 0 < decay_share <= 1:
        raise ValueError("decay_share must be in (0, 1]")
    config = PretrainConfig.from_mapping(trunk)
    if config.warmup_steps is None:
        raise ValueError("the trunk must fix warmup_steps, so the branch shares its warmup")
    per_step = config.tokens_per_step
    step = math.ceil(at_tokens / per_step)
    if not config.warmup <= step <= config.total_steps:
        raise ValueError(f"milestone step {step} is not inside the trunk's constant phase")
    if config.lr_schedule != "constant" and step == config.total_steps:
        raise ValueError("only a constant-rate trunk can be branched at its last step")
    decay = math.ceil(decay_share * at_tokens / per_step)
    branch = {k: v for k, v in trunk.items() if k not in _TRUNK_ONLY}
    branch.update(
        run_id=run_id,
        total_tokens=(step + decay) * per_step,
        lr_schedule="wsd",
        decay_tokens=decay * per_step,
        init_from_run=config.run_id,
        init_from_step=step,
    )
    branch.pop("decay_ratio", None)
    PretrainConfig.from_mapping(branch)  # validate
    return branch
