# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AdamW (or Adam, ``opt="adam"``) on the loop's warmup, flat, cosine schedule.

The first HealDA v2 release and every earlier checkpoint trained with it; a loop.json
without a recipe means it. Takes no ``recipe_args``.

Weights get the loop's ``weight_decay``, 1-D parameters none unless
``weight_decay_biases``. Parameters whose name starts with ``embed_v2_patch`` train at
``lr_obs``, the rest at ``lr``.
"""

from typing import Any

import torch
from torch import nn

from healda.training.loop import TrainingLoopBase

OBS_PARAM_PREFIX = "embed_v2_patch"


def check(args: dict[str, Any]) -> None:
    if args:
        raise ValueError(f"the adamw recipe takes no recipe_args, got {sorted(args)}")


def init_network(net: nn.Module, args: dict[str, Any]) -> None:
    """The modules' own initialisation."""
    check(args)


def _groups(loop, params: list[torch.Tensor], lr: float) -> list[dict]:
    if loop.weight_decay_biases:
        return [{"params": params, "lr": lr, "base_lr": lr}]
    weights = [p for p in params if p.ndim > 1]
    biases = [p for p in params if p.ndim <= 1]
    return [
        {"params": weights, "lr": lr, "base_lr": lr, "weight_decay": loop.weight_decay},
        {"params": biases, "lr": lr, "base_lr": lr, "weight_decay": 0.0},
    ]


def build_optimizer(loop, named_params, args: dict[str, Any]):
    check(args)
    xfmr = [p for name, p in named_params if not name.startswith(OBS_PARAM_PREFIX)]
    obs = [p for name, p in named_params if name.startswith(OBS_PARAM_PREFIX)]
    groups = []
    if xfmr:
        groups += _groups(loop, xfmr, loop.lr)
    if obs:
        groups += _groups(loop, obs, loop.lr_obs)

    impl = {"foreach": True} if loop.adam_impl == "foreach" else {"fused": True}
    if loop.opt == "adamw":
        return torch.optim.AdamW(
            groups,
            betas=(0.9, loop.adam_beta2),
            eps=loop.adam_eps,
            weight_decay=loop.weight_decay,
            **impl,
        )
    return torch.optim.Adam(
        groups, betas=(0.9, loop.adam_beta2), eps=loop.adam_eps, **impl
    )


def lr_scale(loop, cur_nimg: float, args: dict[str, Any]) -> float:
    return TrainingLoopBase.lr_scale(loop, cur_nimg)
