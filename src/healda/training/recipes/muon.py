# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NorMuon + AdamW, the training recipe of HealDA v2: optimizer, lr schedule and
initialisation.

A loop selects it with ``recipe="muon"`` and passes the fields of ``MuonRecipe`` as
``recipe_args``.

Every 2-D weight inside a transformer block with both dimensions >= ``MUON_MIN_DIM`` goes to
NorMuon, except the adaLN modulation linears. A fused qkv weight is orthogonalised as three
blocks (q, k, v). Everything else (embeddings, tokenizer, decoder, adaLN, norms, biases and
the obs attention key/value projections) goes to AdamW with the loop's ``lr``,
``adam_beta2``, ``adam_eps`` and ``weight_decay``, and no decay on 1-D parameters unless
``weight_decay_biases``. dion's default ``adjust_lr="spectral_norm"`` scales each NorMuon
block's lr by sqrt(rows / cols).

Training needs ``dion`` (github.com/microsoft/dion), the ``muon`` extra: ``uv sync --extra
muon``.
"""

import dataclasses
import math
import re
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from healda.models.dit import TransformerBlock
from healda.training.loop import TrainingLoopBase

BLOCK = re.compile(r"(?:^|\.)transformer_blocks\.\d+\.")
ADALN = re.compile(r"\.(norm1|obs_attn_norm|temporal_attn_norm)\.linear\b")
MUON_MIN_DIM = 256
ADAMW_BETA1 = 0.9


@dataclasses.dataclass(frozen=True)
class MuonRecipe:
    muon_lr: float = 0.01
    # Cautious weight decay on the NorMuon matrices.
    muon_wd: float = 0.01
    muon_mu: float = 0.95
    muon_beta2: float = 0.95
    # "wsd": warmup, flat, then 1 - sqrt decay over decay_imgs to wsd_floor of the peak lr.
    # "cosine": the loop's own schedule.
    lr_schedule: str = "wsd"
    wsd_floor: float = 0.01
    # Set False to reproduce the original observation projection initialization.
    obs_qo_orthogonal: bool = True


def _blocks(net: nn.Module) -> list[tuple[str, TransformerBlock]]:
    return [(n, m) for n, m in net.named_modules() if isinstance(m, TransformerBlock)]


def _adaln_norms(block: TransformerBlock) -> list[nn.Module]:
    # temporal_attn_norm exists only on blocks built with temporal attention.
    norms = (
        block.norm1,
        block.obs_attn_norm,
        getattr(block, "temporal_attn_norm", None),
    )
    return [n for n in norms if n is not None]


def _row_blocks_orthogonal_(linear: nn.Linear, row_blocks: int) -> None:
    out_features, in_features = linear.weight.shape
    gain = math.sqrt(out_features / row_blocks / in_features)
    with torch.no_grad():
        for chunk in linear.weight.chunk(row_blocks, dim=0):
            chunk.copy_(nn.init.orthogonal_(torch.empty_like(chunk), gain=gain))


def _attn_linears(attn: nn.Module) -> list[tuple[nn.Linear, int]]:
    if hasattr(attn, "qkv"):
        return [(attn.qkv, 3), (attn.proj, 1)]
    return [(attn.to_q, 1), (attn.to_k, 1), (attn.to_v, 1), (attn.to_out[0], 1)]


def _nor_muon():
    try:
        from dion import NorMuon
    except ImportError as e:
        raise ImportError("training with Muon needs dion: uv sync --extra muon") from e
    return NorMuon


def check(args: dict[str, Any]) -> None:
    MuonRecipe(**args)  # rejects unknown recipe_args
    _nor_muon()


def init_network(net: nn.Module, args: dict[str, Any]) -> None:
    """Orthogonally initialize attention and MLP weights and zero adaLN linears."""
    cfg = MuonRecipe(**args)
    blocks = _blocks(net)
    for _, block in blocks:
        for attn in (block.attn1, block.temporal_attn):
            if attn is not None:
                for linear, row_blocks in _attn_linears(attn):
                    _row_blocks_orthogonal_(linear, row_blocks)
        _row_blocks_orthogonal_(block.ff.net[0].proj, 1)
        _row_blocks_orthogonal_(block.ff.net[2], 1)
        for norm in _adaln_norms(block):
            nn.init.zeros_(norm.linear.weight)
            if norm.linear.bias is not None:
                nn.init.zeros_(norm.linear.bias)

    # Draw these last to preserve the seeded initialization of all other layers.
    if cfg.obs_qo_orthogonal:
        for _, block in blocks:
            if block.obs_attn is not None:
                _row_blocks_orthogonal_(block.obs_attn.q_proj, 1)
                _row_blocks_orthogonal_(block.obs_attn.out_proj, 1)


def is_muon(name: str, param: torch.Tensor) -> bool:
    return (
        BLOCK.search(name) is not None
        and name.endswith(".weight")
        and param.ndim == 2
        and min(param.shape) >= MUON_MIN_DIM
        and not ADALN.search(name)
    )


def _row_splits(name: str, shape: tuple[int, int]) -> tuple[int, ...] | None:
    if name.endswith(".qkv.weight"):
        return (shape[0] // 3,) * 3
    return None


def _ensure_dynamo_recompile_limit(num_signatures: int) -> None:
    import torch._dynamo

    config = torch._dynamo.config
    name = (
        "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    )
    setattr(config, name, max(int(getattr(config, name)), num_signatures))


def param_groups(loop, named_params, cfg: MuonRecipe) -> list[dict]:
    muon: dict[tuple, list[torch.Tensor]] = {}
    adamw: dict[bool, list[torch.Tensor]] = {}
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if isinstance(param, DTensor):
            raise ValueError("the muon recipe supports DDP only, not FSDP")
        if is_muon(name, param):
            key = (tuple(param.shape), _row_splits(name, tuple(param.shape)))
            muon.setdefault(key, []).append(param)
        else:
            decayed = param.ndim > 1 or loop.weight_decay_biases
            adamw.setdefault(decayed, []).append(param)

    groups = [
        {
            "params": params,
            "algorithm": "adamw",
            "lr": loop.lr,
            "base_lr": loop.lr,
            "beta1": ADAMW_BETA1,
            "beta2": loop.adam_beta2,
            "epsilon": loop.adam_eps,
            "weight_decay": loop.weight_decay if decayed else 0.0,
        }
        for decayed, params in sorted(adamw.items())
    ]
    for (_, split), params in sorted(
        muon.items(), key=lambda kv: (kv[0][0], kv[0][1] or ())
    ):
        group = {
            "params": params,
            "algorithm": "normuon",
            "lr": cfg.muon_lr,
            "base_lr": cfg.muon_lr,
            "mu": cfg.muon_mu,
            "muon_beta2": cfg.muon_beta2,
            "weight_decay": cfg.muon_wd,
            "cautious_wd": True,
            "nesterov": True,
        }
        if split is not None:
            group["split_sizes"] = split
        groups.append(group)
    return groups


def build_optimizer(loop, named_params, args: dict[str, Any]):
    NorMuon = _nor_muon()

    groups = param_groups(loop, named_params, MuonRecipe(**args))
    muon_groups = [g for g in groups if g["algorithm"] == "normuon"]
    _ensure_dynamo_recompile_limit(
        sum(len(g.get("split_sizes", (None,))) for g in muon_groups)
    )
    if not dist.is_initialized() or dist.get_rank() == 0:
        n_muon = sum(p.numel() for g in muon_groups for p in g["params"])
        n_adamw = sum(
            p.numel() for g in groups if g["algorithm"] == "adamw" for p in g["params"]
        )
        print(
            f"[muon recipe] muon {n_muon:_} elements in {len(muon_groups)} shape groups; "
            f"adamw {n_adamw:_}"
        )
    in_group = dist.is_initialized() and dist.get_world_size() > 1
    return NorMuon(
        groups,
        distributed_mesh=dist.group.WORLD if in_group else None,
        epsilon=loop.adam_eps,
        use_triton=False,
        use_polar_express=True,
    )


def lr_scale(loop, cur_nimg: float, args: dict[str, Any]) -> float:
    cfg = MuonRecipe(**args)
    if cfg.lr_schedule == "cosine":
        return TrainingLoopBase.lr_scale(loop, cur_nimg)
    if cfg.lr_schedule != "wsd":
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    warmup = loop.lr_rampup_img
    if cur_nimg < warmup:
        return cur_nimg / warmup
    cooldown_start = warmup + loop.flat_imgs
    if cur_nimg < cooldown_start:
        return 1.0
    progress = (cur_nimg - cooldown_start) / loop.decay_imgs
    return max(cfg.wsd_floor, 1.0 - math.sqrt(min(progress, 1.0)))
