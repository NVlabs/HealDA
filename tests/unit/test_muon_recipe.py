# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from healda.cli.train import LOOPS
from healda.models.dit import TransformerBlock
from healda.training.loop import TrainingLoopBase
from healda.training.recipes import muon

DIM, EMB = 256, 128
LOOP = LOOPS["v2-nnja-latlon-muon"]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(DIM, DIM)
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock(
                DIM,
                4,
                DIM // 4,
                emb_channels=EMB,
                attention_backend="disk-nest:14",
                temporal_attention=True,
                activation_fn="gelu-approximate",
                obs_cross_attention=True,
                obs_token_dim=32,
                obs_q_heads=16,
            )
            for _ in range(2)
        )


def test_param_groups_follow_the_recipe():
    net = Net()
    groups = muon.param_groups(
        LOOP, list(net.named_parameters()), muon.MuonRecipe(**LOOP.recipe_args)
    )
    group_of = {id(p): g["algorithm"] for g in groups for p in g["params"]}
    on_muon = {n for n, p in net.named_parameters() if group_of[id(p)] == "normuon"}
    assert len(group_of) == len(list(net.parameters()))

    per_block = {
        "attn1.qkv.weight",
        "attn1.proj.weight",
        "temporal_attn.qkv.weight",
        "temporal_attn.proj.weight",
        "ff.net.0.proj.weight",
        "ff.net.2.weight",
        "obs_attn.q_proj.weight",
        "obs_attn.out_proj.weight",
    }
    assert on_muon == {
        f"transformer_blocks.{i}.{n}" for i in range(2) for n in per_block
    }

    for g in groups:
        if g["algorithm"] == "normuon":
            assert (g["lr"], g["weight_decay"], g["mu"], g["muon_beta2"]) == (
                0.01,
                0.01,
                0.95,
                0.95,
            )
            assert g["cautious_wd"] and g["nesterov"]
            assert "adjust_lr" not in g
            shape = tuple(g["params"][0].shape)
            if shape == (3 * DIM, DIM):
                assert g["split_sizes"] == (DIM,) * 3
            else:
                assert "split_sizes" not in g
        else:
            assert (g["lr"], g["beta1"], g["beta2"], g["epsilon"]) == (
                2e-4,
                0.9,
                0.95,
                1e-8,
            )
            ndims = {p.ndim for p in g["params"]}
            assert g["weight_decay"] == (0.05 if ndims != {1} else 0.0)
            assert ndims == {1} or 1 not in ndims


def test_normuon_settings(monkeypatch):
    dion = pytest.importorskip("dion")
    kwargs = {}
    normuon = dion.NorMuon

    def spy(groups, **kw):
        kwargs.update(kw)
        return normuon(groups, **kw)

    monkeypatch.setattr(dion, "NorMuon", spy)
    net = Net()
    opt = muon.build_optimizer(LOOP, list(net.named_parameters()), LOOP.recipe_args)
    assert kwargs["use_triton"] is False and kwargs["use_polar_express"] is True
    assert kwargs["epsilon"] == 1e-8 and kwargs["distributed_mesh"] is None
    for g in opt.param_groups:
        if g["algorithm"] == "normuon":
            assert g["adjust_lr"] == "spectral_norm"
            assert g["cautious_wd"] and g["nesterov"]


def test_init_is_orthogonal_per_qkv_block_and_adaln_zero():
    net = Net()
    muon.init_network(net, {})
    block = net.transformer_blocks[0]
    for chunk in block.attn1.qkv.weight.chunk(3, dim=0):
        gain = math.sqrt(chunk.shape[0] / chunk.shape[1])
        assert torch.linalg.matrix_norm(chunk, 2).item() == pytest.approx(
            gain, rel=1e-3
        )
    for norm in (block.norm1, block.obs_attn_norm, block.temporal_attn_norm):
        assert not norm.linear.weight.any() and not norm.linear.bias.any()


def test_observation_init_changes_only_query_and_output_weights():
    def initialized(args):
        torch.manual_seed(71)
        net = Net()
        muon.init_network(net, args)
        return net.state_dict()

    torch.manual_seed(71)
    original = Net().state_dict()
    preset = initialized(LOOP.recipe_args)
    for key, weight in initialized({}).items():
        if key.endswith(("obs_attn.q_proj.weight", "obs_attn.out_proj.weight")):
            assert torch.equal(preset[key], original[key]), key
            assert not torch.equal(weight, preset[key])
            rows, cols = weight.shape
            gram = weight.T @ weight if rows > cols else weight @ weight.T
            torch.testing.assert_close(gram, torch.eye(min(rows, cols)) * (rows / cols))
        else:
            assert torch.equal(weight, preset[key]), key


def test_wsd_schedule():
    loop = SimpleNamespace(
        lr_rampup_img=100, flat_imgs=100, decay_imgs=400, lr=2e-4, lr_min=0.0
    )

    def scale(n, **args):
        return muon.lr_scale(loop, n, args)

    assert scale(50) == pytest.approx(0.5)
    assert scale(150) == 1.0
    assert scale(300) == pytest.approx(0.5)  # 1 - sqrt(100 / 400)
    assert scale(10_000) == pytest.approx(0.01)
    for n in (0, 50, 150, 300, 700):
        assert scale(n, lr_schedule="cosine") == TrainingLoopBase.lr_scale(loop, n)


def test_v2_preset_is_the_released_schedule():
    # Flat to 1,016,840 images, 1 - sqrt decay over 152k, stop where it ends at 1% of peak.
    assert LOOP.recipe == "muon"
    assert LOOP.lr_rampup_img + LOOP.flat_imgs == 1_016_840
    assert LOOP.stop_nimg == 1_016_840 + LOOP.decay_imgs == 1_168_840
    assert muon.lr_scale(LOOP, 1_016_840, LOOP.recipe_args) == 1.0
    assert muon.lr_scale(LOOP, 1_168_840, LOOP.recipe_args) == 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NorMuon steps on GPU")
def test_step_updates_both_optimizers():
    pytest.importorskip("dion")
    net = Net().cuda()
    muon.init_network(net, {})
    opt = muon.build_optimizer(LOOP, list(net.named_parameters()), LOOP.recipe_args)
    block = net.transformer_blocks[0]
    tracked = (block.attn1.qkv.weight, block.obs_attn.k_proj.weight, net.embed.weight)
    before = [p.detach().clone() for p in tracked]
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    for old, new in zip(before, tracked):
        assert torch.isfinite(new).all() and not torch.equal(old, new)
