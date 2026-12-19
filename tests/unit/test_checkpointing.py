# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from healda.training.checkpoint import Checkpoint
from healda import models
from healda.config.models import ModelConfigV1


def _assert_state_dict_equal(d1, d2):
    assert set(d1) == set(d2)
    for k in d1:
        assert d1[k].equal(d2[k])


def test_checkpointing(tmp_path):
    config = ModelConfigV1(architecture="dit-test")
    model = models.get_model(config)

    state_dict = model.state_dict()
    with Checkpoint(tmp_path / "test.checkpoint", "w") as checkpoint:
        checkpoint.write_model(model)
        checkpoint.write_model_config(config)

    with Checkpoint(tmp_path / "test.checkpoint", "r") as checkpoint:
        model = checkpoint.read_model()
        assert config == checkpoint.read_model_config()
        _assert_state_dict_equal(model.state_dict(), state_dict)


def test_disk_options_survive_checkpoint_restore(tmp_path):
    config = ModelConfigV1(
        architecture="dit-test",
        condition_channels=1,
        attention_backend="disk:21",
        dit_temporal_attention=True,
        xsa=True,
        spatial_q_gain_init=2.0,
    )
    model = models.get_model(config)
    block = model.transformer_blocks[0]
    assert torch.equal(block.attn1.q_gain, torch.full((2,), 2.0))
    with torch.no_grad():
        block.attn1.q_gain[0] = 0.75
    with Checkpoint(tmp_path / "disk.checkpoint", "w") as checkpoint:
        checkpoint.write_model_config(config)
        checkpoint.write_model(model)
    with Checkpoint(tmp_path / "disk.checkpoint") as checkpoint:
        restored = checkpoint.read_model()
    layer = restored.transformer_blocks[0]
    assert layer.attn1.xsa and layer.temporal_attn.xsa
    _assert_state_dict_equal(restored.state_dict(), model.state_dict())


def test_relu2_preserves_projection_and_initialization():
    config = ModelConfigV1(architecture="dit-test", condition_channels=1)
    torch.manual_seed(17)
    base = models.get_model(config)
    config.mlp_activation = "relu2"
    torch.manual_seed(17)
    changed = models.get_model(ModelConfigV1.loads(config.dumps()))
    _assert_state_dict_equal(
        changed.transformer_blocks[0].ff.state_dict(),
        base.transformer_blocks[0].ff.state_dict(),
    )
    changed.load_state_dict(base.state_dict(), strict=True)
    ff = changed.transformer_blocks[0].ff
    proj = ff.net[0].proj
    x = torch.randn(4, proj.in_features)
    assert torch.equal(ff(x), ff.net[2](proj(x).clamp_min(0).square()))


@pytest.mark.parametrize("opts", [{"xsa": True}, {"spatial_q_gain_init": 1.0}])
def test_non_disk_attention_rejects_disk_options(opts):
    with pytest.raises(ValueError, match="require disk attention"):
        models.get_model(ModelConfigV1(architecture="dit-test", **opts))


@pytest.mark.parametrize(
    "model_mask,loop_fields,expected",
    [
        (None, {"dit_temporal_attention_causal": True}, True),
        (None, {"dit_temporal_attention_causal": False}, False),
        (False, {"dit_temporal_attention_causal": True}, False),
        (None, {}, True),
        (None, None, False),
    ],
)
def test_checkpoint_temporal_mask(tmp_path, model_mask, loop_fields, expected):
    path = tmp_path / "temporal.checkpoint"
    fields = dict(architecture="dit-test", dit_temporal_attention=True)
    if model_mask is not None:
        fields["dit_temporal_attention_causal"] = model_mask
    with Checkpoint(path, "w") as checkpoint:
        checkpoint.write_model(models.get_model(ModelConfigV1(**fields)))
        with checkpoint.open("model.json", "w") as f:
            f.write(json.dumps(fields).encode())
        if loop_fields is not None:
            checkpoint.write_loop_json(json.dumps(loop_fields))

    with Checkpoint(path) as checkpoint:
        assert checkpoint.read_model_config().dit_temporal_attention_causal is expected
        layer = checkpoint.read_model().transformer_blocks[0].temporal_attn
        assert layer.config.is_causal is expected
