# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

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
