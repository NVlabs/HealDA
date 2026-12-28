# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
from torch import nn

from healda.cli.train import LOOPS, TrainingLoop
from healda.training.providers import RECIPE_PROVIDERS
from healda.training.recipes import adamw


def test_muon_comes_from_its_preset_and_adamw_is_the_default():
    assert {"adamw", "muon"} <= set(RECIPE_PROVIDERS)
    assert TrainingLoop.__dataclass_fields__["recipe"].default == "adamw"
    assert LOOPS["v2-nnja-latlon-muon"].recipe == "muon"
    assert LOOPS["debug-single-gpu"].recipe == "muon"
    assert LOOPS["v2-nnja-latlon-dense"].recipe == "adamw"
    assert LOOPS["v2-ufs-hpx64"].recipe == "adamw"


def test_a_loop_json_without_a_recipe_loads_as_adamw():
    fields = json.loads(LOOPS["v2-nnja-latlon-muon"].dumps())
    fields["recipe"] = fields["recipe_args"] = None
    assert TrainingLoop.loads(json.dumps(fields)).recipe == "adamw"
    fields.pop("recipe")
    assert TrainingLoop.loads(json.dumps(fields)).recipe == "adamw"


def test_resume_needs_the_checkpoints_recipe():
    old = {"recipe": None}  # a loop.json from before Muon: AdamW
    LOOPS["v2-nnja-latlon-dense"]._check_same_recipe(old, "ckpt")
    with pytest.raises(ValueError, match="does not carry over"):
        LOOPS["v2-nnja-latlon-muon"]._check_same_recipe(old, "ckpt")
    muon = LOOPS["v2-nnja-latlon-muon"]
    muon._check_same_recipe({"recipe": "muon", "recipe_args": muon.recipe_args}, "c")
    old_muon = {"recipe": "muon", "recipe_args": {"lr_schedule": "wsd"}}
    muon._check_same_recipe(old_muon, "ckpt")


def loop(**overrides):
    fields = dict(
        lr=2e-4,
        lr_obs=1e-4,
        weight_decay=0.1,
        weight_decay_biases=False,
        adam_impl="foreach",
        opt="adamw",
        adam_beta2=0.95,
        adam_eps=1e-8,
    )
    return SimpleNamespace(**{**fields, **overrides})


def named_params():
    net = nn.ModuleDict({"embed_v2_patch": nn.Linear(4, 4), "block": nn.Linear(4, 4)})
    return list(net.named_parameters())


def test_adamw_takes_no_args():
    with pytest.raises(ValueError):
        adamw.build_optimizer(loop(), named_params(), {"lr_schedule": "wsd"})
