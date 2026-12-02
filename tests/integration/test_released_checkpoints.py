# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The released checkpoints load with this version of the code: loop.json parses, the
network builds, and every weight is read (a missing or extra key fails), without the
training recipe or its optimizer package.

    HEALDA_V2_ADAMW_CHECKPOINT=<.../training-state-002388200.checkpoint> \\
    HEALDA_V2_MUON_CHECKPOINT=<.../training-state-001168840.checkpoint> \\
    pytest tests/integration/test_released_checkpoints.py
"""

import json
import os
import subprocess
import sys

import pytest

CHECKPOINTS = [
    ("HEALDA_V2_ADAMW_CHECKPOINT", "adamw"),  # the first HealDA v2 release
    ("HEALDA_V2_MUON_CHECKPOINT", "muon"),  # HealDA v2 trained with Muon
]

# A fresh interpreter with dion blocked before healda is imported, so an import-time or
# call-time dependency of loading on the optimizer package fails the test.
LOAD = """
import json, sys
sys.modules["dion"] = None
import torch
from healda.inference import load_da_model, read_training_loop
path = sys.argv[1]
model = load_da_model(path, "cpu")
print(json.dumps({
    "recipe": read_training_loop(path).recipe,
    "training": model.net.training,
    "parameters": sum(p.numel() for p in model.net.parameters()),
    "finite": all(bool(torch.isfinite(p).all()) for p in model.net.parameters()),
    "channels": len(model.channels),
}))
"""


@pytest.mark.parametrize(("env", "recipe"), CHECKPOINTS)
def test_released_checkpoint_loads(env, recipe):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"set {env} to the checkpoint")
    run = subprocess.run(
        [sys.executable, "-c", LOAD, path], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.strip().splitlines()[-1])
    assert got["recipe"] == recipe
    assert not got["training"]
    assert got["parameters"] > 0
    assert got["finite"]
    assert got["channels"] > 0
