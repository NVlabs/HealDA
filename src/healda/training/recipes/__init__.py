# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training recipes: how a loop initialises its network, builds its optimizer and sets its
learning-rate schedule.

A recipe is a module with ``check(args)`` (run before training sets anything up),
``init_network(net, args)``, ``build_optimizer(loop, named_params, args)`` and
``lr_scale(loop, cur_nimg, args)``; a loop names one with ``recipe`` and passes
``recipe_args``. ``muon`` (NorMuon + AdamW) trains HealDA v2, through the preset
``v2-nnja-latlon-muon``; ``adamw`` is the default and what every earlier checkpoint used. Another recipe registers itself in
``RECIPE_PROVIDERS`` under its own name before training starts. Inference never calls a
recipe.
"""

from healda.training.providers import RECIPE_PROVIDERS, recipe_provider
from healda.training.recipes import adamw, muon

__all__ = ["recipe_provider"]

RECIPE_PROVIDERS["adamw"] = adamw
RECIPE_PROVIDERS["muon"] = muon
