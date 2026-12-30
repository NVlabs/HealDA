# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

from healda.models.dit import AdaLayerNormZero

C = 64  # hidden channels
E = 128  # conditioning embedding channels


def _layernorm_ref(x):
    # Affine-free LayerNorm over the last dim with the module's eps.
    return F.layer_norm(x, (x.shape[-1],), eps=1e-6)


def _seed_linear(mod):
    # Default adaLN-Zero often zero-inits the projection; randomize it so the
    # reference can't pass trivially with all-zero shift/scale/gate.
    with torch.no_grad():
        for p in mod.parameters():
            p.add_(0.1 * torch.randn_like(p))


def test_packed_attention_and_mlp_modulation():
    torch.manual_seed(0)
    batch, time, npix = 2, 3, 48
    ada = AdaLayerNormZero(embedding_dim=C, emb_channels=E, n_sublayers=2)
    _seed_linear(ada)

    x = torch.randn(batch, time, npix, C)
    emb = torch.randn(batch, E)

    normed, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada(x, emb)

    # Caller-expected chunk order, each broadcast over (time, npix) -> [batch, 1, 1, C].
    params = (p[:, None, None, :] for p in ada.linear(emb).chunk(6, dim=1))
    (
        expected_shift_msa,
        expected_scale_msa,
        expected_gate_msa,
        expected_shift_mlp,
        expected_scale_mlp,
        expected_gate_mlp,
    ) = params
    expected_normed = _layernorm_ref(x) * (1 + expected_scale_msa) + expected_shift_msa

    for name, got, want in [
        ("normed", normed, expected_normed),
        ("gate_msa", gate_msa, expected_gate_msa),
        ("shift_mlp", shift_mlp, expected_shift_mlp),
        ("scale_mlp", scale_mlp, expected_scale_mlp),
        ("gate_mlp", gate_mlp, expected_gate_mlp),
    ]:
        assert got.shape == want.shape, f"{name}: {got.shape} != {want.shape}"
        torch.testing.assert_close(got, want, msg=lambda m, n=name: f"{n}: {m}")


def test_observation_attention_modulation():
    torch.manual_seed(1)
    # The obs-attention path flattens batch and time into one leading dim.
    batch_time, npix = 6, 48
    ada = AdaLayerNormZero(embedding_dim=C, emb_channels=E, n_sublayers=1)
    _seed_linear(ada)

    x = torch.randn(batch_time, npix, C)
    emb = torch.randn(batch_time, E)

    normed, gate = ada(x, emb)

    shift, scale, expected_gate = (
        p[:, None, :] for p in ada.linear(emb).chunk(3, dim=1)
    )
    expected_normed = _layernorm_ref(x) * (1 + scale) + shift

    assert normed.shape == (batch_time, npix, C)
    assert gate.shape == (batch_time, 1, C)
    torch.testing.assert_close(normed, expected_normed)
    torch.testing.assert_close(gate, expected_gate)


def test_modulation_is_per_sample_and_broadcast():
    # Modulation must depend only on the sample's emb: constant across the spatial
    # dim, and identical samples must yield identical modulation.
    torch.manual_seed(2)
    batch_time, npix = 4, 20
    ada = AdaLayerNormZero(embedding_dim=C, emb_channels=E, n_sublayers=1)
    _seed_linear(ada)

    emb = torch.randn(batch_time, E)
    emb[1] = emb[0]  # duplicate sample 0 into sample 1
    x = torch.randn(batch_time, npix, C)

    _, gate = ada(x, emb)

    # Constant across npix (broadcast dim is size 1 by construction, but confirm
    # the values are genuinely shared, not accidentally spatially varying).
    assert gate.shape[1] == 1
    # Duplicated emb -> identical gate.
    torch.testing.assert_close(gate[0], gate[1])
    # Distinct emb -> distinct gate.
    assert not torch.allclose(gate[0], gate[2])


@pytest.mark.parametrize("n_sublayers", [1, 2])
def test_output_count_matches_n_sublayers(n_sublayers):
    ada = AdaLayerNormZero(embedding_dim=C, emb_channels=E, n_sublayers=n_sublayers)
    x = torch.randn(2, 5, C)
    emb = torch.randn(2, E)
    out = ada(x, emb)
    assert len(out) == 3 * n_sublayers - 1


@pytest.mark.parametrize("p", [0.0, 0.5])
def test_spatial_modulation_matches_reference(p):
    from healda.models.dit import DropPath, ModulatedLayerNorm

    site = ModulatedLayerNorm(
        16, eps=1e-4, elementwise_affine=True, spatial_label_dim=7
    )
    drop = DropPath(p)
    x = torch.randn(8, 3, 5, 16, requires_grad=True)
    spatial = torch.randn(8, 3, 5, 7, requires_grad=True)
    shift, scale, gate = torch.randn(3, 8, 3, 1, 16, requires_grad=True).unbind()

    update = site(x, shift, scale, spatial)
    torch.manual_seed(42)
    actual = site.residual(x, gate, update, drop, spatial)

    normalized = F.layer_norm(x, (16,), site.weight, site.bias, eps=1e-4)
    delta_shift, delta_scale = site.spatial_affine(spatial).chunk(2, -1)
    expected_update = normalized * (1 + scale + delta_scale) + shift + delta_shift
    torch.manual_seed(42)
    expected = x + drop(gate + site.spatial_gate(spatial)) * expected_update
    torch.testing.assert_close(actual, expected)

    inputs = (x, spatial, shift, scale, gate, *site.parameters())
    rng = torch.get_rng_state()
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().mean(), inputs),
        torch.autograd.grad(expected.square().mean(), inputs),
    )
    assert torch.equal(torch.get_rng_state(), rng)
