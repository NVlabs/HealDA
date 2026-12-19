# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CuTe DSL temporal-attention kernels must match the einsum path they replace, and fall back
cleanly."""

import importlib.util
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from healda.models.attention import (
    TEMPORAL_ATTN_AUTO,
    TEMPORAL_ATTN_CUTEDSL,
    TEMPORAL_ATTN_EINSUM,
    CuTeTemporalBackend,
    EinsumTemporalBackend,
    TemporalAttention,
)
from healda.models.kernels.cutedsl_arch import unsupported_arch_reasons

# Scoped per test rather than module-wide: the selector-wiring, checkpoint-compatibility and
# invalid-selector tests are pure Python and should still run on a CPU-only job.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the temporal kernels are CUDA-only"
)
# Without this the backend silently falls back to einsum and the cutedsl case passes vacuously.
requires_cutedsl = pytest.mark.skipif(
    importlib.util.find_spec("cutlass") is None or bool(unsupported_arch_reasons()),
    reason="cutedsl temporal attention is not available in this build",
)

FRAMES, TOKENS = 8, 512

# (impl, embed_dim, num_heads, warning emitted when the impl cannot serve a config).
# The CuTe DSL kernels are generated for 12 heads x 128 head dim only.
BACKENDS = [
    pytest.param(
        TEMPORAL_ATTN_CUTEDSL,
        1536,
        12,
        "Temporal backend unavailable",
        id="cutedsl",
        marks=requires_cutedsl,
    ),
]
UNSUPPORTED_CONFIGS = [
    {"time_length": 12},
    {"is_causal": False},
    {"linear_attention": False},
    {"use_rope": False},
    {"causal_window": 4},
    {"temporal_attn_legacy_scaling_bug": True},
]


def _module(impl, dim, heads, **kwargs):
    torch.manual_seed(0)
    return TemporalAttention(
        embed_dim=dim,
        num_heads=heads,
        linear_attention=True,
        temporal_attn_impl=impl,
        **kwargs,
    ).cuda()


def test_xsa_removes_own_value_and_handles_zero_vectors():
    from healda.models.attention import exclude_self

    out = torch.randn(2, 3, 4, 8, dtype=torch.float64, requires_grad=True)
    value = torch.randn_like(out, requires_grad=True)
    assert torch.autograd.gradcheck(exclude_self, (out, value), fast_mode=True)
    residual = exclude_self(out, value)
    assert (residual * value).sum(-1).abs().max() < 1e-12
    assert torch.equal(exclude_self(out, torch.zeros_like(value)), out)


@pytest.mark.parametrize("linear", [True, False])
def test_temporal_xsa_is_per_head_before_projection(linear):
    module = TemporalAttention(
        embed_dim=32,
        num_heads=4,
        use_rope=False,
        is_causal=True,
        linear_attention=linear,
        xsa=True,
    ).double()
    qkv = torch.randn(1, 4, 7, 96, dtype=torch.float64)
    v = qkv[..., 64:].unflatten(-1, (4, 8))
    out = module._attend(qkv).unflatten(-1, (4, 8))
    assert out[:, 0].abs().max() < 1e-12
    assert out[:, 1:].abs().max() > 0
    assert (out * v).sum(-1).abs().max() < 1e-12


@pytest.mark.parametrize("xsa", [False, True])
@pytest.mark.parametrize("impl,dim,heads,_warn", BACKENDS)
@requires_cuda
def test_matches_einsum_forward_and_backward(impl, dim, heads, _warn, xsa):
    from healda.models.kernels import cutedsl_temporal_attention as cute

    einsum = _module(TEMPORAL_ATTN_EINSUM, dim, heads, is_causal=True, xsa=xsa)
    kernel = _module(impl, dim, heads, time_length=FRAMES, is_causal=True, xsa=xsa)
    assert kernel.temporal_attn_impl == impl, "expected this backend to be enabled here"
    kernel.load_state_dict(einsum.state_dict())

    x = torch.randn(1, FRAMES, TOKENS, dim, device="cuda", dtype=torch.bfloat16)
    a = x.detach().requires_grad_(True)
    b = x.detach().requires_grad_(True)

    with (
        torch.autocast("cuda", dtype=torch.bfloat16),
        patch.object(cute, "run_forward", wraps=cute.run_forward) as launch,
    ):
        want = einsum(a)
        got = kernel(b)
        launch.assert_called_once()
    seed = torch.randn_like(want)
    want.backward(seed)
    got.backward(seed)

    assert (got.float() - want.float()).abs().max() / want.float().abs().max() < 0.02

    grads = dict(kernel.named_parameters())
    for name, p in einsum.named_parameters():
        denom = p.grad.float().abs().max().clamp_min(1e-6)
        assert (
            grads[name].grad.float() - p.grad.float()
        ).abs().max() / denom < 0.05, name

    assert (
        b.grad.float() - a.grad.float()
    ).abs().max() / a.grad.float().abs().max() < 0.05


@pytest.mark.parametrize("impl,dim,heads,warn", BACKENDS)
@pytest.mark.parametrize("kwargs", UNSUPPORTED_CONFIGS)
@requires_cuda
def test_unsupported_configurations_fall_back(impl, dim, heads, warn, kwargs):
    """Each backend serves one configuration; anything else warns and uses the einsum path, so
    the toggle can be set globally without breaking recipes the kernel cannot serve."""
    with pytest.warns(UserWarning, match=warn):
        m = TemporalAttention(
            embed_dim=dim, num_heads=heads, temporal_attn_impl=impl, **kwargs
        )
    assert m.temporal_attn_impl == TEMPORAL_ATTN_EINSUM


# ---------------------------------------------------------------------------
# The CuTe DSL kernels bake in a shape family, so shapes outside it must fall back.
# ---------------------------------------------------------------------------

CUTE_DIM, CUTE_HEADS = 1536, 12


@pytest.mark.parametrize("embed_dim,num_heads", [(CUTE_DIM, 8), (8 * 128, CUTE_HEADS)])
@requires_cuda
@requires_cutedsl
def test_cutedsl_unsupported_shapes_fall_back(embed_dim, num_heads):
    """The kernels bake in 12 heads x 128 head dim; anything else must not dispatch."""
    with pytest.warns(UserWarning, match="Temporal backend unavailable"):
        m = TemporalAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            linear_attention=True,
            temporal_attn_impl=TEMPORAL_ATTN_CUTEDSL,
        )
    assert m.temporal_attn_impl != TEMPORAL_ATTN_CUTEDSL


@pytest.mark.parametrize(
    "shape,dtype,causal",
    [
        ((2, FRAMES, 128, CUTE_DIM), torch.bfloat16, True),
        ((1, FRAMES // 2, 128, CUTE_DIM), torch.bfloat16, True),
        ((1, FRAMES - 1, 128, CUTE_DIM), torch.bfloat16, True),
        ((1, FRAMES, 128, CUTE_DIM), torch.float32, True),
        ((1, FRAMES, 128, CUTE_DIM), torch.bfloat16, False),
    ],
)
@requires_cuda
@requires_cutedsl
def test_cutedsl_runtime_fallbacks_match_einsum(shape, dtype, causal):
    """Inference can override the training shape, dtype or mask."""
    einsum = _module(TEMPORAL_ATTN_EINSUM, CUTE_DIM, CUTE_HEADS)
    cute = _module(
        TEMPORAL_ATTN_CUTEDSL, CUTE_DIM, CUTE_HEADS, time_length=FRAMES, is_causal=True
    )
    cute.load_state_dict(einsum.state_dict())

    x = torch.randn(*shape, device="cuda", dtype=dtype)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)
    ):
        got, want = cute(x, is_causal=causal), einsum(x, is_causal=causal)

    rel = (got.float() - want.float()).abs().max() / want.float().abs().max()
    assert rel < 0.02, f"{shape}/{dtype} fallback is numerically wrong, rel={rel}"


# ---------------------------------------------------------------------------
# Config wiring: the toggle has to survive the whole path into the model.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "impl", [TEMPORAL_ATTN_EINSUM, TEMPORAL_ATTN_CUTEDSL, TEMPORAL_ATTN_AUTO]
)
def test_get_model_forwards_the_temporal_attn_selector(monkeypatch, impl):
    """The config value must reach DiT. The constructor is intercepted because dit-5B-d128,
    the only architecture the CuTe DSL kernels serve, is too large to instantiate."""
    import healda.models as models
    from healda.config.models import ARCHITECTURES, ModelConfigV1

    seen = {}
    monkeypatch.setattr(models.dit, "DiT", lambda *a, **kw: seen.update(kw) or object())

    for arch in ARCHITECTURES:
        seen.clear()
        models.get_model(
            ModelConfigV1(
                architecture=arch,
                dit_temporal_attention=True,
                fused_temporal_attn=impl,
                dit_temporal_attention_causal=True,
                dit_temporal_attention_rope=False,
                temporal_causal_window=4,
                linear_temporal_attention=False,
            )
        )
        assert (
            seen.get("fused_temporal_attn") == impl
        ), f"{arch}: get_model dropped fused_temporal_attn"
        assert seen["temporal_causal"] and not seen["temporal_rope"]
        assert (
            seen["temporal_causal_window"] == 4
            and not seen["linear_temporal_attention"]
        )


@pytest.mark.parametrize(
    "stored,expected",
    [
        ("true", 1),
        ("false", TEMPORAL_ATTN_EINSUM),
        ("2", TEMPORAL_ATTN_CUTEDSL),
    ],
)
def test_checkpoint_configs_stored_as_bool_still_load(stored, expected):
    """fused_temporal_attn was a bool. bool is an int subclass, so old checkpoints load as 0/1."""
    from healda.config.models import ModelConfigV1

    cfg = ModelConfigV1.loads('{"fused_temporal_attn": %s}' % stored)
    assert int(cfg.fused_temporal_attn) == expected


@pytest.mark.parametrize(
    "base,xsa",
    [
        (object, False),
        (object, True),
        (CuTeTemporalBackend, True),
        (EinsumTemporalBackend, True),
    ],
)
def test_auto_backend_is_local_to_construction(monkeypatch, base, xsa):
    from healda.models import attention
    from healda.models.dit import TransformerBlock

    class CustomBackend(base):
        if base is object and xsa:
            handles_xsa = False

        def unsupported_reasons(self, config):
            assert not config.fuse_xsa
            return []

        def __call__(self, qkv, config, *, cos, sin):
            assert config.is_causal and cos is sin is None
            assert not config.fuse_xsa
            return qkv[..., :128]

    backend = CustomBackend()
    kwargs = dict(
        dim=128,
        num_attention_heads=2,
        attention_head_dim=64,
        emb_channels=32,
        temporal_attention=True,
        temporal_causal=True,
        temporal_rope=False,
        attention_backend="disk-nest:14",
        xsa=xsa,
    )
    with monkeypatch.context() as patch:
        patch.setattr(attention, "AUTO_TEMPORAL_BACKEND", backend)
        custom = TransformerBlock(
            **kwargs, fused_temporal_attn=TEMPORAL_ATTN_AUTO
        ).temporal_attn
    stock = TransformerBlock(**kwargs).temporal_attn
    assert type(custom) is type(stock) is TemporalAttention
    assert custom.backend is backend and stock.backend is not backend
    custom.load_state_dict(stock.state_dict(), strict=True)
    x = torch.randn(1, 3, 2, 128)
    q, _, v = stock.qkv(x).chunk(3, dim=-1)
    if xsa:
        q = attention.exclude_self(
            q.unflatten(-1, (2, 64)), v.unflatten(-1, (2, 64))
        ).flatten(-2)
    torch.testing.assert_close(custom(x), stock.proj(q))


@pytest.mark.parametrize("rope", [False, True])
def test_portable_auto_config_and_mask(monkeypatch, rope):
    from healda.cli.train import TrainingLoop
    from healda.config.models import ModelConfigV1
    from healda.models import attention, get_model

    monkeypatch.setattr(
        attention, "AUTO_TEMPORAL_BACKEND", attention.CuTeTemporalBackend()
    )
    loop = TrainingLoop(
        architecture="dit-test",
        time_length=3,
        dit_temporal_attention_causal=True,
        dit_temporal_attention_rope=rope,
        linear_temporal_attention=False,
        dit_temporal_attention_window=2,
        fused_temporal_attn=TEMPORAL_ATTN_AUTO,
    )
    cfg = ModelConfigV1.loads(TrainingLoop.loads(loop.dumps()).model_config.dumps())
    with pytest.warns(UserWarning, match="Using einsum"):
        layer = get_model(cfg).transformer_blocks[0].temporal_attn
    assert (layer.rope is not None) == rope
    assert layer.config.time_length == 3
    assert layer.temporal_attn_impl == TEMPORAL_ATTN_EINSUM
    qkv = torch.zeros(1, 3, 1, 384)
    qkv[..., 256:] = torch.arange(3.0).view(1, 3, 1, 1)
    torch.testing.assert_close(
        layer._attend(qkv)[0, :, 0, 0], torch.tensor([0.0, 0.5, 1.5])
    )
    torch.testing.assert_close(layer._attend(qkv, False), torch.ones(1, 3, 1, 128))


def test_legacy_no_rope_config():
    from healda.cli.train import TrainingLoop
    from healda.config.models import ModelConfigV1

    for cls in (TrainingLoop, ModelConfigV1):
        restored = cls.loads('{"fused_temporal_attn": 4}')
        assert restored.fused_temporal_attn == TEMPORAL_ATTN_AUTO
        assert not restored.dit_temporal_attention_rope


def test_auto_on_older_device_uses_einsum(monkeypatch):
    from healda.models import attention

    monkeypatch.setattr(
        attention, "AUTO_TEMPORAL_BACKEND", attention.CuTeTemporalBackend()
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.warns(UserWarning, match="Using einsum"):
        layer = TemporalAttention(
            embed_dim=CUTE_DIM,
            num_heads=CUTE_HEADS,
            is_causal=True,
            temporal_attn_impl=TEMPORAL_ATTN_AUTO,
        )
    assert isinstance(layer.backend, attention.EinsumTemporalBackend)


def test_temporal_attn_impl_rejects_out_of_range():
    with pytest.raises(ValueError, match="must be 0, 2 or 3"):
        TemporalAttention(
            embed_dim=CUTE_DIM,
            num_heads=CUTE_HEADS,
            linear_attention=True,
            temporal_attn_impl=99,
        )


def test_removed_triton_selector_runs_einsum():
    m = TemporalAttention(
        embed_dim=CUTE_DIM,
        num_heads=CUTE_HEADS,
        linear_attention=True,
        temporal_attn_impl=1,
    )
    assert m.temporal_attn_impl == TEMPORAL_ATTN_EINSUM


@requires_cuda
def test_odd_pixel_count_falls_back():
    """The forward tiles pixels in pairs, so an odd count would leave the last pixel unwritten.

    Some odd sizes happen to agree anyway, because the unwritten output keeps whatever the
    caching allocator last put there, so this checks a size that reliably diverged (513).
    """
    einsum = _module(TEMPORAL_ATTN_EINSUM, CUTE_DIM, CUTE_HEADS)
    cute = _module(TEMPORAL_ATTN_CUTEDSL, CUTE_DIM, CUTE_HEADS)
    cute.load_state_dict(einsum.state_dict())
    for x in (513, 511):
        t = torch.randn(1, FRAMES, x, CUTE_DIM, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            want, got = einsum(t, is_causal=True), cute(t, is_causal=True)
        rel = (got.float() - want.float()).abs().max() / want.float().abs().max()
        assert rel < 0.02, f"x={x} did not fall back, rel={rel}"


# cutlass is an optional extra, so this runs in a subprocess with it blocked -- otherwise it
# would only be meaningful on images that happen to lack it.
_NO_CUTLASS_PROBE = """
import importlib.abc
import sys


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "cutlass":
            raise ImportError("blocked by the test")


sys.meta_path.insert(0, Block())

import healda.models.dit  # noqa: F401  the import itself is the assertion
from healda.models.kernels import fused_cutedsl, unsupported_reasons

assert unsupported_reasons(num_heads=12, head_dim=128, frames=8, batch=1), (
    "a missing cutlass must be reported as a backend blocker"
)
try:
    fused_cutedsl(None, None, None)
except RuntimeError as error:
    assert "nvidia-cutlass-dsl" in str(error), error
else:
    raise AssertionError("fused_cutedsl must refuse to run without cutlass")
"""


def test_models_import_without_cutlass():
    """An eager import in healda.models.kernels made every model module unimportable on
    images without the CuTe DSL, so a missing cutlass has to read as a backend blocker."""
    done = subprocess.run(
        [sys.executable, "-c", _NO_CUTLASS_PROBE],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
