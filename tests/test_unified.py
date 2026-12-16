"""Unit and MPS integration tests for Apple Silicon Unified Memory zero-copy helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchgfx as gfx
from torchgfx.metal_kernels import metal_enabled


def test_unified_buffer_cpu_roundtrip_and_zero_copy() -> None:
    """UnifiedBuffer, as_cpu_alias, as_numpy_view, and unified_to_cpu work zero-copy on CPU."""
    ub = gfx.UnifiedBuffer.zeros((8, 12), dtype=torch.float32, device="cpu")
    assert ub.is_zero_copy is True
    assert ub.gpu is ub.cpu
    assert ub.shape == torch.Size((8, 12))
    assert ub.dtype == torch.float32
    assert ub.nbytes == 8 * 12 * 4

    ub.gpu.fill_(2.5)
    assert torch.allclose(ub.refresh_cpu(), torch.full((8, 12), 2.5))
    ub.numpy[3, 4] = -7.0
    assert float(ub.commit_cpu_writes()[3, 4].item()) == -7.0

    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    ub2 = gfx.UnifiedBuffer.from_numpy(arr, device="cpu")
    assert torch.equal(ub2.gpu, torch.from_numpy(arr))

    t = torch.randn(5, 5, requires_grad=True)
    assert gfx.as_cpu_alias(t).data_ptr() == t.data_ptr()
    assert np.allclose(gfx.as_numpy_view(t), t.detach().numpy())

    y = gfx.unified_to_cpu(t)
    (y * 3.0).sum().backward()
    assert t.grad is not None and torch.allclose(t.grad, torch.full_like(t, 3.0))


def test_framebuffer_to_uint8_view_cpu_parity() -> None:
    """Framebuffer.to_uint8_view matches pure-PyTorch quantization with and without gamma."""
    torch.manual_seed(11)
    fb = gfx.Framebuffer.create(32, 24, device="cpu")
    fb.color = torch.rand((24, 32, 4), dtype=torch.float32) * 1.4 - 0.2
    reusable = gfx.UnifiedBuffer.empty((24, 32, 4), dtype=torch.uint8, device="cpu")

    for gamma in (None, 2.2):
        view = fb.to_uint8_view(gamma=gamma, out_buf=reusable)
        assert view.device.type == "cpu" and view.dtype == torch.uint8
        assert view.shape == (24, 32, 4)
        c = fb.color.clamp(0.0, 1.0)
        if gamma is not None:
            c = torch.cat([c[..., :3].pow(1.0 / gamma), c[..., 3:4]], dim=-1)
        ref = (c * 255.0).round().to(torch.uint8)
        assert (view.int() - ref.int()).abs().max().item() <= 1
        assert torch.equal(fb.to_uint8(gamma=gamma), view)


def test_unified_memory_mps_zero_copy_bidirectional_and_lifetime() -> None:
    """On MPS, UnifiedBuffer & as_cpu_alias share physical DRAM with lifetime safety and autograd."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    dev = torch.device("mps")
    assert gfx.unified_memory_available() is True

    # 1. Bidirectional zero-copy mutation via UnifiedBuffer
    ub = gfx.UnifiedBuffer.zeros((32, 16), dtype=torch.float32, device=dev)
    assert ub.is_zero_copy is True
    assert ub.gpu.device.type == "mps"
    assert ub.cpu.device.type == "cpu"

    ub.gpu.fill_(4.25)
    ub.refresh_cpu()
    assert torch.allclose(ub.cpu, torch.full((32, 16), 4.25))

    ub.numpy[5, 7] = 19.5
    ub.commit_cpu_writes()
    assert float(ub.gpu[5, 7].item()) == 19.5

    # 2. from_numpy direct population into unified GPU memory
    src_np = np.linspace(-3.0, 3.0, 48, dtype=np.float32).reshape(6, 8)
    ub_np = gfx.UnifiedBuffer.from_numpy(src_np, device=dev)
    assert ub_np.is_zero_copy is True
    assert ub_np.gpu.device.type == "mps"
    assert torch.allclose(ub_np.gpu.cpu(), torch.from_numpy(src_np))

    # 3. Non-contiguous strided slice alias + lifetime safety after dropping MPS tensor
    base = torch.arange(128, dtype=torch.float32, device=dev).reshape(16, 8)
    sliced = base[3:11:2, 1:7]
    alias = gfx.as_cpu_alias(sliced, sync=True)
    del base, sliced
    torch.mps.empty_cache()
    expected = torch.arange(128, dtype=torch.float32).reshape(16, 8)[3:11:2, 1:7]
    assert torch.equal(alias, expected)

    # 4. Empty (0-element) MPS tensor edge case
    empty_mps = torch.empty((0, 4), dtype=torch.float32, device=dev)
    empty_cpu = gfx.as_cpu_alias(empty_mps)
    assert empty_cpu.device.type == "cpu" and empty_cpu.shape == (0, 4)

    # 5. Differentiable MPS -> CPU bridge exact gradient parity vs .cpu()
    torch.manual_seed(7)
    x_u = torch.randn((24, 24), device=dev, requires_grad=True)
    x_c = x_u.detach().clone().requires_grad_(True)
    w_cpu = torch.randn((24, 24), device="cpu")

    y_u = gfx.unified_to_cpu(x_u)
    assert y_u.device.type == "cpu"
    ((y_u * w_cpu).pow(2).mean()).backward()

    y_c = x_c.cpu()
    ((y_c * w_cpu).pow(2).mean()).backward()

    assert x_u.grad is not None and x_c.grad is not None
    assert x_u.grad.device.type == "mps"
    assert torch.allclose(x_u.grad, x_c.grad, atol=1e-5, rtol=1e-5)


def test_framebuffer_to_uint8_view_mps_metal_parity() -> None:
    """Fused Metal rgba_f32_to_u8_msl + UnifiedBuffer matches PyTorch fallback on MPS."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    dev = torch.device("mps")
    torch.manual_seed(42)
    fb = gfx.Framebuffer.create(127, 83, device=dev)
    fb.color = torch.rand((83, 127, 4), dtype=torch.float32, device=dev) * 1.5 - 0.25
    out_buf = gfx.UnifiedBuffer.empty((83, 127, 4), dtype=torch.uint8, device=dev)
    assert out_buf.is_zero_copy is True

    for gamma in (None, 2.2):
        with metal_enabled(False):
            ref = fb.to_uint8_view(gamma=gamma)
        with metal_enabled(True):
            got = fb.to_uint8_view(gamma=gamma, out_buf=out_buf)
            got_default = fb.to_uint8(gamma=gamma)

        assert got.device.type == "cpu" and got.dtype == torch.uint8
        assert (got.int() - ref.int()).abs().max().item() <= 1
        assert torch.equal(got, got_default)
