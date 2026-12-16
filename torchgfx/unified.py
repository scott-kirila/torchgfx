"""Apple Silicon Unified Memory zero-copy CPU<->MPS tensor aliasing and heterogeneous autograd bridge.

On Apple Silicon (`MTLResourceStorageModeShared`), CPU (AMX/NEON) and GPU share the same
physical DRAM. PyTorch's `cpu` vs. `mps` device abstraction normally forces full-buffer
copies across `.cpu()` and `.to("mps")`. This module wraps PyTorch's lifetime-safe
`torch.mps._host_alias_storage` (`IMPSAllocator::getHostAliasStorage`) to expose true
zero-copy views of MPS-allocated `MTLBuffer`s on CPU/NumPy while gracefully falling back
on non-unified backends (CPU, CUDA).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from .device import default_device


def unified_memory_available() -> bool:
    """Return True when running on Apple Silicon MPS with zero-copy host-alias storage support."""
    return bool(
        torch.backends.mps.is_available()
        and hasattr(torch.mps, "_host_alias_storage")
    )


def as_cpu_alias(tensor: Tensor, *, sync: bool = True) -> Tensor:
    """Return a CPU `Tensor` aliasing the exact physical `MTLBuffer` backing `tensor` (zero-copy on MPS).

    When `sync=True` (default), synchronizes the MPS command queue before returning so all
    in-flight GPU writes are visible to the CPU. Falls back cleanly to `.cpu()` on CUDA or
    non-shared storage.
    """
    t = tensor.detach()
    if t.device.type == "cpu":
        return t
    if t.device.type == "mps" and unified_memory_available():
        if t.numel() == 0:
            return torch.empty(t.shape, dtype=t.dtype, device="cpu")
        if sync:
            torch.mps.synchronize()
        try:
            host_storage = torch.mps._host_alias_storage(t.untyped_storage())
            return torch.empty(0, dtype=t.dtype, device="cpu").set_(
                host_storage, t.storage_offset(), t.shape, t.stride()
            )
        except RuntimeError:
            return t.cpu()
    return t.cpu()


def as_numpy_view(tensor: Tensor, *, sync: bool = True) -> np.ndarray:
    """Return a zero-copy NumPy array view directly over `tensor`'s unified GPU memory on Apple Silicon."""
    return as_cpu_alias(tensor, sync=sync).numpy()


class UnifiedBuffer:
    """Single physical allocation exposed simultaneously as `.gpu` (`mps`) and `.cpu` (`cpu` / `.numpy`).

    - On Apple Silicon MPS: `.gpu` and `.cpu` alias the exact same `MTLResourceStorageModeShared`
      `MTLBuffer` (`is_zero_copy == True`). Calling `refresh_cpu()` only synchronizes the GPU stream
      (0 bytes copied), and calling `commit_cpu_writes()` is a zero-cost no-op.
    - On CPU: `.gpu is .cpu` (`is_zero_copy == True`).
    - On discrete GPUs (CUDA): maintains paired buffers and transfers on `refresh_cpu()` / `commit_cpu_writes()`
      so code written against `UnifiedBuffer` remains 100% portable.
    """

    def __init__(self, gpu: Tensor, cpu: Tensor, is_zero_copy: bool) -> None:
        self.gpu = gpu
        self.cpu = cpu
        self.is_zero_copy = bool(is_zero_copy)

    @property
    def shape(self) -> torch.Size:
        return self.gpu.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.gpu.dtype

    @property
    def device(self) -> torch.device:
        return self.gpu.device

    @property
    def nbytes(self) -> int:
        return int(self.gpu.numel() * self.gpu.element_size())

    @property
    def numpy(self) -> np.ndarray:
        """Zero-copy NumPy view of `.cpu` (call `refresh_cpu()` first after GPU writes)."""
        return self.cpu.numpy()

    @classmethod
    def empty(
        cls,
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> UnifiedBuffer:
        """Allocate an uninitialized unified-memory buffer."""
        dev = default_device(device)
        gpu = torch.empty(tuple(shape), dtype=dtype, device=dev)
        return cls.from_tensor(gpu, sync=False)

    @classmethod
    def zeros(
        cls,
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> UnifiedBuffer:
        """Allocate a zero-initialized unified-memory buffer."""
        dev = default_device(device)
        gpu = torch.zeros(tuple(shape), dtype=dtype, device=dev)
        return cls.from_tensor(gpu, sync=(dev.type == "mps"))

    @classmethod
    def from_tensor(cls, tensor: Tensor, *, sync: bool = True) -> UnifiedBuffer:
        """Wrap an existing tensor with its zero-copy CPU alias (on MPS/CPU) or paired CPU mirror (on CUDA)."""
        t = tensor.detach()
        if t.device.type == "cpu":
            return cls(gpu=t, cpu=t, is_zero_copy=True)
        if t.device.type == "mps" and unified_memory_available():
            if t.numel() == 0:
                return cls(gpu=t, cpu=torch.empty(t.shape, dtype=t.dtype, device="cpu"), is_zero_copy=True)
            if sync:
                torch.mps.synchronize()
            try:
                host_storage = torch.mps._host_alias_storage(t.untyped_storage())
                cpu_alias = torch.empty(0, dtype=t.dtype, device="cpu").set_(
                    host_storage, t.storage_offset(), t.shape, t.stride()
                )
                return cls(gpu=t, cpu=cpu_alias, is_zero_copy=True)
            except RuntimeError:
                pass
        return cls(gpu=t, cpu=t.cpu(), is_zero_copy=False)

    @classmethod
    def from_numpy(
        cls,
        array: np.ndarray,
        device: torch.device | str | None = None,
    ) -> UnifiedBuffer:
        """Populate a unified buffer directly from a NumPy array without intermediate CPU-tensor staging."""
        arr = np.asarray(array)
        src_t = torch.from_numpy(arr)
        buf = cls.empty(arr.shape, dtype=src_t.dtype, device=device)
        buf.cpu.copy_(src_t)
        buf.commit_cpu_writes()
        return buf

    def sync(self) -> None:
        """Wait for in-flight GPU work touching this buffer to complete."""
        if self.gpu.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif self.gpu.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.gpu.device)

    def refresh_cpu(self) -> Tensor:
        """Ensure GPU writes are visible in `.cpu` (sync-only zero-copy on Apple Silicon) and return `.cpu`."""
        if self.is_zero_copy:
            self.sync()
        else:
            self.cpu.copy_(self.gpu)
        return self.cpu

    def commit_cpu_writes(self) -> Tensor:
        """Ensure CPU writes in `.cpu` are visible to `.gpu` (no-op on Apple Silicon) and return `.gpu`."""
        if not self.is_zero_copy:
            self.gpu.copy_(self.cpu)
        return self.gpu


class _UnifiedToCpuFn(torch.autograd.Function):
    """Zero-copy MPS->CPU forward alias with automatic backward gradient handoff to MPS."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:  # type: ignore[override]
        ctx.src_device = x.device
        ctx.src_dtype = x.dtype
        return as_cpu_alias(x, sync=True)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:  # type: ignore[override]
        return grad_out.to(device=ctx.src_device, dtype=ctx.src_dtype)


def unified_to_cpu(x: Tensor) -> Tensor:
    """Differentiably bridge an MPS tensor to CPU (e.g. AMX ViT/CLIP) with zero-copy forward handoff."""
    if x.device.type == "cpu":
        return x
    if not (torch.is_grad_enabled() and x.requires_grad):
        return as_cpu_alias(x, sync=True)
    return _UnifiedToCpuFn.apply(x)


__all__ = [
    "UnifiedBuffer",
    "as_cpu_alias",
    "as_numpy_view",
    "unified_memory_available",
    "unified_to_cpu",
]
