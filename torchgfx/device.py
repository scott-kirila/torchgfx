"""Device selection and synchronization helpers for TorchGFX."""

from __future__ import annotations

import torch


def default_device(prefer: str | torch.device | None = None) -> torch.device:
    """Select the best available compute device (mps -> cuda -> cpu)."""
    if prefer is not None:
        dev = torch.device(prefer)
        if dev.type == "mps" and not torch.backends.mps.is_available():
            return torch.device("cpu")
        if dev.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return dev

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device: torch.device | str | None = None) -> None:
    """Synchronize asynchronous GPU execution streams for accurate frame timing."""
    dev = default_device(device) if device is None else torch.device(device)
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
