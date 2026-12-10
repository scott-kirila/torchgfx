"""Tile-local autograd compositor for full-scene RGB fitting on Apple GPUs."""

from functools import lru_cache
from pathlib import Path

import torch

from .splat import get_metal_splat_library, project_gaussians


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_name("splat_fit.metal").read_text())


@torch.no_grad()
def _tile_bins(p, w, h):
    nx, ny = (w + 7) // 8, (h + 7) // 8
    n = len(p.z_ndc)
    chunks = min((n + 127) // 128, 128)
    chunk_size = (n + chunks - 1) // chunks
    x, y = p.means2d.unbind(dim=1)
    boxes = torch.stack(
        [
            ((x - p.rx) / 8).floor().clamp(0, nx - 1),
            ((x + p.rx) / 8).floor().clamp(0, nx - 1),
            ((y - p.ry) / 8).floor().clamp(0, ny - 1),
            ((y + p.ry) / 8).floor().clamp(0, ny - 1),
        ],
        dim=1,
    ).short()
    order = torch.argsort(p.z_view, descending=True)
    counts = torch.zeros(nx * ny * chunks, device=x.device, dtype=torch.int32)
    lib = get_metal_splat_library()
    lib.count_tile_chunks_msl(
        order,
        p.z_ndc,
        boxes,
        counts,
        n,
        nx,
        chunks,
        chunk_size,
        threads=((n + 255) // 256) * 256,
        group_size=256,
    )
    ends = counts.cumsum(0, dtype=torch.int32)
    pairs = int(ends[-1].item())
    indices = torch.empty(pairs, device=x.device, dtype=torch.int32)
    lib.scatter_tile_chunks_msl(
        order,
        p.z_ndc,
        boxes,
        counts,
        ends,
        indices,
        n,
        nx,
        chunks,
        chunk_size,
        pairs,
        threads=chunks * 32,
        group_size=32,
    )
    return indices, ends[chunks - 1 :: chunks].contiguous()


class _Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, indices, ends, bg, w, h):
        out = packed.new_empty((h, w, 3))
        launch = {"threads": (((w + 7) // 8) * 8, ((h + 7) // 8) * 8), "group_size": (8, 8)}
        _library().splat_rgb(packed, indices, ends, bg, out, w, h, **launch)
        ctx.save_for_backward(packed, indices, ends, bg, out)
        ctx.launch = launch
        return out

    @staticmethod
    def backward(ctx, grad):
        packed, indices, ends, bg, out = ctx.saved_tensors
        h, w = out.shape[:2]
        dp = torch.zeros_like(packed)
        _library().splat_grad(packed, indices, ends, bg, out, grad.contiguous(), dp, w, h, **ctx.launch)
        return dp, None, None, None, None, None


def render_rgb(cloud, camera, w, h, background):
    p = project_gaussians(cloud, camera, w, h)
    bg = cloud.means3d.new_tensor(background)
    if not len(p.z_ndc):
        return bg.expand(h, w, 3) + cloud.means3d.sum() * 0
    conic = p.inv_cov2d
    packed = torch.cat(
        [p.means2d, conic[:, 0, :], conic[:, 1, 1:2], p.opacities[:, None], p.rgbs], dim=1
    ).contiguous()
    indices, ends = _tile_bins(p, w, h)
    return _Blend.apply(packed, indices, ends, bg, w, h)
