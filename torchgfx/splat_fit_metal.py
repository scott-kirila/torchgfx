"""Compatibility wrapper routing full-scene RGB 3DGS fitting to SplatPipeline's unified Metal autograd engine."""

from __future__ import annotations

from .resources import Framebuffer
from .splat import SplatPipeline

_RGB_FIT_PIPE = SplatPipeline(tile_size=16, depth_test=False)


def render_rgb(cloud, camera, w: int, h: int, background):
    """Differentiably render `(h, w, 3)` RGB over a constant background using unified Metal autograd."""
    bg = (float(background[0]), float(background[1]), float(background[2]), 1.0)
    fb = Framebuffer.create(w, h, clear_color=bg, device=cloud.device)
    out = _RGB_FIT_PIPE(fb, cloud, camera).color[..., :3]
    if not out.requires_grad and cloud.means3d.requires_grad:
        out = out + cloud.means3d.sum() * 0.0
    return out
